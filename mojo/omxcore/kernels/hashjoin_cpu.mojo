"""F-153: partitioned hash join for Int64 keys.

The build side chooses one of two layouts once it sees the keys' range:

  direct array  — keys in a compact range (span <= max(8 * rows, 2^20), and <= 2^28). One Int32 per key holds the build row (or -1) when
                  keys are unique; when keys repeat, a CSR offset array and a flat array of build rows in build order. A lookup is one load.
  hash table    — wide or sparse keys. Power-of-two partitions by the hash's top bits, each partition an open-addressed table of 16-byte
                  entries (key, count, row or offset in the flat row array) sized for L2 cache at <= 50% load. A presence bitmap over
                  lo..hi (when the range is <= 2^26 and compact) or a blocked 64-bit Bloom filter turns misses into one cache-resident load.

The build is parallel and uses no atomics for direct/hash tables: rows are scattered into partitions by a stable counting pass (a histogram
per slice, a prefix over (partition, slice)), and each partition is built by one task into memory only it writes. Probes are read-only, run
in parallel over slices of the probe rows, and prefetch the table line of the next group of keys before resolving the current one.

Probing: `hj_probe_unique` (a map with unique keys: the build row of each probe row or -1), `hj_probe_pairs` (any map: every
(probe row, build row) pair in probe-row order, single-pass per-worker slabs with budget enforcement), `hj_probe_select` (semi/anti
presence filter in single-pass per-worker slabs), and `hj_probe_block` / `hj_filter_block` (the fused forms for a pipeline's front stage).

The serial build (no Mojo async runtime, the Apple link) runs every task in a loop on the calling thread; tasks never wait on each other.
"""

from std.memory.alloc import unsafe_alloc
from std.memory import Pointer, unsafe_memset_zero, unsafe_memcpy
from std.ffi import external_call
from std.bit import pop_count
from std.sys import prefetch, PrefetchOptions, CompilationTarget
from ._fpenv import par_n, core_count, start_pool

comptime IP = Pointer[Int32, MutUntrackedOrigin]
comptime LP = Pointer[Int64, MutUntrackedOrigin]
comptime UP = Pointer[UInt64, MutUntrackedOrigin]
comptime BP = Pointer[UInt8, MutUntrackedOrigin]

comptime MODE_EMPTY = 0
comptime MODE_DIRECT = 1
comptime MODE_HASH = 2
comptime MODE_BITS = 3                  # F-207: presence only, unique keys: one bit per key of lo .. hi (`hj_build(bits=True)`), no row numbers

comptime DIRECT_MAX = 1 << 28           # the most key values a direct array covers
comptime DIRECT_MIN_RANGE = 1 << 20     # a range this small is always direct (the array is small whatever the row count)
comptime DIRECT_FACTOR = 8              # past this many key values a build row the direct array is too sparse
comptime PART_ROWS = 8192               # rows per hash partition: a 16-byte-entry table of 2x that many slots is 256 KB (L2)
comptime MAX_PBITS = 12
comptime BITMAP_MAX_RANGE = 1 << 26     # a hashed map's presence bitmap covers at most 8 MB
comptime OWN_BITMAPS_MAX = 64 << 20     # a presence bitmap is built as one bitmap per task (no atomics) when they take at most this much together
comptime BITMAP_MIN_KEYS = 4096         # a smaller map is cache-resident anyway
comptime BLOOM_MAX_WORDS = 1 << 21      # 16 MB max blocked Bloom filter
comptime DIRECT_FILTER_MIN = 1 << 20    # F-161: a direct array of at least this many keys (4 MB of Int32, past L2) with at most 1 key in DIRECT_FILTER_SPARSE present gets a presence
comptime DIRECT_FILTER_SPARSE = 4       # bitmap (the runtime join filter: a miss is answered by one load from a cache-resident bitmap, the array is read only for hits)
comptime GROUP = 16                     # keys looked up per prefetch group
comptime SLAB_INIT_CAP = 4096           # initial pairs/rows per worker slab
comptime SLAB_MAX_CAP = 262144          # max pairs/rows per worker slab (2 MB for pairs, 1 MB for rows)
comptime HUGE = 1 << 21
comptime E_TOO_MANY_ROWS = -31          # 2^31 rows or more on a side
comptime E_BUDGET = -32                 # the pairs would pass the caller's budget
comptime PM_SEMI = 2                    # filter modes (`hj_probe_select`, `hj_filter_block`): keep the rows that have a partner
comptime PM_ANTI = 3                    # ... the rows that have none (a NULL key has none)
comptime PM_ANTI_NA = 4                 # ... the rows that have none and a usable key (NOT IN: a NULL key is not kept)
comptime PM_NONE = 5                    # ... no row (NOT IN against a list that holds a NULL)


@always_inline
def _mix(h: UInt64) -> UInt64:
    """splitmix64's finalizer."""
    var z = h
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


@always_inline
def _bloom_bits(h: UInt64) -> UInt64:
    """Three bit positions within one 64-bit word from one splitmix64 hash."""
    return (UInt64(1) << (h & 63)) | (UInt64(1) << ((h >> 6) & 63)) | (UInt64(1) << ((h >> 12) & 63))


@always_inline
def _has_bloom(bloom: UP, bmask: UInt64, h: UInt64) -> Bool:
    var bits = _bloom_bits(h)
    return (bloom[Int((h >> 18) & bmask)] & bits) == bits


def _alloc(n: Int) -> Int:
    """n bytes, 2 MiB aligned when large, so the kernel can back them with huge pages when it has some free (THP `enabled=always`). F-256: not marked MADV_HUGEPAGE: with
    the common THP `defrag=madvise` a marked region's first touch compacts memory synchronously on a fragmented machine, and Q5's 134 MB star table
    took 30 to 612 ms to build (100 to 200 compaction stalls a run) instead of 18 to 21 ms unmarked."""
    if n < HUGE:
        return Int(unsafe_alloc[UInt8](max(n, 1), alignment=64))
    var size = (n + HUGE - 1) // HUGE * HUGE
    return Int(unsafe_alloc[UInt8](size, alignment=HUGE))


def _free(a: Int):
    if a != 0:
        BP(unsafe_from_address=a).free()


@always_inline
def _prefetch(addr: Int):
    prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](LP(unsafe_from_address=addr))


@always_inline
def _fetch_or_u64(ptr: UP, val: UInt64):
    """Atomic OR (monotonic) via llvm.atomicrmw (bin_op 5 = or): the same pattern as joinsemi_cpu.mojo."""
    var p = __mlir_op.`builtin.unrealized_conversion_cast`[_type = __mlir_type.`!llvm.ptr`](ptr._mlir_value)
    var v = __mlir_op.`builtin.unrealized_conversion_cast`[_type = __mlir_type.i64](val)
    _ = __mlir_op.`llvm.atomicrmw`[bin_op = __mlir_attr.`5 : i64`, ordering = __mlir_attr.`2 : i64`, _type = __mlir_type.i64](p, v)


@always_inline
def _fetch_add_i64(ptr: LP, val: Int64) -> Int64:
    """Atomic add (monotonic) via llvm.atomicrmw (bin_op 1 = add)."""
    var p = __mlir_op.`builtin.unrealized_conversion_cast`[_type = __mlir_type.`!llvm.ptr`](ptr._mlir_value)
    var v = __mlir_op.`builtin.unrealized_conversion_cast`[_type = __mlir_type.i64](val)
    var r = __mlir_op.`llvm.atomicrmw`[bin_op = __mlir_attr.`1 : i64`, ordering = __mlir_attr.`2 : i64`, _type = __mlir_type.i64](p, v)
    return __mlir_op.`builtin.unrealized_conversion_cast`[_type = __mlir_type[Int64]](r)


def _bits(n: Int) -> Int:
    var b = 0
    while (1 << b) < n:
        b += 1
    return b


struct JoinMap(Movable):
    var mode: Int
    var n: Int                       # rows the build was given
    var nvalid: Int                  # rows with a usable key
    var distinct: Int                # F-217: the distinct usable keys, when the build counted them (a presence bitmap); -1 otherwise
    var lo: Int64                    # the lowest and highest usable key
    var hi: Int64
    var span: Int                    # direct: hi - lo + 1
    var unique: Bool                 # no key repeats (a presence-only map says True: it keeps one row per key)
    var maxrep: Int                  # the most build rows one key has (1 when unique; F-161's expansion in the fused front stage is bounded by it)
    var presence: Bool               # built by `hj_build(presence=True)` as a direct array of marks
    var pbits: Int                   # hash: 1 << pbits partitions
    var u: Int                       # direct, unique: Int32[span]  build row or -1
    var s: Int                       # direct, repeated: Int32[span]  end offset in r of each key's rows
    var r: Int                       # repeated: Int32[nvalid]  build rows, grouped by key, in build order
    var ent: Int                     # hash: entries, 16 bytes: key Int64, count Int32, start Int32 (the row when unique, else the offset in r)
    var eoff: Int                    # hash: Int64[partitions + 1]: first entry of each partition's table
    var bitmap: Int                  # hash / bits / sparse direct: presence bits over lo .. hi, or 0
    var bloom: Int                   # blocked 64-bit Bloom filter over splitmix64(k), or 0
    var bmask: UInt64                # nwords - 1 of bloom (power of 2 minus 1), 0 when bloom == 0
    var bytes: Int                   # memory the map holds

    def __init__(out self):
        self.mode = MODE_EMPTY
        self.n = 0
        self.nvalid = 0
        self.distinct = -1
        self.lo = 0
        self.hi = 0
        self.span = 0
        self.unique = True
        self.maxrep = 1
        self.presence = False
        self.pbits = 0
        self.u = 0
        self.s = 0
        self.r = 0
        self.ent = 0
        self.eoff = 0
        self.bitmap = 0
        self.bloom = 0
        self.bmask = 0
        self.bytes = 0

    def __del__(deinit self):
        _free(self.u)
        _free(self.s)
        _free(self.r)
        _free(self.ent)
        _free(self.eoff)
        _free(self.bitmap)
        _free(self.bloom)

    def kind(self) -> String:
        if self.mode == MODE_EMPTY:
            return "empty"
        if self.mode == MODE_BITS:
            return "presence bitmap: " + String(self.nvalid) + " keys in " + String(self.span) + " values, one bit each (no hash table)"
        if self.presence:
            return "direct array, presence marks only"
        var base = "direct array" if self.mode == MODE_DIRECT else "hash table (" + String(1 << self.pbits) + " partitions)"
        return base + (", unique keys" if self.unique else ", repeated keys (CSR rows)") + (", runtime join filter: a bitmap of the " + String(self.nvalid) + " keys in " + String(self.span) + " values answers the misses" if (self.mode == MODE_DIRECT and self.bitmap != 0) else "")


struct MapView(ImplicitlyCopyable, Movable):
    """The addresses and numbers a lookup needs, as plain values: a copy a closure can capture (a map keeps its memory; the view must
    not outlive it)."""
    var mode: Int
    var unique: Bool
    var lo: Int64
    var hi: Int64
    var u: Int
    var s: Int
    var r: Int
    var ent: Int
    var eoff: Int
    var pbits: Int
    var bitmap: Int
    var bloom: Int
    var bmask: UInt64

    def __init__(out self, m: JoinMap):
        self.mode = m.mode
        self.unique = m.unique
        self.lo = m.lo
        self.hi = m.hi
        self.u = m.u
        self.s = m.s
        self.r = m.r
        self.ent = m.ent
        self.eoff = m.eoff
        self.pbits = m.pbits
        self.bitmap = m.bitmap
        self.bloom = m.bloom
        self.bmask = m.bmask

    def store(self, w: LP):
        """The view as 13 words (a front stage keeps several maps' views in one array)."""
        w[0] = Int64(self.mode)
        w[1] = 1 if self.unique else 0
        w[2] = self.lo
        w[3] = self.hi
        w[4] = Int64(self.u)
        w[5] = Int64(self.s)
        w[6] = Int64(self.r)
        w[7] = Int64(self.ent)
        w[8] = Int64(self.eoff)
        w[9] = Int64(self.pbits)
        w[10] = Int64(self.bitmap)
        w[11] = Int64(self.bloom)
        w[12] = Int64(self.bmask)


def load_view(w: LP) -> MapView:
    var v = MapView(JoinMap())
    v.mode = Int(w[0])
    v.unique = w[1] != 0
    v.lo = w[2]
    v.hi = w[3]
    v.u = Int(w[4])
    v.s = Int(w[5])
    v.r = Int(w[6])
    v.ent = Int(w[7])
    v.eoff = Int(w[8])
    v.pbits = Int(w[9])
    v.bitmap = Int(w[10])
    v.bloom = Int(w[11])
    v.bmask = UInt64(w[12])
    return v^


@always_inline
def _slice(n: Int, t: Int, T: Int) -> Int:
    return n * t // T


@always_inline
def _part_of(k: Int64, direct: Bool, base: Int64, pshift: Int, pbits: Int) -> Int:
    """The partition of key k: a run of consecutive keys (direct) or the hash's top bits."""
    if direct:
        return Int(UInt64(k - base) >> UInt64(pshift))
    if pbits == 0:
        return 0
    return Int(_mix(UInt64(k)) >> UInt64(64 - pbits))


def _zero_u64_par(ptr: UP, nwords: Int, T: Int):
    if T <= 1 or nwords < 16384:
        unsafe_memset_zero(BP(unsafe_from_address=Int(ptr)), 8 * nwords)
        return
    var TZ = max(1, min(T, (nwords + 8191) // 8192))

    def ztask(t: Int) {imm}:
        var w0 = _slice(nwords, t, TZ)
        var w1 = _slice(nwords, t + 1, TZ)
        if w1 > w0:
            unsafe_memset_zero(BP(unsafe_from_address=Int(ptr + w0)), 8 * (w1 - w0))

    par_n(ztask, TZ, TZ)


struct _KeyPtr[KT: DType](ImplicitlyCopyable):
    """W6.3b: typed read-only view over a Int64, Int32, or UInt8 join key buffer (zero-copy on compact host columns)."""
    var p: UnsafePointer[Scalar[Self.KT], MutUntrackedOrigin]

    @always_inline
    def __init__(out self, addr: Int):
        self.p = UnsafePointer[Scalar[Self.KT], MutUntrackedOrigin](unsafe_from_address=addr)

    @always_inline
    def __getitem__(self, idx: Int) -> Int64:
        return Int64(self.p[idx])


def _build_bloom[KT: DType](keys: _KeyPtr[KT], oks: BP, has_ok: Bool, n: Int, nvalid: Int, T: Int, mut m: JoinMap):
    """Builds a cache-friendly blocked 64-bit Bloom filter (3 bits per key in one 64-bit word, ~24 bits/key)."""
    if nvalid <= 0:
        return
    var need = max(64, (nvalid * 3 + 7) // 8)
    var nwords = 64
    while nwords < need and nwords < BLOOM_MAX_WORDS:
        nwords *= 2
    var bmask = UInt64(nwords - 1)
    var bloom = UP(unsafe_from_address=_alloc(8 * nwords))
    if T > 1 and nvalid >= 32768 and 8 * nwords * T <= OWN_BITMAPS_MAX:
        var own = UP(unsafe_from_address=_alloc(8 * nwords * T))

        def setown(t: Int) {imm}:
            var mine = own + t * nwords
            unsafe_memset_zero(BP(unsafe_from_address=Int(mine)), 8 * nwords)
            for i in range(_slice(n, t, T), _slice(n, t + 1, T)):
                if has_ok and oks[i] == 0:
                    continue
                var h = _mix(UInt64(keys[i]))
                var w = Int((h >> 18) & bmask)
                mine[w] = mine[w] | _bloom_bits(h)

        par_n(setown, T, T)

        def merge(t: Int) {imm}:
            for w in range(_slice(nwords, t, T), _slice(nwords, t + 1, T)):
                var acc = UInt64(0)
                for k in range(T):
                    acc |= own[k * nwords + w]
                bloom[w] = acc

        par_n(merge, T, T)
        _free(Int(own))
    elif T > 1 and nvalid >= 32768:
        _zero_u64_par(bloom, nwords, T)

        def setat(t: Int) {imm}:
            for i in range(_slice(n, t, T), _slice(n, t + 1, T)):
                if has_ok and oks[i] == 0:
                    continue
                var h = _mix(UInt64(keys[i]))
                _fetch_or_u64(bloom + Int((h >> 18) & bmask), _bloom_bits(h))

        par_n(setat, T, T)
    else:
        unsafe_memset_zero(BP(unsafe_from_address=Int(bloom)), 8 * nwords)
        for i in range(n):
            if has_ok and oks[i] == 0:
                continue
            var h = _mix(UInt64(keys[i]))
            var w = Int((h >> 18) & bmask)
            bloom[w] = bloom[w] | _bloom_bits(h)
    m.bloom = Int(bloom)
    m.bmask = bmask
    m.bytes += 8 * nwords


def _fill_bitmap[KT: DType](keys: _KeyPtr[KT], oks: BP, has_ok: Bool, n: Int, lo: Int64, nwords: Int, T: Int) -> UP:
    var bmw = UP(unsafe_from_address=_alloc(8 * nwords))
    if T > 1 and 8 * nwords * T <= OWN_BITMAPS_MAX:
        var own = UP(unsafe_from_address=_alloc(8 * nwords * T))

        def setown(t: Int) {imm}:
            var mine = own + t * nwords
            unsafe_memset_zero(BP(unsafe_from_address=Int(mine)), 8 * nwords)
            for i in range(_slice(n, t, T), _slice(n, t + 1, T)):
                if has_ok and oks[i] == 0:
                    continue
                var d = Int(UInt64(keys[i]) - UInt64(lo))
                mine[d >> 6] = mine[d >> 6] | (UInt64(1) << UInt64(d & 63))

        par_n(setown, T, T)

        def merge(t: Int) {imm}:
            for w in range(_slice(nwords, t, T), _slice(nwords, t + 1, T)):
                var acc = UInt64(0)
                for k in range(T):
                    acc |= own[k * nwords + w]
                bmw[w] = acc

        par_n(merge, T, T)
        _free(Int(own))
    else:
        _zero_u64_par(bmw, nwords, T)

        def setbits(t: Int) {imm}:
            for i in range(_slice(n, t, T), _slice(n, t + 1, T)):
                if has_ok and oks[i] == 0:
                    continue
                var d = Int(UInt64(keys[i]) - UInt64(lo))
                _fetch_or_u64(bmw + (d >> 6), UInt64(1) << UInt64(d & 63))

        par_n(setbits, T, T)
    return bmw


# ── build ────────────────────────────────────────────────────────────────────────────────────────────

def hj_build(keys_a: Int, ok_a: Int, n: Int, threads: Int, presence: Bool = False, bits: Bool = False, key_dt: Int32 = 1) -> JoinMap:
    """The map of the build side's keys. See the module doc for the layout it chooses. `presence`: the caller only asks whether a key is present (semi and
    anti joins: `hj_probe_select`, `hj_filter_block`): keys that fit a direct array are then marked in one pass (any row of the key will do, no repeated-key
    rows are kept), which is cheaper than the CSR build; the map answers presence lookups only (`hj_probe_unique` / `hj_probe_pairs` would see an arbitrary row).
    `bits` (F-207): the caller needs an inner join's partner only to know it exists (no build-side column is read), so a build side whose keys are unique
    and span fewer than BITMAP_MAX_RANGE values is one bit per key (MODE_BITS: a probe is one load from the cache-resident bitmap, `u` and the hash
    table are never built); repeated keys (fewer bits than usable rows) or a wider span build the map as usual. `presence` alone (semi and anti joins) takes
    the same bitmap whenever the span is under BITMAP_MAX_RANGE, repeats or not: 8 MB of bits instead of an Int32 mark per key."""
    var lo = key_dt & 255
    if lo == 0:
        return _hj_build_t[DType.int32](keys_a, ok_a, n, threads, presence, bits)
    if lo == 4:
        return _hj_build_t[DType.uint8](keys_a, ok_a, n, threads, presence, bits)
    return _hj_build_t[DType.int64](keys_a, ok_a, n, threads, presence, bits)


def _hj_build_t[KT: DType](keys_a: Int, ok_a: Int, n: Int, threads: Int, presence: Bool = False, bits: Bool = False) -> JoinMap:
    var m = JoinMap()
    m.n = n
    if n <= 0:
        return m^
    var T = max(1, min(threads if threads > 0 else core_count(), (n + 16383) // 16384))
    var keys = _KeyPtr[KT](keys_a)
    var has_ok = ok_a != 0
    var oks = BP(unsafe_from_address=ok_a)
    # ── pass 0: the lowest and highest usable key and how many there are
    var st = LP(unsafe_from_address=_alloc(8 * 3 * T))

    def stats(t: Int) {imm}:
        var lo = Int64.MAX
        var hi = Int64.MIN
        var c = 0
        for i in range(_slice(n, t, T), _slice(n, t + 1, T)):
            if has_ok and oks[i] == 0:
                continue
            var k = keys[i]
            lo = min(lo, k)
            hi = max(hi, k)
            c += 1
        st[3 * t] = lo
        st[3 * t + 1] = hi
        st[3 * t + 2] = Int64(c)

    par_n(stats, T, T)
    var lo = Int64.MAX
    var hi = Int64.MIN
    var nvalid = 0
    for t in range(T):
        lo = min(lo, st[3 * t])
        hi = max(hi, st[3 * t + 1])
        nvalid += Int(st[3 * t + 2])
    _free(Int(st))
    m.nvalid = nvalid
    if nvalid == 0:
        return m^
    m.lo = lo
    m.hi = hi
    var span_u = UInt64(hi) - UInt64(lo)
    if (bits or presence) and span_u < UInt64(BITMAP_MAX_RANGE):
        var nwords = (Int(span_u) + 1 + 63) // 64
        var bmw = _fill_bitmap(keys, oks, has_ok, n, lo, nwords, T)
        var distinct = 0
        if T > 1 and nwords >= 65536:
            var pc = LP(unsafe_from_address=_alloc(8 * T))

            def count_pop(t: Int) {imm}:
                var s = 0
                for w in range(_slice(nwords, t, T), _slice(nwords, t + 1, T)):
                    s += Int(pop_count(bmw[w]))
                pc[t] = Int64(s)

            par_n(count_pop, T, T)
            for t in range(T):
                distinct += Int(pc[t])
            _free(Int(pc))
        else:
            for w in range(nwords):
                distinct += Int(pop_count(bmw[w]))
        m.distinct = distinct
        if presence or distinct == nvalid:                       # (a presence-only caller does not care that a key repeats: one bit says it is there)
            m.mode = MODE_BITS
            m.span = Int(span_u) + 1
            m.unique = True
            m.presence = True
            m.bitmap = Int(bmw)
            m.bytes = 8 * nwords
            # Sparse large presence bitmap (e.g. 624 keys spanning 60M -> 7.5 MB): put an L1/L2-resident Bloom filter in front
            if 8 * nwords > 262144 and 8 * nwords > distinct * 64:
                _build_bloom(keys, oks, has_ok, n, distinct, T, m)
            return m^
        _free(Int(bmw))
    var direct = span_u < UInt64(DIRECT_MAX) and Int(span_u) + 1 <= max(DIRECT_FACTOR * nvalid, DIRECT_MIN_RANGE)
    var span = Int(span_u) + 1 if direct else 0
    if presence and direct:
        m.mode = MODE_DIRECT
        m.span = span
        m.unique = True
        m.presence = True
        var marks = IP(unsafe_from_address=_alloc(4 * span))
        m.u = Int(marks)
        m.bytes = 4 * span
        var TS = max(1, min(T, (span + 65535) // 65536))

        def clear(t: Int) {imm}:
            for d in range(_slice(span, t, TS), _slice(span, t + 1, TS)):
                marks[d] = -1

        def mark(t: Int) {imm}:
            for i in range(_slice(n, t, T), _slice(n, t + 1, T)):
                if has_ok and oks[i] == 0:
                    continue
                marks[Int(UInt64(keys[i]) - UInt64(lo))] = Int32(i) # rows of one key race to write: whichever lands, the key is marked

        par_n(clear, TS, TS)
        par_n(mark, T, T)
        return m^
    # ── the partitions: direct ones are runs of consecutive keys (a partition owns a stretch of the array), hash ones the hash's top bits
    var pshift = 0
    var P = 1
    var pbits = 0
    if direct:
        var target = max(1, 4 * T)
        while ((span + (1 << pshift) - 1) >> pshift) > target:
            pshift += 1
        P = (span + (1 << pshift) - 1) >> pshift
    else:
        while (nvalid >> pbits) > PART_ROWS and pbits < MAX_PBITS:
            pbits += 1
        P = 1 << pbits
    m.mode = MODE_DIRECT if direct else MODE_HASH
    m.span = span
    m.pbits = pbits
    var hist = LP(unsafe_from_address=_alloc(8 * T * P))
    var poff = LP(unsafe_from_address=_alloc(8 * (P + 1)))
    var prow = IP(unsafe_from_address=_alloc(4 * nvalid))
    var pkey = LP(unsafe_from_address=_alloc(8 * nvalid))
    var base_key = lo

    def histo(t: Int) {imm}:
        var h = hist + t * P
        for p in range(P):
            h[p] = 0
        for i in range(_slice(n, t, T), _slice(n, t + 1, T)):
            if has_ok and oks[i] == 0:
                continue
            h[_part_of(keys[i], direct, base_key, pshift, pbits)] += 1

    par_n(histo, T, T)
    var run = 0
    for p in range(P):
        poff[p] = Int64(run)
        for t in range(T):
            var c = Int(hist[t * P + p])
            hist[t * P + p] = Int64(run)
            run += c
    poff[P] = Int64(run)

    def scatter(t: Int) {imm}:
        var h = hist + t * P
        for i in range(_slice(n, t, T), _slice(n, t + 1, T)):
            if has_ok and oks[i] == 0:
                continue
            var k = keys[i]
            var p = _part_of(k, direct, base_key, pshift, pbits)
            var at = Int(h[p])
            h[p] = Int64(at + 1)
            prow[at] = Int32(i)
            pkey[at] = k

    par_n(scatter, T, T)
    _free(Int(hist))
    var pmax = LP(unsafe_from_address=_alloc(8 * P))
    var nt = max(1, min(T, P))
    if direct:
        _build_direct(m, prow, pkey, poff, pmax, P, pshift, nt, nvalid)
        if span >= DIRECT_FILTER_MIN and nvalid * DIRECT_FILTER_SPARSE <= span and pshift >= 3:
            _direct_filter(m, pkey, poff, P, nt)
    else:
        _build_hash(m, prow, pkey, poff, pmax, P, pbits, nt, nvalid)
    _free(Int(pmax))
    _free(Int(prow))
    _free(Int(pkey))
    _free(Int(poff))
    if not direct:
        if span_u < UInt64(BITMAP_MAX_RANGE) and nvalid >= BITMAP_MIN_KEYS:
            var nwords = (Int(span_u) + 1 + 63) // 64
            var bm_bytes = 8 * nwords
            if bm_bytes <= max(524288, nvalid * 32):
                var bmw = _fill_bitmap(keys, oks, has_ok, n, lo, nwords, T)
                m.bitmap = Int(bmw)
                m.bytes += bm_bytes
        if m.bitmap == 0:
            _build_bloom(keys, oks, has_ok, n, nvalid, T, m)
    return m^


def _direct_filter(mut m: JoinMap, pkey: LP, poff: LP, P: Int, nt: Int):
    """The presence bitmap of a sparse direct array: one bit per key of lo .. hi. A partition owns a stretch of keys that starts at a multiple of 8, so no two tasks
    write one byte."""
    var lo = m.lo
    var nbytes = (m.span + 7) // 8 + 8
    var bm = BP(unsafe_from_address=_alloc(nbytes))
    unsafe_memset_zero(bm, nbytes)

    def mark(t: Int) {imm}:
        var p = t
        while p < P:
            for idx in range(Int(poff[p]), Int(poff[p + 1])):
                var d = Int(UInt64(pkey[idx]) - UInt64(lo))
                bm[d >> 3] = bm[d >> 3] | (UInt8(1) << UInt8(d & 7))
            p += nt

    par_n(mark, nt, nt)
    m.bitmap = Int(bm)
    m.bytes += nbytes


def _build_direct(mut m: JoinMap, prow: IP, pkey: LP, poff: LP, pmax: LP, P: Int, pshift: Int, nt: Int, nvalid: Int):
    var span = m.span
    var lo = m.lo
    # Optimistic single-allocation unique pass: fills U directly with prow[idx]. If any key repeats, reuses the same buffer as S for CSR.
    var U = IP(unsafe_from_address=_alloc(4 * span))

    def try_unique(t: Int) {imm}:
        var p = t
        while p < P:
            var k0 = p << pshift
            var k1 = min(span, (p + 1) << pshift)
            for i in range(k0, k1):
                U[i] = -1
            var dup = Int64(0)
            for idx in range(Int(poff[p]), Int(poff[p + 1])):
                var d = Int(UInt64(pkey[idx]) - UInt64(lo))
                if U[d] != -1:
                    dup = 1
                    break
                U[d] = prow[idx]
            pmax[p] = dup
            p += nt

    par_n(try_unique, nt, nt)
    var any_dup = False
    for p in range(P):
        if pmax[p] != 0:
            any_dup = True
            break
    if not any_dup:
        m.unique = True
        m.maxrep = 1
        m.u = Int(U)
        m.bytes += 4 * span
        return

    # Repeated keys: reuse U as S (counts -> CSR end offsets)
    var S = U

    def count(t: Int) {imm}:
        var p = t
        while p < P:
            var k0 = p << pshift
            var k1 = min(span, (p + 1) << pshift)
            for i in range(k0, k1):
                S[i] = 0
            var mx = Int32(0)
            for idx in range(Int(poff[p]), Int(poff[p + 1])):
                var d = Int(UInt64(pkey[idx]) - UInt64(lo))
                var c = S[d] + 1
                S[d] = c
                mx = max(mx, c)
            pmax[p] = Int64(mx)
            p += nt

    par_n(count, nt, nt)
    var most = Int64(0)
    for p in range(P):
        most = max(most, pmax[p])
    m.maxrep = max(Int(most), 1)
    m.unique = False
    var R = IP(unsafe_from_address=_alloc(4 * nvalid))

    def fill_s(t: Int) {imm}:
        var p = t
        while p < P:
            var k0 = p << pshift
            var k1 = min(span, (p + 1) << pshift)
            var run = Int32(Int(poff[p]))
            for i in range(k0, k1):                                   # the counts become start offsets ...
                var c = S[i]
                S[i] = run
                run += c
            for idx in range(Int(poff[p]), Int(poff[p + 1])):         # ... the rows are placed in build order, the offsets walk to the ends
                var d = Int(UInt64(pkey[idx]) - UInt64(lo))
                var at = S[d]
                R[Int(at)] = prow[idx]
                S[d] = at + 1
            p += nt

    par_n(fill_s, nt, nt)
    m.s = Int(S)
    m.r = Int(R)
    m.bytes += 4 * span + 4 * nvalid


def _build_hash(mut m: JoinMap, prow: IP, pkey: LP, poff: LP, pmax: LP, P: Int, pbits: Int, nt: Int, nvalid: Int):
    var eoff = LP(unsafe_from_address=_alloc(8 * (P + 1)))
    var total = 0
    for p in range(P):
        var rows = Int(poff[p + 1] - poff[p])
        var cap = 4
        while cap < 2 * rows:
            cap *= 2
        eoff[p] = Int64(total)
        total += cap
    eoff[P] = Int64(total)
    var ent = Int(_alloc(16 * total))

    def count(t: Int) {imm}:
        var p = t
        while p < P:
            var e0 = Int(eoff[p])
            var cap = Int(eoff[p + 1]) - e0
            var mask = UInt64(cap - 1)
            var tab = ent + 16 * e0
            unsafe_memset_zero(BP(unsafe_from_address=tab), 16 * cap)
            var mx = Int32(0)
            for idx in range(Int(poff[p]), Int(poff[p + 1])):
                var k = pkey[idx]
                var i = Int(_mix(UInt64(k)) & mask)
                while True:
                    var e = tab + 16 * i
                    var cnt = IP(unsafe_from_address=e + 8)
                    if cnt[0] == 0:
                        LP(unsafe_from_address=e)[0] = k
                        cnt[0] = 1
                        IP(unsafe_from_address=e + 12)[0] = prow[idx] # store row on first insert: eliminates second pass when keys are unique
                        mx = max(mx, Int32(1))
                        break
                    if LP(unsafe_from_address=e)[0] == k:
                        cnt[0] += 1
                        mx = max(mx, cnt[0])
                        break
                    i = Int(UInt64(i + 1) & mask)
            pmax[p] = Int64(mx)
            p += nt

    par_n(count, nt, nt)
    var most = Int64(0)
    for p in range(P):
        most = max(most, pmax[p])
    m.maxrep = max(Int(most), 1)
    m.ent = ent
    m.eoff = Int(eoff)
    m.bytes += 16 * total + 8 * (P + 1)
    if most <= 1:
        m.unique = True
        return
    m.unique = False
    var R = IP(unsafe_from_address=_alloc(4 * nvalid))

    def place(t: Int) {imm}:
        var p = t
        while p < P:
            var e0 = Int(eoff[p])
            var cap = Int(eoff[p + 1]) - e0
            var mask = UInt64(cap - 1)
            var tab = ent + 16 * e0
            var run = Int32(Int(poff[p]))
            for i in range(cap):                                      # row lists laid out in slot order
                var c = IP(unsafe_from_address=tab + 16 * i + 8)[0]
                if c > 0:
                    IP(unsafe_from_address=tab + 16 * i + 12)[0] = run
                    run += c
            for idx in range(Int(poff[p]), Int(poff[p + 1])):
                var k = pkey[idx]
                var i = Int(_mix(UInt64(k)) & mask)
                while LP(unsafe_from_address=tab + 16 * i)[0] != k or IP(unsafe_from_address=tab + 16 * i + 8)[0] == 0:
                    i = Int(UInt64(i + 1) & mask)
                var sp = IP(unsafe_from_address=tab + 16 * i + 12)
                R[Int(sp[0])] = prow[idx]
                sp[0] += 1
            for i in range(cap):                                      # the cursors walked to the ends: back to the starts
                var c = IP(unsafe_from_address=tab + 16 * i + 8)[0]
                if c > 0:
                    IP(unsafe_from_address=tab + 16 * i + 12)[0] -= c
            p += nt

    par_n(place, nt, nt)
    m.r = Int(R)
    m.bytes += 4 * nvalid


# ── probe helpers ────────────────────────────────────────────────────────────────────────────────────

@always_inline
def _hash_entry_h(ent: Int, eoff: LP, pbits: Int, k: Int64, h: UInt64) -> Int:
    """The address of key k's entry given its precomputed hash `h`, 0 if there is none."""
    var p = Int(h >> UInt64(64 - pbits)) if pbits > 0 else 0
    var e0 = Int(eoff[p])
    var mask = UInt64(Int(eoff[p + 1]) - e0 - 1)
    var tab = ent + 16 * e0
    var i = Int(h & mask)
    while True:
        var e = tab + 16 * i
        if IP(unsafe_from_address=e + 8)[0] == 0:
            return 0
        if LP(unsafe_from_address=e)[0] == k:
            return e
        i = Int(UInt64(i + 1) & mask)


@always_inline
def _hash_entry(ent: Int, eoff: LP, pbits: Int, k: Int64) -> Int:
    return _hash_entry_h(ent, eoff, pbits, k, _mix(UInt64(k)))


@always_inline
def _has_bit(bm: BP, d: Int) -> Bool:
    return ((bm[d >> 3] >> UInt8(d & 7)) & 1) != 0


@always_inline
def _prefetch_key(m_mode: Int, lo: Int64, span_u: UInt64, unique: Bool, u: Int, s: Int, ent: Int, eoff: LP, pbits: Int, bitmap: Int, bloom: Int, bmask: UInt64, k: Int64):
    """Brings the table line of key k toward the cache."""
    var du = UInt64(k) - UInt64(lo)
    if du > span_u:
        return
    if m_mode == MODE_BITS:
        if bloom != 0:
            if not _has_bloom(UP(unsafe_from_address=bloom), bmask, _mix(UInt64(k))):
                return
        _prefetch(bitmap + (Int(du) >> 3))
        return
    if bitmap != 0 and not _has_bit(BP(unsafe_from_address=bitmap), Int(du)):
        return
    if m_mode == MODE_DIRECT:
        _prefetch((u if unique else s) + 4 * Int(du))
        return
    var h = _mix(UInt64(k))
    if bloom != 0 and not _has_bloom(UP(unsafe_from_address=bloom), bmask, h):
        return
    var p = Int(h >> UInt64(64 - pbits)) if pbits > 0 else 0
    var e0 = Int(eoff[p])
    var mask = UInt64(Int(eoff[p + 1]) - e0 - 1)
    _prefetch(ent + 16 * (e0 + Int(h & mask)))


@always_inline
def _match(mode: Int, unique: Bool, lo: Int64, span_u: UInt64, u: Int, s: Int, ent: Int, eoff: LP, pbits: Int, bitmap: Int, bloom: Int, bmask: UInt64, k: Int64,
           mut start: Int, mut count: Int):
    """Where key k's build rows are: `count` of them (0: none), the one row `start` of a unique map, or the first in `r` of a repeated one."""
    count = 0
    start = 0
    var du = UInt64(k) - UInt64(lo)
    if du > span_u:
        return
    if mode == MODE_BITS:
        if bloom != 0 and not _has_bloom(UP(unsafe_from_address=bloom), bmask, _mix(UInt64(k))):
            return
        if _has_bit(BP(unsafe_from_address=bitmap), Int(du)):
            count = 1
        return
    if bitmap != 0 and not _has_bit(BP(unsafe_from_address=bitmap), Int(du)):
        return
    if mode == MODE_DIRECT:
        var d = Int(du)
        if unique:
            var b = IP(unsafe_from_address=u)[d]
            if b >= 0:
                start = Int(b)
                count = 1
            return
        var sp = IP(unsafe_from_address=s)
        var e = Int(sp[d])
        var b0 = Int(sp[d - 1]) if d > 0 else 0
        start = b0
        count = e - b0
        return
    var h = _mix(UInt64(k))
    if bloom != 0 and not _has_bloom(UP(unsafe_from_address=bloom), bmask, h):
        return
    var e = _hash_entry_h(ent, eoff, pbits, k, h)
    if e != 0:
        start = Int(IP(unsafe_from_address=e + 12)[0])
        count = 1 if unique else Int(IP(unsafe_from_address=e + 8)[0])


@always_inline
def _lookup(mode: Int, unique: Bool, lo: Int64, span_u: UInt64, u: Int, s: Int, ent: Int, eoff: LP, pbits: Int, bitmap: Int, bloom: Int, bmask: UInt64, k: Int64,
            mut start: Int, mut count: Int):
    """`_match`, and nothing found in an empty map."""
    if mode == MODE_EMPTY:
        start = 0
        count = 0
        return
    _match(mode, unique, lo, span_u, u, s, ent, eoff, pbits, bitmap, bloom, bmask, k, start, count)


@always_inline
def _keep(fmode: Int, usable: Bool, present: Bool) -> Bool:
    if fmode == PM_SEMI:
        return present
    if fmode == PM_ANTI:
        return not present
    if fmode == PM_ANTI_NA:
        return usable and not present
    return False


# ── standalone probes ────────────────────────────────────────────────────────────────────────────────

def hj_probe_unique(m: JoinMap, keys_a: Int, ok_a: Int, n: Int, out_a: Int, threads: Int):
    """out[i] = the build row whose key is keys[i], or -1 (a map built with unique keys)."""
    var out = IP(unsafe_from_address=out_a)
    if m.mode == MODE_EMPTY:
        for i in range(n):
            out[i] = -1
        return
    var T = max(1, min(threads if threads > 0 else core_count(), (n + 16383) // 16384))
    var keys = LP(unsafe_from_address=keys_a)
    var has_ok = ok_a != 0
    var oks = BP(unsafe_from_address=ok_a)
    var mode = m.mode
    var lo = m.lo
    var span_u = UInt64(m.hi) - UInt64(m.lo)
    var u = m.u
    var ent = m.ent
    var eoff = LP(unsafe_from_address=m.eoff)
    var pbits = m.pbits
    var bitmap = m.bitmap
    var bloom = m.bloom
    var bmask = m.bmask

    def work(t: Int) {imm}:
        var i = _slice(n, t, T)
        var end = _slice(n, t + 1, T)
        var bm = BP(unsafe_from_address=bitmap)
        var bl = UP(unsafe_from_address=bloom)
        var up = IP(unsafe_from_address=u)
        var hashes = SIMD[DType.uint64, GROUP](0)
        while i < end:
            var g = min(GROUP, end - i)
            var hit_mask = UInt16(0)
            if mode == MODE_BITS:
                if bloom != 0:
                    for j in range(g):
                        if (not has_ok) or oks[i + j] != 0:
                            var k = keys[i + j]
                            var du = UInt64(k) - UInt64(lo)
                            if du <= span_u and _has_bloom(bl, bmask, _mix(UInt64(k))):
                                hit_mask |= UInt16(1) << UInt16(j)
                                _prefetch(bitmap + (Int(du) >> 3))
                    for j in range(g):
                        var r = Int32(-1)
                        if ((hit_mask >> UInt16(j)) & 1) != 0:
                            if _has_bit(bm, Int(UInt64(keys[i + j]) - UInt64(lo))):
                                r = 0
                        out[i + j] = r
                else:
                    for j in range(g):
                        if (not has_ok) or oks[i + j] != 0:
                            var du = UInt64(keys[i + j]) - UInt64(lo)
                            if du <= span_u:
                                hit_mask |= UInt16(1) << UInt16(j)
                                _prefetch(bitmap + (Int(du) >> 3))
                    for j in range(g):
                        var r = Int32(-1)
                        if ((hit_mask >> UInt16(j)) & 1) != 0:
                            if _has_bit(bm, Int(UInt64(keys[i + j]) - UInt64(lo))):
                                r = 0
                        out[i + j] = r
            elif mode == MODE_DIRECT:
                for j in range(g):
                    if (not has_ok) or oks[i + j] != 0:
                        var du = UInt64(keys[i + j]) - UInt64(lo)
                        if du <= span_u:
                            var d = Int(du)
                            if bitmap == 0 or _has_bit(bm, d):
                                hit_mask |= UInt16(1) << UInt16(j)
                                _prefetch(u + 4 * d)
                for j in range(g):
                    var r = Int32(-1)
                    if ((hit_mask >> UInt16(j)) & 1) != 0:
                        r = up[Int(UInt64(keys[i + j]) - UInt64(lo))]
                    out[i + j] = r
            else:
                if bloom != 0 and bmask >= 32767:
                    for j in range(g):
                        if (not has_ok) or oks[i + j] != 0:
                            var k = keys[i + j]
                            if UInt64(k) - UInt64(lo) <= span_u:
                                var h = _mix(UInt64(k))
                                hashes[j] = h
                                hit_mask |= UInt16(1) << UInt16(j)
                                _prefetch(bloom + 8 * Int((h >> 18) & bmask))
                    var hmask2 = UInt16(0)
                    for j in range(g):
                        if ((hit_mask >> UInt16(j)) & 1) != 0:
                            var h = hashes[j]
                            if _has_bloom(bl, bmask, h):
                                hmask2 |= UInt16(1) << UInt16(j)
                                var p = Int(h >> UInt64(64 - pbits)) if pbits > 0 else 0
                                var e0 = Int(eoff[p])
                                var mask = UInt64(Int(eoff[p + 1]) - e0 - 1)
                                _prefetch(ent + 16 * (e0 + Int(h & mask)))
                    hit_mask = hmask2
                else:
                    for j in range(g):
                        if (not has_ok) or oks[i + j] != 0:
                            var k = keys[i + j]
                            var du = UInt64(k) - UInt64(lo)
                            if du <= span_u:
                                if bitmap != 0 and not _has_bit(bm, Int(du)):
                                    continue
                                var h = _mix(UInt64(k))
                                if bloom != 0 and not _has_bloom(bl, bmask, h):
                                    continue
                                hashes[j] = h
                                hit_mask |= UInt16(1) << UInt16(j)
                                var p = Int(h >> UInt64(64 - pbits)) if pbits > 0 else 0
                                var e0 = Int(eoff[p])
                                var mask = UInt64(Int(eoff[p + 1]) - e0 - 1)
                                _prefetch(ent + 16 * (e0 + Int(h & mask)))
                for j in range(g):
                    var r = Int32(-1)
                    if ((hit_mask >> UInt16(j)) & 1) != 0:
                        var e = _hash_entry_h(ent, eoff, pbits, keys[i + j], hashes[j])
                        if e != 0:
                            r = IP(unsafe_from_address=e + 12)[0]
                    out[i + j] = r
            i += g

    par_n(work, T, T)


def _free_slabs(head: LP, T: Int):
    for t in range(T):
        var s = Int(head[t])
        while s != 0:
            var nxt = Int(LP(unsafe_from_address=s)[0])
            _free(s)
            s = nxt


def hj_probe_pairs(m: JoinMap, keys_a: Int, ok_a: Int, n: Int, threads: Int, budget_rows: Int, out_a: Int, outer: Bool = False, key_dt: Int32 = 1) -> Int:
    """Every (probe row, build row) pair, in probe-row order. `out` (4 words): [0] the number of pairs, [1] address of Int32 probe rows,
    [2] address of Int32 build rows (both from `_alloc`: release with `hj_release`; both are 0, nothing to release, when there are no pairs). Returns 0, or E_BUDGET when the pairs would pass
    `budget_rows` (nothing is allocated, out[0] says how many there would be). `outer`: a probe row with no partner (or no usable key) is
    one pair whose build row is -1 (a LEFT join's unmatched row)."""
    var lo = key_dt & 255
    if lo == 0:
        return _hj_probe_pairs_t[DType.int32](m, keys_a, ok_a, n, threads, budget_rows, out_a, outer)
    if lo == 4:
        return _hj_probe_pairs_t[DType.uint8](m, keys_a, ok_a, n, threads, budget_rows, out_a, outer)
    return _hj_probe_pairs_t[DType.int64](m, keys_a, ok_a, n, threads, budget_rows, out_a, outer)


def _hj_probe_pairs_t[KT: DType](m: JoinMap, keys_a: Int, ok_a: Int, n: Int, threads: Int, budget_rows: Int, out_a: Int, outer: Bool = False) -> Int:
    var out = LP(unsafe_from_address=out_a)
    out[0] = 0
    out[1] = 0
    out[2] = 0
    if n <= 0 or (m.mode == MODE_EMPTY and not outer):
        return 0
    var T = max(1, min(threads if threads > 0 else core_count(), (n + 16383) // 16384))
    if m.mode == MODE_EMPTY:
        out[0] = Int64(n)
        if n > budget_rows:
            return E_BUDGET
        var pr = IP(unsafe_from_address=_alloc(4 * n))
        var br = IP(unsafe_from_address=_alloc(4 * n))

        def fill_empty(t: Int) {imm}:
            for i in range(_slice(n, t, T), _slice(n, t + 1, T)):
                pr[i] = Int32(i)
                br[i] = -1

        par_n(fill_empty, T, T)
        out[1] = Int64(Int(pr))
        out[2] = Int64(Int(br))
        return 0

    var keys = _KeyPtr[KT](keys_a)
    var has_ok = ok_a != 0
    var oks = BP(unsafe_from_address=ok_a)
    var mode = m.mode
    var lo = m.lo
    var span_u = UInt64(m.hi) - UInt64(m.lo)
    var u = m.u
    var s = m.s
    var r = IP(unsafe_from_address=m.r)
    var ent = m.ent
    var eoff = LP(unsafe_from_address=m.eoff)
    var pbits = m.pbits
    var bitmap = m.bitmap
    var bloom = m.bloom
    var bmask = m.bmask
    var uniq = m.unique
    var totals = LP(unsafe_from_address=_alloc(8 * (T + 1)))
    var head = LP(unsafe_from_address=_alloc(8 * T))
    var g_state = LP(unsafe_from_address=_alloc(16))                 # [0] atomic total emitted, [1] over_budget flag
    g_state[0] = 0
    g_state[1] = 0

    def probe_pass(t: Int) {imm}:
        var total = 0
        var first_slab = 0
        var tail_slab = 0
        var cur_cnt = 0
        var cur_cap = 0
        var cur_pr = IP(unsafe_from_address=Int(head))
        var cur_br = IP(unsafe_from_address=Int(head))
        var over = False
        var bm = BP(unsafe_from_address=bitmap)
        var bl = UP(unsafe_from_address=bloom)
        var up = IP(unsafe_from_address=u)
        var sp = IP(unsafe_from_address=s)
        var hashes = SIMD[DType.uint64, GROUP](0)

        @always_inline
        def ensure_slab() capturing:
            if cur_cnt < cur_cap:
                return
            if tail_slab != 0:
                LP(unsafe_from_address=tail_slab)[1] = Int64(cur_cnt)
                var prev = Int(_fetch_add_i64(g_state, Int64(cur_cnt)))
                if prev + cur_cnt > budget_rows:
                    g_state[1] = 1
                    over = True
                    return
            if g_state[1] != 0 or total > budget_rows:
                over = True
                return
            var ncap = min(max(cur_cap * 2, SLAB_INIT_CAP), SLAB_MAX_CAP)
            var nb = _alloc(24 + 8 * ncap)
            var hdr = LP(unsafe_from_address=nb)
            hdr[0] = 0
            hdr[1] = 0
            hdr[2] = Int64(ncap)
            if tail_slab != 0:
                LP(unsafe_from_address=tail_slab)[0] = Int64(nb)
            else:
                first_slab = nb
            tail_slab = nb
            cur_cnt = 0
            cur_cap = ncap
            cur_pr = IP(unsafe_from_address=nb + 24)
            cur_br = IP(unsafe_from_address=nb + 24 + 4 * ncap)

        @always_inline
        def emit_one(prow_i: Int32, brow_i: Int32) capturing:
            total += 1
            if over:
                return
            if total > budget_rows:
                g_state[1] = 1
                over = True
                return
            if cur_cnt == cur_cap:
                ensure_slab()
                if over:
                    return
            cur_pr[cur_cnt] = prow_i
            cur_br[cur_cnt] = brow_i
            cur_cnt += 1

        @always_inline
        def emit_many(prow_i: Int32, st: Int, c: Int) capturing:
            total += c
            if over:
                return
            if total > budget_rows:
                g_state[1] = 1
                over = True
                return
            var q = 0
            while q < c:
                if cur_cnt == cur_cap:
                    ensure_slab()
                    if over:
                        return
                var take = min(c - q, cur_cap - cur_cnt)
                for z in range(take):
                    cur_pr[cur_cnt + z] = prow_i
                    cur_br[cur_cnt + z] = r[st + q + z]
                cur_cnt += take
                q += take

        var i = _slice(n, t, T)
        var end = _slice(n, t + 1, T)
        while i < end:
            var g = min(GROUP, end - i)
            var hit_mask = UInt16(0)
            if mode == MODE_BITS:
                if bloom != 0:
                    for j in range(g):
                        if (not has_ok) or oks[i + j] != 0:
                            var k = keys[i + j]
                            var du = UInt64(k) - UInt64(lo)
                            if du <= span_u and _has_bloom(bl, bmask, _mix(UInt64(k))):
                                hit_mask |= UInt16(1) << UInt16(j)
                                _prefetch(bitmap + (Int(du) >> 3))
                else:
                    for j in range(g):
                        if (not has_ok) or oks[i + j] != 0:
                            var du = UInt64(keys[i + j]) - UInt64(lo)
                            if du <= span_u:
                                hit_mask |= UInt16(1) << UInt16(j)
                                _prefetch(bitmap + (Int(du) >> 3))
                if hit_mask != 0 or outer:
                    for j in range(g):
                        var hit = False
                        if ((hit_mask >> UInt16(j)) & 1) != 0:
                            hit = _has_bit(bm, Int(UInt64(keys[i + j]) - UInt64(lo)))
                        if hit:
                            emit_one(Int32(i + j), 0)
                        elif outer:
                            emit_one(Int32(i + j), -1)
            elif mode == MODE_DIRECT:
                for j in range(g):
                    if (not has_ok) or oks[i + j] != 0:
                        var du = UInt64(keys[i + j]) - UInt64(lo)
                        if du <= span_u:
                            var d = Int(du)
                            if bitmap == 0 or _has_bit(bm, d):
                                hit_mask |= UInt16(1) << UInt16(j)
                                _prefetch((u if uniq else s) + 4 * d)
                if hit_mask != 0 or outer:
                    for j in range(g):
                        if ((hit_mask >> UInt16(j)) & 1) != 0:
                            var d = Int(UInt64(keys[i + j]) - UInt64(lo))
                            if uniq:
                                var b = up[d]
                                if b >= 0:
                                    emit_one(Int32(i + j), b)
                                elif outer:
                                    emit_one(Int32(i + j), -1)
                            else:
                                var e = Int(sp[d])
                                var b0 = Int(sp[d - 1]) if d > 0 else 0
                                var c = e - b0
                                if c > 0:
                                    emit_many(Int32(i + j), b0, c)
                                elif outer:
                                    emit_one(Int32(i + j), -1)
                        elif outer:
                            emit_one(Int32(i + j), -1)
            else:
                # MODE_HASH
                if bloom != 0 and bmask >= 32767:
                    for j in range(g):
                        if (not has_ok) or oks[i + j] != 0:
                            var k = keys[i + j]
                            if UInt64(k) - UInt64(lo) <= span_u:
                                var h = _mix(UInt64(k))
                                hashes[j] = h
                                hit_mask |= UInt16(1) << UInt16(j)
                                _prefetch(bloom + 8 * Int((h >> 18) & bmask))
                    var hmask2 = UInt16(0)
                    for j in range(g):
                        if ((hit_mask >> UInt16(j)) & 1) != 0:
                            var h = hashes[j]
                            if _has_bloom(bl, bmask, h):
                                hmask2 |= UInt16(1) << UInt16(j)
                                var p = Int(h >> UInt64(64 - pbits)) if pbits > 0 else 0
                                var e0 = Int(eoff[p])
                                var mask = UInt64(Int(eoff[p + 1]) - e0 - 1)
                                _prefetch(ent + 16 * (e0 + Int(h & mask)))
                    hit_mask = hmask2
                else:
                    for j in range(g):
                        if (not has_ok) or oks[i + j] != 0:
                            var k = keys[i + j]
                            var du = UInt64(k) - UInt64(lo)
                            if du <= span_u:
                                if bitmap != 0 and not _has_bit(bm, Int(du)):
                                    continue
                                var h = _mix(UInt64(k))
                                if bloom != 0 and not _has_bloom(bl, bmask, h):
                                    continue
                                hashes[j] = h
                                hit_mask |= UInt16(1) << UInt16(j)
                                var p = Int(h >> UInt64(64 - pbits)) if pbits > 0 else 0
                                var e0 = Int(eoff[p])
                                var mask = UInt64(Int(eoff[p + 1]) - e0 - 1)
                                _prefetch(ent + 16 * (e0 + Int(h & mask)))
                if hit_mask != 0 or outer:
                    for j in range(g):
                        if ((hit_mask >> UInt16(j)) & 1) != 0:
                            var e = _hash_entry_h(ent, eoff, pbits, keys[i + j], hashes[j])
                            if e != 0:
                                if uniq:
                                    emit_one(Int32(i + j), IP(unsafe_from_address=e + 12)[0])
                                else:
                                    var st = Int(IP(unsafe_from_address=e + 12)[0])
                                    var c = Int(IP(unsafe_from_address=e + 8)[0])
                                    emit_many(Int32(i + j), st, c)
                            elif outer:
                                emit_one(Int32(i + j), -1)
                        elif outer:
                            emit_one(Int32(i + j), -1)
            i += g

        if tail_slab != 0:
            LP(unsafe_from_address=tail_slab)[1] = Int64(cur_cnt)
        head[t] = Int64(first_slab)
        totals[t] = Int64(total)

    par_n(probe_pass, T, T)
    var all = 0
    for t in range(T):
        var c = Int(totals[t])
        totals[t] = Int64(all)
        all += c
    out[0] = Int64(all)
    if all > budget_rows:
        _free_slabs(head, T)
        _free(Int(head))
        _free(Int(totals))
        _free(Int(g_state))
        return E_BUDGET
    if all == 0:
        _free_slabs(head, T)
        _free(Int(head))
        _free(Int(totals))
        _free(Int(g_state))
        return 0

    var pr = IP(unsafe_from_address=_alloc(4 * all))
    var br = IP(unsafe_from_address=_alloc(4 * all))

    def copy_slabs(t: Int) {imm}:
        var at = Int(totals[t])
        var slab = Int(head[t])
        while slab != 0:
            var hdr = LP(unsafe_from_address=slab)
            var nxt = Int(hdr[0])
            var cnt = Int(hdr[1])
            var cap = Int(hdr[2])
            if cnt > 0:
                unsafe_memcpy(dest=pr + at, src=IP(unsafe_from_address=slab + 24), count=cnt)
                unsafe_memcpy(dest=br + at, src=IP(unsafe_from_address=slab + 24 + 4 * cap), count=cnt)
                at += cnt
            _free(slab)
            slab = nxt

    par_n(copy_slabs, T, T)
    _free(Int(head))
    _free(Int(totals))
    _free(Int(g_state))
    out[1] = Int64(Int(pr))
    out[2] = Int64(Int(br))
    return 0


def hj_probe_select(m: JoinMap, keys_a: Int, ok_a: Int, n: Int, threads: Int, fmode: Int, out_a: Int, key_dt: Int32 = 1) -> Int:
    """The probe rows that pass a presence filter (`PM_SEMI`, `PM_ANTI`, `PM_ANTI_NA`, `PM_NONE`), in row order; the map may hold repeated keys
    (only whether a key is present matters). `out` (2 words): [0] how many, [1] the address of an Int32 array of them (from `_alloc`: release
    with `hj_release`; 0 when none). Returns 0."""
    var lo = key_dt & 255
    if lo == 0:
        return _hj_probe_select_t[DType.int32](m, keys_a, ok_a, n, threads, fmode, out_a)
    if lo == 4:
        return _hj_probe_select_t[DType.uint8](m, keys_a, ok_a, n, threads, fmode, out_a)
    return _hj_probe_select_t[DType.int64](m, keys_a, ok_a, n, threads, fmode, out_a)


def _hj_probe_select_t[KT: DType](m: JoinMap, keys_a: Int, ok_a: Int, n: Int, threads: Int, fmode: Int, out_a: Int) -> Int:
    var out = LP(unsafe_from_address=out_a)
    out[0] = 0
    out[1] = 0
    if n <= 0 or fmode == PM_NONE:
        return 0
    var T = max(1, min(threads if threads > 0 else core_count(), (n + 16383) // 16384))
    var has_ok = ok_a != 0
    var oks = BP(unsafe_from_address=ok_a)
    if m.mode == MODE_EMPTY:
        if fmode == PM_SEMI:
            return 0
        if fmode == PM_ANTI or not has_ok:
            var rows_a = _alloc(4 * n)
            var rows = IP(unsafe_from_address=rows_a)

            def fill_all(t: Int) {imm}:
                for i in range(_slice(n, t, T), _slice(n, t + 1, T)):
                    rows[i] = Int32(i)

            par_n(fill_all, T, T)
            out[0] = Int64(n)
            out[1] = Int64(rows_a)
            return 0

    var keys = _KeyPtr[KT](keys_a)
    var mode = m.mode
    var lo = m.lo
    var span_u = UInt64(m.hi) - UInt64(m.lo)
    var u = m.u
    var s = m.s
    var ent = m.ent
    var eoff = LP(unsafe_from_address=m.eoff)
    var pbits = m.pbits
    var bitmap = m.bitmap
    var bloom = m.bloom
    var bmask = m.bmask
    var uniq = m.unique
    var totals = LP(unsafe_from_address=_alloc(8 * (T + 1)))
    var head = LP(unsafe_from_address=_alloc(8 * T))

    def probe_pass(t: Int) {imm}:
        var total = 0
        var first_slab = 0
        var tail_slab = 0
        var cur_cnt = 0
        var cur_cap = 0
        var cur_rows = IP(unsafe_from_address=Int(head))
        var bm = BP(unsafe_from_address=bitmap)
        var bl = UP(unsafe_from_address=bloom)
        var up = IP(unsafe_from_address=u)
        var sp = IP(unsafe_from_address=s)
        var hashes = SIMD[DType.uint64, GROUP](0)

        @always_inline
        def emit(row_i: Int32) capturing:
            if cur_cnt == cur_cap:
                if tail_slab != 0:
                    LP(unsafe_from_address=tail_slab)[1] = Int64(cur_cnt)
                var ncap = min(max(cur_cap * 2, SLAB_INIT_CAP), SLAB_MAX_CAP)
                var nb = _alloc(24 + 4 * ncap)
                var hdr = LP(unsafe_from_address=nb)
                hdr[0] = 0
                hdr[1] = 0
                hdr[2] = Int64(ncap)
                if tail_slab != 0:
                    LP(unsafe_from_address=tail_slab)[0] = Int64(nb)
                else:
                    first_slab = nb
                tail_slab = nb
                cur_cnt = 0
                cur_cap = ncap
                cur_rows = IP(unsafe_from_address=nb + 24)
            cur_rows[cur_cnt] = row_i
            cur_cnt += 1
            total += 1

        var i = _slice(n, t, T)
        var end = _slice(n, t + 1, T)
        if mode == MODE_EMPTY:
            # PM_ANTI_NA with has_ok == True
            for q in range(i, end):
                if oks[q] != 0:
                    emit(Int32(q))
        else:
            while i < end:
                var g = min(GROUP, end - i)
                var hit_mask = UInt16(0)
                if mode == MODE_BITS:
                    if bloom != 0:
                        for j in range(g):
                            if (not has_ok) or oks[i + j] != 0:
                                var k = keys[i + j]
                                var du = UInt64(k) - UInt64(lo)
                                if du <= span_u and _has_bloom(bl, bmask, _mix(UInt64(k))):
                                    hit_mask |= UInt16(1) << UInt16(j)
                                    _prefetch(bitmap + (Int(du) >> 3))
                    else:
                        for j in range(g):
                            if (not has_ok) or oks[i + j] != 0:
                                var du = UInt64(keys[i + j]) - UInt64(lo)
                                if du <= span_u:
                                    hit_mask |= UInt16(1) << UInt16(j)
                                    _prefetch(bitmap + (Int(du) >> 3))
                    if hit_mask == 0:
                        if fmode == PM_ANTI:
                            for j in range(g):
                                emit(Int32(i + j))
                        elif fmode == PM_ANTI_NA:
                            for j in range(g):
                                if (not has_ok) or oks[i + j] != 0:
                                    emit(Int32(i + j))
                    else:
                        for j in range(g):
                            var usable = (not has_ok) or oks[i + j] != 0
                            var present = False
                            if ((hit_mask >> UInt16(j)) & 1) != 0:
                                present = _has_bit(bm, Int(UInt64(keys[i + j]) - UInt64(lo)))
                            if _keep(fmode, usable, present):
                                emit(Int32(i + j))
                elif mode == MODE_DIRECT:
                    for j in range(g):
                        if (not has_ok) or oks[i + j] != 0:
                            var du = UInt64(keys[i + j]) - UInt64(lo)
                            if du <= span_u:
                                var d = Int(du)
                                if bitmap == 0 or _has_bit(bm, d):
                                    hit_mask |= UInt16(1) << UInt16(j)
                                    _prefetch((u if uniq else s) + 4 * d)
                    if hit_mask == 0:
                        if fmode == PM_ANTI:
                            for j in range(g):
                                emit(Int32(i + j))
                        elif fmode == PM_ANTI_NA:
                            for j in range(g):
                                if (not has_ok) or oks[i + j] != 0:
                                    emit(Int32(i + j))
                    else:
                        for j in range(g):
                            var usable = (not has_ok) or oks[i + j] != 0
                            var present = False
                            if ((hit_mask >> UInt16(j)) & 1) != 0:
                                var d = Int(UInt64(keys[i + j]) - UInt64(lo))
                                if uniq:
                                    present = up[d] >= 0
                                else:
                                    var b0 = Int(sp[d - 1]) if d > 0 else 0
                                    present = Int(sp[d]) > b0
                            if _keep(fmode, usable, present):
                                emit(Int32(i + j))
                else:
                    # MODE_HASH
                    if bloom != 0 and bmask >= 32767:
                        for j in range(g):
                            if (not has_ok) or oks[i + j] != 0:
                                var k = keys[i + j]
                                if UInt64(k) - UInt64(lo) <= span_u:
                                    var h = _mix(UInt64(k))
                                    hashes[j] = h
                                    hit_mask |= UInt16(1) << UInt16(j)
                                    _prefetch(bloom + 8 * Int((h >> 18) & bmask))
                        var hmask2 = UInt16(0)
                        for j in range(g):
                            if ((hit_mask >> UInt16(j)) & 1) != 0:
                                var h = hashes[j]
                                if _has_bloom(bl, bmask, h):
                                    hmask2 |= UInt16(1) << UInt16(j)
                                    var p = Int(h >> UInt64(64 - pbits)) if pbits > 0 else 0
                                    var e0 = Int(eoff[p])
                                    var mask = UInt64(Int(eoff[p + 1]) - e0 - 1)
                                    _prefetch(ent + 16 * (e0 + Int(h & mask)))
                        hit_mask = hmask2
                    else:
                        for j in range(g):
                            if (not has_ok) or oks[i + j] != 0:
                                var k = keys[i + j]
                                var du = UInt64(k) - UInt64(lo)
                                if du <= span_u:
                                    if bitmap != 0 and not _has_bit(bm, Int(du)):
                                        continue
                                    var h = _mix(UInt64(k))
                                    if bloom != 0 and not _has_bloom(bl, bmask, h):
                                        continue
                                    hashes[j] = h
                                    hit_mask |= UInt16(1) << UInt16(j)
                                    var p = Int(h >> UInt64(64 - pbits)) if pbits > 0 else 0
                                    var e0 = Int(eoff[p])
                                    var mask = UInt64(Int(eoff[p + 1]) - e0 - 1)
                                    _prefetch(ent + 16 * (e0 + Int(h & mask)))
                    if hit_mask == 0:
                        if fmode == PM_ANTI:
                            for j in range(g):
                                emit(Int32(i + j))
                        elif fmode == PM_ANTI_NA:
                            for j in range(g):
                                if (not has_ok) or oks[i + j] != 0:
                                    emit(Int32(i + j))
                    else:
                        for j in range(g):
                            var usable = (not has_ok) or oks[i + j] != 0
                            var present = False
                            if ((hit_mask >> UInt16(j)) & 1) != 0:
                                present = _hash_entry_h(ent, eoff, pbits, keys[i + j], hashes[j]) != 0
                            if _keep(fmode, usable, present):
                                emit(Int32(i + j))
                i += g

        if tail_slab != 0:
            LP(unsafe_from_address=tail_slab)[1] = Int64(cur_cnt)
        head[t] = Int64(first_slab)
        totals[t] = Int64(total)

    par_n(probe_pass, T, T)
    var all = 0
    for t in range(T):
        var c = Int(totals[t])
        totals[t] = Int64(all)
        all += c
    out[0] = Int64(all)
    if all == 0:
        _free_slabs(head, T)
        _free(Int(head))
        _free(Int(totals))
        return 0
    var rows_a = _alloc(4 * all)
    var rows = IP(unsafe_from_address=rows_a)

    def copy_slabs(t: Int) {imm}:
        var at = Int(totals[t])
        var slab = Int(head[t])
        while slab != 0:
            var hdr = LP(unsafe_from_address=slab)
            var nxt = Int(hdr[0])
            var cnt = Int(hdr[1])
            if cnt > 0:
                unsafe_memcpy(dest=rows + at, src=IP(unsafe_from_address=slab + 24), count=cnt)
                at += cnt
            _free(slab)
            slab = nxt

    par_n(copy_slabs, T, T)
    _free(Int(head))
    _free(Int(totals))
    out[1] = Int64(rows_a)
    return 0


def hj_release(addr: Int):
    """Frees an array a probe returned."""
    _free(addr)


# ── fused block probes ───────────────────────────────────────────────────────────────────────────────

def hj_probe_block(v: MapView, keys: LP, ok: BP, has_ok: Bool, i0: Int, sel: IP, nsel: Int, prow: IP, by_row: Bool = False) -> Int:
    return _hj_probe_block_t[DType.int64](v, _KeyPtr[DType.int64](Int(keys)), ok, has_ok, i0, sel, nsel, prow, by_row)


def hj_probe_block_dt(v: MapView, keys_a: Int, key_dt: Int32, ok: BP, has_ok: Bool, i0: Int, sel: IP, nsel: Int, prow: IP, by_row: Bool = False) -> Int:
    var lo = key_dt & 255
    if lo == 0:
        return _hj_probe_block_t[DType.int32](v, _KeyPtr[DType.int32](keys_a), ok, has_ok, i0, sel, nsel, prow, by_row)
    if lo == 4:
        return _hj_probe_block_t[DType.uint8](v, _KeyPtr[DType.uint8](keys_a), ok, has_ok, i0, sel, nsel, prow, by_row)
    return _hj_probe_block_t[DType.int64](v, _KeyPtr[DType.int64](keys_a), ok, has_ok, i0, sel, nsel, prow, by_row)


def _hj_probe_block_t[KT: DType](v: MapView, keys: _KeyPtr[KT], ok: BP, has_ok: Bool, i0: Int, sel: IP, nsel: Int, prow: IP, by_row: Bool = False) -> Int:
    """The fused form (a map with unique keys): for the block rows `sel[0..nsel)` (row = i0 + sel[j]) look the key up; rows with a partner stay
    in `sel` (compacted in place, in order) and `prow[q]` is the partner's build row of the q-th kept row (`by_row`: of the row `sel[q]`, so a later
    probe of another map may compact `sel` again without moving this one: a star of dimensions probed one after the other). Returns how many are kept."""
    var mode = v.mode
    if mode == MODE_EMPTY or nsel <= 0:
        return 0
    var lo = v.lo
    var span_u = UInt64(v.hi) - UInt64(v.lo)
    var u = v.u
    var ent = v.ent
    var eoff = LP(unsafe_from_address=v.eoff)
    var pbits = v.pbits
    var bitmap = v.bitmap
    var bloom = v.bloom
    var bmask = v.bmask
    var bm = BP(unsafe_from_address=bitmap)
    var bl = UP(unsafe_from_address=bloom)
    var up = IP(unsafe_from_address=u)
    var kept = 0
    var i = 0

    if mode == MODE_BITS:
        if bloom != 0:
            while i < nsel:
                var g = min(GROUP, nsel - i)
                var hit_mask = UInt16(0)
                for j in range(g):
                    var row = i0 + Int(sel[i + j])
                    if (not has_ok) or ok[row] != 0:
                        var k = keys[row]
                        var du = UInt64(k) - UInt64(lo)
                        if du <= span_u and _has_bloom(bl, bmask, _mix(UInt64(k))):
                            hit_mask |= UInt16(1) << UInt16(j)
                            _prefetch(bitmap + (Int(du) >> 3))
                if hit_mask != 0:
                    for j in range(g):
                        if ((hit_mask >> UInt16(j)) & 1) != 0:
                            var s0 = sel[i + j]
                            if _has_bit(bm, Int(UInt64(keys[i0 + Int(s0)]) - UInt64(lo))):
                                sel[kept] = s0
                                if by_row:
                                    prow[Int(s0)] = 0
                                else:
                                    prow[kept] = 0
                                kept += 1
                i += g
        else:
            while i < nsel:
                var g = min(GROUP, nsel - i)
                var hit_mask = UInt16(0)
                for j in range(g):
                    var row = i0 + Int(sel[i + j])
                    if (not has_ok) or ok[row] != 0:
                        var du = UInt64(keys[row]) - UInt64(lo)
                        if du <= span_u:
                            hit_mask |= UInt16(1) << UInt16(j)
                            _prefetch(bitmap + (Int(du) >> 3))
                if hit_mask != 0:
                    for j in range(g):
                        if ((hit_mask >> UInt16(j)) & 1) != 0:
                            var s0 = sel[i + j]
                            if _has_bit(bm, Int(UInt64(keys[i0 + Int(s0)]) - UInt64(lo))):
                                sel[kept] = s0
                                if by_row:
                                    prow[Int(s0)] = 0
                                else:
                                    prow[kept] = 0
                                kept += 1
                i += g
        return kept

    if mode == MODE_DIRECT:
        while i < nsel:
            var g = min(GROUP, nsel - i)
            var hit_mask = UInt16(0)
            for j in range(g):
                var row = i0 + Int(sel[i + j])
                if (not has_ok) or ok[row] != 0:
                    var du = UInt64(keys[row]) - UInt64(lo)
                    if du <= span_u:
                        var d = Int(du)
                        if bitmap == 0 or _has_bit(bm, d):
                            hit_mask |= UInt16(1) << UInt16(j)
                            _prefetch(u + 4 * d)
            if hit_mask != 0:
                for j in range(g):
                    if ((hit_mask >> UInt16(j)) & 1) != 0:
                        var s0 = sel[i + j]
                        var b = up[Int(UInt64(keys[i0 + Int(s0)]) - UInt64(lo))]
                        if b >= 0:
                            sel[kept] = s0
                            if by_row:
                                prow[Int(s0)] = b
                            else:
                                prow[kept] = b
                            kept += 1
            i += g
        return kept

    # MODE_HASH
    var hashes = SIMD[DType.uint64, GROUP](0)
    while i < nsel:
        var g = min(GROUP, nsel - i)
        var hit_mask = UInt16(0)
        if bloom != 0 and bmask >= 32767:
            for j in range(g):
                var row = i0 + Int(sel[i + j])
                if (not has_ok) or ok[row] != 0:
                    var k = keys[row]
                    if UInt64(k) - UInt64(lo) <= span_u:
                        var h = _mix(UInt64(k))
                        hashes[j] = h
                        hit_mask |= UInt16(1) << UInt16(j)
                        _prefetch(bloom + 8 * Int((h >> 18) & bmask))
            var hmask2 = UInt16(0)
            for j in range(g):
                if ((hit_mask >> UInt16(j)) & 1) != 0:
                    var h = hashes[j]
                    if _has_bloom(bl, bmask, h):
                        hmask2 |= UInt16(1) << UInt16(j)
                        var p = Int(h >> UInt64(64 - pbits)) if pbits > 0 else 0
                        var e0 = Int(eoff[p])
                        var mask = UInt64(Int(eoff[p + 1]) - e0 - 1)
                        _prefetch(ent + 16 * (e0 + Int(h & mask)))
            hit_mask = hmask2
        else:
            for j in range(g):
                var row = i0 + Int(sel[i + j])
                if (not has_ok) or ok[row] != 0:
                    var k = keys[row]
                    var du = UInt64(k) - UInt64(lo)
                    if du <= span_u:
                        if bitmap != 0 and not _has_bit(bm, Int(du)):
                            continue
                        var h = _mix(UInt64(k))
                        if bloom != 0 and not _has_bloom(bl, bmask, h):
                            continue
                        hashes[j] = h
                        hit_mask |= UInt16(1) << UInt16(j)
                        var p = Int(h >> UInt64(64 - pbits)) if pbits > 0 else 0
                        var e0 = Int(eoff[p])
                        var mask = UInt64(Int(eoff[p + 1]) - e0 - 1)
                        _prefetch(ent + 16 * (e0 + Int(h & mask)))
        if hit_mask != 0:
            for j in range(g):
                if ((hit_mask >> UInt16(j)) & 1) != 0:
                    var s0 = sel[i + j]
                    var e = _hash_entry_h(ent, eoff, pbits, keys[i0 + Int(s0)], hashes[j])
                    if e != 0:
                        var b = IP(unsafe_from_address=e + 12)[0]
                        sel[kept] = s0
                        if by_row:
                            prow[Int(s0)] = b
                        else:
                            prow[kept] = b
                        kept += 1
        i += g
    return kept


def hj_filter_block(v: MapView, keys: LP, ok: BP, has_ok: Bool, i0: Int, sel: IP, nsel: Int, fmode: Int) -> Int:
    return _hj_filter_block_t[DType.int64](v, _KeyPtr[DType.int64](Int(keys)), ok, has_ok, i0, sel, nsel, fmode)


def hj_filter_block_dt(v: MapView, keys_a: Int, key_dt: Int32, ok: BP, has_ok: Bool, i0: Int, sel: IP, nsel: Int, fmode: Int) -> Int:
    var lo = key_dt & 255
    if lo == 0:
        return _hj_filter_block_t[DType.int32](v, _KeyPtr[DType.int32](keys_a), ok, has_ok, i0, sel, nsel, fmode)
    if lo == 4:
        return _hj_filter_block_t[DType.uint8](v, _KeyPtr[DType.uint8](keys_a), ok, has_ok, i0, sel, nsel, fmode)
    return _hj_filter_block_t[DType.int64](v, _KeyPtr[DType.int64](keys_a), ok, has_ok, i0, sel, nsel, fmode)


def _hj_filter_block_t[KT: DType](v: MapView, keys: _KeyPtr[KT], ok: BP, has_ok: Bool, i0: Int, sel: IP, nsel: Int, fmode: Int) -> Int:
    """The fused form of a semi / anti join (any map): the block rows `sel[0..nsel)` (row = i0 + sel[j]) that pass the presence filter stay in
    `sel`, compacted in place, in order. Returns how many are kept."""
    if fmode == PM_NONE or nsel <= 0:
        return 0
    var mode = v.mode
    if mode == MODE_EMPTY:
        if fmode == PM_SEMI:
            return 0
        if fmode == PM_ANTI or not has_ok:
            return nsel
        var kept_e = 0
        for j in range(nsel):
            var s0 = sel[j]
            if ok[i0 + Int(s0)] != 0:
                sel[kept_e] = s0
                kept_e += 1
        return kept_e

    var lo = v.lo
    var span_u = UInt64(v.hi) - UInt64(v.lo)
    var bitmap = v.bitmap
    var bloom = v.bloom
    var bmask = v.bmask
    var bm = BP(unsafe_from_address=bitmap)
    var bl = UP(unsafe_from_address=bloom)
    var kept = 0
    var i = 0

    if mode == MODE_BITS:
        while i < nsel:
            var g = min(GROUP, nsel - i)
            var hit_mask = UInt16(0)
            if bloom != 0:
                for j in range(g):
                    var row = i0 + Int(sel[i + j])
                    if (not has_ok) or ok[row] != 0:
                        var k = keys[row]
                        var du = UInt64(k) - UInt64(lo)
                        if du <= span_u and _has_bloom(bl, bmask, _mix(UInt64(k))):
                            hit_mask |= UInt16(1) << UInt16(j)
                            _prefetch(bitmap + (Int(du) >> 3))
            else:
                for j in range(g):
                    var row = i0 + Int(sel[i + j])
                    if (not has_ok) or ok[row] != 0:
                        var du = UInt64(keys[row]) - UInt64(lo)
                        if du <= span_u:
                            hit_mask |= UInt16(1) << UInt16(j)
                            _prefetch(bitmap + (Int(du) >> 3))
            if hit_mask == 0:
                if fmode == PM_ANTI:
                    for j in range(g):
                        sel[kept] = sel[i + j]
                        kept += 1
                elif fmode == PM_ANTI_NA:
                    for j in range(g):
                        var s0 = sel[i + j]
                        if (not has_ok) or ok[i0 + Int(s0)] != 0:
                            sel[kept] = s0
                            kept += 1
            else:
                for j in range(g):
                    var s0 = sel[i + j]
                    var row = i0 + Int(s0)
                    var usable = (not has_ok) or ok[row] != 0
                    var present = False
                    if ((hit_mask >> UInt16(j)) & 1) != 0:
                        present = _has_bit(bm, Int(UInt64(keys[row]) - UInt64(lo)))
                    if _keep(fmode, usable, present):
                        sel[kept] = s0
                        kept += 1
            i += g
        return kept

    if mode == MODE_DIRECT:
        var uniq = v.unique
        var u = v.u
        var s = v.s
        var up = IP(unsafe_from_address=u)
        var sp = IP(unsafe_from_address=s)
        while i < nsel:
            var g = min(GROUP, nsel - i)
            var hit_mask = UInt16(0)
            for j in range(g):
                var row = i0 + Int(sel[i + j])
                if (not has_ok) or ok[row] != 0:
                    var du = UInt64(keys[row]) - UInt64(lo)
                    if du <= span_u:
                        var d = Int(du)
                        if bitmap == 0 or _has_bit(bm, d):
                            hit_mask |= UInt16(1) << UInt16(j)
                            _prefetch((u if uniq else s) + 4 * d)
            if hit_mask == 0:
                if fmode == PM_ANTI:
                    for j in range(g):
                        sel[kept] = sel[i + j]
                        kept += 1
                elif fmode == PM_ANTI_NA:
                    for j in range(g):
                        var s0 = sel[i + j]
                        if (not has_ok) or ok[i0 + Int(s0)] != 0:
                            sel[kept] = s0
                            kept += 1
            else:
                for j in range(g):
                    var s0 = sel[i + j]
                    var row = i0 + Int(s0)
                    var usable = (not has_ok) or ok[row] != 0
                    var present = False
                    if ((hit_mask >> UInt16(j)) & 1) != 0:
                        var d = Int(UInt64(keys[row]) - UInt64(lo))
                        if uniq:
                            present = up[d] >= 0
                        else:
                            var b0 = Int(sp[d - 1]) if d > 0 else 0
                            present = Int(sp[d]) > b0
                    if _keep(fmode, usable, present):
                        sel[kept] = s0
                        kept += 1
            i += g
        return kept

    # MODE_HASH
    var ent = v.ent
    var eoff = LP(unsafe_from_address=v.eoff)
    var pbits = v.pbits
    var hashes = SIMD[DType.uint64, GROUP](0)
    while i < nsel:
        var g = min(GROUP, nsel - i)
        var hit_mask = UInt16(0)
        if bloom != 0 and bmask >= 32767:
            for j in range(g):
                var row = i0 + Int(sel[i + j])
                if (not has_ok) or ok[row] != 0:
                    var k = keys[row]
                    if UInt64(k) - UInt64(lo) <= span_u:
                        var h = _mix(UInt64(k))
                        hashes[j] = h
                        hit_mask |= UInt16(1) << UInt16(j)
                        _prefetch(bloom + 8 * Int((h >> 18) & bmask))
            var hmask2 = UInt16(0)
            for j in range(g):
                if ((hit_mask >> UInt16(j)) & 1) != 0:
                    var h = hashes[j]
                    if _has_bloom(bl, bmask, h):
                        hmask2 |= UInt16(1) << UInt16(j)
                        var p = Int(h >> UInt64(64 - pbits)) if pbits > 0 else 0
                        var e0 = Int(eoff[p])
                        var mask = UInt64(Int(eoff[p + 1]) - e0 - 1)
                        _prefetch(ent + 16 * (e0 + Int(h & mask)))
            hit_mask = hmask2
        else:
            for j in range(g):
                var row = i0 + Int(sel[i + j])
                if (not has_ok) or ok[row] != 0:
                    var k = keys[row]
                    var du = UInt64(k) - UInt64(lo)
                    if du <= span_u:
                        if bitmap != 0 and not _has_bit(bm, Int(du)):
                            continue
                        var h = _mix(UInt64(k))
                        if bloom != 0 and not _has_bloom(bl, bmask, h):
                            continue
                        hashes[j] = h
                        hit_mask |= UInt16(1) << UInt16(j)
                        var p = Int(h >> UInt64(64 - pbits)) if pbits > 0 else 0
                        var e0 = Int(eoff[p])
                        var mask = UInt64(Int(eoff[p + 1]) - e0 - 1)
                        _prefetch(ent + 16 * (e0 + Int(h & mask)))
        if hit_mask == 0:
            if fmode == PM_ANTI:
                for j in range(g):
                    sel[kept] = sel[i + j]
                    kept += 1
            elif fmode == PM_ANTI_NA:
                for j in range(g):
                    var s0 = sel[i + j]
                    if (not has_ok) or ok[i0 + Int(s0)] != 0:
                        sel[kept] = s0
                        kept += 1
        else:
            for j in range(g):
                var s0 = sel[i + j]
                var row = i0 + Int(s0)
                var usable = (not has_ok) or ok[row] != 0
                var present = False
                if ((hit_mask >> UInt16(j)) & 1) != 0:
                    present = _hash_entry_h(ent, eoff, pbits, keys[row], hashes[j]) != 0
                if _keep(fmode, usable, present):
                    sel[kept] = s0
                    kept += 1
        i += g
    return kept


def hj_probe_left_block(v: MapView, keys: LP, ok: BP, has_ok: Bool, i0: Int, sel: IP, nsel: Int, prow: IP):
    _hj_probe_left_block_t[DType.int64](v, _KeyPtr[DType.int64](Int(keys)), ok, has_ok, i0, sel, nsel, prow)


def hj_probe_left_block_dt(v: MapView, keys_a: Int, key_dt: Int32, ok: BP, has_ok: Bool, i0: Int, sel: IP, nsel: Int, prow: IP):
    var lo = key_dt & 255
    if lo == 0:
        _hj_probe_left_block_t[DType.int32](v, _KeyPtr[DType.int32](keys_a), ok, has_ok, i0, sel, nsel, prow)
    elif lo == 4:
        _hj_probe_left_block_t[DType.uint8](v, _KeyPtr[DType.uint8](keys_a), ok, has_ok, i0, sel, nsel, prow)
    else:
        _hj_probe_left_block_t[DType.int64](v, _KeyPtr[DType.int64](keys_a), ok, has_ok, i0, sel, nsel, prow)


def _hj_probe_left_block_t[KT: DType](v: MapView, keys: _KeyPtr[KT], ok: BP, has_ok: Bool, i0: Int, sel: IP, nsel: Int, prow: IP):
    """The fused form of a LEFT join (a map with unique keys): every block row stays in `sel`; `prow[q]` is the build row of the q-th row, or -1
    when it has no partner (or no usable key)."""
    var mode = v.mode
    if mode == MODE_EMPTY:
        for q in range(nsel):
            prow[q] = -1
        return
    var lo = v.lo
    var span_u = UInt64(v.hi) - UInt64(v.lo)
    var eoff = LP(unsafe_from_address=v.eoff)
    var bm = BP(unsafe_from_address=v.bitmap)
    var bl = UP(unsafe_from_address=v.bloom)
    var up = IP(unsafe_from_address=v.u)
    var i = 0
    while i < nsel:
        var g = min(GROUP, nsel - i)
        for j in range(g):
            var row = i0 + Int(sel[i + j])
            if (not has_ok) or ok[row] != 0:
                _prefetch_key(mode, lo, span_u, True, v.u, 0, v.ent, eoff, v.pbits, v.bitmap, v.bloom, v.bmask, keys[row])
        for j in range(g):
            var row = i0 + Int(sel[i + j])
            var b = Int32(-1)
            if (not has_ok) or ok[row] != 0:
                var k = keys[row]
                var du = UInt64(k) - UInt64(lo)
                if du <= span_u:
                    if mode == MODE_BITS:
                        if (v.bloom == 0 or _has_bloom(bl, v.bmask, _mix(UInt64(k)))) and _has_bit(bm, Int(du)):
                            b = 0
                    elif v.bitmap != 0 and not _has_bit(bm, Int(du)):
                        pass
                    elif mode == MODE_DIRECT:
                        b = up[Int(du)]
                    else:
                        var h = _mix(UInt64(k))
                        if v.bloom == 0 or _has_bloom(bl, v.bmask, h):
                            var e = _hash_entry_h(v.ent, eoff, v.pbits, k, h)
                            if e != 0:
                                b = IP(unsafe_from_address=e + 12)[0]
            prow[i + j] = b
        i += g


def hj_probe_block_rep(v: MapView, keys: LP, ok: BP, has_ok: Bool, i0: Int, sel: IP, n: Int, act: IP, st: IP, cnt: IP, left: Bool) -> Int:
    return _hj_probe_block_rep_t[DType.int64](v, _KeyPtr[DType.int64](Int(keys)), ok, has_ok, i0, sel, n, act, st, cnt, left)


def hj_probe_block_rep_dt(v: MapView, keys_a: Int, key_dt: Int32, ok: BP, has_ok: Bool, i0: Int, sel: IP, n: Int, act: IP, st: IP, cnt: IP, left: Bool) -> Int:
    var lo = key_dt & 255
    if lo == 0:
        return _hj_probe_block_rep_t[DType.int32](v, _KeyPtr[DType.int32](keys_a), ok, has_ok, i0, sel, n, act, st, cnt, left)
    if lo == 4:
        return _hj_probe_block_rep_t[DType.uint8](v, _KeyPtr[DType.uint8](keys_a), ok, has_ok, i0, sel, n, act, st, cnt, left)
    return _hj_probe_block_rep_t[DType.int64](v, _KeyPtr[DType.int64](keys_a), ok, has_ok, i0, sel, n, act, st, cnt, left)


def _hj_probe_block_rep_t[KT: DType](v: MapView, keys: _KeyPtr[KT], ok: BP, has_ok: Bool, i0: Int, sel: IP, n: Int, act: IP, st: IP, cnt: IP, left: Bool) -> Int:
    """The fused form for a map whose keys repeat (F-161): for the block rows `sel[0..n)` (row = i0 + sel[j]) look the key up. A row with partners becomes an entry
    of the active list: `act[e]` its block row, `st[e]` the offset of its first build row in the map's row array (`v.r`), `cnt[e]` how many. With `left`,
    a row without a partner (or a usable key) is an entry with `cnt[e] = 0`. The entries are in `sel` order. Returns how many entries."""
    var eoff = LP(unsafe_from_address=v.eoff)
    var span_u = UInt64(v.hi) - UInt64(v.lo)
    var nact = 0
    var i = 0
    while i < n:
        var g = min(GROUP, n - i)
        if v.mode != MODE_EMPTY:
            for j in range(g):
                if (not has_ok) or ok[i0 + Int(sel[i + j])] != 0:
                    _prefetch_key(v.mode, v.lo, span_u, False, v.u, v.s, v.ent, eoff, v.pbits, v.bitmap, v.bloom, v.bmask, keys[i0 + Int(sel[i + j])])
        for j in range(g):
            var row = i0 + Int(sel[i + j])
            var start = 0
            var count = 0
            if (not has_ok) or ok[row] != 0:
                _lookup(v.mode, False, v.lo, span_u, v.u, v.s, v.ent, eoff, v.pbits, v.bitmap, v.bloom, v.bmask, keys[row], start, count)
            if count > 0 or left:
                act[nact] = sel[i + j]
                st[nact] = Int32(start)
                cnt[nact] = Int32(count)
                nact += 1
        i += g
    return nact
