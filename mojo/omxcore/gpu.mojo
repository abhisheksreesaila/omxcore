"""A device copy of a shared table (docs/omxcore-mojo-api.md section 7).

    var dt = DeviceTable(shared)                 # uploads every column once (a default DeviceContext, GPU 0)
    var dt = DeviceTable(shared, app_ctx)        # or on the app's own DeviceContext
    var r = Query(frame).on_device(dt).where(...).group_by(...).agg(...).compute(device=GPU)
    dt.release()                                 # the document closed: give the memory back

Why it looks like this:
- Exact integer range without truncation: small tables and `compact=0` upload every column as int64 (validity bitmaps
  in Arrow layout beside them); large tables (`>= COMPACT_MIN_ROWS` when no `MXFRAME_GPU_MEM_BUDGET` override is set, or
  `compact=1`) compact integer columns whose exact `[min, max]` fits in `UInt8` (`[0, 255]`, `col_dtype=4`) or `Int32`
  (`[-2^31, 2^31-1]`, `col_dtype=0`) and keep wider values and `FLOAT` columns at 8 bytes (`col_dtype=1` / `3`). Callers
  reading `data_address(c)` directly must check `col_dtype(c)` (or pass `compact=0` for guaranteed int64 buffers).
- A `DeviceTable` is a handle like `SharedTable`: copies share one device copy, so every session holds the one the
  process uploaded. `release()` frees it for all of them (a query on a released table raises on `GPU` and runs on
  the CPU on `AUTO`).
- The app's `DeviceContext` is used as is: buffers are allocated on it and the query kernels are enqueued on it, so
  the app's own kernels (charts, point clouds) and omxcore's share one device, one memory pool and one stream. With
  the default constructor omxcore creates its own context on device 0.
- It is read-only: a session's edits never touch it (a query uploads the small bitmap of changed rows instead).
- F-138b, where the GPU code lives: only on a GPU build. `HAS_GPU` is true on Linux and, since F-182, on Apple
  Silicon (Metal: the kernels' word is Int64 there, see kernels/pipeline_gpu.mojo); `-D MXFRAME_NO_GPU` turns it off
  (to test the other side, or for a Mac build cross-compiled on Linux: Metal kernels need Apple's Metal toolchain at
  build time). Anywhere else `gpu_available()` is False, `DeviceTable(...)` raises "no GPU on this build", `Query.compute(GPU)`
  raises the same and AUTO runs on the CPU. Every use of `DeviceContext`, a buffer or `kernels.pipeline_gpu` sits in
  a `comptime if HAS_GPU` block (the imports stay; a module-level import is not code), so an Apple object refers to
  no `AsyncRT_Device*` symbol. The device memory hangs off the shared state by address (`_GpuMemory`) for that reason:
  a field of that type would put its destructor, and so the GPU runtime, into every build.
"""
from .addr import ptr_at
from std.memory import ArcPointer
from std.memory.alloc import unsafe_alloc
from max.gpu.host.info import default_accelerator
from std.sys import is_defined, CompilationTarget
from std.os import getenv, stat
from std.ffi import external_call
from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer
from .table import Table, SharedTable, FLOAT, VECTOR, COL_DT_I32, COL_DT_I64, COL_DT_F64, COL_DT_U8, col_elem_bytes
from .parquet import ParquetScan
from .vgroups import GroupLayout
from .gpu_age import gpu_too_old, old_gpu_note
from .kernels._fpenv import par_n, core_count
from .metal_jit import metal_jit_available, metal_jit_pin_buffers, metal_jit_unpin_buffers

comptime HAS_GPU = (CompilationTarget.is_linux() or (CompilationTarget.is_macos() and default_accelerator().is_apple_gpu())) and not is_defined["MXFRAME_NO_GPU"]()
comptime _APPLE_GPU_BUILD = CompilationTarget.is_macos() and default_accelerator().is_apple_gpu() and not is_defined["MXFRAME_NO_GPU"]()
comptime NO_GPU_MESSAGE = "no GPU on this build"


def gpu_available() -> Bool:
    """Is there a GPU omxcore can use? (Creating a DeviceContext with none present crashes: ask first.) Always False
    on a build without GPU code, and for an NVIDIA GPU older than the kernels are built for (F-292)."""
    comptime if HAS_GPU:
        try:
            return DeviceContext.number_of_devices() > 0 and not gpu_too_old()
        except:
            return False
    else:
        return False


def no_gpu_message() -> String:
    """Why a query or a table can't have the GPU it asked for, once `gpu_available()` said no."""
    comptime if HAS_GPU:
        return "device GPU: no GPU found" + old_gpu_note()
    else:
        return NO_GPU_MESSAGE


def gpu_device() -> String:
    """The GPU queries run on, as "<name> · <api>" ("NVIDIA GeForce RTX 3090 · cuda", "Apple M4 · metal"), for an
    app's status bar; "" when `gpu_available()` is False."""
    comptime if HAS_GPU:
        if not gpu_available():
            return String()
        try:
            var ctx = DeviceContext()
            return ctx.name() + " · " + ctx.api()
        except:
            return String()
    else:
        return String()


# ---- F-189: how much GPU memory a query may take ----------------------------------------------------------------------
# `MXFRAME_GPU_MEM_BUDGET` fakes a smaller GPU (a test knob, as in the Python front end): "512M" for every GPU, or
# "0:512M,1:2G" per device id. K / M / G are 1024-based, a trailing B is allowed ("64KB"), a bare number is bytes. The
# real figure is what the MAX runtime reports as free on the context's device (`DeviceContext.get_memory_info`); the
# budget is the smaller of the two, less GPU_HEADROOM_PERCENT kept back (HeavyDB's 90%), so a query's own buffers
# and the driver's bookkeeping fit beside what omxcore holds.
comptime GPU_BUDGET_ENV = "MXFRAME_GPU_MEM_BUDGET"
comptime GPU_FAIL_ENV = "MXFRAME_GPU_FAIL_PIECE"
comptime GPU_USABLE_PERCENT = 90
comptime GPU_RETRY_FACTOR_PERCENT = 150          # a remembered out-of-memory shape gets another GPU try once this much more is free
comptime COMPACT_MIN_ROWS = 1_000_000            # auto-compact integer columns (UInt8 / Int32) on large resident DeviceTables


def _drop_last(s: String) -> String:
    return String(s[byte=0 : s.byte_length() - 1])


def parse_size(text: String) raises -> Int:
    """"512M" -> 536870912; "64KB", "2G", "1.5G", "4096" (K, M, G are powers of 1024). Anything else, zero, a negative or a
    size past 2^62 raises."""
    var t = String(text.strip()).upper()
    var bad = GPU_BUDGET_ENV + ": `" + text + "` is not a size (try 512M)"
    if t.endswith("B") and t.byte_length() > 1:
        t = _drop_last(t)
    var unit = 1
    if t.endswith("K"):
        unit = 1 << 10
    elif t.endswith("M"):
        unit = 1 << 20
    elif t.endswith("G"):
        unit = 1 << 30
    if unit > 1:
        t = _drop_last(t)
    if t.byte_length() == 0:
        raise Error(bad)
    var points = 0
    for ch in t.codepoints():                            # digits and one point only: no sign, "inf", "nan", exponent
        if ch == Codepoint.ord("."):
            points += 1
        elif not ch.is_ascii_digit():
            raise Error(bad)
    if points > 1 or t == ".":
        raise Error(bad)
    var v: Float64
    try:
        v = Float64(t) * Float64(unit)
    except:
        raise Error(bad)
    if not (v >= 1.0 and v < 4.6e18):
        raise Error(bad)
    return Int(v)


def gpu_budget_override(device_id: Int = 0) raises -> Int:
    """The fake size of GPU `device_id` from MXFRAME_GPU_MEM_BUDGET, -1 when none is set for it. Every entry must be a
    size or `id:size`: a malformed entry anywhere raises."""
    var raw = getenv(GPU_BUDGET_ENV, "")
    if raw.byte_length() == 0:
        return -1
    var dflt = -1
    var mine = -1
    for part in raw.split(","):
        var at = part.find(":").or_else(-1)
        if at >= 0:
            var id: Int
            try:
                id = Int(String(part[byte=0:at]).strip())
            except:
                raise Error(GPU_BUDGET_ENV + ": `" + String(part) + "` is not id:size (try 0:512M)")
            var size = parse_size(String(part[byte=at + 1:]))
            if id == device_id:
                mine = size
        else:
            dflt = parse_size(String(part))
    return mine if mine >= 0 else dflt


def gpu_free_bytes(ctx: DeviceContext[], held: Int = 0) raises -> Int:
    """Free memory on the context's device, as the MAX runtime reports it, capped by the test override. A device whose
    runtime does not report memory counts as unlimited. `held` (F-196): bytes omxcore itself keeps on the device (resident
    pieces), which the runtime no longer counts as free but a query that may evict them can use."""
    comptime if HAS_GPU:
        var free = Int.MAX
        try:
            free = Int(ctx.get_memory_info()[0]) + held
        except:
            pass
        var o = gpu_budget_override(Int(ctx.id()))
        return free if o < 0 else min(free, o)
    else:
        raise Error(NO_GPU_MESSAGE)


def gpu_budget(ctx: DeviceContext[], held: Int = 0) raises -> Int:
    """What one query may hold on the device at once: GPU_USABLE_PERCENT of `gpu_free_bytes`."""
    var free = gpu_free_bytes(ctx, held)
    return free // 100 * GPU_USABLE_PERCENT


def gpu_capacity(ctx: DeviceContext[]) raises -> Int:
    """What a query could take on this device if nothing else were using it: GPU_USABLE_PERCENT of the runtime's total, capped
    by the override. `gpu_budget` is what is free now; a query that does not fit even this can never run on this GPU."""
    comptime if HAS_GPU:
        var total = Int.MAX
        try:
            total = Int(ctx.get_memory_info()[1])
        except:
            pass
        var o = gpu_budget_override(Int(ctx.id()))
        return (total if o < 0 else min(total, o)) // 100 * GPU_USABLE_PERCENT
    else:
        raise Error(NO_GPU_MESSAGE)


def human_bytes(n: Int) -> String:
    """12582912 -> "12.0 MB" for the messages that name a size."""
    if n < 1024:
        return String(n) + " B"
    var units: List[String] = ["KB", "MB", "GB", "TB"]
    var x = Float64(n)
    var u = -1
    while x >= 1024.0 and u < 3:
        x /= 1024.0
        u += 1
    var tenths = Int(x * 10.0 + 0.5)
    return String(tenths // 10) + "." + String(tenths % 10) + " " + units[u]


comptime INJECTED_OOM = "CUDA call failed: CUDA_ERROR_OUT_OF_MEMORY (out of memory; injected by MXFRAME_GPU_FAIL_PIECE)"


def gpu_fail_piece() -> Int:
    """MXFRAME_GPU_FAIL_PIECE (a test knob): the device allocation of the Nth piece of a query (1 = the first row range, row
    group or the query's own buffers) raises as an out-of-memory would; 0 fails the upload of a `DeviceTable`. -1: none."""
    var raw = getenv(GPU_FAIL_ENV, "")
    if raw.byte_length() == 0:
        return -1
    try:
        return Int(raw)
    except:
        return -1


def _table_bytes(table: SharedTable) -> Int:
    """Device bytes of a whole upload: each column's int64 values and its validity bitmap."""
    var n = 0
    for c in range(table.columns()):
        if not table.is_decoded(c):
            continue
        n += 8 * max(table.rows(), 1) + len(table._table[].cols[c].validity)
        n += 4 * len(table._table[].cols[c].vecs)            # F-224: a VECTOR column's float32 values, one buffer
    return n


def _col_minmax(src_addr: Int, n: Int) -> Tuple[Int64, Int64]:
    """Exact [min, max] across all `n` int64 values of a host column (parallelized for large tables)."""
    if n <= 0:
        return (Int64(0), Int64(0))
    var src = ptr_at[Pointer[Int64, MutAnyOrigin]](src_addr)
    var nw = min(max(core_count(), 1), 32)
    if n < 262_144 or nw <= 1:
        var lo = src[0]
        var hi = lo
        for i in range(1, n):
            var v = src[i]
            if v < lo:
                lo = v
            if v > hi:
                hi = v
        return (lo, hi)
    var los = List[Int64](length=nw, fill=Int64.MAX)
    var his = List[Int64](length=nw, fill=Int64.MIN)
    var los_a = Int(los.unsafe_ptr())
    var his_a = Int(his.unsafe_ptr())
    var chunk = (n + nw - 1) // nw

    def worker(w: Int) {imm}:
        var i0 = w * chunk
        var i1 = min(n, i0 + chunk)
        if i0 >= i1:
            return
        var p = ptr_at[Pointer[Int64, MutAnyOrigin]](src_addr)
        var lo = p[i0]
        var hi = lo
        for i in range(i0 + 1, i1):
            var v = p[i]
            if v < lo:
                lo = v
            if v > hi:
                hi = v
        ptr_at[Pointer[Int64, MutAnyOrigin]](los_a)[w] = lo
        ptr_at[Pointer[Int64, MutAnyOrigin]](his_a)[w] = hi

    par_n(worker, nw, nw)
    var lo = Int64.MAX
    var hi = Int64.MIN
    for w in range(nw):
        if los[w] < lo:
            lo = los[w]
        if his[w] > hi:
            hi = his[w]
    _ = los^
    _ = his^
    return (lo, hi)


def _pack_u8(src_addr: Int, dst_addr: Int, n: Int):
    var nw = min(max(core_count(), 1), 32)
    if n < 262_144 or nw <= 1:
        var s = ptr_at[Pointer[Int64, MutAnyOrigin]](src_addr)
        var d = ptr_at[Pointer[UInt8, MutAnyOrigin]](dst_addr)
        for i in range(n):
            d[i] = UInt8(s[i])
        return
    var chunk = (n + nw - 1) // nw

    def worker(w: Int) {imm}:
        var i0 = w * chunk
        var i1 = min(n, i0 + chunk)
        var s = ptr_at[Pointer[Int64, MutAnyOrigin]](src_addr)
        var d = ptr_at[Pointer[UInt8, MutAnyOrigin]](dst_addr)
        for i in range(i0, i1):
            d[i] = UInt8(s[i])

    par_n(worker, nw, nw)


def _pack_i32(src_addr: Int, dst_addr: Int, n: Int):
    var nw = min(max(core_count(), 1), 32)
    if n < 262_144 or nw <= 1:
        var s = ptr_at[Pointer[Int64, MutAnyOrigin]](src_addr)
        var d = ptr_at[Pointer[Int32, MutAnyOrigin]](dst_addr)
        for i in range(n):
            d[i] = Int32(s[i])
        return
    var chunk = (n + nw - 1) // nw

    def worker(w: Int) {imm}:
        var i0 = w * chunk
        var i1 = min(n, i0 + chunk)
        var s = ptr_at[Pointer[Int64, MutAnyOrigin]](src_addr)
        var d = ptr_at[Pointer[Int32, MutAnyOrigin]](dst_addr)
        for i in range(i0, i1):
            d[i] = Int32(s[i])

    par_n(worker, nw, nw)


def _pack_u8_checked(src_addr: Int, dst_addr: Int, n: Int) -> Bool:
    """W6.2: packs Int64 -> UInt8, returning False if any value lies outside [0, 255]."""
    var nw = min(max(core_count(), 1), 32)
    if n < 262_144 or nw <= 1:
        var s = ptr_at[Pointer[Int64, ImmutAnyOrigin]](src_addr)
        var d = ptr_at[Pointer[UInt8, MutAnyOrigin]](dst_addr)
        var bad = False
        for i in range(n):
            var v = s[i]
            if v < 0 or v > 255:
                bad = True
            d[i] = UInt8(v)
        return not bad
    var chunk = (n + nw - 1) // nw
    var bads = List[Int64](length=nw, fill=0)
    var bads_a = Int(bads.unsafe_ptr())

    def worker(w: Int) {imm}:
        var i0 = w * chunk
        var i1 = min(n, i0 + chunk)
        var s = ptr_at[Pointer[Int64, ImmutAnyOrigin]](src_addr)
        var d = ptr_at[Pointer[UInt8, MutAnyOrigin]](dst_addr)
        var bad = Int64(0)
        for i in range(i0, i1):
            var v = s[i]
            if v < 0 or v > 255:
                bad = 1
            d[i] = UInt8(v)
        ptr_at[Pointer[Int64, MutAnyOrigin]](bads_a)[w] = bad

    par_n(worker, nw, nw)
    var ok = True
    for w in range(nw):
        if bads[w] != 0:
            ok = False
    _ = bads^
    return ok


def _pack_i32_checked(src_addr: Int, dst_addr: Int, n: Int) -> Bool:
    """W6.2: packs Int64 -> Int32, returning False if any value lies outside [-2^31, 2^31-1]."""
    var nw = min(max(core_count(), 1), 32)
    if n < 262_144 or nw <= 1:
        var s = ptr_at[Pointer[Int64, ImmutAnyOrigin]](src_addr)
        var d = ptr_at[Pointer[Int32, MutAnyOrigin]](dst_addr)
        var bad = False
        for i in range(n):
            var v = s[i]
            if v < -2147483648 or v > 2147483647:
                bad = True
            d[i] = Int32(v)
        return not bad
    var chunk = (n + nw - 1) // nw
    var bads = List[Int64](length=nw, fill=0)
    var bads_a = Int(bads.unsafe_ptr())

    def worker(w: Int) {imm}:
        var i0 = w * chunk
        var i1 = min(n, i0 + chunk)
        var s = ptr_at[Pointer[Int64, ImmutAnyOrigin]](src_addr)
        var d = ptr_at[Pointer[Int32, MutAnyOrigin]](dst_addr)
        var bad = Int64(0)
        for i in range(i0, i1):
            var v = s[i]
            if v < -2147483648 or v > 2147483647:
                bad = 1
            d[i] = Int32(v)
        ptr_at[Pointer[Int64, MutAnyOrigin]](bads_a)[w] = bad

    par_n(worker, nw, nw)
    var ok = True
    for w in range(nw):
        if bads[w] != 0:
            ok = False
    _ = bads^
    return ok


def _concat_valid_rg(src_valid_addr: Int, nr: Int, row0: Int, mut tail_byte: UInt8, mut dst: List[UInt8]) -> Int:
    """W6.2: bit-shifts a row group's Arrow validity bitmap (or all-valid when `src_valid_addr == 0`) starting at
    global row `row0`, appending all newly completed bytes into `dst` and updating `tail_byte` with the trailing
    `(row0 + nr) & 7` bits. Returns the number of complete bytes appended."""
    if nr <= 0:
        return 0
    var bit_off = row0 & 7
    var total_bits = bit_off + nr
    var full_bytes = total_bits >> 3
    var new_off = total_bits & 7
    var sbytes = (nr + 7) >> 3
    if src_valid_addr == 0:
        for b in range(full_bytes):
            if b == 0 and bit_off > 0:
                dst.append(tail_byte | UInt8((0xFF << bit_off) & 0xFF))
            else:
                dst.append(UInt8(0xFF))
        if new_off > 0:
            var mask = UInt8((1 << new_off) - 1)
            if full_bytes == 0:
                tail_byte = (tail_byte | UInt8((0xFF << bit_off) & 0xFF)) & mask
            else:
                tail_byte = mask
        else:
            tail_byte = 0
        return full_bytes
    var src = ptr_at[Pointer[UInt8, ImmutAnyOrigin]](src_valid_addr)
    if bit_off == 0:
        for b in range(full_bytes):
            dst.append(src[b])
        if new_off > 0:
            tail_byte = src[full_bytes] & UInt8((1 << new_off) - 1)
        else:
            tail_byte = 0
        return full_bytes
    var rshift = UInt8(8 - bit_off)
    var lshift = UInt8(bit_off)
    for b in range(full_bytes):
        var lo_part = tail_byte if b == 0 else (src[b - 1] >> rshift)
        var hi_part = (src[b] << lshift) & UInt8(0xFF)
        dst.append(lo_part | hi_part)
    if new_off > 0:
        var mask = UInt8((1 << new_off) - 1)
        var lo_part = tail_byte if full_bytes == 0 else (src[full_bytes - 1] >> rshift)
        var hi_part = ((src[full_bytes] << lshift) & UInt8(0xFF)) if full_bytes < sbytes else UInt8(0)
        tail_byte = (lo_part | hi_part) & mask
    else:
        tail_byte = 0
    return full_bytes


def _decode_rg_batch(scan: ParquetScan, cols: List[Int], g0: Int, count: Int) raises -> List[SharedTable]:
    """W6.2: decodes `count` consecutive row groups `[g0, g0 + count)` in parallel across CPU threads."""
    var out = List[SharedTable]()
    if count <= 1:
        for k in range(count):
            out.append(scan.read_group(g0 + k, cols).share())
        return out^
    for _ in range(count):
        out.append(Table.empty().share())
    var errs = List[String](length=count, fill=String())
    var out_a = Int(out.unsafe_ptr())
    var errs_a = Int(errs.unsafe_ptr())
    var sc_a = Int(Pointer(to=scan))
    var cols_a = Int(Pointer(to=cols))

    def worker(k: Int) {imm}:
        ref sc = ptr_at[Pointer[ParquetScan, ImmutAnyOrigin]](sc_a)[]
        ref cl = ptr_at[Pointer[List[Int], ImmutAnyOrigin]](cols_a)[]
        try:
            var tbl = sc.read_group(g0 + k, cl).share()
            ptr_at[Pointer[SharedTable, MutAnyOrigin]](out_a)[k] = tbl
        except e:
            ptr_at[Pointer[String, MutAnyOrigin]](errs_a)[k] = String(e)

    par_n(worker, count, min(count, max(core_count(), 1)))
    for k in range(count):
        if errs[k].byte_length() > 0:
            raise Error(errs[k])
    _ = errs^
    return out^


struct _GpuMemory(Movable):
    """What lives on the device. Built and used only inside `comptime if HAS_GPU`."""
    var ctx: DeviceContext[]
    var data: List[DeviceBuffer[DType.int64]]
    var data_i32: List[DeviceBuffer[DType.int32]]     # Wave 4B: compact 4-byte integer columns
    var data_u8: List[DeviceBuffer[DType.uint8]]      # Wave 4B: compact 1-byte unsigned integer columns
    var valid: List[DeviceBuffer[DType.uint8]]       # only the columns that have nulls
    var vecs: List[DeviceBuffer[DType.float32]]      # F-224: only the VECTOR columns, rows * dim float32 each
    var grp_cols: List[Int]                          # F-225 review: columns whose group layout (vgroups.mojo) is on the device ...
    var grp: List[DeviceBuffer[DType.int32]]         # ... three buffers each: ids, order, offs

    def __init__(out self, var ctx: DeviceContext[]):
        self.ctx = ctx^
        self.data = List[DeviceBuffer[DType.int64]]()
        self.data_i32 = List[DeviceBuffer[DType.int32]]()
        self.data_u8 = List[DeviceBuffer[DType.uint8]]()
        self.valid = List[DeviceBuffer[DType.uint8]]()
        self.vecs = List[DeviceBuffer[DType.float32]]()
        self.grp_cols = List[Int]()
        self.grp = List[DeviceBuffer[DType.int32]]()


struct _Resident(Movable):
    """F-196: the row-range pieces of a table over the GPU budget that stay on the device between queries, least recently
    used out first when the budget is full, and the second stream that uploads the next piece while the first runs. Built
    and used only inside `comptime if HAS_GPU`. One entry is one device buffer: a piece's values of one column, or its
    validity bitmap, keyed by (first row, rows, column * 2 + 1 for a bitmap)."""
    var ctx: DeviceContext[]                           # a second DeviceContext on the same device: its own stream, so copies and a kernel overlap
    var r0: List[Int]
    var rows: List[Int]
    var key: List[Int]
    var buf: List[DeviceBuffer[DType.uint8]]
    var size: List[Int]
    var used: List[Int]                              # the stage (one piece's upload) that last used the entry
    var held: Int                                    # bytes of all the entries
    var uploads: Int                                 # buffers copied up since the table was made (a test counts them)
    var stage: Int

    def __init__(out self, var ctx: DeviceContext[]):
        self.ctx = ctx^
        self.r0 = List[Int]()
        self.rows = List[Int]()
        self.key = List[Int]()
        self.buf = List[DeviceBuffer[DType.uint8]]()
        self.size = List[Int]()
        self.used = List[Int]()
        self.held = 0
        self.uploads = 0
        self.stage = 0

    def find(self, r0: Int, rows: Int, key: Int) -> Int:
        for i in range(len(self.key)):
            if self.key[i] == key and self.r0[i] == r0 and self.rows[i] == rows:
                return i
        return -1

    def drop(mut self, i: Int):
        self.held -= self.size[i]
        _ = self.buf.pop(i)
        _ = self.r0.pop(i)
        _ = self.rows.pop(i)
        _ = self.key.pop(i)
        _ = self.size.pop(i)
        _ = self.used.pop(i)

    def make_room(mut self, need: Int, limit: Int) raises:
        """Evicts the least recently used pieces (all of a piece's buffers together, so a piece is whole or not there) until `need`
        more bytes fit under `limit`. The pieces of this stage and the one before (the one a kernel is reading now) stay."""
        while self.held + need > limit:
            var at = -1
            for i in range(len(self.used)):
                if self.used[i] < self.stage - 1 and (at < 0 or self.used[i] < self.used[at]):
                    at = i
            if at < 0:
                raise Error("no room for a piece of " + String(need) + " bytes under " + String(limit))
            var r0 = self.r0[at]
            var rows = self.rows[at]
            var i = len(self.key) - 1
            while i >= 0:
                if self.r0[i] == r0 and self.rows[i] == rows:
                    self.drop(i)
                i -= 1


struct _DeviceState(Movable):
    var table: SharedTable                           # the table this mirrors (or scan.schema for a scan-backed DeviceTable)
    var scan: Optional[ParquetScan]                  # W6.2: held alive so the scan's open file, mapping and dictionaries stay valid
    var scan_id: Int                                 # W6.2: scan.scan_identity() when scan-backed, 0 when table-backed
    var scan_size: Int                               # W6.2: file size recorded when bound
    var scan_mtime_ns: Int64                         # W6.2: file mtime (ns) recorded when bound (-1 if stat unavailable)
    var rows: Int
    var live: Bool
    var bytes: Int
    var data_addr: List[Int]
    var col_dtype: List[Int32]                       # Wave 4B: per-column GPU dtype (0=Int32, 1=Int64, 3=Float64, 4=UInt8)
    var valid_addr: List[Int]                        # 0: the column has no nulls
    var vec_addr: List[Int]                          # F-224: a VECTOR column's float32 buffer on the device; 0 for every other kind
    var gpu: Int                                     # address of the _GpuMemory (0: none, or released)
    var resident: Bool                               # F-189: the columns are on the device (False: too big for the budget, queries upload row ranges)
    var need: Int                                    # the bytes a whole upload takes
    var oom_free: Int                                # the free bytes when a query last ran out of memory (0: none did); AUTO waits for 1.5x
    var res: Int                                     # F-196: address of the _Resident (the pieces of an over-budget table kept between queries), 0: none
    var metal_pin: Int                               # Wave 7A (Apple Silicon): persistent zero-copy OmxMetalPinnedTable* handle, 0 on Linux

    def __init__(out self, table: SharedTable, rows: Int):
        self.table = table
        self.scan = None
        self.scan_id = 0
        self.scan_size = 0
        self.scan_mtime_ns = -1
        self.rows = rows
        self.live = True
        self.bytes = 0
        self.resident = False
        self.need = 0
        self.oom_free = 0
        self.res = 0
        self.metal_pin = 0
        self.data_addr = List[Int]()
        self.col_dtype = List[Int32]()
        self.valid_addr = List[Int]()
        self.vec_addr = List[Int]()
        self.gpu = 0

    def _free_gpu(mut self):
        comptime if HAS_GPU:
            if self.metal_pin != 0:
                metal_jit_unpin_buffers(self.metal_pin)
                self.metal_pin = 0
            if self.res != 0:
                var r = ptr_at[Pointer[_Resident, MutAnyOrigin]](self.res)
                try:
                    r[].ctx.synchronize()
                except:
                    pass
                _ = r.unsafe_take_pointee()
                r.unsafe_free()
                self.res = 0
            if self.gpu != 0:
                var p = ptr_at[Pointer[_GpuMemory, MutAnyOrigin]](self.gpu)
                _ = p.unsafe_take_pointee()
                p.unsafe_free()
                self.gpu = 0

    def __del__(deinit self):
        self._free_gpu()


struct DeviceTable(ImplicitlyCopyable):
    """The columns of a `SharedTable` on the GPU, uploaded once and shared by every session that holds a copy. F-196: a query on a
    table over the budget also updates this handle's residency state (the pieces kept between queries, their counters), so the
    queries on one `DeviceTable` run from one thread at a time, as the app's already do."""
    var _s: ArcPointer[_DeviceState]

    def __init__(out self, table: SharedTable, compact: Int = -1) raises:
        """Uploads `table` to the default GPU (device 0)."""
        comptime if HAS_GPU:
            if not gpu_available():
                raise Error("DeviceTable: no GPU found" + old_gpu_note())
            self = Self(table, DeviceContext(), compact)
        else:
            raise Error(NO_GPU_MESSAGE)

    def __init__(out self, table: SharedTable, ctx: DeviceContext[], compact: Int = -1) raises:
        """Uploads `table` on the app's `DeviceContext`: the app's buffers and these share one device. F-189: a table
        that does not fit the GPU budget (`gpu_budget`) is not uploaded: the handle holds the context and no device copy
        (`is_resident()` is False, `bytes()` 0), `compute(GPU)` then uploads row ranges that fit, one after the other,
        and AUTO answers on the CPU. An upload that runs out of memory half way is undone the same way.
        Wave 4B: integer columns on large tables (`>= COMPACT_MIN_ROWS`, unless a fake budget override is set or `compact=0`)
        are stored compactly on device as UInt8 ([0, 255]) or Int32 ([-2^31, 2^31-1]) to cut VRAM and HBM bandwidth 2.5-3.5x."""
        comptime if HAS_GPU:
            self._s = ArcPointer(_DeviceState(table, table.rows()))
            var mem = unsafe_alloc[_GpuMemory](1)
            mem.unsafe_write(_GpuMemory(ctx.copy()))
            self._s[].gpu = Int(mem)
            ref s = self._s[]
            var n = table.rows()
            var do_compact = (compact == 1) or (compact < 0 and n >= COMPACT_MIN_ROWS and gpu_budget_override(Int(ctx.id())) < 0)
            var plan_dt = List[Int32]()
            var need = 0
            for c in range(table.columns()):
                var cv = table.col_view(c)
                var dt: Int32 = (COL_DT_F64 if table.kind(c) == FLOAT else COL_DT_I64) if compact == 0 else cv.dtype
                var elem_sz = col_elem_bytes(dt)
                if not table.is_decoded(c):                  # F-293: a file's column no query reads has nothing to upload
                    plan_dt.append(dt)
                    continue
                if do_compact and n > 0 and dt == COL_DT_I64 and table.kind(c) != FLOAT:
                    var mm = _col_minmax(cv.addr, n)
                    if mm[0] >= 0 and mm[1] <= 255:
                        dt = COL_DT_U8
                        elem_sz = 1
                    elif mm[0] >= -2147483648 and mm[1] <= 2147483647:
                        dt = COL_DT_I32
                        elem_sz = 4
                plan_dt.append(dt)
                need += elem_sz * max(n, 1) + len(table._table[].cols[c].validity) + 4 * len(table._table[].cols[c].vecs)
            s.need = need
            comptime if _APPLE_GPU_BUILD:
                if n > 0 and compact != 0 and gpu_budget_override(Int(ctx.id())) < 0 and gpu_fail_piece() != 0 and metal_jit_available():
                    var has_vec = False
                    for c in range(table.columns()):
                        if len(table._table[].cols[c].vecs) > 0:
                            has_vec = True
                            break
                    if not has_vec:
                        var p_addrs = List[UInt64]()
                        var p_bytes = List[UInt64]()
                        var p_aligns = List[Int32]()
                        for c in range(table.columns()):
                            var cv = table.col_view(c)
                            var eb = col_elem_bytes(cv.dtype)
                            if not table.is_decoded(c):
                                continue
                            p_addrs.append(UInt64(cv.addr))
                            p_bytes.append(UInt64(n * eb))
                            p_aligns.append(Int32(eb))
                            var nb = len(table._table[].cols[c].validity)
                            if nb > 0 and cv.validity != 0:
                                p_addrs.append(UInt64(cv.validity))
                                p_bytes.append(UInt64((n + 7) // 8))
                                p_aligns.append(Int32(1))
                        var pin = metal_jit_pin_buffers(p_addrs, p_bytes, p_aligns)
                        if pin != 0:
                            s.metal_pin = pin
                            for c in range(table.columns()):
                                var cv = table.col_view(c)
                                s.data_addr.append(cv.addr)
                                s.col_dtype.append(cv.dtype)
                                s.valid_addr.append(cv.validity)
                                s.vec_addr.append(0)
                            s.bytes = need
                            s.resident = True
                            return
            var budget = gpu_budget(ctx)
            if s.need > budget:
                s.oom_free = 0
                return
            try:
                if gpu_fail_piece() == 0:
                    raise Error(INJECTED_OOM)
                for c in range(table.columns()):
                    var cv = table.col_view(c)
                    var dt = plan_dt[c]
                    if not table.is_decoded(c):
                        s.data_addr.append(0)
                        s.col_dtype.append(dt)
                        s.valid_addr.append(0)
                        s.vec_addr.append(0)
                        continue
                    if dt == COL_DT_U8 and n > 0:
                        var buf = ctx.enqueue_create_buffer[DType.uint8](n)
                        if cv.dtype == COL_DT_U8:
                            ctx.enqueue_copy(dst_buf=buf, src_ptr=ptr_at[Pointer[UInt8, MutAnyOrigin]](cv.addr))
                        else:
                            var h_u8 = List[UInt8](unsafe_uninit_length=n)
                            _pack_u8(cv.addr, Int(h_u8.unsafe_ptr()), n)
                            ctx.enqueue_copy(dst_buf=buf, src_ptr=h_u8.unsafe_ptr())
                            ctx.synchronize()                    # keep h_u8 alive until H2D finishes; avoids holding all staging buffers at once
                            _ = h_u8^
                        s.data_addr.append(Int(buf.unsafe_ptr()))
                        mem[].data_u8.append(buf^)
                        s.bytes += n
                    elif dt == COL_DT_I32 and n > 0:
                        var buf = ctx.enqueue_create_buffer[DType.int32](n)
                        if cv.dtype == COL_DT_I32:
                            ctx.enqueue_copy(dst_buf=buf, src_ptr=ptr_at[Pointer[Int32, MutAnyOrigin]](cv.addr))
                        else:
                            var h_i32 = List[Int32](unsafe_uninit_length=n)
                            _pack_i32(cv.addr, Int(h_i32.unsafe_ptr()), n)
                            ctx.enqueue_copy(dst_buf=buf, src_ptr=h_i32.unsafe_ptr())
                            ctx.synchronize()                    # keep h_i32 alive until H2D finishes
                            _ = h_i32^
                        s.data_addr.append(Int(buf.unsafe_ptr()))
                        mem[].data_i32.append(buf^)
                        s.bytes += 4 * n
                    else:
                        var buf = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
                        if n > 0:                            # an empty column has no host memory to copy from
                            if cv.elem_bytes() == 8:
                                ctx.enqueue_copy(dst_buf=buf, src_ptr=ptr_at[Pointer[Int64, MutAnyOrigin]](cv.addr))
                            else:
                                var h_i64 = cv.to_i64_list()
                                ctx.enqueue_copy(dst_buf=buf, src_ptr=h_i64.unsafe_ptr())
                                ctx.synchronize()            # keep h_i64 alive until H2D finishes
                                _ = h_i64^
                        s.data_addr.append(Int(buf.unsafe_ptr()))
                        mem[].data.append(buf^)
                        s.bytes += 8 * max(n, 1)
                    s.col_dtype.append(dt)
                    var nbytes = len(table._table[].cols[c].validity)
                    if nbytes > 0:
                        var vb = ctx.enqueue_create_buffer[DType.uint8](nbytes)
                        ctx.enqueue_copy(dst_buf=vb, src_ptr=table._table[].cols[c].validity.unsafe_ptr())
                        s.valid_addr.append(Int(vb.unsafe_ptr()))
                        mem[].valid.append(vb^)
                        s.bytes += nbytes
                    else:
                        s.valid_addr.append(0)
                    var nv = len(table._table[].cols[c].vecs)
                    if nv > 0:                               # F-224: a VECTOR column goes up once as one float32 buffer
                        var fb = ctx.enqueue_create_buffer[DType.float32](nv)
                        ctx.enqueue_copy(dst_buf=fb, src_ptr=table._table[].cols[c].vecs.unsafe_ptr())
                        s.vec_addr.append(Int(fb.unsafe_ptr()))
                        mem[].vecs.append(fb^)
                        s.bytes += 4 * nv
                    else:
                        s.vec_addr.append(0)
                ctx.synchronize()                            # the host columns may be freed or changed after this returns
                s.resident = True
            except e:
                try:
                    ctx.synchronize()
                except:
                    pass
                mem[].data = List[DeviceBuffer[DType.int64]]()          # what went up is given back
                mem[].data_i32 = List[DeviceBuffer[DType.int32]]()
                mem[].data_u8 = List[DeviceBuffer[DType.uint8]]()
                mem[].valid = List[DeviceBuffer[DType.uint8]]()
                mem[].vecs = List[DeviceBuffer[DType.float32]]()
                s.data_addr = List[Int]()
                s.col_dtype = List[Int32]()
                s.valid_addr = List[Int]()
                s.vec_addr = List[Int]()
                s.bytes = 0
                s.oom_free = max(gpu_free_bytes(ctx), 1)
        else:
            raise Error(NO_GPU_MESSAGE)

    def __init__(out self, scan: ParquetScan, compact: Int = -1) raises:
        """W6.2: streams `scan`'s row groups directly into compact GPU buffers on the default GPU (device 0),
        without materializing the full host table."""
        comptime if HAS_GPU:
            if not gpu_available():
                raise Error("DeviceTable: no GPU found" + old_gpu_note())
            self = Self(scan, DeviceContext(), compact)
        else:
            raise Error(NO_GPU_MESSAGE)

    def __init__(out self, scan: ParquetScan, ctx: DeviceContext[], compact: Int = -1) raises:
        """W6.2: streams `scan` directly into a compact `DeviceTable` on `ctx` with upfront width selection
        (no widen-on-overflow) and bounded host staging RAM (~256-384 MiB even for 1B+ rows)."""
        comptime if HAS_GPU:
            if scan.is_csv():
                raise Error("DeviceTable(scan): streaming upload supports Parquet scans (not CSV scans)")
            scan.check_unchanged()
            var n = scan.rows()
            var ncols = scan.schema.columns()
            self._s = ArcPointer(_DeviceState(scan.schema, n))
            var mem = unsafe_alloc[_GpuMemory](1)
            mem.unsafe_write(_GpuMemory(ctx.copy()))
            self._s[].gpu = Int(mem)
            ref s = self._s[]
            s.scan = scan.copy()
            s.scan_id = scan.scan_identity()
            s.scan_size = scan.file_bytes()
            try:
                var st = stat(scan.path())
                s.scan_mtime_ns = Int64(st.st_mtimespec.as_nanoseconds())
            except:
                s.scan_mtime_ns = -1

            var do_compact = (compact == 1) or (compact < 0 and n >= COMPACT_MIN_ROWS and gpu_budget_override(Int(ctx.id())) < 0)
            var plan_dt = List[Int32]()
            var has_valid = List[Bool]()
            var need = 0
            for c in range(ncols):
                var dt: Int32 = scan.compact_dtype(c) if do_compact else (COL_DT_F64 if scan.schema.kind(c) == FLOAT else COL_DT_I64)
                var elem_sz = col_elem_bytes(dt)
                var hv = n > 0 and scan.might_have_nulls(c)
                plan_dt.append(dt)
                has_valid.append(hv)
                need += elem_sz * max(n, 1)
                if hv:
                    need += (n + 7) // 8
                if scan.schema.kind(c) == VECTOR and n > 0:
                    need += 4 * n * scan.schema.dim(c)
            s.need = need
            var budget = gpu_budget(ctx)
            if s.need > budget:
                s.oom_free = 0
                return

            var data_idx = List[Int](length=ncols, fill=-1)
            var valid_idx = List[Int](length=ncols, fill=-1)
            var vec_idx = List[Int](length=ncols, fill=-1)
            var stg_u8 = List[HostBuffer[DType.uint8]]()
            var stg_i32 = List[HostBuffer[DType.int32]]()
            var stg_i64 = List[HostBuffer[DType.int64]]()
            var fatal_error = String()
            var in_gpu_alloc = False
            try:
                in_gpu_alloc = True
                if gpu_fail_piece() == 0:
                    raise Error(INJECTED_OOM)
                # 1. Allocate contiguous device buffers for all n rows
                for c in range(ncols):
                    var dt = plan_dt[c]
                    if dt == COL_DT_U8 and n > 0:
                        var buf = ctx.enqueue_create_buffer[DType.uint8](n)
                        s.data_addr.append(Int(buf.unsafe_ptr()))
                        data_idx[c] = len(mem[].data_u8)
                        mem[].data_u8.append(buf^)
                        s.bytes += n
                    elif dt == COL_DT_I32 and n > 0:
                        var buf = ctx.enqueue_create_buffer[DType.int32](n)
                        s.data_addr.append(Int(buf.unsafe_ptr()))
                        data_idx[c] = len(mem[].data_i32)
                        mem[].data_i32.append(buf^)
                        s.bytes += 4 * n
                    else:
                        var buf = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
                        s.data_addr.append(Int(buf.unsafe_ptr()))
                        data_idx[c] = len(mem[].data)
                        mem[].data.append(buf^)
                        s.bytes += 8 * max(n, 1)
                    s.col_dtype.append(dt)
                    if has_valid[c]:
                        var vbytes = (n + 7) // 8
                        var vb = ctx.enqueue_create_buffer[DType.uint8](vbytes)
                        s.valid_addr.append(Int(vb.unsafe_ptr()))
                        valid_idx[c] = len(mem[].valid)
                        mem[].valid.append(vb^)
                        s.bytes += vbytes
                    else:
                        s.valid_addr.append(0)
                    if scan.schema.kind(c) == VECTOR and n > 0:
                        var nv = n * scan.schema.dim(c)
                        var fb = ctx.enqueue_create_buffer[DType.float32](nv)
                        s.vec_addr.append(Int(fb.unsafe_ptr()))
                        vec_idx[c] = len(mem[].vecs)
                        mem[].vecs.append(fb^)
                        s.bytes += 4 * nv
                    else:
                        s.vec_addr.append(0)

                # 2. Stream row groups in parallel CPU batches -> pinned host staging -> contiguous H2D sub-buffers
                var nrg = scan.row_groups()
                if n > 0 and nrg > 0:
                    var all_cols = List[Int]()
                    for c in range(ncols):
                        all_cols.append(c)
                    var max_rg_rows = 1
                    for g in range(nrg):
                        var gr = scan.group_rows(g)
                        if gr > max_rg_rows:
                            max_rg_rows = gr
                    var rg_dec_bytes = max(max_rg_rows * max(ncols, 1) * 8, 1)
                    var batch_rgs = max(1, min(min(core_count(), 16), (256 * 1024 * 1024) // rg_dec_bytes))
                    var stage_rows_cap = min(n, max_rg_rows * batch_rgs)

                    var stg_idx = List[Int](length=ncols, fill=-1)
                    for c in range(ncols):
                        var dt = plan_dt[c]
                        if dt == COL_DT_U8:
                            stg_idx[c] = len(stg_u8)
                            stg_u8.append(ctx.enqueue_create_host_buffer[DType.uint8](stage_rows_cap))
                        elif dt == COL_DT_I32:
                            stg_idx[c] = len(stg_i32)
                            stg_i32.append(ctx.enqueue_create_host_buffer[DType.int32](stage_rows_cap))
                        else:
                            stg_idx[c] = len(stg_i64)
                            stg_i64.append(ctx.enqueue_create_host_buffer[DType.int64](stage_rows_cap))
                    ctx.synchronize()                # ensure pinned staging allocations exist before writing
                    in_gpu_alloc = False

                    var tail_bytes = List[UInt8](length=ncols, fill=0)
                    var valid_dst_off = List[Int](length=ncols, fill=0)
                    var row0 = 0
                    var g = 0
                    while g < nrg:
                        var b_cnt = min(batch_rgs, nrg - g)
                        var rgs = _decode_rg_batch(scan, all_cols, g, b_cnt)
                        var b_rows = 0
                        for k in range(b_cnt):
                            b_rows += rgs[k].rows()
                        if b_rows == 0:
                            g += b_cnt
                            continue
                        if row0 + b_rows > n:
                            fatal_error = "DeviceTable(scan): decoded rows exceed Parquet footer row count"
                            raise Error(fatal_error)
                        var valid_chunks = List[List[UInt8]]()
                        var vec_chunks = List[List[Float32]]()
                        for c in range(ncols):
                            var dt = plan_dt[c]
                            var off = 0
                            if dt == COL_DT_U8:
                                var hb_a = Int(stg_u8[stg_idx[c]].unsafe_ptr())
                                for k in range(b_cnt):
                                    var nr = rgs[k].rows()
                                    if nr == 0:
                                        continue
                                    var cv = rgs[k].col_view(c)
                                    if cv.dtype == COL_DT_U8:
                                        _ = external_call["memcpy", Int](hb_a + off, cv.addr, nr)
                                    elif cv.dtype == COL_DT_I32:
                                        var sp = ptr_at[Pointer[Int32, ImmutAnyOrigin]](cv.addr)
                                        var dp = ptr_at[Pointer[UInt8, MutAnyOrigin]](hb_a + off)
                                        for i in range(nr):
                                            var v = sp[i]
                                            if v < 0 or v > 255:
                                                fatal_error = "DeviceTable(scan): Parquet footer statistics lied for UInt8 column `" + scan.schema.name(c) + "`"
                                                raise Error(fatal_error)
                                            dp[i] = UInt8(v)
                                    else:
                                        if not _pack_u8_checked(cv.addr, hb_a + off, nr):
                                            fatal_error = "DeviceTable(scan): Parquet footer statistics lied for UInt8 column `" + scan.schema.name(c) + "`"
                                            raise Error(fatal_error)
                                    off += nr
                                var dst = mem[].data_u8[data_idx[c]].create_sub_buffer[DType.uint8](row0, b_rows)
                                ctx.enqueue_copy(dst_buf=dst, src_ptr=stg_u8[stg_idx[c]].unsafe_ptr())
                            elif dt == COL_DT_I32:
                                var hb_a = Int(stg_i32[stg_idx[c]].unsafe_ptr())
                                for k in range(b_cnt):
                                    var nr = rgs[k].rows()
                                    if nr == 0:
                                        continue
                                    var cv = rgs[k].col_view(c)
                                    if cv.dtype == COL_DT_I32:
                                        _ = external_call["memcpy", Int](hb_a + 4 * off, cv.addr, nr * 4)
                                    elif cv.dtype == COL_DT_U8:
                                        var sp = ptr_at[Pointer[UInt8, ImmutAnyOrigin]](cv.addr)
                                        var dp = ptr_at[Pointer[Int32, MutAnyOrigin]](hb_a + 4 * off)
                                        for i in range(nr):
                                            dp[i] = Int32(sp[i])
                                    else:
                                        if not _pack_i32_checked(cv.addr, hb_a + 4 * off, nr):
                                            fatal_error = "DeviceTable(scan): Parquet footer statistics lied for Int32 column `" + scan.schema.name(c) + "`"
                                            raise Error(fatal_error)
                                    off += nr
                                var dst = mem[].data_i32[data_idx[c]].create_sub_buffer[DType.int32](row0, b_rows)
                                ctx.enqueue_copy(dst_buf=dst, src_ptr=stg_i32[stg_idx[c]].unsafe_ptr())
                            else:
                                var hb_a = Int(stg_i64[stg_idx[c]].unsafe_ptr())
                                for k in range(b_cnt):
                                    var nr = rgs[k].rows()
                                    if nr == 0:
                                        continue
                                    var cv = rgs[k].col_view(c)
                                    cv.copy_range_to_i64(0, nr, hb_a + 8 * off)
                                    off += nr
                                var dst = mem[].data[data_idx[c]].create_sub_buffer[DType.int64](row0, b_rows)
                                ctx.enqueue_copy(dst_buf=dst, src_ptr=stg_i64[stg_idx[c]].unsafe_ptr())

                            # Validity bitmap: verify null-free claims or bit-shift concatenate across row groups
                            if not has_valid[c]:
                                for k in range(b_cnt):
                                    if rgs[k].null_count(c) > 0:
                                        fatal_error = "DeviceTable(scan): Parquet footer statistics lied about zero nulls for column `" + scan.schema.name(c) + "`"
                                        raise Error(fatal_error)
                            else:
                                var vchunk = List[UInt8](capacity=(b_rows + 8) // 8 + 1)
                                var r_cur = row0
                                var tb = tail_bytes[c]
                                for k in range(b_cnt):
                                    var nr = rgs[k].rows()
                                    if nr == 0:
                                        continue
                                    _ = _concat_valid_rg(rgs[k].col_view(c).validity, nr, r_cur, tb, vchunk)
                                    r_cur += nr
                                tail_bytes[c] = tb
                                var n_full = len(vchunk)
                                if n_full > 0:
                                    var vdst = mem[].valid[valid_idx[c]].create_sub_buffer[DType.uint8](valid_dst_off[c], n_full)
                                    ctx.enqueue_copy(dst_buf=vdst, src_ptr=vchunk.unsafe_ptr())
                                    valid_dst_off[c] += n_full
                                    valid_chunks.append(vchunk^)

                            # VECTOR column float32 data
                            if vec_idx[c] >= 0:
                                var d = scan.schema.dim(c)
                                var fchunk = List[Float32](unsafe_uninit_length=b_rows * d)
                                var foff = 0
                                for k in range(b_cnt):
                                    var nr = rgs[k].rows()
                                    if nr == 0:
                                        continue
                                    var nv_k = nr * d
                                    _ = external_call["memcpy", Int](Int(fchunk.unsafe_ptr()) + 4 * foff, Int(rgs[k].vectors(c).unsafe_ptr()), 4 * nv_k)
                                    foff += nv_k
                                var fdst = mem[].vecs[vec_idx[c]].create_sub_buffer[DType.float32](row0 * d, b_rows * d)
                                ctx.enqueue_copy(dst_buf=fdst, src_ptr=fchunk.unsafe_ptr())
                                vec_chunks.append(fchunk^)

                        # Sync before freeing rgs / valid_chunks / vec_chunks and reusing pinned staging buffers
                        ctx.synchronize()
                        _ = valid_chunks^
                        _ = vec_chunks^
                        _ = rgs^
                        row0 += b_rows
                        g += b_cnt

                    if row0 != n:
                        fatal_error = "DeviceTable(scan): decoded row count (" + String(row0) + ") differs from Parquet footer (" + String(n) + ")"
                        raise Error(fatal_error)

                    # Flush final partial validity byte if n is not a multiple of 8
                    if (n & 7) != 0:
                        var final_bytes = List[List[UInt8]]()
                        for c in range(ncols):
                            if has_valid[c]:
                                var fb: List[UInt8] = [tail_bytes[c]]
                                var vdst = mem[].valid[valid_idx[c]].create_sub_buffer[DType.uint8](valid_dst_off[c], 1)
                                ctx.enqueue_copy(dst_buf=vdst, src_ptr=fb.unsafe_ptr())
                                final_bytes.append(fb^)
                        ctx.synchronize()
                        _ = final_bytes^
                in_gpu_alloc = False
                ctx.synchronize()
                _ = stg_u8^, stg_i32^, stg_i64^
                s.resident = True
            except e:
                try:
                    ctx.synchronize()
                except:
                    pass
                _ = stg_u8^, stg_i32^, stg_i64^
                mem[].data = List[DeviceBuffer[DType.int64]]()
                mem[].data_i32 = List[DeviceBuffer[DType.int32]]()
                mem[].data_u8 = List[DeviceBuffer[DType.uint8]]()
                mem[].valid = List[DeviceBuffer[DType.uint8]]()
                mem[].vecs = List[DeviceBuffer[DType.float32]]()
                s.data_addr = List[Int]()
                s.col_dtype = List[Int32]()
                s.valid_addr = List[Int]()
                s.vec_addr = List[Int]()
                s.bytes = 0
                if fatal_error.byte_length() > 0 or not in_gpu_alloc:
                    s.live = False
                    raise Error(fatal_error if fatal_error.byte_length() > 0 else String(e))
                s.oom_free = max(gpu_free_bytes(ctx), 1)
        else:
            raise Error(NO_GPU_MESSAGE)

    def context(self) raises -> DeviceContext[]:
        comptime if HAS_GPU:
            if self._s[].gpu == 0:
                raise Error("the DeviceTable was released")
            return ptr_at[Pointer[_GpuMemory, MutAnyOrigin]](self._s[].gpu)[].ctx.copy()
        else:
            raise Error(NO_GPU_MESSAGE)

    def rows(self) -> Int:
        return self._s[].rows

    def bytes(self) -> Int:
        """Device memory held (0 after `release`)."""
        return self._s[].bytes if self._s[].live else 0

    def is_live(self) -> Bool:
        return self._s[].live

    def is_resident(self) -> Bool:
        """F-189: the columns are on the device. False for a table over the GPU budget (queries upload row ranges)."""
        return self._s[].live and self._s[].resident

    def has_device_buffers(self) -> Bool:
        """True when this DeviceTable holds MAX GPU DeviceBuffers (not an Apple Silicon host-pinned zero-copy table)."""
        return self._s[].live and self._s[].resident and self._s[].metal_pin == 0

    def metal_pin(self) -> Int:
        """Wave 7A (Apple Silicon): persistent zero-copy MTLBuffer handle (0 on Linux or non-pinned tables)."""
        return self._s[].metal_pin if self._s[].live else 0

    def needed_bytes(self) -> Int:
        """The device bytes a whole upload of the table takes (what `bytes()` is once it is resident)."""
        return self._s[].need

    def piece_uploads(self) -> Int:
        """F-196: device buffers (a piece's column values or validity bitmap) uploaded for queries on a table over the budget, since
        the handle was made. A query that finds its pieces still resident adds none for them."""
        comptime if HAS_GPU:
            if self._s[].res != 0:
                return ptr_at[Pointer[_Resident, MutAnyOrigin]](self._s[].res)[].uploads
        return 0

    def piece_buffers(self) -> Int:
        """F-196: device buffers of pieces kept between queries now."""
        comptime if HAS_GPU:
            if self._s[].res != 0:
                return len(ptr_at[Pointer[_Resident, MutAnyOrigin]](self._s[].res)[].key)
        return 0

    def piece_bytes(self) -> Int:
        """F-196: device bytes of those buffers (never more than the GPU budget less the query's own buffers)."""
        comptime if HAS_GPU:
            if self._s[].res != 0:
                return ptr_at[Pointer[_Resident, MutAnyOrigin]](self._s[].res)[].held
        return 0

    def oom_free(self) -> Int:
        """Free device bytes when a query on this table last ran out of memory, 0 if none did (AUTO stays on the CPU until
        GPU_RETRY_FACTOR_PERCENT of that is free)."""
        return self._s[].oom_free

    def remember_oom(self, free: Int):
        self._s[].oom_free = max(free, 1)

    def forget_oom(self):
        self._s[].oom_free = 0

    def is_scan(self) -> Bool:
        """W6.2: True when this DeviceTable was streamed directly from a `ParquetScan` (no host table)."""
        return self._s[].scan_id != 0

    def shared_table(self) -> SharedTable:
        """The underlying `SharedTable` (or scan schema for a scan-backed `DeviceTable`)."""
        return self._s[].table

    def parquet_scan(self) -> Optional[ParquetScan]:
        """The underlying `ParquetScan` for a scan-backed `DeviceTable`, or `None` for a table-backed one."""
        return self._s[].scan.copy()

    def mirrors(self, table: SharedTable) -> Bool:
        """Was this made from `table` (the same shared columns, not merely an equal-looking table)? The device table
        holds the table's handle, so the columns it mirrors cannot be freed and their address reused by another."""
        return self._s[].scan_id == 0 and Int(self._s[].table._table[].cols.unsafe_ptr()) == Int(table._table[].cols.unsafe_ptr())

    def mirrors_scan(self, scan: ParquetScan) -> Bool:
        """W6.2: Was this made from `scan` (the same shared `_ScanInfo`)?"""
        return self._s[].scan_id != 0 and self._s[].scan_id == scan.scan_identity()

    def scan_unchanged(self) -> Bool:
        """W6.2: True when the underlying scan file's size and mtime still match what was uploaded."""
        if self._s[].scan_id == 0 or not self._s[].scan:
            return True
        ref sc = self._s[].scan.value()
        try:
            sc.check_unchanged()
            if self._s[].scan_mtime_ns >= 0:
                var st = stat(sc.path())
                if Int64(st.st_mtimespec.as_nanoseconds()) != self._s[].scan_mtime_ns:
                    return False
        except:
            return False
        return True

    def data_address(self, c: Int) -> Int:
        return self._s[].data_addr[c]

    def col_dtype(self, c: Int) -> Int32:
        """GPU storage dtype for column `c`: 0=Int32, 1=Int64, 3=Float64, 4=UInt8."""
        if c < len(self._s[].col_dtype):
            return self._s[].col_dtype[c]
        return Int32(1)

    def validity_address(self, c: Int) -> Int:
        return self._s[].valid_addr[c]

    def vector_address(self, c: Int) -> Int:
        """F-224: the device address of VECTOR column `c`'s rows * dim float32 values (row-major, as on the host); 0 for any other
        kind, a table that is not resident, or one with no rows."""
        if not self.is_resident() or c >= len(self._s[].vec_addr):
            return 0
        return self._s[].vec_addr[c]

    def group_buffers(self, c: Int, layout: GroupLayout) raises -> Tuple[Int, Int, Int]:
        """F-225 review: the device addresses of column `c`'s group layout (ids, order, offs as int32; `layout` is the table's, vgroups.mojo),
        uploaded the first time a query asks and kept with the table's other buffers until the handle is released. One thread at a time, as
        the residency state (see the struct's note). Raises when the table is not resident."""
        comptime if HAS_GPU:
            if not self.is_resident() or self._s[].gpu == 0:
                raise Error("the DeviceTable is not resident")
            var mem = ptr_at[Pointer[_GpuMemory, MutAnyOrigin]](self._s[].gpu)
            for i in range(len(mem[].grp_cols)):
                if mem[].grp_cols[i] == c:
                    return (Int(mem[].grp[3 * i].unsafe_ptr()), Int(mem[].grp[3 * i + 1].unsafe_ptr()), Int(mem[].grp[3 * i + 2].unsafe_ptr()))
            var lists: List[Int] = [Int(layout.ids.unsafe_ptr()), Int(layout.order.unsafe_ptr()), Int(layout.offs.unsafe_ptr())]
            var sizes: List[Int] = [len(layout.ids), len(layout.order), len(layout.offs)]
            for j in range(3):
                var b = mem[].ctx.enqueue_create_buffer[DType.int32](max(sizes[j], 1))
                if sizes[j] > 0:
                    mem[].ctx.enqueue_copy(dst_buf=b, src_ptr=ptr_at[Pointer[Int32, MutAnyOrigin]](lists[j]))
                mem[].grp.append(b^)
            mem[].ctx.synchronize()
            mem[].grp_cols.append(c)
            self._s[].bytes += 4 * (sizes[0] + sizes[1] + sizes[2])
            var i = len(mem[].grp_cols) - 1
            return (Int(mem[].grp[3 * i].unsafe_ptr()), Int(mem[].grp[3 * i + 1].unsafe_ptr()), Int(mem[].grp[3 * i + 2].unsafe_ptr()))
        else:
            raise Error(NO_GPU_MESSAGE)

    def copy_vectors_to(self, c: Int, mut out: List[Float32]) raises:
        """F-224: copies VECTOR column `c` back from the device into `out` (resized to rows * dim): a check that the upload is the column."""
        comptime if HAS_GPU:
            var a = self.vector_address(c)
            if a == 0:
                raise Error("column " + String(c) + " has no vectors on the device")
            var n = len(self._s[].table._table[].cols[c].vecs)
            out.resize(n, 0)
            var mem = ptr_at[Pointer[_GpuMemory, MutAnyOrigin]](self._s[].gpu)
            for i in range(len(mem[].vecs)):
                if Int(mem[].vecs[i].unsafe_ptr()) == a:
                    mem[].ctx.enqueue_copy(dst_ptr=out.unsafe_ptr(), src_buf=mem[].vecs[i])
                    mem[].ctx.synchronize()
                    return
            raise Error("internal: the vector buffer is not the device table's")
        else:
            raise Error(NO_GPU_MESSAGE)

    def release(self):
        """Frees the device memory for every copy of this handle (the document closed). Call it when no query on this
        table is running: the app queries from one thread, so there is no lock, and a launch still in flight would
        read freed memory."""
        ref s = self._s[]
        if not s.live:
            return
        s._free_gpu()
        s.data_addr = List[Int]()
        s.valid_addr = List[Int]()
        s.bytes = 0
        s.live = False


struct _ScanDevice(Movable):
    """What one streamed GPU scan keeps on the device: its context and one set of column buffers (and validity bitmaps)
    that every decoded row group is copied into in turn, grown when a group is bigger than the last, never freed between
    groups (an allocation and free of the group's columns cost about as much as the copy). Built and used only inside
    `comptime if HAS_GPU`."""
    var ctx: DeviceContext[]
    var data: List[DeviceBuffer[DType.int64]]
    var data_cap: List[Int]
    var valid: List[DeviceBuffer[DType.uint8]]
    var valid_cap: List[Int]
    var data_addr: List[Int]                         # of the group last loaded
    var valid_addr: List[Int]                        # 0: that column has no nulls in it
    var host: List[List[HostBuffer[DType.int64]]]    # two sets of pinned host buffers, one per column: a decoded row group
    var host_cap: List[List[Int]]                    #   is written into one set while the other is copied to the device

    def __init__(out self, var ctx: DeviceContext[]):
        self.ctx = ctx^
        self.data = List[DeviceBuffer[DType.int64]]()
        self.data_cap = List[Int]()
        self.valid = List[DeviceBuffer[DType.uint8]]()
        self.valid_cap = List[Int]()
        self.data_addr = List[Int]()
        self.valid_addr = List[Int]()
        self.host = List[List[HostBuffer[DType.int64]]]()
        self.host_cap = List[List[Int]]()
        for _ in range(2):
            self.host.append(List[HostBuffer[DType.int64]]())
            self.host_cap.append(List[Int]())


def _new_context() raises -> Int:
    """The device side of a streamed scan (a DeviceContext on the default GPU and its reusable column buffers), on the
    heap, by address; 0 on a build without GPU code or a machine without a GPU. No GPU symbol is named outside
    `comptime if HAS_GPU`."""
    comptime if HAS_GPU:
        if not gpu_available():
            return 0
        var mem = unsafe_alloc[_ScanDevice](1)
        mem.unsafe_write(_ScanDevice(DeviceContext()))
        return Int(mem)
    else:
        return 0


def _context_on(ctx: DeviceContext[]) -> Int:
    """The same, on the caller's `DeviceContext` (F-189: a table's row ranges are staged on the app's device)."""
    comptime if HAS_GPU:
        var mem = unsafe_alloc[_ScanDevice](1)
        mem.unsafe_write(_ScanDevice(ctx.copy()))
        return Int(mem)
    else:
        return 0


def _free_context(addr: Int):
    comptime if HAS_GPU:
        if addr != 0:
            var p = ptr_at[Pointer[_ScanDevice, MutAnyOrigin]](addr)
            try:
                p[].ctx.synchronize()                    # nothing in flight when the buffers go
            except:
                pass
            p[].host = List[List[HostBuffer[DType.int64]]]()       # the buffers first, then the context they hang off
            p[].data = List[DeviceBuffer[DType.int64]]()
            p[].valid = List[DeviceBuffer[DType.uint8]]()
            _ = p.unsafe_take_pointee()
            p.unsafe_free()


def _scan_context(addr: Int) raises -> DeviceContext[]:
    comptime if HAS_GPU:
        return ptr_at[Pointer[_ScanDevice, MutAnyOrigin]](addr)[].ctx.copy()
    else:
        raise Error(NO_GPU_MESSAGE)


def _pinned_prepare(addr: Int, which: Int, ncols: Int, rows: Int) raises -> List[Int]:
    """Pinned host buffers of `rows` Int64 for `ncols` columns in set `which` (0 or 1), grown when too small (only a set the
    device is not copying from may be asked for), and their addresses: a decoded row group is written straight into them
    (`ParquetScan.read_group_into`) and copied to the device from there, at the bus's full speed and without a host copy."""
    var out = List[Int]()
    comptime if HAS_GPU:
        ref m = ptr_at[Pointer[_ScanDevice, MutAnyOrigin]](addr)[]
        for c in range(ncols):
            if c >= len(m.host[which]):
                m.host[which].append(m.ctx.enqueue_create_host_buffer[DType.int64](max(rows, 1)))
                m.host_cap[which].append(max(rows, 1))
            elif m.host_cap[which][c] < rows:
                m.host[which][c] = m.ctx.enqueue_create_host_buffer[DType.int64](rows)
                m.host_cap[which][c] = rows
            out.append(Int(m.host[which][c].unsafe_ptr()))
        m.ctx.synchronize()                              # (the buffers exist before anything is written into them)
    return out^


def _stage_load(addr: Int, table: SharedTable, ext: List[Int] = List[Int](), rows: Int = -1) raises:
    """Copies the table's columns (and the validity bitmaps of those that have nulls) into the scan's device buffers,
    growing them when the table has more rows than any before, and waits for the copies: the host columns may change after
    this returns. `_stage_data` / `_stage_valid` then give the device addresses."""
    comptime if HAS_GPU:
        ref m = ptr_at[Pointer[_ScanDevice, MutAnyOrigin]](addr)[]
        var n = table.rows() if rows < 0 else rows           # (ext: the values are in the caller's buffers, the table has none)
        m.data_addr = List[Int]()
        m.valid_addr = List[Int]()
        var wide_bufs = List[List[Int64]]()
        for c in range(table.columns()):
            if c >= len(m.data):                      # a column not seen before: its buffers
                m.data.append(m.ctx.enqueue_create_buffer[DType.int64](max(n, 1)))
                m.data_cap.append(max(n, 1))
                m.valid.append(m.ctx.enqueue_create_buffer[DType.uint8](1))
                m.valid_cap.append(1)
            elif m.data_cap[c] < n:                    # a bigger group: a bigger buffer (the old one is idle)
                m.data[c] = m.ctx.enqueue_create_buffer[DType.int64](n)
                m.data_cap[c] = n
            if n > 0:
                if len(ext) > 0:
                    var dst = m.data[c].create_sub_buffer[DType.int64](0, n)           # (a copy moves the whole buffer it is given: only n elements)
                    m.ctx.enqueue_copy(dst_buf=dst, src_ptr=ptr_at[Pointer[Int64, MutAnyOrigin]](ext[c]))
                else:
                    var dst = m.data[c].create_sub_buffer[DType.int64](0, n)
                    var cv = table.col_view(c)
                    if cv.elem_bytes() == 8:
                        m.ctx.enqueue_copy(dst_buf=dst, src_ptr=ptr_at[Pointer[Int64, MutAnyOrigin]](cv.addr))
                    else:
                        var w = cv.to_i64_list()
                        m.ctx.enqueue_copy(dst_buf=dst, src_ptr=w.unsafe_ptr())
                        wide_bufs.append(w^)
            m.data_addr.append(Int(m.data[c].unsafe_ptr()))
            var nbytes = len(table._table[].cols[c].validity)
            if nbytes > 0:
                if m.valid_cap[c] < nbytes:
                    m.valid[c] = m.ctx.enqueue_create_buffer[DType.uint8](nbytes)
                    m.valid_cap[c] = nbytes
                var vdst = m.valid[c].create_sub_buffer[DType.uint8](0, nbytes)
                m.ctx.enqueue_copy(dst_buf=vdst, src_ptr=table._table[].cols[c].validity.unsafe_ptr())
                m.valid_addr.append(Int(m.valid[c].unsafe_ptr()))
            else:
                m.valid_addr.append(0)
        m.ctx.synchronize()
        _ = wide_bufs^


def _stage_range(addr: Int, table: SharedTable, data_used: List[Bool], valid_used: List[Bool], r0: Int, rows: Int,
                 ext: List[Int] = List[Int]()) raises:
    """F-189: rows [r0, r0 + rows) of the columns a query reads (`data_used[c]`: its values, `valid_used[c]`: its validity
    bitmap) copied to the scan's device buffers, which are made exactly `rows` long (a copy moves a whole buffer: a longer one
    would read past the host column), and waited for. `r0` is a multiple of 8, so a bitmap slice starts on a byte.
    `ext`: the values are in these host buffers, not in the table (a scan's decoded row group). The bitmap goes up with 8 spare
    zero bytes after it (a kernel may read a word past the last row). `_stage_data` / `_stage_valid` give the addresses."""
    comptime if HAS_GPU:
        ref m = ptr_at[Pointer[_ScanDevice, MutAnyOrigin]](addr)[]
        m.data_addr = List[Int]()
        m.valid_addr = List[Int]()
        var hosts = List[List[UInt8]]()                  # (kept to the end: the copies read them until the wait)
        var wide_bufs = List[List[Int64]]()
        for c in range(table.columns()):
            if c >= len(m.data):
                m.data.append(m.ctx.enqueue_create_buffer[DType.int64](1))
                m.data_cap.append(1)
                m.valid.append(m.ctx.enqueue_create_buffer[DType.uint8](1))
                m.valid_cap.append(1)
            if data_used[c] and rows > 0:
                if m.data_cap[c] != rows:
                    m.data[c] = m.ctx.enqueue_create_buffer[DType.int64](rows)
                    m.data_cap[c] = rows
                if len(ext) > 0:
                    var src = ext[c] + 8 * r0
                    m.ctx.enqueue_copy(dst_buf=m.data[c], src_ptr=ptr_at[Pointer[Int64, MutAnyOrigin]](src))
                else:
                    var cv = table.col_view(c)
                    if cv.elem_bytes() == 8:
                        m.ctx.enqueue_copy(dst_buf=m.data[c], src_ptr=ptr_at[Pointer[Int64, MutAnyOrigin]](cv.addr + 8 * r0))
                    else:
                        var w = List[Int64](unsafe_uninit_length=rows)
                        cv.copy_range_to_i64(r0, rows, Int(w.unsafe_ptr()))
                        m.ctx.enqueue_copy(dst_buf=m.data[c], src_ptr=w.unsafe_ptr())
                        wide_bufs.append(w^)
            m.data_addr.append(Int(m.data[c].unsafe_ptr()))
            var have = len(table._table[].cols[c].validity)
            if valid_used[c] and have > 0:
                var first = r0 // 8
                var nb = (rows + 7) // 8
                var host = List[UInt8](length=nb + 8, fill=0)
                var src = table._table[].cols[c].validity.unsafe_ptr()
                for i in range(min(nb, have - first)):
                    host[i] = src[first + i]
                if m.valid_cap[c] != nb + 8:
                    m.valid[c] = m.ctx.enqueue_create_buffer[DType.uint8](nb + 8)
                    m.valid_cap[c] = nb + 8
                m.ctx.enqueue_copy(dst_buf=m.valid[c], src_ptr=host.unsafe_ptr())
                hosts.append(host^)
                m.valid_addr.append(Int(m.valid[c].unsafe_ptr()))
            else:
                m.valid_addr.append(0)
        m.ctx.synchronize()
        _ = hosts^
        _ = wide_bufs^


def _stage_data(addr: Int, c: Int) -> Int:
    comptime if HAS_GPU:
        return ptr_at[Pointer[_ScanDevice, MutAnyOrigin]](addr)[].data_addr[c]
    else:
        return 0


def _stage_valid(addr: Int, c: Int) -> Int:
    comptime if HAS_GPU:
        return ptr_at[Pointer[_ScanDevice, MutAnyOrigin]](addr)[].valid_addr[c]
    else:
        return 0


def _res_open(dt: DeviceTable) raises -> Int:
    """The address of the table's `_Resident`, made on first use with its second stream."""
    comptime if HAS_GPU:
        if dt._s[].res == 0:
            var ctx = dt.context()
            var mem = unsafe_alloc[_Resident](1)
            mem.unsafe_write(_Resident(DeviceContext(device_id=Int(ctx.id()))))
            dt._s[].res = Int(mem)
        return dt._s[].res
    else:
        return 0


def _res_begin(res: Int):
    """A new query: the pieces the last one used are no longer in use (its last two stay protected only while its own kernel runs)."""
    comptime if HAS_GPU:
        ptr_at[Pointer[_Resident, MutAnyOrigin]](res)[].stage += 2


def _res_resident(res: Int, r0: Int, rows: Int, data_used: List[Bool], valid_used: List[Bool]) -> Int:
    """How many of the buffers a piece needs are on the device already."""
    var n = 0
    comptime if HAS_GPU:
        ref m = ptr_at[Pointer[_Resident, MutAnyOrigin]](res)[]
        for c in range(len(data_used)):
            if data_used[c] and m.find(r0, rows, c * 2) >= 0:
                n += 1
            if valid_used[c] and m.find(r0, rows, c * 2 + 1) >= 0:
                n += 1
    return n


def _res_fill(res: Int, table: SharedTable, data_used: List[Bool], valid_used: List[Bool], r0: Int, rows: Int, limit: Int,
              fail: Bool, mut data: List[Int], mut valid: List[Int], mut hosts: List[List[UInt8]]) raises:
    """F-196: rows [r0, r0 + rows) of the columns a query reads, on the device: what is resident is reused, the rest is
    copied up on the second stream (older entries leave first to keep the held bytes under `limit`), and the call waits for the
    copies. It runs beside the kernel of the piece before, which is why that piece's entries are not evicted. `r0` is a
    multiple of 8, so a bitmap slice starts on a byte; a bitmap goes up with 8 spare zero bytes (a kernel may read a word past
    the last row). Returns the device addresses of the values and of the bitmaps (0: that column has none). `fail`: raise
    as an out-of-memory would (MXFRAME_GPU_FAIL_PIECE)."""
    comptime if HAS_GPU:
        ref m = ptr_at[Pointer[_Resident, MutAnyOrigin]](res)[]
        m.stage += 1
        if fail:
            raise Error(INJECTED_OOM)
        for c in range(table.columns()):
            for kind in range(2):
                var have = len(table._table[].cols[c].validity)
                if kind == 0 and (not data_used[c] or rows <= 0):
                    continue
                if kind == 1 and (not valid_used[c] or have == 0):
                    continue
                var key = c * 2 + kind
                var nb = (rows + 7) // 8
                var size = 8 * rows if kind == 0 else nb + 8
                var at = m.find(r0, rows, key)
                if at < 0:
                    m.make_room(size, limit)
                    var b = m.ctx.enqueue_create_buffer[DType.uint8](size)
                    if kind == 0:
                        var cv = table.col_view(c)
                        if cv.elem_bytes() == 8:
                            var src = cv.addr + 8 * r0
                            m.ctx.enqueue_copy(dst_buf=b, src_ptr=ptr_at[Pointer[UInt8, MutAnyOrigin]](src))
                        else:
                            var host = List[UInt8](unsafe_uninit_length=size)
                            cv.copy_range_to_i64(r0, rows, Int(host.unsafe_ptr()))
                            m.ctx.enqueue_copy(dst_buf=b, src_ptr=host.unsafe_ptr())
                            hosts.append(host^)
                    else:
                        var host = List[UInt8](length=size, fill=0)
                        var src = table._table[].cols[c].validity.unsafe_ptr()
                        for i in range(min(nb, have - r0 // 8)):
                            host[i] = src[r0 // 8 + i]
                        m.ctx.enqueue_copy(dst_buf=b, src_ptr=host.unsafe_ptr())
                        hosts.append(host^)
                    m.r0.append(r0)
                    m.rows.append(rows)
                    m.key.append(key)
                    m.buf.append(b^)
                    m.size.append(size)
                    m.used.append(m.stage)
                    m.held += size
                    m.uploads += 1
                    at = len(m.key) - 1
                m.used[at] = m.stage
                if kind == 0:
                    data[c] = Int(m.buf[at].unsafe_ptr())
                else:
                    valid[c] = Int(m.buf[at].unsafe_ptr())


def _res_stage(res: Int, table: SharedTable, data_used: List[Bool], valid_used: List[Bool], r0: Int, rows: Int, limit: Int,
               fail: Bool) raises -> Tuple[List[Int], List[Int]]:
    """`_res_fill`, then the wait for its copies (also when it failed half way: the host copies must outlive them)."""
    var data = List[Int](length=table.columns(), fill=0)
    var valid = List[Int](length=table.columns(), fill=0)
    var hosts = List[List[UInt8]]()                      # (kept to the end: the copies read them until the wait)
    comptime if HAS_GPU:
        ref m = ptr_at[Pointer[_Resident, MutAnyOrigin]](res)[]
        try:
            _res_fill(res, table, data_used, valid_used, r0, rows, limit, fail, data, valid, hosts)
        except e:
            try:
                m.ctx.synchronize()
            except:
                pass
            _ = hosts^                                   # (named here: Mojo would free them on entry to this branch, F-281)
            raise e^
        m.ctx.synchronize()
    _ = hosts^
    return (data^, valid^)


struct _ScanContext(Movable):
    """Owns the device side of one streamed GPU scan: `__del__` frees it, so every way out of the scan (a result, an
    overflow, a decode error, a failed allocation) gives the CUDA context and its buffers back."""
    var addr: Int                    # the address of the `_ScanDevice`, 0: none

    def __init__(out self, want: Bool) raises:
        self.addr = _new_context() if want else 0

    def __init__(out self, ctx: DeviceContext[]):
        self.addr = _context_on(ctx)

    def __del__(deinit self):
        _free_context(self.addr)
