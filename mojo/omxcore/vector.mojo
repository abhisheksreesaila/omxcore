"""Vectors and nearest-k on the GPU (F-224 / F-225, docs/plan.md; robotics ADR 0001).

A `VectorIndex` holds float32 vectors row-major, one per row of an engine table (row i of the index is row i of the
table), and an optional group id per row (an episode). Models stay outside the engine: vectors come in, ranked ids
go out. Search is a dot product (cosine when the caller hands in unit vectors), ordinary filters as a row bitmap
(Arrow layout, the engine's validity layout: bit i of byte i // 8), and an exact top-k:

    var idx = VectorIndex(dim=768)
    idx.add_rows(vectors, groups)           # List[Float32] of n * dim, List[Int] of n (or empty: no groups)
    idx.build()                             # group order and group means; uploads to the GPU when there is one
    var hits = idx.search(q, k=10, unit=VEC_GROUP_MEAN, keep=bitmap, exclude=groups_to_skip)

Units, as the Python reference `omxcore.robot.Index.search` (robot/search.py) does:
- VEC_ROWS        every row is ranked by dot(row, q)                                    (moments)
- VEC_GROUP_MAX   every group by its best row: max over its kept rows of dot(row, q)   (a phrase: the best moment of an episode)
- VEC_GROUP_MEAN  every group by dot(mean of its rows, normalised, q), all its rows     (by example: an episode's vector)
`keep` masks rows (VEC_ROWS, VEC_GROUP_MAX: a group's best is over its kept rows, so a group filter is a row mask built
from it) or groups (VEC_GROUP_MEAN); `exclude` lists groups to leave out (the examples themselves; an id with no group
raises). A group id with no rows, or whose rows hold a NaN or infinity, is never an answer; a NaN score is never an answer. Ties go to the lower id, so the CPU, the GPU and a brute force agree exactly whenever the
arithmetic is exact (tests use small-integer vectors for that).

The GPU path: one warp a row (or a group) computes the dot products with coalesced loads and a shuffle reduction,
then an exact top-k by bitonic sorts of 2,048-entry tiles in shared memory, tile winners merged until one tile is
left. k is at most 512. Without a GPU (or `-D MXFRAME_NO_GPU`) the CPU path computes the same answer.
"""
from std.math import ceildiv, sqrt
from std.memory import stack_allocation
from std.memory.alloc import unsafe_alloc
from std.sys.info import is_apple_gpu
from max.gpu.host import DeviceContext, DeviceBuffer
from max.gpu import thread_idx, block_idx, barrier
from max.gpu.primitives.warp import shuffle_down
from max.gpu.memory import AddressSpace
from .gpu import HAS_GPU, NO_GPU_MESSAGE, gpu_available

comptime VEC_ROWS = 0
comptime VEC_GROUP_MAX = 1
comptime VEC_GROUP_MEAN = 2
comptime VEC_MAX_K = 512

comptime _TILE = 2048          # entries a block sorts in shared memory: 2,048 * 8 bytes = 16 KB
comptime _BLOCK = 256          # threads a block (8 warps)
comptime _WARP = 32
comptime _NONE_ID = Int32.MAX  # padding sorts after every real id
comptime _KAS = AddressSpace.GLOBAL if is_apple_gpu() else AddressSpace.GENERIC
comptime _F32P = Pointer[Float32, MutUntrackedOrigin, address_space=_KAS]
comptime _I32P = Pointer[Int32, MutUntrackedOrigin, address_space=_KAS]
comptime _U8P = Pointer[UInt8, MutUntrackedOrigin, address_space=_KAS]


@fieldwise_init
struct Hit(ImplicitlyCopyable, Writable):
    """One answer: a row id (VEC_ROWS) or a group id, and its score."""
    var id: Int
    var score: Float32

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.id, ":", self.score)


@always_inline
def _before(sa: Float32, ia: Int32, sb: Float32, ib: Int32) -> Bool:
    """Does (sa, ia) rank before (sb, ib)? Higher score first, then the lower id."""
    return sa > sb or (sa == sb and ia < ib)


@always_inline
def _neg_inf() -> Float32:
    return Float32(from_bits=UInt32(0xFF800000))


@always_inline
def _bit(mask_addr: Int, i: Int) -> Bool:
    """Bit i of an Arrow-layout bitmap at `mask_addr` (0: every bit set)."""
    if mask_addr == 0:
        return True
    return (_U8P(unsafe_from_address=mask_addr)[i >> 3] >> UInt8(i & 7)) & 1 == 1


# ---- GPU kernels ---------------------------------------------------------------------------------------------------

@always_inline
def _warp_sum(v: Float32) -> Float32:
    var x = SIMD[DType.float32, 1](v)
    var off = _WARP // 2
    while off > 0:
        x += shuffle_down(x, UInt32(off))
        off //= 2
    return x[0]


def _scores_kernel(vecs_i: Int64, q_i: Int64, out_s_i: Int64, out_id_i: Int64, keep_i: Int64, gkeep_i: Int64, group_i: Int64,
                   n_i: Int64, dim_i: Int64):
    """One warp a row: out_s[r] = dot(vecs[r], q); -inf when `keep` clears row r, when `gkeep` clears its group
    (group[r], or r itself when `group_i` is 0: the rows are groups), or when the dot product is NaN. out_id[r] = r."""
    var n = Int(n_i)
    var dim = Int(dim_i)
    var t = Int(block_idx.x) * _BLOCK + Int(thread_idx.x)
    var r = t // _WARP
    var lane = t % _WARP
    if r >= n:
        return
    var v = _F32P(unsafe_from_address=Int(vecs_i) + r * dim * 4)
    var q = _F32P(unsafe_from_address=Int(q_i))
    var acc = Float32(0)
    var d = lane
    while d < dim:
        acc += v[d] * q[d]
        d += _WARP
    var s = _warp_sum(acc)
    if lane == 0:
        var g = Int(_I32P(unsafe_from_address=Int(group_i))[r]) if Int(group_i) != 0 else r
        var ok = _bit(Int(keep_i), r) and _bit(Int(gkeep_i), g) and s == s
        _F32P(unsafe_from_address=Int(out_s_i))[r] = s if ok else _neg_inf()
        _I32P(unsafe_from_address=Int(out_id_i))[r] = Int32(r)


@always_inline
def _warp_max(v: Float32) -> Float32:
    var x = SIMD[DType.float32, 1](v)
    var off = _WARP // 2
    while off > 0:
        x = max(x, shuffle_down(x, UInt32(off)))
        off //= 2
    return x[0]


def _segmax_kernel(row_s_i: Int64, order_i: Int64, offs_i: Int64, out_s_i: Int64, out_id_i: Int64, g_i: Int64):
    """One warp a group: the max of its rows' scores (already -inf where filtered); -inf for a group with no rows."""
    var G = Int(g_i)
    var t = Int(block_idx.x) * _BLOCK + Int(thread_idx.x)
    var g = t // _WARP
    var lane = t % _WARP
    if g >= G:
        return
    var order = _I32P(unsafe_from_address=Int(order_i))
    var offs = _I32P(unsafe_from_address=Int(offs_i))
    var rs = _F32P(unsafe_from_address=Int(row_s_i))
    var best = _neg_inf()
    var j = Int(offs[g]) + lane
    while j < Int(offs[g + 1]):
        best = max(best, rs[Int(order[j])])
        j += _WARP
    var m = _warp_max(best)
    if lane == 0:
        _F32P(unsafe_from_address=Int(out_s_i))[g] = m
        _I32P(unsafe_from_address=Int(out_id_i))[g] = Int32(g)


def _tile_topk_kernel(in_s_i: Int64, in_id_i: Int64, m_i: Int64, k_i: Int64, out_s_i: Int64, out_id_i: Int64):
    """Block b sorts entries [b * TILE, (b + 1) * TILE) of the input in shared memory (bitonic, best first) and writes its
    first k to out[b * k ...]. Missing entries are padding (-inf, the largest id)."""
    var m = Int(m_i)
    var k = Int(k_i)
    var tid = Int(thread_idx.x)
    var base = Int(block_idx.x) * _TILE
    var ss = stack_allocation[_TILE, Float32, address_space=AddressSpace.SHARED]()
    var si = stack_allocation[_TILE, Int32, address_space=AddressSpace.SHARED]()
    var in_s = _F32P(unsafe_from_address=Int(in_s_i))
    var in_id = _I32P(unsafe_from_address=Int(in_id_i))
    var i = tid
    while i < _TILE:
        if base + i < m:
            ss[i] = in_s[base + i]
            si[i] = in_id[base + i]
        else:
            ss[i] = _neg_inf()
            si[i] = _NONE_ID
        i += _BLOCK
    barrier()
    var size = 2
    while size <= _TILE:
        var stride = size // 2
        while stride > 0:
            var a = tid
            while a < _TILE:
                var b = a ^ stride
                if b > a:
                    var first_best = (a & size) == 0          # this run ends best first: the better entry goes to a
                    var swap = _before(ss[b], si[b], ss[a], si[a]) if first_best else _before(ss[a], si[a], ss[b], si[b])
                    if swap:
                        var ts = ss[a]
                        var ti = si[a]
                        ss[a] = ss[b]
                        si[a] = si[b]
                        ss[b] = ts
                        si[b] = ti
                a += _BLOCK
            barrier()
            stride //= 2
        size *= 2
    var out_s = _F32P(unsafe_from_address=Int(out_s_i))
    var out_id = _I32P(unsafe_from_address=Int(out_id_i))
    var j = tid
    while j < k:
        out_s[Int(block_idx.x) * k + j] = ss[j]
        out_id[Int(block_idx.x) * k + j] = si[j]
        j += _BLOCK


# ---- the device side -----------------------------------------------------------------------------------------------

struct _VecDevice(Movable):
    """What the index keeps on the GPU. Built and used only inside `comptime if HAS_GPU`."""
    var ctx: DeviceContext
    var vecs: DeviceBuffer[DType.float32]       # n * dim
    var gmean: DeviceBuffer[DType.float32]      # G * dim
    var order: DeviceBuffer[DType.int32]        # rows by group
    var offs: DeviceBuffer[DType.int32]         # G + 1
    var group: DeviceBuffer[DType.int32]        # n: each row's group

    def __init__(out self, var ctx: DeviceContext, var vecs: DeviceBuffer[DType.float32], var gmean: DeviceBuffer[DType.float32],
                 var order: DeviceBuffer[DType.int32], var offs: DeviceBuffer[DType.int32], var group: DeviceBuffer[DType.int32]):
        self.ctx = ctx^
        self.vecs = vecs^
        self.gmean = gmean^
        self.order = order^
        self.offs = offs^
        self.group = group^


# ---- the index -----------------------------------------------------------------------------------------------------

struct VectorIndex(Movable):
    var dim: Int
    var data: List[Float32]          # n * dim, row-major, as given
    var group: List[Int]             # a group id per row (0 .. G-1), or empty: no groups
    var n_groups: Int
    var order: List[Int32]           # rows by group, stable (rows of a group in row order)
    var offs: List[Int32]            # group g's rows are order[offs[g] .. offs[g + 1])
    var gmean: List[Float32]         # G * dim: each group's mean vector, normalised to length 1 (a zero mean stays zero)
    var present: List[UInt8]         # groups that have rows (bitmap), empty when every id 0 .. G-1 has rows
    var built: Bool
    var _dev: Int                    # address of a _VecDevice, 0: CPU only

    def __init__(out self, dim: Int) raises:
        if dim < 1:
            raise Error("a vector needs at least one dimension")
        self.dim = dim
        self.data = List[Float32]()
        self.group = List[Int]()
        self.n_groups = 0
        self.order = List[Int32]()
        self.offs = List[Int32]()
        self.gmean = List[Float32]()
        self.present = List[UInt8]()
        self.built = False
        self._dev = 0

    def __del__(deinit self):
        _free_device(self._dev)

    def rows(self) -> Int:
        return len(self.data) // self.dim

    def on_gpu(self) -> Bool:
        return self._dev != 0

    def add_rows(mut self, vectors: List[Float32], groups: List[Int]) raises:
        """Appends n = len(vectors) / dim rows, with a group id each (or `groups` empty when the index has none)."""
        if len(vectors) % self.dim != 0:
            raise Error(String(len(vectors)) + " values are not a whole number of " + String(self.dim) + "-wide vectors")
        var n = len(vectors) // self.dim
        if len(groups) != 0 and len(groups) != n:
            raise Error(String(n) + " vectors but " + String(len(groups)) + " group ids")
        if (len(groups) == 0) != (len(self.group) == 0) and self.rows() > 0:
            raise Error("every row has a group id, or none does")
        for g in groups:
            if g < 0:
                raise Error("group ids start at 0")
        self.data.extend(vectors.copy())
        self.group.extend(groups.copy())
        self.built = False

    def add_rows_from(mut self, vectors: UnsafePointer[Float32, ImmutAnyOrigin], n: Int, groups: List[Int]) raises:
        """As `add_rows`, the n * dim values read from memory the caller owns (the C interface): copied once."""
        if n < 0:
            raise Error("a negative row count")
        if len(groups) != 0 and len(groups) != n:
            raise Error(String(n) + " vectors but " + String(len(groups)) + " group ids")
        if (len(groups) == 0) != (len(self.group) == 0) and self.rows() > 0 and n > 0:
            raise Error("every row has a group id, or none does")
        for g in groups:
            if g < 0:
                raise Error("group ids start at 0")
        var at = len(self.data)
        self.data.resize(at + n * self.dim, 0)
        var dst = self.data.unsafe_ptr() + at
        for i in range(n * self.dim):
            dst[i] = vectors[i]
        self.group.extend(groups.copy())
        self.built = False

    def build(mut self, use_gpu: Bool = True) raises:
        """Groups' order and mean vectors; then, with a GPU and `use_gpu`, one upload of everything a search reads."""
        var n = self.rows()
        self.n_groups = 0
        for g in self.group:
            self.n_groups = max(self.n_groups, g + 1)
        var G = self.n_groups
        var count = List[Int32](length=G + 1, fill=0)
        for g in self.group:
            count[g + 1] += 1
        for g in range(G):
            count[g + 1] += count[g]
        self.offs = count.copy()
        self.order = List[Int32](length=len(self.group), fill=0)
        var at = count^
        for r in range(len(self.group)):
            var g = self.group[r]
            self.order[Int(at[g])] = Int32(r)
            at[g] += 1
        self.gmean = List[Float32](length=G * self.dim, fill=0)
        var acc = List[Float64](length=self.dim, fill=0)
        var bad = List[Int]()
        for g in range(G):
            for d in range(self.dim):
                acc[d] = 0
            for j in range(Int(self.offs[g]), Int(self.offs[g + 1])):
                var r = Int(self.order[j])
                for d in range(self.dim):
                    acc[d] += Float64(self.data[r * self.dim + d])
            var norm = Float64(0)
            for d in range(self.dim):
                norm += acc[d] * acc[d]
            norm = sqrt(norm)
            for d in range(self.dim):
                self.gmean[g * self.dim + d] = Float32(acc[d] / norm) if norm > 0 else Float32(0)
            if norm != norm or norm == Float64.MAX or norm > 1e300:
                bad.append(g)                                # a NaN or infinite value in the group: no mean to rank by
        self.present = List[UInt8]()
        for g in range(G):
            if self.offs[g] == self.offs[g + 1] or g in bad:   # a gap in the ids, or no usable mean: never an answer
                if len(self.present) == 0:
                    self.present = List[UInt8](length=ceildiv(G, 8), fill=0xFF)
                self.present[g >> 3] &= ~(UInt8(1) << UInt8(g & 7))
        _free_device(self._dev)
        self._dev = 0
        if use_gpu and n > 0:
            self._dev = _upload(self)
        self.built = True

    def group_vector(self, groups: List[Int]) raises -> List[Float32]:
        """The query for "like these groups": the mean of their mean vectors, normalised."""
        self._check_built()
        var q = List[Float32](length=self.dim, fill=0)
        var acc = List[Float64](length=self.dim, fill=0)
        for g in groups:
            if g < 0 or g >= self.n_groups:
                raise Error("no group " + String(g))
            for d in range(self.dim):
                acc[d] += Float64(self.gmean[g * self.dim + d])
        var norm = Float64(0)
        for d in range(self.dim):
            norm += acc[d] * acc[d]
        norm = sqrt(norm)
        for d in range(self.dim):
            q[d] = Float32(acc[d] / norm) if norm > 0 else Float32(0)
        return q^

    def search(self, q: List[Float32], k: Int, unit: Int = VEC_ROWS, keep: List[UInt8] = List[UInt8](),
               exclude: List[Int] = List[Int](), device: Int = -1) raises -> List[Hit]:
        """The top k (at most VEC_MAX_K), best first; fewer when fewer pass the filters. `device`: -1 the GPU when the
        index is on one, 0 the CPU, 1 the GPU (raises without one)."""
        self._check_built()
        if len(q) != self.dim:
            raise Error("the query has " + String(len(q)) + " values, the index " + String(self.dim))
        if k < 1 or k > VEC_MAX_K:
            raise Error("k is 1 .. " + String(VEC_MAX_K))
        if unit != VEC_ROWS and self.n_groups == 0:
            raise Error("the index has no groups")
        var ids = self.rows() if unit != VEC_GROUP_MEAN else self.n_groups
        if len(keep) != 0 and len(keep) < ceildiv(ids, 8):
            raise Error("the filter bitmap covers " + String(len(keep) * 8) + " of " + String(ids) + " ids")
        var gkeep = self.present.copy()                    # groups that can answer: those with rows, less the exclusions
        if len(exclude) > 0:
            if len(gkeep) == 0:
                gkeep = List[UInt8](length=ceildiv(self.n_groups, 8), fill=0xFF)
            for g in exclude:
                if g < 0 or g >= self.n_groups:
                    raise Error("exclude: no group " + String(g))
                gkeep[g >> 3] &= ~(UInt8(1) << UInt8(g & 7))
        var use_gpu = self._dev != 0 if device == -1 else device == 1
        if use_gpu:
            if self._dev == 0:
                raise Error(NO_GPU_MESSAGE if not gpu_available() else "the index is not on the GPU (build(use_gpu=True))")
            return _search_gpu(self, q, k, unit, keep, gkeep)
        return _search_cpu(self, q, k, unit, keep, gkeep)

    def _check_built(self) raises:
        if not self.built:
            raise Error("build() the index after adding rows")


# ---- CPU ---------------------------------------------------------------------------------------------------------

comptime _FP = UnsafePointer[Float32, MutAnyOrigin]


@always_inline
def _dot(data: _FP, off: Int, q: List[Float32], dim: Int) -> Float32:
    comptime W = 16
    var acc = SIMD[DType.float32, W](0)
    var p = data + off
    var qp = q.unsafe_ptr()
    var d = 0
    while d + W <= dim:
        acc += p.load[width=W](d) * qp.load[width=W](d)
        d += W
    var s = acc.reduce_add()
    while d < dim:
        s += p[d] * qp[d]
        d += 1
    return s


def _keep_bit(mask: List[UInt8], i: Int) -> Bool:
    return len(mask) == 0 or (mask[i >> 3] >> UInt8(i & 7)) & 1 == 1


def _top(scores: List[Float32], k: Int) -> List[Hit]:
    """The k best (score, id), ties to the lower id, -inf left out: a small sorted list, insertion from the back."""
    var out = List[Hit]()
    var ninf = _neg_inf()
    for i in range(len(scores)):
        var s = scores[i]
        if s == ninf or s != s:
            continue
        if len(out) == k and not _before(s, Int32(i), out[k - 1].score, Int32(out[k - 1].id)):
            continue
        if len(out) < k:
            out.append(Hit(i, s))
        else:
            out[k - 1] = Hit(i, s)
        var j = len(out) - 1
        while j > 0 and _before(out[j].score, Int32(out[j].id), out[j - 1].score, Int32(out[j - 1].id)):
            var t = out[j - 1]
            out[j - 1] = out[j]
            out[j] = t
            j -= 1
    return out^


def _search_cpu(idx: VectorIndex, q: List[Float32], k: Int, unit: Int, keep: List[UInt8], gkeep: List[UInt8]) -> List[Hit]:
    if unit == VEC_GROUP_MEAN:
        return search_host(_FP(unsafe_from_address=Int(idx.gmean.unsafe_ptr())), idx.n_groups, idx.dim, q, k, unit, keep, gkeep, idx.group,
                           idx.order, idx.offs, idx.n_groups)
    return search_host(_FP(unsafe_from_address=Int(idx.data.unsafe_ptr())), idx.rows(), idx.dim, q, k, unit, keep, gkeep, idx.group,
                       idx.order, idx.offs, idx.n_groups)


def search_host(data: _FP, n: Int, dim: Int, q: List[Float32], k: Int, unit: Int, keep: List[UInt8], gkeep: List[UInt8], group: List[Int],
                order: List[Int32], offs: List[Int32], n_groups: Int) -> List[Hit]:
    """The CPU search over `n` row-major float32 vectors at `data` (the caller keeps them alive): VectorIndex's, and nearest-k SQL's over a
    VECTOR column (F-225). VEC_ROWS ranks the n rows (`group` empty, or a group id per row filtered by `gkeep`); VEC_GROUP_MAX ranks the
    `n_groups` groups by their best kept row (`order` / `offs`: the rows of each group, see `group_order`); VEC_GROUP_MEAN ranks the n
    vectors as groups (`keep` and `gkeep` both by id)."""
    var ninf = _neg_inf()
    var scores = List[Float32]()
    if unit == VEC_ROWS:
        for r in range(n):
            var ok = _keep_bit(keep, r) and (len(gkeep) == 0 or len(group) == 0 or _keep_bit(gkeep, group[r]))
            var s = _dot(data, r * dim, q, dim) if ok else ninf
            scores.append(s if s == s else ninf)
    elif unit == VEC_GROUP_MAX:
        for g in range(n_groups):
            var best = ninf
            if _keep_bit(gkeep, g):
                for j in range(Int(offs[g]), Int(offs[g + 1])):
                    var r = Int(order[j])
                    if _keep_bit(keep, r):
                        var s = _dot(data, r * dim, q, dim)
                        if s == s:
                            best = max(best, s)
            scores.append(best)
    else:
        for g in range(n):
            var ok = _keep_bit(keep, g) and _keep_bit(gkeep, g)
            var s = _dot(data, g * dim, q, dim) if ok else ninf
            scores.append(s if s == s else ninf)
    return _top(scores, k)


def group_order(group: List[Int], n_groups: Int) -> Tuple[List[Int32], List[Int32]]:
    """The rows of each group, stable: (order, offs), group g's rows being order[offs[g] .. offs[g + 1]) (VectorIndex.build's layout)."""
    var count = List[Int32](length=n_groups + 1, fill=0)
    for g in group:
        count[g + 1] += 1
    for g in range(n_groups):
        count[g + 1] += count[g]
    var offs = count.copy()
    var order = List[Int32](length=len(group), fill=0)
    var at = count^
    for r in range(len(group)):
        var g = group[r]
        order[Int(at[g])] = Int32(r)
        at[g] += 1
    return (order^, offs^)


# ---- GPU host side -------------------------------------------------------------------------------------------------

def _upload(idx: VectorIndex) raises -> Int:
    comptime if HAS_GPU:
        if not gpu_available():
            return 0
        var ctx = DeviceContext()
        var vb = ctx.enqueue_create_buffer[DType.float32](max(len(idx.data), 1))
        ctx.enqueue_copy(dst_buf=vb, src_ptr=idx.data.unsafe_ptr())
        var gb = ctx.enqueue_create_buffer[DType.float32](max(len(idx.gmean), 1))
        if len(idx.gmean) > 0:
            ctx.enqueue_copy(dst_buf=gb, src_ptr=idx.gmean.unsafe_ptr())
        var ob = ctx.enqueue_create_buffer[DType.int32](max(len(idx.order), 1))
        if len(idx.order) > 0:
            ctx.enqueue_copy(dst_buf=ob, src_ptr=idx.order.unsafe_ptr())
        var fb = ctx.enqueue_create_buffer[DType.int32](max(len(idx.offs), 1))
        if len(idx.offs) > 0:
            ctx.enqueue_copy(dst_buf=fb, src_ptr=idx.offs.unsafe_ptr())
        var g32 = List[Int32](length=len(idx.group), fill=0)
        for r in range(len(idx.group)):
            g32[r] = Int32(idx.group[r])
        var grb = ctx.enqueue_create_buffer[DType.int32](max(len(g32), 1))
        if len(g32) > 0:
            ctx.enqueue_copy(dst_buf=grb, src_ptr=g32.unsafe_ptr())
        ctx.synchronize()
        _ = g32^
        var mem = unsafe_alloc[_VecDevice](1)
        mem.unsafe_write(_VecDevice(ctx^, vb^, gb^, ob^, fb^, grb^))
        return Int(mem)
    else:
        return 0


def _free_device(addr: Int):
    comptime if HAS_GPU:
        if addr != 0:
            var p = UnsafePointer[_VecDevice, MutAnyOrigin](unsafe_from_address=addr)
            try:
                p[].ctx.synchronize()
            except:
                pass
            _ = p.take_pointee()
            p.free()


def _search_gpu(idx: VectorIndex, q: List[Float32], k: Int, unit: Int, keep: List[UInt8], gkeep: List[UInt8]) raises -> List[Hit]:
    comptime if HAS_GPU:
        var dev = UnsafePointer[_VecDevice, MutAnyOrigin](unsafe_from_address=idx._dev)
        if unit == VEC_GROUP_MEAN:
            return search_device(dev[].ctx, Int(dev[].gmean.unsafe_ptr()), idx.n_groups, idx.dim, q, k, unit, keep, gkeep, 0, 0, 0, idx.n_groups)
        return search_device(dev[].ctx, Int(dev[].vecs.unsafe_ptr()), idx.rows(), idx.dim, q, k, unit, keep, gkeep, Int(dev[].group.unsafe_ptr()),
                             Int(dev[].order.unsafe_ptr()), Int(dev[].offs.unsafe_ptr()), idx.n_groups)
    else:
        raise Error(NO_GPU_MESSAGE)


def search_device(ctx: DeviceContext, vecs: Int, n: Int, dim: Int, q: List[Float32], k: Int, unit: Int, keep: List[UInt8], gkeep: List[UInt8],
                  group_a: Int, order_a: Int, offs_a: Int, n_groups: Int) raises -> List[Hit]:
    """The GPU search (F-225): `n` row-major float32 vectors at device address `vecs` on `ctx`'s device, each row's group id (int32) at
    `group_a`, the rows by group at `order_a` / `offs_a` (int32, `group_order`'s layout; VEC_GROUP_MAX only), all device memory the caller
    keeps alive. VEC_GROUP_MEAN takes the n vectors as the groups (group_a 0). Same units, filters and ties as `search_host`."""
    comptime if HAS_GPU:
        var qb = ctx.enqueue_create_buffer[DType.float32](dim)
        ctx.enqueue_copy(dst_buf=qb, src_ptr=q.unsafe_ptr())
        var kb = ctx.enqueue_create_buffer[DType.uint8](max(len(keep), 1))
        if len(keep) > 0:
            ctx.enqueue_copy(dst_buf=kb, src_ptr=keep.unsafe_ptr())
        var keep_a = Int64(Int(kb.unsafe_ptr())) if len(keep) > 0 else Int64(0)
        var gk = ctx.enqueue_create_buffer[DType.uint8](max(len(gkeep), 1))
        if len(gkeep) > 0:
            ctx.enqueue_copy(dst_buf=gk, src_ptr=gkeep.unsafe_ptr())
        var gkeep_a = Int64(Int(gk.unsafe_ptr())) if len(gkeep) > 0 else Int64(0)
        var m = n if unit == VEC_ROWS else n_groups
        var sb = ctx.enqueue_create_buffer[DType.float32](max(m, 1))
        var ib = ctx.enqueue_create_buffer[DType.int32](max(m, 1))
        var wpb = _BLOCK // _WARP
        var group_i = Int64(group_a)
        var q_a = Int64(Int(qb.unsafe_ptr()))
        if unit == VEC_ROWS:
            ctx.enqueue_function[_scores_kernel](Int64(vecs), q_a, Int64(Int(sb.unsafe_ptr())), Int64(Int(ib.unsafe_ptr())),
                keep_a, gkeep_a, group_i, Int64(n), Int64(dim), grid_dim=ceildiv(max(n, 1), wpb), block_dim=_BLOCK)
        elif unit == VEC_GROUP_MAX:
            # every row scored in parallel (filtered rows and rows of excluded groups -inf), then each group's max
            var rs = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
            var ri = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
            ctx.enqueue_function[_scores_kernel](Int64(vecs), q_a, Int64(Int(rs.unsafe_ptr())), Int64(Int(ri.unsafe_ptr())),
                keep_a, gkeep_a, group_i, Int64(n), Int64(dim), grid_dim=ceildiv(max(n, 1), wpb), block_dim=_BLOCK)
            ctx.enqueue_function[_segmax_kernel](Int64(Int(rs.unsafe_ptr())), Int64(order_a), Int64(offs_a),
                Int64(Int(sb.unsafe_ptr())), Int64(Int(ib.unsafe_ptr())), Int64(m), grid_dim=ceildiv(max(m, 1), wpb), block_dim=_BLOCK)
            ctx.synchronize()
            _ = rs^
            _ = ri^
        else:
            # the group means are the rows; keep filters groups, gkeep takes out empty and excluded ones (group id = row id)
            ctx.enqueue_function[_scores_kernel](Int64(vecs), q_a, Int64(Int(sb.unsafe_ptr())), Int64(Int(ib.unsafe_ptr())),
                keep_a, gkeep_a, Int64(0), Int64(m), Int64(dim), grid_dim=ceildiv(max(m, 1), wpb), block_dim=_BLOCK)
        # exact top-k: tiles of 2,048 sorted in shared memory, the winners merged until one tile is left
        var cur_s = sb^
        var cur_i = ib^
        var cur_m = m
        while True:
            var tiles = ceildiv(cur_m, _TILE)
            var kk = min(k, _TILE)
            var ns = ctx.enqueue_create_buffer[DType.float32](tiles * kk)
            var ni = ctx.enqueue_create_buffer[DType.int32](tiles * kk)
            ctx.enqueue_function[_tile_topk_kernel](Int64(Int(cur_s.unsafe_ptr())), Int64(Int(cur_i.unsafe_ptr())), Int64(cur_m), Int64(kk),
                Int64(Int(ns.unsafe_ptr())), Int64(Int(ni.unsafe_ptr())), grid_dim=tiles, block_dim=_BLOCK)
            cur_s = ns^
            cur_i = ni^
            cur_m = tiles * kk
            if tiles == 1:
                break
        var hs = List[Float32](length=cur_m, fill=0)
        var hi = List[Int32](length=cur_m, fill=0)
        ctx.enqueue_copy(dst_ptr=hs.unsafe_ptr(), src_buf=cur_s)
        ctx.enqueue_copy(dst_ptr=hi.unsafe_ptr(), src_buf=cur_i)
        ctx.synchronize()
        _ = qb^
        _ = kb^
        _ = gk^
        var out = List[Hit]()
        var ninf = _neg_inf()
        for j in range(min(k, cur_m)):
            if hs[j] == ninf or hs[j] != hs[j] or hi[j] == _NONE_ID:
                break
            out.append(Hit(Int(hi[j]), hs[j]))
        return out^
    else:
        raise Error(NO_GPU_MESSAGE)


def search_device_grouped(ctx: DeviceContext, vecs: Int, n: Int, dim: Int, q: List[Float32], k: Int, unit: Int, keep: List[UInt8],
                          group: List[Int], n_groups: Int) raises -> List[Hit]:
    """`search_device` over vectors already on the device (a DeviceTable's VECTOR column, F-225), with the group ids given on the host:
    they and their order are uploaded for this search (int32), used, and freed. `group` empty: no groups (VEC_ROWS)."""
    comptime if HAS_GPU:
        if len(group) == 0:
            return search_device(ctx, vecs, n, dim, q, k, unit, keep, List[UInt8](), 0, 0, 0, 0)
        var g32 = List[Int32](length=len(group), fill=0)
        for r in range(len(group)):
            g32[r] = Int32(group[r])
        var lay = group_order(group, n_groups)
        var gb = ctx.enqueue_create_buffer[DType.int32](max(len(g32), 1))
        ctx.enqueue_copy(dst_buf=gb, src_ptr=g32.unsafe_ptr())
        var ob = ctx.enqueue_create_buffer[DType.int32](max(len(lay[0]), 1))
        if len(lay[0]) > 0:
            ctx.enqueue_copy(dst_buf=ob, src_ptr=lay[0].unsafe_ptr())
        var fb = ctx.enqueue_create_buffer[DType.int32](max(len(lay[1]), 1))
        ctx.enqueue_copy(dst_buf=fb, src_ptr=lay[1].unsafe_ptr())
        ctx.synchronize()
        _ = g32^
        var hits = search_device(ctx, vecs, n, dim, q, k, unit, keep, List[UInt8](), Int(gb.unsafe_ptr()), Int(ob.unsafe_ptr()),
                                 Int(fb.unsafe_ptr()), n_groups)
        _ = gb^
        _ = ob^
        _ = fb^
        _ = lay^
        return hits^
    else:
        raise Error(NO_GPU_MESSAGE)


def upload_vectors(ctx: DeviceContext, data: UnsafePointer[Float32, _], count: Int) raises -> DeviceBuffer[DType.float32]:
    """`count` float32 values to a new device buffer on `ctx` (synchronized: the host values may change after it returns)."""
    comptime if HAS_GPU:
        var b = ctx.enqueue_create_buffer[DType.float32](max(count, 1))
        if count > 0:
            ctx.enqueue_copy(dst_buf=b, src_ptr=data)
        ctx.synchronize()
        return b^
    else:
        raise Error(NO_GPU_MESSAGE)
