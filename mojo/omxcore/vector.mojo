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
raises). A group id with no rows is never an answer, nor by VEC_GROUP_MEAN one with a NaN or infinity in
any row (its other rows still answer in the other two units: F-274); a NaN or -inf score is never an answer (a row
whose vector holds NaN, or an infinity that makes its score NaN or -inf); a query vector holding NaN or an infinity raises (`check_query`). Ties go to the lower id, so the CPU, the GPU and a brute force agree exactly whenever the
arithmetic is exact (tests use small-integer vectors for that).

The GPU path: one warp a row (or a group) computes the dot products with coalesced loads and a shuffle reduction,
then an exact top-k by bitonic sorts of 2,048-entry tiles in shared memory, tile winners merged until one tile is
left. Over many scores only those at or above a sampled floor are sorted (F-270, `_top_hits`). k is at most 512. Without a GPU (or `-D MXFRAME_NO_GPU`) the CPU path computes the same answer.
"""
from std.atomic import Atomic
from std.math import ceildiv, sqrt
from std.memory import stack_allocation
from std.memory.alloc import unsafe_alloc
from std.sys.info import is_apple_gpu
from max.gpu.host import DeviceContext, DeviceBuffer
from max.gpu import thread_idx, block_idx, barrier
from max.gpu.primitives.warp import shuffle_down
from max.gpu.memory import AddressSpace
from .gpu import HAS_GPU, NO_GPU_MESSAGE, gpu_available
from .errors import fail, OMX_E_ARG, OMX_E_NO_GPU
from .kernels._fpenv import core_count, par_n

comptime VEC_ROWS = 0
comptime VEC_GROUP_MAX = 1
comptime VEC_GROUP_MEAN = 2
comptime VEC_MAX_K = 512

comptime _TILE = 2048          # entries a block sorts in shared memory: 2,048 * 8 bytes = 16 KB
comptime _BLOCK = 256          # threads a block (8 warps)
comptime _WARP = 32
comptime _FLOOR_STEP = 64       # the floor of a big top-k comes from one score in 64
comptime _FLOOR_MIN = 1 << 19   # fewer scores than this are simply sorted; past k = 32 it grows with k (`_top_hits`)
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


def _scores_kernel(vecs_i: Int64, q_i: Int64, out_s_i: Int64, keep_i: Int64, gkeep_i: Int64, group_i: Int64,
                   n_i: Int64, dim_i: Int64):
    """One warp a row: out_s[r] = dot(vecs[r], q); -inf when `keep` clears row r, when `gkeep` clears its group
    (group[r], or r itself when `group_i` is 0: the rows are groups), or when the dot product is NaN. The filters come
    first: the vector of a row they clear is never read (F-270)."""
    var n = Int(n_i)
    var dim = Int(dim_i)
    var t = Int(block_idx.x) * _BLOCK + Int(thread_idx.x)
    var r = t // _WARP
    var lane = t % _WARP
    if r >= n:
        return
    var out_s = _F32P(unsafe_from_address=Int(out_s_i))
    var ok = _bit(Int(keep_i), r)
    if ok and Int(gkeep_i) != 0:
        ok = _bit(Int(gkeep_i), Int(_I32P(unsafe_from_address=Int(group_i))[r]) if Int(group_i) != 0 else r)
    if not ok:                                   # the same for every lane of the warp
        if lane == 0:
            out_s[r] = _neg_inf()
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
        out_s[r] = s if s == s else _neg_inf()


@always_inline
def _warp_max(v: Float32) -> Float32:
    var x = SIMD[DType.float32, 1](v)
    var off = _WARP // 2
    while off > 0:
        x = max(x, shuffle_down(x, UInt32(off)))
        off //= 2
    return x[0]


def _segmax_kernel(row_s_i: Int64, order_i: Int64, offs_i: Int64, out_s_i: Int64, g_i: Int64):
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


def _tile_topk_kernel(in_s_i: Int64, in_id_i: Int64, stride_i: Int64, m_i: Int64, k_i: Int64, out_s_i: Int64, out_id_i: Int64):
    """Block b sorts entries [b * TILE, (b + 1) * TILE) of the input in shared memory (bitonic, best first) and writes its
    first k to out[b * k ...]. Missing entries are padding (-inf, the largest id). Entry e is in_s[e * stride]; its id is
    in_id's, or its own position when `in_id_i` is 0."""
    var m = Int(m_i)
    var k = Int(k_i)
    var step = Int(stride_i)
    var tid = Int(thread_idx.x)
    var base = Int(block_idx.x) * _TILE
    var ss = stack_allocation[_TILE, Float32, address_space=AddressSpace.SHARED]()
    var si = stack_allocation[_TILE, Int32, address_space=AddressSpace.SHARED]()
    var in_s = _F32P(unsafe_from_address=Int(in_s_i))
    var in_id = _I32P(unsafe_from_address=Int(in_id_i))
    var i = tid
    while i < _TILE:
        if base + i < m:
            var at = (base + i) * step
            ss[i] = in_s[at]
            si[i] = in_id[at] if Int(in_id_i) != 0 else Int32(at)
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


def _survivors_kernel(in_s_i: Int64, m_i: Int64, floor_i: Int64, out_s_i: Int64, out_id_i: Int64, cap_i: Int64, count_i: Int64):
    """Appends every (score, position) at or above *floor to out, in any order; *count is how many there are, also past `cap`
    (what does not fit is not written). -inf (filtered out) never survives."""
    var i = Int(block_idx.x) * _BLOCK + Int(thread_idx.x)
    if i >= Int(m_i):
        return
    var s = _F32P(unsafe_from_address=Int(in_s_i))[i]
    if s < _F32P(unsafe_from_address=Int(floor_i))[0] or s == _neg_inf():
        return
    var at = Int(Atomic[Int32].fetch_add(_I32P(unsafe_from_address=Int(count_i)), Int32(1)))
    if at < Int(cap_i):
        _F32P(unsafe_from_address=Int(out_s_i))[at] = s
        _I32P(unsafe_from_address=Int(out_id_i))[at] = Int32(i)


comptime _ACC_DT = DType.float32 if is_apple_gpu() else DType.float64
comptime _ACC_MAX = Scalar[_ACC_DT](1e38) if is_apple_gpu() else Scalar[_ACC_DT](1e300)


def _copy_f32_kernel(dst_i: Int64, src_i: Int64, n_i: Int64):
    """Coalesced D2D copy of n float32 values on the device."""
    var n = Int(n_i)
    var i = Int(block_idx.x) * _BLOCK + Int(thread_idx.x)
    if i < n:
        _F32P(unsafe_from_address=Int(dst_i))[i] = _F32P(unsafe_from_address=Int(src_i))[i]


def _check_vecs_kernel(vecs_i: Int64, n_i: Int64, dim_i: Int64, check_unit_i: Int64, tol_f32: Float32, out_flags_i: Int64):
    """One warp per row: writes 0 (ok), 1 (NaN/inf), or 2 (not unit length within tol) to out_flags[r] (1 byte a row)."""
    var n = Int(n_i)
    var dim = Int(dim_i)
    var tid = Int(thread_idx.x)
    var warp_id = tid // _WARP
    var lane = tid % _WARP
    var r = Int(block_idx.x) * (_BLOCK // _WARP) + warp_id
    var sh = stack_allocation[_BLOCK, Scalar[_ACC_DT], address_space=AddressSpace.SHARED]()
    var acc = Scalar[_ACC_DT](0)
    if r < n:
        var v = _F32P(unsafe_from_address=Int(vecs_i) + r * dim * 4)
        var d = lane
        while d < dim:
            var x = Scalar[_ACC_DT](v[d])
            acc += x * x
            d += _WARP
    sh[tid] = acc
    barrier()
    if r < n and lane == 0:
        var base = warp_id * _WARP
        var s = Scalar[_ACC_DT](0)
        for k in range(_WARP):
            s += sh[base + k]
        var flag = UInt8(0)
        if s != s or s - s != s - s:
            flag = UInt8(1)
        elif Int(check_unit_i) != 0:
            var diff = s - Scalar[_ACC_DT](1.0)
            if diff < Scalar[_ACC_DT](0):
                diff = -diff
            if not (diff <= Scalar[_ACC_DT](tol_f32)):
                flag = UInt8(2)
        _U8P(unsafe_from_address=Int(out_flags_i))[r] = flag


@always_inline
def _warp_sum_i32(v: Int32) -> Int32:
    var x = SIMD[DType.int32, 1](v)
    var off = _WARP // 2
    while off > 0:
        x += shuffle_down(x, UInt32(off))
        off //= 2
    return x[0]


def _gmean_kernel(vecs_i: Int64, order_i: Int64, offs_i: Int64, keep_i: Int64, out_gmean_i: Int64, out_ok_i: Int64,
                  g_i: Int64, dim_i: Int64):
    """One warp a group: sums kept rows in float64 (float32 on Apple GPU), L2-normalises into out_gmean[g * dim ..], and writes
    out_ok[g] = 1 when the group has >= 1 kept row and finite norm, else 0."""
    var G = Int(g_i)
    var dim = Int(dim_i)
    var tid = Int(thread_idx.x)
    var warp_id = tid // _WARP
    var lane = tid % _WARP
    var warp_base = warp_id * _WARP
    var g = Int(block_idx.x) * (_BLOCK // _WARP) + warp_id
    var active = g < G
    var sh = stack_allocation[_BLOCK, Scalar[_ACC_DT], address_space=AddressSpace.SHARED]()
    var sh_kept = stack_allocation[8, Int32, address_space=AddressSpace.SHARED]()
    var sh_ok = stack_allocation[8, UInt8, address_space=AddressSpace.SHARED]()
    var order = _I32P(unsafe_from_address=Int(order_i))
    var offs = _I32P(unsafe_from_address=Int(offs_i))
    var vecs = _F32P(unsafe_from_address=Int(vecs_i))
    var j0 = Int(offs[g]) if active else 0
    var j1 = Int(offs[g + 1]) if active else 0
    var k_lane = Int32(0)
    var j = j0 + lane
    while j < j1:
        if _bit(Int(keep_i), Int(order[j])):
            k_lane += 1
        j += _WARP
    var k_tot = _warp_sum_i32(k_lane)
    if lane == 0:
        sh_kept[warp_id] = k_tot
    barrier()
    var kept = Int(sh_kept[warp_id])
    var norm_sq_lane = Scalar[_ACC_DT](0)
    var d = lane
    while d < dim:
        var acc_d = Scalar[_ACC_DT](0)
        if active and kept > 0:
            for jj in range(j0, j1):
                var r = Int(order[jj])
                if _bit(Int(keep_i), r):
                    acc_d += Scalar[_ACC_DT](vecs[r * dim + d])
        norm_sq_lane += acc_d * acc_d
        d += _WARP
    sh[tid] = norm_sq_lane
    barrier()
    if lane == 0:
        var total_sq = Scalar[_ACC_DT](0)
        for kk in range(_WARP):
            total_sq += sh[warp_base + kk]
        var norm = sqrt(total_sq)
        var ok = active and kept > 0 and norm == norm and norm <= _ACC_MAX
        sh[warp_base] = norm
        sh_ok[warp_id] = UInt8(1) if ok else UInt8(0)
    barrier()
    var norm = sh[warp_base]
    var ok = sh_ok[warp_id]
    if active:
        if lane == 0:
            _U8P(unsafe_from_address=Int(out_ok_i))[g] = ok
        var out_gm = _F32P(unsafe_from_address=Int(out_gmean_i) + g * dim * 4)
        var d2 = lane
        while d2 < dim:
            if ok == 0 or norm == Scalar[_ACC_DT](0):
                out_gm[d2] = Float32(0)
            else:
                var acc_d = Scalar[_ACC_DT](0)
                for jj in range(j0, j1):
                    var r = Int(order[jj])
                    if _bit(Int(keep_i), r):
                        acc_d += Scalar[_ACC_DT](vecs[r * dim + d2])
                out_gm[d2] = Float32(acc_d / norm)
            d2 += _WARP


def _scores_ok_kernel(vecs_i: Int64, q_i: Int64, ok_i: Int64, out_s_i: Int64, n_i: Int64, dim_i: Int64):
    """One warp a group row: out_s[g] = dot(vecs[g], q) when ok[g] != 0 and score is finite, else -inf."""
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
        var ok = _U8P(unsafe_from_address=Int(ok_i))[r] != 0 and s == s
        _F32P(unsafe_from_address=Int(out_s_i))[r] = s if ok else _neg_inf()


# ---- the device side -----------------------------------------------------------------------------------------------

struct _VecStaging(Movable):
    """Device-only vector buffer grown as `add_rows_device` batches arrive (no host round trip)."""
    var ctx: DeviceContext
    var buf: DeviceBuffer[DType.float32]
    var cap: Int                         # capacity in float32 elements

    def __init__(out self, var ctx: DeviceContext, var buf: DeviceBuffer[DType.float32], cap: Int):
        self.ctx = ctx^
        self.buf = buf^
        self.cap = cap

    def into_vec_device(deinit self, mut idx: VectorIndex) raises -> Int:
        return _finish_build_from_vecs(self.ctx^, self.buf^, idx)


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

    def rebuild_vec_device(deinit self, mut idx: VectorIndex) raises -> Int:
        self.ctx.synchronize()
        return _finish_build_from_vecs(self.ctx^, self.vecs^, idx)


# ---- the index -----------------------------------------------------------------------------------------------------

comptime _HOST_TASK_FLOATS = 1 << 18           # below this many values a second thread costs more than it saves


def _copy_floats(dst_a: Int, src_a: Int, count: Int):
    """`count` float32 values from one address to another, a thread per slice (the first write of new memory is most of the cost)."""
    var tasks = max(1, min(core_count(), count // _HOST_TASK_FLOATS))

    def work(t: Int) {imm}:
        var lo = count * t // tasks
        var hi = count * (t + 1) // tasks
        var d = UnsafePointer[Float32, MutAnyOrigin](unsafe_from_address=dst_a)
        var s = UnsafePointer[Float32, MutAnyOrigin](unsafe_from_address=src_a)
        var i = lo
        while i + 16 <= hi:
            d.store(i, s.load[width=16](i))
            i += 16
        while i < hi:
            d[i] = s[i]
            i += 1

    if tasks == 1:
        work(0)
    else:
        par_n(work, tasks, tasks)


def _group_means(data_a: Int, dim: Int, order_a: Int, offs_a: Int, n: Int, G: Int, gmean_a: Int, bad_a: Int):
    """Each group's mean direction: its rows summed in float64 in row order, normalised, into gmean[g * dim ..] (a zero sum stays zero);
    bad[g] = 1 when the sum is NaN or infinite. Groups are shared out over the threads, one group is never split, so the values do
    not depend on the thread count."""
    var tasks = max(1, min(min(core_count() * 4, G), n * dim // _HOST_TASK_FLOATS))

    def work(t: Int) {imm}:
        var data = UnsafePointer[Float32, MutAnyOrigin](unsafe_from_address=data_a)
        var order = UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=order_a)
        var offs = UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=offs_a)
        var out = UnsafePointer[Float32, MutAnyOrigin](unsafe_from_address=gmean_a)
        var bad = UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=bad_a)
        var acc = List[Float64](length=dim, fill=0)
        var ap = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=Int(acc.unsafe_ptr()))
        for g in range(G * t // tasks, G * (t + 1) // tasks):
            for d in range(dim):
                ap[d] = 0
            for j in range(Int(offs[g]), Int(offs[g + 1])):
                var row = data + Int(order[j]) * dim
                var d = 0
                while d + 8 <= dim:
                    ap.store(d, ap.load[width=8](d) + row.load[width=8](d).cast[DType.float64]())
                    d += 8
                while d < dim:
                    ap[d] += Float64(row[d])
                    d += 1
            var norm = Float64(0)
            for d in range(dim):
                norm += ap[d] * ap[d]
            norm = sqrt(norm)
            for d in range(dim):
                out[g * dim + d] = Float32(ap[d] / norm) if norm > 0 else Float32(0)
            if norm != norm or norm == Float64.MAX or norm > 1e300:
                bad[g] = 1
        _ = acc^

    if tasks == 1:
        work(0)
    else:
        par_n(work, tasks, tasks)


struct VectorIndex(Movable):
    var dim: Int
    var _rows: Int                   # total rows added (host or device)
    var data: List[Float32]          # n * dim, row-major on host (empty while device-only until ensure_host_data)
    var group: List[Int]             # a group id per row (0 .. G-1), or empty: no groups
    var n_groups: Int
    var order: List[Int32]           # rows by group, stable (rows of a group in row order)
    var offs: List[Int32]            # group g's rows are order[offs[g] .. offs[g + 1])
    var gmean: List[Float32]         # G * dim: each group's mean vector, normalised to length 1 (a zero mean stays zero)
    var present: List[UInt8]         # groups with a usable mean (bitmap): they have rows, all finite; empty when every id 0 .. G-1 has one
    var built: Bool
    var _dev: Int                    # address of a _VecDevice, 0: CPU only
    var _staging: Int                # address of a _VecStaging when vectors were handed in from GPU memory, 0 otherwise

    def __init__(out self, dim: Int) raises:
        if dim < 1:
            raise Error("a vector needs at least one dimension")
        self.dim = dim
        self._rows = 0
        self.data = List[Float32]()
        self.group = List[Int]()
        self.n_groups = 0
        self.order = List[Int32]()
        self.offs = List[Int32]()
        self.gmean = List[Float32]()
        self.present = List[UInt8]()
        self.built = False
        self._dev = 0
        self._staging = 0

    def __del__(deinit self):
        _free_device(self._dev)
        _free_staging(self._staging)

    def rows(self) -> Int:
        return self._rows

    def on_gpu(self) -> Bool:
        return self._dev != 0

    def has_host_data(self) -> Bool:
        return len(self.data) == self._rows * self.dim

    def ensure_host_data(mut self) raises:
        """Materializes device-staged vectors to `self.data` when CPU search, Arrow export, or Parquet save needs them."""
        if len(self.data) == self._rows * self.dim:
            return
        if self._rows == 0:
            return
        self.data = _download_staging_or_dev(self._staging, self._dev, self._rows * self.dim)

    def _take_to_host(mut self) raises:
        """Every row so far in `self.data`, before host rows are appended: they may be in GPU memory only, staged or already built (F-288). The next build uploads again."""
        self.ensure_host_data()
        if self._staging != 0:
            _free_staging(self._staging)
            self._staging = 0
        if self._dev != 0:                           # its rows are no longer all of them: a later GPU add would take it for every row so far
            _free_device(self._dev)
            self._dev = 0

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
        self._take_to_host()
        self.data.extend(vectors.copy())
        self.group.extend(groups.copy())
        self._rows += n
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
        self._take_to_host()
        var at = len(self.data)
        var count = n * self.dim
        self.data.resize(unsafe_uninit_length=at + count)      # every value is written below
        _copy_floats(Int(self.data.unsafe_ptr()) + 4 * at, Int(vectors), count)
        self.group.extend(groups.copy())
        self._rows += n
        self.built = False

    def add_rows_device(mut self, device_ptr: Int, device_id: Int, n: Int, groups: List[Int], check_finite: Bool = False,
                        check_unit: Bool = False, norm_tol: Float64 = 2e-3, model: String = "",
                        caller: String = "add_rows_device") raises:
        """F-245: appends `n` row-major float32 vectors directly from GPU memory (`device_ptr` on `device_id` 0, the engine's
        context) with no host round trip. Optional finiteness and unit-norm checks run on the GPU."""
        if n < 0:
            raise Error("a negative row count")
        if len(groups) != 0 and len(groups) != n:
            raise Error(String(n) + " vectors but " + String(len(groups)) + " group ids")
        if (len(groups) == 0) != (len(self.group) == 0) and self.rows() > 0 and n > 0:
            raise Error("every row has a group id, or none does")
        for g in groups:
            if g < 0:
                raise Error("group ids start at 0")
        if not gpu_available():
            raise Error(NO_GPU_MESSAGE if not HAS_GPU else caller + ": no GPU on this machine or build")
        if device_id != 0:
            raise Error(caller + ": device_id must be 0 (the engine's GPU context), got " + String(device_id))
        if n == 0:
            return
        if device_ptr == 0:
            raise Error(caller + ": device vectors pointer is NULL")
        if check_finite or check_unit:
            check_device_vectors(device_ptr, device_id, n, self.dim, check_unit, norm_tol, model, caller)
        _stage_device_rows(self, device_ptr, n)
        self.group.extend(groups.copy())
        self._rows += n
        self.built = False

    def build(mut self, use_gpu: Bool = True) raises:
        """Groups' order and mean vectors; then, with a GPU and `use_gpu`, one upload (or in-place GPU build) of everything a search reads."""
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
        if (self._staging != 0 or (self._dev != 0 and len(self.data) < n * self.dim)) and use_gpu and gpu_available() and n > 0:
            self.gmean = List[Float32]()
            self.present = List[UInt8]()
            self._dev = _build_from_staging(self)
            self.built = True
            return
        self.ensure_host_data()
        _free_device(self._dev)
        self._dev = 0
        _free_staging(self._staging)
        self._staging = 0
        self.gmean = List[Float32](length=G * self.dim, fill=0)
        var bad = List[UInt8](length=max(G, 1), fill=0)      # groups with a NaN or infinite value: no mean to rank by
        _group_means(Int(self.data.unsafe_ptr()), self.dim, Int(self.order.unsafe_ptr()), Int(self.offs.unsafe_ptr()), n, G,
                     Int(self.gmean.unsafe_ptr()), Int(bad.unsafe_ptr()))
        self.present = List[UInt8]()
        for g in range(G):
            if self.offs[g] == self.offs[g + 1] or bad[g] != 0:   # a gap in the ids, or no usable mean: never an answer
                if len(self.present) == 0:
                    self.present = List[UInt8](length=ceildiv(G, 8), fill=0xFF)
                self.present[g >> 3] &= ~(UInt8(1) << UInt8(g & 7))
        if use_gpu and n > 0:
            self._dev = _upload(self)
        self.built = True

    def group_vector(self, groups: List[Int]) raises -> List[Float32]:
        """The query for "like these groups": the mean of their mean vectors, normalised."""
        self._check_built()
        var gm_local = List[Float32]()
        if len(self.gmean) < self.n_groups * self.dim and self._dev != 0 and self.n_groups > 0:
            gm_local = _download_dev_gmean(self._dev, self.n_groups * self.dim)
        var gmp = gm_local.unsafe_ptr() if len(gm_local) > 0 else self.gmean.unsafe_ptr()
        var q = List[Float32](length=self.dim, fill=0)
        var acc = List[Float64](length=self.dim, fill=0)
        for g in groups:
            if g < 0 or g >= self.n_groups:
                raise Error("no group " + String(g))
            for d in range(self.dim):
                acc[d] += Float64(gmp[g * self.dim + d])
        _ = gm_local^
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
        check_query(q)
        if k < 1 or k > VEC_MAX_K:
            raise Error("k is 1 .. " + String(VEC_MAX_K))
        if unit != VEC_ROWS and self.n_groups == 0:
            raise Error("the index has no groups")
        var ids = self.rows() if unit != VEC_GROUP_MEAN else self.n_groups
        if len(keep) != 0 and len(keep) < ceildiv(ids, 8):
            raise Error("the filter bitmap covers " + String(len(keep) * 8) + " of " + String(ids) + " ids")
        # groups that can answer: by mean, those that have one; by row, all (a broken row's score leaves it out, not its group: F-274)
        var gkeep = self.present.copy() if unit == VEC_GROUP_MEAN else List[UInt8]()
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
def _dotp(data: _FP, off: Int, qp: UnsafePointer[Float32, MutAnyOrigin], dim: Int) -> Float32:
    comptime W = 16
    var acc = SIMD[DType.float32, W](0)
    var p = data + off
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


@always_inline
def _hbit(addr: Int, i: Int) -> Bool:
    """Bit i of a host bitmap at `addr` (0: every bit set)."""
    return addr == 0 or (UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=addr)[i >> 3] >> UInt8(i & 7)) & 1 == 1


def check_query(q: List[Float32]) raises:
    """A query vector holding NaN or an infinity has no ranking (every score is NaN or infinite): every search raises on one (F-225 review),
    so VectorIndex.search, nearest-k SQL and the C interface (omx_vec_search returns a raised error as an error code and message) refuse it alike."""
    for i in range(len(q)):
        var x = q[i]
        if x != x:
            raise Error("the query vector holds NaN (value " + String(i) + "): a search needs finite values")
        var d = x - x                                    # (NaN for an infinity, 0 for any finite value)
        if d != d:
            raise Error("the query vector holds an infinity (value " + String(i) + "): a search needs finite values")


@always_inline
def _offer(sp: UnsafePointer[Float32, MutAnyOrigin], ip: UnsafePointer[Int32, MutAnyOrigin], mut cnt: Int, k: Int, s: Float32, id: Int32):
    """Offers (s, id) to a best-first list of at most k entries at sp / ip (insertion from the back, `_before`'s order)."""
    if cnt == k and not _before(s, id, sp[k - 1], ip[k - 1]):
        return
    var j = cnt if cnt < k else k - 1
    if cnt < k:
        cnt += 1
    while j > 0 and _before(s, id, sp[j - 1], ip[j - 1]):
        sp[j] = sp[j - 1]
        ip[j] = ip[j - 1]
        j -= 1
    sp[j] = s
    ip[j] = id


def _top(scores: List[Float32], k: Int) -> List[Hit]:
    """The k best (score, id), ties to the lower id, -inf and NaN left out."""
    var ss = List[Float32](length=max(k, 1), fill=0)
    var si = List[Int32](length=max(k, 1), fill=0)
    var sp = UnsafePointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ss.unsafe_ptr()))
    var ip = UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=Int(si.unsafe_ptr()))
    var cnt = 0
    var ninf = _neg_inf()
    for i in range(len(scores)):
        var s = scores[i]
        if s == ninf or s != s:
            continue
        _offer(sp, ip, cnt, k, s, Int32(i))
    var out = List[Hit]()
    for j in range(cnt):
        out.append(Hit(Int(si[j]), ss[j]))
    return out^


def _search_cpu(idx: VectorIndex, q: List[Float32], k: Int, unit: Int, keep: List[UInt8], gkeep: List[UInt8]) raises -> List[Hit]:
    if unit == VEC_GROUP_MEAN:
        if len(idx.gmean) < idx.n_groups * idx.dim and idx._dev != 0 and idx.n_groups > 0:
            var gm = _download_dev_gmean(idx._dev, idx.n_groups * idx.dim)
            var hits = search_host(_FP(unsafe_from_address=Int(gm.unsafe_ptr())), idx.n_groups, idx.dim, q, k, unit, keep, gkeep, idx.group,
                                   idx.order, idx.offs, idx.n_groups)
            _ = gm^
            return hits^
        return search_host(_FP(unsafe_from_address=Int(idx.gmean.unsafe_ptr())), idx.n_groups, idx.dim, q, k, unit, keep, gkeep, idx.group,
                           idx.order, idx.offs, idx.n_groups)
    if len(idx.data) < idx.rows() * idx.dim and (idx._dev != 0 or idx._staging != 0) and idx.rows() > 0:
        var hd = _download_staging_or_dev(idx._staging, idx._dev, idx.rows() * idx.dim)
        var hits = search_host(_FP(unsafe_from_address=Int(hd.unsafe_ptr())), idx.rows(), idx.dim, q, k, unit, keep, gkeep, idx.group,
                               idx.order, idx.offs, idx.n_groups)
        _ = hd^
        return hits^
    return search_host(_FP(unsafe_from_address=Int(idx.data.unsafe_ptr())), idx.rows(), idx.dim, q, k, unit, keep, gkeep, idx.group,
                       idx.order, idx.offs, idx.n_groups)


comptime _HOST_TASK_IDS = 16384    # a CPU search starts a thread per this many rows (groups), up to one a core


def search_host(data: _FP, n: Int, dim: Int, q: List[Float32], k: Int, unit: Int, keep: List[UInt8], gkeep: List[UInt8], group: List[Int],
                order: List[Int32], offs: List[Int32], n_groups: Int) raises -> List[Hit]:
    """The CPU search over `n` row-major float32 vectors at `data` (the caller keeps them alive): VectorIndex's, and nearest-k SQL's over a
    VECTOR column (F-225). VEC_ROWS ranks the n rows (`group` empty, or a group id per row filtered by `gkeep`); VEC_GROUP_MAX ranks the
    `n_groups` groups by their best kept row (`order` / `offs`: the rows of each group, see `group_order`; `group` is not read); VEC_GROUP_MEAN
    ranks the n vectors as groups (`keep` and `gkeep` both by id). A score that is NaN or -inf never answers (a NaN or infinite value in the
    row's vector: -inf is also the mark of a row filtered out). The ids are cut into ranges, one thread each (F-225 review: 2M x 64 took 30 ms on
    one core); each keeps its own best k, merged at the end by the same order (higher score, then lower id), so the answer is the serial one."""
    check_query(q)
    if len(q) != dim:
        raise Error("the query has " + String(len(q)) + " values, the vectors " + String(dim))
    if k < 1:
        return List[Hit]()
    var m = n_groups if unit == VEC_GROUP_MAX else n
    if m <= 0:
        return List[Hit]()
    var tasks = max(1, min(core_count(), m // _HOST_TASK_IDS))
    var bs = List[Float32](length=tasks * k, fill=0)
    var bi = List[Int32](length=tasks * k, fill=0)
    var bc = List[Int](length=tasks, fill=0)
    var bs_a = Int(bs.unsafe_ptr())
    var bi_a = Int(bi.unsafe_ptr())
    var bc_a = Int(bc.unsafe_ptr())
    var data_a = Int(data)
    var q_a = Int(q.unsafe_ptr())
    var keep_a = Int(keep.unsafe_ptr()) if len(keep) > 0 else 0
    var gkeep_a = Int(gkeep.unsafe_ptr()) if len(gkeep) > 0 else 0
    var group_a = Int(group.unsafe_ptr()) if len(group) > 0 else 0
    var order_a = Int(order.unsafe_ptr()) if len(order) > 0 else 0
    var offs_a = Int(offs.unsafe_ptr()) if len(offs) > 0 else 0

    def work(t: Int) {imm}:
        var lo = m * t // tasks
        var hi = m * (t + 1) // tasks
        var sp = UnsafePointer[Float32, MutAnyOrigin](unsafe_from_address=bs_a + 4 * t * k)
        var ip = UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=bi_a + 4 * t * k)
        var dp = _FP(unsafe_from_address=data_a)
        var qp = UnsafePointer[Float32, MutAnyOrigin](unsafe_from_address=q_a)
        var ninf = _neg_inf()
        var cnt = 0
        if unit == VEC_GROUP_MAX:
            var od = UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=order_a)
            var of = UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=offs_a)
            for g in range(lo, hi):
                if not _hbit(gkeep_a, g):
                    continue
                var best = ninf
                for j in range(Int(of[g]), Int(of[g + 1])):
                    var r = Int(od[j])
                    if _hbit(keep_a, r):
                        var s = _dotp(dp, r * dim, qp, dim)
                        if s == s:
                            best = max(best, s)
                if best != ninf:
                    _offer(sp, ip, cnt, k, best, Int32(g))
        else:
            var gp = UnsafePointer[Int, MutAnyOrigin](unsafe_from_address=group_a)
            for r in range(lo, hi):
                if not _hbit(keep_a, r):
                    continue
                if unit == VEC_ROWS:
                    if gkeep_a != 0 and group_a != 0 and not _hbit(gkeep_a, gp[r]):
                        continue
                elif not _hbit(gkeep_a, r):
                    continue
                var s = _dotp(dp, r * dim, qp, dim)
                if s != s or s == ninf:
                    continue
                if cnt == k and not _before(s, Int32(r), sp[k - 1], ip[k - 1]):
                    continue
                _offer(sp, ip, cnt, k, s, Int32(r))
        UnsafePointer[Int, MutAnyOrigin](unsafe_from_address=bc_a)[t] = cnt

    if tasks == 1:
        work(0)
    else:
        par_n(work, tasks, tasks)
    var ms = List[Float32](length=k, fill=0)
    var mi = List[Int32](length=k, fill=0)
    var msp = UnsafePointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ms.unsafe_ptr()))
    var mip = UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=Int(mi.unsafe_ptr()))
    var cnt = 0
    for t in range(tasks):
        for j in range(bc[t]):
            _offer(msp, mip, cnt, k, bs[t * k + j], bi[t * k + j])
    _ = bs^
    _ = bi^
    _ = bc^
    var out = List[Hit]()
    for j in range(cnt):
        out.append(Hit(Int(mi[j]), ms[j]))
    _ = ms^
    _ = mi^
    return out^


def search_host_group_mean(data: _FP, n: Int, dim: Int, q: List[Float32], k: Int, keep: List[UInt8],
                           order: List[Int32], offs: List[Int32], n_groups: Int) raises -> List[Hit]:
    """F-245: CPU `VEC_GROUP_MEAN` over a table's raw `VECTOR` column: for each group `g` in `0 .. n_groups`, sums its kept rows in
    float64, L2-normalises to float32 (zero mean stays zero; 0 kept rows or NaN/infinity in the sum never answers), and ranks by
    `dot(unit_mean, q)` with lower-id tie-break — matching `VectorIndex` `VEC_GROUP_MEAN`."""
    check_query(q)
    if len(q) != dim:
        raise Error("the query has " + String(len(q)) + " values, the vectors " + String(dim))
    if k < 1 or n <= 0 or n_groups <= 0:
        return List[Hit]()
    var tasks = max(1, min(core_count(), n_groups // 512))
    var bs = List[Float32](length=tasks * k, fill=0)
    var bi = List[Int32](length=tasks * k, fill=0)
    var bc = List[Int](length=tasks, fill=0)
    var bs_a = Int(bs.unsafe_ptr())
    var bi_a = Int(bi.unsafe_ptr())
    var bc_a = Int(bc.unsafe_ptr())
    var data_a = Int(data)
    var q_a = Int(q.unsafe_ptr())
    var keep_a = Int(keep.unsafe_ptr()) if len(keep) > 0 else 0
    var order_a = Int(order.unsafe_ptr()) if len(order) > 0 else 0
    var offs_a = Int(offs.unsafe_ptr()) if len(offs) > 0 else 0

    def work(t: Int) {imm}:
        var lo = n_groups * t // tasks
        var hi = n_groups * (t + 1) // tasks
        var sp = UnsafePointer[Float32, MutAnyOrigin](unsafe_from_address=bs_a + 4 * t * k)
        var ip = UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=bi_a + 4 * t * k)
        var dp = _FP(unsafe_from_address=data_a)
        var qp = UnsafePointer[Float32, MutAnyOrigin](unsafe_from_address=q_a)
        var od = UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=order_a)
        var of = UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=offs_a)
        var acc = List[Float64](length=dim, fill=0)
        var gm = List[Float32](length=dim, fill=0)
        var gmp = _FP(unsafe_from_address=Int(gm.unsafe_ptr()))
        var ninf = _neg_inf()
        var cnt = 0
        for g in range(lo, hi):
            var kept = 0
            for d in range(dim):
                acc[d] = 0
            for j in range(Int(of[g]), Int(of[g + 1])):
                var r = Int(od[j])
                if _hbit(keep_a, r):
                    kept += 1
                    var base = r * dim
                    for d in range(dim):
                        acc[d] += Float64(dp[base + d])
            if kept == 0:
                continue
            var norm = Float64(0)
            for d in range(dim):
                norm += acc[d] * acc[d]
            norm = sqrt(norm)
            if norm != norm or norm == Float64.MAX or norm > 1e300:
                continue
            for d in range(dim):
                gm[d] = Float32(acc[d] / norm) if norm > 0 else Float32(0)
            var s = _dotp(gmp, 0, qp, dim)
            if s != s or s == ninf:
                continue
            _offer(sp, ip, cnt, k, s, Int32(g))
        _ = acc^
        _ = gm^
        UnsafePointer[Int, MutAnyOrigin](unsafe_from_address=bc_a)[t] = cnt

    if tasks == 1:
        work(0)
    else:
        par_n(work, tasks, tasks)
    var ms = List[Float32](length=k, fill=0)
    var mi = List[Int32](length=k, fill=0)
    var msp = UnsafePointer[Float32, MutAnyOrigin](unsafe_from_address=Int(ms.unsafe_ptr()))
    var mip = UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=Int(mi.unsafe_ptr()))
    var cnt = 0
    for t in range(tasks):
        for j in range(bc[t]):
            _offer(msp, mip, cnt, k, bs[t * k + j], bi[t * k + j])
    _ = bs^
    _ = bi^
    _ = bc^
    var out = List[Hit]()
    for j in range(cnt):
        out.append(Hit(Int(mi[j]), ms[j]))
    _ = ms^
    _ = mi^
    return out^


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


def _tiles(ctx: DeviceContext, in_s: Int, in_id: Int, stride: Int, m: Int, k: Int) raises -> Tuple[DeviceBuffer[DType.float32], DeviceBuffer[DType.int32]]:
    """The k best of m entries, best first, on the device (k values, padded): tiles of 2,048 sorted in shared memory, the winners
    merged until one tile is left. The caller keeps the input alive until the device has run (or been waited for)."""
    var kk = min(k, _TILE)
    var tiles = ceildiv(m, _TILE)
    var cs = ctx.enqueue_create_buffer[DType.float32](tiles * kk)
    var ci = ctx.enqueue_create_buffer[DType.int32](tiles * kk)
    ctx.enqueue_function[_tile_topk_kernel](Int64(in_s), Int64(in_id), Int64(stride), Int64(m), Int64(kk),
        Int64(Int(cs.unsafe_ptr())), Int64(Int(ci.unsafe_ptr())), grid_dim=tiles, block_dim=_BLOCK)
    while tiles > 1:
        var cm = tiles * kk
        tiles = ceildiv(cm, _TILE)
        var ns = ctx.enqueue_create_buffer[DType.float32](tiles * kk)
        var ni = ctx.enqueue_create_buffer[DType.int32](tiles * kk)
        ctx.enqueue_function[_tile_topk_kernel](Int64(Int(cs.unsafe_ptr())), Int64(Int(ci.unsafe_ptr())), Int64(1), Int64(cm), Int64(kk),
            Int64(Int(ns.unsafe_ptr())), Int64(Int(ni.unsafe_ptr())), grid_dim=tiles, block_dim=_BLOCK)
        _ = cs^                                 # kept until the kernel is queued: freed sooner, another thread's search could be handed this
        _ = ci^                                 # memory and write to it first (F-281)
        cs = ns^
        ci = ni^
    return (cs^, ci^)


def _sorted_hits(ctx: DeviceContext, scores: Int, ids: Int, m: Int, k: Int) raises -> List[Hit]:
    """The k best of m entries by `_tiles`, on the host (`ids` 0: the id is the position); -inf and NaN never answer. Waits for the device."""
    var top = _tiles(ctx, scores, ids, 1, m, k)
    var kk = min(k, _TILE)
    var hs = List[Float32](length=kk, fill=0)
    var hi = List[Int32](length=kk, fill=0)
    ctx.enqueue_copy(dst_ptr=hs.unsafe_ptr(), src_buf=top[0])
    ctx.enqueue_copy(dst_ptr=hi.unsafe_ptr(), src_buf=top[1])
    ctx.synchronize()
    _ = top^
    var out = List[Hit]()
    var ninf = _neg_inf()
    for j in range(kk):
        if hs[j] == ninf or hs[j] != hs[j] or hi[j] == _NONE_ID:
            break
        out.append(Hit(Int(hi[j]), hs[j]))
    return out^


def _top_hits(ctx: DeviceContext, scores: Int, m: Int, k: Int, floor_min: Int = _FLOOR_MIN) raises -> List[Hit]:
    """The k best of the m scores at device address `scores` (the id is the position), best first, ties to the lower id. Waits for the
    device: everything queued before it has run when it returns.

    Many scores (F-270): the k-th best of every 64th one is a floor the k-th best of all cannot be under, so only the scores at or
    above it are sorted, about 64 k of them. When more than half of all survive (ties, mostly), everything is sorted as before.
    The floor costs a sort of the sample and a wait for the count: on a 3090 it wins from 524,288 scores for k = 10 and from about
    1.6 million for k = 100 (`floor_min`, times k / 32 for a larger k; the tests set it to 1: always when the sample is large enough)."""
    if m <= 0 or k < 1:
        ctx.synchronize()
        return List[Hit]()
    comptime if not is_apple_gpu():                # atomics in a kernel are not proven on Metal
        if m >= max(floor_min, floor_min * k // 32) and k <= _TILE and k * _FLOOR_STEP * 2 <= m:
            var fl = _tiles(ctx, scores, 0, _FLOOR_STEP, ceildiv(m, _FLOOR_STEP), k)
            var cap = m // 2
            var ks = ctx.enqueue_create_buffer[DType.float32](cap)
            var ki = ctx.enqueue_create_buffer[DType.int32](cap)
            var cb = ctx.enqueue_create_buffer[DType.int32](1)
            ctx.enqueue_memset(cb, 0)
            ctx.enqueue_function[_survivors_kernel](Int64(scores), Int64(m), Int64(Int(fl[0].unsafe_ptr()) + 4 * (k - 1)),
                Int64(Int(ks.unsafe_ptr())), Int64(Int(ki.unsafe_ptr())), Int64(cap), Int64(Int(cb.unsafe_ptr())),
                grid_dim=ceildiv(m, _BLOCK), block_dim=_BLOCK)
            var count = List[Int32](length=1, fill=0)
            ctx.enqueue_copy(dst_ptr=count.unsafe_ptr(), src_buf=cb)
            ctx.synchronize()
            _ = fl^
            _ = cb^
            var c = Int(count[0])
            if c == 0:
                return List[Hit]()
            if c <= cap:
                var hits = _sorted_hits(ctx, Int(ks.unsafe_ptr()), Int(ki.unsafe_ptr()), c, k)
                _ = ks^
                _ = ki^
                return hits^
    return _sorted_hits(ctx, scores, 0, m, k)


def search_device(ctx: DeviceContext, vecs: Int, n: Int, dim: Int, q: List[Float32], k: Int, unit: Int, keep: List[UInt8], gkeep: List[UInt8],
                  group_a: Int, order_a: Int, offs_a: Int, n_groups: Int) raises -> List[Hit]:
    """The GPU search (F-225): `n` row-major float32 vectors at device address `vecs` on `ctx`'s device, each row's group id (int32) at
    `group_a`, the rows by group at `order_a` / `offs_a` (int32, `group_order`'s layout; VEC_GROUP_MAX only), all device memory the caller
    keeps alive. VEC_GROUP_MEAN takes the n vectors as the groups (group_a 0). Same units, filters and ties as `search_host`."""
    check_query(q)
    comptime if HAS_GPU:
        var ids = n_groups if unit == VEC_GROUP_MAX else n
        if k < 1 or n <= 0 or ids <= 0:
            return List[Hit]()
        if n >= Int(_NONE_ID) or ids >= Int(_NONE_ID):
            raise Error("a GPU search takes fewer than 2^31 - 1 rows, not " + String(max(n, ids)))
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
        var sb = ctx.enqueue_create_buffer[DType.float32](max(ids, 1))
        var wpb = _BLOCK // _WARP
        var group_i = Int64(group_a)
        var q_a = Int64(Int(qb.unsafe_ptr()))
        if unit == VEC_ROWS:
            ctx.enqueue_function[_scores_kernel](Int64(vecs), q_a, Int64(Int(sb.unsafe_ptr())),
                keep_a, gkeep_a, group_i, Int64(n), Int64(dim), grid_dim=ceildiv(max(n, 1), wpb), block_dim=_BLOCK)
        elif unit == VEC_GROUP_MAX:
            # every row scored in parallel (filtered rows and rows of excluded groups -inf), then each group's max
            var rs = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
            ctx.enqueue_function[_scores_kernel](Int64(vecs), q_a, Int64(Int(rs.unsafe_ptr())),
                keep_a, gkeep_a, group_i, Int64(n), Int64(dim), grid_dim=ceildiv(max(n, 1), wpb), block_dim=_BLOCK)
            ctx.enqueue_function[_segmax_kernel](Int64(Int(rs.unsafe_ptr())), Int64(order_a), Int64(offs_a),
                Int64(Int(sb.unsafe_ptr())), Int64(ids), grid_dim=ceildiv(max(ids, 1), wpb), block_dim=_BLOCK)
            ctx.synchronize()
            _ = rs^
        else:
            # the group means are the rows; keep filters groups, gkeep takes out empty and excluded ones (group id = row id)
            ctx.enqueue_function[_scores_kernel](Int64(vecs), q_a, Int64(Int(sb.unsafe_ptr())),
                keep_a, gkeep_a, Int64(0), Int64(ids), Int64(dim), grid_dim=ceildiv(max(ids, 1), wpb), block_dim=_BLOCK)
        var out = _top_hits(ctx, Int(sb.unsafe_ptr()), ids, k)
        _ = sb^
        _ = qb^
        _ = kb^
        _ = gk^
        return out^
    else:
        raise Error(NO_GPU_MESSAGE)


def search_device_grouped(ctx: DeviceContext, vecs: Int, n: Int, dim: Int, q: List[Float32], k: Int, unit: Int, keep: List[UInt8],
                          ids: List[Int32], order: List[Int32], offs: List[Int32], n_groups: Int) raises -> List[Hit]:
    """`search_device` over vectors already on the device (a DeviceTable's VECTOR column, F-225), with the groups given on the host (int32,
    vgroups.mojo's layout): uploaded for this search, used, and freed (an attached DeviceTable keeps them: `DeviceTable.group_buffers`).
    `ids` empty: no groups (VEC_ROWS)."""
    comptime if HAS_GPU:
        if len(ids) == 0:
            return search_device(ctx, vecs, n, dim, q, k, unit, keep, List[UInt8](), 0, 0, 0, 0)
        var gb = ctx.enqueue_create_buffer[DType.int32](max(len(ids), 1))
        ctx.enqueue_copy(dst_buf=gb, src_ptr=ids.unsafe_ptr())
        var ob = ctx.enqueue_create_buffer[DType.int32](max(len(order), 1))
        if len(order) > 0:
            ctx.enqueue_copy(dst_buf=ob, src_ptr=order.unsafe_ptr())
        var fb = ctx.enqueue_create_buffer[DType.int32](max(len(offs), 1))
        ctx.enqueue_copy(dst_buf=fb, src_ptr=offs.unsafe_ptr())
        ctx.synchronize()
        var hits = search_device(ctx, vecs, n, dim, q, k, unit, keep, List[UInt8](), Int(gb.unsafe_ptr()), Int(ob.unsafe_ptr()),
                                 Int(fb.unsafe_ptr()), n_groups)
        _ = gb^
        _ = ob^
        _ = fb^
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


def _free_staging(addr: Int):
    comptime if HAS_GPU:
        if addr != 0:
            var p = UnsafePointer[_VecStaging, MutAnyOrigin](unsafe_from_address=addr)
            try:
                p[].ctx.synchronize()
            except:
                pass
            _ = p.take_pointee()
            p.free()


def _download_staging_or_dev(staging_addr: Int, dev_addr: Int, count: Int) raises -> List[Float32]:
    comptime if HAS_GPU:
        if count <= 0:
            return List[Float32]()
        if staging_addr != 0:
            var stg = UnsafePointer[_VecStaging, MutAnyOrigin](unsafe_from_address=staging_addr)
            var out = List[Float32](length=max(count, stg[].cap), fill=0)
            stg[].ctx.enqueue_copy(dst_ptr=out.unsafe_ptr(), src_buf=stg[].buf)
            stg[].ctx.synchronize()
            out.resize(count, 0)
            return out^
        if dev_addr != 0:
            var dev = UnsafePointer[_VecDevice, MutAnyOrigin](unsafe_from_address=dev_addr)
            var cap = len(dev[].vecs)
            var out = List[Float32](length=max(count, cap), fill=0)
            dev[].ctx.enqueue_copy(dst_ptr=out.unsafe_ptr(), src_buf=dev[].vecs)
            dev[].ctx.synchronize()
            out.resize(count, 0)
            return out^
        raise Error("ensure_host_data: vectors are neither staged nor built on the GPU")
    else:
        raise Error(NO_GPU_MESSAGE)


def _download_dev_gmean(dev_addr: Int, count: Int) raises -> List[Float32]:
    comptime if HAS_GPU:
        if count <= 0 or dev_addr == 0:
            return List[Float32]()
        var dev = UnsafePointer[_VecDevice, MutAnyOrigin](unsafe_from_address=dev_addr)
        var cap = len(dev[].gmean)
        var out = List[Float32](length=max(count, cap), fill=0)
        dev[].ctx.enqueue_copy(dst_ptr=out.unsafe_ptr(), src_buf=dev[].gmean)
        dev[].ctx.synchronize()
        out.resize(count, 0)
        return out^
    else:
        raise Error(NO_GPU_MESSAGE)


def check_device_vectors(device_ptr: Int, device_id: Int, n: Int, dim: Int, check_unit: Bool, norm_tol: Float64,
                         model: String, caller: String) raises:
    """F-245: validates `n * dim` float32 vectors at `device_ptr` on GPU `device_id` (0) without copying the vectors to the host:
    1 byte per row is written on the GPU and checked on the host."""
    if n <= 0:
        return
    if not gpu_available():
        raise fail(OMX_E_NO_GPU, NO_GPU_MESSAGE if not HAS_GPU else caller + ": no GPU on this machine or build")
    if device_id != 0:
        raise fail(OMX_E_ARG, caller + ": device_id must be 0 (the engine's GPU context), got " + String(device_id))
    if device_ptr == 0:
        raise fail(OMX_E_ARG, caller + ": device vectors pointer is NULL")
    comptime if HAS_GPU:
        var ctx = DeviceContext()
        var fb = ctx.enqueue_create_buffer[DType.uint8](n)
        var wpb = _BLOCK // _WARP
        ctx.enqueue_function[_check_vecs_kernel](
            Int64(device_ptr), Int64(n), Int64(dim), Int64(1 if check_unit else 0), Float32(norm_tol),
            Int64(Int(fb.unsafe_ptr())), grid_dim=ceildiv(n, wpb), block_dim=_BLOCK,
        )
        var flags = List[UInt8](length=n, fill=0)
        ctx.enqueue_copy(dst_ptr=flags.unsafe_ptr(), src_buf=fb)
        ctx.synchronize()
        _ = fb^
        for i in range(n):
            if flags[i] == 1:
                raise fail(OMX_E_ARG, caller + ": vector " + String(i) + " holds a NaN or an infinity")
            if flags[i] == 2:
                raise fail(OMX_E_ARG, caller + ": vector " + String(i) + " is not unit length (|length^2 - 1| > " + String(norm_tol) + ")" +
                           (("; the embedder `" + model + "` was recorded as normalised") if model.byte_length() > 0 else ""))
        _ = flags^
    else:
        raise fail(OMX_E_NO_GPU, NO_GPU_MESSAGE)


def _stage_device_rows(mut idx: VectorIndex, device_ptr: Int, n: Int) raises:
    """Appends `n * idx.dim` float32 values from `device_ptr` into `idx._staging` on the GPU (no host round trip)."""
    comptime if HAS_GPU:
        var old_elems = idx._rows * idx.dim
        var add_elems = n * idx.dim
        var need = old_elems + add_elems
        if idx._staging != 0:
            var stg = UnsafePointer[_VecStaging, MutAnyOrigin](unsafe_from_address=idx._staging)
            if need > stg[].cap:
                var new_cap = max(need, stg[].cap * 2)
                var nb = stg[].ctx.enqueue_create_buffer[DType.float32](new_cap)
                if old_elems > 0:
                    stg[].ctx.enqueue_function[_copy_f32_kernel](
                        Int64(Int(nb.unsafe_ptr())), Int64(Int(stg[].buf.unsafe_ptr())), Int64(old_elems),
                        grid_dim=ceildiv(old_elems, _BLOCK), block_dim=_BLOCK,
                    )
                stg[].ctx.synchronize()
                stg[].buf = nb^
                stg[].cap = new_cap
            stg[].ctx.enqueue_function[_copy_f32_kernel](
                Int64(Int(stg[].buf.unsafe_ptr()) + old_elems * 4), Int64(device_ptr), Int64(add_elems),
                grid_dim=ceildiv(add_elems, _BLOCK), block_dim=_BLOCK,
            )
            stg[].ctx.synchronize()
            return
        var ctx = DeviceContext()
        var cap = max(need, 1)
        var buf = ctx.enqueue_create_buffer[DType.float32](cap)
        if old_elems > 0:
            if idx._dev != 0:
                var dev = UnsafePointer[_VecDevice, MutAnyOrigin](unsafe_from_address=idx._dev)
                dev[].ctx.synchronize()
                ctx.enqueue_function[_copy_f32_kernel](
                    Int64(Int(buf.unsafe_ptr())), Int64(Int(dev[].vecs.unsafe_ptr())), Int64(old_elems),
                    grid_dim=ceildiv(old_elems, _BLOCK), block_dim=_BLOCK,
                )
                idx.data = List[Float32]()
            else:
                var old_data = idx.data^
                idx.data = List[Float32]()
                var hb = upload_vectors(ctx, old_data.unsafe_ptr(), old_elems)
                _ = old_data^
                ctx.enqueue_function[_copy_f32_kernel](
                    Int64(Int(buf.unsafe_ptr())), Int64(Int(hb.unsafe_ptr())), Int64(old_elems),
                    grid_dim=ceildiv(old_elems, _BLOCK), block_dim=_BLOCK,
                )
                ctx.synchronize()
                _ = hb^
        ctx.enqueue_function[_copy_f32_kernel](
            Int64(Int(buf.unsafe_ptr()) + old_elems * 4), Int64(device_ptr), Int64(add_elems),
            grid_dim=ceildiv(add_elems, _BLOCK), block_dim=_BLOCK,
        )
        ctx.synchronize()
        if idx._dev != 0:
            _free_device(idx._dev)
            idx._dev = 0
        var mem = unsafe_alloc[_VecStaging](1)
        mem.unsafe_write(_VecStaging(ctx^, buf^, cap))
        idx._staging = Int(mem)
    else:
        raise Error(NO_GPU_MESSAGE)


def _build_from_staging(mut idx: VectorIndex) raises -> Int:
    """Builds `_VecDevice` directly from GPU-staged vectors (`idx._staging` or `idx._dev`) without copying vectors to the host."""
    comptime if HAS_GPU:
        if idx._staging != 0:
            var p = UnsafePointer[_VecStaging, MutAnyOrigin](unsafe_from_address=idx._staging)
            var stg = p.take_pointee()
            p.free()
            idx._staging = 0
            if idx._dev != 0:
                _free_device(idx._dev)
                idx._dev = 0
            return stg^.into_vec_device(idx)
        var dp = UnsafePointer[_VecDevice, MutAnyOrigin](unsafe_from_address=idx._dev)
        var old_dev = dp.take_pointee()
        dp.free()
        idx._dev = 0
        return old_dev^.rebuild_vec_device(idx)
    else:
        raise Error(NO_GPU_MESSAGE)


def _finish_build_from_vecs(var ctx: DeviceContext, var vb: DeviceBuffer[DType.float32], mut idx: VectorIndex) raises -> Int:
    comptime if HAS_GPU:
        var G = idx.n_groups
        var dim = idx.dim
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
        var gb = ctx.enqueue_create_buffer[DType.float32](max(G * dim, 1))
        if G > 0:
            var ok_b = ctx.enqueue_create_buffer[DType.uint8](G)
            var wpb = _BLOCK // _WARP
            ctx.enqueue_function[_gmean_kernel](
                Int64(Int(vb.unsafe_ptr())), Int64(Int(ob.unsafe_ptr())), Int64(Int(fb.unsafe_ptr())), Int64(0),
                Int64(Int(gb.unsafe_ptr())), Int64(Int(ok_b.unsafe_ptr())), Int64(G), Int64(dim),
                grid_dim=ceildiv(G, wpb), block_dim=_BLOCK,
            )
            var ok_h = List[UInt8](length=G, fill=0)
            ctx.enqueue_copy(dst_ptr=ok_h.unsafe_ptr(), src_buf=ok_b)
            ctx.synchronize()
            for g in range(G):
                if ok_h[g] == 0:
                    if len(idx.present) == 0:
                        idx.present = List[UInt8](length=ceildiv(G, 8), fill=0xFF)
                    idx.present[g >> 3] &= ~(UInt8(1) << UInt8(g & 7))
            _ = ok_h^
            _ = ok_b^
        else:
            ctx.synchronize()
        _ = g32^
        var mem = unsafe_alloc[_VecDevice](1)
        mem.unsafe_write(_VecDevice(ctx^, vb^, gb^, ob^, fb^, grb^))
        return Int(mem)
    else:
        raise Error(NO_GPU_MESSAGE)


def search_device_group_mean(ctx: DeviceContext, vecs: Int, n: Int, dim: Int, q: List[Float32], k: Int, keep: List[UInt8],
                             order_a: Int, offs_a: Int, n_groups: Int) raises -> List[Hit]:
    """F-245: GPU `VEC_GROUP_MEAN` over a table's raw `VECTOR` column at `vecs`, with group layout `order_a` / `offs_a` on the device."""
    check_query(q)
    comptime if HAS_GPU:
        if k < 1 or n <= 0 or n_groups <= 0:
            return List[Hit]()
        var qb = ctx.enqueue_create_buffer[DType.float32](dim)
        ctx.enqueue_copy(dst_buf=qb, src_ptr=q.unsafe_ptr())
        var kb = ctx.enqueue_create_buffer[DType.uint8](max(len(keep), 1))
        if len(keep) > 0:
            ctx.enqueue_copy(dst_buf=kb, src_ptr=keep.unsafe_ptr())
        var keep_a = Int64(Int(kb.unsafe_ptr())) if len(keep) > 0 else Int64(0)
        var gm_b = ctx.enqueue_create_buffer[DType.float32](n_groups * dim)
        var ok_b = ctx.enqueue_create_buffer[DType.uint8](n_groups)
        var sb = ctx.enqueue_create_buffer[DType.float32](n_groups)
        var wpb = _BLOCK // _WARP
        ctx.enqueue_function[_gmean_kernel](
            Int64(vecs), Int64(order_a), Int64(offs_a), keep_a,
            Int64(Int(gm_b.unsafe_ptr())), Int64(Int(ok_b.unsafe_ptr())), Int64(n_groups), Int64(dim),
            grid_dim=ceildiv(n_groups, wpb), block_dim=_BLOCK,
        )
        ctx.enqueue_function[_scores_ok_kernel](
            Int64(Int(gm_b.unsafe_ptr())), Int64(Int(qb.unsafe_ptr())), Int64(Int(ok_b.unsafe_ptr())),
            Int64(Int(sb.unsafe_ptr())), Int64(n_groups), Int64(dim),
            grid_dim=ceildiv(n_groups, wpb), block_dim=_BLOCK,
        )
        var out = _top_hits(ctx, Int(sb.unsafe_ptr()), n_groups, k)
        _ = sb^
        _ = qb^
        _ = kb^
        _ = gm_b^
        _ = ok_b^
        return out^
    else:
        raise Error(NO_GPU_MESSAGE)


def search_device_group_mean_host_groups(ctx: DeviceContext, vecs: Int, n: Int, dim: Int, q: List[Float32], k: Int, keep: List[UInt8],
                                         order: List[Int32], offs: List[Int32], n_groups: Int) raises -> List[Hit]:
    """`search_device_group_mean` when `order` / `offs` live on the host (uploaded for this search and freed)."""
    comptime if HAS_GPU:
        if n_groups <= 0 or n <= 0 or k < 1:
            check_query(q)
            return List[Hit]()
        var ob = ctx.enqueue_create_buffer[DType.int32](max(len(order), 1))
        if len(order) > 0:
            ctx.enqueue_copy(dst_buf=ob, src_ptr=order.unsafe_ptr())
        var fb = ctx.enqueue_create_buffer[DType.int32](max(len(offs), 1))
        ctx.enqueue_copy(dst_buf=fb, src_ptr=offs.unsafe_ptr())
        ctx.synchronize()
        var hits = search_device_group_mean(ctx, vecs, n, dim, q, k, keep, Int(ob.unsafe_ptr()), Int(fb.unsafe_ptr()), n_groups)
        _ = ob^
        _ = fb^
        return hits^
    else:
        raise Error(NO_GPU_MESSAGE)
