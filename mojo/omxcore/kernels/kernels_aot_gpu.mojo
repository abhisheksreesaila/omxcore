from max.gpu.host import DeviceContext, DeviceAttribute
from std.math import ceildiv
from max.gpu import thread_idx, block_idx, block_dim, grid_dim, barrier
from max.gpu.memory import AddressSpace, external_memory
from max.gpu.primitives.warp import vote, shuffle_idx, shuffle_down
from max.gpu.primitives.id import lane_id
from std.bit import pop_count, count_trailing_zeros
from std.sys._assembly import inlined_assembly
from std.memory import stack_allocation
from max.gpu.host.info import default_accelerator
from std.sys import is_defined
from ._atomic import Atomic

comptime BLOCK: Int = 256
comptime COARSE: Int = 4
comptime MAX_GROUPS: Int = 8192
comptime F32_MAX: Float32 = 3.4028235e38
comptime F32_MIN: Float32 = -3.4028235e38

@always_inline
def _f32(addr: Int) -> Pointer[Float32, MutUntrackedOrigin]:
    return Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr)

@always_inline
def _i32(addr: Int) -> Pointer[Int32, MutUntrackedOrigin]:
    return Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr)

@always_inline
def _i64(addr: Int) -> Pointer[Int64, MutUntrackedOrigin]:
    return Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr)

@always_inline
def _u8(addr: Int) -> Pointer[UInt8, MutUntrackedOrigin]:
    return Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=addr)


# Status of every exported GPU function: 0 ok, -2 out of GPU memory, -1 any other error. The
# Python wrappers (aot_kernels.py) raise on a non-zero status; the old `except: pass` returned
# garbage output with no error (F-055).
# NOTE: the out-of-memory test reads the exception text, so a Mojo/MAX rewording would turn -2 into -1;
# tests/test_gpu_kernel_errors.py::test_real_oversized_sort_returns_out_of_memory_status catches that.
def _status(e: Error) -> Int:
    var s = String(e)
    if "OUT_OF_MEMORY" in s or "out of memory" in s or "Out of memory" in s:
        return -2
    return -1

# Arrow string layout: offsets[n+1] point into one contiguous UTF-8 byte
# buffer. One GPU thread compares one row against the prefix bytes.
# ── grouped f32 aggregation (sum / count / min / max) ───────────────────────
# One templated kernel family, two strategies picked on the host by group
# count.  Both are grid-stride loops over a grid sized to the GPU (a few
# resident blocks per SM), so a block covers many rows before it flushes.
# (The old design launched one 1024-row block per slice, zeroed all 8192
# shared slots in each, flushed every slot with a global atomic, and faulted
# for > 8192 groups.)
#
#   SHARED ng <= SHARED_MAX_GROUPS (12288; 8192 on Apple) block-private table in
#                       *dynamic* shared memory sized to
#                       exactly ng slots, zeroed / flushed once per block
#   GLOBAL otherwise    atomics straight into the output (float min/max are the
#                       LLVM atomicrmw fmin/fmax, a CAS loop on NVPTX)
#
# The big win is in _atomic.mojo: atomics are `monotonic` (CUDA atomicAdd
# semantics).  The old seq_cst ordering made NVPTX emit a fence.sc.gpu around
# every atomic (~20x slower).  A register-accumulator path for <= 32 groups
# with warp-shuffle reduction was tried and was slower than shared atomics for
# float sums, so it was dropped.
#
# Rows with a label outside [0, ng) are ignored.
comptime OP_SUM: Int = 0
comptime OP_COUNT: Int = 1
comptime OP_MIN: Int = 2
comptime OP_MAX: Int = 3
# Dynamic shared memory a block may ask for: an Apple GPU (Metal) has 32 KB, NVIDIA 48 KB without opt-in. Same test
# as pipeline_gpu's APPLE_GPU / SMEM_LIMIT (`-D OMXCORE_APPLE_GPU_SHAPE` gives any GPU Apple's limits). F-195.
comptime GROUP_SMEM_LIMIT: Int = (32 if default_accelerator().is_apple_gpu() or is_defined["OMXCORE_APPLE_GPU_SHAPE"]() else 48) * 1024
comptime SHARED_MAX_GROUPS: Int = GROUP_SMEM_LIMIT // 4   # Float32 slots: 12288 on NVIDIA, 8192 on Apple
comptime SM_SHARED_BYTES: Int = 96 * 1024     # usable per SM on sm_80/86; 64 KB on a T4: this only sets how many blocks are launched, and one block asks for at most GROUP_SMEM_LIMIT
comptime MAX_BLOCKS_PER_SM: Int = 6           # global path: 1536 threads / 256
comptime SHARED_BLOCKS_PER_SM: Int = 3        # shared path: more resident blocks made shared-memory
                                              # float atomics contend (measured 1.5 ms vs 0.5 ms at 1000 groups)
comptime GA_UNROLL: Int = 4

@always_inline
def _ident[op: Int]() -> Float32:
    comptime if op == OP_MIN:
        return F32_MAX
    elif op == OP_MAX:
        return F32_MIN
    else:
        return 0.0

@always_inline
def _fold[op: Int](a: Float32, b: Float32) -> Float32:
    comptime if op == OP_MIN:
        return b if b < a else a
    elif op == OP_MAX:
        return b if b > a else a
    else:
        return a + b

@always_inline
def _atomic_fold[op: Int, space: AddressSpace](
    ptr: Pointer[Float32, MutUntrackedOrigin, address_space=space], v: Float32
):
    comptime if op == OP_MIN:
        _ = Atomic.min[space](ptr, v)
    elif op == OP_MAX:
        _ = Atomic.max[space](ptr, v)
    else:
        comptime if space == AddressSpace.GENERIC:
            Atomic.red_add_global(Int(ptr), v)
        else:
            _ = Atomic.fetch_add[space](ptr, v)

@always_inline
def _row_value[op: Int](val_addr: Int, i: Int) -> Float32:
    comptime if op == OP_COUNT:
        return 1.0
    else:
        return _f32(val_addr)[i]

def group_init_kernel[op: Int](out_addr_i64: Int64, ng_i64: Int64):
    var out_addr = Int(out_addr_i64)
    var ng = Int(ng_i64)
    var t = Int(block_idx.x) * BLOCK + Int(thread_idx.x)
    if t < ng:
        _f32(out_addr)[t] = _ident[op]()

def group_global_kernel[op: Int](
    out_addr_i64: Int64, val_addr_i64: Int64, lab_addr_i64: Int64, n_i64: Int64, ng_i64: Int64, stride_i64: Int64
):
    var out_addr = Int(out_addr_i64)
    var val_addr = Int(val_addr_i64)
    var lab_addr = Int(lab_addr_i64)
    var n = Int(n_i64)
    var ng = Int(ng_i64)
    var stride = Int(stride_i64)
    var i = Int(block_idx.x) * BLOCK + Int(thread_idx.x)
    while i + (GA_UNROLL - 1) * stride < n:
        var g = Array[Int, GA_UNROLL](fill=0)
        var v = Array[Float32, GA_UNROLL](fill=0.0)
        comptime for u in range(GA_UNROLL):
            g[u] = Int(_i32(lab_addr)[i + u * stride])
            v[u] = _row_value[op](val_addr, i + u * stride)
        comptime for u in range(GA_UNROLL):
            if g[u] >= 0 and g[u] < ng:
                _atomic_fold[op, AddressSpace.GENERIC](_f32(out_addr) + g[u], v[u])
        i += GA_UNROLL * stride
    while i < n:
        var gid = Int(_i32(lab_addr)[i])
        if gid >= 0 and gid < ng:
            _atomic_fold[op, AddressSpace.GENERIC](
                _f32(out_addr) + gid, _row_value[op](val_addr, i))
        i += stride

@always_inline
def _match_any(x: Int32) -> UInt32:
    """Mask of the warp lanes holding the same value as this lane (sm_70+ match.any)."""
    return inlined_assembly["match.any.sync.b32 $0, $1, 0xffffffff;", UInt32,
                            constraints="=r,r"](x.cast[DType.uint32]())

# Global-atomic path for SUM / COUNT with warp aggregation.  A float atomicrmw fadd
# lowers to a compare-exchange loop, so k threads adding to one hot group cost O(k^2)
# retries (10M rows, 100k groups, one key at 25%: 40 s).  Two fixes: the add is the
# native `red.global.add.f32`, and lanes of a warp that hold the same group are
# combined first (match.any, the group leader sums its members' values with
# shuffles), so a hot group costs one atomic per warp per row instead of one per row.
# Every lane runs every iteration (the shuffles need the full warp), rows past n are
# lanes with group -1.
def group_global_add_kernel[op: Int](
    out_addr_i64: Int64, val_addr_i64: Int64, lab_addr_i64: Int64, n_i64: Int64, ng_i64: Int64, stride_i64: Int64
):
    var out_addr = Int(out_addr_i64)
    var val_addr = Int(val_addr_i64)
    var lab_addr = Int(lab_addr_i64)
    var n = Int(n_i64)
    var ng = Int(ng_i64)
    var stride = Int(stride_i64)
    var lane = Int(lane_id())
    var i = Int(block_idx.x) * BLOCK + Int(thread_idx.x)
    for _ in range(ceildiv(n, stride)):
        var gid = Int32(-1)
        var v = Float32(0)
        if i < n:
            var g = _i32(lab_addr)[i]
            if g >= Int32(0) and Int(g) < ng:
                gid = g
                v = _row_value[op](val_addr, i)
        var mask = _match_any(gid)
        var leader = lane == Int(count_trailing_zeros(mask))
        var acc = Float32(0)
        comptime if op == OP_COUNT:
            acc = Float32(pop_count(mask))
        else:
            var m = mask if leader else UInt32(0)
            while vote[DType.uint32](m != UInt32(0)) != UInt32(0):
                var src = Int(count_trailing_zeros(m)) if m != UInt32(0) else lane
                var x = shuffle_idx(v, UInt32(src))
                if m != UInt32(0):
                    acc += x
                    m &= m - UInt32(1)
        if leader and gid >= Int32(0):
            Atomic.red_add_global(Int(_f32(out_addr) + Int(gid)), acc)
        i += stride

def group_shared_kernel[op: Int](
    out_addr_i64: Int64, val_addr_i64: Int64, lab_addr_i64: Int64, n_i64: Int64, ng_i64: Int64, stride_i64: Int64
):
    var out_addr = Int(out_addr_i64)
    var val_addr = Int(val_addr_i64)
    var lab_addr = Int(lab_addr_i64)
    var n = Int(n_i64)
    var ng = Int(ng_i64)
    var stride = Int(stride_i64)
    var shmem = rebind[
        Pointer[Scalar[DType.float32], MutUntrackedOrigin,
                      address_space=AddressSpace.SHARED]
    ](external_memory[
        Scalar[DType.float32],
        address_space=AddressSpace.SHARED,
        alignment=16,
        name="shared_dynamic_memory",
    ]())
    var tid = Int(thread_idx.x)
    var t = tid
    while t < ng:
        shmem[t] = _ident[op]()
        t += BLOCK
    barrier()
    var i = Int(block_idx.x) * BLOCK + tid
    while i + (GA_UNROLL - 1) * stride < n:
        var g = Array[Int, GA_UNROLL](fill=0)
        var v = Array[Float32, GA_UNROLL](fill=0.0)
        comptime for u in range(GA_UNROLL):
            g[u] = Int(_i32(lab_addr)[i + u * stride])
            v[u] = _row_value[op](val_addr, i + u * stride)
        comptime for u in range(GA_UNROLL):
            if g[u] >= 0 and g[u] < ng:
                _atomic_fold[op, AddressSpace.SHARED](shmem + g[u], v[u])
        i += GA_UNROLL * stride
    while i < n:
        var gid = Int(_i32(lab_addr)[i])
        if gid >= 0 and gid < ng:
            _atomic_fold[op, AddressSpace.SHARED](
                shmem + gid, _row_value[op](val_addr, i))
        i += stride
    barrier()
    t = tid
    while t < ng:
        var sv = shmem[t]
        if sv != _ident[op]():          # untouched slot: nothing to flush
            _atomic_fold[op, AddressSpace.GENERIC](_f32(out_addr) + t, sv)
        t += BLOCK

def group_shared_bytes(ng: Int, n: Int) -> Int:
    """The shared memory `run_group` launches `group_shared_kernel` with for `ng` groups and `n` rows (one Float32
    slot per group), or 0 when the global path runs: more groups than GROUP_SMEM_LIMIT holds, or too few rows."""
    if ng <= SHARED_MAX_GROUPS and n >= 4 * ng:
        return ng * 4
    return 0

def run_group[op: Int](
    out_addr: Int, val_addr: Int, lab_addr: Int, n: Int, ng: Int
) raises:
    if ng <= 0:
        return
    var ctx = DeviceContext()
    ctx.enqueue_function[group_init_kernel[op]](
        Int64(out_addr), Int64(ng), grid_dim=ceildiv(ng, BLOCK), block_dim=BLOCK)
    if n > 0:
        var sms = ctx.get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT)
        var smem = group_shared_bytes(ng, n)     # bound: GROUP_SMEM_LIMIT
        if smem > 0:
            var per_sm = max(1, min(SHARED_BLOCKS_PER_SM, SM_SHARED_BYTES // (smem + 1024)))
            # each block must cover >= ~2 rows per slot it flushes
            var blocks = max(1, min(sms * per_sm, n // (2 * ng)))
            blocks = min(blocks, ceildiv(n, BLOCK * GA_UNROLL))
            ctx.enqueue_function[group_shared_kernel[op]](
                Int64(out_addr), Int64(val_addr), Int64(lab_addr), Int64(n), Int64(ng), Int64(blocks * BLOCK),
                grid_dim=blocks, block_dim=BLOCK, shared_mem_bytes=smem)
        else:
            var blocks = min(sms * MAX_BLOCKS_PER_SM, ceildiv(n, BLOCK * GA_UNROLL))
            comptime if op == OP_SUM or op == OP_COUNT:
                ctx.enqueue_function[group_global_add_kernel[op]](
                    Int64(out_addr), Int64(val_addr), Int64(lab_addr), Int64(n), Int64(ng), Int64(blocks * BLOCK),
                    grid_dim=blocks, block_dim=BLOCK)
            else:
                ctx.enqueue_function[group_global_kernel[op]](
                    Int64(out_addr), Int64(val_addr), Int64(lab_addr), Int64(n), Int64(ng), Int64(blocks * BLOCK),
                    grid_dim=blocks, block_dim=BLOCK)
    ctx.synchronize()

@export
def group_sum_f32_gpu(
    out_addr: Int, val_addr: Int, lab_addr: Int, n_rows: Int, n_groups: Int
) abi("C") -> Int:
    try: run_group[OP_SUM](out_addr, val_addr, lab_addr, n_rows, n_groups)
    except e:
        return _status(e)
    return 0

@export
def group_min_f32_gpu(
    out_addr: Int, val_addr: Int, lab_addr: Int, n_rows: Int, n_groups: Int
) abi("C") -> Int:
    try: run_group[OP_MIN](out_addr, val_addr, lab_addr, n_rows, n_groups)
    except e:
        return _status(e)
    return 0

@export
def group_max_f32_gpu(
    out_addr: Int, val_addr: Int, lab_addr: Int, n_rows: Int, n_groups: Int
) abi("C") -> Int:
    try: run_group[OP_MAX](out_addr, val_addr, lab_addr, n_rows, n_groups)
    except e:
        return _status(e)
    return 0

@export
def group_count_f32_gpu(
    out_addr: Int, lab_addr: Int, n_rows: Int, n_groups: Int
) abi("C") -> Int:
    try: run_group[OP_COUNT](out_addr, 0, lab_addr, n_rows, n_groups)
    except e:
        return _status(e)
    return 0

# ── masked global aggregates ───────────────────────────────────────────────
# sum / sum_product / min / max over rows whose int32 mask != 0, plus the fused
# range5 sum-product.  All are memory-bound streaming reductions:
#   pass 1: grid-stride loop, MU independent rows in flight per thread, a per-thread
#           partial (float64 for sums, like the CPU kernels; float32 for min/max, since
#           float64 compares run at 1/64 rate on GeForce), then warp shuffle -> shared
#           -> one partial per block written to a scratch buffer (no atomics at all);
#   pass 2: one block folds the partials in a fixed order and writes the float32 result.
# The result is deterministic run to run.  Semantics match the CPU kernels: masked-out
# rows (NaN included) are ignored, NaN in a live row poisons sums and is skipped by
# min/max, an empty selection gives 0 / +F32_MAX / -F32_MAX.
comptime MU: Int = 4                      # independent rows per thread per iteration
comptime MASKED_BLOCKS_PER_SM: Int = 6    # 6 * 256 = 1536 threads/SM

@always_inline
def _f64(addr: Int) -> Pointer[Float64, MutUntrackedOrigin]:
    return Pointer[Float64, MutUntrackedOrigin](unsafe_from_address=addr)

@always_inline
def _warp_sum(v: Float64) -> Float64:
    var x = v
    comptime for k in range(5):
        # shuffle has no float64 overload: move the two 32-bit halves
        var bits = x.to_bits()
        var lo = shuffle_down(UInt32(bits & 0xFFFFFFFF), UInt32(16 >> k))
        var hi = shuffle_down(UInt32(bits >> 32), UInt32(16 >> k))
        x += Float64(from_bits=(UInt64(hi) << 32) | UInt64(lo))
    return x

@always_inline
def _warp_ext[is_min: Bool](v: Float32) -> Float32:
    var x = v
    comptime for k in range(5):
        var o = shuffle_down(x, UInt32(16 >> k))
        comptime if is_min:
            if o < x: x = o
        else:
            if o > x: x = o
    return x

# Every thread of the block must call these; the result is valid in thread 0.
@always_inline
def _block_sum(v: Float64) -> Float64:
    var sh = stack_allocation[32, Scalar[DType.float64],
        address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var w = _warp_sum(v)
    if tid % 32 == 0: sh[tid // 32] = w
    barrier()
    var r = Float64(0)
    if tid < BLOCK // 32: r = sh[tid]
    if tid < 32: r = _warp_sum(r)
    return r

@always_inline
def _block_ext[is_min: Bool](v: Float32, ident: Float32) -> Float32:
    var sh = stack_allocation[32, Scalar[DType.float32],
        address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var w = _warp_ext[is_min](v)
    if tid % 32 == 0: sh[tid // 32] = w
    barrier()
    var r = ident
    if tid < BLOCK // 32: r = sh[tid]
    if tid < 32: r = _warp_ext[is_min](r)
    return r

# a * b (prod) or a, in float64, of a live row; 0 for a masked-out row.
def masked_sum_pass1[prod: Bool](
    part_addr_i64: Int64, a_addr_i64: Int64, b_addr_i64: Int64, mask_addr_i64: Int64, n_i64: Int64, stride_i64: Int64
):
    var part_addr = Int(part_addr_i64)
    var a_addr = Int(a_addr_i64)
    var b_addr = Int(b_addr_i64)
    var mask_addr = Int(mask_addr_i64)
    var n = Int(n_i64)
    var stride = Int(stride_i64)
    var acc = Float64(0)
    var i = Int(block_idx.x) * BLOCK + Int(thread_idx.x)
    while i + (MU - 1) * stride < n:
        var m = Array[Int32, MU](fill=0)
        var x = Array[Float32, MU](fill=0.0)
        var y = Array[Float32, MU](fill=0.0)
        comptime for u in range(MU):
            m[u] = _i32(mask_addr)[i + u * stride]
            x[u] = _f32(a_addr)[i + u * stride]
            comptime if prod:
                y[u] = _f32(b_addr)[i + u * stride]
        comptime for u in range(MU):
            if m[u] != Int32(0):
                comptime if prod:
                    acc += x[u].cast[DType.float64]() * y[u].cast[DType.float64]()
                else:
                    acc += x[u].cast[DType.float64]()
        i += MU * stride
    while i < n:
        if _i32(mask_addr)[i] != Int32(0):
            comptime if prod:
                acc += _f32(a_addr)[i].cast[DType.float64]() * _f32(b_addr)[i].cast[DType.float64]()
            else:
                acc += _f32(a_addr)[i].cast[DType.float64]()
        i += stride
    var total = _block_sum(acc)
    if Int(thread_idx.x) == 0:
        _f64(part_addr)[Int(block_idx.x)] = total

def masked_ext_pass1[is_min: Bool](
    part_addr_i64: Int64, a_addr_i64: Int64, mask_addr_i64: Int64, n_i64: Int64, stride_i64: Int64
):
    var part_addr = Int(part_addr_i64)
    var a_addr = Int(a_addr_i64)
    var mask_addr = Int(mask_addr_i64)
    var n = Int(n_i64)
    var stride = Int(stride_i64)
    var ident = F32_MAX if is_min else F32_MIN
    var best = ident
    var i = Int(block_idx.x) * BLOCK + Int(thread_idx.x)
    while i + (MU - 1) * stride < n:
        var m = Array[Int32, MU](fill=0)
        var x = Array[Float32, MU](fill=0.0)
        comptime for u in range(MU):
            m[u] = _i32(mask_addr)[i + u * stride]
            x[u] = _f32(a_addr)[i + u * stride]
        comptime for u in range(MU):
            if m[u] != Int32(0):
                comptime if is_min:
                    if x[u] < best: best = x[u]
                else:
                    if x[u] > best: best = x[u]
        i += MU * stride
    while i < n:
        if _i32(mask_addr)[i] != Int32(0):
            var xv = _f32(a_addr)[i]
            comptime if is_min:
                if xv < best: best = xv
            else:
                if xv > best: best = xv
        i += stride
    var r = _block_ext[is_min](best, ident)
    if Int(thread_idx.x) == 0:
        _f64(part_addr)[Int(block_idx.x)] = r.cast[DType.float64]()

# One block folds the per-block partials (fixed order) into the float32 result.
def masked_final_sum(out_addr_i64: Int64, part_addr_i64: Int64, nparts_i64: Int64):
    var out_addr = Int(out_addr_i64)
    var part_addr = Int(part_addr_i64)
    var nparts = Int(nparts_i64)
    var acc = Float64(0)
    var t = Int(thread_idx.x)
    while t < nparts:
        acc += _f64(part_addr)[t]
        t += BLOCK
    var total = _block_sum(acc)
    if Int(thread_idx.x) == 0:
        _f64(out_addr)[0] = total

def masked_final_ext[is_min: Bool](out_addr_i64: Int64, part_addr_i64: Int64, nparts_i64: Int64):
    var out_addr = Int(out_addr_i64)
    var part_addr = Int(part_addr_i64)
    var nparts = Int(nparts_i64)
    var ident = F32_MAX if is_min else F32_MIN
    var best = ident
    var t = Int(thread_idx.x)
    while t < nparts:
        var x = _f64(part_addr)[t].cast[DType.float32]()
        comptime if is_min:
            if x < best: best = x
        else:
            if x > best: best = x
        t += BLOCK
    var r = _block_ext[is_min](best, ident)
    if Int(thread_idx.x) == 0:
        _f64(out_addr)[0] = r.cast[DType.float64]()

def masked_blocks(ctx: DeviceContext[], n: Int) raises -> Int:
    var sms = ctx.get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT)
    return max(1, min(sms * MASKED_BLOCKS_PER_SM, ceildiv(n, BLOCK * MU)))

@export
def masked_global_sum_f32_gpu(
    out_addr: Int, val_addr: Int, mask_addr: Int, n: Int
) abi("C") -> Int:
    try:
        var ctx = DeviceContext()
        var blocks = masked_blocks(ctx, n)
        var parts = ctx.enqueue_create_buffer[DType.float64](blocks)
        var pa = Int(parts.unsafe_ptr())
        if n > 0:
            ctx.enqueue_function[masked_sum_pass1[False]](
                Int64(pa), Int64(val_addr), Int64(0), Int64(mask_addr), Int64(n), Int64(blocks * BLOCK),
                grid_dim=blocks, block_dim=BLOCK)
        ctx.enqueue_function[masked_final_sum](
            Int64(out_addr), Int64(pa), Int64(blocks if n > 0 else 0), grid_dim=1, block_dim=BLOCK)
        ctx.synchronize()
        _ = len(parts)
    except e:
        return _status(e)
    return 0

@export
def masked_global_sum_product_f32_gpu(
    out_addr: Int, a_addr: Int, b_addr: Int, mask_addr: Int, n: Int
) abi("C") -> Int:
    try:
        var ctx = DeviceContext()
        var blocks = masked_blocks(ctx, n)
        var parts = ctx.enqueue_create_buffer[DType.float64](blocks)
        var pa = Int(parts.unsafe_ptr())
        if n > 0:
            ctx.enqueue_function[masked_sum_pass1[True]](
                Int64(pa), Int64(a_addr), Int64(b_addr), Int64(mask_addr), Int64(n), Int64(blocks * BLOCK),
                grid_dim=blocks, block_dim=BLOCK)
        ctx.enqueue_function[masked_final_sum](
            Int64(out_addr), Int64(pa), Int64(blocks if n > 0 else 0), grid_dim=1, block_dim=BLOCK)
        ctx.synchronize()
        _ = len(parts)
    except e:
        return _status(e)
    return 0

@export
def masked_global_min_f32_gpu(
    out_addr: Int, val_addr: Int, mask_addr: Int, n: Int
) abi("C") -> Int:
    try:
        var ctx = DeviceContext()
        var blocks = masked_blocks(ctx, n)
        var parts = ctx.enqueue_create_buffer[DType.float64](blocks)
        var pa = Int(parts.unsafe_ptr())
        if n > 0:
            ctx.enqueue_function[masked_ext_pass1[True]](
                Int64(pa), Int64(val_addr), Int64(mask_addr), Int64(n), Int64(blocks * BLOCK),
                grid_dim=blocks, block_dim=BLOCK)
        ctx.enqueue_function[masked_final_ext[True]](
            Int64(out_addr), Int64(pa), Int64(blocks if n > 0 else 0), grid_dim=1, block_dim=BLOCK)
        ctx.synchronize()
        _ = len(parts)
    except e:
        return _status(e)
    return 0

@export
def masked_global_max_f32_gpu(
    out_addr: Int, val_addr: Int, mask_addr: Int, n: Int
) abi("C") -> Int:
    try:
        var ctx = DeviceContext()
        var blocks = masked_blocks(ctx, n)
        var parts = ctx.enqueue_create_buffer[DType.float64](blocks)
        var pa = Int(parts.unsafe_ptr())
        if n > 0:
            ctx.enqueue_function[masked_ext_pass1[False]](
                Int64(pa), Int64(val_addr), Int64(mask_addr), Int64(n), Int64(blocks * BLOCK),
                grid_dim=blocks, block_dim=BLOCK)
        ctx.enqueue_function[masked_final_ext[False]](
            Int64(out_addr), Int64(pa), Int64(blocks if n > 0 else 0), grid_dim=1, block_dim=BLOCK)
        ctx.synchronize()
        _ = len(parts)
    except e:
        return _status(e)
    return 0

# Fused range predicate + product reduction: five comparisons decide whether a[i]*b[i]
# (float64) joins the sum.  Same two-pass structure as above.
def range5_pass1(
    part_addr_i64: Int64, a_addr_i64: Int64, b_addr_i64: Int64,
    int_col_addr_i64: Int64, float_col_addr_i64: Int64, upper_col_addr_i64: Int64,
    n_i64: Int64, ilo_i64: Int64, ihi_i64: Int64, flo: Float32, fhi: Float32, uhi: Float32,
    stride_i64: Int64,
):
    var part_addr = Int(part_addr_i64)
    var a_addr = Int(a_addr_i64)
    var b_addr = Int(b_addr_i64)
    var int_col_addr = Int(int_col_addr_i64)
    var float_col_addr = Int(float_col_addr_i64)
    var upper_col_addr = Int(upper_col_addr_i64)
    var n = Int(n_i64)
    var ilo = Int(ilo_i64)
    var ihi = Int(ihi_i64)
    var stride = Int(stride_i64)
    var acc = Float64(0)
    var row = Int(block_idx.x) * BLOCK + Int(thread_idx.x)
    while row < n:
        var int_value = Int(_i32(int_col_addr)[row])
        var float_value = _f32(float_col_addr)[row]
        var upper_value = _f32(upper_col_addr)[row]
        if (int_value >= ilo and int_value < ihi and
                float_value >= flo and float_value <= fhi and
                upper_value < uhi):
            acc += _f32(a_addr)[row].cast[DType.float64]() * _f32(b_addr)[row].cast[DType.float64]()
        row += stride
    var total = _block_sum(acc)
    if Int(thread_idx.x) == 0:
        _f64(part_addr)[Int(block_idx.x)] = total

@export
def range5_sum_product_f32_gpu(
    out_addr: Int,
    a_addr: Int,
    b_addr: Int,
    int_col_addr: Int,
    float_col_addr: Int,
    upper_col_addr: Int,
    n: Int,
    int_lo: Int,
    int_hi: Int,
    float_lo: Float32,
    float_hi: Float32,
    upper_hi: Float32,
) abi("C") -> Int:
    try:
        var ctx = DeviceContext()
        var blocks = masked_blocks(ctx, n)
        var parts = ctx.enqueue_create_buffer[DType.float64](blocks)
        var pa = Int(parts.unsafe_ptr())
        if n > 0:
            ctx.enqueue_function[range5_pass1](
                Int64(pa), Int64(a_addr), Int64(b_addr), Int64(int_col_addr), Int64(float_col_addr), Int64(upper_col_addr),
                Int64(n), Int64(int_lo), Int64(int_hi), float_lo, float_hi, upper_hi, Int64(blocks * BLOCK),
                grid_dim=blocks, block_dim=BLOCK)
        ctx.enqueue_function[masked_final_sum](
            Int64(out_addr), Int64(pa), Int64(blocks if n > 0 else 0), grid_dim=1, block_dim=BLOCK)
        ctx.synchronize()
        _ = len(parts)
    except e:
        return _status(e)
    return 0

# Mark right-side keys satisfying right_a < right_b, then count left rows by
# group when their key is marked and left_lo <= left_range < left_hi.
# Count right-key occurrences, then emit one count for every left key. This is
# the compact form of a left join followed by COUNT(right_key) per left row.
# Exact distinct (order, supplier) counting for Q21. Hash slots use a state
# machine: 0=empty, -1=writer owns slot, 1=ready. Full key comparison resolves
# hash collisions without relying on fingerprints.
