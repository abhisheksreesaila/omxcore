"""F-270: where a GPU row search spends its time, phase by phase (the card is waited for after each phase, so the sum is
a little over a real search, printed beside it).

    build/vector_phases <rows> <dim> [k]
"""
from omxcore.addr import ptr_at
from std.math import ceildiv
from std.sys import argv
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext, DeviceBuffer
from max.gpu import thread_idx, block_idx
from omxcore.vector import _scores_kernel, _top_hits, search_device, VEC_ROWS, _BLOCK, _WARP, _F32P, _I32P
from omxcore.gpu import HAS_GPU

comptime REPS = 21


def _fill_kernel(v_i: Int64, g_i: Int64, n_i: Int64, dim_i: Int64):
    """Pseudo-random values in -0.5 .. 0.5; row r is in group r / 100."""
    var t = Int(block_idx.x) * _BLOCK + Int(thread_idx.x)
    var dim = Int(dim_i)
    if t < Int(n_i) * dim:
        var x = UInt32(t) * 2654435761 + 12345
        x ^= x >> 15
        x *= 2246822519
        x ^= x >> 13
        ptr_at[_F32P](Int(v_i))[t] = Float32(x & 0xFFFFFF) / Float32(16777216.0) - 0.5
    if t < Int(n_i):
        ptr_at[_I32P](Int(g_i))[t] = Int32(t // 100)


def med(var xs: List[Float64]) -> Float64:
    sort(xs)
    return xs[len(xs) // 2]


def ms(t0: Int, t1: Int) -> Float64:
    return Float64(t1 - t0) / 1e6


def now() -> Int:
    return Int(perf_counter_ns())


def main() raises:
    comptime if HAS_GPU:
        var a = argv()
        var n = Int(a[1])
        var dim = Int(a[2])
        var k = Int(a[3]) if len(a) > 3 else 10
        var ctx = DeviceContext()
        var vb = ctx.enqueue_create_buffer[DType.float32](n * dim)
        var gb = ctx.enqueue_create_buffer[DType.int32](n)
        var va = Int(vb.unsafe_ptr())
        var ga = Int(gb.unsafe_ptr())
        ctx.enqueue_function[_fill_kernel](Int64(va), Int64(ga), Int64(n), Int64(dim), grid_dim=ceildiv(n * dim, _BLOCK), block_dim=_BLOCK)
        ctx.synchronize()
        var q = List[Float32](length=dim, fill=0)
        for d in range(dim):
            q[d] = Float32((d * 37) % 11) / 11 - 0.4
        print("rows", n, "dim", dim, "k", k, "(ms, median of", REPS, ")")
        for pct in [100, 50, 10, 1]:
            var keep = List[UInt8]()
            if pct < 100:
                keep = List[UInt8](length=ceildiv(n, 8), fill=0)
                var s = UInt64(88172645463325252)
                for r in range(n):
                    s ^= s << 13
                    s ^= s >> 7
                    s ^= s << 17
                    if Int(s % 100) < pct:
                        keep[r >> 3] |= UInt8(1) << UInt8(r & 7)
            var up = List[Float64]()
            var score = List[Float64]()
            var top = List[Float64]()
            var whole = List[Float64]()
            for _ in range(REPS):
                ctx.synchronize()
                var t0 = now()
                var qb = ctx.enqueue_create_buffer[DType.float32](dim)
                ctx.enqueue_copy(dst_buf=qb, src_ptr=q.unsafe_ptr())
                var kb = ctx.enqueue_create_buffer[DType.uint8](max(len(keep), 1))
                if len(keep) > 0:
                    ctx.enqueue_copy(dst_buf=kb, src_ptr=keep.unsafe_ptr())
                ctx.synchronize()
                var t1 = now()
                var ka = Int64(Int(kb.unsafe_ptr())) if len(keep) > 0 else Int64(0)
                var sb = ctx.enqueue_create_buffer[DType.float32](n)
                ctx.enqueue_function[_scores_kernel](Int64(va), Int64(Int(qb.unsafe_ptr())), Int64(Int(sb.unsafe_ptr())), ka, Int64(0), Int64(ga),
                    Int64(n), Int64(dim), grid_dim=ceildiv(n, _BLOCK // _WARP), block_dim=_BLOCK)
                ctx.synchronize()
                var t2 = now()
                var th = _top_hits(ctx, Int(sb.unsafe_ptr()), n, k)
                var t3 = now()
                var hits = search_device(ctx, va, n, dim, q, k, VEC_ROWS, keep, List[UInt8](), ga, 0, 0, 0)
                var t4 = now()
                if len(hits) == 0 or hits[0].score != th[0].score:
                    raise Error("the phases and the search disagree")
                _ = qb^
                _ = kb^
                _ = sb^
                up.append(ms(t0, t1))
                score.append(ms(t1, t2))
                top.append(ms(t2, t3))
                whole.append(ms(t3, t4))
            print("keep", pct, "%: query+bitmap up", med(up^), "| scores", med(score^), "| top-k and back", med(top^), "| whole search", med(whole^))
        _ = vb^
        _ = gb^
    else:
        print("no GPU in this build")
