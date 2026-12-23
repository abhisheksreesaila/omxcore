# F-253: the picture kernels on this machine's GPU against the same formulas on the CPU: planes with padding, I420 and NV12, both matrices and
# ranges, an odd size, every byte of the output buffer read back. On an Apple GPU this is the proof that the writes arrive.
from std.math import ceildiv
from std.memory import bitcast
from max.gpu.host import DeviceContext
from omxcore.robot.video.convert import (yuv420_to_rgb_kernel, yuv420_to_rgb_cpu, nv12_to_rgb_kernel, rgb_transform_kernel, rgb_transform_cpu,
                                         pack_f32_pair, DTYPE_F32, DTYPE_BF16, _BLOCK)


def expect(cond: Bool, what: String) raises:
    if not cond:
        raise Error("FAILED: " + what)


def noise(n: Int, seed: Int) -> List[UInt8]:
    var out = List[UInt8](capacity=n)
    var x = UInt32(seed * 2654435761 + 1)
    for _ in range(n):
        x ^= x << 13
        x ^= x >> 17
        x ^= x << 5
        out.append(UInt8(x >> 24))
    return out^


def pictures(ctx: DeviceContext, w: Int, h: Int) raises:
    var yp = w + 5
    var cw = (w + 1) // 2
    var ch = (h + 1) // 2
    var n = 3 * w * h
    for nv12 in [False, True]:
        var step = 2 if nv12 else 1
        var cp = cw * step + 3
        var src = noise(yp * h + 2 * cp * ch, w + h)
        var dsrc = ctx.enqueue_create_buffer[DType.uint8](len(src))
        ctx.enqueue_copy(dst_buf=dsrc, src_ptr=src.unsafe_ptr())
        var v_off = 1 if nv12 else cp * ch
        for bt709 in [0, 1]:
            for full in [0, 1]:
                var want = List[UInt8](length=n + 8, fill=77)
                var a = Int(src.unsafe_ptr())
                yuv420_to_rgb_cpu(a, yp, a + yp * h, a + yp * h + v_off, cp, step, Int(want.unsafe_ptr()), w, h, bt709 != 0, full != 0)
                var dst = ctx.enqueue_create_buffer[DType.uint8](n + 8)
                ctx.enqueue_memset(dst, 77)
                var d = Int(dsrc.unsafe_ptr())
                ctx.enqueue_function[yuv420_to_rgb_kernel](
                    Int64(d), Int64(yp), Int64(d + yp * h), Int64(d + yp * h + v_off), Int64(cp), Int64(step), Int64(Int(dst.unsafe_ptr())),
                    Int64(w), Int64(h), Int64(bt709), Int64(full), grid_dim=ceildiv(w * h, _BLOCK), block_dim=_BLOCK)
                var got = List[UInt8](length=n + 8, fill=0)
                ctx.enqueue_copy(dst_ptr=got.unsafe_ptr(), src_buf=dst)
                ctx.synchronize()
                _ = len(src)
                var worst = 0
                var off = 0
                for i in range(n + 8):
                    var e = abs(Int(got[i]) - Int(want[i]))
                    worst = max(worst, e)
                    off += 1 if e != 0 else 0
                # a product rounded differently (one instruction or two) may tip a truncated value by one, seldom
                expect(worst <= 1 and off * 200 <= n, "yuv " + String(w) + "x" + String(h) + " nv12 " + String(nv12) + " bt709 " + String(bt709) +
                       " full " + String(full) + ": worst " + String(worst) + ", " + String(off) + " of " + String(n) + " differ")


def transforms(ctx: DeviceContext) raises:
    var h = 13
    var w = 17
    var src = noise(3 * 3 * h * w, 5)
    var map: List[Int32] = [2, 0, 2, 1]
    var dsrc = ctx.enqueue_create_buffer[DType.uint8](len(src))
    ctx.enqueue_copy(dst_buf=dsrc, src_ptr=src.unsafe_ptr())
    var dmap = ctx.enqueue_create_buffer[DType.int32](4)
    ctx.enqueue_copy(dst_buf=dmap, src_ptr=map.unsafe_ptr())
    for out in [8, 9]:                                   # 9 rows: the crop as it is; 8: resized
        for dtype in [DTYPE_F32, DTYPE_BF16]:
            var el = 2 if dtype == DTYPE_BF16 else 4
            var plane = out * 11
            var n = 4 * 3 * plane
            var want = List[UInt8](length=n * el, fill=0)
            rgb_transform_cpu(Int(src.unsafe_ptr()), Int(map.unsafe_ptr()), Int(want.unsafe_ptr()), 4, h, w, 2, 3, 9, 11, out, 11, dtype,
                              0.485, 0.456, 0.406, 0.229, 0.224, 0.225)
            var dst = ctx.enqueue_create_buffer[DType.uint8](n * el)
            ctx.enqueue_memset(dst, 0)
            ctx.enqueue_function[rgb_transform_kernel](
                Int64(Int(dsrc.unsafe_ptr())), Int64(Int(dmap.unsafe_ptr())), Int64(Int(dst.unsafe_ptr())), Int64(4), Int64(h), Int64(w),
                Int64(2), Int64(3), Int64(9), Int64(11), Int64(out), Int64(11), Int64(dtype), pack_f32_pair(0.485, 0.456),
                pack_f32_pair(0.406, 0.229), pack_f32_pair(0.224, 0.225), grid_dim=ceildiv(4 * plane, _BLOCK), block_dim=_BLOCK)
            var got = List[UInt8](length=n * el, fill=0)
            ctx.enqueue_copy(dst_ptr=got.unsafe_ptr(), src_buf=dst)
            ctx.synchronize()
            var worst = 0.0
            for i in range(n):
                worst = max(worst, abs(Float64(value(got, i, el)) - Float64(value(want, i, el))))
            _ = len(src)
            _ = len(map)
            expect(worst <= (0.0 if out == 9 and el == 4 else (2e-6 if el == 4 else 0.016)), "transform to " + String(out) + " rows, " + String(el) + " bytes: off by " + String(worst))


def value(xs: List[UInt8], i: Int, el: Int) -> Float32:
    var v = UInt32(0)
    for k in range(el):
        v |= UInt32(xs[i * el + k]) << UInt32(8 * (k + 4 - el))
    return Float32(from_bits=v)


def main() raises:
    if DeviceContext.number_of_devices() == 0:
        print("skipped: no GPU")
        return
    var ctx = DeviceContext()
    pictures(ctx, 64, 48)
    pictures(ctx, 37, 21)                                # odd: the last chroma sample covers one column, one row
    transforms(ctx)
    print("ok")
