"""YUV 4:2:0 to planar RGB and fused RGB crop + bilinear resize + normalize (F-226, F-233, F-240, F-251).

    nv12_to_rgb_kernel     NVDEC's mapped NV12 pictures, on the GPU (one thread a pixel; unchanged since F-226)
    yuv420_to_rgb_kernel   any 4:2:0 picture whose planes are in device memory (I420: U and V planes, step 1; NV12: one
                           interleaved plane, step 2): a decoder plugin's host pictures once uploaded
    yuv420_to_rgb_cpu      the same picture converted on the CPU, for a process without a GPU
    rgb_transform_kernel   F-251: fused crop + bilinear resize + normalize (uint8 CHW -> float32 / bfloat16 CHW) on GPU
    rgb_transform_cpu      F-251: the same fused transform on the CPU

The YUV->RGB paths spell out one formula (`_rgb`), and the RGB transform paths share `_rgb_transform_pixel` + `_f32_to_bf16_bits`
(IEEE-754 RNE `float32 -> bfloat16`; unresized `(px / 255 - mean) / std` is bit-identical to PyTorch, and bilinear resize is within 1 ULP)."""
from max.gpu import thread_idx, block_idx
from std.memory import UnsafePointer
from std.sys import is_apple_gpu

comptime _BLOCK = 256
comptime DTYPE_F32 = 0
comptime DTYPE_BF16 = 1

# ---- the conversion kernel ------------------------------------------------------------------------------------------

# Memory reached through an address passed as an integer: on an Apple GPU such a pointer must be in the device address space, or its
# writes vanish without an error (kernels/pipeline_gpu.mojo, F-253); elsewhere, the CPU included, the plain pointer as before.
comptime _KAS = AddressSpace.GLOBAL if is_apple_gpu() else AddressSpace.GENERIC
comptime _BP = Pointer[UInt8, MutUntrackedOrigin, address_space=_KAS]
comptime _HP = UnsafePointer[UInt8, MutUntrackedOrigin]          # host memory
comptime _U16P = Pointer[UInt16, MutUntrackedOrigin, address_space=_KAS]
comptime _I32P = Pointer[Int32, MutUntrackedOrigin, address_space=_KAS]
comptime _F32P = Pointer[Float32, MutUntrackedOrigin, address_space=_KAS]


def nv12_to_rgb_kernel(src_i: Int64, pitch_i: Int64, chroma_i: Int64, dst_i: Int64, w_i: Int64, h_i: Int64,
                       bt709_i: Int64, full_i: Int64):
    """One thread a pixel: NV12 (a luma plane, then interleaved U / V at half resolution, `pitch` bytes a row) to planar
    RGB uint8 at dst (3 planes of h x w). The chroma sample of each 2 x 2 block is used as is (no interpolation), as
    swscale's unscaled yuv420p -> rgb24 converter does."""
    var w = Int(w_i)
    var h = Int(h_i)
    var i = Int(block_idx.x) * _BLOCK + Int(thread_idx.x)
    if i >= w * h:
        return
    var y = i // w
    var x = i - y * w
    var pitch = Int(pitch_i)
    var src = Int(src_i)
    var yy = Float32(_BP(unsafe_from_address=src + y * pitch + x)[])
    var c = src + Int(chroma_i) + (y >> 1) * pitch + (x & ~1)
    var u = Float32(_BP(unsafe_from_address=c)[]) - 128.0
    var v = Float32(_BP(unsafe_from_address=c + 1)[]) - 128.0
    var r: Float32
    var g: Float32
    var b: Float32
    if full_i != 0:
        if bt709_i != 0:
            r = yy + 1.5748 * v
            g = yy - 0.1873 * u - 0.4681 * v
            b = yy + 1.8556 * u
        else:
            r = yy + 1.402 * v
            g = yy - 0.344136 * u - 0.714136 * v
            b = yy + 1.772 * u
    else:
        var l = (yy - 16.0) * 1.164383
        if bt709_i != 0:
            r = l + 1.792741 * v
            g = l - 0.213249 * u - 0.532909 * v
            b = l + 2.112402 * u
        else:
            r = l + 1.596027 * v
            g = l - 0.391762 * u - 0.812968 * v
            b = l + 2.017232 * u
    var plane = w * h
    var dst = Int(dst_i)
    # truncated, not rounded: swscale's tables round down (MAD to PyAV 0.47/255 truncated, 0.95 rounded half up)
    _BP(unsafe_from_address=dst + i)[] = UInt8(min(max(r, 0.0), 255.0))
    _BP(unsafe_from_address=dst + plane + i)[] = UInt8(min(max(g, 0.0), 255.0))
    _BP(unsafe_from_address=dst + 2 * plane + i)[] = UInt8(min(max(b, 0.0), 255.0))



@always_inline
def _rgb[n: Int](yy: SIMD[DType.float32, n], u: SIMD[DType.float32, n], v: SIMD[DType.float32, n], bt709: Bool,
               full: Bool) -> Tuple[SIMD[DType.uint8, n], SIMD[DType.uint8, n], SIMD[DType.uint8, n]]:
    """A pixel in each lane: luma and centred chroma (u - 128, v - 128) to RGB, truncated (as `nv12_to_rgb_kernel` writes it)."""
    var r: SIMD[DType.float32, n]
    var g: SIMD[DType.float32, n]
    var b: SIMD[DType.float32, n]
    if full:
        if bt709:
            r = yy + 1.5748 * v
            g = yy - 0.1873 * u - 0.4681 * v
            b = yy + 1.8556 * u
        else:
            r = yy + 1.402 * v
            g = yy - 0.344136 * u - 0.714136 * v
            b = yy + 1.772 * u
    else:
        var l = (yy - 16.0) * 1.164383
        if bt709:
            r = l + 1.792741 * v
            g = l - 0.213249 * u - 0.532909 * v
            b = l + 2.112402 * u
        else:
            r = l + 1.596027 * v
            g = l - 0.391762 * u - 0.812968 * v
            b = l + 2.017232 * u
    return (min(max(r, 0.0), 255.0).cast[DType.uint8](), min(max(g, 0.0), 255.0).cast[DType.uint8](), min(max(b, 0.0), 255.0).cast[DType.uint8]())


def yuv420_to_rgb_kernel(y_i: Int64, y_pitch_i: Int64, u_i: Int64, v_i: Int64, c_pitch_i: Int64, c_step_i: Int64, dst_i: Int64,
                         w_i: Int64, h_i: Int64, bt709_i: Int64, full_i: Int64):
    """One thread a pixel: a 4:2:0 picture (luma plane at y, chroma samples at u / v + row * c_pitch + (x / 2) * c_step) to planar
    RGB uint8 at dst (3 planes of h x w). The chroma sample of each 2 x 2 block is used as is, as `nv12_to_rgb_kernel` does."""
    var w = Int(w_i)
    var h = Int(h_i)
    var i = Int(block_idx.x) * _BLOCK + Int(thread_idx.x)
    if i >= w * h:
        return
    var y = i // w
    var x = i - y * w
    var yy = Float32(_BP(unsafe_from_address=Int(y_i) + y * Int(y_pitch_i) + x)[])
    var c = (y >> 1) * Int(c_pitch_i) + (x >> 1) * Int(c_step_i)
    var u = Float32(_BP(unsafe_from_address=Int(u_i) + c)[]) - 128.0
    var v = Float32(_BP(unsafe_from_address=Int(v_i) + c)[]) - 128.0
    var px = _rgb[1](yy, u, v, bt709_i != 0, full_i != 0)
    var plane = w * h
    var dst = Int(dst_i)
    _BP(unsafe_from_address=dst + i)[] = px[0]
    _BP(unsafe_from_address=dst + plane + i)[] = px[1]
    _BP(unsafe_from_address=dst + 2 * plane + i)[] = px[2]


def yuv420_to_rgb_cpu(y_addr: Int, y_pitch: Int, u_addr: Int, v_addr: Int, c_pitch: Int, c_step: Int, dst: Int, w: Int, h: Int,
                      bt709: Bool, full: Bool):
    """`yuv420_to_rgb_kernel` on the CPU, row by row (host addresses)."""
    if full:
        if bt709:
            _rgb_rows[True, True](y_addr, y_pitch, u_addr, v_addr, c_pitch, c_step, dst, w, h)
        else:
            _rgb_rows[False, True](y_addr, y_pitch, u_addr, v_addr, c_pitch, c_step, dst, w, h)
    elif bt709:
        _rgb_rows[True, False](y_addr, y_pitch, u_addr, v_addr, c_pitch, c_step, dst, w, h)
    else:
        _rgb_rows[False, False](y_addr, y_pitch, u_addr, v_addr, c_pitch, c_step, dst, w, h)


comptime _PX = 16                     # pixels converted at once


def _rgb_rows[bt709: Bool, full: Bool](y_addr: Int, y_pitch: Int, u_addr: Int, v_addr: Int, c_pitch: Int, c_step: Int, dst: Int, w: Int, h: Int):
    """_PX pixels at a time, then the rest of the row one by one: the same arithmetic lane by lane, so the same bytes."""
    comptime C = _PX // 2
    var plane = w * h
    for y in range(h):
        var yrow = _HP(unsafe_from_address=y_addr + y * y_pitch)
        var urow = _HP(unsafe_from_address=u_addr + (y >> 1) * c_pitch)
        var vrow = _HP(unsafe_from_address=v_addr + (y >> 1) * c_pitch)
        var o = _HP(unsafe_from_address=dst + y * w)
        var x = 0
        while x + _PX <= w:
            var yy = yrow.load[width=_PX](x).cast[DType.float32]()
            var u: SIMD[DType.uint8, C]
            var v: SIMD[DType.uint8, C]
            if c_step == 2 and vrow == urow + 1:                   # NV12
                var both = urow.load[width=_PX](x).deinterleave()
                u = both[0]
                v = both[1]
            elif c_step == 1:
                u = urow.load[width=C](x >> 1)
                v = vrow.load[width=C](x >> 1)
            else:
                u = SIMD[DType.uint8, C]()
                v = SIMD[DType.uint8, C]()
                for k in range(C):
                    u[k] = urow[((x >> 1) + k) * c_step]
                    v[k] = vrow[((x >> 1) + k) * c_step]
            var px = _rgb[_PX](yy, u.interleave(u).cast[DType.float32]() - 128.0, v.interleave(v).cast[DType.float32]() - 128.0, bt709, full)
            o.store(x, px[0])
            o.store(plane + x, px[1])
            o.store(2 * plane + x, px[2])
            x += _PX
        while x < w:
            var c = (x >> 1) * c_step
            var px = _rgb[1](yrow[x].cast[DType.float32](), urow[c].cast[DType.float32]() - 128.0, vrow[c].cast[DType.float32]() - 128.0, bt709, full)
            o[x] = px[0]
            o[plane + x] = px[1]
            o[2 * plane + x] = px[2]
            x += 1


# ---- F-251: fused RGB crop + bilinear resize + normalize (uint8 -> float32 / bfloat16 CHW) --------------------------

@always_inline
def pack_f32_pair(a: Float32, b: Float32) -> Int64:
    """Packs two Float32 scalars into one Int64 kernel parameter."""
    var lo = UInt64(a.to_bits())
    var hi = UInt64(b.to_bits())
    return Int64((hi << 32) | lo)


@always_inline
def _unpack_f32_lo(v: Int64) -> Float32:
    return Float32(from_bits=UInt32(UInt64(v) & UInt64(0xFFFFFFFF)))


@always_inline
def _unpack_f32_hi(v: Int64) -> Float32:
    return Float32(from_bits=UInt32(UInt64(v) >> 32))


@always_inline
def _f32_to_bf16_bits(x: Float32) -> UInt16:
    """IEEE-754 float32 -> bfloat16 round-to-nearest-even (bit-exact with PyTorch `to(torch.bfloat16)`)."""
    var bits = UInt32(x.to_bits())
    if (bits & UInt32(0x7F800000)) == UInt32(0x7F800000):
        if (bits & UInt32(0x007FFFFF)) != 0:
            return UInt16(bits >> 16) | UInt16(0x0040)
        return UInt16(bits >> 16)
    var lsb = (bits >> 16) & UInt32(1)
    return UInt16((bits + UInt32(0x7FFF) + lsb) >> 16)


@always_inline
def _rgb_transform_pixel(src_base: Int, src_plane: Int, src_w: Int,
                         crop_y: Int, crop_x: Int, crop_h: Int, crop_w: Int,
                         out_h: Int, out_w: Int, oy: Int, ox: Int,
                         m0: Float32, m1: Float32, m2: Float32,
                         s0: Float32, s1: Float32, s2: Float32) -> Tuple[Float32, Float32, Float32]:
    """Samples one `(oy, ox)` pixel across all 3 channels from cropped planar `uint8` RGB (`align_corners=False` bilinear
    when resizing, exact integer gather when `crop_h == out_h and crop_w == out_w`) and applies `(px / 255 - mean) / std`."""
    var r: Float32
    var g: Float32
    var b: Float32
    if crop_h == out_h and crop_w == out_w:
        var off = (crop_y + oy) * src_w + (crop_x + ox)
        r = Float32(_BP(unsafe_from_address=src_base + off)[])
        g = Float32(_BP(unsafe_from_address=src_base + src_plane + off)[])
        b = Float32(_BP(unsafe_from_address=src_base + 2 * src_plane + off)[])
    else:
        var scale_y = Float32(crop_h) / Float32(out_h)
        var scale_x = Float32(crop_w) / Float32(out_w)
        var fy = min(max((Float32(oy) + 0.5) * scale_y - 0.5, 0.0), Float32(crop_h - 1))
        var fx = min(max((Float32(ox) + 0.5) * scale_x - 0.5, 0.0), Float32(crop_w - 1))
        var y0 = Int(fy)
        var y1 = min(y0 + 1, crop_h - 1)
        var wy = fy - Float32(y0)
        var x0 = Int(fx)
        var x1 = min(x0 + 1, crop_w - 1)
        var wx = fx - Float32(x0)
        var w0 = Float32(1.0) - wy
        var u0 = Float32(1.0) - wx
        var r0 = (crop_y + y0) * src_w
        var r1 = (crop_y + y1) * src_w
        var sx0 = crop_x + x0
        var sx1 = crop_x + x1

        var r00 = Float32(_BP(unsafe_from_address=src_base + r0 + sx0)[])
        var r01 = Float32(_BP(unsafe_from_address=src_base + r0 + sx1)[])
        var r10 = Float32(_BP(unsafe_from_address=src_base + r1 + sx0)[])
        var r11 = Float32(_BP(unsafe_from_address=src_base + r1 + sx1)[])
        r = w0 * (u0 * r00 + wx * r01) + wy * (u0 * r10 + wx * r11)

        var g_base = src_base + src_plane
        var g00 = Float32(_BP(unsafe_from_address=g_base + r0 + sx0)[])
        var g01 = Float32(_BP(unsafe_from_address=g_base + r0 + sx1)[])
        var g10 = Float32(_BP(unsafe_from_address=g_base + r1 + sx0)[])
        var g11 = Float32(_BP(unsafe_from_address=g_base + r1 + sx1)[])
        g = w0 * (u0 * g00 + wx * g01) + wy * (u0 * g10 + wx * g11)

        var b_base = src_base + 2 * src_plane
        var b00 = Float32(_BP(unsafe_from_address=b_base + r0 + sx0)[])
        var b01 = Float32(_BP(unsafe_from_address=b_base + r0 + sx1)[])
        var b10 = Float32(_BP(unsafe_from_address=b_base + r1 + sx0)[])
        var b11 = Float32(_BP(unsafe_from_address=b_base + r1 + sx1)[])
        b = w0 * (u0 * b00 + wx * b01) + wy * (u0 * b10 + wx * b11)

    var d255 = Float32(255.0)
    return ((r / d255 - m0) / s0, (g / d255 - m1) / s1, (b / d255 - m2) / s2)


def rgb_transform_kernel(src_i: Int64, idx_map_i: Int64, dst_i: Int64,
                         n_out_i: Int64, src_h_i: Int64, src_w_i: Int64,
                         crop_y_i: Int64, crop_x_i: Int64, crop_h_i: Int64, crop_w_i: Int64,
                         out_h_i: Int64, out_w_i: Int64, dtype_i: Int64,
                         m01_i: Int64, m2_s0_i: Int64, s12_i: Int64):
    """One thread per `(out_frame, oy, ox)`: gathers `src_frame = idx_map[out_frame]` (or `out_frame` when `idx_map_i == 0`),
    crops `(crop_y, crop_x, crop_h, crop_w)`, bilinearly resizes (`align_corners=False`) to `(out_h, out_w)`, normalizes
    `(px / 255 - mean[c]) / std[c]`, and writes planar CHW `float32` (`DTYPE_F32`) or `bfloat16` (`DTYPE_BF16`) to `dst_i`."""
    var n_out = Int(n_out_i)
    var out_h = Int(out_h_i)
    var out_w = Int(out_w_i)
    var out_plane = out_h * out_w
    var total = n_out * out_plane
    var tid = Int(block_idx.x) * _BLOCK + Int(thread_idx.x)
    if tid >= total:
        return
    var f = tid // out_plane
    var rem = tid - f * out_plane
    var oy = rem // out_w
    var ox = rem - oy * out_w
    var sf = Int(_I32P(unsafe_from_address=Int(idx_map_i))[f]) if Int(idx_map_i) != 0 else f
    var src_h = Int(src_h_i)
    var src_w = Int(src_w_i)
    var src_plane = src_h * src_w
    var src_base = Int(src_i) + sf * 3 * src_plane
    var m0 = _unpack_f32_lo(m01_i)
    var m1 = _unpack_f32_hi(m01_i)
    var m2 = _unpack_f32_lo(m2_s0_i)
    var s0 = _unpack_f32_hi(m2_s0_i)
    var s1 = _unpack_f32_lo(s12_i)
    var s2 = _unpack_f32_hi(s12_i)
    var px = _rgb_transform_pixel(src_base, src_plane, src_w, Int(crop_y_i), Int(crop_x_i), Int(crop_h_i), Int(crop_w_i),
                                  out_h, out_w, oy, ox, m0, m1, m2, s0, s1, s2)
    var dst_off = f * 3 * out_plane + rem
    if Int(dtype_i) == DTYPE_BF16:
        var dp = _U16P(unsafe_from_address=Int(dst_i))
        dp[dst_off] = _f32_to_bf16_bits(px[0])
        dp[dst_off + out_plane] = _f32_to_bf16_bits(px[1])
        dp[dst_off + 2 * out_plane] = _f32_to_bf16_bits(px[2])
    else:
        var dp = _F32P(unsafe_from_address=Int(dst_i))
        dp[dst_off] = px[0]
        dp[dst_off + out_plane] = px[1]
        dp[dst_off + 2 * out_plane] = px[2]


def rgb_transform_cpu(src: Int, idx_map: Int, dst: Int, n_out: Int,
                      src_h: Int, src_w: Int, crop_y: Int, crop_x: Int, crop_h: Int, crop_w: Int,
                      out_h: Int, out_w: Int, dtype: Int,
                      m0: Float32, m1: Float32, m2: Float32,
                      s0: Float32, s1: Float32, s2: Float32):
    """`rgb_transform_kernel` on the CPU (host addresses), reusing an already-transformed output slot when `idx_map` repeats."""
    var src_plane = src_h * src_w
    var out_plane = out_h * out_w
    var elem_bytes = 2 if dtype == DTYPE_BF16 else 4
    var frame_bytes = 3 * out_plane * elem_bytes
    var first_slot = Dict[Int, Int]()
    for f in range(n_out):
        var sf = Int(_I32P(unsafe_from_address=idx_map)[f]) if idx_map != 0 else f
        if idx_map != 0:
            var prev = first_slot.get(sf, -1)
            if prev >= 0:
                var d_ptr = _BP(unsafe_from_address=dst + f * frame_bytes)
                var s_ptr = _BP(unsafe_from_address=dst + prev * frame_bytes)
                for b in range(frame_bytes):
                    d_ptr[b] = s_ptr[b]
                continue
            first_slot[sf] = f
        var src_base = src + sf * 3 * src_plane
        var f_off = f * 3 * out_plane
        for oy in range(out_h):
            var row_off = f_off + oy * out_w
            for ox in range(out_w):
                var px = _rgb_transform_pixel(src_base, src_plane, src_w, crop_y, crop_x, crop_h, crop_w,
                                              out_h, out_w, oy, ox, m0, m1, m2, s0, s1, s2)
                var pos = row_off + ox
                if dtype == DTYPE_BF16:
                    var dp = _U16P(unsafe_from_address=dst)
                    dp[pos] = _f32_to_bf16_bits(px[0])
                    dp[pos + out_plane] = _f32_to_bf16_bits(px[1])
                    dp[pos + 2 * out_plane] = _f32_to_bf16_bits(px[2])
                else:
                    var dp = _F32P(unsafe_from_address=dst)
                    dp[pos] = px[0]
                    dp[pos + out_plane] = px[1]
                    dp[pos + 2 * out_plane] = px[2]

