"""YUV 4:2:0 to planar RGB: one formula per pixel, the same on the GPU and the CPU (F-226; moved from video.mojo in F-233; F-240).

    nv12_to_rgb_kernel     NVDEC's mapped NV12 pictures, on the GPU (one thread a pixel; unchanged since F-226)
    yuv420_to_rgb_kernel   any 4:2:0 picture whose planes are in device memory (I420: U and V planes, step 1; NV12: one
                           interleaved plane, step 2): a decoder plugin's host pictures once uploaded
    yuv420_to_rgb_cpu      the same picture converted on the CPU, for a process without a GPU

The three spell out one formula (`_rgb`), so a picture gives the same bytes through each (tests/test_robot_decoders.py
compares them). BT.601 limited range unless the stream says BT.709 or full range, as FFmpeg's swscale reads "unspecified" for
SD video."""
from max.gpu import thread_idx, block_idx

comptime _BLOCK = 256

# ---- the conversion kernel ------------------------------------------------------------------------------------------

comptime _BP = Pointer[UInt8, MutUntrackedOrigin]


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
def _rgb(yy: Float32, u: Float32, v: Float32, bt709: Bool, full: Bool) -> Tuple[UInt8, UInt8, UInt8]:
    """One pixel: luma and centred chroma (u - 128, v - 128) to RGB, truncated (as `nv12_to_rgb_kernel` writes it)."""
    var r: Float32
    var g: Float32
    var b: Float32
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
    return (UInt8(min(max(r, 0.0), 255.0)), UInt8(min(max(g, 0.0), 255.0)), UInt8(min(max(b, 0.0), 255.0)))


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
    var px = _rgb(yy, u, v, bt709_i != 0, full_i != 0)
    var plane = w * h
    var dst = Int(dst_i)
    _BP(unsafe_from_address=dst + i)[] = px[0]
    _BP(unsafe_from_address=dst + plane + i)[] = px[1]
    _BP(unsafe_from_address=dst + 2 * plane + i)[] = px[2]


def yuv420_to_rgb_cpu(y_addr: Int, y_pitch: Int, u_addr: Int, v_addr: Int, c_pitch: Int, c_step: Int, dst: Int, w: Int, h: Int,
                      bt709: Bool, full: Bool):
    """`yuv420_to_rgb_kernel` on the CPU, row by row (host addresses)."""
    var plane = w * h
    for y in range(h):
        var yrow = y_addr + y * y_pitch
        var crow = (y >> 1) * c_pitch
        var o = dst + y * w
        for x in range(w):
            var yy = Float32(_BP(unsafe_from_address=yrow + x)[])
            var c = crow + (x >> 1) * c_step
            var u = Float32(_BP(unsafe_from_address=u_addr + c)[]) - 128.0
            var v = Float32(_BP(unsafe_from_address=v_addr + c)[]) - 128.0
            var px = _rgb(yy, u, v, bt709, full)
            _BP(unsafe_from_address=o + x)[] = px[0]
            _BP(unsafe_from_address=o + plane + x)[] = px[1]
            _BP(unsafe_from_address=o + 2 * plane + x)[] = px[2]
