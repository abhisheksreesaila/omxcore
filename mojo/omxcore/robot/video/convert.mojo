"""YUV 4:2:0 (NV12) to planar RGB on the GPU: one formula per pixel, one thread a pixel (F-226; moved from video.mojo in F-233).

BT.601 limited range unless the stream says BT.709 or full range, as FFmpeg's swscale reads "unspecified" for SD video."""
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
