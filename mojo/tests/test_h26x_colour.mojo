# F-253: the colour an H.264 / HEVC parameter set states. The sets are those of files written by x264, x265 and NVENC, and two built by
# hand for the parts encoders leave out (scaling lists, order type 1, sub-layers, pcm, predicted reference sets, long-term references);
# what each states was read from ffmpeg 8's `trace_headers`, which also accepts the two hand-built ones.
from omxcore.robot.video.h26x import annexb_colour, sample_colour
from omxcore.robot.video.bits import StreamColour


def expect(cond: Bool, what: String) raises:
    if not cond:
        raise Error("FAILED: " + what)


def nal(hex: String) raises -> List[UInt8]:
    var out = List[UInt8]()
    for i in range(0, hex.byte_length(), 2):
        out.append(UInt8(atol(String(hex[byte=i:i + 2]), 16)))
    return out^


def annexb(xs: List[UInt8], n: Int) -> List[UInt8]:
    """A VPS-like unit, then the first `n` bytes of `xs`, then an empty picture set."""
    var out: List[UInt8] = [0, 0, 0, 1, 0x40, 1, 9, 0, 0, 0, 1]
    for i in range(n):
        out.append(xs[i])
    for b in [0, 0, 1, 0x44, 1, 0xC0]:
        out.append(UInt8(b))
    return out^


def check(name: String, hex: String, bt709: Int, full: Int) raises:
    var hevc = name.startswith("hevc")
    var x = nal(hex)
    var col = annexb_colour(annexb(x, len(x)), hevc)
    expect(col.found and col.bt709 == bt709 and col.full == full, name + ": got matrix " + String(col.bt709) + " full " + String(col.full))
    expect(col.bit_depth == 8 and col.subsampled and not col.mono, name + ": 8-bit 4:2:0")
    # the same set in band, after another unit, with 4, 2 and 1 bytes of length
    for ln in [4, 2, 1]:
        if ln == 1 and len(x) > 255:
            continue
        var s = List[UInt8]()
        for _ in range(ln - 1):
            s.append(0)
        for b in [2, 0x4E, 1]:
            s.append(UInt8(b))
        for k in range(ln):
            s.append(UInt8((len(x) >> (8 * (ln - 1 - k))) & 255))
        s.extend(x.copy())
        var c2 = sample_colour(Int(s.unsafe_ptr()), len(s), ln, hevc)
        _ = len(s)
        expect(c2.found and c2.bt709 == bt709 and c2.full == full, name + " in band")
    # cut anywhere, or with any one bit turned: an answer or an error, never a read past the end (the list is exactly that long)
    for n in range(len(x)):
        try:
            _ = annexb_colour(annexb(x, n), hevc)
        except e:
            expect("OMX_E_FORMAT" in String(e) and "corrupt" in String(e), name + ": " + String(e))
    for bit in range(8 * len(x)):
        var y = x.copy()
        y[bit >> 3] ^= UInt8(1 << (bit & 7))
        try:
            _ = annexb_colour(annexb(y, len(y)), hevc)
        except e:
            expect("OMX_E_FORMAT" in String(e) and "corrupt" in String(e), name + ": " + String(e))


def main() raises:
    check("h264_plain", "6764000cacd942c579e7c044000003000400000300f03c50a658", 0, 0)
    check("h264_709", "6764000cacd942c579e7c05a808080a0000003002000000781e28532c0", 1, 0)
    check("h264_full", "6764000cacd942c579e7c05b20000003002000000781e28532c0", 0, 1)
    check("h264_709_full_cqm", "6764000cacd942c579e7c3adc0808050000003001000000303c0f1429960", 1, 1)
    check("h264_base", "6742c00cd902c579e7ffc02140191a810100a0000003002000000781e28549", 1, 0)
    check("h264_interlaced", "67640015acd942caf3c980b702020640000003004000000f07c50a6580", 0, 1)
    check("h264_nvenc", "67640015ac2ca50b15e79f016e040402800001f400007530700000186a00000f4241779447c7096580", 1, 1)
    check("h264_rare", "67640028adb4d34d34d34d422169a69a69a69a69a69a69a69a69a69a69a69a69a69a69a69a50e000088b8088a00960a165765affc0000003002dc080804080", 1, 1)
    check("hevc_plain", "42010101600000030090000003000003003ca015202677796566924caf016808000003000800000300f040", 0, 0)
    check("hevc_709", "42010101600000030090000003000003003ca015202677796566924caf016a02020208000003000800000300f040", 1, 0)
    check("hevc_full", "42010101600000030090000003000003003ca015202677796566924e5780b6040000030004000003007820", 0, 1)
    check("hevc_nvenc", "42010101600000030090000003000003005aa018202871f3e599d29084646fd43016e040402080000003008000000f3002ef288000493e00001e848080", 1, 1)
    check("hevc_rare", "42010501600000030090000003000003005ad00001600000030090000003000003001e3ca015202677796572b95e4912ed34d34d34d34569a69a69a69a2b4d34d34d34d15a69a69a69a69a69a69a69a69a69a69a69a69a69a69a69a68ad34d34d34d34d34d34d34d34d34d34d34d34d34d34d34d34569a69a69a69a69a69a69a69a69a69a69a69a69a69a69a69a28a69a69a69a69a69a69a69a69a69a69a69a69a69a69a69a69a28a69a69a69a69a69a69a69a69a69a69a69a69a69a69a69a69a28a69a69a69a69a69a69a69a69a69a69a69a69a69a69a69a69a28a69a69a69a69a69a69a69a69a69a69a69a69a69a69a69a69a2eef8ad6abaccee5ec4606fff0000030000b70202010080", 1, 1)
    expect(not annexb_colour(List[UInt8](), False).found and not annexb_colour([0, 0, 1, 0x68, 0xEE], False).found, "no parameter set")
    var cut: List[UInt8] = [0, 0, 0, 200, 0x67, 1, 2, 3]
    var refused = False
    try:
        _ = sample_colour(Int(cut.unsafe_ptr()), len(cut), 4, False)
    except:
        refused = True
    _ = len(cut)
    expect(refused, "a unit past its sample")
    print("ok")
