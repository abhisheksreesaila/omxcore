"""The colour an AV1 stream states (F-240): its sequence header's matrix and range, read by the engine.

NVDEC reports them with each sequence (CUVIDEOFORMAT's video signal description); a decoder plugin hands over YUV planes only, so
the engine reads the same two facts itself from the sequence header OBU (in the av1C box's configOBUs, else in the first keyframe
sample) and converts the plugin's pictures with the formula NVDEC's go through: BT.709 when matrix_coefficients is 1, full range when
color_range is 1 (AV1 spec 5.5, sequence_header_obu and color_config). Every read is bounds-checked: a short or malformed header
raises (OMX_E_FORMAT), and bytes holding no sequence header give the defaults (BT.601, limited range: what NVDEC reads for an
unspecified stream).
"""
from ..errors import fail, OMX_E_FORMAT
from .mp4 import Mp4Video, CODEC_AV1


struct _Bits:
    var p: Int          # address of the first byte
    var n: Int          # bytes
    var pos: Int        # bit position

    def __init__(out self, p: Int, n: Int):
        self.p = p
        self.n = n
        self.pos = 0

    def f(mut self, bits: Int) raises -> Int:
        var v = 0
        for _ in range(bits):
            var byte = self.pos >> 3
            if byte >= self.n:
                raise fail(OMX_E_FORMAT, "av1: the sequence header is cut short (corrupt stream)")
            var b = Int(UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=self.p + byte)[])
            v = (v << 1) | ((b >> (7 - (self.pos & 7))) & 1)
            self.pos += 1
        return v

    def uvlc(mut self) raises -> Int:
        var zeros = 0
        while self.f(1) == 0:
            zeros += 1
            if zeros >= 32:
                raise fail(OMX_E_FORMAT, "av1: a malformed number in the sequence header (corrupt stream)")
        return self.f(zeros) + (1 << zeros) - 1


@fieldwise_init
struct Av1Colour(Copyable, Movable):
    var found: Bool         # a sequence header was read
    var bt709: Int          # 1 when matrix_coefficients is BT.709 (1)
    var full: Int           # color_range
    var bit_depth: Int
    var mono: Bool
    var subsampled: Bool    # 4:2:0 (subsampling_x and _y)
    var max_w: Int          # the largest picture the stream holds (max_frame_width_minus_1 + 1; 0 when no header was read)
    var max_h: Int


def av1_colour(addr: Int, n: Int) raises -> Av1Colour:
    """The colour of the first sequence header OBU in the `n` bytes at `addr` (a run of OBUs with size fields, as MP4 holds them)."""
    var i = 0
    while i < n:
        var hdr = Int(UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=addr + i)[])
        var typ = (hdr >> 3) & 15
        var ext = (hdr >> 2) & 1
        var has_size = (hdr >> 1) & 1
        i += 1 + ext
        if i > n:
            break
        var size = n - i
        if has_size != 0:
            size = 0
            var shift = 0
            while True:
                if i >= n or shift > 56:
                    raise fail(OMX_E_FORMAT, "av1: an OBU size runs past the data (corrupt stream)")
                var b = Int(UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=addr + i)[])
                i += 1
                size |= (b & 0x7F) << shift
                shift += 7
                if b & 0x80 == 0:
                    break
        if size > n - i:
            raise fail(OMX_E_FORMAT, "av1: an OBU of " + String(size) + " bytes runs past the data (corrupt stream)")
        if typ == 1:
            return _sequence_header(addr + i, size)
        i += size
    return Av1Colour(False, 0, 0, 8, False, True, 0, 0)


def _sequence_header(p: Int, n: Int) raises -> Av1Colour:
    var r = _Bits(p, n)
    var profile = r.f(3)
    _ = r.f(1)                                  # still_picture
    var reduced = r.f(1)
    if reduced != 0:
        _ = r.f(5)                              # seq_level_idx[0]
    else:
        var timing = r.f(1)
        var decoder_model = 0
        var delay_len = 0
        if timing != 0:
            _ = r.f(32)                         # num_units_in_display_tick
            _ = r.f(32)                         # time_scale
            if r.f(1) != 0:                     # equal_picture_interval
                _ = r.uvlc()
            decoder_model = r.f(1)
            if decoder_model != 0:
                delay_len = r.f(5) + 1
                _ = r.f(32)                     # num_units_in_decoding_tick
                _ = r.f(5)
                _ = r.f(5)
        var initial_delay = r.f(1)
        var ops = r.f(5) + 1
        for _ in range(ops):
            _ = r.f(12)                         # operating_point_idc
            var level = r.f(5)
            if level > 7:
                _ = r.f(1)                      # seq_tier
            if decoder_model != 0:
                if r.f(1) != 0:                 # decoder_model_present_for_this_op
                    _ = r.f(delay_len)
                    _ = r.f(delay_len)
                    _ = r.f(1)
            if initial_delay != 0:
                if r.f(1) != 0:
                    _ = r.f(4)
    var wbits = r.f(4) + 1
    var hbits = r.f(4) + 1
    var max_w = r.f(wbits) + 1
    var max_h = r.f(hbits) + 1
    if reduced == 0:
        if r.f(1) != 0:                         # frame_id_numbers_present_flag
            _ = r.f(4)
            _ = r.f(3)
    _ = r.f(1)                                  # use_128x128_superblock
    _ = r.f(1)                                  # enable_filter_intra
    _ = r.f(1)                                  # enable_intra_edge_filter
    if reduced == 0:
        _ = r.f(1)                              # enable_interintra_compound
        _ = r.f(1)                              # enable_masked_compound
        _ = r.f(1)                              # enable_warped_motion
        _ = r.f(1)                              # enable_dual_filter
        var order_hint = r.f(1)
        if order_hint != 0:
            _ = r.f(1)                          # enable_jnt_comp
            _ = r.f(1)                          # enable_ref_frame_mvs
        var force_sct = 2                       # SELECT_SCREEN_CONTENT_TOOLS
        if r.f(1) == 0:                         # seq_choose_screen_content_tools
            force_sct = r.f(1)
        if force_sct > 0:
            if r.f(1) == 0:                     # seq_choose_integer_mv
                _ = r.f(1)
        if order_hint != 0:
            _ = r.f(3)
    _ = r.f(1)                                  # enable_superres
    _ = r.f(1)                                  # enable_cdef
    _ = r.f(1)                                  # enable_restoration
    # color_config
    var depth = 8
    if r.f(1) != 0:                             # high_bitdepth
        depth = 10
        if profile == 2 and r.f(1) != 0:
            depth = 12
    var mono = False
    if profile != 1:
        mono = r.f(1) != 0
    var cp = 2
    var tc = 2
    var mc = 2
    if r.f(1) != 0:                             # color_description_present_flag
        cp = r.f(8)
        tc = r.f(8)
        mc = r.f(8)
    if mono:
        return Av1Colour(True, 1 if mc == 1 else 0, r.f(1), depth, True, True, max_w, max_h)
    if cp == 1 and tc == 13 and mc == 0:        # sRGB: 4:4:4, full range
        return Av1Colour(True, 0, 1, depth, False, False, max_w, max_h)
    var full = r.f(1)
    var sx = 1
    var sy = 1
    if profile == 0:
        sx = 1
        sy = 1
    elif profile == 1:
        sx = 0
        sy = 0
    else:
        if depth == 12:
            sx = r.f(1)
            if sx != 0:
                sy = r.f(1)
            else:
                sy = 0
        else:
            sx = 1
            sy = 0
    return Av1Colour(True, 1 if mc == 1 else 0, full, depth, False, sx == 1 and sy == 1, max_w, max_h)


def stream_colour(video: Mp4Video, data: Int) raises -> Av1Colour:
    """The colour an AV1 track states: av1C's sequence header, else the first keyframe's (`data`: the mapped file's address; the
    sample's range was checked by open_mp4_video). Not found for another codec. NVDEC and every decoder plugin convert with it,
    so their frames are the same bytes (NVDEC's own report missed a full-range stream's color_range: F-240 review)."""
    var col = Av1Colour(False, 0, 0, 8, False, True, 0, 0)
    if video.codec != CODEC_AV1:
        return col^
    if len(video.config) > 0:
        col = av1_colour(Int(video.config.unsafe_ptr()), len(video.config))
    if not col.found:
        var k = video.key_before(0)
        col = av1_colour(data + video.offset[k], video.size[k])
    return col^
