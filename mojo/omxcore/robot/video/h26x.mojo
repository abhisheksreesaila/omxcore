"""The colour an H.264 or HEVC stream states (F-253): its first sequence parameter set, read up to video_signal_type in the VUI.

ITU-T H.264 7.3.2.1.1 (seq_parameter_set_data) and E.1.1; ITU-T H.265 7.3.2.2 (seq_parameter_set_rbsp), 7.3.3, 7.3.4, 7.3.7 and
E.2.1. Everything before the VUI has to be walked, as each field's length depends on the ones before it. Counts are checked against
the standards' limits and every read against the end of the set, so a hostile one raises (OMX_E_FORMAT) after a bounded walk."""
from ..errors import fail, OMX_E_FORMAT
from .bits import Bits, StreamColour, no_colour

comptime _BYTES = UnsafePointer[UInt8, MutAnyOrigin]


def annexb_colour(nals: List[UInt8], hevc: Bool) raises -> StreamColour:
    """The first parameter set's colour in a run of NAL units that each follow a 00 00 01 start code."""
    var n = len(nals)
    var i = 0
    while i + 3 <= n:
        if nals[i] != 0 or nals[i + 1] != 0 or nals[i + 2] != 1:
            i += 1
            continue
        var start = i + 3
        var end = start
        while end < n and not (end + 3 <= n and nals[end] == 0 and nals[end + 1] == 0 and nals[end + 2] == 1):
            end += 1
        if _is_sps(Int(nals.unsafe_ptr()) + start, end - start, hevc):
            var col = _sps_colour(Int(nals.unsafe_ptr()) + start, end - start, hevc)
            _ = len(nals)
            return col^
        i = end
    return no_colour()


def sample_colour(addr: Int, size: Int, nal_length_size: Int, hevc: Bool) raises -> StreamColour:
    """The same in one MP4 sample: NAL units that each follow their length in `nal_length_size` bytes."""
    var i = 0
    while nal_length_size > 0 and size - i > nal_length_size:
        var n = 0
        for _ in range(nal_length_size):
            n = (n << 8) | Int(_BYTES(unsafe_from_address=addr + i)[])
            i += 1
        if n > size - i:
            raise fail(OMX_E_FORMAT, "mp4: a NAL unit of " + String(n) + " bytes runs past its sample (corrupt file)")
        if _is_sps(addr + i, n, hevc):
            return _sps_colour(addr + i, n, hevc)
        i += n
    return no_colour()


def _is_sps(addr: Int, n: Int, hevc: Bool) -> Bool:
    if n < 3:
        return False
    var b = Int(_BYTES(unsafe_from_address=addr)[])
    if not hevc:
        return b & 31 == 7
    var layer = (b & 1) << 5 | Int(_BYTES(unsafe_from_address=addr + 1)[]) >> 3
    return (b >> 1) & 63 == 33 and layer == 0


def _sps_colour(addr: Int, n: Int, hevc: Bool) raises -> StreamColour:
    """`n` bytes of one parameter set, its header included. The 03 of each 00 00 03 is dropped first (emulation prevention)."""
    var raw = List[UInt8](capacity=n)
    var zeros = 0
    for i in range(2 if hevc else 1, n):
        var b = _BYTES(unsafe_from_address=addr + i)[]
        if zeros >= 2 and b == 3:
            zeros = 0
            continue
        zeros = zeros + 1 if b == 0 else 0
        raw.append(b)
    var r = Bits(Int(raw.unsafe_ptr()), len(raw), "h265: the sequence parameter set" if hevc else "h264: the sequence parameter set")
    var col = no_colour()
    if hevc:
        _hevc_to_vui(r, col)
    else:
        _h264_to_vui(r, col)
    if r.f(1) != 0:                                      # vui_parameters_present_flag; both standards start the VUI alike
        if r.f(1) != 0 and r.f(8) == 255:                # aspect_ratio_idc: Extended_SAR states two numbers
            _ = r.f(32)
        if r.f(1) != 0:                                  # overscan_info_present_flag
            _ = r.f(1)
        if r.f(1) != 0:                                  # video_signal_type_present_flag
            _ = r.f(3)
            col.full = r.f(1)
            if r.f(1) != 0:                              # colour_description_present_flag: primaries, transfer, matrix
                _ = r.f(16)
                col.bt709 = 1 if r.f(8) == 1 else 0
    col.found = True
    _ = len(raw)
    return col^


def _count(mut r: Bits, most: Int, what: String) raises -> Int:
    var n = r.ue()
    if n > most:
        raise fail(OMX_E_FORMAT, r.what + " has " + String(n) + " " + what + ", at most " + String(most) + " are allowed (corrupt stream)")
    return n


def _h264_to_vui(mut r: Bits, mut col: StreamColour) raises:
    var profile = r.f(8)
    _ = r.f(16)                                          # constraint flags, level
    _ = r.ue()                                           # seq_parameter_set_id
    if profile in [100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135]:
        var chroma = r.ue()
        col.mono = chroma == 0
        col.subsampled = chroma == 1
        if chroma == 3:
            _ = r.f(1)
        col.bit_depth = 8 + r.ue()
        col.bit_depth = max(col.bit_depth, 8 + r.ue())
        _ = r.f(1)
        if r.f(1) != 0:                                  # seq_scaling_matrix_present_flag
            for i in range(8 if chroma != 3 else 12):
                if r.f(1) != 0:
                    var last = 8
                    var next = 8
                    for _ in range(16 if i < 6 else 64):
                        if next != 0:
                            next = (last + r.se()) & 255
                        last = next if next != 0 else last
    _ = r.ue()                                           # log2_max_frame_num_minus4
    var poc = r.ue()
    if poc == 0:
        _ = r.ue()
    elif poc == 1:
        _ = r.f(1)
        _ = r.se()
        _ = r.se()
        for _ in range(_count(r, 255, "reference frames in its order cycle")):
            _ = r.se()
    _ = r.ue()                                           # max_num_ref_frames
    _ = r.f(1)
    _ = r.ue()                                           # width and height in macroblocks
    _ = r.ue()
    if r.f(1) == 0:                                      # frame_mbs_only_flag
        _ = r.f(1)
    _ = r.f(1)
    if r.f(1) != 0:                                      # frame_cropping_flag
        for _ in range(4):
            _ = r.ue()


def _hevc_to_vui(mut r: Bits, mut col: StreamColour) raises:
    _ = r.f(4)                                           # sps_video_parameter_set_id
    var layers = r.f(3)                                  # sps_max_sub_layers_minus1
    _ = r.f(1)
    _skip(r, 96)                                         # profile_tier_level: the general profile and level
    var has = List[Int]()
    for _ in range(layers):
        has.append(r.f(2))
    if layers > 0:
        _skip(r, 2 * (8 - layers))
    for i in range(layers):
        _skip(r, (88 if has[i] & 2 else 0) + (8 if has[i] & 1 else 0))
    _ = r.ue()                                           # sps_seq_parameter_set_id
    var chroma = r.ue()
    col.mono = chroma == 0
    col.subsampled = chroma == 1
    if chroma == 3:
        _ = r.f(1)
    _ = r.ue()                                           # width, height
    _ = r.ue()
    if r.f(1) != 0:                                      # conformance_window_flag
        for _ in range(4):
            _ = r.ue()
    col.bit_depth = 8 + r.ue()
    col.bit_depth = max(col.bit_depth, 8 + r.ue())
    var poc_bits = _count(r, 12, "for log2_max_pic_order_cnt_lsb_minus4") + 4
    for _ in range(layers + 1 if r.f(1) != 0 else 1):    # sps_sub_layer_ordering_info_present_flag
        for _ in range(3):
            _ = r.ue()
    for _ in range(6):                                   # block sizes and transform depths
        _ = r.ue()
    if r.f(1) != 0 and r.f(1) != 0:                      # scaling_list_enabled_flag, sps_scaling_list_data_present_flag
        for size in range(4):
            for _ in range(2 if size == 3 else 6):
                if r.f(1) == 0:
                    _ = r.ue()
                else:
                    for _ in range(min(64, 1 << (4 + 2 * size)) + (1 if size > 1 else 0)):
                        _ = r.se()
    _ = r.f(2)                                           # amp, sample adaptive offset
    if r.f(1) != 0:                                      # pcm_enabled_flag
        _ = r.f(8)
        _ = r.ue()
        _ = r.ue()
        _ = r.f(1)
    var before = List[Int]()                             # the set before's pictures and after's: distances, nearest first
    var after = List[Int]()
    for i in range(_count(r, 64, "short-term reference sets")):
        _reference_set(r, i, before, after)
    if r.f(1) != 0:                                      # long_term_ref_pics_present_flag
        for _ in range(_count(r, 32, "long-term reference pictures")):
            _ = r.f(poc_bits + 1)
    _ = r.f(2)                                           # temporal motion vectors, strong intra smoothing


def _skip(mut r: Bits, bits: Int) raises:
    for _ in range(bits):
        _ = r.f(1)


def _reference_set(mut r: Bits, idx: Int, mut before: List[Int], mut after: List[Int]) raises:
    """st_ref_pic_set(idx) (7.3.7). A set predicted from the one before has a flag or two for each of that one's pictures, so the
    pictures are kept: in `before` / `after`, which hold the set before's on entry and this one's on return (7.4.8, 7-61 and 7-62)."""
    var neg = List[Int]()
    var pos = List[Int]()
    if idx > 0 and r.f(1) != 0:                          # inter_ref_pic_set_prediction_flag
        var sign = r.f(1)
        var delta = r.ue() + 1
        if sign != 0:
            delta = -delta
        var nb = len(before)
        var n = nb + len(after)
        var use = List[Bool](capacity=n + 1)
        for _ in range(n + 1):
            use.append(r.f(1) != 0 or r.f(1) != 0)       # used_by_curr_pic_flag, else use_delta_flag
        for k in range(len(after)):
            var j = len(after) - 1 - k
            if after[j] + delta < 0 and use[nb + j]:
                neg.append(after[j] + delta)
        if delta < 0 and use[n]:
            neg.append(delta)
        for j in range(nb):
            if before[j] + delta < 0 and use[j]:
                neg.append(before[j] + delta)
        for k in range(nb):
            var j = nb - 1 - k
            if before[j] + delta > 0 and use[j]:
                pos.append(before[j] + delta)
        if delta > 0 and use[n]:
            pos.append(delta)
        for j in range(len(after)):
            if after[j] + delta > 0 and use[nb + j]:
                pos.append(after[j] + delta)
    else:
        var n = _count(r, 16, "earlier pictures in a reference set")
        var m = _count(r, 16, "later pictures in a reference set")
        var d = 0
        for _ in range(n):
            d -= r.ue() + 1
            _ = r.f(1)
            neg.append(d)
        d = 0
        for _ in range(m):
            d += r.ue() + 1
            _ = r.f(1)
            pos.append(d)
    before = neg^
    after = pos^
