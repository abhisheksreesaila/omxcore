"""The colour a video track states (F-240, F-253): the matrix and range its pictures are converted to RGB with, read by the engine
from the stream's own header: AV1's sequence header (av1.mojo), H.264's and HEVC's sequence parameter set (h26x.mojo).

NVDEC and every decoder plugin convert with it, so their frames come from the same formula: BT.709 when matrix_coefficients is 1,
full range when the stream says so, else BT.601 limited range (what NVDEC reads for a stream that states nothing). Every read is
bounds-checked: a short or malformed header raises (OMX_E_FORMAT)."""
from .mp4 import Mp4Video, CODEC_AV1, CODEC_AVC3, CODEC_HEV1, is_h264, is_hevc
from .bits import StreamColour, no_colour
from .av1 import av1_colour
from .h26x import annexb_colour, sample_colour


def stream_colour(video: Mp4Video, data: Int) raises -> StreamColour:
    """The colour the track states: in its setup bytes, else in its first keyframe (`data`: the mapped file's address; the sample's
    range was checked by open_mp4_video). NVDEC's own report missed a full-range AV1 stream's color_range (F-240 review)."""
    var k = video.key_before(0)
    if video.codec == CODEC_AV1:
        if len(video.config) > 0:
            var col = av1_colour(Int(video.config.unsafe_ptr()), len(video.config))
            if col.found:
                return col^
        return av1_colour(data + video.offset[k], video.size[k])
    if is_h264(video.codec) or is_hevc(video.codec):
        var hevc = is_hevc(video.codec)
        if video.codec == CODEC_AVC3 or video.codec == CODEC_HEV1:      # sets may come in band: the decoder goes by those
            var col = sample_colour(data + video.offset[k], video.size[k], video.nal_length_size, hevc)
            if col.found:
                return col^
        return annexb_colour(video.annexb_config, hevc)
    return no_colour()
