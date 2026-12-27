"""The decode verb: the frame played at each time of a video file (F-226; moved from video.mojo in F-233; any decoder, F-240)."""
from max.gpu.host import DeviceContext, DeviceBuffer
from .decoder import FrameDecoder, memory_budget

def decode_frames(path: String, times: List[Float64], ctx: DeviceContext[], decoder: String = "auto") raises -> DeviceBuffer[DType.uint8]:
    """The frame played at each time (seconds in the file) of the video at `path`, decoded by `decoder` ("auto": NVDEC on a GPU,
    else the best registered plugin; robot/video/decoder.mojo): uint8 (N, 3, H, W) on `ctx`, in the order asked, within the
    engine's memory budget."""
    var dec = FrameDecoder(path, ctx, decoder)
    return dec.frames_within(times, memory_budget(ctx))
