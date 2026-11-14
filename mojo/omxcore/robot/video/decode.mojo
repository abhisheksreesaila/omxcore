"""The decode verb: the frame played at each time of a video file, decoded on the GPU (F-226; moved from video.mojo in F-233)."""
from max.gpu.host import DeviceContext, DeviceBuffer
from ...gpu import gpu_budget
from .nvdec import VideoDecoder

def decode_frames(path: String, times: List[Float64], ctx: DeviceContext) raises -> DeviceBuffer[DType.uint8]:
    """The frame played at each time (seconds in the file) of the video at `path`, decoded on the GPU of `ctx`:
    uint8 (N, 3, H, W) in device memory, in the order asked (`frames_within` the engine's GPU budget)."""
    var dec = VideoDecoder(path, ctx)
    return dec.frames_within(times, gpu_budget(ctx))
