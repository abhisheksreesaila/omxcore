# F-226: the GPU video decoder from the command line (tests/test_robot_frames_native.py runs it; also the benchmark).
#   video_probe index  <file.mp4>                              -> "codec w h timescale samples keyframes config_bytes", then "offset size pts key" a sample
#   video_probe frames <file.mp4> <times.txt> <out.raw>        -> frames played at each time (seconds, one a line) as raw uint8 (N, 3, H, W); prints "w h n"
#   video_probe bench  <file.mp4> <times.txt> <rounds>         -> decodes the times `rounds` times on one session; prints frames/s per round
# The decoder: OMX_PROBE_DECODER (default "nvdec"; "dav1d" or another registered decoder plugin, "auto"), through the engine's one
# decode path (robot/video/decoder.mojo, F-240); "NO_NVDEC" is printed when nvdec is asked for and this machine has none.
from std.sys import argv
from std.os import getenv
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from omxcore.robot.video.mp4 import open_mp4_video
from omxcore.robot.video.nvdec import nvdec_available
from omxcore.robot.video.decoder import FrameDecoder, engine_context, memory_budget


def _times(path: String) raises -> List[Float64]:
    var out = List[Float64]()
    with open(path, "r") as f:
        for line in f.read().split("\n"):
            var s = String(line.strip())
            if s.byte_length() > 0:
                out.append(Float64(s))
    return out^


def main() raises:
    var args = argv()
    if len(args) < 3:
        raise Error("usage: video_probe index|frames|bench <file.mp4> ...")
    var cmd = String(args[1])
    var path = String(args[2])
    if cmd == "index":
        var v = open_mp4_video(path)
        print(v.codec, v.width, v.height, v.timescale, v.samples(), v.keyframes(), len(v.config))
        for i in range(v.samples()):
            print(v.offset[i], v.size[i], v.pts[i], 1 if v.key[i] else 0)
        return
    var choice = getenv("OMX_PROBE_DECODER", "nvdec")
    if choice == "nvdec" and not nvdec_available():
        print("NO_NVDEC")
        return
    var times = _times(String(args[3]))
    var ctx = engine_context()
    var dec = FrameDecoder(path, ctx, choice)
    if cmd == "frames":
        var buf = dec.frames_within(times, memory_budget(ctx))     # a file stating another size: asks again at the real one
        var n = len(times)
        var bytes = n * 3 * dec.height() * dec.width()
        var host = List[UInt8](length=bytes, fill=0)
        ctx.enqueue_copy(dst_ptr=host.unsafe_ptr(), src_buf=buf)
        ctx.synchronize()
        with open(String(args[4]), "w") as f:
            f.write_bytes(Span(host))
        print(dec.width(), dec.height(), n, dec.seeks(), dec.fed(), dec.name)
        return
    if cmd == "bench":
        var rounds = Int(String(args[4]))
        for r in range(rounds):
            var seeks0 = dec.seeks()
            var fed0 = dec.fed()
            var t0 = perf_counter_ns()
            var buf = dec.frames(times)
            ctx.synchronize()
            var dt = Float64(perf_counter_ns() - t0) / 1e9
            print("round", r, "frames", len(times), "seconds", dt, "frames/s", Float64(len(times)) / dt,
                  "seeks", dec.seeks() - seeks0, "samples_fed", dec.fed() - fed0, "decoder", dec.name)
            _ = buf^
        return
    raise Error("unknown command " + cmd)
