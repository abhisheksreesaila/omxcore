# dav1d: an AV1 decoder plugin for the CPU

An omxcore decoder plugin (`omx_decoder`, include/omxcore_robot.h; docs/design/robot-api.md 4.4) over
[libdav1d](https://code.videolan.org/videolan/dav1d), VideoLAN's AV1 decoder. It lets a machine without an NVIDIA GPU decode
LeRobot video: `ds.decode(...)`, `omx_dataset_frames`, `mx robot decode` all work with `CUDA_VISIBLE_DEVICES=""`.

- codec `av01`; capabilities `HOST_OUTPUT | THREAD_SAFE` (one dav1d context a session, min(cores, 8) threads by default)
- prints nothing: libdav1d's logger (stderr by default: "Unknown OBU type 12") is turned off; a corrupt stream is the failing
  call's status and message
- codec-level, as the contract says: the engine reads the MP4, plans the seeks, batches, checks budgets and converts YUV to RGB;
  this plugin only turns packets into 8-bit I420 pictures (~250 lines of C)
- its frames equal NVDEC's byte for byte (AV1 decoding is bit-exact and both go through the engine's one conversion:
  tests/test_robot_frames_native.py::test_dav1d_frames_equal_nvdec)

## Build

    bash plugins/dav1d/build.sh          # -> plugins/dav1d/build/libomx_dav1d.so

Needs a C compiler and libdav1d's headers (`dav1d/dav1d.h`: the system's `dav1d` package; or `DAV1D_CFLAGS="-I<dir>"`). The
library itself is not linked: it is opened at run time by the soname of the headers' API (`libdav1d.so.7` for API 7) with
`RTLD_LOCAL`, so another libdav1d in the process (PyAV's) cannot capture its calls; `OMX_DAV1D_LIB=<path>` picks a file.

## Use

A source checkout finds it in `plugins/*/build/`; elsewhere put the library in a folder of `OMXCORE_PLUGIN_PATH`, or call
`omx_plugin_load(path)`. Then:

    ds.decode(3, [0.0, 0.5])                       # decoder="auto": NVDEC when there is one, else dav1d
    ds.decode(3, [0.0, 0.5], decoder="dav1d")      # by name (on a GPU machine: decoded on the CPU, converted on the GPU)
    mx robot decode lerobot/svla_so100_pickplace --episode 3 --times 0,0.5 --decoder dav1d --device cpu --out f.npy
    omx_dataset_set_decoder(d, "dav1d");           /* C */

`OMX_DAV1D_THREADS=N` sets dav1d's threads a session (0: every core; default min(cores, 8)). A dataset keeps up to 16
decoders open and the plugin takes no lock, so "every core a session" would put 16 x cores threads on the machine.

If libdav1d cannot be loaded, the plugin is still listed; `decoder="dav1d"` then fails at open with what is missing, and
`decoder="auto"` skips it for the next decoder of the codec.

## Speed (RTX 3090 machine, 2026-11-14; tests/test_robot_frames_native.py::test_gpu_frames_rate's workload)

A frame every 0.5 s of 10 episodes of one file, best of 3 rounds, frames/s:

| | NVDEC | dav1d, GPU converts | dav1d, no GPU (`CUDA_VISIBLE_DEVICES=""`) | PyAV (FFmpeg + libdav1d, rgb24) |
|---|---|---|---|---|
| SO-100, 640x480, 260 frames | ~2,200 | ~350 | ~255 | ~58 |
| LIBERO, 256x256, 547 frames | ~6,300 | ~1,250 | ~1,030 | ~187 |

Without a GPU the YUV -> RGB conversion runs on one core after dav1d's threads; parallelising it is the next step if the CPU
path matters.
