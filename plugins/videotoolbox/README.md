# videotoolbox: the Mac's own video decoder

An omxcore decoder plugin (`omx_decoder`, include/omxcore_robot.h; docs/design/robot-api.md 4.4) over Apple's VideoToolbox. A Mac has
no NVDEC, so this is how `ds.decode(...)`, the loader and `mx robot decode` read LeRobot video there without decoding on the CPU.

- codecs `av01`, `avc1` / `avc3` (H.264), `hvc1` / `hev1` (HEVC), as far as the machine decodes them: AV1 needs an M3 or newer
- codec-level, as the contract says: packets in, 8-bit NV12 pictures out in host memory. The engine reads the MP4, plans the seeks,
  batches, checks budgets and converts YUV to RGB on the GPU
- the codecs fix every pixel, and the engine has one conversion, so the frames are NVDEC's: 96 SO-100 AV1 frames decoded on an M4
  and on an RTX 3090 differ in 0 of 88,473,600 bytes. H.264 and HEVC are checked against the standard's formula
  (tests/test_videotoolbox.py, macOS only)
- leading pictures of an open group whose reference lies before the seek point are dropped (HEVC); they were never asked for

## Build

    bash plugins/videotoolbox/build.sh          # -> plugins/videotoolbox/build/libomx_videotoolbox.dylib

Needs Apple's command line tools (`xcode-select --install`), nothing else.

## Use

A source checkout finds it in `plugins/*/build/`; elsewhere put the library in a folder of `OMXCORE_PLUGIN_PATH`, or call
`omx_plugin_load(path)`. Then:

    ds.decode(3, [0.0, 0.5])                             # decoder="auto" picks it
    ds.decode(3, [0.0, 0.5], decoder="videotoolbox")     # by name

`ds.decode` gives host frames on a Mac: PyTorch and others cannot read omxcore's Metal memory.

## Speed (M4)

docs/bench/robotics/decode-mac.md, against PyAV (FFmpeg on the CPU). Up to 8 sessions decode at once, on different files or parts of one, and
a closed session is taken over by the next file. Frames for the host are converted on the CPU by the threads that decode: on an M4 that is
faster than leaving them on the GPU.
