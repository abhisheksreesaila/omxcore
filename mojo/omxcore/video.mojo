"""Video decoded on the GPU by NVIDIA's hardware decoder (NVDEC), from Mojo (F-226; ADR 0001: the engine owns video).

    var dec = VideoDecoder(path, ctx)                 # one decoder session per file, on the engine's DeviceContext
    var buf = dec.frames(times)                       # uint8 (N, 3, H, W) in device memory: the frame played at each time
    var buf = decode_frames(path, times, ctx)         # the same, once

No Python, ffmpeg or torch: `mp4.mojo` reads the sample table and each sample's bytes come straight from the mapped
file; `libnvcuvid` (NVIDIA's driver library, opened with dlopen) parses the AV1 stream and decodes it on the GPU; a
kernel here turns each NV12 picture into planar RGB in the output buffer.

How it fits the engine:
- The CUDA context is the engine's own: MAX's `DeviceContext` runs on the device's primary context (probed:
  `cuCtxGetCurrent` inside `ctx.push_context()` equals `cuDevicePrimaryCtxRetain`), so the decoder is created on it
  and the mapped pictures are device addresses the engine's kernels read directly. The conversion kernel is enqueued on
  `ctx`, and the frames land in a `DeviceBuffer` of `ctx`.
- Seeking is GOP-aware: each requested time names the sample played then (`Mp4Video.played_at`); decoding starts at
  the keyframe at or before it, and continues forward without a new seek while the next wanted frame is reachable
  from the samples already fed (times are sorted first; the output keeps the caller's order).
- The parser calls back into Mojo (sequence, decode, display): plain top-level `def`s whose address goes into the
  parser's parameters, with the session's state on the heap (its address is the callbacks' user data). Callbacks
  cannot raise; an error is recorded in the state and raised after `cuvidParseVideoData` returns.
- Colour: BT.601 limited range unless the stream says BT.709 (matrix 1) or full range, as FFmpeg's swscale reads
  "unspecified" for SD video (the frames are compared with PyAV's `to_ndarray(format="rgb24")`).
- Streams: NVDEC's post-processing (the mapped picture) runs on the engine's own stream (`CUVIDPROCPARAMS.output_stream`
  is `ctx`'s CUstream), so the conversion kernel enqueued on `ctx` after it is ordered behind it on any stream kind.
- Safety: the demuxer refuses a sample table that points past the file (`mp4.mojo`), so the parser never reads past the
  mapping; the conversion writes only inside the output buffer (a picture whose size differs from the one the buffer
  was made for is refused: `frames` raises RESIZED_MESSAGE, see there); a failed batch leaves no picture mapped and
  starts the next one on a fresh parser; a failed `VideoDecoder(...)` frees what it made.
- Without NVDEC (no NVIDIA driver, a Mac, a build without GPU code) every entry raises a clear error;
  `nvdec_available()` asks first.

Struct layouts are written here from the public NVDEC API (nvcuvid.h / cuviddec.h, Video Codec SDK 12-13); the byte
offsets were taken with `offsetof` over those headers, and the session checks the parser's own sizes where it can.
"""
from std.ffi import OwnedDLHandle
from std.memory import Pointer
from std.memory.alloc import unsafe_alloc
from std.math import ceildiv
from std.sys import CompilationTarget
from max.gpu import thread_idx, block_idx
from max.gpu.host import DeviceContext, DeviceBuffer
from max.gpu.host._nvidia_cuda import CUDA
from .gpu import HAS_GPU, gpu_budget, human_bytes
from .mp4 import Mp4Video, open_mp4_video, CODEC_AV1
from .mapped import _Mapped, file_seek

comptime NVDEC = HAS_GPU and CompilationTarget.is_linux()
comptime NO_NVDEC_MESSAGE = "video decode on the GPU needs NVIDIA's decoder (NVDEC: libnvcuvid.so.1 from the NVIDIA driver) and a CUDA GPU"
# raised by VideoDecoder.frames when the pictures are another size than the output buffer was made for (a file whose
# sample description states another size): width() / height() now give the decoder's size; ask again
comptime RESIZED_MESSAGE = "video: the decoder's pictures are another size than the sample description states"

# NVDEC enums and flags (cuviddec.h / nvcuvid.h)
comptime _CODEC_AV1: Int32 = 11
comptime _CHROMA_420: Int32 = 1
comptime _SURFACE_NV12: Int32 = 0
comptime _CREATE_PREFER_CUVID: UInt64 = 4
comptime _PKT_ENDOFSTREAM: UInt64 = 0x01
comptime _PKT_TIMESTAMP: UInt64 = 0x02
comptime _PKT_DISCONTINUITY: UInt64 = 0x04
comptime _PKT_ENDOFPICTURE: UInt64 = 0x08

# struct sizes and offsets (x86-64 Linux, `offsetof` over the public headers)
comptime _FMT_CODEC = 0               # CUVIDEOFORMAT
comptime _FMT_BITDEPTH = 13
comptime _FMT_MIN_SURFACES = 15
comptime _FMT_CODED_W = 16
comptime _FMT_CODED_H = 20
comptime _FMT_DISPLAY = 24            # 4 x int: left, top, right, bottom
comptime _FMT_CHROMA = 40
comptime _FMT_SIGNAL = 56             # video_format:3, full_range:1, reserved:4; primaries; transfer; matrix
comptime _CREATE_SIZE = 176           # CUVIDDECODECREATEINFO
comptime _PARSER_SIZE = 136           # CUVIDPARSERPARAMS
comptime _PACKET_SIZE = 32            # CUVIDSOURCEDATAPACKET
comptime _PROC_SIZE = 264             # CUVIDPROCPARAMS
comptime _DISP_INDEX = 0              # CUVIDPARSERDISPINFO
comptime _DISP_TIMESTAMP = 16
comptime _PROC_OUTPUT_STREAM = 56     # CUVIDPROCPARAMS.output_stream (CUstream)
comptime _OUTPUT_SURFACES = 4        # pictures mapped at once: converted together, then one sync and unmap for the lot
comptime _DISPLAY_DELAY = 2

comptime _BLOCK = 256


def nvdec_available() -> Bool:
    """Can this process decode video on the GPU (a GPU build on Linux, an NVIDIA driver with libnvcuvid, a GPU)?"""
    comptime if NVDEC:
        try:
            _ = OwnedDLHandle("libnvcuvid.so.1")
            return DeviceContext.number_of_devices() > 0
        except:
            return False
    else:
        return False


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


# ---- NVDEC entry points, looked up once a session ------------------------------------------------------------------

# Out-parameters are typed pointers, never addresses as Int: the compiler must see the callee write them (an Int
# address hid the write of the mapped picture's address and pitch, and every frame came out wrong).
comptime _IntOut = UnsafePointer[Int, MutAnyOrigin]
comptime _Fn1 = def(Int) thin abi("C") -> Int32
comptime _Fn2 = def(Int, Int) thin abi("C") -> Int32
comptime _FnMake = def(_IntOut, Int) thin abi("C") -> Int32
comptime _FnMap = def(Int, Int32, UnsafePointer[UInt64, MutAnyOrigin], UnsafePointer[UInt32, MutAnyOrigin], Int) thin abi("C") -> Int32
comptime _FnUnmap = def(Int, UInt64) thin abi("C") -> Int32
comptime _FnCtxCur = def(_IntOut) thin abi("C") -> Int32


def _sym[FT: TrivialRegisterPassable](lib: OwnedDLHandle, name: String) raises -> FT:
    """A C function of `lib` as a callable value (`get_function` per call is a dlsym each time)."""
    var opt = lib.get_symbol[FT](name)
    if not opt:
        raise Error(NO_NVDEC_MESSAGE + ": the driver's libnvcuvid has no `" + name + "`")
    var addr: Int = Int(opt.value())
    return UnsafePointer(to=addr).bitcast[FT]()[]   # lifetime: ok (read here, at once)


# ---- the session's state (on the heap: the parser's callbacks reach it by address) ---------------------------------

struct _DecState(Movable):
    var cuvid: OwnedDLHandle
    var ctx: DeviceContext
    var lock: Int                # CUvideoctxlock
    var decoder: Int             # CUvideodecoder, made by the sequence callback
    var coded_w: Int
    var coded_h: Int
    var width: Int               # the display area
    var height: Int
    var surfaces: Int
    var bt709: Int
    var full: Int
    var err: String              # the first failure inside a callback ("" while none)
    var want_pts: List[Int]      # the frames this batch wants, sorted by pts
    var want_slot: List[Int]     # and the output slot each goes to
    var filled: List[Bool]       # per slot
    var out: Int                 # the output buffer's device address
    var out_len: Int             # its length in bytes: no slot is written past it
    var frame_w: Int             # the width and height each slot of the output buffer was sized for
    var frame_h: Int
    var resized: Bool            # the last frames() call met pictures of another size (it raised RESIZED_MESSAGE)
    var decoded: Int             # pictures decoded (all of them, wanted or not)
    var shown: Int               # pictures displayed
    var proc: Int                # a CUVIDPROCPARAMS block, reused (output_stream: ctx's stream)
    var pkt: Int                 # a CUVIDSOURCEDATAPACKET block, reused
    var mapped: List[UInt64]     # pictures mapped whose conversion may still be running
    var create_decoder: _FnMake
    var decode_picture: _Fn2
    var map_frame: _FnMap
    var unmap_frame: _FnUnmap
    var parse: _Fn2
    var destroy_parser: _Fn1
    var destroy_decoder: _Fn1
    var create_parser: _FnMake
    var lock_create: _FnMake
    var lock_destroy: _Fn1

    def __init__(out self, var cuvid: OwnedDLHandle, ctx: DeviceContext, stream: Int) raises:
        self.create_decoder = _sym[_FnMake](cuvid, "cuvidCreateDecoder")
        self.decode_picture = _sym[_Fn2](cuvid, "cuvidDecodePicture")
        self.map_frame = _sym[_FnMap](cuvid, "cuvidMapVideoFrame64")
        self.unmap_frame = _sym[_FnUnmap](cuvid, "cuvidUnmapVideoFrame64")
        self.parse = _sym[_Fn2](cuvid, "cuvidParseVideoData")
        self.destroy_parser = _sym[_Fn1](cuvid, "cuvidDestroyVideoParser")
        self.destroy_decoder = _sym[_Fn1](cuvid, "cuvidDestroyDecoder")
        self.create_parser = _sym[_FnMake](cuvid, "cuvidCreateVideoParser")
        self.lock_create = _sym[_FnMake](cuvid, "cuvidCtxLockCreate")
        self.lock_destroy = _sym[_Fn1](cuvid, "cuvidCtxLockDestroy")
        self.cuvid = cuvid^
        self.ctx = ctx
        self.lock = 0
        self.decoder = 0
        self.coded_w = 0
        self.coded_h = 0
        self.width = 0
        self.height = 0
        self.surfaces = 0
        self.bt709 = 0
        self.full = 0
        self.err = String()
        self.want_pts = List[Int]()
        self.want_slot = List[Int]()
        self.filled = List[Bool]()
        self.out = 0
        self.out_len = 0
        self.frame_w = 0
        self.frame_h = 0
        self.resized = False
        self.decoded = 0
        self.shown = 0
        var proc = _zeroed(_PROC_SIZE)
        (proc + _PROC_OUTPUT_STREAM).bitcast[Int]()[] = stream
        self.proc = Int(proc)
        self.pkt = Int(_zeroed(_PACKET_SIZE))
        self.mapped = List[UInt64]()


def _zeroed(n: Int) -> _Bytes:
    var p = _Bytes(unsafe_from_address=Int(unsafe_alloc[UInt8](n)))
    for i in range(n):
        p[i] = 0
    return p


comptime _State = UnsafePointer[_DecState, MutAnyOrigin]
comptime _Bytes = UnsafePointer[UInt8, MutAnyOrigin]


def _fail(st: _State, what: String, rc: Int32) -> Int32:
    if st[].err.byte_length() == 0:
        st[].err = what + " failed (CUresult " + String(rc) + ")"
    return 0


def _on_sequence(user: Int, fmt_addr: Int) -> Int32:
    """CUVIDEOFORMAT arrived: make the decoder (once; a size change in mid-stream is refused). Returns the number of
    decode surfaces the parser should cycle through."""
    var st = _State(unsafe_from_address=user)
    var fmt = _Bytes(unsafe_from_address=fmt_addr)
    var codec = fmt.bitcast[Int32]()[_FMT_CODEC // 4]
    var cw = Int(fmt.bitcast[UInt32]()[_FMT_CODED_W // 4])
    var ch = Int(fmt.bitcast[UInt32]()[_FMT_CODED_H // 4])
    var area = (fmt + _FMT_DISPLAY).bitcast[Int32]()
    var dw = Int(area[2] - area[0])
    var dh = Int(area[3] - area[1])
    if fmt[_FMT_BITDEPTH] != 0 or fmt.bitcast[Int32]()[_FMT_CHROMA // 4] != _CHROMA_420:
        st[].err = "video: only 8-bit 4:2:0 video is supported (bit depth " + String(8 + Int(fmt[_FMT_BITDEPTH])) + ")"
        return 0
    if st[].decoder != 0:
        if cw == st[].coded_w and ch == st[].coded_h:
            return Int32(st[].surfaces)
        st[].err = "video: the picture size changes inside the file (" + String(st[].coded_w) + "x" + String(st[].coded_h) + " to " + String(cw) + "x" + String(ch) + ")"
        return 0
    st[].coded_w = cw
    st[].coded_h = ch
    st[].width = dw
    st[].height = dh
    st[].full = Int((fmt[_FMT_SIGNAL] >> 3) & 1)
    st[].bt709 = 1 if fmt[_FMT_SIGNAL + 3] == 1 else 0
    var nsurf = max(Int(fmt[_FMT_MIN_SURFACES]), 8)
    st[].surfaces = nsurf
    var ci = _zeroed(_CREATE_SIZE)
    var q = ci.bitcast[UInt64]()
    q[0] = UInt64(cw)                     # ulWidth
    q[1] = UInt64(ch)                     # ulHeight
    q[2] = UInt64(nsurf)                  # ulNumDecodeSurfaces
    ci.bitcast[Int32]()[6] = codec        # CodecType
    ci.bitcast[Int32]()[7] = _CHROMA_420  # ChromaFormat
    q[4] = _CREATE_PREFER_CUVID           # ulCreationFlags
    q[5] = 0                              # bitDepthMinus8
    q[7] = UInt64(cw)                     # ulMaxWidth
    q[8] = UInt64(ch)                     # ulMaxHeight
    var da = (ci + 80).bitcast[Int16]()   # display_area (shorts)
    da[0] = Int16(area[0])
    da[1] = Int16(area[1])
    da[2] = Int16(area[2])
    da[3] = Int16(area[3])
    ci.bitcast[Int32]()[22] = _SURFACE_NV12   # OutputFormat
    ci.bitcast[Int32]()[23] = 0               # DeinterlaceMode: weave
    q[12] = UInt64(dw)                    # ulTargetWidth
    q[13] = UInt64(dh)                    # ulTargetHeight
    q[14] = UInt64(_OUTPUT_SURFACES)      # ulNumOutputSurfaces
    q[15] = UInt64(st[].lock)             # vidLock
    if dw <= 0 or dh <= 0 or cw <= 0 or ch <= 0:
        ci.free()
        st[].err = "video: the stream gives an empty picture (" + String(dw) + "x" + String(dh) + ")"
        return 0
    var dec = Int(0)
    var rc = st[].create_decoder(_IntOut(unsafe_from_address=Int(UnsafePointer(to=dec))), Int(ci))
    ci.free()
    if rc != 0:
        return _fail(st, "cuvidCreateDecoder (" + String(cw) + "x" + String(ch) + ")", rc)
    st[].decoder = dec
    return Int32(nsurf)


def _on_decode(user: Int, pic: Int) -> Int32:
    var st = _State(unsafe_from_address=user)
    if st[].err.byte_length() > 0:
        return 0
    var rc = st[].decode_picture(st[].decoder, pic)
    if rc != 0:
        return _fail(st, "cuvidDecodePicture", rc)
    st[].decoded += 1
    return 1


def _on_display(user: Int, info: Int) -> Int32:
    """A picture is ready in display order: if this batch wants its time, map it and convert it into every slot that
    asked for it."""
    if info == 0:                         # the end-of-stream notice
        return 1
    var st = _State(unsafe_from_address=user)
    if st[].err.byte_length() > 0:
        return 0
    st[].shown += 1
    var d = _Bytes(unsafe_from_address=info)
    var idx = d.bitcast[Int32]()[_DISP_INDEX // 4]
    var ts = Int(d.bitcast[Int64]()[_DISP_TIMESTAMP // 8])
    # the first wanted entry with this pts (binary search), then every entry that shares it
    var lo = 0
    var hi = len(st[].want_pts)
    while lo < hi:
        var mid = (lo + hi) // 2
        if st[].want_pts[mid] < ts:
            lo = mid + 1
        else:
            hi = mid
    if lo >= len(st[].want_pts) or st[].want_pts[lo] != ts:
        return 1
    var w = st[].width
    var h = st[].height
    var frame = 3 * w * h
    if w != st[].frame_w or h != st[].frame_h:        # the output buffer was sized from the sample description
        st[].resized = True
        st[].err = (RESIZED_MESSAGE + " (" + String(w) + "x" + String(h) + ", not " + String(st[].frame_w) + "x" +
                    String(st[].frame_h) + "): re-read width() / height() and ask again")
        return 0
    var pp = _Bytes(unsafe_from_address=st[].proc)
    pp.bitcast[Int32]()[0] = d.bitcast[Int32]()[1]    # progressive_frame
    pp.bitcast[Int32]()[1] = 0                        # second_field
    pp.bitcast[Int32]()[2] = d.bitcast[Int32]()[2]    # top_field_first
    var dptr = UInt64(0)
    var pitch = UInt32(0)
    var rc = st[].map_frame(st[].decoder, idx, UnsafePointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(UnsafePointer(to=dptr))),
                            UnsafePointer[UInt32, MutAnyOrigin](unsafe_from_address=Int(UnsafePointer(to=pitch))), st[].proc)
    if rc != 0:
        return _fail(st, "cuvidMapVideoFrame64", rc)
    var chroma = Int(pitch) * ((h + 1) & ~1)          # the chroma plane follows the luma plane's (even) rows
    try:
        var k = lo
        while k < len(st[].want_pts) and st[].want_pts[k] == ts:
            var slot = st[].want_slot[k]
            if slot < 0 or (slot + 1) * frame > st[].out_len:
                st[].err = "video: output slot " + String(slot) + " lies past the output buffer"
                break
            st[].ctx.enqueue_function[nv12_to_rgb_kernel](
                Int64(dptr), Int64(pitch), Int64(chroma), Int64(st[].out + slot * frame), Int64(w), Int64(h),
                Int64(st[].bt709), Int64(st[].full), grid_dim=ceildiv(w * h, _BLOCK), block_dim=_BLOCK)
            st[].filled[slot] = True
            k += 1
    except e:
        st[].err = "video: the colour conversion kernel failed: " + String(e)
    st[].mapped.append(dptr)
    if len(st[].mapped) >= _OUTPUT_SURFACES:
        return _unmap_all(st)
    return 0 if st[].err.byte_length() > 0 else 1


def _unmap_all(st: _State) -> Int32:
    """Wait for the conversions, then give every mapped picture back to the decoder."""
    if len(st[].mapped) == 0:
        return 1
    try:
        st[].ctx.synchronize()                        # the kernels have read the pictures before they are unmapped
    except e:
        if st[].err.byte_length() == 0:
            st[].err = "video: the colour conversion kernel failed: " + String(e)
    var rc: Int32 = 0
    for i in range(len(st[].mapped)):
        var r = st[].unmap_frame(st[].decoder, st[].mapped[i])
        if r != 0 and rc == 0:
            rc = r
    st[].mapped.clear()
    if st[].err.byte_length() > 0:
        return 0
    if rc != 0:
        return _fail(st, "cuvidUnmapVideoFrame64", rc)
    return 1


# ---- the session --------------------------------------------------------------------------------------------------

struct VideoDecoder(Movable):
    """One video file opened for decoding on the GPU: its sample table, the mapped file, an NVDEC parser and decoder on
    `ctx`. `frames(times)` may be called many times; the decoder is kept between calls."""
    var video: Mp4Video
    var ctx: DeviceContext
    var _file: _Mapped
    var _st: Int                 # address of the heap `_DecState`
    var _parser: Int
    var _next: Int               # the next sample (decode order) the parser expects; -1: the next feed must seek
    var _cuda: OwnedDLHandle
    var seeks: Int               # how many times decoding (re)started at a keyframe (for tests and tuning)
    var fed: Int                 # samples sent to the decoder

    def __init__(out self, path: String, ctx: DeviceContext) raises:
        comptime if not NVDEC:
            raise Error(NO_NVDEC_MESSAGE + " (not on this build)")
        var cuvid: OwnedDLHandle
        try:
            cuvid = OwnedDLHandle("libnvcuvid.so.1")
        except:
            raise Error(NO_NVDEC_MESSAGE + ": libnvcuvid.so.1 was not found")
        try:
            self._cuda = OwnedDLHandle("libcuda.so.1")
        except:
            raise Error(NO_NVDEC_MESSAGE + ": libcuda.so.1 (the NVIDIA driver) was not found")
        self.video = open_mp4_video(path)               # refuses a sample table that points past the file
        if self.video.codec != CODEC_AV1:
            raise Error("`" + path + "`: video codec `" + self.video.codec + "` is not supported yet (AV1 only)")
        if self.video.samples() == 0:
            raise Error("`" + path + "`: the video track has no frames")
        self.ctx = ctx
        self.seeks = 0
        self.fed = 0
        self._next = -1
        self._parser = 0
        var f = open(path, "r")
        var size = file_seek(f._get_raw_fd(), 0, 2)
        if size < self.video.file_size:
            f.close()
            raise Error("`" + path + "` became shorter while it was opened (" + String(size) + " bytes)")
        self._file = _Mapped(f._get_raw_fd(), 0, size, path)
        f.close()
        var stream = 0
        comptime if NVDEC:
            var s = CUDA(ctx.stream())
            if s:
                stream = Int(s.value())
        # from here every failure frees the state (a raising __init__ runs no __del__)
        var mem = unsafe_alloc[_DecState](1)
        mem.unsafe_write(_DecState(cuvid^, ctx, stream))
        self._st = Int(mem)
        var st = self._state()
        try:
            with self.ctx.push_context():
                var cur = Int(0)
                var ctx_current = _sym[_FnCtxCur](self._cuda, "cuCtxGetCurrent")
                var rc = ctx_current(_IntOut(unsafe_from_address=Int(UnsafePointer(to=cur))))
                if rc != 0 or cur == 0:
                    raise Error("video: no current CUDA context on the engine's DeviceContext (CUresult " + String(rc) + ")")
                var lock = Int(0)
                rc = st[].lock_create(_IntOut(unsafe_from_address=Int(UnsafePointer(to=lock))), cur)
                if rc != 0:
                    raise Error("video: cuvidCtxLockCreate failed (CUresult " + String(rc) + ")")
                st[].lock = lock
                self._parser = _create_parser(self._st)
        except e:
            _release(self.ctx, self._st, 0)
            self._st = 0
            raise e^

    def _state(self) -> _State:
        return _State(unsafe_from_address=self._st)

    def _new_parser(mut self) raises:
        """A fresh parser (the decoder, made by the first one's sequence callback, is kept)."""
        var st = self._state()
        if self._parser != 0:
            _ = st[].destroy_parser(self._parser)
            self._parser = 0
        self._parser = _create_parser(self._st)
        self._next = -1

    def width(self) -> Int:
        var st = self._state()
        return st[].width if st[].width > 0 else self.video.width

    def height(self) -> Int:
        var st = self._state()
        return st[].height if st[].height > 0 else self.video.height

    def _send(mut self, addr: Int, n: Int, flags: UInt64, pts: Int) raises:
        var st = self._state()
        var pk = _Bytes(unsafe_from_address=st[].pkt).bitcast[Int]()
        pk[0] = Int(flags)
        pk[1] = n
        pk[2] = addr
        pk[3] = pts
        var rc = st[].parse(self._parser, st[].pkt)
        if st[].err.byte_length() > 0:
            self._next = -1
            raise Error(st[].err)
        if rc != 0:
            self._next = -1
            raise Error("video: cuvidParseVideoData failed (CUresult " + String(rc) + ")")

    def _feed(mut self, s: Int, first: Bool) raises:
        var flags = _PKT_TIMESTAMP | _PKT_ENDOFPICTURE
        if first:
            flags |= _PKT_DISCONTINUITY
        # in the mapping: open_mp4_video checked offset + size <= the file's size, and the mapping covers the file
        self._send(self._file.data + self.video.offset[s], self.video.size[s], flags, self.video.pts[s])
        self.fed += 1

    def _flush(mut self) raises:
        """End of stream: the parser hands out every picture it still holds; the next feed starts at a keyframe."""
        self._send(0, 0, _PKT_ENDOFSTREAM, 0)
        self._new_parser()

    def _seek(mut self, key: Int) raises:
        """Start decoding at keyframe `key`: the sequence header (av1C) first, then the keyframe, marked as a
        discontinuity on the same parser. The parser may still hold up to _DISPLAY_DELAY pictures from before the seek;
        they come out later with their own timestamps, and a picture is only ever matched to a wanted frame by its
        timestamp, so a held picture cannot land in another frame's slot (pinned by
        tests/test_robot_frames_native.py::test_hidden_frames_equal_pyav: libaom's hidden alt-ref frames, seeks in every
        order). Recreating the parser per seek cost ~10% at 640x480, measured."""
        if len(self.video.config) > 0:
            self._send(Int(self.video.config.unsafe_ptr()), len(self.video.config), _PKT_DISCONTINUITY,
                       self.video.pts[key])
        self._feed(key, len(self.video.config) == 0)
        self._next = key + 1
        self.seeks += 1

    def resized(self) -> Bool:
        """The last `frames` call raised RESIZED_MESSAGE: width() / height() changed during it."""
        return self._state()[].resized

    def frames(mut self, times: List[Float64]) raises -> DeviceBuffer[DType.uint8]:
        """The frame played at each time (seconds in the file), as uint8 (N, 3, H, W) in device memory on `ctx`, in the
        order asked, at the size width() / height() give before the call. A NaN time or one past the end of the video
        raises (`Mp4Video.played_at`).

        In a file whose sample description states another size than its pictures, the first call learns the real one
        and raises RESIZED_MESSAGE (and `resized()` is True): nothing was produced, width() / height() now give the
        decoder's size. There is no retry inside, because the output at the new size may not fit the device: check it
        and call again, or use `frames_within`, which does both. (The output buffer is allocated at the stated size.)"""
        var n = len(times)
        var st = self._state()
        st[].resized = False
        # the sample each time needs (raises for NaN or past the end before anything is decoded)
        var target = List[Int](capacity=n)
        for i in range(n):
            target.append(self.video.played_at(times[i]))
        var w = self.width()
        var h = self.height()
        var out = self.ctx.enqueue_create_buffer[DType.uint8](max(n, 1) * 3 * w * h)
        if n == 0:
            return out^
        # and the batch's wanted list sorted by pts
        var order = List[Int](capacity=n)
        for i in range(n):
            order.append(i)
        _sort_slots(order, target, self.video.pts)
        st[].want_pts = List[Int](capacity=n)
        st[].want_slot = List[Int](capacity=n)
        for i in range(n):
            st[].want_pts.append(self.video.pts[target[order[i]]])
            st[].want_slot.append(order[i])
        st[].filled = List[Bool](length=n, fill=False)
        st[].out = Int(out.unsafe_ptr())
        st[].out_len = max(n, 1) * 3 * w * h
        st[].frame_w = w
        st[].frame_h = h
        with self.ctx.push_context():
            if self._parser == 0:              # a failed reset left the session without one
                self._new_parser()
            try:
                # decode order: the samples needed, each run started at the keyframe before it
                var need = List[Int](capacity=n)
                for i in range(n):
                    need.append(target[order[i]])
                _sort_ints(need)
                for j in range(len(need)):
                    var s = need[j]
                    if j > 0 and s == need[j - 1]:
                        continue
                    var key = self.video.key_before(s)
                    # carry on from where the parser is when the samples between are the ones a seek would feed anyway
                    if self._next < 0 or self._next < key or self._next > s:
                        self._seek(key)
                    while self._next <= s:
                        self._feed(self._next, False)
                        self._next += 1
                self._flush()
                if _unmap_all(st) == 0:
                    raise Error(st[].err)
            except e:
                # leave nothing behind: no picture mapped, no wanted list, a fresh parser for the next batch
                st[].want_pts = List[Int]()
                st[].want_slot = List[Int]()
                _ = _unmap_all(st)
                st[].err = String()
                st[].out = 0
                st[].out_len = 0
                try:
                    self._new_parser()
                except e2:
                    raise Error(String(e) + " (and the decoder could not be reset: " + String(e2) + ")")
                raise e^
        var missing = 0
        for i in range(n):
            if not st[].filled[i]:
                missing += 1
        st[].want_pts = List[Int]()
        st[].want_slot = List[Int]()
        st[].out = 0
        st[].out_len = 0
        if missing > 0:
            raise Error("video: " + String(missing) + " of " + String(n) + " frames were not produced by the decoder")
        return out^

    def frames_within(mut self, times: List[Float64], budget: Int) raises -> DeviceBuffer[DType.uint8]:
        """`frames`, refusing an output past `budget` bytes of device memory before allocating it, and asking again
        once (with the same check) when the first call learns the decoder's real size (RESIZED_MESSAGE). The size
        the result has is width() / height() after the call."""
        self._within(len(times), budget)
        try:
            return self.frames(times)
        except e:
            if not self.resized():
                raise e^
        self._within(len(times), budget)
        return self.frames(times)

    def _within(self, n: Int, budget: Int) raises:
        var need = n * 3 * self.height() * self.width()
        if need > budget:
            raise Error("video: " + String(n) + " frames of 3 x " + String(self.height()) + " x " + String(self.width()) +
                        " need " + human_bytes(need) + " of device memory, " + human_bytes(budget) +
                        " can be used; ask for fewer frames a call")

    def __del__(deinit self):
        _release(self.ctx, self._st, self._parser)


def _create_parser(st_addr: Int) raises -> Int:
    var st = _State(unsafe_from_address=st_addr)
    var pp = _zeroed(_PARSER_SIZE)
    pp.bitcast[Int32]()[0] = _CODEC_AV1
    pp.bitcast[UInt32]()[1] = 8                   # ulMaxNumDecodeSurfaces (the sequence callback's answer wins)
    pp.bitcast[UInt32]()[2] = 0                   # ulClockRate: our timestamps pass through untouched
    pp.bitcast[UInt32]()[3] = 0                   # ulErrorThreshold: never decode a corrupt picture
    pp.bitcast[UInt32]()[4] = UInt32(_DISPLAY_DELAY)   # ulMaxDisplayDelay
    pp.bitcast[Int]()[5] = st_addr                # pUserData
    var f1 = _on_sequence
    var f2 = _on_decode
    var f3 = _on_display
    pp.bitcast[Int]()[6] = UnsafePointer(to=f1).bitcast[Int]()[]   # lifetime: ok (copies out the code address; f1 itself is not read later)
    pp.bitcast[Int]()[7] = UnsafePointer(to=f2).bitcast[Int]()[]   # lifetime: ok
    pp.bitcast[Int]()[8] = UnsafePointer(to=f3).bitcast[Int]()[]   # lifetime: ok
    var parser = Int(0)
    var rc = st[].create_parser(_IntOut(unsafe_from_address=Int(UnsafePointer(to=parser))), Int(pp))
    pp.free()
    if rc != 0:
        raise Error("video: cuvidCreateVideoParser failed (CUresult " + String(rc) + ")")
    return parser


def _release(ctx: DeviceContext, st_addr: Int, parser: Int):
    """Give back everything a session holds: mapped pictures, the parser, the decoder, the lock, the reused blocks and
    the heap state (with it the libnvcuvid handle). Nothing for address 0."""
    if st_addr == 0:
        return
    var st = _State(unsafe_from_address=st_addr)
    try:
        with ctx.push_context():
            _ = _unmap_all(st)                    # pictures a failed batch left mapped
            if parser != 0:
                _ = st[].destroy_parser(parser)
            if st[].decoder != 0:
                _ = st[].destroy_decoder(st[].decoder)
            if st[].lock != 0:
                _ = st[].lock_destroy(st[].lock)
    except:
        pass
    _Bytes(unsafe_from_address=st[].proc).free()
    _Bytes(unsafe_from_address=st[].pkt).free()
    _ = st.take_pointee()
    st.free()


def decode_frames(path: String, times: List[Float64], ctx: DeviceContext) raises -> DeviceBuffer[DType.uint8]:
    """The frame played at each time (seconds in the file) of the video at `path`, decoded on the GPU of `ctx`:
    uint8 (N, 3, H, W) in device memory, in the order asked (`frames_within` the engine's GPU budget)."""
    var dec = VideoDecoder(path, ctx)
    return dec.frames_within(times, gpu_budget(ctx))


def _sort_ints(mut xs: List[Int]):
    """Insertion sort for small lists, else a merge sort through `_sort_slots`'s helper."""
    var idx = List[Int](capacity=len(xs))
    for i in range(len(xs)):
        idx.append(i)
    var key = xs.copy()
    _merge_sort(idx, key)
    for i in range(len(xs)):
        xs[i] = key[idx[i]]


def _sort_slots(mut order: List[Int], target: List[Int], pts: List[Int]):
    """Sort output slots by the pts of the frame each needs (stable: equal frames keep the caller's order)."""
    var key = List[Int](capacity=len(order))
    for i in range(len(order)):
        key.append(pts[target[i]])
    _merge_sort(order, key)


def _merge_sort(mut idx: List[Int], key: List[Int]):
    var n = len(idx)
    var tmp = List[Int](length=n, fill=0)
    var width = 1
    while width < n:
        var lo = 0
        while lo < n:
            var mid = min(lo + width, n)
            var hi = min(lo + 2 * width, n)
            var a = lo
            var c = mid
            var o = lo
            while a < mid and c < hi:
                if key[idx[c]] < key[idx[a]]:
                    tmp[o] = idx[c]
                    c += 1
                else:
                    tmp[o] = idx[a]
                    a += 1
                o += 1
            while a < mid:
                tmp[o] = idx[a]
                a += 1
                o += 1
            while c < hi:
                tmp[o] = idx[c]
                c += 1
                o += 1
            lo += 2 * width
        for i in range(n):
            idx[i] = tmp[i]
        width *= 2
