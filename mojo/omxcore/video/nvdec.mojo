"""Video decoded on the GPU by NVIDIA's hardware decoder (NVDEC), from Mojo (F-226; ADR 0001: the engine owns video).

    var dec = VideoDecoder(path, ctx)                 # one decoder session per file, on the engine's DeviceContext
    var buf = dec.frames(times)                       # uint8 (N, 3, H, W) in device memory: the frame played at each time
    var buf = decode_frames(path, times, ctx)         # the same, once (video/decode.mojo)

No Python, ffmpeg or torch: `mp4.mojo` reads the sample table and each sample's bytes come straight from the mapped
file; `libnvcuvid` (NVIDIA's driver library, opened with dlopen) parses the AV1 stream and decodes it on the GPU; the
conversion kernel (video/convert.mojo) turns each NV12 picture into planar RGB in the output buffer.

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
  "unspecified" for SD video (the frames are compared with PyAV's `to_ndarray(format="rgb24")`). The matrix and range
  come from the stream's header, which the engine reads itself (colour.mojo `stream_colour`, the facts a decoder plugin's
  pictures are converted with), so NVDEC's frames are the same bytes as every decoder's: NVDEC's CUVIDEOFORMAT left a
  full-range AV1 stream's color_range unset (colours off by up to 21, F-240 review). Its report is used only when no
  header can be read.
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
from ..fdio import fd_of
from ..addr import ptr_at
from std.atomic import Atomic
from std.ffi import OwnedDLHandle, _get_global
from std.os import getenv
from std.memory.alloc import unsafe_alloc
from std.math import ceildiv
from std.sys import CompilationTarget
from max.gpu.host import DeviceContext, DeviceBuffer
from max.gpu.host import CUDA
from ..gpu import HAS_GPU, human_bytes, gpu_available
from ..gpu_age import old_gpu_note
from .mp4 import Mp4Video, open_mp4_video, CODEC_AV1, is_h264, is_hevc, sample_to_annexb
from ..mapped import _Mapped, file_seek
from .convert import nv12_to_rgb_kernel, GPU_BLOCK
from .colour import stream_colour
from .plan import Wanted, SeekPlan, want_frames, seek_plan
from ..errors import fail, coded, budget_fail, OMX_E_ARG, OMX_E_NO_GPU, OMX_E_IO, OMX_E_FORMAT, OMX_E_UNSUPPORTED, OMX_E_FAILED

comptime NVDEC = HAS_GPU and CompilationTarget.is_linux()
comptime NO_NVDEC_MESSAGE = "video decode on the GPU needs NVIDIA's decoder (NVDEC: libnvcuvid.so.1 from the NVIDIA driver) and a CUDA GPU"
# raised by VideoDecoder.frames when the pictures are another size than the output buffer was made for (a file whose
# sample description states another size): width() / height() now give the decoder's size; ask again
comptime RESIZED_MESSAGE = "video: the decoder's pictures are another size than the sample description states"

# NVDEC enums and flags (cuviddec.h / nvcuvid.h)
comptime _CODEC_H264: Int32 = 4
comptime _CODEC_HEVC: Int32 = 8
comptime _CODEC_AV1: Int32 = 11


def _cuvid_codec(codec: String) -> Int32:
    if codec == CODEC_AV1:
        return _CODEC_AV1
    if is_h264(codec):
        return _CODEC_H264
    if is_hevc(codec):
        return _CODEC_HEVC
    return -1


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
comptime _CAPS_SIZE = 88              # CUVIDDECODECAPS: codec, chroma format, bit depth - 8 in; the rest out
comptime _CAPS_SUPPORTED = 24         # bIsSupported (a byte)
comptime _CAPS_ENGINES = 25           # nNumNVDECs (a byte)
comptime _OUTPUT_SURFACES = 4        # pictures mapped at once: converted together, then one sync and unmap for the lot
comptime _DISPLAY_DELAY = 2



def nvdec_available() -> Bool:
    """Can this process decode video on the GPU (a GPU build on Linux, an NVIDIA driver with libnvcuvid, a GPU)?"""
    comptime if NVDEC:
        try:
            _ = OwnedDLHandle("libnvcuvid.so.1")
            return gpu_available()                                     # not a card older than the kernels that convert its pictures (F-292)
        except:
            return False
    else:
        return False


# ---- NVDEC entry points, looked up once a session ------------------------------------------------------------------

# Out-parameters are typed pointers, never addresses as Int: the compiler must see the callee write them (an Int
# address hid the write of the mapped picture's address and pitch, and every frame came out wrong).
comptime _IntOut = Pointer[Int, MutAnyOrigin]
comptime _Fn1 = def(Int) thin abi("C") -> Int32
comptime _Fn2 = def(Int, Int) thin abi("C") -> Int32
comptime _FnMake = def(_IntOut, Int) thin abi("C") -> Int32
comptime _FnMap = def(Int, Int32, Pointer[UInt64, MutAnyOrigin], Pointer[UInt32, MutAnyOrigin], Int) thin abi("C") -> Int32
comptime _FnUnmap = def(Int, UInt64) thin abi("C") -> Int32
comptime _FnCtxCur = def(_IntOut) thin abi("C") -> Int32


def _sym[FT: TrivialRegisterPassable](lib: OwnedDLHandle, name: String) raises -> FT:
    """A C function of `lib` as a callable value (`get_function` per call is a dlsym each time)."""
    var opt = lib.get_symbol[FT](name)
    if not opt:
        raise fail(OMX_E_NO_GPU, NO_NVDEC_MESSAGE + ": the driver's libnvcuvid has no `" + name + "`")
    var addr: Int = Int(opt.value())
    return Pointer(to=addr).unsafe_bitcast[FT]()[]   # lifetime: ok (read here, at once)


# ---- the codecs this card's decoder lacks (F-292) --------------------------------------------------------------------

comptime _OPQ = Optional[Pointer[NoneType, MutUntrackedOrigin]]
comptime _FnCaps = def(Pointer[UInt8, MutAnyOrigin]) thin abi("C") -> Int32


def _lacks_init() -> _OPQ:
    var by_codec = unsafe_alloc[Int32](16)                             # by cudaVideoCodec: 0 not asked yet, 1 decodes it, 2 doesn't
    for i in range(16):
        by_codec[i] = 0
    return _OPQ(by_codec.unsafe_bitcast[NoneType]())


def _lacks_keep(p: _OPQ):
    pass


def _ask_lacks(id: Int32, ctx: DeviceContext[]) raises -> Int32:
    """1: the driver says this card decodes the codec, 2: it says it doesn't, 0: it didn't say (nothing is remembered then)."""
    var cuvid = OwnedDLHandle("libnvcuvid.so.1")
    var ask = _sym[_FnCaps](cuvid, "cuvidGetDecoderCaps")
    var caps = _zeroed(_CAPS_SIZE)
    caps.unsafe_bitcast[Int32]()[0] = id
    caps.unsafe_bitcast[Int32]()[1] = _CHROMA_420
    var rc = Int32(-1)
    try:
        with ctx.push_context():
            rc = ask(caps)
    except:
        pass
    _ = cuvid^                                                         # the library stays loaded until the call is back: Mojo ends a value at its last use
    var says = Int32(0)
    if rc == 0:
        says = 1 if caps[_CAPS_SUPPORTED] != 0 else 2
    caps.unsafe_free()
    return says


def nvdec_lacks(codec: String, ctx: DeviceContext[]) -> Bool:
    """Does the driver say this card's NVDEC cannot decode `codec`? A T4, an RTX 20 series card, an A100 and an H100 have no AV1 decoder. Asked
    once a process and codec (loader threads ask too: the answer is kept in an atomic), and only after `nvdec_available()`; False when the driver
    doesn't say (the decoder then reports for itself). OMX_FAKE_NVDEC_LACKS=av01 makes a card that has the decoder pass for one that doesn't (tests)."""
    comptime if not NVDEC:
        return False
    var id = _cuvid_codec(codec)
    if id < 0 or ctx.api() == "cpu":
        return False
    if getenv("OMX_FAKE_NVDEC_LACKS") == codec:
        return True
    try:
        var slot = _get_global["omxcore.nvdec_lacks", _lacks_init, _lacks_keep]().value().unsafe_bitcast[Int32]() + Int(id)
        var says = Atomic[Int32].load(slot)
        if says == 0:
            says = _ask_lacks(id, ctx)
            if says != 0:
                Atomic[Int32].store(slot, says)
        return says == 2
    except:
        return False


def lacks_message(codec: String) -> String:
    return "this GPU's video decoder (NVDEC) cannot decode `" + codec + "`" + (
        " (AV1 needs an RTX 30 series, an L4 or newer; not a T4, an A100 or an H100)" if codec == CODEC_AV1 else "")


# ---- the session's state (on the heap: the parser's callbacks reach it by address) ---------------------------------

struct _DecState(Movable):
    var cuvid: OwnedDLHandle
    var ctx: DeviceContext[]
    var cuvid_codec: Int32       # cudaVideoCodec_AV1 / _H264 / _HEVC
    var lock: Int                # CUvideoctxlock, made with the decoder
    var decoder: Int             # CUvideodecoder, made by the sequence callback
    var spare: Int               # a decoder taken from another file (`VideoDecoder.take_decoder`), used by the next sequence if it fits
    var spare_lock: Int          # the lock that decoder was made with
    var spare_shape: List[Int]   # and what it was made for (`shape`)
    var shape: List[Int]         # what `decoder` was made for: codec, coded size, display area, decode surfaces
    var cuctx: Int               # the CUDA context the lock and the decoder belong to
    var made: Int                # hardware decoders created for this file
    var broken: Bool             # a batch failed: the decoder is not handed on
    var coded_w: Int
    var coded_h: Int
    var width: Int               # the display area
    var height: Int
    var surfaces: Int
    var bt709: Int
    var full: Int
    var colour_known: Bool       # bt709 / full came from the stream's header (colour.mojo), not from CUVIDEOFORMAT
    var err: String              # the first failure inside a callback ("" while none)
    var want_pts: List[Int]      # the frames this batch wants, sorted by pts
    var want_slot: List[Int]     # and the output slot each goes to
    var filled: List[Bool]       # per entry of want_pts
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

    def __init__(out self, var cuvid: OwnedDLHandle, ctx: DeviceContext[], stream: Int, cuvid_codec: Int32) raises:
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
        self.cuvid_codec = cuvid_codec
        self.lock = 0
        self.decoder = 0
        self.spare = 0
        self.spare_lock = 0
        self.spare_shape = List[Int]()
        self.shape = List[Int]()
        self.cuctx = 0
        self.made = 0
        self.broken = False
        self.coded_w = 0
        self.coded_h = 0
        self.width = 0
        self.height = 0
        self.surfaces = 0
        self.bt709 = 0
        self.full = 0
        self.colour_known = False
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
        (proc + _PROC_OUTPUT_STREAM).unsafe_bitcast[Int]()[] = stream
        self.proc = Int(proc)
        self.pkt = Int(_zeroed(_PACKET_SIZE))
        self.mapped = List[UInt64]()


def _zeroed(n: Int) -> _Bytes:
    var p = ptr_at[_Bytes](Int(unsafe_alloc[UInt8](n)))
    for i in range(n):
        p[i] = 0
    return p


comptime _State = Pointer[_DecState, MutAnyOrigin]
comptime _Bytes = Pointer[UInt8, MutAnyOrigin]


def _fail(st: _State, what: String, rc: Int32) -> Int32:
    if st[].err.byte_length() == 0:
        st[].err = coded(OMX_E_FAILED, what + " failed (CUresult " + String(rc) + ")")
    return 0


def _on_sequence(user: Int, fmt_addr: Int) -> Int32:
    """CUVIDEOFORMAT arrived: make the decoder (once; a size change in mid-stream is refused). Returns the number of
    decode surfaces the parser should cycle through."""
    var st = ptr_at[_State](user)
    var fmt = ptr_at[_Bytes](fmt_addr)
    var codec = fmt.unsafe_bitcast[Int32]()[_FMT_CODEC // 4]
    var cw = Int(fmt.unsafe_bitcast[UInt32]()[_FMT_CODED_W // 4])
    var ch = Int(fmt.unsafe_bitcast[UInt32]()[_FMT_CODED_H // 4])
    var area = (fmt + _FMT_DISPLAY).unsafe_bitcast[Int32]()
    var dw = Int(area[2] - area[0])
    var dh = Int(area[3] - area[1])
    if fmt[_FMT_BITDEPTH] != 0 or fmt[_FMT_BITDEPTH + 1] != 0 or fmt.unsafe_bitcast[Int32]()[_FMT_CHROMA // 4] != _CHROMA_420:
        st[].err = coded(OMX_E_UNSUPPORTED, "video: only 8-bit 4:2:0 video is supported (bit depth " + String(8 + Int(fmt[_FMT_BITDEPTH])) + ")")
        return 0
    if st[].decoder != 0 and cw == st[].coded_w and ch == st[].coded_h:
        return Int32(st[].surfaces)
    if st[].coded_w != 0 and (cw != st[].coded_w or ch != st[].coded_h):
        st[].err = coded(OMX_E_UNSUPPORTED, "video: the picture size changes inside the file (" + String(st[].coded_w) + "x" + String(st[].coded_h) + " to " + String(cw) + "x" + String(ch) + ")")
        return 0
    st[].coded_w = cw
    st[].coded_h = ch
    st[].width = dw
    st[].height = dh
    if not st[].colour_known:
        st[].full = Int((fmt[_FMT_SIGNAL] >> 3) & 1)
        st[].bt709 = 1 if fmt[_FMT_SIGNAL + 3] == 1 else 0
    var nsurf = max(Int(fmt[_FMT_MIN_SURFACES]), 8)
    if dw <= 0 or dh <= 0 or cw <= 0 or ch <= 0:
        st[].err = coded(OMX_E_FORMAT, "video: the stream gives an empty picture (" + String(dw) + "x" + String(dh) + ")")
        return 0
    var shape: List[Int] = [Int(codec), cw, ch, Int(area[0]), Int(area[1]), Int(area[2]), Int(area[3]), nsurf]
    if st[].spare != 0:
        if _fits(st[].spare_shape, shape):               # another file's decoder, with the lock it was made with
            if st[].lock != 0:
                _ = st[].lock_destroy(st[].lock)
            st[].lock = st[].spare_lock
            st[].decoder = st[].spare
            st[].shape = st[].spare_shape.copy()
            st[].surfaces = st[].shape[7]
            st[].spare = 0
            st[].spare_lock = 0
            return Int32(st[].surfaces)
        _drop_spare(st)                                  # before the new one is made: never two for one file
    st[].surfaces = nsurf
    if st[].lock == 0:
        var lock = Int(0)
        var lrc = st[].lock_create(ptr_at[_IntOut](Int(Pointer(to=lock))), st[].cuctx)
        if lrc != 0:
            return _fail(st, "cuvidCtxLockCreate", lrc)
        st[].lock = lock
    var ci = _zeroed(_CREATE_SIZE)
    var q = ci.unsafe_bitcast[UInt64]()
    q[0] = UInt64(cw)                     # ulWidth
    q[1] = UInt64(ch)                     # ulHeight
    q[2] = UInt64(nsurf)                  # ulNumDecodeSurfaces
    ci.unsafe_bitcast[Int32]()[6] = codec        # CodecType
    ci.unsafe_bitcast[Int32]()[7] = _CHROMA_420  # ChromaFormat
    q[4] = _CREATE_PREFER_CUVID           # ulCreationFlags
    q[5] = 0                              # bitDepthMinus8
    q[7] = UInt64(cw)                     # ulMaxWidth
    q[8] = UInt64(ch)                     # ulMaxHeight
    var da = (ci + 80).unsafe_bitcast[Int16]()   # display_area (shorts)
    da[0] = Int16(area[0])
    da[1] = Int16(area[1])
    da[2] = Int16(area[2])
    da[3] = Int16(area[3])
    ci.unsafe_bitcast[Int32]()[22] = _SURFACE_NV12   # OutputFormat
    ci.unsafe_bitcast[Int32]()[23] = 0               # DeinterlaceMode: weave
    q[12] = UInt64((dw + 1) & ~1)         # ulTargetWidth (aligned to 2 per cuviddec.h)
    q[13] = UInt64((dh + 1) & ~1)         # ulTargetHeight (aligned to 2 per cuviddec.h)
    q[14] = UInt64(_OUTPUT_SURFACES)      # ulNumOutputSurfaces
    q[15] = UInt64(st[].lock)             # vidLock
    var dec = Int(0)
    var rc = st[].create_decoder(ptr_at[_IntOut](Int(Pointer(to=dec))), Int(ci))
    ci.unsafe_free()
    if rc != 0:
        return _fail(st, "cuvidCreateDecoder (" + String(cw) + "x" + String(ch) + ")", rc)
    st[].decoder = dec
    st[].shape = shape^
    st[].made += 1
    return Int32(nsurf)


def _fits(have: List[Int], want: List[Int]) -> Bool:
    """Can a decoder made for `have` decode a stream of `want`: the same codec, sizes and display area, and enough surfaces."""
    if len(have) != len(want) or have[7] < want[7]:
        return False
    for i in range(7):
        if have[i] != want[i]:
            return False
    return True


def _drop_spare(st: _State):
    """Destroy a decoder that was handed over and not used, and its lock (the CUDA context is current)."""
    if st[].spare != 0:
        _ = st[].destroy_decoder(st[].spare)
        _ = st[].lock_destroy(st[].spare_lock)
        st[].spare = 0
        st[].spare_lock = 0


def _on_decode(user: Int, pic: Int) -> Int32:
    var st = ptr_at[_State](user)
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
    var st = ptr_at[_State](user)
    if st[].err.byte_length() > 0:
        return 0
    st[].shown += 1
    var d = ptr_at[_Bytes](info)
    var idx = d.unsafe_bitcast[Int32]()[_DISP_INDEX // 4]
    var ts = Int(d.unsafe_bitcast[Int64]()[_DISP_TIMESTAMP // 8])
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
        st[].err = coded(OMX_E_ARG, RESIZED_MESSAGE + " (" + String(w) + "x" + String(h) + ", not " + String(st[].frame_w) + "x" +
                    String(st[].frame_h) + "): re-read width() / height() and ask again")
        return 0
    var pp = ptr_at[_Bytes](st[].proc)
    pp.unsafe_bitcast[Int32]()[0] = d.unsafe_bitcast[Int32]()[1]    # progressive_frame
    pp.unsafe_bitcast[Int32]()[1] = 0                        # second_field
    pp.unsafe_bitcast[Int32]()[2] = d.unsafe_bitcast[Int32]()[2]    # top_field_first
    var dptr = UInt64(0)
    var pitch = UInt32(0)
    var rc = st[].map_frame(st[].decoder, idx, ptr_at[Pointer[UInt64, MutAnyOrigin]](Int(Pointer(to=dptr))),
                            ptr_at[Pointer[UInt32, MutAnyOrigin]](Int(Pointer(to=pitch))), st[].proc)
    if rc != 0:
        return _fail(st, "cuvidMapVideoFrame64", rc)
    var chroma = Int(pitch) * ((h + 1) & ~1)          # the chroma plane follows the luma plane's (even) rows
    try:
        var k = lo
        while k < len(st[].want_pts) and st[].want_pts[k] == ts:
            var slot = st[].want_slot[k]
            if slot < 0 or (slot + 1) * frame > st[].out_len:
                st[].err = coded(OMX_E_FAILED, "video: output slot " + String(slot) + " lies past the output buffer")
                break
            st[].ctx.enqueue_function[nv12_to_rgb_kernel](
                Int64(dptr), Int64(pitch), Int64(chroma), Int64(st[].out + slot * frame), Int64(w), Int64(h),
                Int64(st[].bt709), Int64(st[].full), grid_dim=ceildiv(w * h, GPU_BLOCK), block_dim=GPU_BLOCK)
            st[].filled[k] = True
            k += 1
    except e:
        st[].err = coded(OMX_E_FAILED, "video: the colour conversion kernel failed: " + String(e))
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
            st[].err = coded(OMX_E_FAILED, "video: the colour conversion kernel failed: " + String(e))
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
    var ctx: DeviceContext[]
    var _file: _Mapped
    var _annexb: List[UInt8]     # reusable Annex-B conversion buffer for length-prefixed H.264/HEVC samples
    var _st: Int                 # address of the heap `_DecState`
    var _parser: Int
    var _next: Int               # the next sample (decode order) the parser expects; -1: the next feed must seek
    var _cuda: OwnedDLHandle
    var seeks: Int               # how many times decoding (re)started at a keyframe (for tests and tuning)
    var fed: Int                 # samples sent to the decoder
    var _plan: SeekPlan          # the samples of the batch under way (`start`)
    var _at: Int                 # how many of them were sent; -1: no batch under way

    def __init__(out self, path: String, ctx: DeviceContext[]) raises:
        comptime if not NVDEC:
            raise fail(OMX_E_NO_GPU, NO_NVDEC_MESSAGE + " (not on this build)")
        if not gpu_available():
            raise fail(OMX_E_NO_GPU, NO_NVDEC_MESSAGE + old_gpu_note())
        var cuvid: OwnedDLHandle
        try:
            cuvid = OwnedDLHandle("libnvcuvid.so.1")
        except:
            raise fail(OMX_E_NO_GPU, NO_NVDEC_MESSAGE + ": libnvcuvid.so.1 was not found")
        try:
            self._cuda = OwnedDLHandle("libcuda.so.1")
        except:
            raise fail(OMX_E_NO_GPU, NO_NVDEC_MESSAGE + ": libcuda.so.1 (the NVIDIA driver) was not found")
        self.video = open_mp4_video(path)               # refuses a sample table that points past the file
        var cuvid_codec = _cuvid_codec(self.video.codec)
        if cuvid_codec < 0:
            raise fail(OMX_E_UNSUPPORTED, "`" + path + "`: video codec `" + self.video.codec + "` is not supported yet (AV1, H.264, HEVC)",
                       hint="re-encode the video as AV1, H.264, or HEVC (e.g. ffmpeg -c:v libsvtav1 or libx264)")
        if self.video.samples() == 0:
            raise fail(OMX_E_FORMAT, "`" + path + "`: the video track has no frames")
        if nvdec_lacks(self.video.codec, ctx):
            raise fail(OMX_E_UNSUPPORTED, "`" + path + "`: " + lacks_message(self.video.codec), hint="decode it on the CPU: decoder \"auto\" takes a decoder plugin for `" +
                       self.video.codec + "` when one is registered" + (String(" (`bash plugins/dav1d/build.sh`)") if self.video.codec == CODEC_AV1 else String()))
        self.ctx = ctx
        self._annexb = List[UInt8]()
        self.seeks = 0
        self.fed = 0
        self._next = -1
        self._plan = SeekPlan()
        self._at = -1
        self._parser = 0
        var f = open(path, "r")
        var size = file_seek(fd_of(f), 0, 2)
        if size < self.video.file_size:
            f^.close()
            raise fail(OMX_E_IO, "`" + path + "` became shorter while it was opened (" + String(size) + " bytes)")
        self._file = _Mapped(fd_of(f), 0, size, path)
        f^.close()
        var stream = 0
        comptime if NVDEC:
            var s = CUDA(ctx.stream())
            if s:
                stream = Int(s.value())
        # from here every failure frees the state (a raising __init__ runs no __del__)
        var mem = unsafe_alloc[_DecState](1)
        mem.unsafe_write(_DecState(cuvid^, ctx, stream, cuvid_codec))
        self._st = Int(mem)
        var st = self._state()
        try:                                             # a header the reader cannot parse leaves the decision to NVDEC's report
            var col = stream_colour(self.video, self._file.data)
            if col.found:
                st[].bt709 = col.bt709
                st[].full = col.full
                st[].colour_known = True
        except:
            pass
        try:
            with self.ctx.push_context():
                var cur = Int(0)
                var ctx_current = _sym[_FnCtxCur](self._cuda, "cuCtxGetCurrent")
                var rc = ctx_current(ptr_at[_IntOut](Int(Pointer(to=cur))))
                if rc != 0 or cur == 0:
                    raise fail(OMX_E_FAILED, "video: no current CUDA context on the engine's DeviceContext (CUresult " + String(rc) + ")")
                st[].cuctx = cur
                self._parser = _create_parser(self._st)
        except e:
            _release(self.ctx, self._st, 0)
            self._st = 0
            raise e^

    def same_stream(self, other: VideoDecoder) -> Bool:
        """By their sample descriptions: the same codec and picture size (their hardware decoders are likely interchangeable)."""
        return (self._state()[].cuvid_codec == other._state()[].cuvid_codec and self.video.width == other.video.width and
                self.video.height == other.video.height)

    def decoders_made(self) -> Int:
        """Hardware decoders created for this file (creating one takes ~30 ms: F-263)."""
        return self._state()[].made

    def take_decoder(mut self, mut other: VideoDecoder):
        """Take over the hardware decoder of `other` (F-263). This file's next sequence header decides whether it fits; if not it is
        destroyed there and one is made. `other` stays open and gets a decoder again when it next decodes. Nothing is taken from a
        file whose batch failed, from another CUDA context, or when this file has a decoder already: `other`'s is then destroyed."""
        var st = self._state()
        var o = other._state()
        if o[].broken or o[].cuctx != st[].cuctx or st[].decoder != 0 or st[].spare != 0:
            other.drop_decoder()
            return
        other._drop_parser()
        if o[].decoder != 0:
            st[].spare = o[].decoder
            st[].spare_lock = o[].lock
            st[].spare_shape = o[].shape.copy()
            o[].decoder = 0
            o[].lock = 0
        elif o[].spare != 0:                             # it never decoded: the one it was given itself goes on
            st[].spare = o[].spare
            st[].spare_lock = o[].spare_lock
            st[].spare_shape = o[].spare_shape.copy()
            o[].spare = 0
            o[].spare_lock = 0

    def drop_decoder(mut self):
        """Destroy the hardware decoder and keep the file open: the next `frames` makes another, or uses one it was given."""
        self._drop_parser()
        var st = self._state()
        try:
            with self.ctx.push_context():
                _drop_spare(st)
                if st[].decoder != 0:
                    _ = st[].destroy_decoder(st[].decoder)
                    st[].decoder = 0
                if st[].lock != 0:
                    _ = st[].lock_destroy(st[].lock)
                    st[].lock = 0
        except:
            pass
        st[].broken = False

    def _drop_parser(mut self):
        """Before the decoder goes: the parser's callbacks would reach for it. `frames` makes the next one."""
        if self._parser == 0:
            return
        try:
            with self.ctx.push_context():
                _ = self._state()[].destroy_parser(self._parser)
        except:
            pass
        self._parser = 0
        self._next = -1

    def codec_id(self) -> Int32:
        """The driver's number for this file's codec (cudaVideoCodec)."""
        return self._state()[].cuvid_codec

    def engines(self) -> Int:
        """How many of the card's NVDEC engines decode this file's codec (at least 1; 1 when the driver does not say). The CUDA context
        is current. One session runs on one engine; the driver places each new session."""
        var caps = _zeroed(_CAPS_SIZE)
        caps.unsafe_bitcast[Int32]()[0] = self._state()[].cuvid_codec
        caps.unsafe_bitcast[Int32]()[1] = _CHROMA_420
        var n = 1
        try:
            if _sym[_Fn1](self._state()[].cuvid, "cuvidGetDecoderCaps")(Int(caps)) == 0:
                n = max(Int(caps[_CAPS_ENGINES]), 1)
        except:
            pass
        caps.unsafe_free()
        return n

    def _state(self) -> _State:
        return ptr_at[_State](self._st)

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
        var pk = ptr_at[_Bytes](st[].pkt).unsafe_bitcast[Int]()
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
            raise fail(OMX_E_FAILED, "video: cuvidParseVideoData failed (CUresult " + String(rc) + ")")

    def _feed(mut self, s: Int, first: Bool) raises:
        var flags = _PKT_TIMESTAMP | _PKT_ENDOFPICTURE
        if first:
            flags |= _PKT_DISCONTINUITY
        # in the mapping: open_mp4_video checked offset + size <= the file's size, and the mapping covers the file
        var src = self._file.data + self.video.offset[s]
        var sz = self.video.size[s]
        if self.video.nal_length_size > 0:
            sample_to_annexb(src, sz, self.video.nal_length_size, self._annexb)
            self._send(Int(self._annexb.unsafe_ptr()), len(self._annexb), flags, self.video.pts[s])
            _ = len(self._annexb)
        else:
            self._send(src, sz, flags, self.video.pts[s])
        self.fed += 1

    def _flush(mut self) raises:
        """End of stream: the parser hands out every picture it still holds; the next feed starts at a keyframe."""
        self._send(0, 0, _PKT_ENDOFSTREAM, 0)
        self._new_parser()

    def _seek(mut self, key: Int) raises:
        """Start decoding at keyframe `key`: the sequence header (`av1C` for AV1, Annex-B `avcC`/`hvcC` VPS/SPS/PPS for
        H.264/HEVC) first, then the keyframe, on the same parser. For AV1 it is not marked as a discontinuity: the parser then
        hands out what it holds at once, and mapping a picture still being decoded waits for it, 0.03 ms a seek with nothing sent
        meanwhile (F-269); a sequence header and a keyframe start afresh without the mark. The parser may still hold up to
        _DISPLAY_DELAY pictures from before the seek; they come out later with their own timestamps, and a picture is only ever
        matched to a wanted frame by its timestamp, so a held picture cannot land in another frame's slot (pinned by
        tests/test_robot_frames_native.py::test_hidden_frames_equal_pyav: libaom's hidden alt-ref frames, seeks in every
        order). Recreating the parser per seek cost ~10% at 640x480, measured."""
        if self.video.nal_length_size > 0:
            if len(self.video.annexb_config) > 0:
                self._send(Int(self.video.annexb_config.unsafe_ptr()), len(self.video.annexb_config), _PKT_DISCONTINUITY,
                           self.video.pts[key])
                _ = len(self.video.annexb_config)
            self._feed(key, len(self.video.annexb_config) == 0)
        else:
            if len(self.video.config) > 0:
                self._send(Int(self.video.config.unsafe_ptr()), len(self.video.config), 0, self.video.pts[key])
                _ = len(self.video.config)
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
        # the sample each time needs (raises for NaN or past the end before anything is decoded), sorted by pts (plan.mojo)
        var want = want_frames(self.video, times)
        var w = self.width()
        var h = self.height()
        var out = self.ctx.enqueue_create_buffer[DType.uint8](max(n, 1) * 3 * w * h)
        if n == 0:
            return out^
        var slots = List[Int](capacity=n)
        for i in range(n):
            slots.append(i)
        with self.ctx.push_context():
            self.start(want^, slots, Int(out.unsafe_ptr()), n * 3 * w * h, w, h)
            while self.step():
                pass
        return out^

    def busy(self) -> Bool:
        """A batch is under way: `start` was called and `step` has not returned False or raised."""
        return self._at >= 0

    def start(mut self, var want: Wanted, slots: List[Int], dst: Int, dst_len: Int, w: Int, h: Int) raises:
        """Begin a batch (one at a time a decoder): the frame of request i (`want`, from `want_frames`) goes to slot `slots[i]` of the device memory `dst`
        (`dst_len` bytes of 3 x h x w frames), which must live until the batch ends. Then `step` until it returns False. Between two
        steps other decoders can be stepped (`frames_side_by_side`): the card decodes meanwhile. The CUDA context is current for both."""
        if self.busy():
            raise fail(OMX_E_ARG, "video: `" + self.video.path + "` is already in the middle of a batch")
        var st = self._state()
        st[].resized = False
        for k in range(len(want.slot)):
            want.slot[k] = slots[want.slot[k]]
        st[].filled = List[Bool](length=len(want.pts), fill=False)
        st[].out = dst
        st[].out_len = dst_len
        st[].frame_w = w
        st[].frame_h = h
        # decode order: the samples needed, each run started at the keyframe before it (the engine's plan)
        self._plan = seek_plan(self.video, want.need)
        st[].want_pts = want.pts.copy()
        st[].want_slot = want.slot.copy()
        self._at = 0
        if self._parser == 0:                  # a failed reset, or a decoder handed on, left the session without one
            try:
                self._new_parser()
            except e:
                self._end()
                raise e^

    def step(mut self) raises -> Bool:
        """Send the next sample of the batch, or finish it: False when every frame is in place (or on its way there on `ctx`'s stream)."""
        if not self.busy():
            return False
        var st = self._state()
        var k = self._at
        try:
            if k < len(self._plan.sample):
                var s = self._plan.sample[k]
                if self._plan.seek[k]:
                    if k > 0 and self.video.nal_length_size > 0:
                        self._flush()          # emit DPB-held reference pictures before starting the next H.264/HEVC GOP
                    self._seek(s)
                else:
                    self._feed(s, False)
                    self._next = s + 1
                self._at = k + 1
                return True
            self._flush()
            if _unmap_all(st) == 0:
                raise Error(st[].err)
        except e:
            var why = self.abandon()
            raise Error(String(e) + why)
        var n = len(st[].filled)
        var missing = 0
        for i in range(n):
            if not st[].filled[i]:
                missing += 1
        self._end()
        if missing > 0:
            st[].broken = True
            raise fail(OMX_E_FAILED, "video: " + String(missing) + " of " + String(n) + " frames were not produced by the decoder")
        return False

    def abandon(mut self, failed: Bool = True) -> String:
        """Give up the batch under way and leave nothing behind: no picture mapped, no wanted list, a fresh parser for the next batch.
        `failed`: this file's own batch went wrong, so its decoder is not handed on; False when another file's did.
        Returns what to add to the batch's error when the parser could not be made."""
        var st = self._state()
        st[].broken = st[].broken or (failed and not st[].resized)
        self._end()
        _ = _unmap_all(st)
        st[].err = String()
        try:
            self._new_parser()
        except e:
            return " (and the decoder could not be reset: " + String(e) + ")"
        return String()

    def _end(mut self):
        var st = self._state()
        st[].want_pts = List[Int]()
        st[].want_slot = List[Int]()
        st[].out = 0
        st[].out_len = 0
        self._plan = SeekPlan()
        self._at = -1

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
            var frame = 3 * self.height() * self.width()
            raise budget_fail("video: " + String(n) + " frames of 3 x " + String(self.height()) + " x " + String(self.width()) +
                              " need " + human_bytes(need) + " of device memory, " + human_bytes(budget) +
                              " can be used; ask for fewer frames a call", need, budget, budget // frame if frame > 0 else 0)

    def __del__(deinit self):
        _release(self.ctx, self._st, self._parser)


def _create_parser(st_addr: Int) raises -> Int:
    var st = ptr_at[_State](st_addr)
    var pp = _zeroed(_PARSER_SIZE)
    pp.unsafe_bitcast[Int32]()[0] = st[].cuvid_codec
    pp.unsafe_bitcast[UInt32]()[1] = 8                   # ulMaxNumDecodeSurfaces (the sequence callback's answer wins)
    pp.unsafe_bitcast[UInt32]()[2] = 0                   # ulClockRate: our timestamps pass through untouched
    pp.unsafe_bitcast[UInt32]()[3] = 0                   # ulErrorThreshold: never decode a corrupt picture
    pp.unsafe_bitcast[UInt32]()[4] = UInt32(_DISPLAY_DELAY)   # ulMaxDisplayDelay
    pp.unsafe_bitcast[Int]()[5] = st_addr                # pUserData
    var f1 = _on_sequence
    var f2 = _on_decode
    var f3 = _on_display
    pp.unsafe_bitcast[Int]()[6] = Pointer(to=f1).unsafe_bitcast[Int]()[]   # lifetime: ok (copies out the code address; f1 itself is not read later)
    pp.unsafe_bitcast[Int]()[7] = Pointer(to=f2).unsafe_bitcast[Int]()[]   # lifetime: ok
    pp.unsafe_bitcast[Int]()[8] = Pointer(to=f3).unsafe_bitcast[Int]()[]   # lifetime: ok
    var parser = Int(0)
    var rc = st[].create_parser(ptr_at[_IntOut](Int(Pointer(to=parser))), Int(pp))
    pp.unsafe_free()
    if rc != 0:
        raise fail(OMX_E_FAILED, "video: cuvidCreateVideoParser failed (CUresult " + String(rc) + ")")
    return parser


def _release(ctx: DeviceContext[], st_addr: Int, parser: Int):
    """Give back everything a session holds: mapped pictures, the parser, the decoder, the lock, the reused blocks and
    the heap state (with it the libnvcuvid handle). Nothing for address 0."""
    if st_addr == 0:
        return
    var st = ptr_at[_State](st_addr)
    try:
        with ctx.push_context():
            _ = _unmap_all(st)                    # pictures a failed batch left mapped
            if parser != 0:
                _ = st[].destroy_parser(parser)
            if st[].decoder != 0:
                _ = st[].destroy_decoder(st[].decoder)
            _drop_spare(st)
            if st[].lock != 0:
                _ = st[].lock_destroy(st[].lock)
    except:
        pass
    ptr_at[_Bytes](st[].proc).unsafe_free()
    ptr_at[_Bytes](st[].pkt).unsafe_free()
    _ = st.unsafe_take_pointee()
    st.unsafe_free()
