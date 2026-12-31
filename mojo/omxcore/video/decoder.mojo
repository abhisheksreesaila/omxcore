"""The engine's one decode path over any decoder (F-240, docs/design/robot-api.md 4.4, D-W08).

    var dec = FrameDecoder(path, ctx, "auto")         # "auto", "nvdec", or a registered decoder plugin's name ("dav1d")
    dec.name                                         # the decoder that runs
    var buf = dec.frames_within(times, budget)       # uint8 (N, 3, H, W) on `ctx` (a GPU, or the CPU context of a GPU-less process)

The engine keeps the MP4 container (mp4.mojo), the plan (plan.mojo: the samples each call needs, keyframe seeks, pts matching),
budgets and the YUV -> RGB conversion (convert.mojo). A decoder only turns packets into pictures:
  - `nvdec`, built in (nvdec.mojo): NVIDIA's decoder runs the plan inside its parser's callbacks and converts each mapped picture on
    the GPU as it is shown (its pipelining, 4 pictures mapped at once, is where its speed comes from, so it keeps them);
  - a decoder plugin (the `omx_decoder` table of include/omxcore_robot.h, e.g. plugins/dav1d): the engine sends the plan's packets
    (`send`), takes every picture out after each one (`receive` until OMX_DECODER_AGAIN), ends each run with `flush` and takes
    the pictures it still holds, and converts each wanted host picture: uploaded a few at a time and converted by the GPU kernel
    when the context is a GPU, converted at once on the CPU otherwise. The colour (matrix, range) comes from the stream's own header
    (colour.mojo), the same facts NVDEC reads, so every decoder's frames are the same bytes.

Choice (`choose_decoder`): "auto" is `nvdec` when the context is a GPU, NVDEC works and the card decodes the codec (a T4 has no AV1), else the first
registered decoder plugin (registration order: libraries in the scan's order) whose codecs hold the file's and that gives host
pictures and whose session opens (auto opens it at once; a plugin that cannot open, e.g. libdav1d missing, is skipped for the next,
and when none opens the first one's failure is raised); none is OMX_E_NO_GPU for AV1 (with the hint to build plugins/dav1d) or
OMX_E_UNSUPPORTED for another codec. A name picks that decoder or fails (OMX_E_PLUGIN: none of that name; OMX_E_UNSUPPORTED: not
the file's codec, or device pictures only); it opens on the first frames call.

A plugin is checked, not trusted (it is someone else's code): every status it returns must be one of the contract's (else
OMX_E_PLUGIN; the engine's own codes BUDGET / MISMATCH / HANDLE / STATE from a decoder are OMX_E_PLUGIN too), its message is copied
at once, every picture's layout, size and pitches (U and V of one pitch) are checked before a byte is read (the
first picture may set the size once, as NVDEC's sequence does, within the stream's largest; a later change is refused), a call
yields at most a few pictures more than the packets it sent (a decoder returning pictures forever is refused, one returning
OMX_DECODER_AGAIN forever is a call with frames missing: an error, never a hang of the engine's loop). Plane addresses are
trusted: the one thing the engine cannot check (as include/omxcore_robot.h says); the bytes it reads from them are exactly the
checked width, height and pitches cover. A failed call leaves the session closed; the next call opens a fresh one.
"""
from ..fdio import fd_of
from ..addr import ptr_at
from std.memory import Pointer, unsafe_memcpy
from std.memory.alloc import unsafe_alloc
from std.ffi import external_call
from std.math import ceildiv
from std.sys import CompilationTarget, size_of
from max.gpu.host import DeviceContext, DeviceBuffer
from ..gpu import gpu_available, gpu_budget, gpu_budget_override, GPU_USABLE_PERCENT, human_bytes
from ..gpu_age import old_gpu_note
from ..mapped import _Mapped, file_seek
from ..gpu_turn import gpu_turn, gpu_turn_down
from ..fan import ParTask, run_threads
from .mp4 import Mp4Video, open_mp4_video, CODEC_AV1
from .nvdec import VideoDecoder, nvdec_available, nvdec_lacks, lacks_message, NO_NVDEC_MESSAGE, RESIZED_MESSAGE
from .plan import want_frames, seek_plan, first_wanted, Wanted
from .convert import yuv420_to_rgb_kernel, yuv420_to_rgb_cpu, GPU_BLOCK
from .colour import stream_colour
from ..plugins import decoder_entries, decodes, DecoderEntry, CAP_HOST_OUTPUT, CAP_DEVICE_OUTPUT, CAP_THREAD_SAFE, NVDEC_CODECS, plugin_call_begin, plugin_call_end
from ..errors import (fail, coded, budget_fail, code_of, code_name, OMX_E_ARG, OMX_E_HANDLE, OMX_E_STATE, OMX_E_NO_GPU, OMX_E_IO, OMX_E_FORMAT,
                      OMX_E_UNSUPPORTED, OMX_E_FAILED, OMX_E_BUDGET, OMX_E_MISMATCH, OMX_E_PLUGIN)

comptime _ON_MAC = CompilationTarget.is_macos()
comptime CPU_DECODER_HINT = "build the Mac's decoder plugin: `bash plugins/videotoolbox/build.sh` (H.264, HEVC and AV1 through VideoToolbox), then decoder \"auto\" or \"videotoolbox\"" if _ON_MAC else "build a CPU decoder plugin: `bash plugins/dav1d/build.sh` (AV1 through libdav1d), then decoder \"auto\" or \"dav1d\""
comptime DECODER_AGAIN: Int32 = 1
comptime YUV_I420: Int32 = 0
comptime YUV_NV12: Int32 = 1
comptime PICTURE_SIZE = 96          # sizeof(omx_picture): width 0, height 8, on_device 16, device_id 24, plane 32/40/48,
comptime _PIC_W = 0                 #   pitch 56/64/72, layout 80, pts 88 (tests/c checks it with offsetof)
comptime _PIC_H = 8
comptime _PIC_ON_DEVICE = 16
comptime _PIC_PLANE = 32
comptime _PIC_PITCH = 56
comptime _PIC_LAYOUT = 80
comptime _PIC_PTS = 88
comptime _EXTRA_PICTURES = 8        # pictures a call may yield beyond the packets it sent before the plugin is refused
comptime _MAX_PITCH = 1 << 20

# the decoder table (omx_decoder: header 56 bytes, then codecs 56, open 64, send 72, receive 80, flush 88, close 96)
comptime _FnOpen = def(Int, Int, Int, Int64, Int64, Int64, Int64, Pointer[Int, MutAnyOrigin]) thin abi("C") -> Int32
comptime _FnSend = def(Int, Int, Int, Int64, Int64, Int32) thin abi("C") -> Int32
comptime _FnRecv = def(Int, Int, Pointer[UInt8, MutAnyOrigin]) thin abi("C") -> Int32
comptime _FnFlush = def(Int, Int) thin abi("C") -> Int32
comptime _FnClose = def(Int, Int) thin abi("C") -> Int32      # void in C: the register's value is never read
comptime _FnErr = def(Int) thin abi("C") -> Int


def cpu_context() raises -> DeviceContext[]:
    """MAX's CPU context (host memory), as the one context type the engine passes around. Since MAX 26.8 a context's type names its target, and a
    GPU build's `DeviceContext[]` refuses `api="cpu"`; the handle is the same either way, and code here asks `on_gpu(ctx)` before it launches
    a kernel."""
    var cpu = DeviceContext[_].CPU(api="cpu")
    comptime assert size_of[type_of(cpu)]() == size_of[DeviceContext[]](), "the CPU context is no longer the same handle"
    return Pointer(to=cpu).unsafe_bitcast[DeviceContext[]]()[].copy()


def engine_context() raises -> DeviceContext[]:
    """The context decoding runs on: the GPU when this process can use one, else MAX's CPU context (host memory)."""
    if gpu_available():
        return DeviceContext()
    return cpu_context()


def host_context() raises -> DeviceContext[]:
    """Where frames that end in host memory are made: on a Mac the CPU, as its decoders give host pictures, and taking the finished frames back
    from the GPU costs three times their conversion (F-282); elsewhere the engine's context. It does not touch the Mac's GPU, whose first
    context takes 15 to 25 ms (F-283)."""
    if _ON_MAC:                                            # (not `a if c else b`: Mojo then frees the context it returns)
        return cpu_context()
    return engine_context()


def on_gpu(ctx: DeviceContext[]) -> Bool:
    return ctx.api() != "cpu"


def memory_budget(ctx: DeviceContext[]) raises -> Int:
    """What one call's frames may hold at once on `ctx`: the engine's GPU budget (`gpu_budget`), or on the CPU context 90% of the
    host memory MAX reports free (MXFRAME_GPU_MEM_BUDGET applies to both, as tests use it)."""
    if on_gpu(ctx):
        return gpu_budget(ctx)
    var free = Int.MAX
    try:
        free = Int(ctx.get_memory_info()[0])
    except:
        pass
    var o = gpu_budget_override(0)
    if o >= 0:
        free = min(free, o)
    return free // 100 * GPU_USABLE_PERCENT


def _word(a: Int) -> Int:
    return Int(ptr_at[Pointer[Int64, MutUntrackedOrigin]](a)[])


def _fn[FT: TrivialRegisterPassable](addr: Int) -> FT:
    var a = addr
    return Pointer(to=a).unsafe_bitcast[FT]()[]   # lifetime: ok (read here, at once)


def _decoder_names(es: List[DecoderEntry]) -> String:
    var s = String()
    for i in range(len(es)):
        s += (", " if i > 0 else "") + es[i].name + " (" + (es[i].codecs if es[i].codecs.byte_length() > 0 else String("?")) + ")"
    return s if s.byte_length() > 0 else String("none")


def _host_plugins(codec: String) raises -> List[DecoderEntry]:
    """The decoder plugins "auto" may pick for `codec`, in registration order (a table, the codec, host pictures)."""
    var out = List[DecoderEntry]()
    for e in decoder_entries():
        if e.name != "nvdec" and e.table and decodes(e.codecs, codec) and e.caps & CAP_HOST_OUTPUT != 0:
            out.append(e.copy())
    return out^


def choose_decoder(choice: String, codec: String, ctx: DeviceContext[]) raises -> DecoderEntry:
    """The decoder that runs for a file of `codec` on `ctx` (the rules in the module's docstring)."""
    var es = decoder_entries()
    var want = choice if choice.byte_length() > 0 else String("auto")
    if want == "auto":
        var nv = decodes(NVDEC_CODECS, codec) and on_gpu(ctx) and nvdec_available()
        var lacks = nv and nvdec_lacks(codec, ctx)                         # the card has a decoder, but not for this codec (F-292)
        if nv and not lacks:
            for e in es:
                if e.name == "nvdec":
                    return e.copy()
        var hp = _host_plugins(codec)
        if len(hp) > 0:
            return hp[0].copy()
        if lacks:
            raise fail(OMX_E_UNSUPPORTED, lacks_message(codec) + ", and no CPU decoder plugin for it is registered (decoders: " + _decoder_names(es) + ")",
                       hint=String(CPU_DECODER_HINT) if codec == CODEC_AV1 else String("register an omx_decoder plugin for `") + codec + "`")
        if decodes(NVDEC_CODECS, codec):
            var hint = String(CPU_DECODER_HINT) if codec == CODEC_AV1 or _ON_MAC else (
                String("enable a CUDA GPU with NVDEC, or register an omx_decoder plugin for `") + codec + "`")
            raise fail(OMX_E_NO_GPU, NO_NVDEC_MESSAGE + old_gpu_note() + ", and no CPU decoder plugin for `" + codec + "` is registered (decoders: " +
                       _decoder_names(es) + ")", hint=hint)
        raise fail(OMX_E_UNSUPPORTED, "video codec `" + codec + "` is not supported: no registered decoder decodes it (decoders: " +
                   _decoder_names(es) + ")", hint="re-encode the video as AV1, H.264, or HEVC (e.g. ffmpeg -c:v libsvtav1 or libx264)")
    for e in es:
        if e.name != want:
            continue
        if want == "nvdec":
            if not on_gpu(ctx) or not nvdec_available():
                raise fail(OMX_E_NO_GPU, NO_NVDEC_MESSAGE + old_gpu_note() + " (decoder `nvdec` was asked for)", hint=CPU_DECODER_HINT)
            if nvdec_lacks(codec, ctx):
                raise fail(OMX_E_UNSUPPORTED, lacks_message(codec) + " (decoder `nvdec` was asked for)", hint=String(CPU_DECODER_HINT) if codec == CODEC_AV1 else String())
            return e.copy()
        if not e.table:
            raise fail(OMX_E_PLUGIN, "decoder `" + want + "` is registered without its function table (a header-only entry): the "
                       "engine cannot run it", hint="register an omx_decoder whose size covers the table")
        if not decodes(e.codecs, codec):
            raise fail(OMX_E_UNSUPPORTED, "decoder `" + want + "` does not decode `" + codec + "` (it decodes: " + e.codecs + ")")
        if e.caps & CAP_HOST_OUTPUT == 0:
            raise fail(OMX_E_UNSUPPORTED, "decoder `" + want + "` gives pictures in device memory only; the engine reads a plugin's "
                       "host pictures (OMX_CAP_HOST_OUTPUT) for now")
        return e.copy()
    raise fail(OMX_E_PLUGIN, "no decoder `" + want + "` is registered (decoders: " + _decoder_names(es) + ")",
               hint="decoder \"auto\" or \"nvdec\", or a plugin's name (`mx robot plugins` lists them; " + CPU_DECODER_HINT + ")")


def decoder_possible(choice: String, ctx: DeviceContext[]) raises:
    """Raises (before any file is opened) when no decoder can run for `choice` on `ctx`: "auto" with neither NVDEC (on a GPU) nor
    any registered decoder plugin that gives host pictures, or "nvdec" without NVDEC (OMX_E_NO_GPU, the hint naming plugins/dav1d);
    an unknown name (OMX_E_PLUGIN). Whether the chosen decoder takes the file's codec is known once the file is read."""
    var want = choice if choice.byte_length() > 0 else String("auto")
    if want == "nvdec" or want == "auto":
        if on_gpu(ctx) and nvdec_available():
            return
        if want == "nvdec":
            raise fail(OMX_E_NO_GPU, NO_NVDEC_MESSAGE + old_gpu_note() + " (decoder `nvdec` was asked for)", hint=CPU_DECODER_HINT)
        for e in decoder_entries():
            if e.name != "nvdec" and e.table and e.caps & CAP_HOST_OUTPUT != 0:
                return
        raise fail(OMX_E_NO_GPU, NO_NVDEC_MESSAGE + old_gpu_note() + ", and no CPU decoder plugin is registered", hint=CPU_DECODER_HINT)
    check_decoder_name(want)


def check_decoder_name(choice: String) raises:
    """Raises OMX_E_PLUGIN unless `choice` is "auto" or a registered decoder's name (a choice is checked when it is made)."""
    if choice == "auto" or choice.byte_length() == 0:
        return
    var es = decoder_entries()
    for e in es:
        if e.name == choice:
            return
    raise fail(OMX_E_PLUGIN, "no decoder `" + choice + "` is registered (decoders: " + _decoder_names(es) + ")",
               hint="decoder \"auto\" or \"nvdec\", or a plugin's name (`mx robot plugins` lists them; " + CPU_DECODER_HINT + ")")


# ---- a decoder plugin's session over one file -------------------------------------------------------------------------

def _c_text(p: Int, limit: Int) -> String:
    """A plugin's C string for a message: at most `limit` bytes, non-printable bytes as `?` ("" for NULL)."""
    if p == 0:
        return String()
    var b = ptr_at[Pointer[UInt8, MutUntrackedOrigin]](p)
    var out = List[UInt8]()
    var i = 0
    while i < limit and b[i] != 0:
        var c = b[i]
        out.append(c if c >= 32 and c < 127 else UInt8(63))
        i += 1
    return String(unsafe_from_utf8=Span(out))


struct PluginDecoder(Movable):
    """One video file decoded by a decoder plugin: the sample table, the mapped file, one plugin session (opened on first use)."""
    var video: Mp4Video
    var ctx: DeviceContext[]
    var name: String
    var _file: _Mapped
    var _desc: Int
    var _self: Int
    var _open: _FnOpen
    var _send: _FnSend
    var _recv: _FnRecv
    var _flush: _FnFlush
    var _close: _FnClose
    var _err: Int                   # last_error's address (0: the plugin gives no message)
    var safe: Bool                  # OMX_CAP_THREAD_SAFE: its sessions may run at the same time, each on one thread
    var busy: Bool                  # at work for `frames_side_by_side`: `OpenDecoders` leaves it alone
    var _session: Int
    var _opened: Bool
    var _codec: List[UInt8]         # the codec's NUL-terminated name, passed to open
    var _pic: Int                   # an omx_picture block the plugin writes (heap, PICTURE_SIZE bytes)
    var _w: Int                     # the pictures' size once one was seen (0 before)
    var _h: Int
    var _max_w: Int                 # the stream's largest picture (sequence header), 0 when unknown
    var _max_h: Int
    var _resized: Bool
    var bt709: Int
    var full: Int
    var _stage: Int                 # a device buffer for `_most` uploaded pictures (GPU context), heap, 0 until needed
    var _stage_len: Int
    var budget: Int              # what the next call may take on the device, its output included; -1: `memory_budget`
    var _batch: Int              # pictures held for one upload in this call
    var _held: List[UInt8]          # pictures taken from the plugin and not uploaded yet, each compact (GPU context)
    var _pend: List[_Pending]       # and what each becomes
    var _pics: Int                  # how many are held
    var seeks: Int
    var fed: Int
    var pictures: Int               # pictures received (all, wanted or not)

    def __init__(out self, path: String, ctx: DeviceContext[], entry: DecoderEntry, var video: Mp4Video) raises:
        self.video = video^
        self.ctx = ctx
        self.name = entry.name.copy()
        self._desc = entry.addr
        self._self = _word(entry.addr + 40)
        self._open = _fn[_FnOpen](_word(entry.addr + 64))
        self._send = _fn[_FnSend](_word(entry.addr + 72))
        self._recv = _fn[_FnRecv](_word(entry.addr + 80))
        self._flush = _fn[_FnFlush](_word(entry.addr + 88))
        self._close = _fn[_FnClose](_word(entry.addr + 96))
        self._err = _word(entry.addr + 48)
        self.safe = entry.caps & CAP_THREAD_SAFE != 0
        self.busy = False
        self._session = 0
        self._opened = False
        self._codec = List[UInt8]()
        for b in self.video.codec.as_bytes():
            self._codec.append(b)
        self._codec.append(0)
        self._w = 0
        self._h = 0
        self._resized = False
        self.seeks = 0
        self.fed = 0
        self.pictures = 0
        self._stage = 0
        self._stage_len = 0
        self._batch = 1
        self.budget = -1
        self._held = List[UInt8]()
        self._pend = List[_Pending]()
        self._pics = 0
        self._pic = 0
        if self.video.samples() == 0:
            raise fail(OMX_E_FORMAT, "`" + path + "`: the video track has no frames")
        var f = open(path, "r")
        var size = file_seek(fd_of(f), 0, 2)
        if size < self.video.file_size:
            f^.close()
            raise fail(OMX_E_IO, "`" + path + "` became shorter while it was opened (" + String(size) + " bytes)")
        self._file = _Mapped(fd_of(f), 0, size, path)
        f^.close()
        # the colour (and the largest picture) the stream states: av1C's sequence header, else the first keyframe's
        var col = stream_colour(self.video, self._file.data)
        if col.found and (col.bit_depth != 8 or col.mono or not col.subsampled):
            raise fail(OMX_E_UNSUPPORTED, "video: only 8-bit 4:2:0 video is supported (bit depth " + String(col.bit_depth) + ")")
        self.bt709 = col.bt709
        self.full = col.full
        self._max_w = col.max_w
        self._max_h = col.max_h
        self._pic = Int(unsafe_alloc[UInt8](PICTURE_SIZE))

    def __del__(deinit self):
        self.drop_session()
        if self._pic != 0:
            ptr_at[Pointer[UInt8, MutAnyOrigin]](self._pic).unsafe_free()

    def drop_session(mut self):
        """Close the plugin's session and free what a call keeps for the next one. The file stays open: the next call opens a session."""
        if self._opened:
            var token = 0
            try:
                token = plugin_call_begin(self._desc)          # (F-238: one thread at a time in a plugin without OMX_CAP_THREAD_SAFE)
            except:
                token = 0
            with gpu_turn_down():                              # (F-280: the plugin's code runs without the turn on the GPU)
                self._reset()
            plugin_call_end(token)
        self._held = List[UInt8]()
        self._drop_stage()

    def use(mut self, ctx: DeviceContext[]) raises:
        """Give the next frames on `ctx`: the GPU, or the CPU."""
        if on_gpu(ctx) != on_gpu(self.ctx) or (on_gpu(ctx) and ctx.id() != self.ctx.id()):
            self._drop_stage()
            self._held = List[UInt8]()
            self.ctx = ctx

    def _drop_stage(mut self):
        if self._stage == 0:
            return
        with gpu_turn():
            try:
                self.ctx.synchronize()                    # a conversion may still read it (a failed call's, too)
            except:
                pass
            _free_stage(self._stage)
        self._stage = 0
        self._stage_len = 0

    def width(self) -> Int:
        return self._w if self._w > 0 else self.video.width

    def height(self) -> Int:
        return self._h if self._h > 0 else self.video.height

    def resized(self) -> Bool:
        return self._resized

    # -- calls into the plugin, each status checked --

    def _status(self, rc: Int32, call: String, top: Int32) raises:
        """Raises for a failing status (the plugin's code and message) or one outside the contract (OMX_E_PLUGIN)."""
        if rc >= 0 and rc <= top:
            return
        if rc > top or rc < -11:
            raise fail(OMX_E_PLUGIN, "decoder `" + self.name + "`: " + call + " returned " + String(rc) + ", not a status of the decoder "
                       "contract (OMX_OK, " + (String("OMX_DECODER_AGAIN, ") if top > 0 else String()) + "or a negative OMX_E_* code): refused")
        var msg = String()
        if self._err != 0:
            msg = _c_text(_fn[_FnErr](self._err)(self._self), 4096)
        if rc == OMX_E_HANDLE or rc == OMX_E_STATE or rc == OMX_E_BUDGET or rc == OMX_E_MISMATCH:
            # codes the engine gives for its own handles, budgets, models and plugins: a decoder's failure is OMX_E_PLUGIN then
            # (an OMX_E_BUDGET from it would claim omx_last_error_budget's numbers, which it never set)
            raise fail(OMX_E_PLUGIN, "decoder `" + self.name + "`: " + call + " failed with " + code_name(rc) + ", a code outside "
                       "the decoder contract" + (String(": ") + msg if msg.byte_length() > 0 else String()) + " (`" + self.video.path + "`)")
        raise fail(rc, "decoder `" + self.name + "`: " + call + " failed" + (String(": ") + msg if msg.byte_length() > 0 else String()) +
                   " (`" + self.video.path + "`)")

    def _ensure_open(mut self) raises:
        if self._opened:
            return
        var s = Int(0)
        var cfg = Int(self.video.config.unsafe_ptr()) if len(self.video.config) > 0 else 0
        var rc = self._open(self._self, Int(self._codec.unsafe_ptr()), cfg, Int64(len(self.video.config)), Int64(self.video.width),
                            Int64(self.video.height), Int64(-1), ptr_at[Pointer[Int, MutAnyOrigin]](Int(Pointer(to=s))))
        _ = len(self._codec)                                  # the name and config are read during the call
        self._status(rc, "open", 0)
        self._session = s
        self._opened = True

    def open_now(mut self) raises:
        """Open the plugin's session now (under its guard), not on the first frames call: "auto" learns here whether this decoder
        can run (a plugin whose library is missing fails its open) and moves on to the next one if not."""
        var token = plugin_call_begin(self._desc)
        try:
            with gpu_turn_down():
                self._ensure_open()
        except e:
            plugin_call_end(token)
            raise e^
        plugin_call_end(token)

    def _reset(mut self):
        """After a failure: close the session (the next call opens a fresh one)."""
        if self._opened:
            _ = self._close(self._self, self._session)
        self._opened = False
        self._session = 0
        self._pend.clear()
        self._pics = 0

    def frames(mut self, times: List[Float64]) raises -> DeviceBuffer[DType.uint8]:
        """The plugin's mutex held around the whole batch (open, send, receive, flush, and a reset's close inside it): a plugin
        without OMX_CAP_THREAD_SAFE is called by one thread at a time (F-238)."""
        var token = plugin_call_begin(self._desc)
        try:
            var out = self._frames(times)
            self.budget = -1
            plugin_call_end(token)
            return out^
        except e:
            self.budget = -1
            plugin_call_end(token)
            raise e^

    def _frames(mut self, times: List[Float64]) raises -> DeviceBuffer[DType.uint8]:
        """As `VideoDecoder.frames`: uint8 (N, 3, H, W) on `ctx` in the order asked, at the size width() / height() give before the
        call; RESIZED_MESSAGE (and `resized()`) when the first pictures show another size than the file states."""
        var n = len(times)
        self._resized = False
        var want = want_frames(self.video, times)
        var w = self.width()
        var h = self.height()
        var frame = 3 * w * h
        var spare = (self.budget if self.budget >= 0 else memory_budget(self.ctx)) - n * frame if on_gpu(self.ctx) else 0
        self._plan_batch(n, spare, w, h)
        var out = self.ctx.enqueue_create_buffer[DType.uint8](max(n, 1) * frame)
        if n == 0:
            return out^
        try:
            with gpu_turn_down():
                self.frames_to(Int(out.unsafe_ptr()), want, w, h)
        except e:
            _ = out^                                              # (named here: Mojo would free it on entry to this branch, F-281)
            raise e^
        return out^

    def _plan_batch(mut self, n: Int, spare: Int, w: Int, h: Int):
        """How many pictures go up together in a call for `n` frames: no more than the call, or `spare` bytes of device memory, have room for."""
        if not on_gpu(self.ctx):
            return
        self._batch = max(min(min(n, _most_held(w, h)), spare // _packed(w, h)), 1)
        if self._stage_len > max(spare, self._batch * _packed(w, h)):      # an earlier call's, larger than this one leaves room for
            self._drop_stage()

    def frames_beside(mut self, dst: Int, var want: Wanted, slots: List[Int], w: Int, h: Int, spare: Int) raises:
        """The wanted pictures, `w` x `h`, into the frames at address `dst`: the i-th time's becomes frame `slots[i]`. For one of several
        threads, each with a decoder of its own."""
        if self._w > 0 and (self._w != w or self._h != h):
            self._resized = True
            raise fail(OMX_E_ARG, RESIZED_MESSAGE)
        self._resized = False
        for k in range(len(want.slot)):
            want.slot[k] = slots[want.slot[k]]
        var token = plugin_call_begin(self._desc)
        try:
            self._plan_batch(len(slots), spare, w, h)
            self.frames_to(dst, want, w, h)
        except e:
            self._drop_stage()
            plugin_call_end(token)
            raise e^
        self._drop_stage()                                        # (one for each decoder kept would add up)
        plugin_call_end(token)

    def frames_to(mut self, dst: Int, want: Wanted, w: Int, h: Int) raises:
        """Decode, and convert each wanted picture into frame `want.slot` of the frames at address `dst`. Takes the turn on the GPU for
        its own calls only: the plugin runs without it (F-280)."""
        var n = len(want.slot)
        var filled = List[Bool](length=n, fill=False)            # by place in `want`
        var plan = seek_plan(self.video, want.need)
        var sent = 0
        var got = 0
        try:
            self._ensure_open()
            for k in range(len(plan.sample)):
                var s = plan.sample[k]
                if plan.seek[k]:
                    if k > 0:                                     # end the run: its held pictures may be wanted
                        self._status(self._flush(self._self, self._session), "flush", 0)
                        got = self._drain(want, filled, dst, w, h, sent, got)
                    self.seeks += 1
                # in the mapping: open_mp4_video checked offset + size <= the file's size, and the mapping covers the file
                var rc = self._send(self._self, self._session, self._file.data + self.video.offset[s], Int64(self.video.size[s]),
                                    Int64(self.video.pts[s]), Int32(1 if self.video.key[s] else 0))
                self._status(rc, "send", 0)
                sent += 1
                self.fed += 1
                got = self._drain(want, filled, dst, w, h, sent, got)
            self._status(self._flush(self._self, self._session), "flush", 0)
            got = self._drain(want, filled, dst, w, h, sent, got)
            if on_gpu(self.ctx):
                with gpu_turn():
                    self._upload(w, h)
                    self.ctx.synchronize()                        # the uploads and conversions are done
        except e:
            self._reset()
            if on_gpu(self.ctx):
                with gpu_turn():
                    try:
                        self.ctx.synchronize()                    # conversions already started write into `dst`, which the caller frees
                    except:
                        pass
            raise e^
        var missing = 0
        for ok in filled:
            missing += Int(not ok)
        if missing > 0:
            raise fail(OMX_E_PLUGIN, "decoder `" + self.name + "`: " + String(missing) + " of " + String(n) + " frames were not produced (" +
                       String(sent) + " packets sent, " + String(got) + " pictures received) from `" + self.video.path + "`")

    def _drain(mut self, want: Wanted, mut filled: List[Bool], base: Int, w: Int, h: Int, sent: Int,
               got0: Int) raises -> Int:
        """Every picture the plugin has now (receive until OMX_DECODER_AGAIN), each wanted one converted into its slots."""
        var got = got0
        var pic = ptr_at[Pointer[UInt8, MutAnyOrigin]](self._pic)
        while True:
            for i in range(PICTURE_SIZE):
                pic[i] = 0
            var rc = self._recv(self._self, self._session, pic)
            self._status(rc, "receive", DECODER_AGAIN)
            if rc == DECODER_AGAIN:
                return got
            got += 1
            self.pictures += 1
            if got > sent + _EXTRA_PICTURES:
                raise fail(OMX_E_PLUGIN, "decoder `" + self.name + "` returned " + String(got) + " pictures for " + String(sent) +
                           " packets: refused (a decoder returns one picture a packet at most, and OMX_DECODER_AGAIN when it has none)")
            var pts = Int((pic + _PIC_PTS).unsafe_bitcast[Int64]()[])
            var k = first_wanted(want.pts, pts)
            self._check_picture(pic, w, h)                    # every picture, wanted or not: a size change is seen at once
            if k < 0:
                continue
            var frame = 3 * w * h
            var gpu = on_gpu(self.ctx)
            if gpu:
                self._hold(pic, w, h)
            while k < len(want.pts) and want.pts[k] == pts:
                var slot = want.slot[k]
                var dst = base + slot * frame
                if gpu:
                    self._pend.append(_Pending(self._pics - 1, dst, (pic + _PIC_LAYOUT).unsafe_bitcast[Int32]()[] == YUV_NV12))
                else:
                    self._convert(pic, dst, w, h)
                filled[k] = True
                k += 1
            if gpu and self._pics == self._batch:
                with gpu_turn():
                    self._upload(w, h)

    def _check_picture(mut self, pic: Pointer[UInt8, MutAnyOrigin], w: Int, h: Int) raises:
        var pw = Int((pic + _PIC_W).unsafe_bitcast[Int64]()[])
        var ph = Int((pic + _PIC_H).unsafe_bitcast[Int64]()[])
        var who = "decoder `" + self.name + "` "
        if (pic + _PIC_ON_DEVICE).unsafe_bitcast[Int32]()[] != 0:
            raise fail(OMX_E_PLUGIN, who + "returned a picture in device memory: the engine reads a plugin's host pictures for now")
        var layout = (pic + _PIC_LAYOUT).unsafe_bitcast[Int32]()[]
        if layout != YUV_I420 and layout != YUV_NV12:
            raise fail(OMX_E_PLUGIN, who + "returned a picture of layout " + String(layout) + " (OMX_YUV_I420 0 or OMX_YUV_NV12 1): refused")
        if pw < 1 or ph < 1 or pw > 8192 or ph > 8192 or (self._max_w > 0 and (pw > self._max_w or ph > self._max_h)):
            raise fail(OMX_E_PLUGIN, who + "returned a " + String(pw) + "x" + String(ph) + " picture; the stream's pictures are at most " +
                       (String(self._max_w) + "x" + String(self._max_h) if self._max_w > 0 else String("8192x8192")) + ": refused")
        if pw != w or ph != h:
            if self._w == 0:                                  # the first picture sets the size, once (as NVDEC's sequence does)
                self._w = pw
                self._h = ph
                self._resized = True
                raise fail(OMX_E_ARG, RESIZED_MESSAGE + " (" + String(pw) + "x" + String(ph) + ", not " + String(w) + "x" + String(h) +
                           "): re-read width() / height() and ask again")
            else:
                raise fail(OMX_E_UNSUPPORTED, "video: the picture size changes inside the file (" + String(self._w) + "x" + String(self._h) +
                           " to " + String(pw) + "x" + String(ph) + ", decoder `" + self.name + "`)")
        self._w = pw
        self._h = ph
        var cw = (pw + 1) // 2
        var p = (pic + _PIC_PLANE).unsafe_bitcast[Int]()
        var q = (pic + _PIC_PITCH).unsafe_bitcast[Int64]()
        var need_c = cw if layout == YUV_I420 else 2 * cw
        if p[0] == 0 or p[1] == 0 or (layout == YUV_I420 and p[2] == 0):
            raise fail(OMX_E_PLUGIN, who + "returned a picture with a NULL plane: refused")
        if Int(q[0]) < pw or Int(q[1]) < need_c or (layout == YUV_I420 and Int(q[2]) < need_c) or Int(q[0]) > _MAX_PITCH or \
           Int(q[1]) > _MAX_PITCH or (layout == YUV_I420 and Int(q[2]) > _MAX_PITCH):
            raise fail(OMX_E_PLUGIN, who + "returned a " + String(pw) + "x" + String(ph) + " picture with pitches " + String(q[0]) + ", " +
                       String(q[1]) + ", " + String(q[2]) + " (bytes a row; at least " + String(pw) + " and " + String(need_c) + "): refused")
        # both converters read U and V with one chroma pitch (the CPU's and the GPU kernel's), so a pair that differs is refused
        # here, before a byte is read or uploaded (reading V with U's wider pitch ran past the plane: F-240 review)
        if layout == YUV_I420 and q[2] != q[1]:
            raise fail(OMX_E_PLUGIN, who + "returned U and V planes of different pitches (" + String(q[1]) + ", " + String(q[2]) +
                       "): refused")

    def _convert(self, pic: Pointer[UInt8, MutAnyOrigin], dst: Int, w: Int, h: Int):
        """One checked host picture to planar RGB at `dst`, on the CPU."""
        var p = (pic + _PIC_PLANE).unsafe_bitcast[Int]()
        var q = (pic + _PIC_PITCH).unsafe_bitcast[Int64]()
        var nv12 = (pic + _PIC_LAYOUT).unsafe_bitcast[Int32]()[] == YUV_NV12
        yuv420_to_rgb_cpu(p[0], Int(q[0]), p[1], p[1] + 1 if nv12 else p[2], Int(q[1]), 2 if nv12 else 1, dst, w, h,
                          self.bt709 != 0, self.full != 0)

    def _hold(mut self, pic: Pointer[UInt8, MutAnyOrigin], w: Int, h: Int):
        """Copy one checked picture, its rows packed, behind those held for the next upload. An upload is a round trip on some
        platforms (Metal waits for the copy: 200 us a plane), so pictures go up together (F-253)."""
        var p = (pic + _PIC_PLANE).unsafe_bitcast[Int]()
        var q = (pic + _PIC_PITCH).unsafe_bitcast[Int64]()
        var one = _packed(w, h)
        if len(self._held) < one * self._batch:
            self._held.resize(one * self._batch, 0)
        var at = Int(self._held.unsafe_ptr()) + self._pics * one
        var ch = (h + 1) // 2
        var cw = (w + 1) // 2
        _pack_rows(at, p[0], Int(q[0]), w, h)
        if (pic + _PIC_LAYOUT).unsafe_bitcast[Int32]()[] == YUV_NV12:
            _pack_rows(at + w * h, p[1], Int(q[1]), 2 * cw, ch)
        else:
            _pack_rows(at + w * h, p[1], Int(q[1]), cw, ch)
            _pack_rows(at + w * h + cw * ch, p[2], Int(q[2]), cw, ch)
        _ = len(self._held)
        self._pics += 1

    def _upload(mut self, w: Int, h: Int) raises:
        """The held pictures to the GPU in one copy, then a conversion for each frame made of them, on the same stream: the next copy
        into the staging buffer is ordered after them, and a copy from host memory returns once the bytes are taken."""
        if self._pics == 0:
            return
        var one = _packed(w, h)
        var total = one * self._batch
        if total > self._stage_len:
            if self._stage != 0:
                self.ctx.synchronize()                    # a kernel enqueued earlier may still read the old staging buffer
            _free_stage(self._stage)
            self._stage = 0
            self._stage_len = 0
            var mem = unsafe_alloc[DeviceBuffer[DType.uint8]](1)
            mem.unsafe_write(self.ctx.enqueue_create_buffer[DType.uint8](total))
            self._stage = Int(mem)
            self._stage_len = total
        ref stage = ptr_at[Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin]](self._stage)[]
        self.ctx.enqueue_copy(dst_buf=stage.create_sub_buffer[DType.uint8](0, self._pics * one), src_ptr=self._held.unsafe_ptr())
        var cw = (w + 1) // 2
        var ch = (h + 1) // 2
        for x in self._pend:
            var y = Int(stage.unsafe_ptr()) + x.pic * one
            var u = y + w * h
            self.ctx.enqueue_function[yuv420_to_rgb_kernel](
                Int64(y), Int64(w), Int64(u), Int64(u + 1 if x.nv12 else u + cw * ch), Int64(2 * cw if x.nv12 else cw), Int64(2 if x.nv12 else 1),
                Int64(x.dst), Int64(w), Int64(h), Int64(self.bt709), Int64(self.full), grid_dim=ceildiv(w * h, GPU_BLOCK), block_dim=GPU_BLOCK)
        self._pend.clear()
        self._pics = 0


@fieldwise_init
struct _Pending(Copyable, Movable):
    """A frame to make from a held picture."""
    var pic: Int
    var dst: Int            # device address
    var nv12: Bool


comptime _HELD_BYTES = 32 << 20     # what a plugin's decoder holds back for one upload, at most (and 16 pictures)


def _packed(w: Int, h: Int) -> Int:
    return w * h + 2 * ((w + 1) // 2) * ((h + 1) // 2)


def _most_held(w: Int, h: Int) -> Int:
    return min(max(_HELD_BYTES // _packed(w, h), 1), 16)


def _pack_rows(dst: Int, src: Int, pitch: Int, w: Int, h: Int):
    """`h` rows of `w` bytes, `pitch` apart at `src`, side by side at `dst`."""
    var d = ptr_at[Pointer[UInt8, MutAnyOrigin]](dst)
    var s = ptr_at[Pointer[UInt8, MutAnyOrigin]](src)
    if pitch == w:
        unsafe_memcpy(dest=d, src=s, count=w * h)
        return
    for y in range(h):
        unsafe_memcpy(dest=d + y * w, src=s + y * pitch, count=w)


def _free_stage(addr: Int):
    if addr == 0:
        return
    var p = ptr_at[Pointer[DeviceBuffer[DType.uint8], MutAnyOrigin]](addr)
    _ = p.unsafe_take_pointee()
    p.unsafe_free()



# ---- one file, whichever decoder runs ----------------------------------------------------------------------------------

struct FrameDecoder(Movable):
    """One video file opened for decoding by the chosen decoder (`name`): the built-in NVDEC session, or a decoder plugin's."""
    var name: String
    var ctx: DeviceContext[]
    var _cname: List[UInt8]         # `name`, NUL-terminated (omx_video_decoder hands out its address)
    var _nv: Int                    # a heap VideoDecoder, or 0
    var _pl: Int                    # a heap PluginDecoder, or 0

    def __init__(out self, path: String, ctx: DeviceContext[], choice: String = "auto") raises:
        self.ctx = ctx
        self._cname = List[UInt8]()
        self._nv = 0
        self._pl = 0
        var want = choice if choice.byte_length() > 0 else String("auto")
        if want == "nvdec":                                   # NVDEC as before: it opens the file itself
            decoder_possible(want, ctx)                       # the codec is checked once the file is open
            self.name = String("nvdec")
            self._nv = _new_nvdec(path, ctx)
            return
        var video = open_mp4_video(path)                       # refuses a sample table that points past the file
        var codec = video.codec.copy()
        var e = choose_decoder(want, codec, ctx)
        self.name = e.name.copy()
        if e.name == "nvdec":
            self._nv = _new_nvdec(path, ctx)
            return
        var mem = unsafe_alloc[PluginDecoder](1)
        try:
            mem.unsafe_write(PluginDecoder(path, ctx, e, video^))
        except err:
            mem.unsafe_free()
            raise err^
        self._pl = Int(mem)
        if want != "auto":
            return                                            # a decoder by name opens on its first call, and its failure is the answer
        # "auto": a plugin whose session does not open (libdav1d missing, say) is skipped for the next one that decodes the codec
        # (D-W240-8); when none opens, the first one's failure is raised
        var cands = _host_plugins(codec)
        var i = 0
        while i < len(cands) and cands[i].name != e.name:
            i += 1
        var first = String()
        while True:
            try:
                mem[].open_now()
                return
            except err:
                if first.byte_length() == 0:
                    first = String(err)
            i += 1
            _ = mem.unsafe_take_pointee()
            self._pl = 0
            if i >= len(cands):
                mem.unsafe_free()
                raise Error(first)
            try:
                mem.unsafe_write(PluginDecoder(path, ctx, cands[i], open_mp4_video(path)))
            except err:
                mem.unsafe_free()
                raise err^
            self._pl = Int(mem)
            self.name = cands[i].name.copy()

    def __del__(deinit self):
        if self._nv != 0:
            var p = ptr_at[Pointer[VideoDecoder, MutAnyOrigin]](self._nv)
            _ = p.unsafe_take_pointee()
            p.unsafe_free()
        if self._pl != 0:
            var p = ptr_at[Pointer[PluginDecoder, MutAnyOrigin]](self._pl)
            _ = p.unsafe_take_pointee()
            p.unsafe_free()

    def decoders_made(self) -> Int:
        """Hardware decoders created behind this file (`VideoDecoder.decoders_made`); 0 for a plugin's decoder."""
        return self._n()[].decoders_made() if self._nv != 0 else 0

    def c_name(mut self) -> Int:
        """The decoder's name as a NUL-terminated C string, valid while this decoder lives."""
        if len(self._cname) == 0:
            for b in self.name.as_bytes():
                self._cname.append(b)
            self._cname.append(0)
        return Int(self._cname.unsafe_ptr())

    def _n(self) -> Pointer[VideoDecoder, MutAnyOrigin]:
        return ptr_at[Pointer[VideoDecoder, MutAnyOrigin]](self._nv)

    def _p(self) -> Pointer[PluginDecoder, MutAnyOrigin]:
        return ptr_at[Pointer[PluginDecoder, MutAnyOrigin]](self._pl)

    def width(self) -> Int:
        return self._n()[].width() if self._nv != 0 else self._p()[].width()

    def height(self) -> Int:
        return self._n()[].height() if self._nv != 0 else self._p()[].height()

    def resized(self) -> Bool:
        return self._n()[].resized() if self._nv != 0 else self._p()[].resized()

    def use(mut self, ctx: DeviceContext[]) raises:
        """Give the next frames on `ctx`. NVDEC's are always on the GPU it was opened on: another context is refused."""
        if self._pl != 0:
            self._p()[].use(ctx)
            self.ctx = self._p()[].ctx                    # (it keeps its own for another context on the same GPU)
        elif not on_gpu(ctx) or ctx.id() != self.ctx.id():
            raise fail(OMX_E_ARG, "this file's decoder is NVDEC on GPU " + String(self.ctx.id()) + ", where its frames are, and the call asks for them on " +
                       (("GPU " + String(ctx.id())) if on_gpu(ctx) else String("the CPU")),
                       hint="ask on that GPU's context, open the dataset again for another one, or name a decoder plugin")

    def is_nvdec(self) -> Bool:
        return self._nv != 0

    def busy(self) -> Bool:
        """In the middle of a batch (`VideoDecoder.start`)."""
        return self._n()[].busy() if self._nv != 0 else self._p()[].busy

    def seeks(self) -> Int:
        return self._n()[].seeks if self._nv != 0 else self._p()[].seeks

    def fed(self) -> Int:
        return self._n()[].fed if self._nv != 0 else self._p()[].fed

    def samples(self) -> Int:
        return self._n()[].video.samples() if self._nv != 0 else self._p()[].video.samples()

    def duration(self) -> Float64:
        """Seconds until the last frame's interval ends (the latest time `frames` accepts)."""
        if self._nv != 0:
            return self._n()[].video.seconds(self._n()[].video.end)
        return self._p()[].video.seconds(self._p()[].video.end)

    def played_at(self, t: Float64) raises -> Int:
        return self._n()[].video.played_at(t) if self._nv != 0 else self._p()[].video.played_at(t)

    def set_path(mut self, path: String):
        """The path messages name (the dataset's, before links were resolved)."""
        if self._nv != 0:
            self._n()[].video.path = path
        else:
            self._p()[].video.path = path

    def frames(mut self, times: List[Float64]) raises -> DeviceBuffer[DType.uint8]:
        if self._nv != 0:
            return self._n()[].frames(times)
        return self._p()[].frames(times)

    def frames_within(mut self, times: List[Float64], budget: Int) raises -> DeviceBuffer[DType.uint8]:
        """`frames`, refusing an output past `budget` bytes before allocating it, and asking again once (with the same check) when
        the first call learns the real picture size (RESIZED_MESSAGE)."""
        self._within(len(times), budget)
        if self._nv == 0:
            self._p()[].budget = budget
        try:
            return self.frames(times)
        except e:
            if not self.resized():
                raise e^
        self._within(len(times), budget)
        if self._nv == 0:
            self._p()[].budget = budget
        return self.frames(times)

    def _within(self, n: Int, budget: Int) raises:
        var need = n * 3 * self.height() * self.width()
        if need > budget:
            var frame = 3 * self.height() * self.width()
            raise budget_fail("video: " + String(n) + " frames of 3 x " + String(self.height()) + " x " + String(self.width()) +
                              " need " + human_bytes(need) + " of " + (String("device") if on_gpu(self.ctx) else String("host")) +
                              " memory, " + human_bytes(budget) + " can be used; ask for fewer frames a call", need, budget,
                              budget // frame if frame > 0 else 0)


comptime MAX_OPEN_FILES = 512            # files (one split over 4 engines counts 4 times, F-276) an OpenDecoders keeps mapped, with their sample tables read ...
comptime MAX_OPEN_SAMPLES = 4_000_000    # ... and the samples in those tables (~40 bytes of host memory each)


struct OpenDecoders(Movable, Sized):
    """The video files a dataset or a loader decodes from. At most `limit` have a decoder at once (`len`). One more file takes over
    the NVDEC decoder of the least recently used file with the same codec and size: creating one takes ~30 ms, so a call over more
    files than `limit` would otherwise pay that for every file (F-263). A file that gave its decoder away stays open (mapped, its
    sample table read; no GPU memory), up to MAX_OPEN_FILES. A plugin's session is closed: whether it is used again is the plugin's affair.
    A pointer it returns is good until the next `find` or `keep`."""
    var limit: Int
    var _paths: List[String]
    var _part: List[Int]         # a file decoded by several decoders at once is open once for each (0, 1, ...)
    var _dec: List[Int]          # heap FrameDecoders
    var _used: List[Int]         # when each was last asked for
    var _live: List[Bool]        # has a decoder, or gets one when it first decodes
    var _tick: Int
    var _made: Int               # NVDEC decoders created for files closed since
    var _codecs: List[Int32]     # the codecs the driver was asked about, and
    var _engines: List[Int]      # how many NVDEC engines decode each

    def __init__(out self, limit: Int):
        self.limit = limit
        self._paths = List[String]()
        self._part = List[Int]()
        self._dec = List[Int]()
        self._used = List[Int]()
        self._live = List[Bool]()
        self._tick = 0
        self._made = 0
        self._codecs = List[Int32]()
        self._engines = List[Int]()

    def engines(mut self, d: FrameDecoder) -> Int:
        """How many NVDEC engines decode `d`'s codec (`VideoDecoder.engines`), asked once: the driver takes ~10 ms to answer."""
        var codec = d._n()[].codec_id()
        for i in range(len(self._codecs)):
            if self._codecs[i] == codec:
                return self._engines[i]
        self._codecs.append(codec)
        self._engines.append(d._n()[].engines())
        return self._engines[len(self._engines) - 1]

    def __del__(deinit self):
        for i in range(len(self._dec)):
            _free_decoder(self._dec[i])

    def __len__(self) -> Int:
        """The files with a decoder."""
        var n = 0
        for i in range(len(self._live)):
            n += Int(self._live[i])
        return n

    def made(self) -> Int:
        """NVDEC decoders created so far."""
        var n = self._made
        for i in range(len(self._dec)):
            n += _decoder_at(self._dec[i])[].decoders_made()
        return n

    def find(mut self, path: String, part: Int = 0) -> Optional[Pointer[FrameDecoder, MutAnyOrigin]]:
        """The open file `path`, ready to decode."""
        self._tick += 1
        for i in range(len(self._paths)):
            if self._part[i] == part and self._paths[i] == path:
                var p = _decoder_at(self._dec[i])
                self._used[i] = self._tick
                if not self._live[i]:
                    self._make_room(p[])
                    self._live[i] = True
                return p
        return None

    def keep(mut self, path: String, var dec: FrameDecoder, part: Int = 0) -> Pointer[FrameDecoder, MutAnyOrigin]:
        """Keep `dec`, just opened for `path` (which messages then name)."""
        self._make_room(dec)
        var samples = dec.samples()
        for i in range(len(self._dec)):
            samples += _decoder_at(self._dec[i])[].samples()
        while len(self._dec) >= MAX_OPEN_FILES or samples > MAX_OPEN_SAMPLES:
            var k = self._oldest(False)
            if k < 0:
                break                                    # every file open has a decoder: `limit` bounds those
            samples -= _decoder_at(self._dec[k])[].samples()
            self._close(k)
        dec.set_path(path)
        var mem = unsafe_alloc[FrameDecoder](1)
        mem.unsafe_write(dec^)
        self._paths.append(path)
        self._part.append(part)
        self._dec.append(Int(mem))
        self._used.append(self._tick)
        self._live.append(True)
        return _decoder_at(Int(mem))

    def clear(mut self):
        while len(self._dec) > 0:
            self._close(len(self._dec) - 1)

    def _make_room(mut self, mut dec: FrameDecoder):
        """Fewer than `limit` files with a decoder, so that `dec` may have one: the last to lose its own hands it to `dec` if it can."""
        while len(self) >= max(self.limit, 1):
            var k = self._oldest(True, dec)
            if k < 0:
                return                                   # every decoder is in the middle of a batch (`limit` is lower than those at work)
            ref o = _decoder_at(self._dec[k])[]
            if o._nv == 0:
                o._p()[].drop_session()
            elif _same_stream(dec, o):
                dec._n()[].take_decoder(o._n()[])
            else:
                o._n()[].drop_decoder()
            self._live[k] = False

    def _oldest(self, live: Bool) -> Int:
        """The least recently used file with (`live`) or without a decoder, none in the middle of a batch; -1 for none."""
        var k = -1
        for i in range(len(self._dec)):
            if self._live[i] == live and not _decoder_at(self._dec[i])[].busy() and (k < 0 or self._used[i] < self._used[k]):
                k = i
        return k

    def _oldest(self, live: Bool, dec: FrameDecoder) -> Int:
        """The same among the files whose decoder `dec` can take over, if there is one."""
        var k = -1
        for i in range(len(self._dec)):
            if self._live[i] == live and not _decoder_at(self._dec[i])[].busy() and _same_stream(dec, _decoder_at(self._dec[i])[]) and (k < 0 or self._used[i] < self._used[k]):
                k = i
        return k if k >= 0 else self._oldest(live)

    def _close(mut self, k: Int):
        self._made += _decoder_at(self._dec[k])[].decoders_made()
        _free_decoder(self._dec[k])
        _ = self._paths.pop(k)
        _ = self._part.pop(k)
        _ = self._dec.pop(k)
        _ = self._used.pop(k)
        _ = self._live.pop(k)


# ---- several files at once ---------------------------------------------------------------------------------------------

comptime SESSIONS_AN_ENGINE = 2          # sessions fed at the same time for each NVDEC engine of the card (measured: F-269)
comptime PART_ROWS = 64                  # a file is split over several decoders only into parts of at least this many rows: a call may
                                         # be the only one, and each decoder more takes ~30 ms to make
comptime LOADER_PART_ROWS = 8            # the same for a loader, which uses its decoders for an epoch (F-276)

comptime PLUGIN_SESSIONS = 8 if _ON_MAC else 1       # sessions of a thread-safe decoder plugin at work at once, each on a thread of its own.
                                         # M4's media engine: 24,000 pictures a second with 8, 10,800 with 1 (F-279). Elsewhere a plugin is
                                         # a CPU decoder with threads of its own

def decoder_bytes(pixels: Int) -> Int:
    """About the device memory one NVDEC session takes for pictures of this many pixels (measured on a 3090: 10 MB at 640x480, 3 MB at
    256x256), rounded up."""
    return 24 * pixels + (3 << 20)


def splits_a_file(d: FrameDecoder, rows: Int, part_rows: Int = PART_ROWS) -> Bool:
    """Can `frames_side_by_side` gain on one file: enough rows for two parts, and the built-in decoder on the GPU or a plugin that is
    given several sessions."""
    return rows >= 2 * max(part_rows, 1) and (on_gpu(d.ctx) if d.is_nvdec() else PLUGIN_SESSIONS > 1 and d._p()[].safe)


trait DecoderSource:
    """Whoever keeps the decoders: a dataset, a loader."""

    def open_decoder(mut self, path: String, ctx: DeviceContext[], part: Int = 0) raises -> Pointer[FrameDecoder, MutAnyOrigin]:
        """The kept decoder of `path` (the `part`-th, when several decode it at once), or a new one; the pointer is good until the next
        call, and longer while its decoder is `busy`."""
        ...

    def nvdec_engines(mut self, d: FrameDecoder) -> Int:
        """How many of the card's engines decode the codec of `d` (`OpenDecoders.engines`)."""
        ...

    def decoders_at_once(self, engines: Int) -> Int:
        """How many decoders one call may have at work at once on a card with this many engines, so that calls for other files (another
        camera's) find their own still there."""
        ...

    def size_error(self, path: String, camera: String, have_w: Int, have_h: Int, w: Int, h: Int) -> Error:
        """`path` holds pictures of another size than the call returns."""
        ...


def frames_side_by_side[S: DecoderSource](mut src: S, files: Tuple[List[String], List[Int]], at: List[Float64], camera: String,
                                          h: Int, w: Int, dst: DeviceBuffer[DType.uint8], ctx: DeviceContext[], engines: Int = 0, part_rows: Int = PART_ROWS,
                                          spare: Int = 0) raises -> Int:
    """Decode row i's frame (file `files[0][files[1][i]]`, `at[i]` seconds in it) into slot i of `dst`, several files (or parts of one) at
    the same time where that gains something: `_nvdec_files`, `_plugin_files`. `dst` is ready when it returns. `spare`: the device
    memory a plugin's pictures may take on their way (each decoder needs room for one, whatever it says). `engines`: 0 for this
    machine's own number of NVDEC engines, and of a plugin's sessions. Returns how many files it did, in order: all of them, unless `ctx`
    is the CPU and `src` opens one with NVDEC, whose frames cannot go to host memory; it stops there."""
    var done = 0
    while done < len(files[0]):
        if on_gpu(ctx):
            done = _nvdec_files(src, files, at, camera, h, w, dst, ctx, engines, part_rows, done)
        elif src.open_decoder(files[0][done], ctx)[].is_nvdec():
            break
        if done < len(files[0]):
            done = _plugin_files(src, files, at, camera, h, w, dst, ctx, part_rows, spare, done, engines if engines > 0 else PLUGIN_SESSIONS)
    return done


def _rows_of(files: Tuple[List[String], List[Int]]) -> List[List[Int]]:
    var rows = List[List[Int]](capacity=len(files[0]))
    for _ in range(len(files[0])):
        rows.append(List[Int]())
    for i in range(len(files[1])):
        rows[files[1][i]].append(i)
    return rows^


def _nvdec_files[S: DecoderSource](mut src: S, files: Tuple[List[String], List[Int]], at: List[Float64], camera: String, h: Int, w: Int,
                                   dst: DeviceBuffer[DType.uint8], ctx: DeviceContext[], engines: Int, part_rows: Int, first: Int) raises -> Int:
    """The files from `first` on. On a card with several NVDEC
    engines, several sessions are fed a sample each in turn, and the driver spreads them over the engines (F-269): one a file, or, for
    fewer files than engines, several a file, each with its own keyframe intervals. On one engine: one file after another, as more
    sessions gain nothing there. Returns the first file that a decoder plugin decodes (all before it are done). `engines`: 0 asks
    the card. `part_rows`: the fewest rows worth a decoder of their own when a file is split."""
    var nf = len(files[0])
    var rows = _rows_of(files)
    var work = List[_Job]()
    var next = first                                      # the next file, and what is left of it to start
    var parts = List[List[Int]]()
    var part = 0
    var cores = engines
    var most = 0
    var stop = nf
    var base = Int(dst.unsafe_ptr())
    var room = len(at) * 3 * h * w
    try:
        with ctx.push_context():
            while True:
                while next < stop and len(work) < max(most, 1):
                    var d = src.open_decoder(files[0][next], ctx, part)
                    if not d[].is_nvdec():
                        stop = next
                        break
                    ref nv = d[]._n()[]
                    if most == 0:
                        cores = cores if cores > 0 else src.nvdec_engines(d[])
                        most = max(min(cores * SESSIONS_AN_ENGINE if cores > 1 else 1, src.decoders_at_once(cores)), 1)
                    if part == 0:
                        parts = _split_rows(nv.video, rows[next], at, min(cores, most) // nf, part_rows)
                    var ts = List[Float64](capacity=len(parts[part]))
                    for i in parts[part]:
                        ts.append(at[i])
                    nv.start(want_frames(nv.video, ts), parts[part], base, room, w, h)
                    work.append(_Job(Int(d), next))
                    part += 1
                    if part == len(parts):
                        next += 1
                        part = 0
                if len(work) == 0:
                    break
                var k = 0
                while k < len(work):
                    ref d = _decoder_at(work[k].addr)[]
                    var more: Bool
                    try:
                        more = d._n()[].step()
                    except e:
                        if d.resized():
                            raise src.size_error(files[0][work[k].file], camera, d.width(), d.height(), w, h)
                        raise e^
                    if more:
                        k += 1
                    else:
                        _ = work.pop(k)
            ctx.synchronize()
    except e:
        with ctx.push_context():
            for j in work:
                if _decoder_at(j.addr)[].busy():
                    _ = _decoder_at(j.addr)[]._n()[].abandon(failed=False)
        raise e^
    return stop


struct _Side(Movable):
    """What the threads of `_plugin_files` share. All of it changes under `lock` only."""
    var lock: Int                # a pthread_mutex_t
    var rows: List[List[Int]]    # each file's
    var next: Int                # the next file to start, its parts, and the next of those
    var parts: List[List[Int]]
    var part: Int
    var stop: Int                # the first file that is not a plugin's
    var failed: Int              # the file whose error is raised: the first in order, whichever thread is faster
    var error: String

    def __init__(out self, first: Int, var rows: List[List[Int]]):
        self.lock = external_call["calloc", Int](16, 8)
        _ = external_call["pthread_mutex_init", Int32](self.lock, 0)
        self.next = first
        self.parts = List[List[Int]]()
        self.part = 0
        self.stop = len(rows)
        self.failed = len(rows)
        self.error = String()
        self.rows = rows^

    def __del__(deinit self):
        _ = external_call["pthread_mutex_destroy", Int32](self.lock)
        external_call["free", NoneType](self.lock)

    def fail(mut self, file: Int, e: Error):
        if file < self.failed:
            self.failed = file
            self.error = String(e)


@fieldwise_init
struct _PluginWork[S: DecoderSource](ParTask):
    """One thread of `_plugin_files`: takes a file (or a part of one), decodes it, takes the next. Addresses of what the caller holds."""
    var src: Int
    var side: Int
    var lock: Int                # the side's
    var files: Int
    var at: Int
    var camera: Int
    var ctx: DeviceContext[]
    var dst: Int
    var w: Int
    var h: Int
    var most: Int                # threads
    var part_rows: Int
    var spare: Int               # device memory for each

    def run(self, i: Int):
        try:
            with self.ctx.push_context():
                while True:
                    var t = self._take()
                    if t.addr == 0:
                        return
                    var error = Optional[Error](None)
                    try:
                        self._decode(t)
                    except e:
                        error = e.copy()
                    self._done(t, error)
        except e:
            self._lock()
            ref side = ptr_at[Pointer[_Side, MutAnyOrigin]](self.side)[]
            side.fail(len(side.rows) - 1, e)
            self._unlock()

    def _lock(self):
        _ = external_call["pthread_mutex_lock", Int32](self.lock)

    def _unlock(self):
        _ = external_call["pthread_mutex_unlock", Int32](self.lock)

    # `side` and `src` change under other threads: a reference to them is made after the lock is taken and not used once it is given
    # back (a `mut` reference held across that may be read from a register, F-199)

    def _take(self) -> _Part:
        """The next part to decode, its decoder marked as at work; `addr` 0 when none is left or a file failed."""
        var t = _Part(0, 0, List[Int]())
        self._lock()
        ref side = ptr_at[Pointer[_Side, MutAnyOrigin]](self.side)[]
        ref src = ptr_at[Pointer[Self.S, MutAnyOrigin]](self.src)[]
        ref files = self._files()
        t.file = side.next
        if t.file < side.stop and side.failed == len(side.rows):
            try:
                var d = src.open_decoder(files[0][t.file], self.ctx, side.part)
                if d[].is_nvdec():
                    side.stop = t.file
                else:
                    ref p = d[]._p()[]
                    if side.part == 0:
                        side.parts = _split_rows(p.video, side.rows[t.file], self._at(), self.most // len(side.rows), self.part_rows)
                    t.rows = side.parts[side.part].copy()
                    p.busy = True
                    p._resized = False                        # (what an earlier call found)
                    t.addr = Int(d)
                    side.part += 1
                    if side.part == len(side.parts):
                        side.next += 1
                        side.part = 0
            except e:
                side.fail(t.file, e)
        self._unlock()
        return t^

    def _decode(self, t: _Part) raises:
        ref p = _decoder_at(t.addr)[]._p()[]
        ref at = self._at()
        var ts = List[Float64](capacity=len(t.rows))
        for i in t.rows:
            ts.append(at[i])
        p.frames_beside(self.dst, want_frames(p.video, ts), t.rows, self.w, self.h, self.spare)

    def _done(self, t: _Part, error: Optional[Error]):
        self._lock()
        ref side = ptr_at[Pointer[_Side, MutAnyOrigin]](self.side)[]
        ref src = ptr_at[Pointer[Self.S, MutAnyOrigin]](self.src)[]
        ref d = _decoder_at(t.addr)[]
        d._p()[].busy = False
        if error:
            side.fail(t.file, src.size_error(self._files()[0][t.file], ptr_at[Pointer[String, MutAnyOrigin]](self.camera)[],
                                             d.width(), d.height(), self.w, self.h) if d.resized() else error.value().copy())
        self._unlock()

    def _files(self) -> ref [MutAnyOrigin] Tuple[List[String], List[Int]]:
        return ptr_at[Pointer[Tuple[List[String], List[Int]], MutAnyOrigin]](self.files)[]

    def _at(self) -> ref [MutAnyOrigin] List[Float64]:
        return ptr_at[Pointer[List[Float64], MutAnyOrigin]](self.at)[]


@fieldwise_init
struct _Part(Movable):
    var addr: Int                # its decoder (a heap FrameDecoder of the source, busy until `_done`), 0 for none
    var file: Int
    var rows: List[Int]


def _plugin_files[S: DecoderSource](mut src: S, files: Tuple[List[String], List[Int]], at: List[Float64], camera: String, h: Int, w: Int,
                                    dst: DeviceBuffer[DType.uint8], ctx: DeviceContext[], part_rows: Int, spare: Int, first: Int, sessions: Int) raises -> Int:
    """The files from `first` on, decoded by a plugin: up to `sessions` at once, each on a thread of its own when the plugin is thread
    safe (F-279). The threads take turns on the GPU where that is needed (F-280). Returns the first file that NVDEC decodes."""
    var nf = len(files[0])
    var most = 1
    if src.open_decoder(files[0][first], ctx)[]._p()[].safe:       # (`_nvdec_files` stopped at it: a plugin's)
        most = max(min(sessions, src.decoders_at_once(sessions)), 1)
    var threads = min(most, max(nf - first, len(at) // max(part_rows, 1)))
    var side = _Side(first, _rows_of(files))
    var base = Int(dst.unsafe_ptr())
    var task = _PluginWork[S](Int(Pointer(to=src)), Int(Pointer(to=side)), side.lock, Int(Pointer(to=files)),
                              Int(Pointer(to=at)), Int(Pointer(to=camera)), ctx, base, w, h, most, part_rows, max(spare, 0) // max(threads, 1))
    with gpu_turn_down():
        run_threads(task, threads, threads)
    _ = len(at) + len(files[0]) + camera.byte_length()      # what the threads read by address lives until here
    if side.failed < nf:
        raise Error(side.error)
    return side.stop


@fieldwise_init
struct _Job(Copyable, Movable):
    """A decoder at work and the file it decodes."""
    var addr: Int                # a heap FrameDecoder of the source, busy until its batch ends
    var file: Int


def _split_rows(video: Mp4Video, rows: List[Int], at: List[Float64], want: Int, part_rows: Int) raises -> List[List[Int]]:
    """`rows` of one file in at most `want` parts of at least `part_rows` rows, in time order, cut only where a new keyframe interval
    starts: no picture is decoded for two parts."""
    var n = min(want, len(rows) // max(part_rows, 1))
    var out = List[List[Int]]()
    if n <= 1:
        out.append(rows.copy())
        return out^
    var ts = List[Float64](capacity=len(rows))
    for i in rows:
        ts.append(at[i])
    var w = want_frames(video, ts)                        # `need`: the samples in decode order; slot / pts: the rows in pts order
    var part = List[Int]()
    var each = ceildiv(len(rows), n)
    var last = -1
    for k in range(len(w.slot)):
        var row = rows[w.slot[k]]
        var key = video.key_before(video.played_at(at[row]))
        if len(part) >= each and key > last:
            out.append(part^)
            part = List[Int]()
        last = max(last, key)
        part.append(row)
    out.append(part^)
    return out^


def _same_stream(a: FrameDecoder, b: FrameDecoder) -> Bool:
    return a._nv != 0 and b._nv != 0 and a._n()[].same_stream(b._n()[])


def _decoder_at(addr: Int) -> Pointer[FrameDecoder, MutAnyOrigin]:
    return ptr_at[Pointer[FrameDecoder, MutAnyOrigin]](addr)


def _free_decoder(addr: Int):
    var p = _decoder_at(addr)
    _ = p.unsafe_take_pointee()
    p.unsafe_free()


def _new_nvdec(path: String, ctx: DeviceContext[]) raises -> Int:
    var mem = unsafe_alloc[VideoDecoder](1)
    try:
        mem.unsafe_write(VideoDecoder(path, ctx))
    except e:
        mem.unsafe_free()
        raise e^
    return Int(mem)
