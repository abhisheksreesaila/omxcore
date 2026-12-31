"""F-239: the embed pipeline, in the engine (docs/design/robot-api.md 4.3, D-W10).

    var e = plugin_find(KIND_EMBEDDER, "meancolor")        # any registered embedder: a native library, a C registration, a Python adapter
    var opts = EmbedOptions(); opts.fps = 1.0              # moments a second of each episode
    var idx = embed(ds, e, opts, ctx)                      # a MomentIndex recording the embedder (model_id, dim, normalized, plugin, version)
    _ = embed_into(ds2, e, opts, ctx, idx)                 # more datasets into the same index (the same model, else OMX_E_MISMATCH)

What it does, the reference's pipeline (`omx_embeddinggemma.embedding.embed` before F-239) moved into the engine:
  1. episodes: `opts.episodes` (in that order) or every episode of the episodes table, then at most `opts.per_task` of each task;
  2. times: per episode `sample_times(seconds, fps)` = i / fps for i < max(int(seconds * fps), 1) (the reference's rule);
  3. decode: rows in batches of `opts.batch` frames on `ctx` (frames_of_files, with the dataset's decoder choice: NVDEC on the GPU,
     else a CPU decoder plugin such as plugins/dav1d, F-240), each batch cut until what it holds fits the budget (OMX_E_BUDGET when
     not even one frame does);
  4. embed: the plugin's `embed_frames` on each batch: device frames (no host copy) to a plugin with OMX_CAP_DEVICE_INPUT on a GPU
     context, host frames otherwise (`opts.device`: AUTO picks so, CPU asks for host frames, GPU for device frames; on MAX's CPU
     context every frame is a host frame, so GPU or a device-only plugin is OMX_E_NO_GPU). A plugin without OMX_CAP_THREAD_SAFE is
     called by one thread at a time: the registry's per-plugin guard (plugin_call_begin / plugin_call_end in plugins.mojo), the
     one the decoders and Python's NativePlugin.lock() take too (omx_plugin_call_begin);
  5. check: the plugin's status, then every row it wrote: none past n * dim floats (a wider row than it declares), each finite (the
     buffer starts as NaN, so an unwritten row is caught), unit length when it declares `normalized` (|length^2 - 1| <= 2e-3, the
     index's rule). Each refusal is OMX_E_PLUGIN naming the plugin, the call and the row;
  6. add: every moment of the dataset in one `MomentIndex.add` (all or none: a refusal adds nothing), under `opts.name` (default the
     dataset's `repo`).
The model never lives here (ADR 0001): the engine calls a function table and keeps the rows.
"""
from omxcore.addr import ptr_at
from std.collections import Dict
from std.ffi import external_call
from std.memory import Pointer
from std.memory.alloc import unsafe_alloc
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext, DeviceBuffer
from omxcore.gpu import human_bytes
from omxcore.gpu_age import old_gpu_note
from omxcore.gpu_turn import gpu_turn_down
from omxcore.video.decoder import on_gpu, memory_budget, decoder_possible
from .dataset import Dataset, frames_of_files, frames_that_fit, _peak_of
from .index import MomentIndex, EmbedderInfo, DEVICE_AUTO, DEVICE_CPU, DEVICE_GPU, NORM_TOLERANCE
from omxcore.plugins import (PluginEntry, plugin_entry, plugin_call_begin, plugin_call_end, KIND_EMBEDDER, CAP_THREAD_SAFE, CAP_DEVICE_INPUT, CAP_HOST_INPUT, OFF_SELF,
                      OFF_LAST_ERROR, OFF_EMBED_FRAMES)
from omxcore.errors import fail, budget_fail, code_name, OMX_E_ARG, OMX_E_PLUGIN, OMX_E_MISMATCH, OMX_E_FORMAT, OMX_E_NO_GPU

comptime DEFAULT_BATCH = 256        # frames a call of embed_frames (the reference's flush size)
comptime MAX_BATCH = 65536
comptime MAX_FPS = 1000.0
comptime MAX_MOMENTS = 1 << 31      # moments one call adds (row ids are int32 in the kernels)
comptime _GUARD_BITS: UInt32 = 0x7FC0A5A5   # a quiet NaN with a payload: what the guard floats past n * dim hold until a plugin overwrites them
comptime _MESSAGE_MAX = 4096

# embed_frames(void *self, const omx_frames_view *frames, float *out): out a typed pointer (docs/lessons.md: an Int out-parameter
# hides the plugin's writes from the compiler)
comptime _EmbedFn = def(Int, Pointer[Int64, MutAnyOrigin], Pointer[Float32, MutAnyOrigin]) thin abi("C") -> Int32
comptime _ErrFn = def(Int) thin abi("C") -> Int


struct EmbedOptions(Copyable, Movable):
    var fps: Float64               # moments a second of each episode (> 0)
    var camera: String             # "" : the dataset's first camera
    var episodes: List[Int]        # the episodes to embed, in order ...
    var has_episodes: Bool         # ... when set (else every episode)
    var per_task: Int              # > 0: at most this many episodes of each task (in the order above)
    var batch: Int                 # frames a call of embed_frames (1 .. 65,536)
    var device: Int                # DEVICE_AUTO / DEVICE_CPU (host frames) / DEVICE_GPU (device frames) for the plugin
    var budget: Int                # bytes a batch may hold on ctx (-1: memory_budget(ctx): the GPU budget, or the host's on the CPU)
    var name: String               # the index's `dataset` value ("" : the dataset's repo)

    def __init__(out self):
        self.fps = 1.0
        self.camera = String()
        self.episodes = List[Int]()
        self.has_episodes = False
        self.per_task = 0
        self.batch = DEFAULT_BATCH
        self.device = DEVICE_AUTO
        self.budget = -1
        self.name = String()


@fieldwise_init
struct EmbedStats(Copyable, Movable):
    var frames: Int                # moments embedded (rows added)
    var episodes: Int
    var batches: Int               # calls of embed_frames
    var decode_s: Float64          # decoding (and the host copy for a host-input plugin)
    var embed_s: Float64           # inside embed_frames
    var wall_s: Float64            # the whole call
    var on_device: Bool            # the plugin read device frames


def sample_times(seconds: Float64, fps: Float64) -> List[Float64]:
    """The reference's moments of an episode (robot/_ref/decode.py `sample_times`): i / fps for i < max(int(seconds * fps), 1)."""
    var n = 1
    var x = seconds * fps
    if x == x and x >= 1.0:
        n = Int(x) if x < Float64(MAX_MOMENTS) else MAX_MOMENTS
    var out = List[Float64](capacity=n)
    for i in range(n):
        out.append(Float64(i) / fps)
    return out^


def embedder_info(e: PluginEntry) -> EmbedderInfo:
    """What an index made by this plugin records: model_id, dim, normalized (the descriptor's info), plugin name and version (its header)."""
    return EmbedderInfo(e.model_id, e.dim, e.normalized == 1, e.name, e.version)


def _who(e: PluginEntry) -> String:
    return "embedder plugin `" + e.name + "`"


def _plugin_message(addr: Int) -> String:
    """The plugin's last_error(self), copied at once (at most 4,096 bytes, non-printable bytes as `?`); "" without one."""
    var fn_addr = Int(ptr_at[Pointer[Int64, MutUntrackedOrigin]](addr + OFF_LAST_ERROR)[])
    if fn_addr == 0:
        return String()
    var self_ = Int(ptr_at[Pointer[Int64, MutUntrackedOrigin]](addr + OFF_SELF)[])
    var f = Pointer(to=fn_addr).unsafe_bitcast[_ErrFn]()[]   # lifetime: ok (read at once)
    var p = f(self_)
    if p == 0:
        return String()
    var n = external_call["strnlen", Int](p, _MESSAGE_MAX)
    var b = ptr_at[Pointer[UInt8, MutUntrackedOrigin]](p)
    var out = List[UInt8](capacity=n)
    for i in range(n):
        var c = b[i]
        out.append(c if c >= 32 and c != 127 else UInt8(63))
    return String(unsafe_from_utf8=Span(out))


# ---- the pipeline -----------------------------------------------------------------------------------------------------

def _episodes_of(ds: Dataset, opts: EmbedOptions) raises -> List[Int]:
    var et = ds.episodes_table() if opts.per_task > 0 else ds.episodes_meta()
    var c_ep = et.index("episode_index")
    var c_task = et.index("task")
    var chosen = List[Int]()
    if opts.has_episodes:
        var seen = Dict[Int, Int]()
        for e in opts.episodes:
            _ = ds.episode_row(e)                          # OMX_E_ARG for an episode the dataset lacks
            if e in seen:
                raise fail(OMX_E_ARG, "embed: episode " + String(e) + " is listed twice")
            seen[e] = 1
            chosen.append(e)
    else:
        if c_ep < 0:
            raise fail(OMX_E_FORMAT, "embed: the dataset's episodes table has no episode_index column")
        for r in range(et.rows()):
            chosen.append(Int(et.get(c_ep, r)))
    if opts.per_task <= 0:
        return chosen^
    var count = Dict[String, Int]()
    var out = List[Int]()
    for e in chosen:
        var r = ds.episode_row(e)
        var task = String()
        if c_task >= 0 and not et.is_null(c_task, r):
            task = et.text_of(c_task, Int(et.get(c_task, r)))
        var k = count.get(task, 0)
        if k < opts.per_task:
            count[task] = k + 1
            out.append(e)
    return out^


def _check_options(opts: EmbedOptions) raises:
    if not (opts.fps > 0.0 and opts.fps <= MAX_FPS):
        raise fail(OMX_E_ARG, "embed: fps must be above 0 and at most 1000, not " + String(opts.fps))
    if opts.batch < 1 or opts.batch > MAX_BATCH:
        raise fail(OMX_E_ARG, "embed: batch must be 1 .. 65,536 frames, not " + String(opts.batch))
    if opts.device != DEVICE_AUTO and opts.device != DEVICE_CPU and opts.device != DEVICE_GPU:
        raise fail(OMX_E_ARG, "embed: device must be auto, cpu (host frames) or gpu (device frames), not " + String(opts.device))
    if opts.per_task < 0:
        raise fail(OMX_E_ARG, "embed: per_task must be 0 (every episode) or more, not " + String(opts.per_task))


def _wants_device(e: PluginEntry, device: Int, gpu: Bool) raises -> Bool:
    """Whether the plugin reads device frames: its caps, the caller's wish (AUTO: device frames when it declares DEVICE_INPUT) and
    the context (`gpu` False: MAX's CPU context, where frames are host memory only)."""
    var dev_ok = e.caps & CAP_DEVICE_INPUT != 0
    var host_ok = e.caps & CAP_HOST_INPUT != 0 or not dev_ok      # a plugin that declares neither reads host frames
    if device == DEVICE_GPU:
        if not dev_ok:
            raise fail(OMX_E_PLUGIN, _who(e) + " reads host frames only (no OMX_CAP_DEVICE_INPUT): device GPU cannot hand it device frames",
                       hint="leave device AUTO (or CPU) for this plugin")
        if not gpu:
            raise fail(OMX_E_NO_GPU, "embed: device GPU (device frames) needs a GPU whose memory a plugin can read (NVIDIA); this process has none" + old_gpu_note(),
                       hint="leave device AUTO (or CPU): host frames")
        return True
    if device == DEVICE_CPU:
        if not host_ok:
            raise fail(OMX_E_PLUGIN, _who(e) + " reads device frames only (OMX_CAP_DEVICE_INPUT without OMX_CAP_HOST_INPUT): device CPU " +
                       "cannot hand it host frames", hint="leave device AUTO (or GPU) for this plugin")
        return False
    if dev_ok and not gpu:
        if not host_ok:
            raise fail(OMX_E_NO_GPU, _who(e) + " reads device frames only (OMX_CAP_DEVICE_INPUT without OMX_CAP_HOST_INPUT) and this " +
                       "process has no NVIDIA GPU omxcore can use" + old_gpu_note(), hint="run it on a machine with a GPU, or use a plugin that reads host frames")
        return False
    return dev_ok


def check_rows(e: PluginEntry, rows_addr: Int, n: Int, first_row: Int) raises:
    """The checks of step 5 over a batch's output buffer (n * dim floats, then n * dim guard floats)."""
    var dim = e.dim
    var rows = ptr_at[Pointer[Float32, MutAnyOrigin]](rows_addr)
    var past = ptr_at[Pointer[UInt32, MutAnyOrigin]](rows_addr)
    for i in range(n * dim, 2 * n * dim):
        if past[i] != _GUARD_BITS:
            raise fail(OMX_E_PLUGIN, _who(e) + ": embed_frames wrote past the " + String(n) + " x " + String(dim) +
                       " floats of its output (it declares dim " + String(dim) + "; its rows are wider)",
                       hint="info.dim must be the width of every row embed_frames writes")
    for i in range(n):
        var s = Float64(0)
        for d in range(dim):
            var x = Float64(rows[i * dim + d])
            s += x * x
        if s != s or s - s != s - s:
            raise fail(OMX_E_PLUGIN, _who(e) + ": embed_frames row " + String(first_row + i) + " holds a NaN or an infinity (or was not " +
                       "written: the rows are narrower than its dim " + String(dim) + ")")
        if e.normalized == 1 and not (abs(s - 1.0) <= NORM_TOLERANCE):
            raise fail(OMX_E_PLUGIN, _who(e) + ": embed_frames row " + String(first_row + i) + " has length^2 " + String(s) +
                       "; the plugin declares normalized vectors (unit length, |length^2 - 1| <= 2e-3)",
                       hint="L2-normalise each row, or declare info.normalized = 0")


def _call_plugin(e: PluginEntry, view: Int, rows: Int) raises:
    var a = e.addr
    var self_ = Int(ptr_at[Pointer[Int64, MutUntrackedOrigin]](a + OFF_SELF)[])
    var fn_addr = Int(ptr_at[Pointer[Int64, MutUntrackedOrigin]](a + OFF_EMBED_FRAMES)[])
    var f = Pointer(to=fn_addr).unsafe_bitcast[_EmbedFn]()[]   # lifetime: ok (read at once)
    var st: Int32
    var msg = String()
    with gpu_turn_down():                                 # the plugin's own code runs: other threads may use a Mac's GPU meanwhile (F-280)
        var token = plugin_call_begin(a)                 # the registry's per-plugin guard (F-238): one thread at a time unless
        st = f(self_, ptr_at[Pointer[Int64, MutAnyOrigin]](view),       # OMX_CAP_THREAD_SAFE (the decoders use it too)
               ptr_at[Pointer[Float32, MutAnyOrigin]](rows))
        if st != 0:
            msg = _plugin_message(a)                      # inside the guard: the message is the call's
        plugin_call_end(token)
    if st != 0:
        var name = code_name(st)
        raise fail(OMX_E_PLUGIN, _who(e) + ": embed_frames failed with " + (name if name.byte_length() > 0 else String(st)) + ": " +
                   (msg if msg.byte_length() > 0 else String("(the plugin gives no message)")))


def embed_into(mut ds: Dataset, plugin: Int, opts: EmbedOptions, ctx: DeviceContext[], mut into: MomentIndex) raises -> EmbedStats:
    """Embeds the dataset's moments with the registered embedder descriptor `plugin` and adds them to `into` (see the module's
    docstring). `into` must record the same model (OMX_E_MISMATCH otherwise); an empty one that records none takes the plugin's."""
    var t_start = perf_counter_ns()
    _check_options(opts)
    var e = plugin_entry(plugin, KIND_EMBEDDER)
    var info = embedder_info(e)
    var adopt = False                                     # an empty index takes the plugin's record, once the rows are in hand
    if into.info.recorded:
        into.check_embedder(info)
        adopt = into.rows() == 0 and into.info.plugin.byte_length() == 0
    elif into.rows() == 0:
        if into.dim != info.dim:
            raise fail(OMX_E_MISMATCH, "embed: the index holds " + String(into.dim) + "-wide vectors; " + _who(e) + " makes " + String(info.dim) +
                       "-wide ones")
        adopt = True
    else:
        raise fail(OMX_E_MISMATCH, "embed: the index records no embedder and already holds " + String(into.rows()) + " moments made outside; " +
                   _who(e) + "'s vectors cannot be told apart from them", hint="embed into a new index")
    var on_device = _wants_device(e, opts.device, on_gpu(ctx) and ctx.api() != "metal")      # omx_frames_view knows CUDA addresses only
    var cam = opts.camera
    if cam.byte_length() == 0:
        if len(ds.cameras) == 0:
            raise fail(OMX_E_ARG, "embed: dataset `" + ds.repo + "` has no camera (no video feature)")
        cam = ds.cameras[0]
    _ = ds.camera_index(cam)
    var name = opts.name if opts.name.byte_length() > 0 else ds.repo
    # 1-2: the moments
    var eps_chosen = _episodes_of(ds, opts)
    var et = ds.episodes_meta()
    var c_sec = et.index("seconds")
    var eps = List[Int]()
    var ts = List[Float64]()
    for ep in eps_chosen:
        var r = ds.episode_row(ep)
        var secs = 0.0
        if c_sec >= 0 and not et.is_null(c_sec, r):
            secs = et.get_float(c_sec, r)
        var times = sample_times(secs, opts.fps)
        if len(ts) + len(times) > MAX_MOMENTS:
            raise fail(OMX_E_ARG, "embed: more than 2^31 moments in one call: embed fewer episodes or at a lower fps")
        for t in times:
            eps.append(ep)
            ts.append(t)
    var n_all = len(eps)
    var dim = e.dim
    var vectors = List[Float32](length=n_all * dim, fill=0.0)
    var room = opts.budget if opts.budget >= 0 else memory_budget(ctx)
    if n_all > 0:
        decoder_possible(ds.decoder, ctx)                 # a decoder runs here (NVDEC on the GPU, or a CPU plugin) before any work
    var t_dec = 0
    var t_emb = 0
    var batches = 0
    var view = unsafe_alloc[Int64](7)                     # omx_frames_view: n, channels, height, width, on_device (int32 + pad), device_id, data
    var i0 = 0
    try:
        while i0 < n_all:
            # 3: a batch that fits the budget
            var n = min(opts.batch, n_all - i0)
            var files = Tuple[List[String], List[Int]](List[String](), List[Int]())
            var b_eps = List[Int]()
            var b_ts = List[Float64]()
            var hw = Tuple[Int, Int](0, 0)
            while True:
                b_eps = List[Int](capacity=n)
                b_ts = List[Float64](capacity=n)
                for i in range(i0, i0 + n):
                    b_eps.append(eps[i])
                    b_ts.append(ts[i])
                files = ds._files_of(b_eps, cam)
                hw = ds._size_of(files, cam, ctx)
                var peak = _peak_of(files, hw)
                if peak <= room:
                    break
                var fit = frames_that_fit(files, hw, room)
                if fit < 1 or n == 1:
                    var one = 3 * hw[0] * hw[1]
                    raise budget_fail("embed: one frame of 3 x " + String(hw[0]) + " x " + String(hw[1]) + " needs " + human_bytes(one) +
                                      " of device memory, " + human_bytes(room) + " can be used", one, room, 0)
                n = min(fit, n - 1)
            var frame = 3 * hw[0] * hw[1]
            var a = perf_counter_ns()
            var buf = frames_of_files(ds, files, b_eps, b_ts, cam, ctx, room)
            ctx.synchronize()                             # complete before the plugin reads it, on any stream
            var host = unsafe_alloc[UInt8](1 if on_device else max(n * frame, 1))
            if not on_device:
                ctx.enqueue_copy(dst_ptr=host, src_buf=buf)
                ctx.synchronize()
            t_dec += Int(perf_counter_ns() - a)
            # 4: the plugin
            view[0] = Int64(n)
            view[1] = 3
            view[2] = Int64(hw[0])
            view[3] = Int64(hw[1])
            view[4] = Int64(1 if on_device else 0)
            view[5] = Int64(Int(ctx.id())) if on_device else -1
            view[6] = Int64(Int(buf.unsafe_ptr())) if on_device else Int64(Int(host))
            var out = unsafe_alloc[Float32](2 * n * dim)
            var nan = Float32(0.0) / Float32(0.0)
            for i in range(n * dim):
                out[i] = nan
            var g = out.unsafe_bitcast[UInt32]()
            for i in range(n * dim, 2 * n * dim):
                g[i] = _GUARD_BITS
            a = perf_counter_ns()
            try:
                _call_plugin(e, Int(view), Int(out))
                t_emb += Int(perf_counter_ns() - a)
                batches += 1
                # 5: its rows
                check_rows(e, Int(out), n, i0)
            except err:
                out.unsafe_free()
                host.unsafe_free()
                raise err^
            for i in range(n * dim):
                vectors[i0 * dim + i] = out[i]
            out.unsafe_free()
            host.unsafe_free()
            _ = buf^                                      # freed after the plugin returned (it read the frames inside the call)
            i0 += n
    except err:
        view.unsafe_free()
        raise err^
    view.unsafe_free()
    # 6: the rows, all or none (the index unchanged on any error above)
    var before = into.info.copy()
    if adopt:
        into.info = info.copy()
    if n_all > 0:
        try:
            into.add(ds, name, eps, ts, ptr_at[Pointer[Float32, ImmutAnyOrigin]](Int(vectors.unsafe_ptr())))
        except err:
            into.info = before^
            raise err^
    _ = vectors^
    return EmbedStats(n_all, len(eps_chosen), batches, Float64(t_dec) / 1e9, Float64(t_emb) / 1e9,
                      Float64(perf_counter_ns() - t_start) / 1e9, on_device)


def embed(mut ds: Dataset, plugin: Int, opts: EmbedOptions, ctx: DeviceContext[]) raises -> MomentIndex:
    """A new index of the dataset's moments embedded by the registered embedder descriptor `plugin` (it records the embedder)."""
    var e = plugin_entry(plugin, KIND_EMBEDDER)
    var idx = MomentIndex(embedder_info(e))
    _ = embed_into(ds, plugin, opts, ctx, idx)
    return idx^
