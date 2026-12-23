"""A robot dataset in the engine, whatever reader filled it (F-233b; docs/design/robot-api.md 3.1, D-W17).

    var ds = open_lerobot(path)                          # a reader (readers/lerobot.mojo) fills a Dataset
    ds.episodes / ds.frames / ds.tasks                   # SharedTables
    var cat = ds.catalog()                               # "episodes", "frames", "tasks" for SQL
    var buf = frames(ds, episode, times, camera, ctx)    # uint8 (N, 3, H, W) on ctx (a GPU, or the CPU context), by ds.decoder
    var buf = frames_at(ds, episodes, times, camera, ctx)    # many (episode, seconds) rows, any files, in the order given

What a Dataset holds: its three tables, the cameras (and the frame size each states, 0 when unknown), fps, robot, the video refs (per
camera and episode row: the MP4 file and the episode's span in it, which the reader fills), the files it may open (`FileTrust`,
robot/trust.mojo) and the decoders it keeps. It never imports a reader; a reader imports it (scripts/check_robot_layers.py).

Video is not touched until frames are asked for: a `FrameDecoder` (robot/video/decoder.mojo: NVDEC, or the decoder plugin
`set_decoder` chose, F-240) per MP4 file is opened on first use and kept, at most `max_decoders`
(MAX_DECODERS, 16) at once: opening one more first closes the least recently used (`decoders_open()`). Each file is checked by the
dataset's `FileTrust` before its decoder opens it, and the file that was opened is checked again. Each call is checked against the GPU's
budget (`gpu_budget`) before any file is opened or anything allocated, sized from the camera's stated height / width, or the first
file's decoder when none is stated; a file whose pictures are another size raises.

A reader plugin with OMX_CAP_OWN_FRAMES (F-241, robot/readers/reader.mojo) serves its own pixels: the Dataset then keeps the plugin's
descriptor and its open source (`own_reader`, `own_source`, closed by `__del__`), and `frames_at` asks the plugin's `decode` for
planar RGB in host memory (its `frame_size` first, one size a call, checked against the budget), then copies it onto `ctx`. Every call
into the plugin holds its call lock (plugin_call_begin / end, F-238).
"""
from std.atomic import Atomic
from std.ffi import external_call
from std.memory import ArcPointer, Pointer, UnsafePointer
from std.memory.alloc import unsafe_alloc
from max.gpu.host import DeviceContext, DeviceBuffer
from ..table import Table, SharedTable
from ..bind import Catalog
from ..sql import lex_sql, T_IDENT, T_QIDENT, T_SYM
from ..job import THREADS
from ..gpu import gpu_budget, human_bytes
from ..query import AUTO
from ..asof import asof_windows, ASOF_NEAREST
from .trust import FileTrust, reword, close_quietly
from .video.decoder import FrameDecoder, OpenDecoders, DecoderSource, frames_side_by_side, splits_a_file, on_gpu, check_decoder_name, memory_budget
from .errors import fail, budget_fail, OMX_E_ARG, OMX_E_FORMAT, OMX_E_NO_GPU, OMX_E_PLUGIN
from ..gpu_turn import gpu_turn_down
from .plugins import plugin_call_begin, plugin_call_end, plugin_check


comptime _DecP = UnsafePointer[FrameDecoder, MutAnyOrigin]
comptime MAX_DECODERS = 16           # video decoders a dataset keeps at once (~3 MB of GPU memory each at 256x256, more at 1080p)
comptime MAX_OWN_FRAME_SIDE = 65536  # the largest height or width an OWN_FRAMES reader's frame_size may give

# the reader table's calls the Dataset makes (omx_reader: decode 88, frame_size 96, close 104; self at 40)
comptime _FnDecode = def(Int, Int, Int, Int, Int, Int64, Int, Int64) thin abi("C") -> Int32
comptime _FnFrameSize = def(Int, Int, Int, Int64, Int) thin abi("C") -> Int32
comptime _FnClose = def(Int, Int) thin abi("C") -> Int32      # void in C: the register's value is never read
comptime _FnLazy = def(Int, Int) thin raises                  # F-244: (ds_addr, mode): 0 = episodes.task, 1 = frames + episodes.task


struct _LazyState(Movable):
    """F-244: deferred frames / episode-task state filled by a reader (readers/lerobot.mojo) without Dataset importing readers/."""
    var lock: List[Int64]            # [0]: atomic spinlock guarding materialization
    var state: List[Int64]           # [0]: episode_tasks_ready (0/1), [1]: frames_loaded (0/1)
    var loader: Int                  # _FnLazy address (0: eager dataset, ds.episodes / ds.frames hold everything)
    var episodes: SharedTable
    var frames: SharedTable
    var first_episodes: SharedTable  # the table `episodes` was before its tasks were read: kept, so a thread copying it then holds a live table
    var frames_schema: SharedTable   # 0-row schema table with all frames columns + <camera>.file / <camera>.ts
    var data_paths: List[String]
    var data_tpl: String
    var task_keys: List[Int]
    var task_vals: List[String]

    def __init__(out self):
        self.lock = List[Int64](length=1, fill=0)
        self.state = List[Int64](length=2, fill=1)
        self.loader = 0
        self.episodes = Table.empty().share()
        self.frames = Table.empty().share()
        self.first_episodes = Table.empty().share()
        self.frames_schema = Table.empty().share()
        self.data_paths = List[String]()
        self.data_tpl = String()
        self.task_keys = List[Int]()
        self.task_vals = List[String]()


def _word_at(a: Int) -> Int:
    return Int(Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=a)[])


def _call_fn[FT: TrivialRegisterPassable](addr: Int) -> FT:
    var a = addr
    return UnsafePointer(to=a).bitcast[FT]()[]   # lifetime: ok (read here, at once)


def _c_name(s: String) -> List[UInt8]:
    var out = List[UInt8](capacity=s.byte_length() + 1)
    for b in s.as_bytes():
        out.append(b)
    out.append(0)
    return out^


struct OwnSource(Movable):
    """Reference-counted `OMX_CAP_OWN_FRAMES` plugin source shared safely between `Dataset` and `Loader` (`ArcPointer[OwnSource]`)."""
    var reader_addr: Int
    var source: Int
    var reader_name: String
    var cameras: List[String]
    var ep_index: Dict[Int, Int]
    var mutex: Int

    def __init__(out self):
        self.reader_addr = 0
        self.source = 0
        self.reader_name = String()
        self.cameras = List[String]()
        self.ep_index = Dict[Int, Int]()
        self.mutex = 0

    def __init__(out self, reader_addr: Int, source: Int, reader_name: String,
                 var cameras: List[String], var ep_index: Dict[Int, Int]):
        self.reader_addr = reader_addr
        self.source = source
        self.reader_name = reader_name
        self.cameras = cameras^
        self.ep_index = ep_index^
        self.mutex = 0
        if reader_addr != 0:
            self.mutex = external_call["calloc", Int](1, 128)
            comptime if THREADS:
                if self.mutex != 0:
                    _ = external_call["pthread_mutex_init", Int32](self.mutex, 0)

    def _lock(self):
        comptime if THREADS:
            if self.mutex != 0:
                _ = external_call["pthread_mutex_lock", Int32](self.mutex)

    def _unlock(self):
        comptime if THREADS:
            if self.mutex != 0:
                _ = external_call["pthread_mutex_unlock", Int32](self.mutex)

    def __del__(deinit self):
        if self.reader_addr != 0:
            with gpu_turn_down():                         # a plugin's own code (F-280)
                var token = 0
                try:
                    token = plugin_call_begin(self.reader_addr)
                except:
                    token = 0
                _ = _call_fn[_FnClose](_word_at(self.reader_addr + 104))(_word_at(self.reader_addr + 40), self.source)
                plugin_call_end(token)
        if self.mutex != 0:
            comptime if THREADS:
                _ = external_call["pthread_mutex_destroy", Int32](self.mutex)
            external_call["free", NoneType](self.mutex)

    def frame_size(self, camera: String, episode: Int) raises -> Tuple[Int, Int]:
        var has_cam = False
        for c in self.cameras:
            if c == camera:
                has_cam = True
                break
        if not has_cam:
            raise fail(OMX_E_ARG, "camera `" + camera + "` not found")
        if episode not in self.ep_index:
            raise fail(OMX_E_ARG, "episode " + String(episode) + " not found")
        var cam = _c_name(camera)
        var out = List[Int64](length=2, fill=0)
        with gpu_turn_down():                             # the reader's own code, and the wait for its lock (F-280)
            self._lock()
            var token = 0
            try:
                token = plugin_call_begin(self.reader_addr)
                var rc = _call_fn[_FnFrameSize](_word_at(self.reader_addr + 96))(_word_at(self.reader_addr + 40), self.source,
                                                                                  Int(cam.unsafe_ptr()), Int64(episode), Int(out.unsafe_ptr()))
                plugin_check(self.reader_addr, rc, "reader `" + self.reader_name + "`: frame_size(`" + camera + "`, " + String(episode) + ")")
                plugin_call_end(token)
                self._unlock()
            except e:
                plugin_call_end(token)
                self._unlock()
                raise e^
        _ = len(cam)
        var h = Int(out[0])
        var w = Int(out[1])
        if h < 1 or w < 1 or h > MAX_OWN_FRAME_SIDE or w > MAX_OWN_FRAME_SIDE:
            raise fail(OMX_E_PLUGIN, "reader `" + self.reader_name + "`: frame_size(`" + camera + "`, " + String(episode) + ") gave " +
                       String(h) + " x " + String(w) + " (each side 1 .. " + String(MAX_OWN_FRAME_SIDE) + "): refused")
        return (h, w)

    def size_of(self, episodes: List[Int], camera: String) raises -> Tuple[Int, Int]:
        if len(episodes) == 0:
            raise fail(OMX_E_ARG, "frames: no rows")
        var hw = self.frame_size(camera, episodes[0])
        var seen = Dict[Int, Int]()
        seen[episodes[0]] = 1
        for e in episodes:
            if e in seen:
                continue
            seen[e] = 1
            var o = self.frame_size(camera, e)
            if o[0] != hw[0] or o[1] != hw[1]:
                raise fail(OMX_E_FORMAT, "frames: episode " + String(e) + " of `" + camera + "` is " + String(o[1]) + "x" + String(o[0]) +
                           ", episode " + String(episodes[0]) + " is " + String(hw[1]) + "x" + String(hw[0]) + ": one call returns frames of one size")
        return hw

    def decode(self, episodes: List[Int], times: List[Float64], camera: String, hw: Tuple[Int, Int], dst: Int, dst_bytes: Int) raises:
        var n = len(times)
        for i in range(n):
            if times[i] != times[i]:
                raise fail(OMX_E_ARG, "frames: a time is NaN")
        var need = n * 3 * hw[0] * hw[1]
        if dst_bytes < need:
            raise fail(OMX_E_ARG, "frames: the buffer has " + String(dst_bytes) + " bytes, " + String(need) + " needed")
        var cam = _c_name(camera)
        var eps = List[Int64](capacity=n)
        for e in episodes:
            eps.append(Int64(e))
        with gpu_turn_down():                             # the reader's own code, and the wait for its lock (F-280)
            self._lock()
            var token = 0
            try:
                token = plugin_call_begin(self.reader_addr)
                var rc = _call_fn[_FnDecode](_word_at(self.reader_addr + 88))(_word_at(self.reader_addr + 40), self.source,
                                                                             Int(cam.unsafe_ptr()), Int(eps.unsafe_ptr()), Int(times.unsafe_ptr()),
                                                                             Int64(n), dst, Int64(need))
                plugin_check(self.reader_addr, rc, "reader `" + self.reader_name + "`: decode(`" + camera + "`, " + String(n) + " frames)")
                plugin_call_end(token)
                self._unlock()
            except e:
                plugin_call_end(token)
                self._unlock()
                raise e^
        _ = len(cam)
        _ = len(eps)


struct Dataset(DecoderSource, Movable):
    var root: String
    var repo: String                 # the folder's name
    var version: String              # info.json's codebase_version (v3.x)
    var fps: Float64
    var robot: String
    var real_root: String            # `root` with links resolved (`trust.real_root`)
    var trust: FileTrust             # which files the dataset may open (robot/trust.mojo)
    var cameras: List[String]        # the features whose dtype is "video", in info.json's order
    var cam_h: List[Int]             # each camera's frame height and width as info.json states them (0: not stated)
    var cam_w: List[Int]
    var video_path: String           # the reader's template (LeRobot's info.json video_path); informational: decode reads the video refs
    var total_episodes: Int
    var total_frames: Int
    var episodes: SharedTable
    var frames: SharedTable
    var tasks: SharedTable
    var data_files: Int
    var open_seconds: Float64        # what open_lerobot took
    var _ep_index: Dict[Int, Int]    # episode_index -> its row in `episodes`
    # the video refs, filled by the reader, per camera (info.json's order) and per row of `episodes`:
    var _vfile: List[List[String]]   # the MP4 file the episode's frames are in ("" when the episode names none)
    var _vfrom: List[List[Float64]]  # the episode's first time in that file (from_timestamp)
    var _vto: List[List[Float64]]    # and its end (to_timestamp)
    var _vto_err: List[String]       # "" or what asking for the end raises (the reader's episodes have no such column)
    var max_decoders: Int            # decoders kept open at once (MAX_DECODERS): one more closes the least recently used
    var _open: OpenDecoders          # the MP4 files with a decoder open
    var decoder: String              # the decoder choice for every file ("auto", "nvdec" or a plugin's name; set_decoder)
    var reader: String               # the reader that filled it: "lerobot", or a reader plugin's name (F-241)
    var info_json: String            # the reader's info JSON (LeRobot: meta/info.json's text)
    var own_reader: Int              # an OWN_FRAMES reader plugin's descriptor (0: the frames are decoded from the video refs)
    var own_source: Int              # its open source (closed when the last ArcPointer[OwnSource] drops)
    var _own: ArcPointer[OwnSource]  # reference-counted OWN_FRAMES handle shared safely with Loader
    var source_file: String          # F-250: real path of the source file when opened from a single file (e.g. a .mcap bag); "" for folders
    var _lazy: ArcPointer[_LazyState]

    def __init__(out self, root: String, var trust: FileTrust):
        self.root = root
        self.repo = trust.repo
        self.version = String()
        self.fps = 0.0
        self.robot = String()
        self.real_root = trust.real_root
        self.trust = trust^
        self.cameras = List[String]()
        self.cam_h = List[Int]()
        self.cam_w = List[Int]()
        self.video_path = String()
        self.total_episodes = 0
        self.total_frames = 0
        self.episodes = Table.empty().share()
        self.frames = Table.empty().share()
        self.tasks = Table.empty().share()
        self.data_files = 0
        self.open_seconds = 0.0
        self._ep_index = Dict[Int, Int]()
        self._vfile = List[List[String]]()
        self._vfrom = List[List[Float64]]()
        self._vto = List[List[Float64]]()
        self._vto_err = List[String]()
        self.max_decoders = MAX_DECODERS
        self._open = OpenDecoders(MAX_DECODERS)
        self.decoder = String("auto")
        self.reader = String("lerobot")
        self.info_json = String()
        self.own_reader = 0
        self.own_source = 0
        self._own = ArcPointer(OwnSource())
        self.source_file = String()
        self._lazy = ArcPointer(_LazyState())

    def set_own_source(mut self, reader_addr: Int, source: Int):
        """Registers an `OMX_CAP_OWN_FRAMES` plugin source under reference-counted `ArcPointer[OwnSource]`."""
        self.own_reader = reader_addr
        self.own_source = source
        self._own = ArcPointer(OwnSource(reader_addr, source, self.reader, self.cameras.copy(), self._ep_index.copy()))

    def own_frames(self) -> Bool:
        """Whether a reader plugin decodes this dataset's pixels itself (OMX_CAP_OWN_FRAMES): no video files, no decoders."""
        return self._own[].reader_addr != 0

    def own_frame_size(self, camera: String, episode: Int) raises -> Tuple[Int, Int]:
        """Height and width of `camera`'s frames of `episode` from the reader plugin's frame_size (checked: 1 .. 65,536 each)."""
        _ = self.camera_index(camera)
        _ = self.episode_row(episode)
        return self._own[].frame_size(camera, episode)

    def own_size_of(self, episodes: List[Int], camera: String) raises -> Tuple[Int, Int]:
        """The one frame size of these rows (each distinct episode asked once); another size among them raises (one size a call)."""
        if len(episodes) == 0:
            raise fail(OMX_E_ARG, "frames: no rows")
        _ = self.camera_index(camera)
        for e in episodes:
            _ = self.episode_row(e)
        return self._own[].size_of(episodes, camera)

    def own_decode(self, episodes: List[Int], times: List[Float64], camera: String, hw: Tuple[Int, Int], dst: Int, dst_bytes: Int) raises:
        """The reader plugin's decode of these rows into host memory `dst` (n * 3 * h * w bytes)."""
        self._own[].decode(episodes, times, camera, hw, dst, dst_bytes)

    def _set_lazy(mut self, loader: Int, ep_task_ready: Bool, frames_schema: SharedTable, var data_paths: List[String],
                  data_tpl: String, var task_keys: List[Int], var task_vals: List[String]):
        """F-244: configures deferred materialization for a LeRobot dataset."""
        self._lazy[].loader = loader
        self._lazy[].state[0] = 1 if ep_task_ready else 0
        self._lazy[].state[1] = 0
        self._lazy[].episodes = self.episodes
        self._lazy[].first_episodes = self.episodes
        self._lazy[].frames = self.frames
        self._lazy[].frames_schema = frames_schema
        self._lazy[].data_paths = data_paths^
        self._lazy[].data_tpl = data_tpl
        self._lazy[].task_keys = task_keys^
        self._lazy[].task_vals = task_vals^

    def episode_tasks_ready(self) -> Bool:
        if self._lazy[].loader == 0:
            return True
        var st = Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(self._lazy[].state.unsafe_ptr()))
        return Atomic[Scalar[DType.int64]].load(st) != 0

    def frames_loaded(self) -> Bool:
        if self._lazy[].loader == 0:
            return True
        var st = Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(self._lazy[].state.unsafe_ptr()))
        return Atomic[Scalar[DType.int64]].load(st + 1) != 0

    def frame_count(self) -> Int:
        """Total frames in the dataset: metadata count until `frames` is loaded, then the table's exact row count."""
        if self._lazy[].loader == 0:
            return self.frames.rows()
        if self.frames_loaded():
            return self._lazy[].frames.rows()
        return self.total_frames

    def episodes_meta(self) -> SharedTable:
        """The episodes table without reading `data/` (`task` may be NULL until `episode_tasks_ready()` is True)."""
        return self._lazy[].episodes if self._lazy[].loader != 0 else self.episodes

    def frames_schema(self) -> SharedTable:
        """The frames columns (names, kinds, VECTOR dims, `<camera>.file`, `<camera>.ts`), 0 rows until `frames_loaded()`."""
        if self._lazy[].loader == 0:
            return self.frames
        return self._lazy[].frames if self.frames_loaded() else self._lazy[].frames_schema

    def _materialize(self, mode: Int) raises:
        if self._lazy[].loader == 0:
            return
        var lk = Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(self._lazy[].lock.unsafe_ptr()))
        while True:
            var free = Int64(0)
            if Atomic[Scalar[DType.int64]].compare_exchange(lk, free, 1):
                break
            comptime if THREADS:
                _ = external_call["sched_yield", Int32]()
        try:
            ref lz = Pointer[_LazyState, MutAnyOrigin](unsafe_from_address=Int(UnsafePointer(to=self._lazy[])))[]
            var st = Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(lz.state.unsafe_ptr()))
            var slot = 0 if mode == 0 else 1
            if Atomic[Scalar[DType.int64]].load(st + slot) == 0:
                _call_fn[_FnLazy](lz.loader)(Int(UnsafePointer(to=self)), mode)
                Atomic[Scalar[DType.int64]].store(st, 1)
                if mode == 1:
                    Atomic[Scalar[DType.int64]].store(st + 1, 1)
        except e:
            Atomic[Scalar[DType.int64]].store(lk, 0)
            raise e^
        Atomic[Scalar[DType.int64]].store(lk, 0)

    def ensure_episode_tasks(self) raises:
        if not self.episode_tasks_ready():
            self._materialize(0)

    def ensure_frames(self) raises:
        if not self.frames_loaded():
            self._materialize(1)

    def episodes_table(self) raises -> SharedTable:
        """The full episodes table (materializing `task` on first use when `meta/episodes` did not carry it)."""
        self.ensure_episode_tasks()
        return self._lazy[].episodes if self._lazy[].loader != 0 else self.episodes

    def frames_table(self) raises -> SharedTable:
        """The full frames table (reading `data/**/*.parquet` once on first use)."""
        self.ensure_frames()
        return self._lazy[].frames if self._lazy[].loader != 0 else self.frames

    def sql_needs(self, query: String) -> Tuple[Bool, Bool]:
        """F-244: whether `query` touches `frames` or (when episode tasks are not yet ready) `episodes.task` / `SELECT *`."""
        if self._lazy[].loader == 0 or self.frames_loaded():
            return (False, False)
        var toks = List[String]()
        _ = toks^
        try:
            var ts = lex_sql(query)
            var need_frames = False
            var has_episodes = False
            var has_task_or_star = False
            for k in range(len(ts)):
                ref t = ts[k]
                var after_as = k > 0 and ts[k - 1].kind == T_IDENT and ts[k - 1].up == "AS"
                if (t.kind == T_IDENT or t.kind == T_QIDENT) and not after_as:
                    var up = t.up.upper() if t.kind == T_QIDENT else t.up         # a quoted name keeps its case, and names match without it
                    if up == "FRAMES":
                        need_frames = True
                    elif up == "EPISODES":
                        has_episodes = True
                    elif up == "TASK":
                        has_task_or_star = True
                elif t.kind == T_SYM and t.text == "*":
                    var is_count_star = (k >= 2 and k + 1 < len(ts) and ts[k - 2].kind == T_IDENT and ts[k - 2].up == "COUNT" and
                                         ts[k - 1].kind == T_SYM and ts[k - 1].text == "(" and ts[k + 1].kind == T_SYM and ts[k + 1].text == ")")
                    if not is_count_star:
                        has_task_or_star = True
            var need_tasks = not need_frames and not self.episode_tasks_ready() and has_episodes and has_task_or_star
            return (need_frames, need_tasks)
        except:
            return (False, False)

    def catalog_for_sql(self, query: String) raises -> Catalog:
        """A catalog for `query`, materializing `frames` or `episodes.task` only when the query names them."""
        var need = self.sql_needs(query)
        if need[0]:
            self.ensure_frames()
        elif need[1]:
            self.ensure_episode_tasks()
        var cat = Catalog()
        cat.add_table("episodes", self.episodes_meta())
        cat.add_table("frames", self.frames_table() if self.frames_loaded() else self.frames_schema())
        cat.add_table("tasks", self.tasks)
        return cat^

    def catalog(self) raises -> Catalog:
        """A catalog with the dataset's full tables under `episodes`, `frames` and `tasks` (shared, nothing copied)."""
        var cat = Catalog()
        cat.add_table("episodes", self.episodes_table())
        cat.add_table("frames", self.frames_table())
        cat.add_table("tasks", self.tasks)
        return cat^

    def decoders_open(self) -> Int:
        return len(self._open)

    def decoders_made(self) -> Int:
        """NVDEC decoders created since the dataset was opened. A file past `max_decoders` takes over another's when codec and size are
        the same, so this stays near `decoders_open()` (F-263)."""
        return self._open.made()

    def set_decoder(mut self, choice: String) raises:
        """The decoder every file is decoded with from now on: "auto" (NVDEC on a GPU, else the best registered plugin for the codec),
        "nvdec", or a registered decoder plugin's name (OMX_E_PLUGIN for an unknown one, checked now). A new choice closes the
        decoders open (each file reopens with it on its next frames call)."""
        var want = choice if choice.byte_length() > 0 else String("auto")
        check_decoder_name(want)
        if want == self.decoder:
            return
        self._open.clear()
        self.decoder = want

    def camera_index(self, camera: String) raises -> Int:
        for i in range(len(self.cameras)):
            if self.cameras[i] == camera:
                return i
        var known = String()
        for i in range(len(self.cameras)):
            known += (", " if i > 0 else "") + self.cameras[i]
        raise fail(OMX_E_ARG, "dataset `" + self.repo + "` has no camera `" + camera + "` (it has: " + (known if len(self.cameras) > 0 else "none") + ")")

    def episode_row(self, episode: Int) raises -> Int:
        var r = self._ep_index.get(episode, -1)
        if r < 0:
            raise fail(OMX_E_ARG, "dataset `" + self.repo + "`: no episode " + String(episode))
        return r

    def video_file(self, camera: String, episode: Int) raises -> String:
        """The MP4 file `camera`'s frames of `episode` are in (the reader's video refs)."""
        var k = self.camera_index(camera)
        var r = self.episode_row(episode)
        var path = self._vfile[k][r]
        if path.byte_length() == 0:
            raise fail(OMX_E_FORMAT, "dataset `" + self.repo + "`: episode " + String(episode) + " names no video file for `" + camera + "`")
        return path

    def video_span(self, camera: String, episode: Int) raises -> Tuple[Float64, Float64]:
        """The episode's first and last time in its MP4 file (the reader's video refs; LeRobot: from_timestamp and to_timestamp)."""
        var r = self.episode_row(episode)
        var k = self.camera_index(camera)                              # the one camera lookup (an unknown camera: OMX_E_ARG, naming the ones there are)
        if self._vto_err[k].byte_length() > 0:
            raise fail(OMX_E_FORMAT, self._vto_err[k])
        return (self._vfrom[k][r], self._vto[k][r])

    def _files_of(self, episodes: List[Int], camera: String) raises -> Tuple[List[String], List[Int]]:
        """The distinct MP4 files the rows' frames are in (first-use order), and each row's file."""
        _ = self.camera_index(camera)
        var files = List[String]()
        var which = List[Int](capacity=len(episodes))
        var seen = Dict[String, Int]()
        for i in range(len(episodes)):
            var path = self.video_file(camera, episodes[i])
            var k = seen.get(path, -1)
            if k < 0:
                k = len(files)
                seen[path] = k
                files.append(path)
            which.append(k)
        return (files^, which^)

    def frame_size(mut self, camera: String, episode: Int, ctx: DeviceContext) raises -> Tuple[Int, Int]:
        """Height and width of `camera`'s frames of `episode` (opens, and keeps, its file's decoder)."""
        if self.own_frames():
            return self.own_frame_size(camera, episode)
        var d = self._decoder(self.video_file(camera, episode), ctx)
        return (d[].height(), d[].width())

    def decoder_name(mut self, camera: String, episode: Int, ctx: DeviceContext) raises -> String:
        """The decoder that decodes `camera`'s file of `episode` (opens, and keeps, it): "nvdec", "dav1d", ..."""
        if self.own_frames():
            return self.reader.copy()                    # the reader plugin decodes its own pixels
        return self._decoder(self.video_file(camera, episode), ctx)[].name.copy()

    def frames_size(mut self, episodes: List[Int], camera: String, ctx: DeviceContext) raises -> Tuple[Int, Int]:
        """Height and width of the frames `frames_at` returns for these rows: info.json's size of the camera, or (when it states none) the
        first file's decoder's. Opens nothing when info.json states it; a file of another size raises when it is decoded."""
        if self.own_frames():
            return self.own_size_of(episodes, camera)
        return self._size_of(self._files_of(episodes, camera), camera, ctx)

    def _size_of(mut self, files: Tuple[List[String], List[Int]], camera: String, ctx: DeviceContext) raises -> Tuple[Int, Int]:
        var k = self.camera_index(camera)
        if self.cam_h[k] > 0 and self.cam_w[k] > 0:
            return (self.cam_h[k], self.cam_w[k])
        if len(files[0]) == 0:
            raise fail(OMX_E_ARG, "frames: no rows")
        var d = self._decoder(files[0][0], ctx)
        return (d[].height(), d[].width())

    def frames_peak(self, episodes: List[Int], camera: String, hw: Tuple[Int, Int]) raises -> Int:
        """The device bytes `frames_at` holds at once for these rows: the output, plus the largest file's batch when they span several files."""
        return _peak_of(self._files_of(episodes, camera), hw)

    def check_inside(self, path: String) raises:
        """Raises unless `path`, links resolved, is a file the dataset may read (`FileTrust.check`: inside the dataset's folder, or its
        Hugging Face repo's blobs). A path that does not resolve passes (opening the file then says it is missing)."""
        self.trust.check(path)

    def open_decoder(mut self, path: String, ctx: DeviceContext, part: Int = 0) raises -> _DecP:
        return self._decoder(path, ctx, part)

    def nvdec_engines(mut self, d: FrameDecoder) -> Int:
        return self._open.engines(d)

    def decoders_at_once(self, engines: Int) -> Int:
        """Half of those kept, or one an engine: a dataset's two cameras do not push each other's decoders out at every call."""
        return min(self.max_decoders, max(self.max_decoders // 2, engines))

    def size_error(self, path: String, camera: String, have_w: Int, have_h: Int, w: Int, h: Int) -> Error:
        return _size_error(path, camera, have_w, have_h, w, h)

    def _decoder(mut self, path: String, ctx: DeviceContext, part: Int = 0) raises -> _DecP:
        """The kept decoder of `path`, or a new one (another file gives its decoder up first when `max_decoders` have one: `OpenDecoders`)."""
        self._open.limit = self.max_decoders
        var kept = self._open.find(path, part)
        if kept:
            kept.value()[].use(ctx)
            return kept.value()
        self.check_inside(path)
        var f = self.trust.open(path)                    # checked again once open; the decoder reads that very file
        var rp = self.trust.read_path(f, path)
        try:
            var dec = FrameDecoder(rp, ctx, self.decoder)
            close_quietly(f)                             # (the decoder keeps its own mapping of the file)
            return self._open.keep(path, dec^, part)
        except e:
            close_quietly(f)
            raise reword(e, rp, path)


def frames_that_fit(files: Tuple[List[String], List[Int]], hw: Tuple[Int, Int], room: Int) -> Int:
    """How many frames of this size a call can surely ask for within `room` bytes (a BudgetError's max_frames): the output
    alone for one file; twice that when the rows span several files (the output plus at most one file's batch)."""
    var frame = 3 * hw[0] * hw[1]
    if frame <= 0:
        return 0
    return room // frame if len(files[0]) <= 1 else room // (2 * frame)


def _peak_of(files: Tuple[List[String], List[Int]], hw: Tuple[Int, Int]) -> Int:
    var n = len(files[1])
    var frame = 3 * hw[0] * hw[1]
    if len(files[0]) <= 1:
        return n * frame
    var cnt = List[Int](length=len(files[0]), fill=0)
    var most = 0
    for i in range(n):
        cnt[files[1][i]] += 1
        most = max(most, cnt[files[1][i]])
    return (n + most) * frame



# ── frames ───────────────────────────────────────────────────────────────────────────────────────────────────────

def _time_in_file(ds: Dataset, camera: String, episode: Int, t: Float64) raises -> Float64:
    """The reference's rule (robot/decode.py): from_timestamp + t, t clamped to [0, to - from - 1 ms]."""
    if t != t:
        raise fail(OMX_E_ARG, "frames: a time is NaN")
    var span = ds.video_span(camera, episode)
    var room = max(span[1] - span[0] - 1e-3, 0.0)
    return span[0] + min(max(t, 0.0), room)


def _size_error(path: String, camera: String, have_w: Int, have_h: Int, w: Int, h: Int) -> Error:
    return fail(OMX_E_FORMAT, "frames: `" + path + "` holds " + String(have_w) + "x" + String(have_h) + " pictures, `" + camera + "` is " +
                String(w) + "x" + String(h) + " (the reader's stated size, or the call's first file): one call returns frames of one size")


def _same_size(d: _DecP, path: String, camera: String, h: Int, w: Int) raises:
    if d[].width() != w or d[].height() != h:
        raise _size_error(path, camera, d[].width(), d[].height(), w, h)


def frames(mut ds: Dataset, episode: Int, times: List[Float64], camera: String, ctx: DeviceContext) raises -> DeviceBuffer[DType.uint8]:
    """The frames of `episode` at `times` (seconds from the episode's start, clamped into it as the reference does), from `camera`'s video,
    decoded on the GPU: uint8 (N, 3, H, W) in device memory on `ctx`, in the order asked."""
    var eps = List[Int](length=len(times), fill=episode)
    return frames_at(ds, eps, times, camera, ctx)


def frames_at(mut ds: Dataset, episodes: List[Int], times: List[Float64], camera: String, ctx: DeviceContext,
              budget: Int = -1) raises -> DeviceBuffer[DType.uint8]:
    """Frames for many (episode, seconds) rows, from any files: decoded per file (one kept decoder each), returned in the order given as uint8
    (N, 3, H, W) in device memory on `ctx`. What the call holds on the device at its peak (`frames_peak`: the output, plus the largest file's
    batch when the rows span several files) must fit `budget` bytes (default: `gpu_budget(ctx)`), checked before anything is decoded."""
    var n = len(times)
    if len(episodes) != n:
        raise fail(OMX_E_ARG, "frames_at: " + String(len(episodes)) + " episodes and " + String(n) + " times")
    if ds.own_frames():
        return own_frames_at(ds, episodes, times, camera, ctx, budget)
    var files = ds._files_of(episodes, camera)
    return frames_of_files(ds, files, episodes, times, camera, ctx, budget)


def own_frames_from_source(own: ArcPointer[OwnSource], episodes: List[Int], times: List[Float64], camera: String,
                           ctx: DeviceContext, budget: Int = -1) raises -> DeviceBuffer[DType.uint8]:
    """`own_frames_at` over a reference-counted `ArcPointer[OwnSource]` (safe across threads and after `Dataset` close)."""
    var n = len(times)
    if n == 0:
        return ctx.enqueue_create_buffer[DType.uint8](1)
    var hw = own[].size_of(episodes, camera)
    var need = n * 3 * hw[0] * hw[1]
    var room = budget if budget >= 0 else memory_budget(ctx)
    if need > room:
        var per = 3 * hw[0] * hw[1]
        raise budget_fail("frames: " + String(n) + " frames of 3 x " + String(hw[0]) + " x " + String(hw[1]) + " need " + human_bytes(need) +
                          " of device memory, " + human_bytes(room) + " can be used; ask for fewer frames a call", need, room, room // per)
    var host = List[UInt8](length=need, fill=0)
    own[].decode(episodes, times, camera, hw, Int(host.unsafe_ptr()), need)
    var out = ctx.enqueue_create_buffer[DType.uint8](need)
    ctx.enqueue_copy(dst_buf=out, src_ptr=host.unsafe_ptr())
    ctx.synchronize()
    _ = len(host)
    return out^


def own_frames_at(mut ds: Dataset, episodes: List[Int], times: List[Float64], camera: String, ctx: DeviceContext,
                  budget: Int = -1) raises -> DeviceBuffer[DType.uint8]:
    """`frames_at` for a dataset whose reader plugin decodes its own pixels (OMX_CAP_OWN_FRAMES): the plugin's decode into host
    memory, checked against the budget first (the output on `ctx`), then copied onto `ctx`."""
    var n = len(times)
    if n == 0:
        return ctx.enqueue_create_buffer[DType.uint8](1)
    for e in episodes:
        _ = ds.episode_row(e)
    _ = ds.camera_index(camera)
    return own_frames_from_source(ds._own, episodes, times, camera, ctx, budget)


def frames_of_files(mut ds: Dataset, files: Tuple[List[String], List[Int]], episodes: List[Int], times: List[Float64], camera: String,
                    ctx: DeviceContext, budget: Int = -1, dst: Int = 0) raises -> DeviceBuffer[DType.uint8]:
    """`frames_at` with the rows' files already found (`ds._files_of(episodes, camera)`: the C interface finds them once for its checks). `dst`: on a CPU
    context, the caller's memory to decode into (the buffer returned only points at it)."""
    var n = len(times)
    if len(episodes) != n or len(files[1]) != n:
        raise fail(OMX_E_ARG, "frames_at: " + String(len(episodes)) + " episodes and " + String(n) + " times")
    var at = List[Float64](capacity=n)
    for i in range(n):
        at.append(_time_in_file(ds, camera, episodes[i], times[i]))
    if n == 0:
        return ctx.enqueue_create_buffer[DType.uint8](1)
    var hw = ds._size_of(files, camera, ctx)
    var h = hw[0]
    var w = hw[1]
    var frame = 3 * h * w
    var room = budget if budget >= 0 else memory_budget(ctx)
    if dst != 0 and on_gpu(ctx):
        raise fail(OMX_E_ARG, "frames: only a CPU context decodes into the caller's memory")
    var need = _peak_of(files, hw) if dst == 0 else n * frame
    if need > room:
        raise budget_fail("frames: " + String(n) + " frames of 3 x " + String(h) + " x " + String(w) + " need " + human_bytes(need) +
                          " of device memory, " + human_bytes(room) + " can be used; ask for fewer frames a call", need, room,
                          frames_that_fit(files, hw, room))
    if dst != 0:
        var theirs = DeviceBuffer[DType.uint8](ctx, UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=dst), n * frame, owning=False)
        _ = frames_side_by_side(ds, files, at, camera, h, w, theirs, ctx)
        return theirs^
    if len(files[0]) == 1:
        var d = ds._decoder(files[0][0], ctx)
        if splits_a_file(d[], n):
            var whole = ctx.enqueue_create_buffer[DType.uint8](n * frame)
            _ = frames_side_by_side(ds, files, at, camera, h, w, whole, ctx, spare=room - n * frame)
            return whole^
        var buf = d[].frames_within(at, room)
        _same_size(d, files[0][0], camera, h, w)
        return buf^
    var out = ctx.enqueue_create_buffer[DType.uint8](n * frame)
    _ = frames_side_by_side(ds, files, at, camera, h, w, out, ctx, spare=room - n * frame)
    return out^


def windows(ds: Dataset, deltas_s: List[Float64], columns: List[String] = List[String](),
            anchors: Optional[SharedTable] = None, by_col: String = "episode_index",
            time_col: String = "timestamp", direction: Int = ASOF_NEAREST,
            has_tol: Bool = False, tol_s: Float64 = 0.0, device: Int = AUTO) raises -> Table:
    """F-249: expands `anchors` (default: `ds.frames_table()`) across `deltas_s` seconds (e.g. `[-0.2, -0.1, 0.0]`),
    clamping each horizon target within its episode's `[ep_min, ep_max]` in `ds.frames_table()` (LeRobot's rule)."""
    var src = ds.frames_table()
    var spine = anchors.value() if anchors else src
    var r_time = src.index(time_col)
    if r_time < 0:
        raise fail(OMX_E_ARG, "windows: dataset frames table has no `" + time_col + "` column")
    var l_time = spine.index(time_col)
    if l_time < 0:
        raise fail(OMX_E_ARG, "windows: anchors table has no `" + time_col + "` column")
    var l_by = List[Int]()
    var r_by = List[Int]()
    if by_col.byte_length() > 0:
        for part in by_col.split(","):
            var p = String(part.strip())
            if p.byte_length() == 0:
                continue
            var rb = src.index(p)
            if rb < 0:
                raise fail(OMX_E_ARG, "windows: dataset frames table has no `" + p + "` column")
            var lb = spine.index(p)
            if lb < 0:
                raise fail(OMX_E_ARG, "windows: anchors table has no `" + p + "` column")
            l_by.append(lb)
            r_by.append(rb)
    var r_cols = List[Int]()
    for nm in columns:
        var c = src.index(nm)
        if c < 0:
            raise fail(OMX_E_ARG, "windows: dataset frames table has no `" + nm + "` column")
        r_cols.append(c)
    try:
        return asof_windows(spine, src, deltas_s, l_time, r_time, l_by^, r_by^, r_cols^,
                            direction=direction, has_tol=has_tol, tol_s=tol_s, device=device)
    except e:
        var msg = String(e)
        if "no GPU" in msg or ("GPU" in msg and "available" in msg):
            raise fail(OMX_E_NO_GPU, msg)
        raise fail(OMX_E_ARG, msg)
