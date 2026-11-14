"""A LeRobot v3 dataset opened where it sits, in the engine (F-227; the Python reference is `omxcore.robot.open_lerobot`, robot/dataset.py).

    var ds = open_lerobot("/path/to/dataset")          # meta/info.json, tasks, episodes and data Parquet; video stays in its MP4 files
    ds.episodes / ds.frames / ds.tasks                  # SharedTables
    var cat = ds.catalog()                              # "episodes", "frames", "tasks" for SQL
    var buf = frames(ds, episode, times, camera, ctx)   # uint8 (N, 3, H, W) on the GPU, decoded by NVDEC
    var buf = frames_at(ds, episodes, times, camera, ctx)   # many (episode, seconds) rows, any files, in the order given

The tables (what the reference has, plus `robot`):
- `episodes`: every column of meta/episodes/**/*.parquet except the `stats/...` ones (episode_index, length, data/..., videos/<camera>/chunk_index,
  file_index, from_timestamp, to_timestamp, LeRobot's `tasks` list as TEXT when the files have it), sorted by episode_index; then `task` (TEXT: the
  task of the episode's first frame's lowest task_index, from tasks.parquet: LIBERO's episodes have no `tasks` column), `seconds` (FLOAT: length / fps)
  and `robot` (TEXT: info.json's robot_type, "unknown" without one).
- `frames`: every column of data/**/*.parquet in file order (state and action as VECTOR, F-228), then per camera `<camera>.file` (TEXT: the MP4 path)
  and `<camera>.ts` (FLOAT: the episode's from_timestamp + the frame's timestamp, both as float64, the reference's sum); NULL for a frame whose episode
  the episodes files do not list.
- `tasks`: task_index (INT), task (TEXT).

Reading: each Parquet file is read by `read_parquet` (memory-mapped; F-228 for lists), files of one kind are appended into one table, their
columns matched by name (the first file's order; a missing or extra column raises naming the file); the rows are copied once into the joined
columns (the reader's own decode is the only other copy). The folders are walked without following a folder that is a symbolic link (a link
back up would read the same files again, or forever; the reference's `rglob` does not follow them either), at most PARQUET_MAX_DEPTH folders
deep, PARQUET_MAX_FILES files of one kind and WALK_MAX_ENTRIES entries (files and folders) below each of data/ and meta/episodes/.

Trust (robot/trust.mojo, F-227 S1): the folder is untrusted. Paths from info.json (video_path with each camera key filled in, data_path) must
be relative without a `..` part, a backslash or a NUL (open raises otherwise). Every file read (meta/info.json, meta/tasks.parquet, the
episodes and data files, each MP4 before its decoder opens) must be, links resolved, inside the dataset's folder or, for a Hugging Face
snapshot, in its own repo's blob store; the file that was opened is checked again by its /proc/self/fd path and read through it. A root
that resolves to `/` is refused.

Video is not touched until frames are asked for: a `VideoDecoder` per MP4 file is opened on first use and kept, at most `max_decoders`
(MAX_DECODERS, 16) at once: opening one more first closes the least recently used (`decoders_open()`). Each call is checked against the
GPU's budget (`gpu_budget`) before any file is opened or anything allocated, sized from info.json's `video.height` / `video.width` (or its
`shape`) of the camera, or the first file's decoder when info.json states neither; a file whose pictures are another size raises.
"""
from std.os import listdir
from std.os.path import isdir, isfile, exists, islink, realpath
from std.time import perf_counter_ns
from std.memory.alloc import unsafe_alloc
from max.gpu.host import DeviceContext, DeviceBuffer
from ...table import Table, SharedTable, Column, ColumnKind, INT, DECIMAL, TEXT, DATE, BOOL, FLOAT, VECTOR
from ...parquet import read_parquet, parquet_columns, ParquetResult
from ...bind import Catalog
from ..json import parse_json, JsonDoc, J_STR, J_NUM, J_OBJ, J_ARR
from ..trust import FileTrust, reword, close_quietly
from ..video.nvdec import VideoDecoder
from ...gpu import gpu_budget, human_bytes


comptime _DecP = UnsafePointer[VideoDecoder, MutAnyOrigin]
comptime MAX_DECODERS = 16           # video decoders a dataset keeps open at once (~3 MB of GPU memory each at 256x256, more at 1080p)
comptime PARQUET_MAX_DEPTH = 16      # folders below data/ or meta/episodes/ (LeRobot v3 uses 1: chunk-NNN/)
comptime PARQUET_MAX_FILES = 100000  # Parquet files of one kind (LIBERO: 377 data files)
comptime WALK_MAX_ENTRIES = 1000000  # entries (files and folders, any name) walked below data/ or meta/episodes/


struct LeRobotDataset(Movable):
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
    var video_path: String           # info.json's template: videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4
    var total_episodes: Int
    var total_frames: Int
    var episodes: SharedTable
    var frames: SharedTable
    var tasks: SharedTable
    var data_files: Int
    var open_seconds: Float64        # what open_lerobot took
    var _ep_index: Dict[Int, Int]    # episode_index -> its row in `episodes`
    var max_decoders: Int            # decoders kept open at once (MAX_DECODERS): one more closes the least recently used
    var _paths: List[String]         # MP4 files with a decoder open ...
    var _decoders: List[Int]         # ... the decoders (heap addresses, freed when closed or in __del__) ...
    var _used: List[Int]             # ... and when each was last asked for (a tick of `_tick`)
    var _tick: Int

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
        self.max_decoders = MAX_DECODERS
        self._paths = List[String]()
        self._decoders = List[Int]()
        self._used = List[Int]()
        self._tick = 0

    def __del__(deinit self):
        for i in range(len(self._decoders)):
            var p = _DecP(unsafe_from_address=self._decoders[i])
            _ = p.take_pointee()
            p.free()

    def catalog(self) -> Catalog:
        """A catalog with the dataset's tables under `episodes`, `frames` and `tasks` (shared, nothing copied)."""
        var cat = Catalog()
        cat.add_table("episodes", self.episodes)
        cat.add_table("frames", self.frames)
        cat.add_table("tasks", self.tasks)
        return cat^

    def decoders_open(self) -> Int:
        return len(self._decoders)

    def camera_index(self, camera: String) raises -> Int:
        for i in range(len(self.cameras)):
            if self.cameras[i] == camera:
                return i
        var known = String()
        for i in range(len(self.cameras)):
            known += (", " if i > 0 else "") + self.cameras[i]
        raise Error("dataset `" + self.repo + "` has no camera `" + camera + "` (it has: " + (known if len(self.cameras) > 0 else "none") + ")")

    def episode_row(self, episode: Int) raises -> Int:
        var r = self._ep_index.get(episode, -1)
        if r < 0:
            raise Error("dataset `" + self.repo + "`: no episode " + String(episode))
        return r

    def video_file(self, camera: String, episode: Int) raises -> String:
        """The MP4 file `camera`'s frames of `episode` are in."""
        _ = self.camera_index(camera)
        var r = self.episode_row(episode)
        var e = self.episodes
        var ci = e.column("videos/" + camera + "/chunk_index")
        var fi = e.column("videos/" + camera + "/file_index")
        if e.is_null(ci, r) or e.is_null(fi, r):
            raise Error("dataset `" + self.repo + "`: episode " + String(episode) + " names no video file for `" + camera + "`")
        return self.root + "/" + video_relpath(self.video_path, camera, Int(e.get(ci, r)), Int(e.get(fi, r)))

    def video_span(self, camera: String, episode: Int) raises -> Tuple[Float64, Float64]:
        """The episode's from_timestamp and to_timestamp in its MP4 file."""
        var r = self.episode_row(episode)
        var e = self.episodes
        var a = e.column("videos/" + camera + "/from_timestamp")
        var b = e.column("videos/" + camera + "/to_timestamp")
        return (e.get_float(a, r), e.get_float(b, r))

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
        var d = self._decoder(self.video_file(camera, episode), ctx)
        return (d[].height(), d[].width())

    def frames_size(mut self, episodes: List[Int], camera: String, ctx: DeviceContext) raises -> Tuple[Int, Int]:
        """Height and width of the frames `frames_at` returns for these rows: info.json's size of the camera, or (when it states none) the
        first file's decoder's. Opens nothing when info.json states it; a file of another size raises when it is decoded."""
        return self._size_of(self._files_of(episodes, camera), camera, ctx)

    def _size_of(mut self, files: Tuple[List[String], List[Int]], camera: String, ctx: DeviceContext) raises -> Tuple[Int, Int]:
        var k = self.camera_index(camera)
        if self.cam_h[k] > 0 and self.cam_w[k] > 0:
            return (self.cam_h[k], self.cam_w[k])
        if len(files[0]) == 0:
            raise Error("frames: no rows")
        var d = self._decoder(files[0][0], ctx)
        return (d[].height(), d[].width())

    def frames_peak(self, episodes: List[Int], camera: String, hw: Tuple[Int, Int]) raises -> Int:
        """The device bytes `frames_at` holds at once for these rows: the output, plus the largest file's batch when they span several files."""
        return _peak_of(self._files_of(episodes, camera), hw)

    def check_inside(self, path: String) raises:
        """Raises unless `path`, links resolved, is a file the dataset may read (`FileTrust.check`: inside the dataset's folder, or its
        Hugging Face repo's blobs). A path that does not resolve passes (opening the file then says it is missing)."""
        self.trust.check(path)

    def _decoder(mut self, path: String, ctx: DeviceContext) raises -> _DecP:
        """The kept decoder of `path`, or a new one (closing the least recently used first when `max_decoders` are open)."""
        self._tick += 1
        for i in range(len(self._paths)):
            if self._paths[i] == path:
                self._used[i] = self._tick
                return _DecP(unsafe_from_address=self._decoders[i])
        self.check_inside(path)
        while len(self._decoders) > 0 and len(self._decoders) >= max(self.max_decoders, 1):
            self._close_lru()
        var f = self.trust.open(path)                    # checked again once open; the decoder reads that very file
        var rp = self.trust.read_path(f, path)
        var mem = unsafe_alloc[VideoDecoder](1)
        try:
            mem.unsafe_write(VideoDecoder(rp, ctx))
        except e:
            mem.free()
            close_quietly(f)
            raise reword(e, rp, path)
        close_quietly(f)                                 # (the decoder keeps its own mapping of the file)
        mem[].video.path = path
        self._paths.append(path)
        self._decoders.append(Int(mem))
        self._used.append(self._tick)
        return _DecP(unsafe_from_address=Int(mem))

    def _close_lru(mut self):
        var k = 0
        for i in range(1, len(self._used)):
            if self._used[i] < self._used[k]:
                k = i
        var p = _DecP(unsafe_from_address=self._decoders[k])
        _ = p.take_pointee()
        p.free()
        _ = self._paths.pop(k)
        _ = self._decoders.pop(k)
        _ = self._used.pop(k)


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


# ── opening ──────────────────────────────────────────────────────────────────────────────────────────────────────

def check_relpath(rel: String, what: String) raises:
    """Raises unless `rel` is a relative path that stays below the folder it is joined to: not empty, not absolute, no `..` part, no
    backslash and no NUL (info.json is untrusted: `"video_path": "../../x/{video_key}.mp4"` must not reach a file outside the dataset)."""
    var b = rel.as_bytes()
    var bad = String()
    if len(b) == 0:
        bad = "is empty"
    elif b[0] == UInt8(47):                                    # /
        bad = "is absolute"
    else:
        for i in range(len(b)):
            if b[i] == UInt8(0):
                bad = "holds a NUL"
            elif b[i] == UInt8(92):                            # \
                bad = "holds a backslash"
        if bad.byte_length() == 0:
            for part in rel.split("/"):
                if part == "..":
                    bad = "has a `..` part"
    if bad.byte_length() > 0:
        raise Error(what + " `" + rel + "` " + bad + ": a path in a dataset must be relative and stay inside its folder")


def video_relpath(template: String, camera: String, chunk: Int, file: Int) raises -> String:
    """LeRobot's video_path template filled in: {video_key}, {chunk_index:03d}, {file_index:03d} (any width `:0Nd`, or none). The result must
    pass `check_relpath` (relative, no `..` part, no backslash or NUL), whatever the template or the camera key holds."""
    var out = String()
    var t = template.as_bytes()
    var i = 0
    while i < len(t):
        if t[i] != UInt8(123):                       # {
            out += String(unsafe_from_utf8=t[i:i + 1])
            i += 1
            continue
        var j = i + 1
        while j < len(t) and t[j] != UInt8(125):
            j += 1
        if j >= len(t):
            raise Error("video_path `" + template + "`: a `{` is never closed")
        var field = String(unsafe_from_utf8=t[i + 1:j])
        var name = field
        var width = 0
        var colon = field.find(":")
        if colon >= 0:
            name = String(field[byte=:colon])
            var spec = String(field[byte=colon + 1:])
            if spec.byte_length() < 2 or not spec.endswith("d"):
                raise Error("video_path `" + template + "`: format `" + spec + "` is not read (only `0Nd`)")
            width = Int(String(spec[byte=:spec.byte_length() - 1]))
        if name == "video_key":
            out += camera
        elif name == "chunk_index" or name == "file_index":
            var v = String(chunk if name == "chunk_index" else file)
            while v.byte_length() < width:
                v = "0" + v
            out += v
        else:
            raise Error("video_path `" + template + "`: unknown field `" + name + "`")
        i = j + 1
    check_relpath(out, "video_path `" + template + "` with camera `" + camera + "` makes")
    return out


def _parquet_files(dir: String, real_root: String, max_entries: Int = WALK_MAX_ENTRIES) raises -> List[String]:
    """Every *.parquet under `dir`, recursively, sorted by path (the reference's `sorted(rglob)`). A folder that is a link is not entered (the
    reference's rglob does not follow one either: a link back up read the same file 41 times, two links grew as 2^depth); a file that is a
    link is listed (each is checked when it is opened, `FileTrust.open`). `dir` itself, links resolved, must be inside `real_root`. At most
    PARQUET_MAX_DEPTH folders deep, PARQUET_MAX_FILES files, `max_entries` entries walked (files and folders of any name)."""
    var out = List[String]()
    if not isdir(dir):
        return out^
    var real = realpath(dir)
    if real != real_root and not real.startswith(real_root + "/"):
        raise Error("`" + dir + "` is outside the dataset folder (`" + real + "` with links resolved, the dataset is `" + real_root + "`): refused")
    var stack = List[String]()
    var depth = List[Int]()
    stack.append(dir)
    depth.append(0)
    var walked = 0
    while len(stack) > 0:
        var d = stack.pop()
        var dd = depth.pop()
        var names = listdir(d)
        walked += len(names)
        if walked > max_entries:
            raise Error("`" + dir + "` holds more than " + String(max_entries) + " entries (files and folders, walked below it): refused")
        for name in names:
            var p = d + "/" + name
            if isdir(p):
                if islink(p):
                    continue
                if dd + 1 > PARQUET_MAX_DEPTH:
                    raise Error("`" + p + "` is more than " + String(PARQUET_MAX_DEPTH) + " folders below `" + dir + "`: refused")
                stack.append(p)
                depth.append(dd + 1)
            elif p.endswith(".parquet") and isfile(p):
                out.append(p)
                if len(out) > PARQUET_MAX_FILES:
                    raise Error("`" + dir + "` holds more than " + String(PARQUET_MAX_FILES) + " Parquet files: refused")
    sort(out)
    return out^


def _append_rows(mut dst: Table, src: Table, what: String) raises:
    """`src`'s rows after `dst`'s, its columns matched to dst's by name (any order, as pyarrow does): the same names, kinds, scales and VECTOR
    dimensions (TEXT codes remapped into dst's dictionary); a column missing or extra raises naming it."""
    var at = List[Int](capacity=dst.columns())               # dst column -> src column
    for c in range(dst.columns()):
        var k = src.index(dst.name(c))
        if k < 0:
            raise Error(what + " has no column `" + dst.name(c) + "` (the files before it have it)")
        if dst.kind(c) != src.kind(k) or dst.scale(c) != src.scale(k) or dst.dim(c) != src.dim(k):
            raise Error(what + ": column `" + dst.name(c) + "` is " + String(src.kind(k)) + _dim_text(src, k) + ", the files before it have " +
                        String(dst.kind(c)) + _dim_text(dst, c))
        at.append(k)
    if src.columns() != dst.columns():
        for k in range(src.columns()):
            if dst.index(src.name(k)) < 0:
                raise Error(what + " has a column `" + src.name(k) + "` the files before it do not have")
        raise Error(what + " has " + String(src.columns()) + " columns, the files before it " + String(dst.columns()))
    var n = src.rows()
    for c in range(dst.columns()):
        ref s = src.cols[at[c]]
        ref d = dst.cols[c]
        if s.kind == TEXT:
            var remap = List[Int](capacity=len(s.dict[].words))
            for w in range(len(s.dict[].words)):
                remap.append(dst.add_word(c, s.dict[].words[w]))
            for r in range(n):
                var valid = not s.is_null(r)
                dst.cols[c].push(Int64(remap[Int(s.values[r])]) if valid else 0, valid)
            continue
        if s.kind == VECTOR:
            d.vecs.extend(s.vecs.copy())
        if len(s.validity) == 0 and len(d.validity) == 0:
            d.values.extend(s.values.copy())
        else:
            for r in range(n):
                d.push(s.values[r], not s.is_null(r))


def _dim_text(t: Table, c: Int) -> String:
    return "(" + String(t.dim(c)) + ")" if t.kind(c) == VECTOR else (" (float32)" if t.kind(c) == FLOAT and t.scale(c) != 0 else String())


def _read_one(path: String, skip_stats: Bool) raises -> ParquetResult:
    if not skip_stats:
        return read_parquet(path)
    var keep = List[String]()
    for name in parquet_columns(path):
        if not name.startswith("stats/"):
            keep.append(name)
    return read_parquet(path, keep)


def _read_checked(trust: FileTrust, path: String, skip_stats: Bool) raises -> ParquetResult:
    """`path` read once `trust` allows it, through the file that was opened and checked (the message names `path`, not /proc)."""
    var f = trust.open(path)
    var rp = trust.read_path(f, path)
    try:
        var r = _read_one(rp, skip_stats)
        close_quietly(f)
        return r^
    except e:
        close_quietly(f)
        raise reword(e, rp, path)


def _read_all(trust: FileTrust, files: List[String], skip_stats: Bool) raises -> Table:
    var t = Table.empty()
    for i in range(len(files)):
        var r = _read_checked(trust, files[i], skip_stats)
        if i == 0:
            t = r.take_table()
        else:
            _append_rows(t, r.table, "`" + files[i] + "`")
    return t^


def _info_text(doc: JsonDoc, key: String, default: String) raises -> String:
    var n = doc.get(doc.root(), key)
    if n < 0 or doc.kind(n) != J_STR:
        return default
    return doc.string(n)


def _stated_size(doc: JsonDoc, ft: Int) raises -> Tuple[Int, Int]:
    """A video feature's height and width as info.json states them: info's video.height / video.width, else shape [h, w, 3]; (0, 0) if neither."""
    var info = doc.get(ft, "info")
    var h = doc.get(info, "video.height")
    var w = doc.get(info, "video.width")
    if h >= 0 and w >= 0 and doc.kind(h) == J_NUM and doc.kind(w) == J_NUM:
        return _size_pair(doc.number(h), doc.number(w))
    var shape = doc.get(ft, "shape")
    if shape >= 0 and doc.kind(shape) == J_ARR and doc.size(shape) == 3:
        var a = doc.child(shape, 0)
        var b = doc.child(shape, 1)
        if doc.kind(a) == J_NUM and doc.kind(b) == J_NUM:
            return _size_pair(doc.number(a), doc.number(b))
    return (0, 0)


def _size_pair(h: Float64, w: Float64) -> Tuple[Int, Int]:
    if not (h >= 1.0 and w >= 1.0 and h <= 65536.0 and w <= 65536.0) or h != Float64(Int(h)) or w != Float64(Int(w)):
        return (0, 0)                                        # not a size: the first file's decoder says
    return (Int(h), Int(w))


def _info_number(doc: JsonDoc, key: String, path: String) raises -> Float64:
    var n = doc.get(doc.root(), key)
    if n < 0 or doc.kind(n) != J_NUM:
        raise Error("`" + path + "`: meta/info.json has no number `" + key + "`")
    return doc.number(n)


def _sorted_by(t: SharedTable, c: Int) raises -> Table:
    """The rows of `t` ordered by INT column `c` (stable), or a copy as they are when already in order."""
    var n = t.rows()
    var order = List[Int](capacity=n)
    for r in range(n):
        order.append(r)
    var ordered = True
    for r in range(1, n):
        if t.get(c, r) < t.get(c, r - 1):
            ordered = False
            break
    if not ordered:                                      # (insertion into runs is plenty for an episodes table)
        var keys = List[Int64](capacity=n)
        for r in range(n):
            keys.append(t.get(c, r))
        _merge_sort_by(order, keys)
    from ...table import take_rows
    return take_rows(t, order)


def _merge_sort_by(mut idx: List[Int], keys: List[Int64]):
    var n = len(idx)
    var tmp = List[Int](length=n, fill=0)
    var width = 1
    while width < n:
        var lo = 0
        while lo < n:
            var mid = min(lo + width, n)
            var hi = min(lo + 2 * width, n)
            var a = lo
            var b = mid
            var k = lo
            while a < mid and b < hi:
                if keys[idx[b]] < keys[idx[a]]:
                    tmp[k] = idx[b]
                    b += 1
                else:
                    tmp[k] = idx[a]
                    a += 1
                k += 1
            while a < mid:
                tmp[k] = idx[a]
                a += 1
                k += 1
            while b < hi:
                tmp[k] = idx[b]
                b += 1
                k += 1
            lo += 2 * width
        for i in range(n):
            idx[i] = tmp[i]
        width *= 2


def open_lerobot(path: String) raises -> LeRobotDataset:
    """Opens the LeRobot v3 dataset in folder `path` (meta/info.json, meta/tasks.parquet, meta/episodes/**/*.parquet, data/**/*.parquet)."""
    var t0 = perf_counter_ns()
    var root = String(path)
    while root.byte_length() > 1 and root.endswith("/"):
        var cut = String(root[byte=:root.byte_length() - 1])
        root = cut
    if not isdir(root):
        raise Error("`" + root + "` is not a folder (a LeRobot v3 dataset is a folder with meta/ and data/)")
    var slash = root.rfind("/")
    var trust = FileTrust(root, String(root[byte=slash + 1:]) if slash >= 0 else root)   # refuses a root of `/`
    var info_path = root + "/meta/info.json"
    if not isfile(info_path):
        raise Error("`" + root + "` has no meta/info.json: not a LeRobot dataset")
    var text = String()
    try:
        var f = trust.open(info_path)
        text = f.read()
        f.close()
    except e:
        raise Error("`" + info_path + "`: " + String(e))
    var doc = JsonDoc()
    try:
        doc = parse_json(text)
    except e:
        raise Error("`" + info_path + "`: " + String(e))
    if doc.kind(doc.root()) != J_OBJ:
        raise Error("`" + info_path + "` does not hold a JSON object")
    var ds = LeRobotDataset(root, trust^)
    ds.version = _info_text(doc, "codebase_version", "")
    if not ds.version.startswith("v3"):
        raise Error("`" + root + "`: LeRobot " + (ds.version if ds.version.byte_length() > 0 else "(no codebase_version)") + " is not v3")
    ds.fps = _info_number(doc, "fps", root)
    if not (ds.fps > 0.0):
        raise Error("`" + root + "`: meta/info.json's fps is " + String(ds.fps))
    ds.robot = _info_text(doc, "robot_type", "unknown")
    if ds.robot.byte_length() == 0:
        ds.robot = "unknown"
    ds.video_path = _info_text(doc, "video_path", "")
    ds.total_episodes = Int(_info_number(doc, "total_episodes", root))
    ds.total_frames = Int(_info_number(doc, "total_frames", root))
    var feats = doc.get(doc.root(), "features")
    if feats >= 0 and doc.kind(feats) == J_OBJ:
        for i in range(doc.size(feats)):
            var ft = doc.child(feats, i)
            var dt = doc.get(ft, "dtype")
            if dt >= 0 and doc.kind(dt) == J_STR and doc.string(dt) == "video":
                ds.cameras.append(doc.key(ft))
                var hw = _stated_size(doc, ft)
                ds.cam_h.append(hw[0])
                ds.cam_w.append(hw[1])
    if len(ds.cameras) > 0 and ds.video_path.byte_length() == 0:
        raise Error("`" + root + "`: meta/info.json lists cameras but no video_path")
    try:
        for k in range(len(ds.cameras)):                    # the template and every camera key make paths inside the folder
            _ = video_relpath(ds.video_path, ds.cameras[k], 0, 0)
        var dp = _info_text(doc, "data_path", "")
        if dp.byte_length() > 0:
            check_relpath(dp, "data_path")
    except e:
        raise Error("`" + info_path + "`: " + String(e))

    # tasks: task_index -> text
    var tasks_path = root + "/meta/tasks.parquet"
    if not isfile(tasks_path):
        raise Error("`" + root + "` has no meta/tasks.parquet")
    var tr = _read_checked(ds.trust, tasks_path, False)
    ref tt = tr.table
    var name_c = tt.index("task")
    if name_c < 0:
        name_c = tt.index("__index_level_0__")
    var ti_c = tt.index("task_index")
    if name_c < 0 or ti_c < 0 or tt.kind(name_c) != TEXT or tt.kind(ti_c) != INT:
        raise Error("`" + tasks_path + "` has no task_index (INT) and task text column")
    var task_text = Dict[Int, String]()
    var tasks = Table.empty()
    _ = tasks.add_column("task_index", INT)
    _ = tasks.add_column("task", TEXT)
    for r in range(tt.rows()):
        if tt.is_null(ti_c, r):
            continue
        var k = Int(tt.get(ti_c, r))
        var w = tt.text_of(name_c, Int(tt.get(name_c, r))) if not tt.is_null(name_c, r) else String()
        task_text[k] = w
        tasks.append(0, Int64(k))
        if tt.is_null(name_c, r):
            tasks.append_null(1)
        else:
            tasks.append_text(1, w)

    # episodes: every non-stats column, sorted by episode_index
    var ep_files = _parquet_files(root + "/meta/episodes", ds.real_root)
    if len(ep_files) == 0:
        raise Error("`" + root + "` has no meta/episodes/**/*.parquet")
    var ep_raw = _read_all(ds.trust, ep_files, True).share()
    var ei_c = ep_raw.index("episode_index")
    var len_c = ep_raw.index("length")
    if ei_c < 0 or len_c < 0 or ep_raw.kind(ei_c) != INT or ep_raw.kind(len_c) != INT:
        raise Error("`" + root + "`: the episodes files have no episode_index and length (INT)")
    var ep = _sorted_by(ep_raw, ei_c)
    for r in range(ep.rows()):
        if ep.is_null(ei_c, r):
            raise Error("`" + root + "`: an episode row has no episode_index")
        var e = Int(ep.get(ei_c, r))
        if e in ds._ep_index:
            raise Error("`" + root + "`: episode " + String(e) + " is listed twice in meta/episodes")
        ds._ep_index[e] = r

    # frames: every data file, appended
    var data_files = _parquet_files(root + "/data", ds.real_root)
    if len(data_files) == 0:
        raise Error("`" + root + "` has no data/**/*.parquet")
    ds.data_files = len(data_files)
    var fr = _read_all(ds.trust, data_files, False)
    var fe_c = fr.index("episode_index")
    var fts_c = fr.index("timestamp")
    var fti_c = fr.index("task_index")
    if fe_c < 0 or fr.kind(fe_c) != INT:
        raise Error("`" + root + "`: the data files have no episode_index (INT)")
    var n = fr.rows()
    var pos = List[Int](capacity=n)                      # each frame's row in `episodes`, -1 when not listed
    for r in range(n):
        pos.append(-1 if fr.is_null(fe_c, r) else ds._ep_index.get(Int(fr.get(fe_c, r)), -1))

    # each episode's task: its frames' lowest task_index (the reference's group_by(...).aggregate(min)), as text
    var ne = ep.rows()
    var min_task = List[Int64](length=ne, fill=Int64.MAX)
    if fti_c >= 0 and fr.kind(fti_c) == INT:
        for r in range(n):
            if pos[r] >= 0 and not fr.is_null(fti_c, r):
                var v = fr.get(fti_c, r)
                if v < min_task[pos[r]]:
                    min_task[pos[r]] = v
    var task_c = ep.add_column("task", TEXT)
    var sec_c = ep.add_column("seconds", FLOAT)
    var rob_c = ep.add_column("robot", TEXT)
    for r in range(ne):
        if min_task[r] == Int64.MAX or Int(min_task[r]) not in task_text:
            ep.append_null(task_c)
        else:
            ep.append_text(task_c, task_text[Int(min_task[r])])
        if ep.is_null(len_c, r):
            ep.append_null(sec_c)
        else:
            ep.append_float(sec_c, Float64(ep.get(len_c, r)) / ds.fps)
        ep.append_text(rob_c, ds.robot)

    # the video reference columns: <camera>.file, <camera>.ts
    for k in range(len(ds.cameras)):
        var cam = ds.cameras[k]
        var cc = ep.index("videos/" + cam + "/chunk_index")
        var fc = ep.index("videos/" + cam + "/file_index")
        var tc = ep.index("videos/" + cam + "/from_timestamp")
        if cc < 0 or fc < 0 or tc < 0:
            raise Error("`" + root + "`: the episodes files have no videos/" + cam + "/chunk_index, file_index and from_timestamp")
        var path_of = List[String](capacity=ne)          # each episode's file
        for r in range(ne):
            if ep.is_null(cc, r) or ep.is_null(fc, r):
                path_of.append(String())
            else:
                path_of.append(root + "/" + video_relpath(ds.video_path, cam, Int(ep.get(cc, r)), Int(ep.get(fc, r))))
        var file_c = fr.add_column(cam + ".file", TEXT)
        var code_of = List[Int](capacity=ne)
        for r in range(ne):
            code_of.append(fr.add_word(file_c, path_of[r]) if path_of[r].byte_length() > 0 else -1)
        for r in range(n):
            var p = pos[r]
            if p < 0 or code_of[p] < 0:
                fr.cols[file_c].push(0, False)
            else:
                fr.cols[file_c].push(Int64(code_of[p]), True)
        var ts_c = fr.add_column(cam + ".ts", FLOAT)
        for r in range(n):
            var p = pos[r]
            if p < 0 or fts_c < 0 or fr.is_null(fts_c, r) or ep.is_null(tc, p):
                fr.cols[ts_c].push(0, False)
            else:
                var ts = fr.get_float(fts_c, r) + ep.get_float(tc, p)
                fr.cols[ts_c].push(Int64(ts.to_bits()), True)
    fr.check()
    ep.check()
    ds.episodes = ep^.share()
    ds.frames = fr^.share()
    ds.tasks = tasks^.share()
    ds.open_seconds = Float64(perf_counter_ns() - t0) / 1e9
    return ds^


# ── frames ───────────────────────────────────────────────────────────────────────────────────────────────────────

def _time_in_file(ds: LeRobotDataset, camera: String, episode: Int, t: Float64) raises -> Float64:
    """The reference's rule (robot/decode.py): from_timestamp + t, t clamped to [0, to - from - 1 ms]."""
    if t != t:
        raise Error("frames: a time is NaN")
    var span = ds.video_span(camera, episode)
    var room = max(span[1] - span[0] - 1e-3, 0.0)
    return span[0] + min(max(t, 0.0), room)


def _same_size(d: _DecP, path: String, camera: String, h: Int, w: Int) raises:
    if d[].width() != w or d[].height() != h:
        raise Error("frames: `" + path + "` holds " + String(d[].width()) + "x" + String(d[].height()) + " pictures, `" + camera + "` is " +
                    String(w) + "x" + String(h) + " (meta/info.json, or the call's first file): one call returns frames of one size")


def frames(mut ds: LeRobotDataset, episode: Int, times: List[Float64], camera: String, ctx: DeviceContext) raises -> DeviceBuffer[DType.uint8]:
    """The frames of `episode` at `times` (seconds from the episode's start, clamped into it as the reference does), from `camera`'s video,
    decoded on the GPU: uint8 (N, 3, H, W) in device memory on `ctx`, in the order asked."""
    var eps = List[Int](length=len(times), fill=episode)
    return frames_at(ds, eps, times, camera, ctx)


def frames_at(mut ds: LeRobotDataset, episodes: List[Int], times: List[Float64], camera: String, ctx: DeviceContext,
              budget: Int = -1) raises -> DeviceBuffer[DType.uint8]:
    """Frames for many (episode, seconds) rows, from any files: decoded per file (one kept decoder each), returned in the order given as uint8
    (N, 3, H, W) in device memory on `ctx`. What the call holds on the device at its peak (`frames_peak`: the output, plus the largest file's
    batch when the rows span several files) must fit `budget` bytes (default: `gpu_budget(ctx)`), checked before anything is decoded."""
    var n = len(times)
    if len(episodes) != n:
        raise Error("frames_at: " + String(len(episodes)) + " episodes and " + String(n) + " times")
    var files = ds._files_of(episodes, camera)
    return frames_of_files(ds, files, episodes, times, camera, ctx, budget)


def frames_of_files(mut ds: LeRobotDataset, files: Tuple[List[String], List[Int]], episodes: List[Int], times: List[Float64], camera: String,
                    ctx: DeviceContext, budget: Int = -1) raises -> DeviceBuffer[DType.uint8]:
    """`frames_at` with the rows' files already found (`ds._files_of(episodes, camera)`: the C interface finds them once for its checks)."""
    var n = len(times)
    if len(episodes) != n or len(files[1]) != n:
        raise Error("frames_at: " + String(len(episodes)) + " episodes and " + String(n) + " times")
    var at = List[Float64](capacity=n)
    for i in range(n):
        at.append(_time_in_file(ds, camera, episodes[i], times[i]))
    if n == 0:
        return ctx.enqueue_create_buffer[DType.uint8](1)
    var hw = ds._size_of(files, camera, ctx)
    var h = hw[0]
    var w = hw[1]
    var frame = 3 * h * w
    var room = budget if budget >= 0 else gpu_budget(ctx)
    var need = _peak_of(files, hw)
    if need > room:
        raise Error("frames: " + String(n) + " frames of 3 x " + String(h) + " x " + String(w) + " need " + human_bytes(need) +
                    " of device memory, " + human_bytes(room) + " can be used; ask for fewer frames a call")
    if len(files[0]) == 1:
        var d = ds._decoder(files[0][0], ctx)
        var buf = d[].frames_within(at, room)
        _same_size(d, files[0][0], camera, h, w)
        return buf^
    var out = ctx.enqueue_create_buffer[DType.uint8](n * frame)
    for j in range(len(files[0])):
        var ts = List[Float64]()
        var slots = List[Int]()
        for i in range(n):
            if files[1][i] == j:
                ts.append(at[i])
                slots.append(i)
        var d = ds._decoder(files[0][j], ctx)
        var buf = d[].frames_within(ts, room - n * frame)
        _same_size(d, files[0][j], camera, h, w)
        for q in range(len(slots)):
            var dst = out.create_sub_buffer[DType.uint8](slots[q] * frame, frame)
            var src = buf.create_sub_buffer[DType.uint8](q * frame, frame)
            ctx.enqueue_copy(dst_buf=dst, src_buf=src)
        ctx.synchronize()                                # (the file's buffer is freed at the end of this iteration)
        _ = buf^
    return out^
