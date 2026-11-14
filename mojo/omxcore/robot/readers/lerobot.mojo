"""The built-in LeRobot v3 reader: a dataset opened where it sits, in the engine (F-227; the Python reference is `omxcore.robot.open_lerobot`,
robot/dataset.py). It fills a `Dataset` (robot/dataset.mojo, F-233b): the tables, cameras, fps and the video refs (each episode's MP4 file
and span); decoding is the Dataset's (`frames`, `frames_at` are re-exported here, and `LeRobotDataset` is an alias of `Dataset`). A reader
never imports video/ (scripts/check_robot_layers.py).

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

"""
from std.os import listdir
from std.os.path import isdir, isfile, exists, islink, realpath
from std.time import perf_counter_ns
from ...table import Table, SharedTable, Column, ColumnKind, INT, DECIMAL, TEXT, DATE, BOOL, FLOAT, VECTOR
from ...parquet import read_parquet, read_parquet_exact, parquet_columns, ParquetResult
from ...bind import Catalog
from ..json import parse_json, JsonDoc, J_STR, J_NUM, J_OBJ, J_ARR
from ..trust import FileTrust, reword, close_quietly
from ..dataset import Dataset, frames, frames_at, frames_of_files, _peak_of, MAX_DECODERS
from ..errors import fail, within, OMX_E_IO, OMX_E_FORMAT, OMX_E_UNSUPPORTED


comptime LeRobotDataset = Dataset   # the name before F-233b, kept for a release
comptime PARQUET_MAX_DEPTH = 16      # folders below data/ or meta/episodes/ (LeRobot v3 uses 1: chunk-NNN/)
comptime PARQUET_MAX_FILES = 100000  # Parquet files of one kind (LIBERO: 377 data files)
comptime WALK_MAX_ENTRIES = 1000000  # entries (files and folders, any name) walked below data/ or meta/episodes/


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
        raise fail(OMX_E_FORMAT, what + " `" + rel + "` " + bad + ": a path in a dataset must be relative and stay inside its folder")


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
            raise fail(OMX_E_FORMAT, "video_path `" + template + "`: a `{` is never closed")
        var field = String(unsafe_from_utf8=t[i + 1:j])
        var name = field
        var width = 0
        var colon = field.find(":")
        if colon >= 0:
            name = String(field[byte=:colon])
            var spec = String(field[byte=colon + 1:])
            if spec.byte_length() < 2 or not spec.endswith("d"):
                raise fail(OMX_E_FORMAT, "video_path `" + template + "`: format `" + spec + "` is not read (only `0Nd`)")
            width = Int(String(spec[byte=:spec.byte_length() - 1]))
        if name == "video_key":
            out += camera
        elif name == "chunk_index" or name == "file_index":
            var v = String(chunk if name == "chunk_index" else file)
            while v.byte_length() < width:
                v = "0" + v
            out += v
        else:
            raise fail(OMX_E_FORMAT, "video_path `" + template + "`: unknown field `" + name + "`")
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
        raise fail(OMX_E_FORMAT, "`" + dir + "` is outside the dataset folder (`" + real + "` with links resolved, the dataset is `" + real_root + "`): refused")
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
            raise fail(OMX_E_FORMAT, "`" + dir + "` holds more than " + String(max_entries) + " entries (files and folders, walked below it): refused")
        for name in names:
            var p = d + "/" + name
            if isdir(p):
                if islink(p):
                    continue
                if dd + 1 > PARQUET_MAX_DEPTH:
                    raise fail(OMX_E_FORMAT, "`" + p + "` is more than " + String(PARQUET_MAX_DEPTH) + " folders below `" + dir + "`: refused")
                stack.append(p)
                depth.append(dd + 1)
            elif p.endswith(".parquet") and isfile(p):
                out.append(p)
                if len(out) > PARQUET_MAX_FILES:
                    raise fail(OMX_E_FORMAT, "`" + dir + "` holds more than " + String(PARQUET_MAX_FILES) + " Parquet files: refused")
    sort(out)
    return out^


def _append_rows(mut dst: Table, src: Table, what: String) raises:
    """`src`'s rows after `dst`'s, its columns matched to dst's by name (any order, as pyarrow does): the same names, kinds, scales and VECTOR
    dimensions (TEXT codes remapped into dst's dictionary); a column missing or extra raises naming it."""
    var at = List[Int](capacity=dst.columns())               # dst column -> src column
    for c in range(dst.columns()):
        var k = src.index(dst.name(c))
        if k < 0:
            raise fail(OMX_E_FORMAT, what + " has no column `" + dst.name(c) + "` (the files before it have it)")
        if dst.kind(c) != src.kind(k) or dst.scale(c) != src.scale(k) or dst.dim(c) != src.dim(k):
            raise fail(OMX_E_FORMAT, what + ": column `" + dst.name(c) + "` is " + String(src.kind(k)) + _dim_text(src, k) + ", the files before it have " +
                        String(dst.kind(c)) + _dim_text(dst, c))
        at.append(k)
    if src.columns() != dst.columns():
        for k in range(src.columns()):
            if dst.index(src.name(k)) < 0:
                raise fail(OMX_E_FORMAT, what + " has a column `" + src.name(k) + "` the files before it do not have")
        raise fail(OMX_E_FORMAT, what + " has " + String(src.columns()) + " columns, the files before it " + String(dst.columns()))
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
            d.vecs64.extend(s.vecs64.copy())             # (exact values: read_parquet_exact)
        if len(s.validity) == 0 and len(d.validity) == 0:
            d.values.extend(s.values.copy())
        else:
            for r in range(n):
                d.push(s.values[r], not s.is_null(r))


def episode_stats(ds: Dataset, names: List[String]) raises -> Table:
    """F-229 review: `episode_index` and the columns `names` (per-episode stats such as `stats/<camera>/mean`) of every meta/episodes file,
    values exact (`read_parquet_exact`: list<double> as VEC_F64, list<int64> as VEC_I64, lerobot's (C, 1, 1) lists flattened to C values),
    each file read through the trust rule. An empty table when a file lacks one of `names` (a dataset written without them)."""
    var files = _parquet_files(ds.root + "/meta/episodes", ds.real_root)
    var keep = List[String]()
    keep.append("episode_index")
    keep.extend(names.copy())
    var t = Table.empty()
    for i in range(len(files)):
        var f = ds.trust.open(files[i])
        var rp = ds.trust.read_path(f, files[i])
        try:
            var have = parquet_columns(rp)
            for n in names:
                var found = False
                for h in have:
                    if h == n:
                        found = True
                if not found:
                    close_quietly(f)
                    return Table.empty()
            var r = read_parquet_exact(rp, keep)
            close_quietly(f)
            if i == 0:
                t = r.take_table()
            else:
                _append_rows(t, r.table, "`" + files[i] + "`")
        except e:
            close_quietly(f)
            raise reword(e, rp, files[i])
    return t^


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
        raise fail(OMX_E_FORMAT, "`" + path + "`: meta/info.json has no number `" + key + "`")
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


def open_lerobot(path: String) raises -> Dataset:
    """Opens the LeRobot v3 dataset in folder `path` (meta/info.json, meta/tasks.parquet, meta/episodes/**/*.parquet, data/**/*.parquet)."""
    var t0 = perf_counter_ns()
    var root = String(path)
    while root.byte_length() > 1 and root.endswith("/"):
        var cut = String(root[byte=:root.byte_length() - 1])
        root = cut
    if not isdir(root):
        raise fail(OMX_E_IO, "`" + root + "` is not a folder (a LeRobot v3 dataset is a folder with meta/ and data/)")
    var slash = root.rfind("/")
    var trust = FileTrust(root, String(root[byte=slash + 1:]) if slash >= 0 else root)   # refuses a root of `/`
    var info_path = root + "/meta/info.json"
    if not isfile(info_path):
        raise fail(OMX_E_IO, "`" + root + "` has no meta/info.json: not a LeRobot dataset")      # a missing file is IO (Python agrees)
    var text = String()
    try:
        var f = trust.open(info_path)
        text = f.read()
        f.close()
    except e:
        raise within(e, "`" + info_path + "`: ")
    var doc = JsonDoc()
    try:
        doc = parse_json(text)
    except e:
        raise within(e, "`" + info_path + "`: ")
    if doc.kind(doc.root()) != J_OBJ:
        raise fail(OMX_E_FORMAT, "`" + info_path + "` does not hold a JSON object")
    var ds = Dataset(root, trust^)
    ds.info_json = text
    ds.version = _info_text(doc, "codebase_version", "")
    if not ds.version.startswith("v3"):
        raise fail(OMX_E_UNSUPPORTED, "`" + root + "`: LeRobot " + (ds.version if ds.version.byte_length() > 0 else "(no codebase_version)") + " is not v3",
                   hint="convert it with LeRobot's v2.1 -> v3.0 script (lerobot.datasets.v30.convert_dataset_v21_to_v30)")
    ds.fps = _info_number(doc, "fps", root)
    if not (ds.fps > 0.0):
        raise fail(OMX_E_FORMAT, "`" + root + "`: meta/info.json's fps is " + String(ds.fps))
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
        raise fail(OMX_E_FORMAT, "`" + root + "`: meta/info.json lists cameras but no video_path")
    try:
        for k in range(len(ds.cameras)):                    # the template and every camera key make paths inside the folder
            _ = video_relpath(ds.video_path, ds.cameras[k], 0, 0)
        var dp = _info_text(doc, "data_path", "")
        if dp.byte_length() > 0:
            check_relpath(dp, "data_path")
    except e:
        raise within(e, "`" + info_path + "`: ")

    # tasks: task_index -> text
    var tasks_path = root + "/meta/tasks.parquet"
    if not isfile(tasks_path):
        raise fail(OMX_E_IO, "`" + root + "` has no meta/tasks.parquet")
    var tr = _read_checked(ds.trust, tasks_path, False)
    ref tt = tr.table
    var name_c = tt.index("task")
    if name_c < 0:
        name_c = tt.index("__index_level_0__")
    var ti_c = tt.index("task_index")
    if name_c < 0 or ti_c < 0 or tt.kind(name_c) != TEXT or tt.kind(ti_c) != INT:
        raise fail(OMX_E_FORMAT, "`" + tasks_path + "` has no task_index (INT) and task text column")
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
        raise fail(OMX_E_FORMAT, "`" + root + "` has no meta/episodes/**/*.parquet")
    var ep_raw = _read_all(ds.trust, ep_files, True).share()
    var ei_c = ep_raw.index("episode_index")
    var len_c = ep_raw.index("length")
    if ei_c < 0 or len_c < 0 or ep_raw.kind(ei_c) != INT or ep_raw.kind(len_c) != INT:
        raise fail(OMX_E_FORMAT, "`" + root + "`: the episodes files have no episode_index and length (INT)")
    var ep = _sorted_by(ep_raw, ei_c)
    for r in range(ep.rows()):
        if ep.is_null(ei_c, r):
            raise fail(OMX_E_FORMAT, "`" + root + "`: an episode row has no episode_index")
        var e = Int(ep.get(ei_c, r))
        if e in ds._ep_index:
            raise fail(OMX_E_FORMAT, "`" + root + "`: episode " + String(e) + " is listed twice in meta/episodes")
        ds._ep_index[e] = r

    # frames: every data file, appended
    var data_files = _parquet_files(root + "/data", ds.real_root)
    if len(data_files) == 0:
        raise fail(OMX_E_FORMAT, "`" + root + "` has no data/**/*.parquet")
    ds.data_files = len(data_files)
    var fr = _read_all(ds.trust, data_files, False)
    var fe_c = fr.index("episode_index")
    var fts_c = fr.index("timestamp")
    var fti_c = fr.index("task_index")
    if fe_c < 0 or fr.kind(fe_c) != INT:
        raise fail(OMX_E_FORMAT, "`" + root + "`: the data files have no episode_index (INT)")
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
            raise fail(OMX_E_FORMAT, "`" + root + "`: the episodes files have no videos/" + cam + "/chunk_index, file_index and from_timestamp")
        var path_of = List[String](capacity=ne)          # each episode's file
        for r in range(ne):
            if ep.is_null(cc, r) or ep.is_null(fc, r):
                path_of.append(String())
            else:
                path_of.append(root + "/" + video_relpath(ds.video_path, cam, Int(ep.get(cc, r)), Int(ep.get(fc, r))))
        # the Dataset's video refs: the file and the span (from_timestamp, to_timestamp) of each episode row
        var vfrom = List[Float64](capacity=ne)
        var vto = List[Float64](capacity=ne)
        var to_err = String()
        var toc = ep.index("videos/" + cam + "/to_timestamp")
        if toc < 0:
            to_err = "column `videos/" + cam + "/to_timestamp` not found"
        for r in range(ne):
            vfrom.append(ep.get_float(tc, r))
            vto.append(ep.get_float(toc, r) if toc >= 0 else 0.0)
        ds._vfile.append(path_of.copy())
        ds._vfrom.append(vfrom^)
        ds._vto.append(vto^)
        ds._vto_err.append(to_err)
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
