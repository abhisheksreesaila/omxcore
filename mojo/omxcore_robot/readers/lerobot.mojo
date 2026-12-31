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

Trust (trust.mojo, F-227 S1): the folder is untrusted. Paths from info.json (video_path with each camera key filled in, data_path) must
be relative without a `..` part, a backslash or a NUL (open raises otherwise). Every file read (meta/info.json, meta/tasks.parquet, the
episodes and data files, each MP4 before its decoder opens) must be, links resolved, inside the dataset's folder or, for a Hugging Face
snapshot, in its own repo's blob store; the file that was opened is checked again by its /proc/self/fd path and read through it. A root
that resolves to `/` is refused.

"""
from omxcore.addr import ptr_at
from std.os import listdir, stat
from std.os.path import isdir, isfile, exists, islink, realpath
from std.memory import Pointer
from std.time import perf_counter_ns
from omxcore.table import Table, SharedTable, Column, ColumnKind, INT, DECIMAL, TEXT, DATE, BOOL, FLOAT, VECTOR, take_rows
from omxcore.parquet import read_parquet, read_parquet_exact, parquet_columns, parquet_schema, ParquetResult
from std.math import ceildiv
from omxcore.threads import core_count, par_n, start_pool
from omxcore.json import parse_json, JsonDoc, J_STR, J_NUM, J_OBJ, J_ARR
from omxcore.trust import FileTrust, reword, close_quietly
from ..dataset import Dataset, _LazyState, frames, frames_at      # frames / frames_at: re-exported (F-233b: the old names keep working)
from omxcore.errors import fail, within, OMX_E_ARG, OMX_E_IO, OMX_E_FORMAT, OMX_E_UNSUPPORTED


comptime LeRobotDataset = Dataset   # the name before F-233b, kept for a release
comptime PARQUET_MAX_DEPTH = 16      # folders below data/ or meta/episodes/ (LeRobot v3 uses 1: chunk-NNN/)
comptime PARQUET_MAX_FILES = 100000  # Parquet files of one kind (LIBERO: 377 data files)
comptime WALK_MAX_ENTRIES = 1000000  # entries (files and folders, any name) walked below data/ or meta/episodes/
comptime DEFAULT_DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"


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
        var colon = field.find(":").or_else(-1)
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
                var padded = "0" + v
                v = padded^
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
            var sv = s.view()
            for r in range(n):
                var valid = not s.is_null(r)
                dst.cols[c].push(Int64(remap[Int(sv.get(r))]) if valid else 0, valid)
            continue
        if s.kind == VECTOR:
            d.vecs.extend(Span(s.vecs))
            d.vecs64.extend(Span(s.vecs64))             # (exact values: read_parquet_exact)
        if len(s.validity) == 0 and len(d.validity) == 0:
            d.append_range_nonnull(s, 0, n)
        else:
            var sv = s.view()
            for r in range(n):
                d.push(sv.get(r), not s.is_null(r))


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
                    close_quietly(f^)
                    return Table.empty()
            var r = read_parquet_exact(rp, keep)
            close_quietly(f^)
            if i == 0:
                t = r.take_table()
            else:
                _append_rows(t, r.table, "`" + files[i] + "`")
        except e:                                        # (`f` closes as the error leaves the block above)
            raise reword(e, rp, files[i])
    return t^


def _dim_text(t: Table, c: Int) -> String:
    return "(" + String(t.dim(c)) + ")" if t.kind(c) == VECTOR else (" (float32)" if t.kind(c) == FLOAT and t.scale(c) != 0 else String())


def _read_one(path: String, skip_stats: Bool, keep_task_min: Bool = False) raises -> ParquetResult:
    if not skip_stats:
        return read_parquet(path, compact=False)
    var keep = List[String]()
    for name in parquet_columns(path):
        if not name.startswith("stats/") or (keep_task_min and name == "stats/task_index/min"):
            keep.append(name)
    return read_parquet(path, keep, compact=False)


def _read_checked(trust: FileTrust, path: String, skip_stats: Bool, keep_task_min: Bool = False) raises -> ParquetResult:
    """`path` read once `trust` allows it, through the file that was opened and checked (the message names `path`, not /proc)."""
    var f = trust.open(path)
    var rp = trust.read_path(f, path)
    try:
        var r = _read_one(rp, skip_stats, keep_task_min)
        close_quietly(f^)
        return r^
    except e:
        close_quietly(f^)
        raise reword(e, rp, path)


def _read_cols_checked(trust: FileTrust, path: String, cols: List[String]) raises -> ParquetResult:
    var f = trust.open(path)
    var rp = trust.read_path(f, path)
    try:
        var r = read_parquet(rp, cols)
        close_quietly(f^)
        return r^
    except e:
        close_quietly(f^)
        raise reword(e, rp, path)


def _has_col_checked(trust: FileTrust, path: String, col: String) raises -> Bool:
    var f = trust.open(path)
    var rp = trust.read_path(f, path)
    try:
        var cols = parquet_columns(rp)
        close_quietly(f^)
        for c in cols:
            if c == col:
                return True
        return False
    except e:
        close_quietly(f^)
        raise reword(e, rp, path)


comptime WAVE_BYTES = 512 << 20      # files read side by side hold at most this much on disk together: their tables are all in memory at once


def _file_bytes(path: String) -> Int:
    """The size of `path`; 0 when it cannot be asked (reading it says why)."""
    try:
        return Int(stat(path).st_size)
    except:
        return 0


def _wave_end(sizes: List[Int], at: Int, most: Int, budget: Int) -> Int:
    """Where the wave that starts at file `at` ends: at least one file, at most `most`, and no more than `budget` bytes together."""
    var end = at + 1
    var held = sizes[at]
    while end < len(sizes) and end - at < most and held + sizes[end] <= budget:
        held += sizes[end]
        end += 1
    return end


def _check_all(trust: FileTrust, files: List[String]) raises:
    """`trust.check` for every file, side by side (~50 us each: links resolved from the disk up); the first refused in order is the one named."""
    var n = len(files)
    var chunks = min(core_count(), ceildiv(n, 16))
    if chunks > 1:
        var bad = List[Bool](length=chunks, fill=False)
        var bp = Int(bad.unsafe_ptr())
        var fp = Int(files.unsafe_ptr())
        var tp = Int(Pointer(to=trust))

        def some(w: Int) {imm}:
            try:
                for i in range(n * w // chunks, n * (w + 1) // chunks):
                    ptr_at[Pointer[FileTrust, MutUntrackedOrigin]](tp)[].check(
                        (ptr_at[Pointer[String, MutUntrackedOrigin]](fp) + i)[])
            except:
                (ptr_at[Pointer[Bool, MutUntrackedOrigin]](bp) + w)[] = True

        start_pool()
        par_n(some, chunks, chunks)
        var any = False
        for w in range(chunks):
            any = any or bad[w]
        if not any:
            return
    for i in range(n):
        trust.check(files[i])


def _all_finite(col: Column) -> Bool:
    """Whether a FLOAT column holds no NULL, NaN or infinity."""
    if len(col.validity) > 0:
        return False
    var v = col.view()
    var worst = Float64(0)                                   # x - x: 0 for a finite number, else NaN, which a sum keeps
    for i in range(v.rows):
        var x = v.get_float(i)
        worst += x - x
    _ = col.row_count()
    return worst == 0.0


def _read_all(trust: FileTrust, files: List[String], skip_stats: Bool, keep_task_min: Bool = False) raises -> Table:
    """The rows of `files` in order. Files are read side by side, two a core at a time and
    `WAVE_BYTES` together at most (F-277: a dataset can be hundreds of small ones);
    the first file in order that cannot be read or does not fit is the one an error names, as when they were read one by one."""
    var t = Table.empty()
    var n = len(files)
    var sizes = List[Int](capacity=n)
    for i in range(n):
        sizes.append(_file_bytes(files[i]))
    var at = 0
    while at < n:
        var k = _wave_end(sizes, at, 2 * core_count(), WAVE_BYTES) - at
        var got = List[Optional[Table]]()
        var errs = List[Optional[Error]]()
        for _ in range(k):
            got.append(None)
            errs.append(None)
        var gp = Int(got.unsafe_ptr())
        var ep = Int(errs.unsafe_ptr())
        var fp = Int(files.unsafe_ptr())
        var tp = Int(Pointer(to=trust))
        var first = at

        def read_one(i: Int) {imm}:
            try:
                var r = _read_checked(ptr_at[Pointer[FileTrust, MutUntrackedOrigin]](tp)[],
                                      (ptr_at[Pointer[String, MutUntrackedOrigin]](fp) + first + i)[], skip_stats, keep_task_min)
                (ptr_at[Pointer[Optional[Table], MutUntrackedOrigin]](gp) + i)[] = r.take_table()
            except e:
                (ptr_at[Pointer[Optional[Error], MutUntrackedOrigin]](ep) + i)[] = e.copy()

        if k == 1:
            read_one(0)
        else:
            start_pool()
            par_n(read_one, k, min(k, core_count()))
        for i in range(k):
            if errs[i]:
                raise errs[i].value().copy()
            if at + i == 0:
                t = got[i].take()
            else:
                _append_rows(t, got[i].value(), "`" + files[at + i] + "`")
                got[i] = None
        at += k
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


def _sorted_by(t: SharedTable, c: Int, drop_col: Int = -1) raises -> Table:
    """The rows of `t` ordered by INT column `c` (stable), dropping `drop_col` when >= 0."""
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
    if drop_col >= 0:
        var keep = List[Int]()
        for k in range(t.columns()):
            if k != drop_col:
                keep.append(k)
        return take_rows(t, order, keep)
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


def _append_video_columns(ds: Dataset, ep: SharedTable, mut fr: Table, pos: List[Int]) raises:
    """Appends `<camera>.file` (TEXT) and `<camera>.ts` (FLOAT) to `fr` using `ds._vfile` / `ds._vfrom`."""
    var n = fr.rows()
    var ne = ep.rows()
    var fts_c = fr.index("timestamp")
    for k in range(len(ds.cameras)):
        var cam = ds.cameras[k]
        var tc = ep.index("videos/" + cam + "/from_timestamp")
        ref path_of = ds._vfile[k]
        var file_c = fr.add_column(cam + ".file", TEXT)
        var code_of = List[Int](capacity=ne)
        for r in range(ne):
            code_of.append(fr.add_word(file_c, path_of[r]) if path_of[r].byte_length() > 0 else -1)
        var whole = True                                 # every row has a file: both columns are written in place, no NULL (F-277)
        for r in range(n):
            if pos[r] < 0 or code_of[pos[r]] < 0:
                whole = False
                break
        if whole:
            ref col = fr.cols[file_c]
            var start = col.row_count()
            var dst = ptr_at[Pointer[Int64, MutUntrackedOrigin]](col.begin_dense_i64(n))
            for r in range(n):
                dst[r] = Int64(code_of[pos[r]])
            col.finish_dense_i64(start, n)
        else:
            for r in range(n):
                var p = pos[r]
                if p < 0 or code_of[p] < 0:
                    fr.cols[file_c].push(0, False)
                else:
                    fr.cols[file_c].push(Int64(code_of[p]), True)
        var ts_c = fr.add_column(cam + ".ts", FLOAT)
        if whole and fts_c >= 0 and tc >= 0 and len(fr.cols[fts_c].validity) == 0:
            var from_ts = List[Float64](capacity=ne)
            for r in range(ne):
                if ep.is_null(tc, r):
                    whole = False
                from_ts.append(ep.get_float(tc, r))
            if whole:
                ref col = fr.cols[ts_c]
                var start = col.row_count()
                var dst = ptr_at[Pointer[Float64, MutUntrackedOrigin]](col.begin_dense_i64(n))
                var src = fr.cols[fts_c].view()
                for r in range(n):
                    dst[r] = src.get_float(r) + from_ts[pos[r]]
                _ = fr.cols[fts_c].row_count()
                fr.cols[ts_c].finish_dense_i64(start, n)
                continue
        for r in range(n):
            var p = pos[r]
            if p < 0 or fts_c < 0 or fr.is_null(fts_c, r) or tc < 0 or ep.is_null(tc, p):
                fr.cols[ts_c].push(0, False)
            else:
                var ts = fr.get_float(fts_c, r) + ep.get_float(tc, p)
                fr.cols[ts_c].push(Int64(ts.to_bits()), True)


def _check_data_schema(fr: Table, schema: SharedTable, n_cams: Int, what: String) raises:
    var want_cols = schema.columns() - 2 * n_cams
    for c in range(want_cols):
        var k = fr.index(schema.name(c))
        if k < 0:
            raise fail(OMX_E_FORMAT, what + " has no column `" + schema.name(c) + "`")
        if fr.kind(k) != schema.kind(c) or fr.scale(k) != schema.scale(c) or fr.dim(k) != schema.dim(c):
            ref st = schema._table[]
            raise fail(OMX_E_FORMAT, what + ": column `" + schema.name(c) + "` is " + String(fr.kind(k)) + _dim_text(fr, k) +
                       ", the schema has " + String(schema.kind(c)) + _dim_text(st, c))
    if fr.columns() != want_cols:
        for k in range(fr.columns()):
            if schema.index(fr.name(k)) < 0 or schema.index(fr.name(k)) >= want_cols:
                raise fail(OMX_E_FORMAT, what + " has a column `" + fr.name(k) + "` the schema does not have")


def _finite64(x: Float64) -> Bool:
    return x - x == 0.0


def _check_lerobot_frames(ds: Dataset, ep: SharedTable, fr: Table) raises:
    """F-244: the `check_consistency` rules over `frames` when materialized."""
    var who = "reader `lerobot`: "
    var ei = ep.index("episode_index")
    var lc = ep.index("length")
    var fe = fr.index("episode_index")
    var ft = fr.index("timestamp")
    var ne = ep.rows()
    var count = List[Int](length=ne, fill=0)
    var last = 0
    var row = -1
    var fine = _all_finite(fr.cols[ft])                   # (the open refuses a dataset without one)
    var fev = fr.cols[fe].view()
    for r in range(fr.rows()):
        if fev.is_null(r):
            raise fail(OMX_E_FORMAT, who + "frames row " + String(r) + " has no episode_index (every frame is in an episode)")
        var e = Int(fev.get(r))
        if r == 0 or e != last:
            last = e
            row = ds._ep_index.get(e, -1)
        if row < 0:
            raise fail(OMX_E_FORMAT, who + "frames row " + String(r) + " names episode " + String(e) + ", which its episodes table does not list")
        count[row] += 1
        if fine:
            continue
        var ts = Float64(from_bits=UInt64(fr.cols[ft].get(r))) if not fr.cols[ft].is_null(r) else 0.0
        if fr.cols[ft].is_null(r) or not _finite64(ts):
            raise fail(OMX_E_FORMAT, who + "frames row " + String(r) + " (episode " + String(e) + ") has timestamp " +
                       (String("NULL") if fr.cols[ft].is_null(r) else String(ts)) + " (seconds from the episode's start: a finite number)")
    for r in range(ne):
        var e = ep.get(ei, r)
        var n = ep.get(lc, r)
        if Int(n) != count[r]:
            raise fail(OMX_E_FORMAT, who + "episode " + String(e) + " has length " + String(n) + " but its frames table holds " +
                       String(count[r]) + " of its frames (a length is the episode's frame count)")
    for k in range(len(ds.cameras)):
        var cam = ds.cameras[k]
        var fc = fr.index(cam + ".file")
        var tc = fr.index(cam + ".ts")
        if fc < 0 or tc < 0 or _all_finite(fr.cols[tc]):
            continue
        for r in range(fr.rows()):
            if fr.cols[fc].is_null(r):
                continue
            var ts = Float64(from_bits=UInt64(fr.cols[tc].get(r))) if not fr.cols[tc].is_null(r) else 0.0
            if fr.cols[tc].is_null(r) or not _finite64(ts):
                raise fail(OMX_E_FORMAT, who + "frames row " + String(r) + " (episode " + String(fr.cols[fe].get(r)) + ") names a `" + cam +
                           ".file` with `" + cam + ".ts` " + (String("NULL") if fr.cols[tc].is_null(r) else String(ts)) +
                           " (the frame's time in that file: a finite number)")


def _with_episode_tasks(ep: SharedTable, min_task: List[Int64], task_keys: List[Int], task_vals: List[String]) raises -> SharedTable:
    var task_text = Dict[Int, String]()
    for i in range(len(task_keys)):
        task_text[task_keys[i]] = task_vals[i]
    var ne = ep.rows()
    var tc = ep.index("task")
    var out = Table()
    for c in range(ep.columns()):
        if c == tc:
            var nc = out.add_column("task", TEXT)
            for r in range(ne):
                if min_task[r] == Int64.MAX or Int(min_task[r]) not in task_text:
                    out.append_null(nc)
                else:
                    out.append_text(nc, task_text[Int(min_task[r])])
            continue
        ref sc = ep._table[].cols[c]
        var nc = out.add_vector_column(sc.name, sc.dim, sc.scale) if sc.kind == VECTOR else out.add_column(sc.name, sc.kind, scale=sc.scale)
        out.cols[nc].copy_values_from(sc)
        out.cols[nc].validity = sc.validity.copy()
        out.cols[nc].nulls = sc.nulls
        out.cols[nc].high = sc.high.copy()
        out.cols[nc].vecs = sc.vecs.copy()
        out.cols[nc].vecs64 = sc.vecs64.copy()
        if sc.kind == TEXT:
            out.cols[nc].dict = sc.dict
    out.check()
    return out^.share()


def _lerobot_materialize(ds_addr: Int, mode: Int) raises:
    """F-244: lazy loader callback invoked under Dataset._lazy[].lock. mode 0: episodes.task; mode 1: full frames (+ episodes.task)."""
    ref ds = ptr_at[Pointer[Dataset, MutAnyOrigin]](ds_addr)[]
    ref lz = ptr_at[Pointer[_LazyState, MutAnyOrigin]](Int(Pointer(to=ds._lazy[])))[]
    var ep = lz.episodes
    var ne = ep.rows()
    if mode == 0:
        var min_task = List[Int64](length=ne, fill=Int64.MAX)
        var cols: List[String] = ["episode_index", "task_index"]
        for i in range(len(lz.data_paths)):
            var pr = _read_cols_checked(ds.trust, lz.data_paths[i], cols)
            ref pt = pr.table
            var fe = pt.index("episode_index")
            var ft = pt.index("task_index")
            if fe < 0 or pt.kind(fe) != INT or ft < 0 or pt.kind(ft) != INT:
                raise fail(OMX_E_FORMAT, "`" + lz.data_paths[i] + "` has no INT episode_index and task_index")
            for r in range(pt.rows()):
                if pt.is_null(fe, r) or pt.is_null(ft, r):
                    continue
                var row = ds._ep_index.get(Int(pt.get(fe, r)), -1)
                if row >= 0 and pt.get(ft, r) < min_task[row]:
                    min_task[row] = pt.get(ft, r)
        var ep_ready = _with_episode_tasks(ep, min_task, lz.task_keys, lz.task_vals)
        lz.episodes = ep_ready
        ds.episodes = ep_ready
        return

    var fr = _read_all(ds.trust, lz.data_paths, False)
    _check_data_schema(fr, lz.frames_schema, len(ds.cameras), "`" + lz.data_paths[0] + "`")
    var fe_c = fr.index("episode_index")
    var fti_c = fr.index("task_index")
    var n = fr.rows()
    var pos = List[Int](capacity=n)
    var last = Int64(-1)
    var last_pos = ds._ep_index.get(-1, -1)
    var fe_col = fr.cols[fe_c].view()
    for r in range(n):                                   # (an episode's rows lie together: one lookup a run, F-277)
        if fe_col.is_null(r):
            pos.append(-1)
            continue
        var v = fe_col.get(r)
        if v != last:
            last = v
            last_pos = ds._ep_index.get(Int(v), -1)
        pos.append(last_pos)
    if lz.state[0] == 0:
        var min_task = List[Int64](length=ne, fill=Int64.MAX)
        if fti_c >= 0 and fr.kind(fti_c) == INT:
            var ti = fr.cols[fti_c].view()
            for r in range(n):
                if pos[r] >= 0 and not ti.is_null(r):
                    var v = ti.get(r)
                    if v < min_task[pos[r]]:
                        min_task[pos[r]] = v
        var ep_ready = _with_episode_tasks(ep, min_task, lz.task_keys, lz.task_vals)
        lz.episodes = ep_ready
        ds.episodes = ep_ready
        ep = ep_ready
    _append_video_columns(ds, ep, fr, pos)
    fr.check()
    _check_lerobot_frames(ds, ep, fr)
    var fr_sh = fr^.share()
    lz.frames = fr_sh
    ds.frames = fr_sh
    ds.total_frames = fr_sh.rows()


def lerobot_episode_frames(ds: Dataset, episodes: List[Int]) raises -> SharedTable:
    """F-244: frames for `episodes` only, reading just their `(data/chunk_index, data/file_index)` Parquet shards when `ds.frames` is
    not yet materialized (falling back to `ds.frames_table()` when shards cover the dataset or do not match `ep.length`)."""
    if ds.frames_loaded():
        return ds.frames_table()
    for e in episodes:
        _ = ds.episode_row(e)
    var ep = ds.episodes_meta()
    var dc = ep.index("data/chunk_index")
    var df = ep.index("data/file_index")
    var lc = ep.index("length")
    if dc < 0 or df < 0 or lc < 0 or ep.kind(dc) != INT or ep.kind(df) != INT or ep.kind(lc) != INT:
        return ds.frames_table()
    ref lz = ds._lazy[]
    if len(lz.data_paths) <= 1:
        return ds.frames_table()
    var known = Dict[String, Int]()
    for i in range(len(lz.data_paths)):
        known[lz.data_paths[i]] = 1
    var shards = List[String]()
    var seen_shard = Dict[String, Int]()
    var want_eps = Dict[Int, Int]()
    for e in episodes:
        var r = ds.episode_row(e)
        if ep.is_null(dc, r) or ep.is_null(df, r) or ep.is_null(lc, r):
            return ds.frames_table()
        var rel = String()
        try:
            rel = video_relpath(lz.data_tpl, "", Int(ep.get(dc, r)), Int(ep.get(df, r)))
        except:
            return ds.frames_table()
        var p = ds.root + "/" + rel
        if p not in known:
            return ds.frames_table()
        if p not in seen_shard:
            seen_shard[p] = 1
            shards.append(p)
        want_eps[e] = Int(ep.get(lc, r))
    if len(shards) == 0 or len(shards) >= len(lz.data_paths):
        return ds.frames_table()
    var fr = _read_all(ds.trust, shards, False)
    _check_data_schema(fr, lz.frames_schema, len(ds.cameras), "`" + shards[0] + "`")
    var fe = fr.index("episode_index")
    var ft = fr.index("timestamp")
    var got_cnt = Dict[Int, Int]()
    var pos = List[Int](capacity=fr.rows())
    for r in range(fr.rows()):
        if fr.is_null(fe, r):
            return ds.frames_table()
        var e = Int(fr.get(fe, r))
        pos.append(ds._ep_index.get(e, -1))
        if e in want_eps:
            var ts = fr.get_float(ft, r) if not fr.is_null(ft, r) else 0.0
            if fr.is_null(ft, r) or not _finite64(ts):
                raise fail(OMX_E_FORMAT, "reader `lerobot`: frames row " + String(r) + " (episode " + String(e) + ") has timestamp " +
                           (String("NULL") if fr.is_null(ft, r) else String(ts)) + " (seconds from the episode's start: a finite number)")
            got_cnt[e] = got_cnt.get(e, 0) + 1
    for e in episodes:
        if got_cnt.get(e, 0) != want_eps[e]:
            return ds.frames_table()
    _append_video_columns(ds, ep, fr, pos)
    fr.check()
    return fr^.share()


def open_lerobot(path: String) raises -> Dataset:
    """Opens the LeRobot v3 dataset in folder `path` lazily (F-244): reads `meta/info.json`, `meta/tasks.parquet`,
    `meta/episodes/**/*.parquet`, and the first data file's Parquet footer; `data/**/*.parquet` pages load on first `frames` use."""
    var t0 = perf_counter_ns()
    var root = String(path)
    while root.byte_length() > 1 and root.endswith("/"):
        var cut = String(root[byte=:root.byte_length() - 1])
        root = cut
    if not isdir(root):
        raise fail(OMX_E_IO, "`" + root + "` is not a folder (a LeRobot v3 dataset is a folder with meta/ and data/)")
    var slash = root.rfind("/").or_else(-1)
    var trust = FileTrust(root, String(root[byte=slash + 1:]) if slash >= 0 else root)   # refuses a root of `/`
    var info_path = root + "/meta/info.json"
    if not isfile(info_path):
        raise fail(OMX_E_IO, "`" + root + "` has no meta/info.json: not a LeRobot dataset")      # a missing file is IO (Python agrees)
    var text = String()
    try:
        var f = trust.open(info_path)
        text = f.read()
        f^.close()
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
    var hint_names = List[String]()
    var hint_dims = List[Int]()
    var feats = doc.get(doc.root(), "features")
    if feats >= 0 and doc.kind(feats) == J_OBJ:
        for i in range(doc.size(feats)):
            var ft = doc.child(feats, i)
            var dt = doc.get(ft, "dtype")
            var dtype = doc.string(dt) if dt >= 0 and doc.kind(dt) == J_STR else String()
            if dtype == "video":
                ds.cameras.append(doc.key(ft))
                var hw = _stated_size(doc, ft)
                ds.cam_h.append(hw[0])
                ds.cam_w.append(hw[1])
            elif dtype != "image" and dtype != "string":
                var sh = doc.get(ft, "shape")
                if sh >= 0 and doc.kind(sh) == J_ARR and doc.size(sh) == 1:
                    var d0 = doc.child(sh, 0)
                    if doc.kind(d0) == J_NUM:
                        var dv = doc.number(d0)
                        if dv >= 1.0 and dv <= 65536.0 and dv == Float64(Int(dv)):
                            hint_names.append(doc.key(ft))
                            hint_dims.append(Int(dv))
    if len(ds.cameras) > 0 and ds.video_path.byte_length() == 0:
        raise fail(OMX_E_FORMAT, "`" + root + "`: meta/info.json lists cameras but no video_path")
    var data_tpl = String(DEFAULT_DATA_PATH)
    try:
        for k in range(len(ds.cameras)):                    # the template and every camera key make paths inside the folder
            _ = video_relpath(ds.video_path, ds.cameras[k], 0, 0)
        var dp = _info_text(doc, "data_path", "")
        if dp.byte_length() > 0:
            check_relpath(dp, "data_path")
            data_tpl = dp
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
    var task_keys = List[Int]()
    var task_vals = List[String]()
    var tasks = Table.empty()
    _ = tasks.add_column("task_index", INT)
    _ = tasks.add_column("task", TEXT)
    for r in range(tt.rows()):
        if tt.is_null(ti_c, r):
            continue
        var k = Int(tt.get(ti_c, r))
        var w = tt.text_of(name_c, Int(tt.get(name_c, r))) if not tt.is_null(name_c, r) else String()
        task_text[k] = w
        task_keys.append(k)
        task_vals.append(w)
        tasks.append(0, Int64(k))
        if tt.is_null(name_c, r):
            tasks.append_null(1)
        else:
            tasks.append_text(1, w)

    # episodes: every non-stats column (plus stats/task_index/min transiently when every episodes file has it), sorted by episode_index
    var ep_files = _parquet_files(root + "/meta/episodes", ds.real_root)
    if len(ep_files) == 0:
        raise fail(OMX_E_FORMAT, "`" + root + "` has no meta/episodes/**/*.parquet")
    var have_task_min = True
    for i in range(len(ep_files)):
        if not _has_col_checked(ds.trust, ep_files[i], "stats/task_index/min"):
            have_task_min = False
            break
    var ep_raw = _read_all(ds.trust, ep_files, True, have_task_min).share()
    var ei_c = ep_raw.index("episode_index")
    var len_c_raw = ep_raw.index("length")
    if ei_c < 0 or len_c_raw < 0 or ep_raw.kind(ei_c) != INT or ep_raw.kind(len_c_raw) != INT:
        raise fail(OMX_E_FORMAT, "`" + root + "`: the episodes files have no episode_index and length (INT)")
    var stm_raw = ep_raw.index("stats/task_index/min")
    var ep = _sorted_by(ep_raw, ei_c, stm_raw)
    var len_c = ep.index("length")
    var ne = ep.rows()
    for r in range(ne):
        if ep.is_null(ei_c, r):
            raise fail(OMX_E_FORMAT, "`" + root + "`: an episode row has no episode_index")
        var e = Int(ep.get(ei_c, r))
        if e in ds._ep_index:
            raise fail(OMX_E_FORMAT, "`" + root + "`: episode " + String(e) + " is listed twice in meta/episodes")
        ds._ep_index[e] = r

    # populate episodes.task at open when stats/task_index/min gives every non-empty episode's min(task_index)
    var ep_task_ready = False
    var min_task = List[Int64](length=ne, fill=Int64.MAX)
    if stm_raw >= 0 and ep_raw.kind(stm_raw) == VECTOR and ep_raw.dim(stm_raw) == 1:
        var ok = True
        for r_raw in range(ep_raw.rows()):
            var e = Int(ep_raw.get(ei_c, r_raw))
            var row = ds._ep_index[e]
            if ep_raw.is_null(len_c_raw, r_raw) or ep_raw.get(len_c_raw, r_raw) <= 0:
                continue
            if ep_raw.is_null(stm_raw, r_raw):
                ok = False
                break
            var vf = Float64(ep_raw.vector(stm_raw, r_raw)[0])
            if not _finite64(vf) or vf != Float64(Int64(vf)) or Int(Int64(vf)) not in task_text:
                ok = False
                break
            min_task[row] = Int64(vf)
        ep_task_ready = ok
    if ne == 0:
        ep_task_ready = True

    var task_c = ep.add_column("task", TEXT)
    var sec_c = ep.add_column("seconds", FLOAT)
    var rob_c = ep.add_column("robot", TEXT)
    for r in range(ne):
        if not ep_task_ready or min_task[r] == Int64.MAX or Int(min_task[r]) not in task_text:
            ep.append_null(task_c)
        else:
            ep.append_text(task_c, task_text[Int(min_task[r])])
        if ep.is_null(len_c, r):
            ep.append_null(sec_c)
        else:
            ep.append_float(sec_c, Float64(ep.get(len_c, r)) / ds.fps)
        ep.append_text(rob_c, ds.robot)

    # the Dataset's video refs from meta/episodes (no data/ read needed)
    for k in range(len(ds.cameras)):
        var cam = ds.cameras[k]
        var cc = ep.index("videos/" + cam + "/chunk_index")
        var fc = ep.index("videos/" + cam + "/file_index")
        var tc = ep.index("videos/" + cam + "/from_timestamp")
        if cc < 0 or fc < 0 or tc < 0:
            raise fail(OMX_E_FORMAT, "`" + root + "`: the episodes files have no videos/" + cam + "/chunk_index, file_index and from_timestamp")
        var path_of = List[String](capacity=ne)
        for r in range(ne):
            if ep.is_null(cc, r) or ep.is_null(fc, r):
                path_of.append(String())
            else:
                path_of.append(root + "/" + video_relpath(ds.video_path, cam, Int(ep.get(cc, r)), Int(ep.get(fc, r))))
        var vfrom = List[Float64](capacity=ne)
        var vto = List[Float64](capacity=ne)
        var to_err = String()
        var toc = ep.index("videos/" + cam + "/to_timestamp")
        if toc < 0:
            to_err = "column `videos/" + cam + "/to_timestamp` not found"
        for r in range(ne):
            vfrom.append(ep.get_float(tc, r))
            vto.append(ep.get_float(toc, r) if toc >= 0 else 0.0)
        ds._vfile.append(path_of^)
        ds._vfrom.append(vfrom^)
        ds._vto.append(vto^)
        ds._vto_err.append(to_err)

    # data files: check trust on every path, and read the 0-row frames schema from data_files[0]'s footer
    var data_files = _parquet_files(root + "/data", ds.real_root)
    if len(data_files) == 0:
        raise fail(OMX_E_FORMAT, "`" + root + "` has no data/**/*.parquet")
    ds.data_files = len(data_files)
    _check_all(ds.trust, data_files)
    var f0 = ds.trust.open(data_files[0])
    var rp0 = ds.trust.read_path(f0, data_files[0])
    var fschema_t = Table.empty()
    try:
        var sr = parquet_schema(rp0, fschema_t, hint_names, hint_dims)
        if not sr[1]:
            var r0 = read_parquet(rp0, compact=False)
            swap(fschema_t, r0.table)
            fschema_t = take_rows(fschema_t^.share(), List[Int]())
        close_quietly(f0^)
    except e:
        close_quietly(f0^)
        raise reword(e, rp0, data_files[0])
    var fe_c = fschema_t.index("episode_index")
    if fe_c < 0 or fschema_t.kind(fe_c) != INT:
        raise fail(OMX_E_FORMAT, "`" + root + "`: the data files have no episode_index (INT)")
    var ts_c = fschema_t.index("timestamp")
    if ts_c < 0 or fschema_t.kind(ts_c) != FLOAT:
        raise fail(OMX_E_FORMAT, "`" + root + "`: the data files have no timestamp (FLOAT: seconds from the episode's start)")
    for k in range(len(ds.cameras)):
        var cam = ds.cameras[k]
        _ = fschema_t.add_column(cam + ".file", TEXT)
        _ = fschema_t.add_column(cam + ".ts", FLOAT)
    fschema_t.check()
    ep.check()
    var fschema = fschema_t^.share()
    ds.episodes = ep^.share()
    ds.frames = fschema
    ds.tasks = tasks^.share()
    var fn_lazy = _lerobot_materialize
    var loader_addr = Pointer(to=fn_lazy).unsafe_bitcast[Int]()[]   # lifetime: ok (function pointer read at once)
    ds._set_lazy(loader_addr, ep_task_ready, fschema, data_files^, data_tpl, task_keys^, task_vals^)
    ds.open_seconds = Float64(perf_counter_ns() - t0) / 1e9
    return ds^

