"""Export: chosen episodes, or time ranges of them, written as a LeRobot v3 dataset that `lerobot` loads unchanged (F-229; the Python
reference is `omxcore.robot.export`, robot/exporter.py, whose rules this follows: decision D-R11).

    var r = export(ds, [31, 4, 17], "out/picked")                              # whole episodes, in the order given
    var r = export_moments(ds, [3, 3], [1.5, 6.0], [4.0, 9.0], "out/moments")  # (episode, t0, t1): rows with t0 <= timestamp < t1
    r.episodes, r.frames, r.videos_linked, r.videos_copied, r.seconds

What is written (`out` must be a new or empty folder, not inside the source):
- video: every MP4 file an exported episode's frames are in, byte for byte at its original chunk / file path, hard-linked to the source
  file (links resolved), else copied (another filesystem, no permission to link). Nothing is cut or re-encoded: each new episode keeps its
  (chunk, file, from_timestamp, to_timestamp), so lerobot decodes exactly the source's frames.
- data: the episodes' rows, each episode's rows ordered by frame_index, in one Parquet file at info.json's data_path for chunk 0 file 0;
  episode_index renumbered 0..n-1 in the order given and `index` contiguous from 0; every other column as the source holds it. The file is
  pyarrow's layout (`ParquetStyle.like_pyarrow`): the source's Arrow types come back (list<float> state and action, float timestamp,
  int64 indices; columns the reader widened, as int32 to int64, stay widened: lerobot casts them to info.json's features).
- meta/episodes/chunk-000/file-000.parquet: episode_index, tasks (list<string>: the episode's task), length, data/chunk_index, data/file_index,
  dataset_from_index, dataset_to_index, meta/episodes/chunk_index, meta/episodes/file_index, per camera videos/<camera>/chunk_index,
  file_index, from_timestamp, to_timestamp, then stats/<feature>/min, max, mean, std, count of every numeric feature (info.json's features
  that are not video, image or string), computed from the episode's exported rows in float64 and stored as list<float> (the engine's
  VECTOR: float32, the source's own action / state stats type; lerobot does not read these columns when it loads a dataset).
- meta/stats.json: the cameras' stats copied from the source's stats.json, text unchanged; every numeric feature's min / max / mean / std
  (population) / count over all the exported rows, float64.
- meta/info.json: the source's, every member's text unchanged but total_episodes, total_frames and splits ({"train": "0:n"});
  data_files_size_in_mb / video_files_size_in_mb added when absent (100 / 500, lerobot's defaults); exported_from added
  ({"repo", "episodes", "by"}, and "ranges" for moments).
- meta/tasks.parquet: copied byte for byte (task_index values are kept, so every task stays valid).

The moments form: each (episode, t0, t1) becomes a new episode of the rows whose timestamp is in [t0, t1) (seconds from the episode's
start, the `timestamp` column), re-based: frame_index from 0, timestamp minus the first kept row's (in float64, then rounded to the
column's float32), and its video span starts that much later (from_timestamp + the first kept timestamp; to_timestamp the last kept
frame's end, at most the source's). The same episode may appear in several ranges, and ranges may overlap.

Refused before anything is written: no episodes, an episode listed twice (whole form), an episode the dataset does not have, a range
whose t0 or t1 is NaN, t1 <= t0, or that holds no rows; an `out` that exists and is not an empty folder, or that is inside the dataset's
folder (links resolved), or whose part after the last existing folder holds a `..`; a video file that is missing or outside the dataset
folder (`check_inside`). An error while writing (disk full) leaves the files written so far.
"""
from std.os import listdir, makedirs
from std.os.path import isdir, isfile, exists, realpath
from std.time import perf_counter_ns
from std.ffi import external_call
from std.math import sqrt
from ..table import Table, SharedTable, INT, DECIMAL, TEXT, FLOAT, BOOL, VECTOR, F32_COLUMN, take_rows
from ..parquet import write_parquet, ParquetStyle
from ..floatfmt import float_text
from .json import parse_json, JsonDoc, json_string, J_OBJ, J_STR
from .readers.lerobot import LeRobotDataset, video_relpath, check_relpath
from .errors import fail, OMX_E_ARG, OMX_E_IO, OMX_E_FORMAT

comptime COPY_CHUNK = 16 << 20       # bytes a copied video file is read and written at a time
comptime EXPORTED_BY = "omxcore.robot.export"


struct ExportResult(Movable):
    var out: String                  # the folder written
    var episodes: Int
    var frames: Int
    var videos_linked: Int           # MP4 files hard-linked ...
    var videos_copied: Int           # ... and copied (linking failed)
    var seconds: Float64

    def __init__(out self, out_dir: String):
        self.out = out_dir
        self.episodes = 0
        self.frames = 0
        self.videos_linked = 0
        self.videos_copied = 0
        self.seconds = 0.0


@fieldwise_init
struct _Piece(Copyable, Movable):
    """One new episode: its source episode and frames rows (by frame_index), and what is taken off its frame_index and timestamp."""
    var episode: Int
    var rows: List[Int]
    var shift_fi: Int64
    var shift_ts: Float64
    var t0: Float64
    var t1: Float64


def export(ds: LeRobotDataset, episodes: List[Int], dest: String, repo_id: String = "") raises -> ExportResult:
    """Writes `episodes` (whole, renumbered 0..n-1 in this order) as a LeRobot v3 dataset in folder `out` (module doc)."""
    if len(episodes) == 0:
        raise fail(OMX_E_ARG, "export: no episodes to export")
    var seen = Dict[Int, Int]()
    for e in episodes:
        if e in seen:
            raise fail(OMX_E_ARG, "export: episode " + String(e) + " is listed twice")
        seen[e] = 1
    var rows = _rows_of(ds, episodes)
    var pieces = List[_Piece]()
    for i in range(len(episodes)):
        pieces.append(_Piece(episodes[i], rows[i].copy(), 0, 0.0, -1.0, -1.0))
    return _export(ds, pieces, dest, repo_id, False)


def export_moments(ds: LeRobotDataset, episodes: List[Int], t0: List[Float64], t1: List[Float64], dest: String,
                   repo_id: String = "") raises -> ExportResult:
    """Writes each (episodes[i], t0[i], t1[i]) as a new episode i: the rows with t0 <= timestamp < t1, re-based (module doc)."""
    var n = len(episodes)
    if n == 0:
        raise fail(OMX_E_ARG, "export: no ranges to export")
    if len(t0) != n or len(t1) != n:
        raise fail(OMX_E_ARG, "export: " + String(n) + " episodes, " + String(len(t0)) + " t0 and " + String(len(t1)) + " t1")
    var ts_c = ds.frames.index("timestamp")
    var fi_c = ds.frames.index("frame_index")
    if ts_c < 0 or ds.frames.kind(ts_c) != FLOAT:
        raise fail(OMX_E_FORMAT, "export: the dataset's frames have no FLOAT timestamp column: ranges cannot be cut")
    var rows = _rows_of(ds, episodes)
    var pieces = List[_Piece]()
    for i in range(n):
        var a = t0[i]
        var b = t1[i]
        var what = "export: range " + String(i) + " (episode " + String(episodes[i]) + ", " + _num(a) + ", " + _num(b) + ")"
        if a != a or b != b:
            raise fail(OMX_E_ARG, what + ": a time is NaN")
        if not (b > a):
            raise fail(OMX_E_ARG, what + ": t1 must be after t0")
        var keep = List[Int]()
        for r in rows[i]:
            if ds.frames.is_null(ts_c, r):
                continue
            var t = ds.frames.get_float(ts_c, r)
            if t >= a and t < b:
                keep.append(r)
        if len(keep) == 0:
            raise fail(OMX_E_ARG, what + " holds no frames (the episode's timestamps run from " + _span_text(ds, rows[i], ts_c) + ")")
        var first = keep[0]
        var sfi = ds.frames.get(fi_c, first) if not ds.frames.is_null(fi_c, first) else Int64(0)
        pieces.append(_Piece(episodes[i], keep^, sfi, ds.frames.get_float(ts_c, first), a, b))
    return _export(ds, pieces, dest, repo_id, True)


# ── the rows ──────────────────────────────────────────────────────────────────────────────────────────────────

def _rows_of(ds: LeRobotDataset, episodes: List[Int]) raises -> List[List[Int]]:
    """Each listed episode's rows of `ds.frames`, ordered by frame_index (stable); an episode the dataset does not have raises."""
    var fr = ds.frames
    var ei_c = fr.index("episode_index")
    var fi_c = fr.index("frame_index")
    if ei_c < 0 or fr.kind(ei_c) != INT or fi_c < 0 or fr.kind(fi_c) != INT:
        raise fail(OMX_E_FORMAT, "export: the dataset's frames have no episode_index and frame_index (INT) columns")
    var slot = Dict[Int, Int]()                          # episode -> its slot in `got`
    var got = List[List[Int]]()
    for e in episodes:
        _ = ds.episode_row(e)                            # (raises: no such episode)
        if e not in slot:
            slot[e] = len(got)
            got.append(List[Int]())
    var vals = fr.values(ei_c)
    for r in range(fr.rows()):
        if fr.is_null(ei_c, r):
            continue
        var k = slot.get(Int(vals[r]), -1)
        if k >= 0:
            got[k].append(r)
    for k in range(len(got)):
        _sort_by_frame(got[k], fr, fi_c)
    var out = List[List[Int]]()
    for e in episodes:
        var k = slot[e]
        if len(got[k]) == 0:
            raise fail(OMX_E_FORMAT, "export: episode " + String(e) + " has no rows in the dataset's data files")
        out.append(got[k].copy())
    return out^


def _sort_by_frame(mut rows: List[Int], fr: SharedTable, fi_c: Int):
    var n = len(rows)
    var ordered = True
    for i in range(1, n):
        if fr.get(fi_c, rows[i]) < fr.get(fi_c, rows[i - 1]):
            ordered = False
            break
    if ordered:
        return
    var tmp = List[Int](length=n, fill=0)                # bottom-up merge sort: stable, as pyarrow's sort_by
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
                if fr.get(fi_c, rows[b]) < fr.get(fi_c, rows[a]):
                    tmp[k] = rows[b]
                    b += 1
                else:
                    tmp[k] = rows[a]
                    a += 1
                k += 1
            while a < mid:
                tmp[k] = rows[a]
                a += 1
                k += 1
            while b < hi:
                tmp[k] = rows[b]
                b += 1
                k += 1
            lo += 2 * width
        for i in range(n):
            rows[i] = tmp[i]
        width *= 2


def _span_text(ds: LeRobotDataset, rows: List[Int], ts_c: Int) -> String:
    var lo = Float64.MAX
    var hi = -Float64.MAX
    for r in rows:
        if not ds.frames.is_null(ts_c, r):
            lo = min(lo, ds.frames.get_float(ts_c, r))
            hi = max(hi, ds.frames.get_float(ts_c, r))
    return _num(lo) + " to " + _num(hi)


# ── the folder ────────────────────────────────────────────────────────────────────────────────────────────────

def _strip_slashes(path: String) -> String:
    var p = path
    while p.byte_length() > 1 and p.endswith("/"):
        var cut = String(p[byte=:p.byte_length() - 1])
        p = cut
    return p


def check_out_folder(ds: LeRobotDataset, dest: String) raises -> String:
    """`out` without trailing slashes, after the refusals: it exists and is not an empty folder, or it is (or would be) inside the dataset's
    folder, links resolved."""
    var o = _strip_slashes(dest)
    if o.byte_length() == 0:
        raise fail(OMX_E_ARG, "export: the output folder is empty text")
    if exists(o):
        if not isdir(o):
            raise fail(OMX_E_ARG, "export: `" + o + "` exists and is not a folder")
        if len(listdir(o)) > 0:
            raise fail(OMX_E_ARG, "export: `" + o + "` is not empty (export writes only into a new or empty folder)")
    var probe = o                                        # the deepest folder of `o` that exists, and what is below it
    var tail = String()
    while not exists(probe):
        var slash = probe.rfind("/")
        var part = String(probe[byte=slash + 1:]) if slash >= 0 else probe
        if part == "..":
            raise fail(OMX_E_ARG, "export: `" + o + "` has a `..` part below a folder that does not exist: refused")
        tail = "/" + part + tail
        if slash < 0:
            probe = "."
        elif slash == 0:
            probe = "/"
        else:
            var up = String(probe[byte=:slash])
            probe = up
    var real = realpath(probe)
    var full = real
    if tail.byte_length() > 0:
        full = (real if real != "/" else String()) + tail
    var root = ds.real_root
    if full == root or (root != "/" and full.startswith(root + "/")) or root == "/":
        raise fail(OMX_E_ARG, "export: `" + o + "` is inside the dataset `" + ds.repo + "` (`" + root + "`): write the export somewhere else")
    return o


def repo_name(root: String, folder: String) -> String:
    """The dataset's name for exported_from: `org/name` for a Hugging Face snapshot folder (`.../datasets--org--name/snapshots/<rev>`),
    else the folder's name."""
    var parts = _strip_slashes(root).split("/")
    var n = len(parts)
    if n >= 3 and parts[n - 2] == "snapshots" and parts[n - 3].startswith("datasets--"):
        var id = String(parts[n - 3])
        var rest = String(id[byte=10:])
        var cut = rest.find("--")
        if cut > 0:
            return String(rest[byte=:cut]) + "/" + String(rest[byte=cut + 2:])
    return folder


def _link_or_copy(src: String, dst: String) raises -> Bool:
    """`dst` as a hard link to `src` (links resolved); a copy when linking fails. True when linked."""
    var s = realpath(src)
    var d = dst
    if external_call["link", Int32](s.as_c_string_span().ptr(), d.as_c_string_span().ptr()) == 0:
        return True
    _copy_file(s, d)
    return False


def _copy_file(src: String, dst: String) raises:
    var tmp = dst + ".part"
    try:
        var fin = open(src, "r")
        var fout = open(tmp, "w")
        while True:
            var b = fin.read_bytes(COPY_CHUNK)
            if len(b) == 0:
                break
            fout.write_bytes(Span(b))
        fin.close()
        fout.close()
    except e:
        _ = external_call["unlink", Int32](tmp.as_c_string_span().ptr())
        raise fail(OMX_E_IO, "export: copying `" + src + "` to `" + dst + "`: " + String(e))
    var d = dst
    if external_call["rename", Int32](tmp.as_c_string_span().ptr(), d.as_c_string_span().ptr()) != 0:
        _ = external_call["unlink", Int32](tmp.as_c_string_span().ptr())
        raise fail(OMX_E_IO, "export: could not move `" + tmp + "` to `" + dst + "`")


def _parent(path: String) -> String:
    var slash = path.rfind("/")
    return String(path[byte=:slash]) if slash > 0 else String(".")


def _write_text(path: String, text: String) raises:
    try:
        var f = open(path, "w")
        f.write(text)
        f.close()
    except e:
        raise fail(OMX_E_IO, "export: writing `" + path + "`: " + String(e))


def _write_parquet_io(path: String, t: Table, style: ParquetStyle) raises:
    """write_parquet, its failure OMX_E_IO (the shared engine's "couldn't write `...`" has no code; ABI 1 said OMX_E_IO)."""
    try:
        write_parquet(path, t, style=style)
    except e:
        raise fail(OMX_E_IO, "export: writing `" + path + "`: " + String(e))


def _read_text(path: String) raises -> String:
    try:
        var f = open(path, "r")
        var t = f.read()
        f.close()
        return t^
    except e:
        raise fail(OMX_E_IO, "export: reading `" + path + "`: " + String(e))


# ── numbers ───────────────────────────────────────────────────────────────────────────────────────────────────

def _num(x: Float64) -> String:
    """A float64 as Python's json.dumps writes it: the shortest text that reads back, NaN / Infinity / -Infinity."""
    if x != x:
        return "NaN"
    if x == Float64.MAX * 2.0:
        return "Infinity"
    if x == -Float64.MAX * 2.0:
        return "-Infinity"
    return float_text(x)


struct _Stats(Movable):
    var mn: List[Float64]
    var mx: List[Float64]
    var mean: List[Float64]
    var std: List[Float64]
    var count: Int

    def __init__(out self, d: Int):
        self.mn = List[Float64](length=d, fill=0.0)
        self.mx = List[Float64](length=d, fill=0.0)
        self.mean = List[Float64](length=d, fill=0.0)
        self.std = List[Float64](length=d, fill=0.0)
        self.count = 0

    def json(self) -> String:
        return ('{"min": ' + _list(self.mn) + ', "max": ' + _list(self.mx) + ', "mean": ' + _list(self.mean) + ', "std": ' +
                _list(self.std) + ', "count": [' + String(self.count) + "]}")


def _list(v: List[Float64]) -> String:
    var s = String("[")
    for i in range(len(v)):
        s += (", " if i > 0 else "") + _num(v[i])
    return s + "]"


def _value(t: Table, c: Int, r: Int, d: Int) -> Float64:
    ref col = t.cols[c]
    if col.kind == VECTOR:
        return Float64(col.vecs[r * col.dim + d])
    if col.kind == FLOAT:
        return Float64(from_bits=UInt64(col.values[r]))
    if col.kind == DECIMAL:
        var p = 1.0
        for _ in range(col.scale):
            p *= 10.0
        return Float64(col.values[r]) / p
    return Float64(col.values[r])


def _stats(t: Table, c: Int, lo: Int, hi: Int) -> _Stats:
    """min / max / mean / std (population) / count of column c over rows lo..hi, per dimension, in float64 (the reference's np.float64 rules:
    a NaN makes min, max, mean and std NaN). NULL rows are left out."""
    var d = t.cols[c].dim if t.cols[c].kind == VECTOR else 1
    var s = _Stats(d)
    var nan = Float64(from_bits=UInt64(0x7FF8000000000000))
    for k in range(d):
        var n = 0
        var sum = 0.0
        var mn = 0.0
        var mx = 0.0
        var bad = False
        for r in range(lo, hi):
            if t.cols[c].is_null(r):
                continue
            var v = _value(t, c, r, k)
            if v != v:
                bad = True
            if n == 0 or v < mn:
                mn = v
            if n == 0 or v > mx:
                mx = v
            sum += v
            n += 1
        var mean = sum / Float64(n) if n > 0 else nan
        var sq = 0.0
        for r in range(lo, hi):
            if not t.cols[c].is_null(r):
                var dv = _value(t, c, r, k) - mean
                sq += dv * dv
        s.mn[k] = nan if bad or n == 0 else mn
        s.mx[k] = nan if bad or n == 0 else mx
        s.mean[k] = mean
        s.std[k] = sqrt(sq / Float64(n)) if n > 0 else nan
        s.count = n
    return s^


# ── the export ────────────────────────────────────────────────────────────────────────────────────────────────

def _export(ds: LeRobotDataset, pieces: List[_Piece], dest: String, repo_id: String, moments: Bool) raises -> ExportResult:
    var t_start = perf_counter_ns()
    var o = check_out_folder(ds, dest)
    var info_path = ds.root + "/meta/info.json"
    var info = parse_json(_read_text(info_path))
    var root = info.root()
    var data_tpl = String("data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet")
    var dp = info.get(root, "data_path")
    if dp >= 0 and info.kind(dp) == J_STR:
        data_tpl = info.string(dp)
    var data_rel = video_relpath(data_tpl, "", 0, 0)
    check_relpath(data_rel, "data_path")

    # the source data columns: the frames table's, before the reader's <camera>.file / <camera>.ts
    var fr = ds.frames
    var ncols = fr.columns() - 2 * len(ds.cameras)
    var src_cols = List[Int]()
    for c in range(ncols):
        src_cols.append(c)

    # every video file, checked before anything is written
    var ep = ds.episodes
    var vid_src = List[String]()                         # (source path, relative path), each file once
    var vid_rel = List[String]()
    var seen_rel = Dict[String, Int]()
    for p in pieces:
        var r = ds.episode_row(p.episode)
        for cam in ds.cameras:
            var cc = ep.column("videos/" + cam + "/chunk_index")
            var fc = ep.column("videos/" + cam + "/file_index")
            if ep.is_null(cc, r) or ep.is_null(fc, r):
                raise fail(OMX_E_FORMAT, "export: episode " + String(p.episode) + " names no video file for `" + cam + "`")
            var rel = video_relpath(ds.video_path, cam, Int(ep.get(cc, r)), Int(ep.get(fc, r)))
            if rel in seen_rel:
                continue
            var src = ds.root + "/" + rel
            ds.check_inside(src)
            if not isfile(src):
                raise fail(OMX_E_IO, "export: the video file `" + src + "` is missing")
            seen_rel[rel] = 1
            vid_src.append(src)
            vid_rel.append(rel)
    var tasks_src = ds.root + "/meta/tasks.parquet"
    ds.check_inside(tasks_src)

    # the data rows, renumbered
    var all_rows = List[Int]()
    var starts = List[Int]()
    for p in pieces:
        starts.append(len(all_rows))
        all_rows.extend(p.rows.copy())
    starts.append(len(all_rows))
    var data = take_rows(fr, all_rows, src_cols)
    var d_ei = data.column("episode_index")
    var d_ix = data.index("index")
    var d_fi = data.column("frame_index")
    var d_ts = data.index("timestamp")
    for i in range(len(pieces)):
        for r in range(starts[i], starts[i + 1]):
            data.cols[d_ei].values[r] = Int64(i)
            if d_ix >= 0:
                data.cols[d_ix].values[r] = Int64(r)
            if moments:
                if not data.cols[d_fi].is_null(r):
                    data.cols[d_fi].values[r] -= pieces[i].shift_fi
                if d_ts >= 0 and not data.cols[d_ts].is_null(r):
                    var t = Float64(from_bits=UInt64(data.cols[d_ts].values[r])) - pieces[i].shift_ts
                    if data.cols[d_ts].scale == F32_COLUMN:
                        t = Float64(Float32(t))
                    data.cols[d_ts].values[r] = Int64(t.to_bits())
    if d_ix >= 0 and data.cols[d_ix].nulls > 0:                    # (a renumbered index has a value in every row)
        data.cols[d_ix].validity = List[UInt8]()
        data.cols[d_ix].nulls = 0
    if data.cols[d_ei].nulls > 0:
        data.cols[d_ei].validity = List[UInt8]()
        data.cols[d_ei].nulls = 0

    # numeric features: info.json's that are not video / image / string and are data columns, in info.json's order
    var numeric = List[String]()
    var feats = info.get(root, "features")
    if feats >= 0 and info.kind(feats) == J_OBJ:
        for i in range(info.size(feats)):
            var ft = info.child(feats, i)
            var dt = info.get(ft, "dtype")
            var dtype = info.string(dt) if dt >= 0 and info.kind(dt) == J_STR else String()
            var name = info.key(ft)
            if dtype == "video" or dtype == "image" or dtype == "string":
                continue
            var c = data.index(name)
            if c < 0:
                continue
            var k = data.kind(c)
            if k == INT or k == FLOAT or k == VECTOR or k == BOOL or k == DECIMAL:
                numeric.append(name)

    # the episodes table
    var e = Table()
    var c_ei = e.add_column("episode_index", INT)
    var c_task = e.add_column("tasks", TEXT)
    var c_len = e.add_column("length", INT)
    var c_dc = e.add_column("data/chunk_index", INT)
    var c_df = e.add_column("data/file_index", INT)
    var c_from = e.add_column("dataset_from_index", INT)
    var c_to = e.add_column("dataset_to_index", INT)
    var c_mc = e.add_column("meta/episodes/chunk_index", INT)
    var c_mf = e.add_column("meta/episodes/file_index", INT)
    var cam_cols = List[Int]()
    for cam in ds.cameras:
        cam_cols.append(e.add_column("videos/" + cam + "/chunk_index", INT))
        _ = e.add_column("videos/" + cam + "/file_index", INT)
        _ = e.add_column("videos/" + cam + "/from_timestamp", FLOAT)
        _ = e.add_column("videos/" + cam + "/to_timestamp", FLOAT)
    var stat_cols = List[Int]()
    for name in numeric:
        var c = data.index(name)
        var d = data.dim(c) if data.kind(c) == VECTOR else 1
        stat_cols.append(e.add_vector_column("stats/" + name + "/min", d))
        _ = e.add_vector_column("stats/" + name + "/max", d)
        _ = e.add_vector_column("stats/" + name + "/mean", d)
        _ = e.add_vector_column("stats/" + name + "/std", d)
        _ = e.add_vector_column("stats/" + name + "/count", 1)
    var task_c = ep.index("task")
    for i in range(len(pieces)):
        var p = pieces[i].copy()
        var r = ds.episode_row(p.episode)
        var n = starts[i + 1] - starts[i]
        e.append(c_ei, Int64(i))
        if task_c >= 0 and not ep.is_null(task_c, r):
            e.append_text(c_task, ep.text_of(task_c, Int(ep.get(task_c, r))))
        else:
            e.append_null(c_task)
        e.append(c_len, Int64(n))
        e.append(c_dc, 0)
        e.append(c_df, 0)
        e.append(c_from, Int64(starts[i]))
        e.append(c_to, Int64(starts[i + 1]))
        e.append(c_mc, 0)
        e.append(c_mf, 0)
        for k in range(len(ds.cameras)):
            var cam = ds.cameras[k]
            var base = cam_cols[k]
            e.append(base, ep.get(ep.column("videos/" + cam + "/chunk_index"), r))
            e.append(base + 1, ep.get(ep.column("videos/" + cam + "/file_index"), r))
            var a_c = ep.column("videos/" + cam + "/from_timestamp")
            var b_c = ep.column("videos/" + cam + "/to_timestamp")
            var a = ep.get_float(a_c, r)
            var b = ep.get_float(b_c, r)
            if moments:                                  # the range's span in the same file: from its first kept frame to its last's end
                var last = pieces[i].rows[len(pieces[i].rows) - 1]
                var ts_c = fr.column("timestamp")
                var end = a + fr.get_float(ts_c, last) + 1.0 / ds.fps
                a = a + p.shift_ts
                b = min(b, end) if not ep.is_null(b_c, r) else end
            if ep.is_null(a_c, r):
                e.append_null(base + 2)
            else:
                e.append_float(base + 2, a)
            if ep.is_null(b_c, r) and not moments:
                e.append_null(base + 3)
            else:
                e.append_float(base + 3, b)
        for k in range(len(numeric)):
            var s = _stats(data, data.index(numeric[k]), starts[i], starts[i + 1])
            var base = stat_cols[k]
            e.append_vector(base, _f32(s.mn))
            e.append_vector(base + 1, _f32(s.mx))
            e.append_vector(base + 2, _f32(s.mean))
            e.append_vector(base + 3, _f32(s.std))
            e.append_vector(base + 4, [Float32(s.count)])

    # stats.json: the cameras' from the source, the numeric features' from all the rows
    var stats = String("{")
    var first = True
    var src_stats = ds.root + "/meta/stats.json"
    if isfile(src_stats):
        var sj = parse_json(_read_text(src_stats))
        if sj.kind(sj.root()) == J_OBJ:
            for i in range(sj.size(sj.root())):
                var kid = sj.child(sj.root(), i)
                var is_cam = False
                for cam in ds.cameras:
                    if cam == sj.key(kid):
                        is_cam = True
                if is_cam:
                    stats += ("\n  " if first else ",\n  ") + json_string(sj.key(kid)) + ": " + sj.raw(kid)
                    first = False
    for name in numeric:
        var s = _stats(data, data.index(name), 0, data.rows())
        stats += ("\n  " if first else ",\n  ") + json_string(name) + ": " + s.json()
        first = False
    stats += "\n}\n"

    # info.json: the source's members, with the totals and splits of the export
    var n_ep = len(pieces)
    var ex = String('{"repo": ') + json_string(repo_id if repo_id.byte_length() > 0 else repo_name(ds.root, ds.repo)) + ', "episodes": ['
    for i in range(n_ep):
        ex += (", " if i > 0 else "") + String(pieces[i].episode)
    ex += "]"
    if moments:
        ex += ', "ranges": ['
        for i in range(n_ep):
            ex += (", " if i > 0 else "") + "[" + String(pieces[i].episode) + ", " + _num(pieces[i].t0) + ", " + _num(pieces[i].t1) + "]"
        ex += "]"
    ex += ', "by": "' + EXPORTED_BY + '"}'
    var text = String("{")
    var keys = info.keys(root)
    for i in range(info.size(root)):
        var kid = info.child(root, i)
        var k = info.key(kid)
        var v = info.raw(kid)
        if k == "total_episodes":
            v = String(n_ep)
        elif k == "total_frames":
            v = String(data.rows())
        elif k == "splits":
            v = '{"train": "0:' + String(n_ep) + '"}'
        elif k == "exported_from":
            v = ex
        text += ("\n  " if i == 0 else ",\n  ") + json_string(k) + ": " + v
    var add = List[String]()
    if "total_episodes" not in keys:
        add.append('"total_episodes": ' + String(n_ep))
    if "total_frames" not in keys:
        add.append('"total_frames": ' + String(data.rows()))
    if "splits" not in keys:
        add.append('"splits": {"train": "0:' + String(n_ep) + '"}')
    if "data_files_size_in_mb" not in keys:
        add.append('"data_files_size_in_mb": 100')
    if "video_files_size_in_mb" not in keys:
        add.append('"video_files_size_in_mb": 500')
    if "exported_from" not in keys:
        add.append('"exported_from": ' + ex)
    for a in add:
        text += (",\n  " if text.byte_length() > 1 else "\n  ") + a
    text += "\n}\n"

    # write: video, data, episodes, tasks, stats, info
    var res = ExportResult(o)
    makedirs(o + "/meta/episodes/chunk-000", exist_ok=True)
    for i in range(len(vid_rel)):
        var dst = o + "/" + vid_rel[i]
        makedirs(_parent(dst), exist_ok=True)
        if _link_or_copy(vid_src[i], dst):
            res.videos_linked += 1
        else:
            res.videos_copied += 1
    var data_out = o + "/" + data_rel
    makedirs(_parent(data_out), exist_ok=True)
    res.frames = data.rows()
    _write_parquet_io(data_out, data, ParquetStyle.like_pyarrow())
    _write_parquet_io(o + "/meta/episodes/chunk-000/file-000.parquet", e, ParquetStyle.like_pyarrow(["tasks"]))
    _copy_file(tasks_src, o + "/meta/tasks.parquet")
    _write_text(o + "/meta/stats.json", stats)
    _write_text(o + "/meta/info.json", text)
    res.episodes = n_ep
    res.seconds = Float64(perf_counter_ns() - t_start) / 1e9
    return res^


def _f32(v: List[Float64]) -> List[Float32]:
    var out = List[Float32](capacity=len(v))
    for x in v:
        out.append(Float32(x))
    return out^
