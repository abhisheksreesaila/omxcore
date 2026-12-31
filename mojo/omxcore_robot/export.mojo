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
  file_index, from_timestamp, to_timestamp, then stats/<feature>/min, max, mean, std, count in info.json's feature order (lerobot's
  own layout, read by its edit and merge tools: dataset_tools.py, aggregate.py): every numeric feature (not video, image or string)
  computed from the episode's exported rows in float64, stored as list<double> (count list<int64>); every camera's copied exactly from
  the source episode's row of meta/episodes (list<list<list<double>>> of shape (C, 1, 1), count list<int64>) when the source has them.
  A moment (a range of an episode) takes its source episode's camera stats with count = its own rows (D-W229-8: lerobot samples decoded
  frames for these; the export decodes nothing), so lerobot's aggregate weighs it by its length.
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
folder (links resolved), or whose part after the last existing folder holds a `..`; an input file (info.json, stats.json, tasks.parquet,
the episodes files, each video file) that is missing or outside the dataset folder (the trust rule, trust.mojo: each is read
through the file that was checked); paths the export would write that are not its own (F-229 review): a video path (video_path with a
camera filled in, `.` and empty parts dropped) that is not an `.mp4` file or is under `meta/`, a data path that is not a `.parquet` file
or is under `meta/`, two cameras whose video paths are one output file made from different source files.

Writing never goes through a file that exists: everything is written into `<out>/.omx-export-tmp` (a new folder), every output path
must not exist there before it is written (two outputs at one path are refused), a Parquet or JSON file is written to a new temporary
name and renamed into place (its link count checked to be 1), a video is hard-linked from the very file the trust check opened
(`/proc/self/fd/N` on Linux), else copied the same way; at the end each top-level entry is renamed into `out`. Any error (disk full, a
file that cannot be read) removes what this export wrote, leaving `out` as it was (a folder it created is removed again).

Errors carry their code (errors.mojo `fail`, F-234): a refusal OMX_E_ARG, a file that could not be read or written OMX_E_IO, a
dataset file the trust rule refuses OMX_E_FORMAT; the C binding maps by that code, never by the words.
"""
from omxcore.fdio import fd_of
from std.os import listdir, makedirs, mkdir, rmdir, lstat
from std.os.path import isdir, isfile, exists, islink, realpath
from std.time import perf_counter_ns
from std.ffi import external_call
from std.math import sqrt
from omxcore.table import Table, SharedTable, INT, DECIMAL, TEXT, FLOAT, BOOL, VECTOR, TIMESTAMP, F32_COLUMN, take_rows
from omxcore.table import VEC_F64, VEC_I64, VEC_F64_C11
from omxcore.parquet import write_parquet, ParquetStyle
from omxcore.floatfmt import float_text
from omxcore.json import parse_json, JsonDoc, json_string, J_OBJ, J_STR
from .readers.lerobot import LeRobotDataset, video_relpath, check_relpath, episode_stats, lerobot_episode_frames
from omxcore.trust import close_quietly
from omxcore.fdio import write_all, errno_text
from omxcore.errors import fail, within, code_of, OMX_OK, OMX_E_ARG, OMX_E_IO, OMX_E_FORMAT, OMX_E_UNSUPPORTED

comptime COPY_CHUNK = 16 << 20       # bytes a copied video file is read and written at a time
comptime EXPORTED_BY = "omxcore.robot.export"
comptime STAGE = ".omx-export-tmp"         # the folder inside `out` everything is written into first
def _export_ctx(e: Error, default: Int32) -> Error:
    """`e` from below, with "export: " in front: its own code kept when it has one (F-229 re-review: a coded refusal was re-wrapped
    with the code twice), `default` when it has none."""
    if code_of(e) != OMX_OK:
        return within(e, "export: ")
    return fail(default, "export: " + String(e))


comptime E_IO = "export: "                 # message start of an I/O failure (its code: OMX_E_IO, through fail)
comptime E_FILE = "export: "               # message start of a trust refusal (its code: OMX_E_FORMAT, through fail)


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


def _exportable(ds: LeRobotDataset) raises:
    """F-241: export writes LeRobot v3 from a LeRobot dataset's own files (its video_path, data_path and per-episode stats). A
    dataset another reader filled is refused: an OWN_FRAMES reader has no video to keep (re-encoding is a writer ticket), and a
    VIDEO_REFS plugin's files are not laid out as LeRobot's (D-W241-6)."""
    if ds.own_frames():
        raise fail(OMX_E_UNSUPPORTED, "export: dataset `" + ds.repo + "` was read by reader `" + ds.reader + "`, which decodes its own " +
                   "frames: there is no video to keep, and export never re-encodes", hint="export a LeRobot dataset; writing the frames as " +
                   "new video is not built yet")
    if ds.reader != "lerobot" and ds.reader != "mcap":
        raise fail(OMX_E_UNSUPPORTED, "export: dataset `" + ds.repo + "` was read by reader `" + ds.reader + "`: export writes LeRobot " +
                   "v3 from a LeRobot or MCAP dataset only (yet)")


def _frames_for(ds: LeRobotDataset, episodes: List[Int]) raises -> SharedTable:
    for e in episodes:
        try:
            _ = ds.episode_row(e)
        except err:
            raise _export_ctx(err, OMX_E_ARG)
    if ds.reader != "lerobot":
        return ds.frames_table()
    try:
        return lerobot_episode_frames(ds, episodes)
    except err:
        raise _export_ctx(err, OMX_E_FORMAT)


def export(ds: LeRobotDataset, episodes: List[Int], dest: String, repo_id: String = "") raises -> ExportResult:
    """Writes `episodes` (whole, renumbered 0..n-1 in this order) as a LeRobot v3 dataset in folder `out` (module doc)."""
    _exportable(ds)
    if len(episodes) == 0:
        raise fail(OMX_E_ARG, "export: no episodes to export")
    var seen = Dict[Int, Int]()
    for e in episodes:
        if e in seen:
            raise fail(OMX_E_ARG, "export: episode " + String(e) + " is listed twice")
        seen[e] = 1
    var fr = _frames_for(ds, episodes)
    var rows = _rows_of(ds, fr, episodes)
    var pieces = List[_Piece]()
    for i in range(len(episodes)):
        pieces.append(_Piece(episodes[i], rows[i].copy(), 0, 0.0, -1.0, -1.0))
    return _export(ds, fr, pieces, dest, repo_id, False)


def export_moments(ds: LeRobotDataset, episodes: List[Int], t0: List[Float64], t1: List[Float64], dest: String,
                   repo_id: String = "") raises -> ExportResult:
    """Writes each (episodes[i], t0[i], t1[i]) as a new episode i: the rows with t0 <= timestamp < t1, re-based (module doc)."""
    _exportable(ds)
    var n = len(episodes)
    if n == 0:
        raise fail(OMX_E_ARG, "export: no ranges to export")
    if len(t0) != n or len(t1) != n:
        raise fail(OMX_E_ARG, "export: " + String(n) + " episodes, " + String(len(t0)) + " t0 and " + String(len(t1)) + " t1")
    var fschema = ds.frames_schema()
    if fschema.index("timestamp") < 0 or fschema.kind(fschema.index("timestamp")) != FLOAT:
        raise fail(OMX_E_ARG, "export: the dataset's frames have no FLOAT timestamp column: ranges cannot be cut")
    var fr = _frames_for(ds, episodes)
    var ts_c = fr.index("timestamp")
    var fi_c = fr.index("frame_index")
    var rows = _rows_of(ds, fr, episodes)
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
            if fr.is_null(ts_c, r):
                continue
            var t = fr.get_float(ts_c, r)
            if t >= a and t < b:
                keep.append(r)
        if len(keep) == 0:
            raise fail(OMX_E_ARG, what + " holds no frames (the episode's timestamps run from " + _span_text(fr, rows[i], ts_c) + ")")
        var first = keep[0]
        var sfi = fr.get(fi_c, first) if not fr.is_null(fi_c, first) else Int64(0)
        pieces.append(_Piece(episodes[i], keep^, sfi, fr.get_float(ts_c, first), a, b))
    return _export(ds, fr, pieces, dest, repo_id, True)


# ── the rows ──────────────────────────────────────────────────────────────────────────────────────────────────

def _rows_of(ds: LeRobotDataset, fr: SharedTable, episodes: List[Int]) raises -> List[List[Int]]:
    """Each listed episode's rows of `fr`, ordered by frame_index (stable); an episode the dataset does not have raises."""
    var ei_c = fr.index("episode_index")
    var fi_c = fr.index("frame_index")
    if ei_c < 0 or fr.kind(ei_c) != INT or fi_c < 0 or fr.kind(fi_c) != INT:
        raise fail(OMX_E_ARG, "export: the dataset's frames have no episode_index and frame_index (INT) columns")
    var slot = Dict[Int, Int]()                          # episode -> its slot in `got`
    var got = List[List[Int]]()
    for e in episodes:
        try:
            _ = ds.episode_row(e)                        # (raises: no such episode)
        except err:
            raise _export_ctx(err, OMX_E_ARG)
        if e not in slot:
            slot[e] = len(got)
            got.append(List[Int]())
    var cv = fr.col_view(ei_c)
    for r in range(fr.rows()):
        if fr.is_null(ei_c, r):
            continue
        var k = slot.get(Int(cv.get(r)), -1)
        if k >= 0:
            got[k].append(r)
    for k in range(len(got)):
        _sort_by_frame(got[k], fr, fi_c)
    var out = List[List[Int]]()
    for e in episodes:
        var k = slot[e]
        if len(got[k]) == 0:
            raise fail(OMX_E_ARG, "export: episode " + String(e) + " has no rows in the dataset's data files")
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


def _span_text(fr: SharedTable, rows: List[Int], ts_c: Int) -> String:
    var lo = Float64.MAX
    var hi = -Float64.MAX
    for r in rows:
        if not fr.is_null(ts_c, r):
            lo = min(lo, fr.get_float(ts_c, r))
            hi = max(hi, fr.get_float(ts_c, r))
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
        var slash = probe.rfind("/").or_else(-1)
        var part = String(probe[byte=slash + 1:]) if slash >= 0 else probe
        if part == "..":
            raise fail(OMX_E_ARG, "export: `" + o + "` has a `..` part below a folder that does not exist: refused")
        var longer = "/" + part + tail
        tail = longer^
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
    if ds.source_file.byte_length() > 0:
        if full == ds.source_file or full.startswith(ds.source_file + "/") or full == "/":
            raise fail(OMX_E_ARG, "export: `" + o + "` is inside the dataset `" + ds.repo + "` (`" + ds.source_file + "`): write the export somewhere else")
    elif full == root or (root != "/" and full.startswith(root + "/")) or root == "/":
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
        var cut = rest.find("--").or_else(-1)
        if cut > 0:
            return String(rest[byte=:cut]) + "/" + String(rest[byte=cut + 2:])
    return folder


def _lexists(path: String) -> Bool:
    return exists(path) or islink(path)


def _fresh(path: String) raises:
    """Raises when anything (a file, a link, a folder) is at `path`: the export only ever creates files, never writes into one."""
    if _lexists(path):
        raise fail(OMX_E_ARG, "export: two outputs at `" + path + "` (or something already there): refused, nothing is written through an existing file")
def _unlink(path: String):
    var p = path
    _ = external_call["unlink", Int32](p.as_c_string_span().ptr())


def _rename(src: String, dst: String) raises:
    var a = src
    var b = dst
    if external_call["rename", Int32](a.as_c_string_span().ptr(), b.as_c_string_span().ptr()) != 0:
        raise fail(OMX_E_IO, E_IO + "could not move `" + src + "` to `" + dst + "`")
def _check_new_file(path: String) raises:
    """Raises unless `path` is a regular file (not a link) with one link: what the export just created."""
    var st = lstat(path)
    if (Int(st.st_mode) & 0o170000) != 0o100000 or Int(st.st_nlink) != 1:
        raise fail(OMX_E_IO, E_IO + "`" + path + "` is not the new file the export wrote (a link, or a link count of " + String(Int(st.st_nlink)) + "): refused")
def _open_input(ds: LeRobotDataset, path: String) raises -> FileHandle:
    """A dataset file opened for reading under the trust rule (checked, opened, checked again by its /proc/self/fd path)."""
    try:
        ds.check_inside(path)
    except e:
        raise fail(OMX_E_FORMAT, E_FILE + String(e))
    if not isfile(path):
        raise fail(OMX_E_IO, E_IO + "the input file `" + path + "` is missing")
    try:
        return ds.trust.open(path)
    except e:
        raise fail(OMX_E_IO, E_IO + String(e))
def _check_input(ds: LeRobotDataset, path: String) raises:
    """`_open_input` without keeping the file: the input exists and the trust rule allows it."""
    var f = _open_input(ds, path)
    close_quietly(f^)


def _read_input(ds: LeRobotDataset, path: String) raises -> String:
    """A dataset text file (info.json, stats.json), read through the file the trust check opened."""
    var f = _open_input(ds, path)
    var rp = ds.trust.read_path(f, path)
    try:
        var g = open(rp, "r")
        var t = g.read()
        g^.close()
        close_quietly(f^)
        return t^
    except e:
        close_quietly(f^)
        raise fail(OMX_E_IO, E_IO + "reading `" + path + "`: " + String(e))
def _link_or_copy(ds: LeRobotDataset, src: String, dst: String) raises -> Bool:
    """`dst` (which must not exist) as a hard link to the very file the trust check opened for `src` (Linux: linkat of its
    /proc/self/fd path; elsewhere its real path), else a copy of that file. True when linked."""
    _fresh(dst)
    var f = _open_input(ds, src)
    var rp = ds.trust.read_path(f, src)
    var d = dst
    var rc: Int32
    if rp.startswith("/proc/self/fd/"):
        rc = external_call["linkat", Int32](Int32(-100), rp.as_c_string_span().ptr(), Int32(-100), d.as_c_string_span().ptr(), Int32(0x400))
    else:
        var real = realpath(src)                         # (no /proc: the real path the check resolved)
        rc = external_call["link", Int32](real.as_c_string_span().ptr(), d.as_c_string_span().ptr())
    if rc == 0:
        close_quietly(f^)
        return True
    try:
        _copy_new(rp, src, dst)
    except e:
        close_quietly(f^)
        raise e^
    close_quietly(f^)
    return False


def _copy_new(src: String, name: String, dst: String) raises:
    """Copies `src` (read path) to the new file `dst` through a new temporary name; `name` is the source as messages name it."""
    _fresh(dst)
    var tmp = dst + ".omx-part"
    _fresh(tmp)
    try:
        var fin = open(src, "r")
        var fout = open(tmp, "w")
        while True:
            var b = fin.read_bytes(COPY_CHUNK)
            if len(b) == 0:
                break
            var err = write_all(fd_of(fout), Int(b.unsafe_ptr()), len(b))     # F-231e: write_bytes aborted on a full disk
            _ = b^                                       # (kept alive past the call: it takes only the address)
            if err != 0:
                fin^.close()
                fout^.close()
                raise Error(errno_text(err))
        fin^.close()
        fout^.close()
        _check_new_file(tmp)
    except e:
        _unlink(tmp)
        raise fail(OMX_E_IO, E_IO + "copying `" + name + "` to `" + dst + "`: " + String(e))
    try:
        _rename(tmp, dst)
    except e:
        _unlink(tmp)
        raise e^


def _parent(path: String) -> String:
    var slash = path.rfind("/").or_else(-1)
    return String(path[byte=:slash]) if slash > 0 else String(".")


def _write_new_text(path: String, text: String) raises:
    """`text` as the new file `path`, written under a new temporary name and renamed into place."""
    _fresh(path)
    var tmp = path + ".omx-part"
    _fresh(tmp)
    try:
        var f = open(tmp, "w")
        var err = write_all(fd_of(f), Int(text.unsafe_ptr()), text.byte_length())   # F-231e: f.write cut it silently
        f^.close()
        if err != 0:
            raise Error(errno_text(err))
        _check_new_file(tmp)
    except e:
        _unlink(tmp)
        raise fail(OMX_E_IO, E_IO + "writing `" + path + "`: " + String(e))
    try:
        _rename(tmp, path)
    except e:
        _unlink(tmp)
        raise e^


def _write_new_parquet(path: String, t: Table, style: ParquetStyle, extra: List[String] = List[String]()) raises:
    """`t` as the new Parquet file `path` (write_parquet writes a new temporary name and renames it into place)."""
    _fresh(path)
    try:
        write_parquet(path, t, style=style, extra=extra)
    except e:
        var m = String(e)                                # (F-231f: the writer's message names the file already: once, not twice)
        raise fail(OMX_E_IO, E_IO + (m if ("`" + path + "`") in m else "writing `" + path + "`: " + m))
    _check_new_file(path)


def _norm_rel(rel: String) -> String:
    """A relative path with its empty and `.` parts dropped (`videos//a/./b.mp4` -> `videos/a/b.mp4`): the file it names, as one text."""
    var out = String()
    for part in rel.split("/"):
        if part.byte_length() == 0 or part == ".":
            continue
        out += ("/" if out.byte_length() > 0 else "") + String(part)
    return out^


def _own_path(rel: String, ext: String, what: String) raises -> String:
    """`rel` normalised, refused unless it names a `ext` file outside `meta/` (the export's own metadata files live there)."""
    var n = _norm_rel(rel)
    if not n.endswith(ext) or n.byte_length() <= ext.byte_length() or n.endswith("/" + ext):
        raise fail(OMX_E_ARG, "export: " + what + " `" + rel + "`, which is not a " + ext + " file: refused (it would write over another output)")
    if n == "meta" or n.startswith("meta/"):
        raise fail(OMX_E_ARG, "export: " + what + " `" + rel + "`, which is under meta/ (the export's own metadata): refused")
    return n^


def _remove_tree(path: String):
    """Removes `path` and what is below it, never following a link (a link is removed, not what it names). Errors are ignored."""
    try:
        var st = lstat(path)
        if (Int(st.st_mode) & 0o170000) == 0o040000:
            for name in listdir(path):
                _remove_tree(path + "/" + name)
            rmdir(path)
        else:
            _unlink(path)
    except:
        pass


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
        return Float64(from_bits=UInt64(col.get(r)))
    if col.kind == DECIMAL:
        var p = 1.0
        for _ in range(col.scale):
            p *= 10.0
        return Float64(col.get(r)) / p
    return Float64(col.get(r))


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

def _export(ds: LeRobotDataset, fr: SharedTable, pieces: List[_Piece], dest: String, repo_id: String, moments: Bool) raises -> ExportResult:
    var t_start = perf_counter_ns()
    var o = check_out_folder(ds, dest)
    var info_path = ds.root + "/meta/info.json"
    var info = parse_json(_read_input(ds, info_path)) if ds.reader == "lerobot" else parse_json(ds.info_json)
    var root = info.root()
    var data_tpl = String("data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet")
    var dp = info.get(root, "data_path")
    if dp >= 0 and info.kind(dp) == J_STR:
        data_tpl = info.string(dp)
    var data_rel = String()
    try:
        data_rel = video_relpath(data_tpl, "", 0, 0)
        check_relpath(data_rel, "data_path")
    except e:
        raise _export_ctx(e, OMX_E_ARG)
    data_rel = _own_path(data_rel, ".parquet", "data_path `" + data_tpl + "` makes")

    # the source data columns: the frames table's, before the reader's <camera>.file / <camera>.ts
    var ncols = fr.columns() - 2 * len(ds.cameras)
    var src_cols = List[Int]()
    for c in range(ncols):
        src_cols.append(c)

    # every video file, checked before anything is written
    var ep = ds.episodes_meta()
    var vid_src = List[String]()                         # (source path, output path), each output file once
    var vid_rel = List[String]()
    var vid_real = List[String]()                        # the source file, links resolved
    var vid_cam = List[String]()
    var seen_rel = Dict[String, Int]()
    for p in pieces:
        var r = ds.episode_row(p.episode)
        for cam in ds.cameras:
            var cc = ep.column("videos/" + cam + "/chunk_index")
            var fc = ep.column("videos/" + cam + "/file_index")
            if ep.is_null(cc, r) or ep.is_null(fc, r):
                raise fail(OMX_E_ARG, "export: episode " + String(p.episode) + " names no video file for `" + cam + "`")
            var rel = String()
            try:
                rel = video_relpath(ds.video_path, cam, Int(ep.get(cc, r)), Int(ep.get(fc, r)))
            except e:
                raise _export_ctx(e, OMX_E_ARG)
            var src = ds.root + "/" + rel
            var out_rel = _own_path(rel, ".mp4", "video_path `" + ds.video_path + "` with camera `" + cam + "` makes")
            _check_input(ds, src)
            var real = realpath(src)
            var k = seen_rel.get(out_rel, -1)
            if k >= 0:
                if vid_real[k] != real:
                    raise fail(OMX_E_ARG, "export: cameras `" + vid_cam[k] + "` and `" + cam + "` both make the output `" + out_rel +
                                "` from different source files (`" + vid_src[k] + "`, `" + src + "`): refused")
                continue
            if out_rel == data_rel:
                raise fail(OMX_E_ARG, "export: the video path `" + out_rel + "` is also the data path: refused")
            seen_rel[out_rel] = len(vid_rel)
            vid_src.append(src)
            vid_rel.append(out_rel)
            vid_real.append(real)
            vid_cam.append(cam)
    var tasks_src = ds.root + "/meta/tasks.parquet"
    if ds.reader == "lerobot":
        _check_input(ds, tasks_src)

    # the data rows, renumbered
    var all_rows = List[Int]()
    var starts = List[Int]()
    for p in pieces:
        starts.append(len(all_rows))
        all_rows.extend(p.rows.copy())
    starts.append(len(all_rows))
    var data = take_rows(fr, all_rows, src_cols)
    if ds.reader != "lerobot":
        for c in range(data.columns()):
            var cname = data.name(c)
            if cname != "episode_index" and cname != "index" and data.cols[c].nulls > 0:
                raise fail(OMX_E_ARG, "export: column `" + cname + "` holds " + String(data.cols[c].nulls) +
                           " NULL value" + ("s" if data.cols[c].nulls != 1 else "") +
                           ": LeRobot v3 Parquet feature columns cannot contain NULLs",
                           "open the dataset with options={\"drop_incomplete\": True} or options={\"direction\": \"nearest\"}")
            if data.cols[c].kind == TIMESTAMP:
                data.cols[c].kind = INT
                data.cols[c].scale = 0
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

    # the per-episode stats, in info.json's feature order: numeric features (not video / image / string, a data column) from the
    # rows, cameras from the source's episodes files (exact) when it has them
    var cam_names = List[String]()
    for cam in ds.cameras:
        for st in _stat_names():
            cam_names.append("stats/" + cam + "/" + st)
    var cam_t = Table.empty()
    if ds.reader == "lerobot" and len(ds.cameras) > 0:
        try:
            cam_t = episode_stats(ds, cam_names)
        except e:
            if code_of(e) != OMX_OK:
                raise within(e, "export: the source's per-episode camera stats: ")
            raise fail(OMX_E_IO, "export: the source's per-episode camera stats: " + String(e))
    var cam_row = Dict[Int, Int]()                       # source episode -> its row of cam_t
    if cam_t.columns() > 0:
        var c_e = cam_t.index("episode_index")
        for r in range(cam_t.rows()):
            if not cam_t.is_null(c_e, r):
                cam_row[Int(cam_t.get(c_e, r))] = r
        for p in pieces:
            if p.episode not in cam_row:
                cam_t = Table.empty()                    # (an episode without them: no camera stats at all, as a source without them)
                break
    var numeric = List[String]()
    var stat_feats = List[String]()                      # every feature with stats columns, in order ...
    var stat_cam = List[Bool]()                          # ... and whether it is a camera's
    var feats = info.get(root, "features")
    if feats >= 0 and info.kind(feats) == J_OBJ:
        for i in range(info.size(feats)):
            var ft = info.child(feats, i)
            var dt = info.get(ft, "dtype")
            var dtype = info.string(dt) if dt >= 0 and info.kind(dt) == J_STR else String()
            var name = info.key(ft)
            if dtype == "video" and cam_t.columns() > 0 and cam_t.index("stats/" + name + "/mean") >= 0:
                stat_feats.append(name)
                stat_cam.append(True)
                continue
            if dtype == "video" or dtype == "image" or dtype == "string":
                continue
            var c = data.index(name)
            if c < 0:
                continue
            var k = data.kind(c)
            if k == INT or k == FLOAT or k == VECTOR or k == BOOL or k == DECIMAL:
                numeric.append(name)
                stat_feats.append(name)
                stat_cam.append(False)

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
    for f in range(len(stat_feats)):
        var name = stat_feats[f]
        var d: Int
        var vs = VEC_F64
        if stat_cam[f]:
            d = cam_t.dim(cam_t.column("stats/" + name + "/mean"))
            vs = VEC_F64_C11
            for st in _stat_names():
                var sc = cam_t.column("stats/" + name + "/" + st)
                if cam_t.dim(sc) != (1 if st == "count" else d):
                    raise fail(OMX_E_FORMAT, "export: the source's per-episode stats `stats/" + name + "/" + st + "` hold " + String(cam_t.dim(sc)) +
                                " values, `mean` " + String(d) + ": refused")
        else:
            var c = data.index(name)
            d = data.dim(c) if data.kind(c) == VECTOR else 1
        stat_cols.append(e.add_vector_column("stats/" + name + "/min", d, vs))
        _ = e.add_vector_column("stats/" + name + "/max", d, vs)
        _ = e.add_vector_column("stats/" + name + "/mean", d, vs)
        _ = e.add_vector_column("stats/" + name + "/std", d, vs)
        _ = e.add_vector_column("stats/" + name + "/count", 1, VEC_I64)
    var task_c = ep.index("task")
    var task_by_ep = Dict[Int, String]()
    if not ds.episode_tasks_ready():
        var ti_t = ds.tasks.index("task_index")
        var tx_t = ds.tasks.index("task")
        var tmap = Dict[Int, String]()
        if ti_t >= 0 and tx_t >= 0:
            for r_t in range(ds.tasks.rows()):
                if not ds.tasks.is_null(ti_t, r_t) and not ds.tasks.is_null(tx_t, r_t):
                    tmap[Int(ds.tasks.get(ti_t, r_t))] = ds.tasks.text_of(tx_t, Int(ds.tasks.get(tx_t, r_t)))
        var fe_c = fr.index("episode_index")
        var ft_c = fr.index("task_index")
        var min_ti = Dict[Int, Int64]()
        if fe_c >= 0 and ft_c >= 0 and fr.kind(ft_c) == INT:
            for r_f in range(fr.rows()):
                if not fr.is_null(fe_c, r_f) and not fr.is_null(ft_c, r_f):
                    var e_id = Int(fr.get(fe_c, r_f))
                    var ti_v = fr.get(ft_c, r_f)
                    if e_id not in min_ti or ti_v < min_ti[e_id]:
                        min_ti[e_id] = ti_v
            for p in pieces:
                if p.episode in min_ti and Int(min_ti[p.episode]) in tmap:
                    task_by_ep[p.episode] = tmap[Int(min_ti[p.episode])]
    for i in range(len(pieces)):
        var p = pieces[i].copy()
        var r = ds.episode_row(p.episode)
        var n = starts[i + 1] - starts[i]
        e.append(c_ei, Int64(i))
        if task_c >= 0 and not ep.is_null(task_c, r):
            e.append_text(c_task, ep.text_of(task_c, Int(ep.get(task_c, r))))
        elif p.episode in task_by_ep:
            e.append_text(c_task, task_by_ep[p.episode])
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
        for k in range(len(stat_feats)):
            var base = stat_cols[k]
            if stat_cam[k]:                              # the source episode's, exactly (a moment: count = its own rows)
                var sr = cam_row[p.episode]
                for q in range(4):
                    e.append_vector64(base + q, _row64(cam_t, cam_t.column("stats/" + stat_feats[k] + "/" + _stat_names()[q]), sr))
                var cnt = _row64(cam_t, cam_t.column("stats/" + stat_feats[k] + "/count"), sr)
                e.append_vector64(base + 4, [Float64(n)] if moments else cnt^)
                continue
            var s = _stats(data, data.index(stat_feats[k]), starts[i], starts[i + 1])
            e.append_vector64(base, s.mn)
            e.append_vector64(base + 1, s.mx)
            e.append_vector64(base + 2, s.mean)
            e.append_vector64(base + 3, s.std)
            e.append_vector64(base + 4, [Float64(s.count)])

    # stats.json: the cameras' from the source, the numeric features' from all the rows
    var stats = String("{")
    var first = True
    var src_stats = ds.root + "/meta/stats.json"
    if ds.reader == "lerobot" and _lexists(src_stats):   # (read through the trust rule: a link outside the dataset is refused)
        var sj = parse_json(_read_input(ds, src_stats))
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

    # write, into a new staging folder inside `out`: video, data, episodes, tasks, stats, info; then move it all into `out`
    var res = ExportResult(o)
    var made = List[String]()                            # the folders this export created for `out` itself (removed on an error)
    var up = o
    while not _lexists(up):
        made.append(up)
        up = _parent(up)
        if up == "." or up == "/":
            break
    try:
        makedirs(o, exist_ok=True)
    except err:
        _undo_out(made)
        raise fail(OMX_E_IO, E_IO + "making `" + o + "`: " + String(err))
    var stage = o + "/" + STAGE
    try:
        mkdir(stage)
    except err:
        _undo_out(made)
        raise fail(OMX_E_IO, E_IO + "making `" + stage + "`: " + String(err))
    try:
        makedirs(stage + "/meta/episodes/chunk-000", exist_ok=True)
        for i in range(len(vid_rel)):
            var dst = stage + "/" + vid_rel[i]
            makedirs(_parent(dst), exist_ok=True)
            if _link_or_copy(ds, vid_src[i], dst):
                res.videos_linked += 1
            else:
                res.videos_copied += 1
        var data_out = stage + "/" + data_rel
        makedirs(_parent(data_out), exist_ok=True)
        res.frames = data.rows()
        _write_new_parquet(data_out, data, ParquetStyle.like_pyarrow())
        _write_new_parquet(stage + "/meta/episodes/chunk-000/file-000.parquet", e, ParquetStyle.like_pyarrow(["tasks"]))
        if ds.reader == "lerobot":
            var tf = _open_input(ds, tasks_src)
            try:
                _copy_new(ds.trust.read_path(tf, tasks_src), tasks_src, stage + "/meta/tasks.parquet")
            except err:
                close_quietly(tf^)
                raise err^
            close_quietly(tf^)
        else:
            var tk_out = Table()
            var tk_i = tk_out.add_column("task_index", INT)
            var tk_s = tk_out.add_column("__index_level_0__", TEXT)
            var src_ti = ds.tasks.column("task_index")
            var src_ts = ds.tasks.column("task")
            for tr in range(ds.tasks.rows()):
                if ds.tasks.is_null(src_ti, tr):
                    tk_out.append_null(tk_i)
                else:
                    tk_out.append(tk_i, ds.tasks.get(src_ti, tr))
                if ds.tasks.is_null(src_ts, tr):
                    tk_out.append_null(tk_s)
                else:
                    tk_out.append_text(tk_s, ds.tasks.text_of(src_ts, Int(ds.tasks.get(src_ts, tr))))
            var pmeta = List[String]()
            pmeta.append("pandas")
            pmeta.append('{"index_columns": ["__index_level_0__"], "column_indexes": [{"name": null, "field_name": null, "pandas_type": "unicode", "numpy_type": "object", "metadata": {"encoding": "UTF-8"}}], "columns": [{"name": "task_index", "field_name": "task_index", "pandas_type": "int64", "numpy_type": "int64", "metadata": null}, {"name": null, "field_name": "__index_level_0__", "pandas_type": "unicode", "numpy_type": "object", "metadata": null}], "creator": {"library": "pyarrow", "version": "20.0.0"}, "pandas_version": "2.2.3"}')
            _write_new_parquet(stage + "/meta/tasks.parquet", tk_out, ParquetStyle.like_pyarrow(), extra=pmeta)
        _write_new_text(stage + "/meta/stats.json", stats)
        _write_new_text(stage + "/meta/info.json", text)
        _move_in(stage, o)
    except err:
        _remove_tree(stage)
        _undo_out(made)
        if code_of(err) == OMX_E_IO and stage in String(err):         # F-231e: name the path in `out` it was for, not the staging folder
            raise Error(String(err).replace(stage, o))
        if code_of(err) != OMX_OK:                                    # a refusal or a coded failure: as it was raised
            raise err^
        raise fail(OMX_E_IO, "export: " + String(err))                            # (makedirs and the like: a file system error)
    res.episodes = n_ep
    res.seconds = Float64(perf_counter_ns() - t_start) / 1e9
    return res^


def _stat_names() -> List[String]:
    return ["min", "max", "mean", "std", "count"]


def _row64(t: Table, c: Int, r: Int) -> List[Float64]:
    """Row r of a VECTOR column read exactly (`vecs64`)."""
    var d = t.cols[c].dim
    var out = List[Float64](capacity=d)
    for k in range(d):
        out.append(t.cols[c].vecs64[r * d + k])
    return out^


def _undo_out(made: List[String]):
    """Removes the folders this export created for `out` (deepest first; each only if empty)."""
    for p in made:
        try:
            rmdir(p)
        except:
            pass


def _move_in(stage: String, o: String) raises:
    """Renames each top-level entry of `stage` into `o` (which must not hold it), then removes `stage`. On an error the entries already
    moved go back, so `o` holds nothing of this export."""
    var names = listdir(stage)
    var moved = List[String]()
    try:
        for name in names:
            _fresh(o + "/" + name)
            _rename(stage + "/" + name, o + "/" + name)
            moved.append(name)
    except err:
        for name in moved:
            try:
                _rename(o + "/" + name, stage + "/" + name)
            except:
                pass
        raise err^
    rmdir(stage)
