"""The dataset reader contract in the engine (F-241, docs/design/robot-api.md 4.5, D-W09): a reader plugin's tables into a `Dataset`.

    var ds = open_with_plugin(entry, path, options_json)   # probe / open / info / table x 3 / close (or keep, OWN_FRAMES)
    check_tables(ds, "aloha_hdf5")                          # what every reader must hand over (the built-in LeRobot one too)
    var score = probe(entry, path)                          # 0 .. 100, a plugin answering outside that is skipped

What a reader hands over (`omx_reader`, include/omxcore_robot.h): an info JSON object (`fps` > 0 required; `repo`, `robot`, `cameras`,
`license`, `source_format` and anything else kept verbatim as `Dataset.info_json`) and the tables "episodes", "frames" and "tasks" as
Arrow C streams, imported by `arrowc.import_stream` (a malformed stream or a failing callback is the plugin's fault: OMX_E_PLUGIN; a
column type the engine does not hold OMX_E_UNSUPPORTED). `check_tables` then requires, naming the reader, table and column on a miss
(OMX_E_FORMAT):
  episodes  episode_index INT (unique, not NULL), length INT; task TEXT optional (else the frames' lowest task_index's task, the
            LeRobot rule); the engine adds `seconds` (length / fps) and `robot` when the reader does not;
  frames    episode_index INT, frame_index INT, timestamp FLOAT, index INT, task_index INT; with OMX_CAP_VIDEO_REFS, per camera
            `<camera>.file` TEXT and `<camera>.ts` FLOAT;
  tasks     task_index INT, task TEXT.
and `check_consistency` the tables against each other (F-241b; OMX_E_FORMAT naming the reader): every frame's episode_index listed
in `episodes`; each episode's `length` present, 0 or more, and equal to its frames' count; its `seconds` present, finite and 0 or
more (F-241c: a reader's own column FLOAT); every `timestamp` present and finite;
a frame with a `<camera>.file` has a present, finite `<camera>.ts`.

Video: a VIDEO_REFS reader's `<camera>.file` paths become the Dataset's video refs (one file per episode and camera; the span from
`<camera>.ts - timestamp` of the episode's first frame, for length / fps seconds), decoded by the engine's decoders like LeRobot's.
Every path a reader reports must be relative without a `..` part, a backslash or a NUL, or absolute; either way, links resolved, it
must be inside the dataset folder (`FileTrust`, trust.mojo, the LeRobot rule): anything else is refused at open (OMX_E_FORMAT).
An OWN_FRAMES reader keeps its source open in the Dataset, whose frames calls ask its `decode` (robot/dataset.mojo) with the
caller's times as given (not clamped into the episode: the reader picks a frame for any time, as aloha_hdf5 clamps). A reader with
neither cap and cameras in its info is refused.

Every call into a plugin goes between plugin_call_begin / end (one thread at a time unless OMX_CAP_THREAD_SAFE, F-238), the stream's
callbacks too (they are the plugin's code). The source is closed on every failure after open.
"""
from omxcore.addr import ptr_at
from std.ffi import external_call
from std.memory import Pointer
from std.os.path import isdir, isfile
from omxcore.table import Table, SharedTable, ColumnKind, INT, TEXT, FLOAT, VECTOR, BOOL, DATE, TIMESTAMP
from omxcore.arrowc import import_stream, IMPORT_MALFORMED, IMPORT_PRODUCER, IMPORT_UNSUPPORTED, STREAM_BYTES
from ..dataset import Dataset
from omxcore.trust import FileTrust
from omxcore.json import parse_json, JsonDoc, J_STR, J_NUM, J_OBJ, J_ARR, J_NULL
from omxcore.plugins import (ReaderEntry, reader_entries, plugin_call_begin, plugin_call_end, plugin_check, plugin_message, utf8_clean,
                       CAP_OWN_FRAMES, CAP_VIDEO_REFS, CAP_THREAD_SAFE, KIND_READER, plugin_builtin)
from omxcore.errors import fail, within, code_of, OMX_E_ARG, OMX_E_IO, OMX_E_FORMAT, OMX_E_UNSUPPORTED, OMX_E_PLUGIN
from .mcap import probe_mcap

comptime MAX_INFO_BYTES = 1 << 20      # a reader's info JSON
comptime TABLES = 3

comptime _FnProbe = def(Int, Int) thin abi("C") -> Int32
comptime _FnOpen = def(Int, Int, Int, Int) thin abi("C") -> Int32
comptime _FnInfo = def(Int, Int, Int) thin abi("C") -> Int32
comptime _FnTable = def(Int, Int, Int, Int) thin abi("C") -> Int32
comptime _FnClose = def(Int, Int) thin abi("C") -> Int32      # void in C: never read


def _word(a: Int) -> Int:
    return Int(ptr_at[Pointer[Int64, MutUntrackedOrigin]](a)[])


def _fn[FT: TrivialRegisterPassable](addr: Int) -> FT:
    var a = addr
    return Pointer(to=a).unsafe_bitcast[FT]()[]   # lifetime: ok (read here, at once)


def _c(s: String) -> List[UInt8]:
    var out = List[UInt8](capacity=s.byte_length() + 1)
    for b in s.as_bytes():
        out.append(b)
    out.append(0)
    return out^


def _self(addr: Int) -> Int:
    return _word(addr + 40)


def probe(e: ReaderEntry, path: String) raises -> Int:
    """The plugin's probe(path): 0 .. 100, or -1 for an answer outside that (the plugin is then skipped by "auto")."""
    var p = _c(path)
    var token = plugin_call_begin(e.addr)
    var score = _fn[_FnProbe](_word(e.addr + 56))(_self(e.addr), Int(p.unsafe_ptr()))
    plugin_call_end(token)
    _ = len(p)
    if score < 0 or score > 100:
        return -1
    return Int(score)


def _close(addr: Int, source: Int):
    var token = 0
    try:
        token = plugin_call_begin(addr)
    except:
        token = 0
    _ = _fn[_FnClose](_word(addr + 104))(_self(addr), source)
    plugin_call_end(token)


def _import_code(why: Int) -> Int32:
    if why == IMPORT_UNSUPPORTED:
        return OMX_E_UNSUPPORTED
    if why == IMPORT_MALFORMED or why == IMPORT_PRODUCER:
        return OMX_E_PLUGIN
    return OMX_E_PLUGIN


def _table(e: ReaderEntry, source: Int, name: String) raises -> Table:
    """The reader's table `name` through its Arrow C stream (the plugin's lock held while its stream's callbacks run)."""
    var who = "reader `" + e.name + "`: table `" + name + "`"
    var st = external_call["calloc", Int](1, STREAM_BYTES)
    if st == 0:
        raise fail(OMX_E_PLUGIN, who + ": out of memory")
    var nm = _c(name)
    var token = plugin_call_begin(e.addr)
    var why = 0
    try:
        var rc = _fn[_FnTable](_word(e.addr + 80))(_self(e.addr), source, Int(nm.unsafe_ptr()), st)
        if rc != 0:
            plugin_check(e.addr, rc, who)
        var t = import_stream(st, why)
        plugin_call_end(token)
        external_call["free", NoneType](st)
        _ = len(nm)
        return t^
    except err:
        plugin_call_end(token)
        external_call["free", NoneType](st)
        if code_of(err) != 0:
            raise err^
        raise fail(_import_code(why), who + ": " + String(err))


def _info(e: ReaderEntry, source: Int) raises -> String:
    var out = Int(0)
    var token = plugin_call_begin(e.addr)
    try:
        var rc = _fn[_FnInfo](_word(e.addr + 72))(_self(e.addr), source, Int(Pointer(to=out)))
        plugin_check(e.addr, rc, "reader `" + e.name + "`: info")
        plugin_call_end(token)
    except err:
        plugin_call_end(token)
        raise err^
    if out == 0:
        raise fail(OMX_E_PLUGIN, "reader `" + e.name + "`: info gave a NULL JSON")
    var n = external_call["strnlen", Int](out, MAX_INFO_BYTES + 1)
    if n > MAX_INFO_BYTES:
        raise fail(OMX_E_PLUGIN, "reader `" + e.name + "`: its info JSON is longer than " + String(MAX_INFO_BYTES) + " bytes")
    var b = List[UInt8](capacity=n)
    for i in range(n):
        b.append(ptr_at[Pointer[UInt8, MutUntrackedOrigin]](out + i)[])
    var text = String(unsafe_from_utf8=Span(b))
    if utf8_clean(text) != text:
        raise fail(OMX_E_PLUGIN, "reader `" + e.name + "`: its info JSON is not UTF-8")
    return text^


# ---- the checks every reader's tables meet ------------------------------------------------------------------------

def _kind_name(k: ColumnKind) -> String:
    if k == INT:
        return "INT"
    if k == TEXT:
        return "TEXT"
    if k == FLOAT:
        return "FLOAT"
    if k == VECTOR:
        return "VECTOR"
    if k == BOOL:
        return "BOOL"
    if k == DATE:
        return "DATE"
    if k == TIMESTAMP:
        return "TIMESTAMP"
    return "DECIMAL"


def _need_at(c: Int, have: String, reader: String, table: String, column: String, want: String, why: String) raises -> Int:
    """Column `column` found at c (-1: missing) of kind `have`: its index, or OMX_E_FORMAT naming the reader, table and column."""
    if c < 0:
        raise fail(OMX_E_FORMAT, "reader `" + reader + "`: table `" + table + "` has no column `" + column + "` (" + want + ": " + why + ")")
    if have != want:
        raise fail(OMX_E_FORMAT, "reader `" + reader + "`: table `" + table + "`, column `" + column + "` is " + have + ", not " + want +
                   " (" + why + ")")
    return c


def _need(t: SharedTable, reader: String, table: String, column: String, want: String, why: String) raises -> Int:
    var c = t.index(column)
    return _need_at(c, _kind_name(t.kind(c)) if c >= 0 else String(), reader, table, column, want, why)


def check_episodes(ep: Table, reader: String) raises:
    var c = ep.index("episode_index")
    _ = _need_at(c, _kind_name(ep.kind(c)) if c >= 0 else String(), reader, "episodes", "episode_index", "INT", "one row an episode")
    c = ep.index("length")
    _ = _need_at(c, _kind_name(ep.kind(c)) if c >= 0 else String(), reader, "episodes", "length", "INT", "the episode's frames")
    c = ep.index("task")
    if c >= 0:
        _ = _need_at(c, _kind_name(ep.kind(c)), reader, "episodes", "task", "TEXT", "the episode's task")
    c = ep.index("seconds")
    if c >= 0:
        _ = _need_at(c, _kind_name(ep.kind(c)), reader, "episodes", "seconds", "FLOAT", "the episode's duration")


def check_frames_tasks(fr: SharedTable, tk: SharedTable, reader: String) raises:
    _ = _need(fr, reader, "frames", "episode_index", "INT", "the frame's episode")
    _ = _need(fr, reader, "frames", "frame_index", "INT", "the frame's number in its episode")
    _ = _need(fr, reader, "frames", "timestamp", "FLOAT", "seconds from the episode's start")
    _ = _need(fr, reader, "frames", "index", "INT", "the frame's row in the dataset")
    _ = _need(fr, reader, "frames", "task_index", "INT", "the frame's task")
    _ = _need(tk, reader, "tasks", "task_index", "INT", "the task's number")
    _ = _need(tk, reader, "tasks", "task", "TEXT", "the task's text")


def check_tables(ds: Dataset, reader: String) raises:
    """What every reader's tables must hold (the module's docstring); the built-in LeRobot reader's too."""
    var ep = ds.episodes
    _ = _need(ep, reader, "episodes", "episode_index", "INT", "one row an episode")
    _ = _need(ep, reader, "episodes", "length", "INT", "the episode's frames")
    var tc = ep.index("task")
    if tc >= 0:
        _ = _need(ep, reader, "episodes", "task", "TEXT", "the episode's task")
    check_frames_tasks(ds.frames, ds.tasks, reader)
    check_consistency(ds, reader)


def check_episodes_meta(ds: Dataset, reader: String) raises:
    """F-244: the episodes/tasks/frames-schema checks that run at `open` before `data/**/*.parquet` is read."""
    var who = "reader `" + reader + "`: "
    var ep = ds.episodes_meta()
    var ei = _need(ep, reader, "episodes", "episode_index", "INT", "one row an episode")
    var lc = _need(ep, reader, "episodes", "length", "INT", "the episode's frames")
    var tc = ep.index("task")
    if tc >= 0:
        _ = _need(ep, reader, "episodes", "task", "TEXT", "the episode's task")
    check_frames_tasks(ds.frames_schema(), ds.tasks, reader)
    var dfi_c = ep.index("dataset_from_index")
    var dti_c = ep.index("dataset_to_index")
    var have_span = dfi_c >= 0 and dti_c >= 0 and ep.kind(dfi_c) == INT and ep.kind(dti_c) == INT
    var ne = ep.rows()
    for r in range(ne):
        var e = ep.get(ei, r)
        if ep.is_null(lc, r):
            raise fail(OMX_E_FORMAT, who + "episode " + String(e) + " has no length (frames: 0 or more)")
        var n = ep.get(lc, r)
        if n < 0:
            raise fail(OMX_E_FORMAT, who + "episode " + String(e) + " has length " + String(n) + " (frames: 0 or more)")
        if have_span and not ep.is_null(dfi_c, r) and not ep.is_null(dti_c, r):
            var span = ep.get(dti_c, r) - ep.get(dfi_c, r)
            if span >= 0 and n != span:
                raise fail(OMX_E_FORMAT, who + "episode " + String(e) + " has length " + String(n) + " but its frames table holds " +
                           String(span) + " of its frames (a length is the episode's frame count)")
    var sc = ep.index("seconds")
    if sc >= 0 and ep.kind(sc) == FLOAT:
        for r in range(ne):
            if ep.is_null(sc, r) or not _finite(ep.get_float(sc, r)) or ep.get_float(sc, r) < 0.0:
                raise fail(OMX_E_FORMAT, who + "episode " + String(ep.get(ei, r)) + " has seconds " +
                           (String("NULL") if ep.is_null(sc, r) else String(ep.get_float(sc, r))) +
                           " (the episode's duration: a finite number, 0 or more)")


def _finite(x: Float64) -> Bool:
    return x - x == 0.0                                  # NaN and +-inf give NaN


def check_consistency(ds: Dataset, reader: String) raises:
    """The rules that tie a reader's tables together, for every reader (the built-in LeRobot one too; F-241b), OMX_E_FORMAT naming
    the reader: every frame names an episode its `episodes` table lists; each episode's `length` is present, 0 or more, and its
    frames' count; each episode's `seconds` (the reader's or the engine's length / fps) is present, finite and 0 or more
    (F-241c); every frame's `timestamp` is present and finite; per camera, a frame with a `<camera>.file` has a present,
    finite `<camera>.ts`. Needs the columns check_tables asks for and `ds._ep_index` (episode_index -> episodes row)."""
    var who = "reader `" + reader + "`: "
    var ep = ds.episodes
    var fr = ds.frames
    var ei = ep.index("episode_index")
    var lc = ep.index("length")
    var fe = fr.index("episode_index")
    var ft = fr.index("timestamp")
    var ne = ep.rows()
    var count = List[Int](length=ne, fill=0)
    for r in range(fr.rows()):
        if fr.is_null(fe, r):
            raise fail(OMX_E_FORMAT, who + "frames row " + String(r) + " has no episode_index (every frame is in an episode)")
        var e = Int(fr.get(fe, r))
        var row = ds._ep_index.get(e, -1)
        if row < 0:
            raise fail(OMX_E_FORMAT, who + "frames row " + String(r) + " names episode " + String(e) + ", which its episodes table does not list")
        count[row] += 1
        if fr.is_null(ft, r) or not _finite(fr.get_float(ft, r)):
            raise fail(OMX_E_FORMAT, who + "frames row " + String(r) + " (episode " + String(e) + ") has timestamp " +
                       (String("NULL") if fr.is_null(ft, r) else String(fr.get_float(ft, r))) + " (seconds from the episode's start: a finite number)")
    for r in range(ne):
        var e = ep.get(ei, r)
        if ep.is_null(lc, r):
            raise fail(OMX_E_FORMAT, who + "episode " + String(e) + " has no length (its frames: " + String(count[r]) + ")")
        var n = ep.get(lc, r)
        if n < 0:
            raise fail(OMX_E_FORMAT, who + "episode " + String(e) + " has length " + String(n) + " (frames: 0 or more)")
        if Int(n) != count[r]:
            raise fail(OMX_E_FORMAT, who + "episode " + String(e) + " has length " + String(n) + " but its frames table holds " +
                       String(count[r]) + " of its frames (a length is the episode's frame count)")
    var sc = ep.index("seconds")
    if sc >= 0 and ep.kind(sc) == FLOAT:
        for r in range(ne):
            if ep.is_null(sc, r) or not _finite(ep.get_float(sc, r)) or ep.get_float(sc, r) < 0.0:
                raise fail(OMX_E_FORMAT, who + "episode " + String(ep.get(ei, r)) + " has seconds " +
                           (String("NULL") if ep.is_null(sc, r) else String(ep.get_float(sc, r))) +
                           " (the episode's duration: a finite number, 0 or more)")
    for k in range(len(ds.cameras)):
        var cam = ds.cameras[k]
        var fc = fr.index(cam + ".file")
        var tc = fr.index(cam + ".ts")
        if fc < 0 or tc < 0 or fr.kind(tc) != FLOAT:
            continue                                     # (a VIDEO_REFS reader without them is refused by _video_refs; OWN_FRAMES has none)
        for r in range(fr.rows()):
            if fr.is_null(fc, r):
                continue
            if fr.is_null(tc, r) or not _finite(fr.get_float(tc, r)):
                raise fail(OMX_E_FORMAT, who + "frames row " + String(r) + " (episode " + String(fr.get(fe, r)) + ") names a `" + cam +
                           ".file` with `" + cam + ".ts` " + (String("NULL") if fr.is_null(tc, r) else String(fr.get_float(tc, r))) +
                           " (the frame's time in that file: a finite number)")


# ---- a plugin's dataset -----------------------------------------------------------------------------------------------

def _info_text(doc: JsonDoc, key: String, default: String) raises -> String:
    var n = doc.get(doc.root(), key)
    if n < 0 or doc.kind(n) != J_STR:
        return default
    return doc.string(n)


def _reported_path(ds: Dataset, reader: String, camera: String, p: String) raises -> String:
    """A video path a reader reported, as the engine opens it: relative paths joined to the dataset folder. Refused (OMX_E_FORMAT)
    unless it stays inside the folder, links resolved (FileTrust), with no `..` part, backslash or NUL."""
    var what = "reader `" + reader + "`: `" + camera + ".file` names `" + p + "`"
    var b = p.as_bytes()
    if len(b) == 0:
        raise fail(OMX_E_FORMAT, what + ": an empty path")
    for x in b:
        if x == UInt8(0) or x == UInt8(92):
            raise fail(OMX_E_FORMAT, what + ": a path with a NUL or a backslash: refused")
    for part in p.split("/"):
        if part == "..":
            raise fail(OMX_E_FORMAT, what + ": a path with a `..` part: a path a reader reports must stay inside the dataset folder")
    var full = p if b[0] == UInt8(47) else ds.root + "/" + p
    try:
        ds.check_inside(full)
    except err:
        raise within(err, "reader `" + reader + "`: ")
    return full


def _video_refs(mut ds: Dataset, reader: String) raises:
    """A VIDEO_REFS reader's `<camera>.file` / `<camera>.ts` columns as the Dataset's video refs (one file per episode and camera)."""
    var fr = ds.frames
    var ep = ds.episodes
    var ne = ep.rows()
    var fe = fr.index("episode_index")
    var fts = fr.index("timestamp")
    var len_c = ep.index("length")
    for k in range(len(ds.cameras)):
        var cam = ds.cameras[k]
        var fc = _need(fr, reader, "frames", cam + ".file", "TEXT", "the video file the camera's frame is in (OMX_CAP_VIDEO_REFS)")
        var tc = _need(fr, reader, "frames", cam + ".ts", "FLOAT", "the frame's time in that file (OMX_CAP_VIDEO_REFS)")
        var path_of = List[String](length=ne, fill=String())
        var code_of = List[Int](length=ne, fill=-1)
        var vfrom = List[Float64](length=ne, fill=0.0)
        var vto = List[Float64](length=ne, fill=0.0)
        var resolved = Dict[Int, String]()
        for r in range(fr.rows()):
            if fr.is_null(fe, r) or fr.is_null(fc, r):
                continue
            var row = ds._ep_index.get(Int(fr.get(fe, r)), -1)
            if row < 0:
                continue
            var code = Int(fr.get(fc, r))
            if code_of[row] < 0:
                code_of[row] = code
                if code not in resolved:
                    resolved[code] = _reported_path(ds, reader, cam, fr.text_of(fc, code))
                path_of[row] = resolved[code]
                var t0 = fr.get_float(tc, r) - (fr.get_float(fts, r) if not fr.is_null(fts, r) else 0.0)
                vfrom[row] = t0
                var length = Float64(ep.get(len_c, row)) if not ep.is_null(len_c, row) else 0.0
                vto[row] = t0 + length / ds.fps
            elif code_of[row] != code:
                raise fail(OMX_E_FORMAT, "reader `" + reader + "`: episode " + String(ep.get(ep.index("episode_index"), row)) + "'s frames name " +
                           "two files for `" + cam + "` (`" + fr.text_of(fc, code_of[row]) + "` and `" + fr.text_of(fc, code) + "`): one file " +
                           "an episode and camera")
        ds._vfile.append(path_of^)
        ds._vfrom.append(vfrom^)
        ds._vto.append(vto^)
        ds._vto_err.append(String())


def _episode_columns(mut ds: Dataset, var ep: Table) raises:
    """The engine's episode columns a reader leaves out: task (the LeRobot rule), seconds (length / fps), robot."""
    var fr = ds.frames
    var ne = ep.rows()
    var ei = ep.index("episode_index")
    for r in range(ne):
        if ep.is_null(ei, r):
            raise fail(OMX_E_FORMAT, "reader `" + ds.reader + "`: an episodes row has no episode_index")
        var e = Int(ep.get(ei, r))
        if e in ds._ep_index:
            raise fail(OMX_E_FORMAT, "reader `" + ds.reader + "`: episode " + String(e) + " is listed twice in its episodes table")
        ds._ep_index[e] = r
    if ep.index("task") < 0:
        var task_text = Dict[Int, String]()
        var tk = ds.tasks
        var ti = tk.index("task_index")
        var tt = tk.index("task")
        for r in range(tk.rows()):
            if not tk.is_null(ti, r) and not tk.is_null(tt, r):
                task_text[Int(tk.get(ti, r))] = tk.text_of(tt, Int(tk.get(tt, r)))
        var min_task = List[Int64](length=ne, fill=Int64.MAX)
        var fe = fr.index("episode_index")
        var ft = fr.index("task_index")
        for r in range(fr.rows()):
            if fr.is_null(fe, r) or fr.is_null(ft, r):
                continue
            var row = ds._ep_index.get(Int(fr.get(fe, r)), -1)
            if row >= 0 and fr.get(ft, r) < min_task[row]:
                min_task[row] = fr.get(ft, r)
        var c = ep.add_column("task", TEXT)
        for r in range(ne):
            if min_task[r] == Int64.MAX or Int(min_task[r]) not in task_text:
                ep.append_null(c)
            else:
                ep.append_text(c, task_text[Int(min_task[r])])
    if ep.index("seconds") < 0:
        var lc = ep.index("length")
        var c = ep.add_column("seconds", FLOAT)
        for r in range(ne):
            if ep.is_null(lc, r):
                ep.append_null(c)
            else:
                ep.append_float(c, Float64(ep.get(lc, r)) / ds.fps)
    if ep.index("robot") < 0:
        var c = ep.add_column("robot", TEXT)
        for _ in range(ne):
            ep.append_text(c, ds.robot)
    ep.check()
    ds.episodes = ep^.share()


def open_with_plugin(e: ReaderEntry, path: String, options_json: String) raises -> Dataset:
    """The dataset at `path` read by reader plugin `e` (its table covers omx_reader): the module's docstring."""
    if not e.table:
        raise fail(OMX_E_PLUGIN, "reader `" + e.name + "` is registered header-only (no function table the engine can call)",
                   hint="a Python reader is adapted by omxcore.robot.plugins.register; a native one gives its whole omx_reader table")
    var root = String(path)
    while root.byte_length() > 1 and root.endswith("/"):
        var cut = String(root[byte=:root.byte_length() - 1])
        root = cut
    var folder = root
    if not isdir(root):
        if not isfile(root):
            raise fail(OMX_E_IO, "`" + root + "` is not a folder or a file this process can read")
        var s0 = root.rfind("/").or_else(-1)
        folder = String(root[byte=:s0]) if s0 > 0 else String(".")
    var slash = root.rfind("/").or_else(-1)
    var name = String(root[byte=slash + 1:]) if slash >= 0 else root
    var trust = FileTrust(folder, name)
    var p = _c(root)
    var opts = _c(options_json)
    var source = Int(0)
    var token = plugin_call_begin(e.addr)
    try:
        var rc = _fn[_FnOpen](_word(e.addr + 64))(_self(e.addr), Int(p.unsafe_ptr()),
                                                   Int(opts.unsafe_ptr()) if options_json.byte_length() > 0 else 0,
                                                   Int(Pointer(to=source)))
        plugin_check(e.addr, rc, "reader `" + e.name + "`: open(`" + root + "`)")
        plugin_call_end(token)
    except err:
        plugin_call_end(token)
        raise err^
    _ = len(p)
    _ = len(opts)
    var keep = False
    try:
        var ds = Dataset(folder, trust^)
        ds.reader = e.name.copy()
        ds.info_json = _info(e, source)
        var doc = JsonDoc()
        try:
            doc = parse_json(ds.info_json)
        except err:
            raise within(err, "reader `" + e.name + "`: info: ")
        if doc.kind(doc.root()) != J_OBJ:
            raise fail(OMX_E_FORMAT, "reader `" + e.name + "`: info is not a JSON object")
        var fps_n = doc.get(doc.root(), "fps")
        if fps_n < 0 or doc.kind(fps_n) != J_NUM or not (doc.number(fps_n) > 0.0) or doc.number(fps_n) > 1e6:
            raise fail(OMX_E_FORMAT, "reader `" + e.name + "`: info has no `fps` (a number above 0, frames a second)")
        ds.fps = doc.number(fps_n)
        ds.robot = _info_text(doc, "robot", "unknown")
        if ds.robot.byte_length() == 0:
            ds.robot = "unknown"
        ds.repo = _info_text(doc, "repo", ds.repo)
        var cams = doc.get(doc.root(), "cameras")
        if cams >= 0 and doc.kind(cams) != J_NULL:
            if doc.kind(cams) != J_ARR:
                raise fail(OMX_E_FORMAT, "reader `" + e.name + "`: info's `cameras` is not a list of names")
            for i in range(doc.size(cams)):
                var c = doc.child(cams, i)
                if doc.kind(c) != J_STR or doc.string(c).byte_length() == 0:
                    raise fail(OMX_E_FORMAT, "reader `" + e.name + "`: info's `cameras` holds something other than a name")
                for known in ds.cameras:
                    if known == doc.string(c):
                        raise fail(OMX_E_FORMAT, "reader `" + e.name + "`: camera `" + known + "` is listed twice in info's `cameras`")
                ds.cameras.append(doc.string(c))
                ds.cam_h.append(0)
                ds.cam_w.append(0)
        var own = e.caps & CAP_OWN_FRAMES != 0
        if len(ds.cameras) > 0 and not own and e.caps & CAP_VIDEO_REFS == 0:
            raise fail(OMX_E_PLUGIN, "reader `" + e.name + "` lists cameras but declares neither OMX_CAP_VIDEO_REFS nor OMX_CAP_OWN_FRAMES")
        ds.tasks = _table(e, source, "tasks").share()
        ds.frames = _table(e, source, "frames").share()
        var ep = _table(e, source, "episodes")
        check_episodes(ep, e.name)                      # before the engine's own columns go in: a miss names what the reader gave
        check_frames_tasks(ds.frames, ds.tasks, e.name)
        _episode_columns(ds, ep^)
        check_consistency(ds, e.name)                   # the tables against each other, before any span is made from them
        ds.total_episodes = ds.episodes.rows()
        ds.total_frames = ds.frames.rows()
        if own:
            for _ in range(len(ds.cameras)):
                ds._vfile.append(List[String](length=ds.episodes.rows(), fill=String()))
                ds._vfrom.append(List[Float64](length=ds.episodes.rows(), fill=0.0))
                ds._vto.append(List[Float64](length=ds.episodes.rows(), fill=0.0))
                ds._vto_err.append(String())
            ds.set_own_source(e.addr, source)
            keep = True
        else:
            _video_refs(ds, e.name)
        if not keep:
            _close(e.addr, source)
        return ds^
    except err:
        if not keep:
            _close(e.addr, source)
        raise err^


def register_readers() raises:
    """The robot package's own readers, declared to the core's plugin registry (F-310). Everything here that lists or picks readers calls
    it first, and so does a front end before it lists plugins; calling it again does nothing."""
    plugin_builtin(KIND_READER, "lerobot", "builtin (LeRobot v3)", CAP_VIDEO_REFS | CAP_THREAD_SAFE)
    plugin_builtin(KIND_READER, "mcap", "builtin (ROS 2 MCAP v0)", CAP_THREAD_SAFE)


def pick_reader(path: String) raises -> ReaderEntry:
    """The reader "auto" opens `path` with: the built-in lerobot (100 when `path`/meta/info.json is a file) or the reader plugin
    whose probe scores highest (ties to the earlier registered; a plugin answering outside 0 .. 100 is skipped). None above 0:
    the lerobot entry (its open then says why it is not a LeRobot dataset)."""
    register_readers()
    var es = reader_entries()
    var best = -1
    var at = -1
    var lerobot = -1
    for i in range(len(es)):
        var s = 0
        if es[i].name == "lerobot" and es[i].source == "builtin":
            lerobot = i
            s = 100 if isfile(path + "/meta/info.json") else 0
            if s == 100 and best < 100:
                return es[i].copy()                      # (nothing can score above it, and ties go to the earlier)
        elif es[i].name == "mcap" and es[i].source == "builtin":
            s = probe_mcap(path)
        elif es[i].table:
            s = probe(es[i], path)
        if s > best:
            best = s
            at = i
    if best <= 0:
        at = lerobot
    if at < 0:
        raise fail(OMX_E_FORMAT, "`" + path + "`: no registered reader opens it")
    return es[at].copy()


def find_reader(name: String) raises -> ReaderEntry:
    """The registered reader named `name` (OMX_E_PLUGIN naming the readers there are when none is)."""
    register_readers()
    var es = reader_entries()
    var have = String()
    for e in es:
        if e.name == name:
            return e.copy()
        have += (", " if have.byte_length() > 0 else "") + e.name
    raise fail(OMX_E_PLUGIN, "no reader plugin `" + name + "` is registered (readers: " + (have if have.byte_length() > 0 else String("none")) + ")",
               hint="put the plugin's library in a folder of OMXCORE_PLUGIN_PATH, or register a Python reader (omxcore.robot.plugins)")
