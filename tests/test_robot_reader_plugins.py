"""F-241: the dataset reader contract (`omx_reader`, docs/design/robot-api.md 4.5) with Python readers made here.

- a reader adapted by robot.plugins.register is a full omx_reader table (no longer header-only), probed by "auto" (the highest
  score wins; a probe that raises claims nothing, one answering outside 0 .. 100 is skipped), opened by name in Python and C;
- the engine checks what a reader hands over and names the reader, table and column on a miss (FormatError); the info JSON
  needs fps; a reader raising, returning something that is not Arrow, or a decode of the wrong shape is refused, never a crash;
- own frames: decode goes through the reader's decode (host and, with a GPU, device frames), a frame_size outside 1 .. 65,536
  is refused; export refuses a dataset another reader filled (UnsupportedError);
- trust: a VIDEO_REFS reader reporting a file outside the dataset folder (absolute, `..`, or a link out) is refused at open;
  one inside opens with its video refs;
- a reader with precomputed vectors (VECTORS) builds a moments index with no model (`omx_index_add`), and search works on it;
- the built-in LeRobot reader still opens through omx_dataset_open_with ("lerobot", "auto") and reports itself;
- F-241b: the tables against each other, for every reader (a fixture reader per inconsistency, and a LeRobot copy with one
  length off): an unlisted or missing episode, a length that is not the frame count (or negative, or NULL), a timestamp or
  `<camera>.ts` that is NULL or not finite; a Python reader's own exceptions are PluginError, its OmxErrors keep their code;
  a decode of the right bytes in the wrong picture size is refused.
- F-241c: an OmxError whose status is not a failure (0, positive, unknown) is PluginError; KeyboardInterrupt / SystemExit in
  a callback (open, decode, probe) is raised in Python once the C call returns; a reader's own `seconds` must be FLOAT,
  present, finite and 0 or more.
- F-241d: an interrupt is held for the thread whose C call ran the callback (another thread's calls never see it); a reader's
  close() interrupted is raised by Dataset.close.
Runs in both environments (no h5py: plugins/aloha_hdf5 is tests/test_robot_aloha_hdf5.py).
"""
import ctypes as C
import itertools
import json
import os

import numpy as np
import pyarrow as pa
import pytest

from capi_common import build_lib, so100_root

_names = itertools.count()


@pytest.fixture(scope="module")
def robot():
    build_lib()
    import omxcore.robot as r
    return r


def uniq(base):
    """A reader name not registered yet in this process (the registry refuses a second of a kind and name)."""
    return f"{base}_{os.getpid()}_{next(_names)}"


def tables(n_eps=2, length=5, fps=10.0, cams=(), extra=None, drop=None):
    eps = pa.table({"episode_index": pa.array(range(n_eps), pa.int64()), "length": pa.array([length] * n_eps, pa.int64())})
    e = np.repeat(np.arange(n_eps), length)
    f = np.tile(np.arange(length), n_eps)
    cols = {"episode_index": pa.array(e, pa.int64()), "frame_index": pa.array(f, pa.int64()),
            "timestamp": pa.array(f / fps), "index": pa.array(np.arange(n_eps * length), pa.int64()),
            "task_index": pa.array(e % 2, pa.int64()),
            "observation.state": pa.FixedSizeListArray.from_arrays(pa.array(np.arange(n_eps * length * 2, dtype=np.float32)), 2)}
    cols.update(extra or {})
    for d in drop or ():
        cols.pop(d)
    tasks = pa.table({"task_index": pa.array([0, 1], pa.int64()), "task": ["pick", "place"]})
    return {"episodes": eps, "frames": pa.table(cols), "tasks": tasks}


class Source:
    def __init__(self, reader, path):
        self.r, self.path = reader, path

    def info(self):
        return self.r.info_obj

    def table(self, name):
        return self.r.make_table(name)

    def frame_size(self, camera, episode):
        return self.r.size

    def decode(self, camera, episodes, times):
        return self.r.decode_fn(camera, episodes, times)

    def close(self):
        self.r.closed += 1


class Reader:
    kind = "reader"
    version = "test"

    def __init__(self, name, score=50, caps=("own_frames",), info=None, tabs=None, size=(4, 6), decode=None, make=None):
        self.name, self.score, self.caps = name, score, set(caps)
        self.info_obj = info if info is not None else {"fps": 10.0, "robot": "tester", "cameras": ["cam"], "source_format": "test"}
        self.tabs = tabs if tabs is not None else tables()
        self.size, self.closed, self.opened = size, 0, []
        self.decode_fn = decode or self._frames
        self.make_table = make or (lambda name: self.tabs[name])

    def probe(self, path):
        if callable(self.score):
            return self.score(path)
        return self.score if os.path.basename(path).startswith("ds_") else 0

    def open(self, path, options):
        self.opened.append((path, options))
        return Source(self, path)

    def _frames(self, camera, episodes, times):
        h, w = self.size
        out = np.empty((len(times), 3, h, w), np.uint8)
        for i, (e, t) in enumerate(zip(episodes, times)):
            out[i] = (int(e) * 50 + int(round(t * 10))) % 256
        return out


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "ds_one"
    d.mkdir()
    return d


def open_with(robot, reader, folder, by_name=True):
    robot.plugins.register(reader)
    return robot.open(str(folder), reader=reader.name if by_name else "auto")


def test_a_python_reader_is_a_full_table_and_opens_by_name_and_auto(robot, folder):
    r = Reader(uniq("own"), score=60)
    ds = open_with(robot, r, folder)
    info = [p for p in robot.plugins.list("reader") if p.name == r.name][0]
    assert info.table and info.source == "python" and "own_frames" in info.caps
    assert ds.reader == r.name and ds.fps == 10.0 and ds.robot == "tester" and ds.cameras == ["cam"]
    assert ds.info["source_format"] == "test"
    ep = ds.episodes
    assert ep.column("task").cast(pa.string()).to_pylist() == ["pick", "place"]      # the lowest task_index rule
    assert ep.column("seconds").to_pylist() == [0.5, 0.5] and ep.column("robot").cast(pa.string()).to_pylist() == ["tester"] * 2
    got = ds.sql("SELECT episode_index, count(*) AS n FROM frames GROUP BY episode_index ORDER BY episode_index")
    assert got.column("n").to_pylist() == [5, 5]
    top = ds.sql('SELECT "index", dot("observation.state", ?) AS s FROM frames ORDER BY s DESC LIMIT 2', np.array([1, 0], np.float32))
    assert top.column("index").to_pylist() == [9, 8] and top.column("s").to_pylist() == [18.0, 16.0]
    px = ds.decode([0, 1, 1], [0.0, 0.2, 0.4], device="cpu").numpy()
    assert px.shape == (3, 3, 4, 6) and [int(px[i, 0, 0, 0]) for i in range(3)] == [0, 52, 54]
    ds.close()
    assert r.closed == 1                                         # the source closed with the dataset
    other = robot.open(str(folder))                              # auto: its probe claims ds_* folders
    assert other.reader == r.name
    other.close()


def test_device_frames_from_a_reader(robot, folder):
    from omxcore.robot import _lib
    if not _lib.gpu_available():
        pytest.skip("no GPU: the device copy of a reader's frames needs one")
    r = Reader(uniq("own_gpu"))
    ds = open_with(robot, r, folder)
    px = ds.decode(1, [0.1, 0.3], device="cuda")
    assert px.device.startswith("cuda") or "cuda" in str(px.device)
    assert [int(v) for v in px.numpy()[:, 0, 0, 0]] == [51, 53]


def test_auto_takes_the_highest_probe_and_skips_bad_answers(robot, tmp_path):
    d = tmp_path / "ds_two"
    d.mkdir()
    low, high = Reader(uniq("low"), score=30), Reader(uniq("high"), score=70)
    wild, boom = Reader(uniq("wild"), score=1000), Reader(uniq("boom"), score=lambda p: 1 / 0)
    for r in (low, wild, boom, high):
        robot.plugins.register(r)
    ds = robot.open(str(d))
    assert ds.reader == high.name
    ds.close()
    nobody = tmp_path / "nothing_here"
    nobody.mkdir()
    with pytest.raises(robot.FileError, match="meta/info.json"):   # no reader claims it: the LeRobot reader says why
        robot.open(str(nobody))


def test_an_unknown_reader_name(robot, folder):
    from omxcore.robot.errors import PluginNotFoundError
    with pytest.raises(PluginNotFoundError):
        robot.open(str(folder), reader="no_such_reader_here")


@pytest.mark.parametrize("drop, table, column", [
    ("timestamp", "frames", "timestamp"), ("index", "frames", "index"), ("task_index", "frames", "task_index"),
    ("frame_index", "frames", "frame_index")])
def test_a_missing_column_names_reader_table_and_column(robot, folder, drop, table, column):
    r = Reader(uniq("miss"), tabs=tables(drop=[drop]))
    with pytest.raises(robot.FormatError) as ei:
        open_with(robot, r, folder)
    assert f"reader `{r.name}`: table `{table}` has no column `{column}`" in str(ei.value)
    assert r.closed == 1                                         # closed after the refusal


def test_wrong_kinds_and_bad_episodes(robot, folder):
    t = tables()
    t["episodes"] = pa.table({"episode_index": ["a", "b"], "length": [5, 5]})
    r = Reader(uniq("kind"), tabs=t)
    with pytest.raises(robot.FormatError, match=r"table `episodes`, column `episode_index` is TEXT, not INT"):
        open_with(robot, r, folder)
    t = tables()
    t["episodes"] = pa.table({"episode_index": pa.array([1, 1], pa.int64()), "length": pa.array([5, 5], pa.int64())})
    with pytest.raises(robot.FormatError, match="listed twice"):
        open_with(robot, Reader(uniq("twice"), tabs=t), folder)
    t = tables()
    t["tasks"] = pa.table({"task_index": pa.array([0], pa.int64())})
    with pytest.raises(robot.FormatError, match="table `tasks` has no column `task`"):
        open_with(robot, Reader(uniq("notask"), tabs=t), folder)


@pytest.mark.parametrize("info, word", [({"robot": "x"}, "no `fps`"), ({"fps": -3}, "no `fps`"),
                                        ({"fps": 10, "cameras": "cam"}, "not a list"), ({"fps": 10, "cameras": ["a", "a"]}, "twice")])
def test_info_is_checked(robot, folder, info, word):
    with pytest.raises(robot.FormatError, match=word):
        open_with(robot, Reader(uniq("info"), info=info), folder)


def test_a_misbehaving_reader_is_refused_not_a_crash(robot, folder):
    def raising(name):
        raise RuntimeError("the source melted")
    with pytest.raises(robot.OmxError, match="the source melted"):
        open_with(robot, Reader(uniq("raise"), make=raising), folder)
    with pytest.raises(robot.PluginError, match="not a pyarrow Table"):
        open_with(robot, Reader(uniq("notarrow"), make=lambda name: [1, 2, 3]), folder)
    with pytest.raises(robot.OmxError, match="info"):
        open_with(robot, Reader(uniq("badinfo"), info=["not", "a", "dict"]), folder)
    with pytest.raises(robot.UnsupportedError, match="list of `l`"):
        open_with(robot, Reader(uniq("unsup"), tabs=tables(extra={"bad": pa.array([[1]] * 10, pa.list_(pa.int64()))})), folder)
    r = Reader(uniq("shape"), decode=lambda c, e, t: np.zeros((len(t), 3, 2, 2), np.uint8))
    ds = open_with(robot, r, folder)
    with pytest.raises(robot.PluginError, match="decode returned shape"):
        ds.decode(0, [0.0], device="cpu")
    ds.close()
    ds = open_with(robot, Reader(uniq("size"), size=(0, 5)), folder)
    with pytest.raises(robot.PluginError, match="frame_size"):
        ds.decode(0, [0.0], device="cpu")


def test_export_refuses_another_readers_dataset(robot, folder, tmp_path):
    ds = open_with(robot, Reader(uniq("exp")), folder)
    with pytest.raises(robot.UnsupportedError, match="no video to keep"):
        ds.export(tmp_path / "out", episodes=[0])


def _refs_reader(name, file_value, folder):
    t = tables(extra={"cam.file": pa.array([file_value] * 10), "cam.ts": pa.array(np.tile(np.arange(5) / 10.0, 2))})
    return Reader(name, caps=("video_refs",), tabs=t)


@pytest.mark.parametrize("path, word", [("/etc/passwd", "outside the dataset folder"), ("../x.mp4", "`..` part"),
                                        ("link.mp4", "outside the dataset folder")])
def test_a_reader_reporting_a_path_outside_the_folder_is_refused(robot, folder, tmp_path, path, word):
    outside = tmp_path / "secret.mp4"
    outside.write_bytes(b"\0" * 16)
    (folder / "link.mp4").symlink_to(outside)
    r = _refs_reader(uniq("refs"), path, folder)
    with pytest.raises(robot.FormatError, match=word):
        open_with(robot, r, folder)
    assert r.closed == 1


def test_a_reader_reporting_a_path_inside_opens_with_video_refs(robot, folder, tmp_path):
    (folder / "videos").mkdir()
    (folder / "videos" / "cam.mp4").write_bytes(b"\0" * 16)
    r = _refs_reader(uniq("refs_ok"), "videos/cam.mp4", folder)
    ds = open_with(robot, r, folder)
    assert ds.reader == r.name and ds.cameras == ["cam"] and r.closed == 1     # tables copied: the source closed at once
    with pytest.raises(robot.UnsupportedError, match="LeRobot"):
        ds.export(tmp_path / "out", episodes=[0])
    with pytest.raises(robot.OmxError):                                       # not an MP4: the engine's decoder refuses it
        ds.decode(0, [0.0], device="cpu")


def test_a_reader_with_vectors_builds_an_index_with_no_model(robot, folder):
    rng = np.random.default_rng(3)
    emb = rng.normal(size=(10, 8)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    info = {"fps": 10.0, "cameras": [], "embedders": {"embedding": {"model_id": "precomputed/test", "dim": 8, "normalized": True}}}
    r = Reader(uniq("vec"), caps=("vectors",), info=info,
               tabs=tables(extra={"embedding": pa.FixedSizeListArray.from_arrays(pa.array(emb.reshape(-1)), 8)}))
    ds = open_with(robot, r, folder)
    assert ds.info["embedders"]["embedding"]["dim"] == 8
    rows = ds.frames                                              # the engine's table, zero copy
    vecs = np.asarray(rows.column("embedding").to_pylist(), np.float32)
    assert np.array_equal(vecs, emb)
    idx = robot.MomentIndex(dim=8)
    idx.add(ds, rows.column("episode_index").to_numpy(), rows.column("timestamp").to_numpy(), vecs)
    assert len(idx) == 10
    hits = idx.search(vector=emb[7], k=1, unit="moment", device="cpu")
    assert hits.column("episode").to_pylist() == [1] and abs(hits.column("t").to_pylist()[0] - 0.2) < 1e-9


def test_the_builtin_lerobot_reader_by_name(robot):
    root = so100_root()
    if root is None:
        pytest.skip("SO-100 pick-place is not in the Hugging Face cache")
    from omxcore.robot import _lib
    for reader in ("lerobot", "auto", None):
        h = _lib.Dataset(root, reader=reader)
        assert h.reader == "lerobot" and json.loads(h.info_json)["codebase_version"].startswith("v3")
        h.close()
    ds = robot.open(str(root), reader="lerobot")
    assert ds.reader == "lerobot" and ds.info["fps"] == ds.fps
    L = _lib.lib()
    out = C.c_void_p()
    assert L.omx_dataset_open_with(str(root).encode(), b"nope_reader", C.byref(out)) == -11
    assert "no reader plugin `nope_reader`" in L.omx_last_error().decode()
    assert L.omx_dataset_open_with(b"/no/such/folder", None, C.byref(out)) == -5


# ---- F-241b: the tables checked against each other, for every reader --------------------------------------------------

def _eps(index, length):
    return pa.table({"episode_index": pa.array(index, pa.int64()), "length": pa.array(length, pa.int64())})


def _frames_with(**cols):
    t = tables()
    f = t["frames"]
    for name, arr in cols.items():
        f = f.set_column(f.column_names.index(name), name, arr) if name in f.column_names else f.append_column(name, arr)
    t["frames"] = f
    return t


def _inconsistent():
    nan = pa.array([float("nan")] * 10)
    t_len = tables()
    t_len["episodes"] = _eps([0, 1], [50, 5])                      # 5 + 5 frames: seconds would read 5.0 and 0.5
    t_neg = tables()
    t_neg["episodes"] = _eps([0, 1], [-5, 5])
    t_null_len = tables()
    t_null_len["episodes"] = pa.table({"episode_index": pa.array([0, 1], pa.int64()), "length": pa.array([None, 5], pa.int64())})
    t_unlisted = tables()
    t_unlisted["episodes"] = _eps([0], [5])                        # frames of episode 1 too
    t_null_ep = _frames_with(episode_index=pa.array([0] * 5 + [None] * 5, pa.int64()))
    return [
        (t_len, "episode 0 has length 50 but its frames table holds 5"),
        (t_neg, "episode 0 has length -5"),
        (t_null_len, "episode 0 has no length"),
        (t_unlisted, "names episode 1, which its episodes table does not list"),
        (t_null_ep, "has no episode_index"),
        (_frames_with(timestamp=nan), "has timestamp nan"),
        (_frames_with(timestamp=pa.array([0.0] * 9 + [float("inf")])), "has timestamp inf"),
        (_frames_with(timestamp=pa.array([0.0] * 9 + [None], pa.float64())), "has timestamp NULL"),
    ]


@pytest.mark.parametrize("case", range(8))
def test_tables_that_disagree_are_refused_naming_the_reader(robot, folder, case):
    t, word = _inconsistent()[case]
    r = Reader(uniq("disagree"), tabs=t)
    with pytest.raises(robot.FormatError, match=word) as ei:
        open_with(robot, r, folder)
    assert f"reader `{r.name}`" in str(ei.value)
    assert r.closed == 1


@pytest.mark.parametrize("ts, word", [([None] + [0.1] * 9, "`cam.ts` NULL"), ([float("nan")] * 10, "`cam.ts` nan"),
                                      ([0.0] * 9 + [float("-inf")], "`cam.ts` -inf")])
def test_a_video_ref_without_a_finite_time_is_refused(robot, folder, ts, word):
    (folder / "videos").mkdir()
    (folder / "videos" / "cam.mp4").write_bytes(b"\0" * 16)
    t = tables(extra={"cam.file": pa.array(["videos/cam.mp4"] * 10), "cam.ts": pa.array(ts, pa.float64())})
    r = Reader(uniq("refs_ts"), caps=("video_refs",), tabs=t)
    with pytest.raises(robot.FormatError, match=word):
        open_with(robot, r, folder)
    assert r.closed == 1


def test_the_lerobot_reader_meets_the_same_rule(robot, tmp_path):
    """A real LeRobot dataset copied with one episode's length off by one: the built-in reader refuses it the same way."""
    import shutil
    import pyarrow.parquet as pq
    root = so100_root()
    if root is None:
        pytest.skip("SO-100 pick-place is not in the Hugging Face cache")
    dst = tmp_path / "so100"
    shutil.copytree(root / "meta", dst / "meta")
    shutil.copytree(root / "data", dst / "data")
    ds = robot.open(str(dst))                                     # the copy opens as the original does
    ds.close()
    f = dst / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    ep = pq.read_table(f)
    length = ep.column("length").to_pylist()
    length[3] += 1
    f.unlink()                                                    # (copied read-only from the cache's blobs)
    pq.write_table(ep.set_column(ep.column_names.index("length"), "length", pa.array(length, ep.schema.field("length").type)), f)
    with pytest.raises(robot.FormatError, match=r"reader `lerobot`: episode 3 has length \d+ but its frames table holds"):
        robot.open(str(dst))


# ---- F-241b: a Python reader's own exceptions, and decode's picture size -----------------------------------------------

def test_a_python_readers_exceptions_are_plugin_errors_its_omx_errors_keep_their_code(robot, folder):
    from omxcore.robot.errors import FormatError, ArgError

    def raising(exc):
        def make(name):
            raise exc
        return make
    for exc, cls, status in [(ValueError("bad value"), robot.PluginError, -11), (TypeError("bad type"), robot.PluginError, -11),
                             (RuntimeError("melted"), robot.PluginError, -11), (KeyError("k"), robot.PluginError, -11),
                             (FileNotFoundError("gone"), robot.PluginError, -11),
                             (FormatError("episode_3.hdf5: truncated"), robot.FormatError, -6), (ArgError("fps"), robot.ArgError, -1)]:
        with pytest.raises(cls) as ei:
            open_with(robot, Reader(uniq("exc"), make=raising(exc)), folder)
        assert ei.value.status == status, (exc, ei.value)
        assert str(exc.args[0]) in str(ei.value)


def test_a_decode_of_the_right_bytes_but_the_wrong_picture_size_is_refused(robot, folder):
    r = Reader(uniq("transposed"), size=(4, 6), decode=lambda c, e, t: np.zeros((len(t), 3, 6, 4), np.uint8))
    ds = open_with(robot, r, folder)
    with pytest.raises(robot.PluginError, match=r"not \(1, 3, 4, 6\)"):
        ds.decode(0, [0.0], device="cpu")
    ds.close()


# ---- F-241c: a reader's OmxError of a status that is not a failure, KeyboardInterrupt / SystemExit, `seconds` ---------

@pytest.mark.parametrize("status", [0, 1, 5, -12, -99])
def test_an_omx_error_whose_status_is_not_a_failure_is_a_plugin_error(robot, folder, status):
    """The F-241b review's case: OmxError(status=0) raised in decode returned 0, and ds.decode handed back the destination's
    uninitialised bytes as frames. Only -11 .. -1 pass through; anything else is the plugin's fault."""
    from omxcore.robot.errors import OmxError

    def dec(camera, episodes, times):
        raise OmxError("pretend ok", status=status)
    ds = open_with(robot, Reader(uniq("zero_dec"), decode=dec), folder)
    with pytest.raises(robot.PluginError, match="pretend ok") as ei:
        ds.decode(0, [0.0, 0.1], device="cpu")
    assert ei.value.status == -11
    ds.close()

    def make(name):
        raise OmxError("pretend ok", status=status)
    with pytest.raises(robot.PluginError, match="pretend ok"):
        open_with(robot, Reader(uniq("zero_tab"), make=make), folder)


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit])
def test_an_interrupt_inside_a_reader_is_raised_in_python_once_the_call_returns(robot, folder, exc):
    """Ctrl-C (or sys.exit) inside a reader callback cannot cross the C call: the call fails, and the exception itself (not
    a PluginError) is raised once it returns; nothing is left held for the next call."""
    def make(name):
        raise exc()
    with pytest.raises(exc):
        open_with(robot, Reader(uniq("ctrl_c_open"), make=make), folder)

    def dec(camera, episodes, times):
        raise exc()
    ds = open_with(robot, Reader(uniq("ctrl_c_dec"), decode=dec), folder)    # nothing held from the refused open
    with pytest.raises(exc):
        ds.decode(0, [0.0], device="cpu")
    ds.close()
    ds = open_with(robot, Reader(uniq("after_ctrl_c")), folder)              # and nothing from the decode
    assert ds.decode(0, [0.0], device="cpu").numpy().shape == (1, 3, 4, 6)
    ds.close()


def test_an_interrupt_inside_a_probe_is_raised_once_auto_returns(robot, tmp_path):
    d = tmp_path / "ds_probe_ctrl_c"
    d.mkdir()

    def score(path):                             # (registered for the rest of the process: only this folder interrupts)
        if os.path.basename(path) == "ds_probe_ctrl_c":
            raise KeyboardInterrupt()
        return 0
    robot.plugins.register(Reader(uniq("ctrl_c_probe"), score=score))
    with pytest.raises(KeyboardInterrupt):
        robot.open(str(d), reader="auto")


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit])
def test_an_interrupt_is_held_for_the_thread_whose_call_ran_the_callback(robot, folder, exc):
    """F-241d (the F-241c re-review's repro): thread A's reader raises while thread B loops on unrelated imports. A gets the
    exception from its own call; B never sees it (F-241c held it process-wide, and B's next _check raised A's Ctrl-C)."""
    import threading
    import time
    from omxcore.robot import _lib

    def make(name):
        time.sleep(0.3)                              # B is mid-loop when A's callback raises
        raise exc("from reader A")
    r = Reader(uniq("thread_a"), make=make)
    robot.plugins.register(r)
    got, stop = {}, threading.Event()

    def b_loop():
        n = 0
        try:
            while not stop.is_set():
                with _lib.result_from_arrow(pa.table({"i": [1]})):
                    n += 1
            got["B"] = n
        except BaseException as e:                   # (a SystemExit would end the thread silently: caught to be seen)
            got["B"] = e
    tb = threading.Thread(target=b_loop)
    tb.start()
    try:
        with pytest.raises(exc, match="from reader A"):
            robot.open(str(folder), reader=r.name)
        time.sleep(0.2)                              # B keeps calling after A's interrupt
    finally:
        stop.set()
        tb.join()
    assert isinstance(got["B"], int) and got["B"] > 0, got["B"]


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit])
def test_an_interrupt_inside_a_readers_close_is_raised_by_close(robot, folder, exc):
    """F-241d nit: the reader's close (void in C) swallowed Ctrl-C; it is held and raised by Dataset.close, never by a later call."""
    r = Reader(uniq("ctrl_c_close"))
    ds = open_with(robot, r, folder)

    def boom():
        raise exc()
    src_close = Source.close
    try:
        Source.close = lambda self: boom()
        with pytest.raises(exc):
            ds.close()
    finally:
        Source.close = src_close
    ds = open_with(robot, Reader(uniq("after_close")), folder)               # nothing left held
    assert ds.decode(0, [0.0], device="cpu").numpy().shape == (1, 3, 4, 6)
    ds.close()


@pytest.mark.parametrize("seconds, word", [([float("nan"), 0.5], "has seconds nan"), ([0.5, -0.5], "episode 1 has seconds -0.5"),
                                           ([float("inf"), 0.5], "has seconds inf"), ([None, 0.5], "has seconds NULL")])
def test_a_readers_own_seconds_must_be_finite_and_not_negative(robot, folder, seconds, word):
    t = tables()
    t["episodes"] = t["episodes"].append_column("seconds", pa.array(seconds, pa.float64()))
    r = Reader(uniq("seconds"), tabs=t)
    with pytest.raises(robot.FormatError, match=word) as ei:
        open_with(robot, r, folder)
    assert f"reader `{r.name}`" in str(ei.value) and "a finite number, 0 or more" in str(ei.value)


def test_a_readers_own_seconds_of_another_kind_is_refused_and_good_ones_are_kept(robot, folder):
    t = tables()
    t["episodes"] = t["episodes"].append_column("seconds", pa.array([1, 2], pa.int64()))
    with pytest.raises(robot.FormatError, match="seconds"):
        open_with(robot, Reader(uniq("int_seconds"), tabs=t), folder)
    t = tables()
    t["episodes"] = t["episodes"].append_column("seconds", pa.array([0.0, 2.5]))
    ds = open_with(robot, Reader(uniq("own_seconds"), tabs=t), folder)
    assert ds.episodes.column("seconds").to_pylist() == [0.0, 2.5]
    ds.close()
