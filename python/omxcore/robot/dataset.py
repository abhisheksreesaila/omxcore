"""`robot.open` and the `Dataset` facade over the engine's C library (F-236, docs/design/robot-api.md 1.1-1.3, D-W03).

Every verb is one or a few C calls (`_lib`, ctypes over libomxcore_robot.so); Python adds types (pyarrow, NumPy, `Frames`),
defaults and docstrings, and computes only from native outputs. Tables come through the Arrow C Data Interface (F-235: zero
copy for INT, FLOAT, VECTOR and TEXT codes). The torch / DuckDB reference this replaces is the tests' oracle (tests/reference/robot_ref/).
"""
from __future__ import annotations

import builtins
import ctypes as C
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Sequence, Union

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from . import _lib
from .errors import ArgError, BudgetError, NoGPUError, NoIndexError, PluginNotFoundError, UnsupportedError, VersionError
from .hub import resolve
from .pixels import Frames, _parse_device

if TYPE_CHECKING:
    from .index import Index
    from .loader import Loader
    from .plugins import Embedder, NativePlugin

# The forms a verb takes for "some episodes": an index, a list of them, or a table with `episode_index` (an SQL result) or
# `episode` (a search result).
Episodes = Union[int, Sequence[int], np.ndarray, pa.Table, pa.RecordBatch]

READERS = ("lerobot", "mcap")            # built-in readers; reader plugins are the registry's (F-241/F-250: robot.plugins.list("reader"))
DECODERS = ("nvdec",)                    # the built-in decoder; decoder plugins are the registry's (F-240: robot.plugins.list("decoder"))
_NOT_V3 = re.compile(r"LeRobot \S+ is not v3")
_SIZE = re.compile(r"\s*(\d+(?:\.\d+)?)\s*([kmgt]?)i?b?\s*", re.I)


def parse_budget(budget) -> int | None:
    """Bytes from an int, or a string like "4G", "512M", "1.5GiB"; None stays None (the engine's own rule: 90% of the GPU's
    free memory). Also read from $OMXCORE_GPU_BUDGET when `budget` is None."""
    if budget is None:
        budget = os.environ.get("OMXCORE_GPU_BUDGET") or None
        if budget is None:
            return None
    if isinstance(budget, (int, np.integer)) and not isinstance(budget, bool):
        if budget <= 0:
            raise ArgError(f"gpu_budget {budget}: a positive number of bytes")
        return int(budget)
    m = _SIZE.fullmatch(str(budget))
    if not m:
        raise ArgError(f"gpu_budget `{budget}`: bytes, or a size like \"4G\" / \"512M\"")
    n = float(m.group(1)) * 1024 ** "_kmgt".index((m.group(2) or "_").lower())
    if n < 1:
        raise ArgError(f"gpu_budget `{budget}`: a positive size")
    return int(n)


def _resolve_device(device: str) -> str:
    """"auto" -> "cuda:0" ("metal:0" on a Mac) when the engine has a usable GPU, else "cpu"; "cuda" -> "cuda:0"; "cpu" stays."""
    d = "auto" if device is None else str(device).lower()
    if d == "auto":
        return _lib.gpu_label(0) if _lib.gpu_available() else "cpu"
    if _lib.METAL and d != "cpu":
        if d in ("gpu", "metal", "metal:0"):
            return "metal:0"
        raise ArgError(f"device `{device}`: \"auto\", \"cpu\" or \"gpu\" on a Mac")
    kind, idx = _parse_device(device)
    if kind == "cpu":
        return "cpu"
    if idx != 0:
        raise UnsupportedError(f"device `{device}`: the engine runs on its first GPU only (no omx_dataset_set_device yet, a "
                               "gap recorded under F-236)", hint="CUDA_VISIBLE_DEVICES=N picks the GPU the engine sees")
    return "cuda:0"


def open(source: str | os.PathLike, *, reader: str = "auto", options: dict[str, object] | str | None = None,
         revision: str | None = None, download: bool = True, device: str = "auto",
         gpu_budget: int | str | None = None) -> "Dataset":
    """Open a robot dataset where it sits: a local folder, a ROS 2 `.mcap` bag file, or a Hugging Face repo id
    (`"lerobot/svla_so100_pickplace"`), resolved from the Hugging Face cache, else downloaded once into it
    (`download=True`, through huggingface_hub).

    >>> ds = robot.open("lerobot/svla_so100_pickplace")
    >>> ds
    <Dataset lerobot/svla_so100_pickplace: so100, 30 fps, 50 episodes, 19631 frames, cameras observation.images.top, observation.images.wrist>
    >>> ds.sql("SELECT task, count(*) AS n FROM episodes GROUP BY task").to_pylist()
    [{'task': 'Pick up the cube and place it in the box.', 'n': 50}]
    >>> robot.open("lerobot/no_such_dataset", download=False)
    Traceback (most recent call last):
    omxcore.robot.errors.FileError: OMX_E_IO: ...

    `reader` (F-241 / F-250): "auto" (every registered reader's probe; the built-in LeRobot v3 reader claims a folder with
    meta/info.json, the built-in `"mcap"` reader claims `.mcap` bags and folders of `.mcap` bags, and Python reader plugins,
    plugins/aloha_hdf5 among them, are registered first), `"lerobot"`, `"mcap"`, or a reader plugin's name
    (`robot.plugins.list("reader")`). `options`: optional reader options dict or JSON string (for `"mcap"`: `fps`,
    `spine_topic`, `topics`, `feature_map`, `direction`, `tolerance_s`, `start_ns`, `end_ns`, `robot_type`, `task`).
    `device`: the default of every verb, "auto" (the GPU when the engine has one, else the CPU), "cpu", "cuda" / "cuda:0".
    `gpu_budget`: the most GPU memory one decode may hand back, in bytes or "4G" (default: $OMXCORE_GPU_BUDGET, else the
    engine's rule, 90% of the free memory). Raises FileError (missing, not cached and no download), FormatError / VersionError
    (not a LeRobot v3 dataset; a reader's tables missing a column), PluginNotFoundError (no reader of that name), PluginError
    (a reader breaking its contract).

    A reader plugin by name: `robot.open("data/aloha_sim_insertion", reader="aloha_hdf5")` (episode_*.hdf5 files,
    plugins/aloha_hdf5).
    """
    if not isinstance(reader, str) or not reader:
        raise ArgError(f"reader must be \"auto\" or a reader's name, not {reader!r}")
    budget = parse_budget(gpu_budget)
    dev = _resolve_device(device)
    root, repo = resolve(source, revision=revision, download_missing=download)
    if reader not in ("auto",) + READERS:
        from . import plugins
        try:
            plugins.get("reader", reader)          # a Python reader made and registered (or a native one found)
        except PluginNotFoundError as e:
            have = ", ".join(p.name for p in plugins.list("reader"))
            raise PluginNotFoundError(f"no reader `{reader}` (readers: {have}): {e.message}", hint=e.hint) from None
    elif reader == "auto" and not (Path(root) / "meta" / "info.json").is_file() \
            and not (Path(root).is_file() and Path(root).suffix.lower() == ".mcap"):
        from . import plugins
        plugins._scan_python()                     # the Python readers registered, so the engine's probe sees them
    try:
        h = _lib.Dataset(root, reader=None if reader == "auto" and not _lib.has_readers() else reader, options=options)
    except UnsupportedError as e:
        if not _NOT_V3.search(e.message):
            raise
        # the engine's OMX_E_UNSUPPORTED for a LeRobot version other than v3 is the VersionError this docstring names (also
        # the ValueError the reference reader raised): a subclass, so `except UnsupportedError` still catches it (F-243)
        raise VersionError(e.message, hint=e.hint) from None
    h.name = repo                                  # the engine's errors name the dataset `org/name`, not the snapshot's hash
    return Dataset(h, root=root, repo=repo, reader=h.reader, device=dev, gpu_budget=budget)


def _episode_list(episodes: Episodes) -> list[int]:
    """Episode indexes from a list / array, or a table with `episode_index` (an SQL result) or `episode` (a search result)."""
    if isinstance(episodes, (pa.Table, pa.RecordBatch)):
        for name in ("episode_index", "episode"):
            if name in episodes.column_names:
                return [int(e) for e in episodes.column(name).to_pylist()]
        raise ArgError(f"a table of episodes needs an `episode_index` or `episode` column, it has {episodes.column_names}")
    if isinstance(episodes, (int, np.integer)):
        return [int(episodes)]
    return [int(e) for e in episodes]


class Dataset:
    """A robot dataset opened by the engine (`robot.open`): its tables, SQL over them, decoded frames, search over an
    attached index, and export. A context manager; `close()` frees the handle and its video decoders, and any method of a
    closed dataset raises `ClosedError` (tables already returned stay valid: they hold the engine's memory themselves).

    In the examples of its members, `ds = robot.open("lerobot/svla_so100_pickplace")`.

    >>> with robot.open("lerobot/svla_so100_pickplace") as d:
    ...     px = d.decode(3, [0.0, 0.5])
    ...     print(px.shape, d.robot, d.fps)
    (2, 3, 480, 640) so100 30.0
    >>> d.closed
    True
    """

    def __init__(self, handle: "_lib.Dataset", *, root: Path, repo: str, reader: str, device: str, gpu_budget: int | None):
        self._h = handle
        self.root = Path(root)
        self.repo = repo
        self.reader = reader
        self.device = device
        self.gpu_budget = gpu_budget
        self._tables: dict = {}
        self._info = None
        self._index = None

    # --- lifetime --------------------------------------------------------------------------------------------------
    def close(self) -> None:
        """Free the native dataset (and its decoders). A second call does nothing; any other method then raises ClosedError.

        >>> d = robot.open("lerobot/svla_so100_pickplace")
        >>> d.close(); d.close()
        >>> d.episodes
        Traceback (most recent call last):
        omxcore.robot.errors.ClosedError: OMX_E_HANDLE: ...
        """
        self._h.close()
        self._tables.clear()
        self._index = None

    @property
    def closed(self) -> bool:
        """True once `close()` ran (or the `with` block ended)."""
        return self._h.closed

    def __enter__(self) -> "Dataset":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _live(self):
        self._h._live()                  # ClosedError once closed
        return self._h

    @property
    def native(self) -> "_lib.Dataset":
        """The `_lib.Dataset` handle underneath (power users: `frames_device`, `table_result`, `decoders_open`)."""
        return self._live()

    # --- facts -----------------------------------------------------------------------------------------------------
    @property
    def robot(self) -> str:
        """The robot type (LeRobot's `robot_type`; "unknown" without one): `ds.robot` is `'so100'`."""
        return self._live().robot

    @property
    def fps(self) -> float:
        """Frames a second (info.json's `fps`): `ds.fps` is `30.0`."""
        return self._live().fps

    @property
    def cameras(self) -> list[str]:
        """The cameras (video features) in info.json's order; `decode` and `embed` default to the first."""
        return self._live().cameras

    @property
    def info(self) -> dict:
        """The reader's info JSON (LeRobot: meta/info.json; a reader plugin's info object), from `omx_dataset_info_json`."""
        h = self._live()
        if self._info is None:
            text = h.info_json
            self._info = json.loads(text) if text else json.loads((self.root / "meta" / "info.json").read_text())
        return self._info

    def __repr__(self) -> str:
        if self.closed:
            return f"<Dataset {self.repo} (closed)>"
        h = self._h
        return (f"<Dataset {self.repo}: {h.robot}, {h.fps:g} fps, {h.episodes} episodes, {h.frame_count} frames, "
                f"cameras {', '.join(h.cameras)}>")

    # --- tables ----------------------------------------------------------------------------------------------------
    def table(self, name: str) -> pa.Table:
        """The engine's table `name` ("episodes", "frames", "tasks"; "moments" once an index is attached) as a pyarrow Table, zero copy (TEXT as dictionary
        columns: `.cast(pa.string())` for plain strings). Cached per dataset.

        >>> ds.table("tasks").column("task").cast(pa.string()).to_pylist()
        ['Pick up the cube and place it in the box.']
        >>> ds.table("frames").num_rows
        19631
        """
        h = self._live()
        if name not in self._tables:
            if name == "moments":
                if self._index is None:
                    raise NoIndexError(f"{self.repo}: no index attached: no table `moments`", hint="ds.use_index(path)")
                self._tables[name] = self._index.table.filter(pa.array(self._index_mine))     # what the engine registered
            else:
                self._tables[name] = h.table(name)
        return self._tables[name]

    @property
    def episodes(self) -> pa.Table:
        """One row per episode: `episode_index`, `length`, `task`, `seconds`, `robot` and the reader's columns."""
        return self.table("episodes")

    @property
    def frames(self) -> pa.Table:
        """One row per frame: `episode_index`, `frame_index`, `timestamp`, signals, and per camera `<camera>.file` /
        `<camera>.ts` (the video reference)."""
        return self.table("frames")

    @property
    def tasks(self) -> pa.Table:
        """`task_index`, `task`."""
        return self.table("tasks")

    def sql(self, query: str, *vectors: Sequence[float] | np.ndarray, dictionary: bool = False,
            device: str | None = None) -> pa.Table:
        """Run SQL over the dataset's tables (`episodes`, `frames`, `tasks`; `moments` with an index) in the engine; a pyarrow
        Table. Each `?` takes the next of `vectors` (float32 array-likes), e.g. nearest-k by `dot`:

        >>> ds.sql("SELECT task, count(*) AS n FROM episodes GROUP BY task").to_pylist()     # TEXT as plain strings
        [{'task': 'Pick up the cube and place it in the box.', 'n': 50}]
        >>> q = np.ones(6, np.float32)
        >>> ds.sql('SELECT "index", dot("observation.state", ?) AS s FROM frames ORDER BY s DESC LIMIT 2', q).column("index").to_pylist()
        [12265, 12250]

        Numbers, timestamps and vectors are the engine's own buffers (zero copy). TEXT comes back as plain `string` columns, so the
        table prints, compares and converts (`to_pylist`, `to_pandas`, `polars.from_arrow`) as text; `dictionary=True` keeps
        the engine's zero-copy dictionary columns (codes + words) instead. `device` (`"auto"`, `"cpu"`, `"gpu"` / `"cuda"`)
        selects CPU or GPU execution for GPU-capable SQL operators such as `ASOF JOIN`.
        """
        dev = device if device is not None else ("cpu" if self.device == "cpu" else "auto")
        t = self._live().sql(query, list(vectors) if vectors else None, device=dev)
        return t if dictionary else _plain_text(t)

    def windows(self, deltas: Sequence[float] | np.ndarray, *, columns: Sequence[str] | None = None,
                anchors: "pa.Table | pa.RecordBatch | None" = None, by: str | Sequence[str] | None = "episode_index",
                time: str = "timestamp", tolerance: float | None = None, direction: str = "nearest",
                dictionary: bool = False, device: str | None = None) -> pa.Table:
        """Gather observation / action horizon windows across `deltas` (offsets in seconds, e.g. `[-0.2, -0.1, 0.0]`) from
        `frames` via parallel binary search (`omx_dataset_windows`, F-249), clamping each target `t + delta` into its episode's
        `[ep_min, ep_max]` timestamp span as LeRobot's `delta_timestamps` does and marking clamped or out-of-tolerance steps
        with `is_pad=True`.

        >>> a = ds.sql("SELECT episode_index, timestamp FROM frames WHERE episode_index = 0 AND frame_index < 2")
        >>> w = ds.windows([-0.1, 0.0], columns=["action"], anchors=a)
        >>> w.num_rows, w.column("is_pad").to_pylist()
        (4, [True, False, True, False])

        Returns `N * len(deltas)` rows in `(anchor_row, step)` order, so any `VECTOR(D)` column's flat float32 values reshape
        directly to `(N, len(deltas), D)` with zero copy. `anchors` defaults to every row of `frames`; `columns` defaults to
        every non-`by` / non-`time` column of `frames`; `direction` defaults to `"nearest"` (matching LeRobot on `float32`
        frame timestamps; `"backward"` and `"forward"` are also supported); `tolerance` (seconds) flags matches farther than
        `tolerance` with `is_pad=True`.
        """
        dev = device if device is not None else ("cpu" if self.device == "cpu" else "auto")
        t = self._live().windows(deltas, columns=columns, anchors=anchors, by=by, time=time,
                                 tolerance=tolerance, direction=direction, device=dev)
        return t if dictionary else _plain_text(t)

    def episode(self, e: int) -> dict:
        """One row of `episodes` as a dict (KeyError for an episode the dataset does not have).

        >>> ep = ds.episode(3)
        >>> ep["length"], round(ep["seconds"], 2), ep["task"]
        (416, 13.87, 'Pick up the cube and place it in the box.')
        """
        ep = self.episodes
        i = pc.index(ep.column("episode_index"), int(e)).as_py()
        if i < 0:
            raise KeyError(f"{self.repo}: no episode {e}")
        return ep.slice(i, 1).to_pylist()[0]

    def episode_frames(self, e: int) -> pa.Table:
        """The `frames` rows of episode `e` (its frames in the table's order, every column), zero copy when the episode's
        rows are one run of the table (its `dataset_from_index` .. `dataset_to_index`, as LeRobot v3 stores them). KeyError
        for an episode the dataset does not have.

        >>> ds.episode_frames(3).num_rows
        416
        """
        r = self.episode(e)
        f = self.frames
        a, b = r.get("dataset_from_index"), r.get("dataset_to_index")
        if a is not None and b is not None and 0 <= a < b <= f.num_rows and "index" in f.column_names \
                and f.column("index")[a].as_py() == a and f.column("index")[b - 1].as_py() == b - 1:
            return f.slice(a, b - a)
        return f.filter(pc.equal(f.column("episode_index"), int(e)))

    def video_path(self, e: int, camera: str | None = None) -> Path:
        """The video file that holds episode `e`'s frames for `camera` (default the first camera), as the engine resolved it
        (the `<camera>.file` column of `frames`). KeyError for an unknown episode or camera; UnsupportedError for a dataset
        whose reader hands over decoded frames (no video files).

        >>> ds.video_path(3).relative_to(ds.root).as_posix()
        'videos/observation.images.top/chunk-000/file-000.mp4'
        """
        cams = self.cameras
        cam = camera or (cams[0] if cams else None)
        if cam not in cams:
            raise KeyError(f"{self.repo}: no camera {camera!r} (cameras: {', '.join(cams) or 'none'})")
        if self.reader == "lerobot" and "frames" not in self._tables:
            q_cam = cam.replace('"', '""')
            ep_r = self._live().sql(
                f'SELECT "videos/{q_cam}/chunk_index", "videos/{q_cam}/file_index", length '
                f"FROM episodes WHERE episode_index = {int(e)}"
            )
            if ep_r.num_rows == 0:
                raise KeyError(f"{self.repo}: no episode {e}")
            ci, fi, ln = ep_r.column(0)[0].as_py(), ep_r.column(1)[0].as_py(), ep_r.column(2)[0].as_py()
            if not ln:
                raise KeyError(f"{self.repo}: episode {e} has no frames")
            if ci is not None and fi is not None:
                tpl = self.info.get("video_path") or "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
                return self.root / tpl.format(video_key=cam, chunk_index=int(ci), file_index=int(fi))
        rows = self.episode_frames(e)
        col = f"{cam}.file"
        if col not in rows.column_names:
            raise UnsupportedError(f"{self.repo}: the {self.reader} reader hands over decoded frames: no video file for {cam}")
        if rows.num_rows == 0:
            raise KeyError(f"{self.repo}: episode {e} has no frames")
        return Path(rows.column(col)[0].as_py())

    def describe(self) -> dict:
        """What the dataset holds: repo, root, reader, robot, fps, episodes, frames, hours, cameras, tasks (text: episodes),
        license. Computed from the native tables (no `omx_dataset_describe` yet, a gap recorded under F-236); `license` from
        `info`. `repr(ds)` is its one-line form; `mx robot describe` prints the same keys.

        >>> d = ds.describe()
        >>> d["episodes"], d["frames"], d["hours"], d["tasks"]
        (50, 19631, 0.182, {'Pick up the cube and place it in the box.': 50})
        """
        h = self._live()
        ep = self.episodes
        tasks: dict = {}
        for t in ep.column("task").to_pylist():
            tasks[t] = tasks.get(t, 0) + 1
        return {"repo": self.repo, "root": str(self.root), "reader": self.reader, "robot": h.robot, "fps": h.fps,
                "episodes": ep.num_rows, "frames": h.frame_count,
                "hours": round(sum(ep.column("seconds").to_pylist()) / 3600, 3), "cameras": h.cameras, "tasks": tasks,
                "license": self.info.get("license")}

    # --- pixels ----------------------------------------------------------------------------------------------------
    def decode(self, episodes: Episodes | Sequence[tuple[int, float]], times: Sequence[float] | None = None, *,
               fps: float | None = None, camera: str | None = None, device: str | None = None, decoder: str = "auto") -> Frames:
        """Frames at moments of the dataset, uint8 (n, 3, H, W), in the order asked.

        >>> ds.decode(3).shape                         # every frame of episode 3 (as LeRobotDataset / torchcodec give it)
        (416, 3, 480, 640)
        >>> ds.decode(3, fps=5).shape                  # episode 3 sampled at 5 frames a second: 0, 0.2, 0.4, ... s
        (70, 3, 480, 640)
        >>> ds.decode(3, [0.0, 0.5])                   # episode 3 at 0 s and 0.5 s from its start
        <Frames (2, 3, 480, 640) uint8 on cuda:0>
        >>> ds.decode([3, 3, 7], [0.0, 0.5, 2.0]).shape               # one episode per time
        (3, 3, 480, 640)
        >>> ds.decode(ds.sql("SELECT episode_index, timestamp FROM frames WHERE frame_index % 100 = 0")).shape
        (220, 3, 480, 640)
        >>> ds.decode([(3, 0.0), (7, 2.0)], device="cpu")             # (episode, seconds) pairs, on the host
        <Frames (2, 3, 480, 640) uint8 on cpu>

        Times are seconds from the episode's start and clamp into it. `camera` defaults to `cameras[0]`. `device`
        (default: the dataset's) "cuda" gives device Frames (zero copy into torch / CuPy / JAX), "cpu" host Frames. Decoding
        runs on `decoder` (F-240): "auto" (NVDEC when this machine has it, else the best registered decoder plugin for the codec:
        plugins/dav1d decodes AV1 on the CPU), "nvdec", or a plugin's name ("dav1d"); every decoder gives the same frames. With
        no decoder that can run, NoGPUError (the hint names the plugin to build); an unknown name, PluginNotFoundError. Without a GPU the
        frames are decoded and converted on the CPU and returned on the host (`device="cuda"` then raises NoGPUError). Device
        frames larger than `gpu_budget`, or host frames larger than the memory available now, raise BudgetError before any
        work (`.max_frames` says how many fit: decode the episode in slices of times then).
        """
        h = self._live()
        if times is None and isinstance(episodes, (int, np.integer)) and not isinstance(episodes, bool):
            rows = self._episode_rows(int(episodes), fps)
        else:
            if fps is not None:
                raise ArgError("decode: fps= samples a whole episode: pass one episode and no times (decode(3, fps=5))")
            rows = _decode_rows(episodes, times)
        cam = h._camera(camera)                       # ArgError for a dataset without a camera
        if cam not in h.cameras:
            raise ArgError(f"no camera `{cam}`: the dataset has {h.cameras}")
        dev = _resolve_device(device) if device is not None else self.device
        with h.locked():                              # the decoder choice and the decode under one hold (threads share a Dataset)
            h.set_decoder(decoder or "auto")          # the engine checks the name (PluginNotFoundError) and picks for "auto"
            if dev != "cpu" and not _lib.gpu_available():
                raise NoGPUError(f"device `{dev}`: this machine has no GPU the engine can use", hint="decode with device=\"cpu\" "
                                 "(a decoder plugin does it: plugins/dav1d, or plugins/videotoolbox on a Mac)")
            if dev == "cpu" or _lib.METAL:            # a Mac's GPU converts the pictures too; only the host can hand them on (F-253)
                hh, ww = h.frame_size(cam, rows[0][0])
                _check_host_budget(len(rows), 3 * hh * ww, ww, hh)
                return Frames(h.frames_at(rows, cam))
            if self.gpu_budget is not None:
                hh, ww = h.frame_size(cam, rows[0][0])
                per = 3 * hh * ww
                if per * len(rows) > self.gpu_budget:
                    raise BudgetError(f"{len(rows)} frames of {ww}x{hh} need {per * len(rows)} bytes of GPU memory, over the "
                                      f"dataset's gpu_budget of {self.gpu_budget}", hint=f"decode at most "
                                      f"{self.gpu_budget // per} frames a call, or open with a larger gpu_budget",
                                      needed=per * len(rows), available=self.gpu_budget, max_frames=self.gpu_budget // per)
            return Frames(h.frames_device(rows, cam))


    def _episode_rows(self, e: int, fps: float | None) -> list[tuple[int, float]]:
        """(episode, seconds) rows for a whole episode: every frame's `timestamp` (the frames table), or every `1 / fps` s."""
        if fps is not None:
            if isinstance(fps, bool) or not isinstance(fps, (int, float, np.integer, np.floating)) or not (0 < float(fps) <= self.fps):
                raise ArgError(f"decode: fps={fps!r}: a number above 0 and at most the dataset's {self.fps:g}",
                               hint="leave fps out for every frame")
            ep_len = self._live().sql(f"SELECT length FROM episodes WHERE episode_index = {int(e)}")
            if ep_len.num_rows == 0:
                raise ArgError(f"decode: dataset `{self.repo}` has no episode {e}")
            length = ep_len.column(0)[0].as_py()
            if length is None or length <= 0:
                raise ArgError(f"decode: dataset `{self.repo}` has no episode {e}")
            n = max(1, int(np.ceil((length / self.fps) * float(fps) - 1e-9)))     # every k / fps inside the episode
            return [(e, k / float(fps)) for k in range(n)]
        fr = self.frames
        ep = fr.filter(pc.equal(fr.column("episode_index"), e))
        if ep.num_rows == 0:
            raise ArgError(f"decode: dataset `{self.repo}` has no episode {e}")
        ts = pc.cast(ep.column("timestamp"), pa.float64()).to_numpy()
        return [(e, float(t)) for t in ts]

    # --- embed (F-239: the pipeline in the engine) ------------------------------------------------------------------------
    def embed(self, embedder: "str | Embedder | NativePlugin", *, fps: float = 1.0, camera: str | None = None,
              episodes: Episodes | None = None, per_task: int = 0, batch: int = 256, device: str | None = None,
              into: "Index | None" = None, dataset: str | None = None) -> "Index":
        """Embed the dataset's moments with an embedder plugin, in the engine (`omx_dataset_embed`): every `1 / fps` seconds of
        each episode, decoded (NVDEC on the GPU, else a CPU decoder plugin such as plugins/dav1d) in batches of `batch` frames
        within the memory budget, handed to the plugin, its rows
        checked (width, finite, unit length when it says so) and kept. Returns the moments index (`robot.MomentIndex`) and
        attaches it (`ds.index`, SQL table `moments`, `ds.search`).

        >>> idx = ds.embed("meancolor", fps=1, episodes=range(8))      # a native plugin, by name (no model)
        >>> idx
        <Index 103 moments, 8 episodes, 48-d, omxcore/meancolor-grid4@1>
        >>> ds.search(like=3, k=3).column("episode").to_pylist()
        [1, 5, 2]

        `ds.embed("embeddinggemma", per_task=5)` runs a Python plugin the same way (its model on the GPU).

        `embedder`: a plugin name (`robot.plugins.get("embedder", name)`) or a plugin object (Python, or a NativePlugin).
        `episodes`: a list or a table with `episode_index` (default: all); `per_task`: at most this many of them per task.
        `device`: where the plugin reads the frames: "auto" (device frames when it declares `device_input`, else host),
        "cpu" or "cuda". `into`: an index to add to (the same model, else EmbedderMismatch), as `robot.embed` does over
        several datasets; `dataset`: the name the moments get (default: the repo id). `idx.stats[name]` holds frames,
        episodes, batches, decode_s, embed_s, wall_s. Raises PluginError (a plugin that fails or breaks its contract: no
        row is kept), EmbedderMismatch, BudgetError, NoGPUError (no decoder can run: neither NVDEC nor a CPU decoder plugin; or
        device "cuda" without a GPU). Threads may share a Dataset: its calls take turns.
        """
        from . import plugins as P
        from .index import Index
        h = self._live()
        obj = P.get("embedder", embedder) if isinstance(embedder, str) else embedder
        addr = P.descriptor(obj)
        L = _embed_lib()
        name = dataset or self.repo
        eps = None if episodes is None else np.ascontiguousarray(_episode_list(episodes), np.int64)
        if eps is not None and eps.size == 0:
            raise ArgError("embed: an empty list of episodes")
        if not (float(fps) > 0):                          # (0 in the C struct means the default: refused here, as asked)
            raise ArgError(f"embed: fps must be above 0, not {fps}")
        if int(batch) < 1:
            raise ArgError(f"embed: batch must be 1 .. 65,536 frames, not {batch}")
        if device is None:                                # a CPU dataset on a GPU machine asks for host frames; with no GPU every
            device = "cpu" if self.device == "cpu" and _lib.gpu_available() else "auto"   # frame is a host frame (AUTO says so)
        dev = _embed_device(device)
        opts = _EmbedOptions(C.sizeof(_EmbedOptions), float(fps), h._camera(camera).encode(),
                             eps.ctypes.data if eps is not None else None, 0 if eps is None else eps.size, int(per_task),
                             int(batch), dev, name.encode())
        st = _EmbedStats()
        if into is None:
            out = C.c_void_p()
            with h.locked() as hh:
                _lib._check(L.omx_dataset_embed(hh, addr, C.byref(opts), C.byref(out), C.byref(st)))
            idx = Index(_handle=out)
            idx.stats = {}
        else:
            idx = into
            with h.locked() as hh, idx._mutex:       # the dataset's lock first, then the index's (use_index takes them so too)
                cur = C.c_void_p(idx._live().value)
                _lib._check(L.omx_dataset_embed(hh, addr, C.byref(opts), C.byref(cur), C.byref(st)))
                idx._meta = None
            if getattr(idx, "stats", None) is None:
                idx.stats = {}
        idx.stats[name] = _stats(st)
        if name == self.repo:
            self.use_index(idx)
        return idx

    # --- search over an attached index (the native Index, F-237) -----------------------------------------------------
    @property
    def index(self) -> "Index | None":
        """The attached moments index (`robot.MomentIndex`), or None (`embed` and `use_index` attach one)."""
        self._live()
        return self._index

    def use_index(self, index: "str | os.PathLike | Index | pa.Table", *, dataset: str | None = None) -> "Dataset":
        """Attach a moments index for `search` and SQL: a path (Parquet saved by `MomentIndex.save` / the reference `Index.save`
        / `python -m omxcore.robot embed`), a `MomentIndex`, or the moments as a pyarrow Table. Its moments whose `dataset` is
        `dataset` (default: this dataset's repo id) are the ones this dataset searches, and become SQL table `moments`
        (`omx_dataset_attach_index`). Returns self.

        >>> path = ds.embed("meancolor", episodes=range(8)).save("pool.parquet")
        >>> ds.use_index(path).index
        <Index 103 moments, 8 episodes, 48-d, omxcore/meancolor-grid4@1>
        >>> q = ds.index.table.column("vector")[0].values.to_numpy()
        >>> ds.sql("SELECT episode, max(dot(vector, ?)) AS s FROM moments GROUP BY episode ORDER BY s DESC LIMIT 2", q).column("episode").to_pylist()
        [0, 1]
        """
        from .index import Index, _L
        h = self._live()
        if isinstance(index, Index):
            idx = index
        elif isinstance(index, pa.Table):
            import pyarrow.parquet as pq
            import tempfile
            with tempfile.TemporaryDirectory() as d:
                pq.write_table(index, Path(d) / "index.parquet")
                idx = Index.open(Path(d) / "index.parquet")
        else:
            idx = Index.open(index)
        name = dataset or self.repo
        with h.locked() as hh, idx._mutex:
            _lib._check(_L().omx_dataset_attach_index(hh, idx._live(), name.encode()))
        moments, group = idx._moments()
        mine = np.asarray(pc.equal(moments.column("dataset"), name).fill_null(False))
        eps, first = np.unique(group[mine], return_index=True)
        self._index, self._index_name, self._index_mine = idx, name, mine
        self._index_groups = group[mine][np.sort(first)]          # this dataset's episodes, by their first moment
        self._tables.pop("moments", None)
        return self

    def search(self, *, like: "int | tuple[str, int] | list | None" = None, phrase: str | None = None,
               vector: Sequence[float] | np.ndarray | None = None, where: "str | pc.Expression | np.ndarray | None" = None,
               k: int = 10, unit: str = "episode", embedder: "str | Embedder | None" = None,
               exclude_examples: bool = True) -> pa.Table:
        """Rank this dataset's episodes (or moments, `unit="moment"`) in the attached index, best first, as a pyarrow Table
        (dataset, episode, task, robot, score, row[, t]): `ds.index.search(...)` limited to this dataset.

        >>> _ = ds.embed("meancolor", episodes=range(8))                 # or ds.use_index("pool.parquet")
        >>> ds.search(like=3, where="seconds > 10 AND t < 4", k=3).column("episode").to_pylist()    # like episode 3 (left out)
        [1, 5, 2]
        >>> ds.search(like=3, k=2, unit="moment").column_names
        ['dataset', 'episode', 'task', 'robot', 'score', 'row', 't']

        Exactly one of `like` (an episode, or a list: their mean vector), `phrase` (text, embedded by `embedder` or the
        plugin the index records) or `vector`. `where`: SQL over the moments' columns (dataset, robot, episode, t, task,
        seconds), run by the engine's filter; or a pyarrow Expression, or a boolean mask (one a moment or one an episode of
        this dataset in the index). Ranking runs in the engine, on this dataset's device. NoIndexError when no index is
        attached.
        """
        self._live()
        if self._index is None:
            raise NoIndexError(f"{self.repo}: no index attached", hint="ds.use_index(path) (an index saved by "
                               "`python -m omxcore.robot embed`)")
        if like is not None:
            items = like if isinstance(like, list) else [like]
            pairs = []
            for x in items:
                if isinstance(x, tuple):
                    if x[0] != self._index_name:
                        raise ArgError(f"example {x}: this dataset's search takes episodes of `{self._index_name}`")
                    x = x[1]
                pairs.append((self._index_name, int(x)))
            like = pairs
        keep = self._index_mine
        if where is not None and not isinstance(where, (str, pc.Expression)):
            m = np.asarray(where)
            n_mom, n_ep = int(keep.sum()), len(self._index_groups)
            if m.dtype != np.bool_ or m.ndim != 1 or m.size not in (n_mom, n_ep):
                raise ArgError(f"where= as a mask is booleans, one a moment ({n_mom}) or an episode ({n_ep}) of "
                               f"`{self._index_name}`; got {m.dtype} {m.shape}")
            full = np.zeros(len(keep), bool)
            if m.size == n_mom:
                full[np.flatnonzero(keep)] = m
            else:
                _, group = self._index._moments()
                full = keep & np.isin(group, self._index_groups[m])
            keep, where = full, None
        return self._index.search(like=like, phrase=phrase, vector=vector, where=where, k=k, unit=unit, embedder=embedder,
                                  exclude_examples=exclude_examples, device="cpu" if self.device == "cpu" else "auto",
                                  keep=keep)

    # --- export ----------------------------------------------------------------------------------------------------
    def export(self, out: str | os.PathLike, *, episodes: Episodes | None = None,
               ranges: Iterable[tuple[int, float, float]] | None = None) -> Path:
        """Write a LeRobot v3 dataset that `lerobot` loads unchanged into folder `out` (new or empty), by the engine (F-229):
        `episodes` (a list, or a table with `episode_index` / `episode`: an SQL or search result), whole and renumbered
        0..n-1, or `ranges` [(episode, t0, t1), ...], each a new episode. Video is hard-linked or copied, never re-encoded.

        >>> ds.export("picked", episodes=[3, 7])
        PosixPath('picked')
        >>> robot.open("picked").episodes.column("length").to_pylist()
        [416, 351]
        >>> ds.export("moments", ranges=[(3, 1.0, 4.0)])                 # one new episode: 1 s .. 4 s of episode 3
        PosixPath('moments')

        An episode listed twice is an ArgError, as in the engine; only a search result (a table with `episode`, one row a
        moment) is reduced to each episode once, in order.
        """
        h = self._live()
        if (episodes is None) == (ranges is None):
            raise ArgError("export takes exactly one of episodes= and ranges=")
        if episodes is not None:
            if isinstance(episodes, (pa.Table, pa.RecordBatch)) and "dataset" in episodes.column_names:
                other = set(episodes.column("dataset").to_pylist()) - {self.repo}
                if other:
                    raise ArgError(f"the episodes table holds rows of other datasets ({sorted(other)}); export them from "
                                   "their own dataset")
            eps = _episode_list(episodes)
            if _is_search_table(episodes):
                eps = list(dict.fromkeys(eps))                     # a moments search names an episode once per moment
            if not eps:
                raise ArgError("export: no episodes to export (episodes= is empty)")
            return h.export(out, episodes=eps)
        ranges = list(ranges)
        if not ranges:
            raise ArgError("export: no ranges to export (ranges= is empty)")
        return h.export(out, ranges=ranges)

    # --- training loader (F-251) -----------------------------------------------------------------------------------
    def loader(
        self,
        *,
        batch_size: int = 32,
        cameras: Sequence[str] | str | None = None,
        delta_timestamps: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
        state: str | bool | None = True,
        action: str | bool | None = True,
        crop: tuple[int, int, int, int] | None = None,
        resize: tuple[int, int] | int | None = None,
        dtype: Any = "float32",
        mean: Sequence[float] | str | None = None,
        std: Sequence[float] | None = None,
        episodes: Episodes | None = None,
        where: str | None = None,
        shuffle: bool = False,
        seed: int = 0,
        drop_last: bool = False,
        prefetch: int = 2,
        tolerance: float | None = None,
        direction: str = "nearest",
        decoder: str | None = None,
        device: str | None = None,
        gpu_budget: int | str | None = None,
        output: str = "auto",
    ) -> "Loader":
        """Stream zero-copy GPU / CPU policy training batches directly from this dataset (`F-251`, `omx_loader`).

        Decodes unique frames per MP4 file in GOP order on an isolated `FrameDecoder` cache, fuses `crop + align_corners=False
        bilinear resize + (px / 255 - mean) / std` into contiguous `[B, T, 3, H, W]` `float32` or `bfloat16` tensors, expands
        `delta_timestamps` horizons for cameras, `state`, and `action` with LeRobot episode clamping and `pad_mask`, filters
        anchors via `episodes=` and SQL `where=`, permutes deterministically per `(seed, epoch)`, and prefetches `prefetch`
        batches ahead on a dedicated background pthread bounded by `gpu_budget` (`BudgetError`).

        >>> with ds.loader(batch_size=4, episodes=[0], delta_timestamps=[-0.1, 0.0], resize=(128, 128),
        ...                prefetch=0, output="numpy") as ldr:
        ...     b = ldr.next()
        ...     (b.frames.shape, b.state.shape[:2], b.action.shape[:2], b.pad_mask.shape)
        ((4, 2, 3, 128, 128), (4, 2), (4, 2), (4, 2))
        """
        from .loader import Loader
        return Loader(
            self,
            batch_size=batch_size,
            cameras=cameras,
            delta_timestamps=delta_timestamps,
            state=state,
            action=action,
            crop=crop,
            resize=resize,
            dtype=dtype,
            mean=mean,
            std=std,
            episodes=episodes,
            where=where,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
            prefetch=prefetch,
            tolerance=tolerance,
            direction=direction,
            decoder=decoder,
            device=device,
            gpu_budget=gpu_budget,
            output=output,
        )


# ---- the embed pipeline (F-239: omx_dataset_embed) ----------------------------------------------------------------------

class _EmbedOptions(C.Structure):
    _fields_ = [("size", C.c_int64), ("fps", C.c_double), ("camera", C.c_char_p), ("episodes", C.c_void_p),
                ("n_episodes", C.c_int64), ("per_task", C.c_int64), ("batch", C.c_int64), ("device", C.c_int64),
                ("dataset", C.c_char_p)]


class _EmbedStats(C.Structure):
    _fields_ = [("frames", C.c_int64), ("episodes", C.c_int64), ("batches", C.c_int64), ("decode_s", C.c_double),
                ("embed_s", C.c_double), ("wall_s", C.c_double), ("on_device", C.c_int64)]


# omx_embed_options.device: OMX_EMBED_DEVICE_AUTO 0 (a zeroed struct), _CPU 1, _GPU 2 (not the OMX_DEVICE_* values, F-239b)
_EMBED_DEVICES = {"auto": 0, "cpu": 1, "host": 1, "cuda": 2, "gpu": 2, "device": 2}


def _embed_lib():
    L = _lib.lib()
    if not hasattr(L, "omx_dataset_embed"):
        raise ImportError(f"{_lib.library_path()} has no omx_dataset_embed (built before F-239): rebuild it with "
                          "`pixi run bash scripts/build_robot_capi.sh`")
    f = L.omx_dataset_embed
    f.restype, f.argtypes = C.c_int32, [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]
    return L


def _embed_device(device) -> int:
    """Where the plugin reads frames: "auto" (device frames for a plugin that reads them, else host), "cpu" (host frames),
    "cuda" / "cuda:0" (device frames)."""
    if device is None:
        return _EMBED_DEVICES["auto"]
    d = str(device).lower()
    if d.startswith("cuda:"):
        _resolve_device(d)                                   # only the first GPU
        d = "cuda"
    if d not in _EMBED_DEVICES:
        raise ArgError(f"device `{device}`: \"auto\", \"cpu\" (host frames) or \"cuda\" (device frames)")
    return _EMBED_DEVICES[d]


def _stats(st: _EmbedStats) -> dict:
    return {"frames": int(st.frames), "episodes": int(st.episodes), "batches": int(st.batches),
            "decode_s": round(st.decode_s, 3), "embed_s": round(st.embed_s, 3), "wall_s": round(st.wall_s, 3),
            "on_device": bool(st.on_device)}


_DECODE_FORMS = ("decode(3) (every frame of episode 3), decode(3, fps=5), decode(3, [0.0, 0.5]) (an episode and seconds from "
                 "its start), decode([3, 3, 7], [0.0, 0.5, 2.0]) (one episode a time), decode([(3, 0.0), (7, 2.0)]) "
                 "((episode, seconds) pairs), or decode(table) (a table with episode_index and timestamp: an SQL result)")


def _episode_number(x) -> int:
    """An episode index: an int (or a NumPy integer), never a float or a bool (3.7 is not truncated to 3)."""
    if isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)):
        return int(x)
    raise ArgError(f"decode: episode {x!r} ({type(x).__name__}) is not an episode index (an int)", hint=_DECODE_FORMS)


def _plain_text(t: pa.Table) -> pa.Table:
    """`t` with its dictionary (TEXT) columns as plain strings; the other columns untouched (still the engine's buffers)."""
    for i, f in enumerate(t.schema):
        if pa.types.is_dictionary(f.type):
            t = t.set_column(i, pa.field(f.name, f.type.value_type, f.nullable, f.metadata),
                             t.column(i).cast(f.type.value_type))
    return t


def _is_search_table(episodes) -> bool:
    """A search result (one row a moment or an episode, column `episode`), not an SQL result (`episode_index`)."""
    return isinstance(episodes, (pa.Table, pa.RecordBatch)) and "episode_index" not in episodes.column_names


def _host_available() -> int | None:
    """Bytes of memory available now (Linux: MemAvailable), None when the OS does not say. Free pages alone (SC_AVPHYS_PAGES)
    leave out reclaimable cache and gave false BudgetErrors (F-236c review): no check rather than a wrong one."""
    try:
        with builtins.open("/proc/meminfo") as f:              # (`open` in this module is robot.open)
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _check_host_budget(n: int, per: int, w: int, h: int, copy: bool = False):
    """BudgetError before decoding `n` host frames of `per` bytes that would take more than 90% of the memory available."""
    avail = _host_available()
    if avail is None:
        return
    cap = int(avail * 0.9)
    if n * per > cap:
        raise BudgetError(f"{n} frames of {w}x{h} need {n * per} bytes of host memory, over the {cap} that can be used now",
                          hint=(f"copy at most {cap // per} frames at a time (slice the Frames), or keep them on the GPU (torch.from_dlpack)" if copy
                                else f"decode at most {cap // per} frames a call (slices of times), or sample with fps="),
                          needed=n * per, available=cap, max_frames=cap // per)


def _decode_rows(episodes, times) -> list[tuple[int, float]]:
    if isinstance(episodes, (float, np.floating, bool, np.bool_, str, bytes)) or episodes is None:
        raise ArgError(f"decode: episodes={episodes!r} ({type(episodes).__name__}) is not one of the accepted forms",
                       hint=_DECODE_FORMS)
    if times is None:
        if isinstance(episodes, (pa.Table, pa.RecordBatch)):
            missing = {"episode_index", "timestamp"} - set(episodes.column_names)
            if missing:
                raise ArgError(f"decode(table) needs columns episode_index and timestamp; missing {sorted(missing)}")
            e = episodes.column("episode_index").to_pylist()
            t = pc.cast(episodes.column("timestamp"), pa.float64()).to_pylist()
            rows = list(zip(e, t))
        else:
            try:
                rows = [(r[0], r[1]) for r in episodes]
            except (TypeError, IndexError, KeyError):
                raise ArgError(f"decode: without times, episodes is an episode, (episode, seconds) pairs or a table; got "
                               f"{episodes!r:.80}", hint=_DECODE_FORMS) from None
    elif isinstance(episodes, (int, np.integer)):
        rows = [(int(episodes), t) for t in np.asarray(times, np.float64).reshape(-1).tolist()]
    else:
        try:
            e = list(episodes)
        except TypeError:
            raise ArgError(f"decode: episodes={episodes!r:.80} is not one of the accepted forms", hint=_DECODE_FORMS) from None
        t = np.asarray(times, np.float64).reshape(-1).tolist()
        if len(e) != len(t):
            raise ArgError(f"{len(e)} episodes but {len(t)} times: one episode per time (or one episode for all)")
        rows = list(zip(e, t))
    if not rows:
        raise ArgError("no frames asked for")
    if any(r[0] is None or r[1] is None for r in rows):
        raise ArgError("a row without an episode or a time (NULL)")
    return [(_episode_number(e), float(t)) for e, t in rows]
