"""`robot.open` and the `Dataset` facade over the engine's C library (F-236, docs/design/robot-api.md 1.1-1.3, D-W03).

Every verb is one or a few C calls (`_lib`, ctypes over libomxcore_robot.so); Python adds types (pyarrow, NumPy, `Frames`),
defaults and docstrings, and computes only from native outputs. Tables come through the Arrow C Data Interface (F-235: zero
copy for INT, FLOAT, VECTOR and TEXT codes). The torch / DuckDB reference this replaces is `robot/_ref/` (the oracle).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from . import _lib
from .errors import ArgError, BudgetError, NoGPUError, NoIndexError, PluginNotFoundError, UnsupportedError
from .hub import resolve
from .pixels import Frames, _parse_device

READERS = ("lerobot",)                   # the built-in reader; reader plugins arrive with F-238 / F-241
DECODERS = ("nvdec",)                    # the built-in decoder; decoder plugins arrive with F-240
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
    """"auto" -> "cuda:0" when the engine has a usable GPU, else "cpu"; "cuda" -> "cuda:0"; "cpu" stays."""
    if device is None or str(device).lower() == "auto":
        return "cuda:0" if _lib.gpu_available() else "cpu"
    kind, idx = _parse_device(device)
    if kind == "cpu":
        return "cpu"
    if idx != 0:
        raise UnsupportedError(f"device `{device}`: the engine runs on its first GPU only (no omx_dataset_set_device yet, a "
                               "gap recorded under F-236)", hint="CUDA_VISIBLE_DEVICES=N picks the GPU the engine sees")
    return "cuda:0"


def open(source, *, reader: str = "auto", revision: str | None = None, download: bool = True, device: str = "auto",
         gpu_budget: int | str | None = None) -> "Dataset":
    """Open a robot dataset where it sits: a local folder, or a Hugging Face repo id (`"lerobot/svla_so100_pickplace"`),
    resolved from the Hugging Face cache, else downloaded once into it (`download=True`, through huggingface_hub).

    Example:
        ds = robot.open("lerobot/svla_so100_pickplace")
        ds.sql("SELECT task, count(*) AS n FROM episodes GROUP BY task")

    `reader`: "auto" or "lerobot" (LeRobot v3, built in). `device`: the default of every verb, "auto" (the GPU when the
    engine has one, else the CPU), "cpu", "cuda" / "cuda:0". `gpu_budget`: the most GPU memory one decode may hand back, in
    bytes or "4G" (default: $OMXCORE_GPU_BUDGET, else the engine's rule, 90% of the free memory). Raises FileError (missing,
    not cached and no download), FormatError / VersionError (not a LeRobot v3 dataset), PluginNotFoundError (another reader).
    """
    if reader not in ("auto",) + READERS:
        raise PluginNotFoundError(f"no reader `{reader}`: the built-in reader is `lerobot` (reader plugins: F-238 / F-241)")
    budget = parse_budget(gpu_budget)
    dev = _resolve_device(device)
    root, repo = resolve(source, revision=revision, download_missing=download)
    return Dataset(_lib.Dataset(root), root=root, repo=repo, reader="lerobot", device=dev, gpu_budget=budget)


def _episode_list(episodes) -> list[int]:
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

    Example:
        with robot.open("lerobot/svla_so100_pickplace") as ds:
            px = ds.decode(3, [0.0, 0.5])          # Frames (2, 3, 480, 640)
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
    def close(self):
        """Free the native dataset (and its decoders). A second call does nothing."""
        self._h.close()
        self._tables.clear()
        self._index = None

    @property
    def closed(self) -> bool:
        return self._h.closed

    def __enter__(self) -> "Dataset":
        return self

    def __exit__(self, *exc):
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
        return self._live().robot

    @property
    def fps(self) -> float:
        return self._live().fps

    @property
    def cameras(self) -> list[str]:
        return self._live().cameras

    @property
    def info(self) -> dict:
        """The reader's info JSON (LeRobot: meta/info.json). Read by Python until the C library returns it
        (`omx_dataset_info_json`, a gap recorded under F-236)."""
        self._live()
        if self._info is None:
            self._info = json.loads((self.root / "meta" / "info.json").read_text())
        return self._info

    def __repr__(self) -> str:
        if self.closed:
            return f"<Dataset {self.repo} (closed)>"
        h = self._h
        return (f"<Dataset {self.repo}: {h.robot}, {h.fps:g} fps, {h.episodes} episodes, {h.frame_count} frames, "
                f"cameras {', '.join(h.cameras)}>")

    # --- tables ----------------------------------------------------------------------------------------------------
    def table(self, name: str) -> pa.Table:
        """The engine's table `name` ("episodes", "frames", "tasks") as a pyarrow Table, zero copy (TEXT as dictionary
        columns: `.cast(pa.string())` for plain strings). Cached per dataset."""
        h = self._live()
        if name not in self._tables:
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

    def sql(self, query: str, *vectors) -> pa.Table:
        """Run SQL over the dataset's tables (`episodes`, `frames`, `tasks`) in the engine; a pyarrow Table, zero copy.
        Each `?` takes the next of `vectors` (float32 array-likes), e.g. nearest-k by `dot`:

            ds.sql('SELECT "index", dot("observation.state", ?) AS s FROM frames ORDER BY s DESC LIMIT 5', q)
        """
        return self._live().sql(query, list(vectors) if vectors else None)

    def episode(self, e: int) -> dict:
        """One row of `episodes` as a dict (KeyError for an episode the dataset does not have)."""
        ep = self.episodes
        i = pc.index(ep.column("episode_index"), int(e)).as_py()
        if i < 0:
            raise KeyError(f"{self.repo}: no episode {e}")
        return ep.slice(i, 1).to_pylist()[0]

    def describe(self) -> dict:
        """What the dataset holds: repo, root, reader, robot, fps, episodes, frames, hours, cameras, tasks (text: episodes),
        license. Computed from the native tables (no `omx_dataset_describe` yet, a gap recorded under F-236); `license` from
        `info`."""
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
    def decode(self, episodes, times: Sequence[float] | None = None, *, camera: str | None = None, device: str | None = None,
               decoder: str = "auto") -> Frames:
        """Frames at moments of the dataset, uint8 (n, 3, H, W), in the order asked.

            ds.decode(3, [0.0, 0.5])                       # episode 3 at 0 s and 0.5 s from its start
            ds.decode([3, 3, 7], [0.0, 0.5, 2.0])          # one episode per time
            ds.decode(ds.sql("SELECT episode_index, timestamp FROM frames WHERE frame_index % 100 = 0"))
            ds.decode([(3, 0.0), (7, 2.0)])                # (episode, seconds) pairs

        Times are seconds from the episode's start and clamp into it. `camera` defaults to `cameras[0]`. `device`
        (default: the dataset's) "cuda" gives device Frames (zero copy into torch / CuPy / JAX), "cpu" host Frames. Decoding
        runs on NVDEC either way (`decoder`: "auto" / "nvdec"); without it, NoGPUError (CPU decoders: F-240). Device frames
        larger than `gpu_budget` raise BudgetError before any work.
        """
        h = self._live()
        if decoder not in ("auto",) + DECODERS:
            raise PluginNotFoundError(f"no decoder `{decoder}`: the built-in decoder is `nvdec` (decoder plugins: F-240)")
        rows = _decode_rows(episodes, times)
        cam = camera or h.cameras[0]
        if cam not in h.cameras:
            raise ArgError(f"no camera `{cam}`: the dataset has {h.cameras}")
        dev = _resolve_device(device) if device is not None else self.device
        if not _lib.nvdec_available():
            raise NoGPUError("video decode needs NVIDIA's decoder (NVDEC), which this machine does not have",
                             hint="a CPU decoder plugin (plugins/dav1d) arrives with F-240")
        if dev == "cpu":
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

    # --- search over an attached index (a bridge until the native Index, F-237) --------------------------------------
    def use_index(self, index, *, dataset: str | None = None) -> "Dataset":
        """Attach a moments index (a Parquet file saved by `Index.save` / `python -m omxcore.robot embed`, or its pyarrow
        table) for `search`: its rows whose `dataset` is `dataset` (default: this dataset's repo). Returns self."""
        from .moments import Moments
        self._live()
        self._index = Moments.load(index, dataset or self.repo, gpu=self.device != "cpu")
        return self

    def search(self, *, like=None, phrase: str | None = None, vector=None, where=None, k: int = 10, unit: str = "episode",
               embedder=None, exclude_examples: bool = True) -> pa.Table:
        """Rank this dataset's episodes (or moments, `unit="moment"`) in the attached index, best first, as a pyarrow Table
        (dataset, episode, task, robot, score, row[, t]).

            ds.use_index("build/robotics/index.parquet")
            ds.search(like=3, where="seconds > 10", k=5)       # episodes like episode 3 (its examples left out)

        Exactly one of `like` (an episode, or a list: their mean vector), `phrase` (text, embedded by `embedder` or the
        plugin the index records) or `vector`. `where`: SQL over the episodes' columns (episode, task, seconds, robot,
        dataset), run by the engine; or a pyarrow Expression / boolean mask over the unit's rows. Ranking runs in the
        engine (`VectorIndex`). NoIndexError when no index is attached.
        """
        self._live()
        if self._index is None:
            raise NoIndexError(f"{self.repo}: no index attached", hint="ds.use_index(path) (an index saved by "
                               "`python -m omxcore.robot embed`)")
        return self._index.search(self, like=like, phrase=phrase, vector=vector, where=where, k=k, unit=unit,
                                  embedder=embedder, exclude_examples=exclude_examples)

    # --- export ----------------------------------------------------------------------------------------------------
    def export(self, out, *, episodes=None, ranges: Iterable[tuple[int, float, float]] | None = None) -> Path:
        """Write a LeRobot v3 dataset that `lerobot` loads unchanged into folder `out` (new or empty), by the engine (F-229):
        `episodes` (a list, or a table with `episode_index` / `episode`: an SQL or search result), whole and renumbered
        0..n-1, or `ranges` [(episode, t0, t1), ...], each a new episode. Video is hard-linked or copied, never re-encoded.

            ds.export("out/picked", episodes=[3, 7])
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
            eps = list(dict.fromkeys(_episode_list(episodes)))     # a moments search names an episode once per moment
            return h.export(out, episodes=eps)
        return h.export(out, ranges=list(ranges))


def _decode_rows(episodes, times) -> list[tuple[int, float]]:
    if times is None:
        if isinstance(episodes, (pa.Table, pa.RecordBatch)):
            missing = {"episode_index", "timestamp"} - set(episodes.column_names)
            if missing:
                raise ArgError(f"decode(table) needs columns episode_index and timestamp; missing {sorted(missing)}")
            e = episodes.column("episode_index").to_pylist()
            t = pc.cast(episodes.column("timestamp"), pa.float64()).to_pylist()
            rows = list(zip(e, t))
        elif isinstance(episodes, (int, np.integer)):
            raise ArgError("decode(episode, times): the times (seconds from the episode's start) are missing")
        else:
            rows = [(r[0], r[1]) for r in episodes]
    elif isinstance(episodes, (int, np.integer)):
        rows = [(int(episodes), t) for t in np.asarray(times, np.float64).reshape(-1).tolist()]
    else:
        e = list(episodes)
        t = np.asarray(times, np.float64).reshape(-1).tolist()
        if len(e) != len(t):
            raise ArgError(f"{len(e)} episodes but {len(t)} times: one episode per time (or one episode for all)")
        rows = list(zip(e, t))
    if not rows:
        raise ArgError("no frames asked for")
    if any(r[0] is None or r[1] is None for r in rows):
        raise ArgError("a row without an episode or a time (NULL)")
    return [(int(e), float(t)) for e, t in rows]
