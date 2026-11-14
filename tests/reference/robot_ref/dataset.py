"""Open a LeRobot v3 dataset where it sits (robotics goal M1): tables over its Parquet, video as a reference column.

Nothing is copied: the Parquet files are memory-mapped, and video stays in its MP4 files. Each frame row carries, per
camera, the video file it lives in and its time in that file (`<camera>.file`, `<camera>.ts`), so pixels are decoded only
when a query asks for them (`omxcore.robot.frames`).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from omxcore.robot.errors import FileError, VersionError


@dataclass
class Dataset:
    """A LeRobot v3 dataset opened in place. `episodes` and `frames` are Arrow tables; `tasks` maps task_index to text."""
    root: Path
    repo: str
    info: dict
    episodes: pa.Table
    tasks: dict
    cameras: list
    _frames: pa.Table | None = field(default=None, repr=False)

    @property
    def fps(self) -> float:
        return float(self.info["fps"])

    @property
    def robot(self) -> str:
        return self.info.get("robot_type") or "unknown"

    def video_path(self, camera: str, chunk: int, file: int) -> Path:
        return self.root / self.info["video_path"].format(video_key=camera, chunk_index=chunk, file_index=file)

    def data_files(self) -> list:
        return sorted((self.root / "data").rglob("*.parquet"))

    @property
    def frames(self) -> pa.Table:
        """Every frame row of the data Parquet, plus `<camera>.file` and `<camera>.ts` for each camera."""
        if self._frames is None:
            t = pq.read_table(self.data_files(), memory_map=True)
            self._frames = _add_video_refs(self, t)
        return self._frames

    def episode(self, e: int) -> dict:
        i = pc.index(self.episodes["episode_index"], e).as_py()
        if i < 0:
            raise KeyError(f"{self.repo}: no episode {e}")
        return self.episodes.slice(i, 1).to_pylist()[0]

    def episode_frames(self, e: int) -> pa.Table:
        r = self.episode(e)
        f = self.frames
        return f.slice(r["dataset_from_index"], r["dataset_to_index"] - r["dataset_from_index"]) \
            if _contiguous(f, r) else f.filter(pc.equal(f["episode_index"], e))

    def task_of(self, e: int) -> str:
        r = self.episode(e)
        return r["task"]


def _contiguous(f: pa.Table, r: dict) -> bool:
    a, b = r["dataset_from_index"], r["dataset_to_index"]
    if b > f.num_rows or b <= a:
        return False
    idx = f["index"]
    return idx[a].as_py() == a and idx[b - 1].as_py() == b - 1


def _add_video_refs(ds: Dataset, t: pa.Table) -> pa.Table:
    ep = ds.episodes
    pos = pc.index_in(t["episode_index"], ep["episode_index"])
    for cam in ds.cameras:
        files = pa.array([str(ds.video_path(cam, c, f)) for c, f in
                          zip(ep[f"videos/{cam}/chunk_index"].to_pylist(), ep[f"videos/{cam}/file_index"].to_pylist())])
        t = t.append_column(f"{cam}.file", pc.take(files, pos))
        start = pc.take(ep[f"videos/{cam}/from_timestamp"], pos)
        t = t.append_column(f"{cam}.ts", pc.add(pc.cast(t["timestamp"], pa.float64()), pc.cast(start, pa.float64())))
    return t


def open_lerobot(path_or_repo: str | Path, videos: bool = True, revision: str | None = None) -> Dataset:
    """Open a LeRobot v3 dataset from a local folder or a Hugging Face repo id (fetched into the HF cache once)."""
    p = Path(path_or_repo).expanduser()
    if p.is_dir():
        root, repo = p, p.name
    else:
        from huggingface_hub import snapshot_download
        repo = str(path_or_repo)
        pats = ["meta/**", "data/**"] + (["videos/**"] if videos else [])
        root = Path(snapshot_download(repo, repo_type="dataset", revision=revision, allow_patterns=pats))
    if not (root / "meta/info.json").is_file():          # a missing file is OMX_E_IO, as the C reader says
        raise FileError(f"`{root}` has no meta/info.json: not a LeRobot dataset")
    info = json.loads((root / "meta/info.json").read_text())
    if not str(info.get("codebase_version", "")).startswith("v3"):
        raise VersionError(f"{repo}: LeRobot {info.get('codebase_version')} is not v3",
                               hint="convert it with LeRobot's v2.1 -> v3.0 script "
                               "(lerobot.datasets.v30.convert_dataset_v21_to_v30)")
    tt = pq.read_table(root / "meta/tasks.parquet")
    name_col = "task" if "task" in tt.column_names else "__index_level_0__"
    tasks = dict(zip(tt["task_index"].to_pylist(), tt[name_col].to_pylist()))
    ep = pq.read_table(sorted((root / "meta/episodes").rglob("*.parquet")), memory_map=True)
    keep = [c for c in ep.column_names if not c.startswith("stats/")]
    ep = ep.select(keep).sort_by("episode_index")
    cameras = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    ds = Dataset(root=root, repo=repo, info=info, episodes=ep, tasks=tasks, cameras=cameras)
    # one task per episode (the first frame's), as text: LIBERO's episode meta has no `tasks` column
    first = pq.read_table(ds.data_files(), columns=["episode_index", "task_index"], memory_map=True) \
        .group_by("episode_index").aggregate([("task_index", "min")])
    m = dict(zip(first["episode_index"].to_pylist(), first["task_index_min"].to_pylist()))
    ds.episodes = ep.append_column("task", pa.array([tasks[m[e]] for e in ep["episode_index"].to_pylist()]))
    ds.episodes = ds.episodes.append_column("seconds", pc.divide(pc.cast(ep["length"], pa.float64()), ds.fps))
    return ds


def describe(ds) -> dict:
    """The reference describe: repo, robot, fps, episodes, frames, hours, cameras, tasks (text: episode count), license."""
    ep = ds.episodes
    tasks = {}
    for t in ep["task"].to_pylist():
        tasks[t] = tasks.get(t, 0) + 1
    return {"repo": ds.repo, "robot": ds.robot, "fps": ds.fps, "episodes": ep.num_rows,
            "frames": int(ds.info.get("total_frames", 0)), "hours": round(sum(ep["seconds"].to_pylist()) / 3600, 3),
            "cameras": ds.cameras, "tasks": tasks, "license": ds.info.get("license")}
