"""Write chosen episodes as a LeRobot v3 dataset that `lerobot` loads unchanged (robotics goal M4).

D-R11: video files are kept byte for byte (hard-linked, else copied) at their original chunk/file paths, and each exported
episode keeps its original (file, from_timestamp, to_timestamp), so frames are exactly the source's and no clip is
re-encoded. Data rows are renumbered (episode_index 0..n-1, a contiguous `index`) into one Parquet file; numeric stats are
computed from the exported rows, image stats are the source's. Per-episode stats columns follow lerobot's layout in info.json's
feature order (its edit / merge tools read them): numeric features list<double> (count list<int64>), cameras copied from the
source episode's row of meta/episodes when it has them ((C, 1, 1) lists; F-229 review).
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from omxcore.robot.errors import ArgError


def _link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src.resolve(), dst)
    except OSError:
        shutil.copy2(src.resolve(), dst)


def _stats(col: pa.ChunkedArray) -> dict:
    a = col.combine_chunks()
    if pa.types.is_list(a.type) or pa.types.is_fixed_size_list(a.type):
        x = np.stack(a.to_numpy(zero_copy_only=False)).astype(np.float64)
    else:
        x = a.to_numpy(zero_copy_only=False).astype(np.float64)[:, None]
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(), "std": x.std(0).tolist(),
            "count": [len(x)]}


def _camera_episode_stats(ds, episodes) -> dict:
    """{episode: {"stats/<camera>/<stat>": value}} from the source's episodes files, {} when a file lacks one of them."""
    names = [f"stats/{c}/{s}" for c in ds.cameras for s in ("min", "max", "mean", "std", "count")]
    files = sorted((ds.root / "meta/episodes").rglob("*.parquet"))
    if not names or not files or any(not set(names) <= set(pq.read_schema(f).names) for f in files):
        return {}
    t = pa.concat_tables([pq.read_table(f, columns=["episode_index"] + names) for f in files])
    row = {e: i for i, e in enumerate(t.column("episode_index").to_pylist())}
    if any(e not in row for e in episodes):
        return {}
    return {e: {n: t.column(n)[row[e]].as_py() for n in names} for e in episodes}


def export(ds, episodes, out, repo_id: str | None = None) -> Path:
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    episodes = [int(e) for e in episodes]
    if not episodes:
        raise ArgError("no episodes to export")
    if len(set(episodes)) != len(episodes):
        raise ArgError("an episode is listed twice")
    (out / "meta/episodes/chunk-000").mkdir(parents=True, exist_ok=True)
    (out / "data/chunk-000").mkdir(parents=True, exist_ok=True)

    src_cols = pq.read_schema(ds.data_files()[0]).names
    parts, ep_rows, start = [], [], 0
    for new, e in enumerate(episodes):
        f = ds.episode_frames(e).select(src_cols).sort_by("frame_index")
        n = f.num_rows
        f = f.set_column(f.schema.get_field_index("episode_index"), "episode_index", pa.array(np.full(n, new, np.int64)))
        f = f.set_column(f.schema.get_field_index("index"), "index", pa.array(np.arange(start, start + n, dtype=np.int64)))
        parts.append(f)
        r = ds.episode(e)
        row = {"episode_index": new, "tasks": [r["task"]], "length": n,
               "data/chunk_index": 0, "data/file_index": 0, "dataset_from_index": start, "dataset_to_index": start + n,
               "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0}
        for cam in ds.cameras:
            for k in ("chunk_index", "file_index", "from_timestamp", "to_timestamp"):
                row[f"videos/{cam}/{k}"] = r[f"videos/{cam}/{k}"]
            _link(ds.video_path(cam, r[f"videos/{cam}/chunk_index"], r[f"videos/{cam}/file_index"]),
                  out / ds.info["video_path"].format(video_key=cam, chunk_index=r[f"videos/{cam}/chunk_index"],
                                                     file_index=r[f"videos/{cam}/file_index"]))
        ep_rows.append(row)
        start += n
    data = pa.concat_tables(parts).replace_schema_metadata(None)
    pq.write_table(data, out / "data/chunk-000/file-000.parquet")

    # per-episode stats columns, as lerobot writes them (numeric features from the rows)
    numeric = [k for k, v in ds.info["features"].items() if v.get("dtype") not in ("video", "image", "string") and k in data.column_names]
    cam_stats = _camera_episode_stats(ds, episodes)
    for e, row, part in zip(episodes, ep_rows, parts):
        for k, v in ds.info["features"].items():
            if v.get("dtype") == "video" and cam_stats and f"stats/{k}/mean" in cam_stats[e]:
                for s in ("min", "max", "mean", "std", "count"):
                    row[f"stats/{k}/{s}"] = cam_stats[e][f"stats/{k}/{s}"]
            elif k in numeric:
                for s, x in _stats(part[k]).items():
                    row[f"stats/{k}/{s}"] = x
    pq.write_table(pa.Table.from_pylist(ep_rows), out / "meta/episodes/chunk-000/file-000.parquet")
    shutil.copy2(ds.root / "meta/tasks.parquet", out / "meta/tasks.parquet")

    src_stats = json.loads((ds.root / "meta/stats.json").read_text()) if (ds.root / "meta/stats.json").exists() else {}
    stats = {k: v for k, v in src_stats.items() if k in ds.cameras}
    stats.update({k: _stats(data[k]) for k in numeric})
    (out / "meta/stats.json").write_text(json.dumps(stats, indent=2))

    info = dict(ds.info)
    info.update(total_episodes=len(episodes), total_frames=data.num_rows, splits={"train": f"0:{len(episodes)}"})
    info["data_files_size_in_mb"] = info.get("data_files_size_in_mb", 100)
    info["video_files_size_in_mb"] = info.get("video_files_size_in_mb", 500)
    info["exported_from"] = {"repo": ds.repo, "episodes": episodes, "by": "omxcore.robot.export"}
    (out / "meta/info.json").write_text(json.dumps(info, indent=2))
    return out
