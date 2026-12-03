"""Hugging Face repo ids -> dataset folders (F-236, docs/design/robot-api.md 1.2, D-W11).

A repo id already in the Hugging Face cache resolves without any network and without importing huggingface_hub (the cache
layout: `<cache>/datasets--<org>--<name>/refs/<revision>` holds a commit, `snapshots/<commit>/` the files). One that is not
there is downloaded by `huggingface_hub.snapshot_download` (meta, data and videos), imported only then. The C library and
`mx` never download (they resolve cached ids only, `omx_resolve_hf`, a C gap recorded under F-236 in docs/plan.md).

    from omxcore.robot.hub import resolve
    root, repo = resolve("lerobot/svla_so100_pickplace")      # (Path to the snapshot, "lerobot/svla_so100_pickplace")
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from .errors import FileError

_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
_REV = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./-]{0,255}")
PATTERNS = ["meta/**", "data/**", "videos/**"]


def is_repo_id(source: str) -> bool:
    """`org/name` with Hugging Face's characters, and no `..` (a relative folder like `out/set` that does not exist is
    also of this shape: `resolve` tries the folder first)."""
    return bool(_REPO.fullmatch(source)) and ".." not in source


def cache_dir() -> Path:
    """The hub cache huggingface_hub uses: $HF_HUB_CACHE, else $HF_HOME/hub, else ~/.cache/huggingface/hub."""
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def cached(repo_id: str, revision: str | None = None) -> Path | None:
    """The cached snapshot folder of dataset `repo_id` at `revision` (a branch, tag or commit; default `main`) when it holds
    `meta/info.json`, else None. Reads only the cache's refs and folder names."""
    if not is_repo_id(repo_id):
        return None
    rev = revision or "main"
    if not _REV.fullmatch(rev) or ".." in rev:
        return None
    org, name = repo_id.split("/")
    base = cache_dir() / f"datasets--{org}--{name}"
    ref = base / "refs" / rev
    commit = ref.read_text().strip() if ref.is_file() else rev
    if "/" in commit or not commit:
        return None
    snap = base / "snapshots" / commit
    return snap if (snap / "meta" / "info.json").is_file() else None


def download(repo_id: str, revision: str | None = None) -> Path:
    """Fetch the dataset's meta, data and videos into the Hugging Face cache (once) and return the snapshot folder."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise FileError(f"`{repo_id}` is not in the Hugging Face cache and huggingface_hub is not installed",
                        hint="`pixi add --pypi huggingface_hub`, or download it once: `huggingface-cli download "
                        f"--repo-type dataset {repo_id}`") from e
    try:
        return Path(snapshot_download(repo_id, repo_type="dataset", revision=revision, allow_patterns=PATTERNS))
    except Exception as e:                 # offline, no such repo, gated: one error type, the hub's words kept
        raise FileError(f"could not download `{repo_id}` from the Hugging Face hub: {type(e).__name__}: {e}",
                        hint="check the repo id and the network (or HF_HUB_OFFLINE), or pass a local folder") from e


def repo_of_folder(folder) -> str:
    """The name a dataset folder goes by: `org/name` for a Hugging Face snapshot (`.../datasets--org--name/snapshots/<commit>`,
    as given or once links are resolved), else the folder's own name (F-236c: never the snapshot's commit hash)."""
    p = Path(os.fspath(folder)).expanduser()
    for q in (p, p.resolve()):
        if q.parent.name == "snapshots" and q.parent.parent.name.startswith("datasets--"):
            org, sep, name = q.parent.parent.name[len("datasets--"):].partition("--")
            if sep and is_repo_id(f"{org}/{name}"):
                return f"{org}/{name}"
    return p.name or str(p)


def resolve(source, revision: str | None = None, download_missing: bool = True) -> tuple[Path, str]:
    """(folder, repo name) for a local folder or a repo id. A folder wins over a repo id of the same spelling; a folder's
    repo name is `org/name` when it is a Hugging Face snapshot, else its own name (`repo_of_folder`). Raises FileError when
    neither exists (and, for a repo id, `download_missing` is False or the download fails)."""
    p = Path(os.fspath(source)).expanduser()
    if p.is_dir():
        return p, repo_of_folder(p)
    if p.is_file():
        return p, p.name or str(p)
    s = os.fspath(source)
    if not isinstance(s, str) or not is_repo_id(s):
        raise FileError(f"`{s}` is not a folder (nor a Hugging Face repo id `org/name`)")
    snap = cached(s, revision)
    if snap is not None:
        return snap, s
    if not download_missing:
        raise FileError(f"`{s}` is not in the Hugging Face cache ({cache_dir()})",
                        hint=f"`python -c 'import omxcore.robot as r; r.open(\"{s}\")'` or `huggingface-cli download "
                        f"--repo-type dataset {s}`")
    return download(s, revision), s
