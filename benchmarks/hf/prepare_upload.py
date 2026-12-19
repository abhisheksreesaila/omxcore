#!/usr/bin/env python3
"""Stage the omxcore Hugging Face benchmark dataset directory and compute SHA256SUMS.

Does NOT upload anything unless `--upload <ORG>/<REPO>` is explicitly passed.

Usage:
    pixi run python benchmarks/hf/prepare_upload.py --stage-dir build/hf-stage
    # Optional (once ready and logged in via `hf auth login`):
    pixi run python benchmarks/hf/prepare_upload.py --stage-dir build/hf-stage --upload <ORG>/omxcore-benchmarks
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

TABLES = ("customer", "lineitem", "nation", "orders", "part", "partsupp", "region", "supplier")
HERE = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-cache", type=Path, default=Path.home() / ".cache" / "omxcore-gate")
    ap.add_argument("--stage-dir", type=Path, default=HERE.parents[1] / "build" / "hf-stage")
    ap.add_argument("--scales", nargs="+", default=["sf1", "sf10"], choices=["sf1", "sf10"])
    ap.add_argument("--org", default="omxlabs", help="Hugging Face org name to substitute into README.md")
    ap.add_argument("--upload", default="", help="If set (e.g. omxlabs/omxcore-benchmarks), upload staged folder to HF Hub")
    args = ap.parse_args()

    stage = args.stage_dir.expanduser().resolve()
    stage.mkdir(parents=True, exist_ok=True)

    readme = (HERE / "README.md").read_text()
    org_name = args.upload.split("/", 1)[0] if "/" in args.upload else args.org
    readme = readme.replace("<ORG>", org_name)
    (stage / "README.md").write_text(readme)
    shutil.copy2(HERE / "reproduce.py", stage / "reproduce.py")
    shutil.copy2(HERE / "queries.json", stage / "queries.json")

    sums_lines: list[str] = []
    for scale in args.scales:
        src = args.gate_cache.expanduser().resolve() / f"tpch_{scale}"
        if not (src / "lineitem.parquet").is_file():
            raise SystemExit(f"Missing {src / 'lineitem.parquet'}; generate first with scripts/gate_common.py")
        dst = stage / f"tpch-{scale}"
        dst.mkdir(parents=True, exist_ok=True)
        for t in TABLES:
            s_file = src / f"{t}.parquet"
            d_file = dst / f"{t}.parquet"
            if d_file.exists() or d_file.is_symlink():
                d_file.unlink()
            # Symlink avoids duplicating 3.6 GiB locally (huggingface_hub dereferences symlinks on upload)
            d_file.symlink_to(s_file)
            digest = sha256_file(s_file)
            sums_lines.append(f"{digest}  tpch-{scale}/{t}.parquet")
            print(f"  {digest[:12]}  tpch-{scale}/{t}.parquet")

    (stage / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n")
    print(f"\nStaged Hugging Face dataset kit at: {stage}")

    if args.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo_id=args.upload, repo_type="dataset", exist_ok=True)
        api.upload_folder(
            folder_path=str(stage),
            repo_id=args.upload,
            repo_type="dataset",
            commit_message="Upload omxcore SF1 + SF10 reproducible benchmark kit",
        )
        print(f"Uploaded to https://huggingface.co/datasets/{args.upload}")
    else:
        print(
            "Next step (when ready to publish on Hugging Face):\n"
            f"  hf upload {org_name}/omxcore-benchmarks {stage} --repo-type dataset"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
