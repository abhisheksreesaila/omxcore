#!/usr/bin/env bash
# The omxcore robot quick start on the command line (docs/design/robot-api.md section 0), through `mx robot` only:
# describe a LeRobot v3 dataset, SQL over its tables, decode frames, embed, find the episodes most like episode 3, export them.
#
#   pixi run robot-quickstart-sh [OUT]          builds mx, the library and meancolor, then runs this
#   bash examples/robot/quickstart.sh OUT [MX]  OUT a new folder (frames.npy, idx.parquet, hits.json, picked/); MX the binary
#
# The dataset is a cached Hugging Face repo id (mx resolves the cache; it never downloads: `huggingface-cli download
# --repo-type dataset lerobot/svla_so100_pickplace` or `python -c 'import omxcore.robot as r; r.open("lerobot/svla_so100_pickplace")'`).
# Every answer is one JSON object on stdout. tests/test_robot_examples.py runs it.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="${1:?usage: quickstart.sh OUT [MX]}"
mx="${2:-$here/../../build/mx}"
ds=lerobot/svla_so100_pickplace
mkdir -p "$out"

"$mx" robot describe "$ds"
"$mx" robot sql "$ds" "SELECT task, count(*) AS n FROM episodes GROUP BY task"
"$mx" robot decode "$ds" --episode 3 --times 0,0.5,1 --out "$out/frames.npy"
"$mx" robot embed "$ds" --embedder meancolor --fps 1 --out "$out/idx.parquet"     # mx runs native embedders only
"$mx" robot search "$out/idx.parquet" --like "$ds:3" --where "seconds > 10" -k 5 > "$out/hits.json"
cat "$out/hits.json"
"$mx" robot export "$ds" --from-search "$out/hits.json" --out "$out/picked"
