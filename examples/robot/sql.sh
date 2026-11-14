#!/usr/bin/env bash
# SQL over a robot dataset on the command line, vectors included (the robotics docs' SQL quick start): `pixi run robot-sql-sh`.
#
#   bash examples/robot/sql.sh OUT [MX]          OUT a new folder (idx.parquet); MX the binary (default build/mx)
#
# `--param v1,v2,...` (or `--vector q.f32`) binds the next `?` to a float32 vector; `--index idx.parquet` adds the table
# `moments`. Every answer is one JSON object on stdout. tests/test_robot_examples.py runs it and checks what it prints
# against examples/robot/output/sql.sh.txt.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="${1:?usage: sql.sh OUT [MX]}"
mx="${2:-$here/../../build/mx}"
ds=lerobot/svla_so100_pickplace
mkdir -p "$out"

"$mx" robot sql "$ds" "SELECT episode_index, length, seconds FROM episodes ORDER BY length DESC LIMIT 3"
"$mx" robot sql "$ds" 'SELECT episode_index, frame_index, dot("observation.state", ?) AS s FROM frames ORDER BY s DESC LIMIT 3' \
  --param 0,0,0,0,0,1
"$mx" robot embed "$ds" --embedder meancolor --fps 1 --out "$out/idx.parquet" > /dev/null
"$mx" robot sql "$ds" "SELECT episode, count(*) AS moments FROM moments GROUP BY episode ORDER BY moments DESC LIMIT 3" \
  --index "$out/idx.parquet"
