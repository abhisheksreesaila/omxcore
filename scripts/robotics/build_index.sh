#!/usr/bin/env bash
# The demo pool (robotics goal, D-R08): every episode of LIBERO and the three SO-100 sets, 1 frame a second, into
# build/robotics/index.parquet. Run: pixi run -e robotics bash scripts/robotics/build_index.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
python -c "import sys; sys.path.insert(0, 'scripts/robotics'); import omx, runpy; sys.argv = ['omxcore.robot'] + sys.argv[1:]; runpy.run_module('omxcore.robot', run_name='__main__')" \
  embed lerobot/libero lerobot/svla_so100_pickplace lerobot/svla_so100_sorting lerobot/svla_so100_stacking \
  --fps 1 --out build/robotics/index.parquet --json | tee build/robotics/index.json
