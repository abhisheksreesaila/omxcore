# GOAL: robotics v1, search robot data by meaning and export training sets (autopilot)

**End goal (owner, 2026-11-13, docs/briefs/robotics.md approved: "yes, and yes, go on autopilot"):** a robot-learning engineer opens community LeRobot v3 datasets where they sit, finds the moments that match a typed phrase (mixed with ordinary filters) in under a second on the 3090, and exports them as a LeRobot v3 dataset `lerobot` trains on; the engine (omxcore) owns the data (docs/adr/0001-engine-owns-multimodal-data.md).

## Amendment (owner, 2026-11-13, D-R08 / D-R09)
Hero changed to search by example (one clip → every clip like it), phrases kept as a rough first cut. M0 stays FAIL as recorded and is now informational; the demo slice is M1-M5 below as written, except: the verbs live in Python (`omxcore.robot`), the CLI is `python -m omxcore.robot`, M3's search adds query-by-example, and M6 comes after the films. Done for today: M1-M5 PASS, a demo page over the embedded pool, and the report.

## Milestones (each proved by `pixi run -e robotics python scripts/check_robotics.py`)
- **M0 Spike: do embeddings find the moments?** EmbeddingGemma 2 on the 3090 over ≥ 50 episodes from ≥ 3 open-licence LeRobot datasets with ≥ 10 distinct tasks; 10 phrases written before any embedding is looked at (paraphrases of real tasks, never the task string itself), frame mode and clip mode; precision@10 (a hit = the moment's episode has the phrase's task) and frames/s recorded. PASS: one mode reaches mean p@10 ≥ 0.6, and that mode is chosen in docs/goals/robotics/decisions.md. FAIL stops the build and is reported (the brief's riskiest assumption).
- **M1 Open where it sits:** `omxcore.robot.open_lerobot(path_or_repo)` reads a LeRobot v3 dataset's Parquet and meta without copying it: an episodes table, a frames table with a video reference column (file, timestamp per camera). SQL over it equals pyarrow on the same files (tests/test_robot_open.py).
- **M2 Frames on the GPU:** frames for a selection of (episode, timestamp) decode on the GPU (NVDEC, AV1) into a torch tensor; equal to a CPU decode of the same frames within a mean absolute difference ≤ 3/255; frames/s recorded (tests/test_robot_frames.py).
- **M3 Search in the engine:** a vector column (fixed-width float, 768) and a nearest-k operator that runs with WHERE filters on the GPU; ids equal a NumPy brute-force top-k (ties by row id); a phrase over the whole embedded pool answers in < 1 s end to end, warm (tests/test_robot_search.py).
- **M4 Export:** the chosen moments are written as a LeRobot v3 dataset (Parquet + MP4); `lerobot`'s LeRobotDataset loads it and its frames equal the source frames within M2's tolerance (tests/test_robot_export.py).
- **M5 Verbs for people and agents:** Python `describe`, `search`, `frames`, `export`, and `mx robot search ... --json` / `mx robot export ...` on the CLI (an agent tool); tests over a real dataset (tests/test_robot_verbs.py).
- **M6 Side by side:** the whole flow (open, embed, search, export) timed against today's stack (LeRobot + Polars + torchcodec scripts) on the same machine and data, answers equal; the ratio reported as it is (build/robotics/m6/bench.json).

## Done means
`scripts/check_robotics.py` prints PASS for M0–M6, and docs/goals/robotics/report.md has the numbers, the commands and the three decisions most worth a second look.

## Out of bounds
No deploys, no paid services or sign-ups, no secrets, no pushing (commit to main only), nothing outside this repo and the Hugging Face cache; the omxcode / omxplorer repos are not touched (the UI joins in a later goal, with that project's session); the M4 Mac is not used; `pip install` never (pixi only); data on disk ≤ 100 GB (159 GB free on 2026-11-13).

## Assumptions (instead of asking)
- Datasets: lerobot/libero (40 tasks, MIT/Apache, simulated) for the ground truth of M0, plus real SO-100 sets (lerobot/svla_so100_pickplace, _sorting, _stacking, Apache 2.0); more community sets for the 100-hour pool in M6. DROID is out (owner's pick).
- Every dataset found is AV1 video; the 3090 (Ampere) has AV1 decode in NVDEC.
- The Python environment for models and decoding is a separate pixi environment `robotics` (torch, transformers, sentence-transformers, video decode), so the engine's default environment is unchanged.
- Model inference runs in bfloat16 (the model card: never float16).

## Budget
80 turns per run; the run stops early on an M0 FAIL.
