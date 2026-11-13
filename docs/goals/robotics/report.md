# Robotics v1: the demo slice, done (2026-11-13)

**Goal:** search community LeRobot data, then export a training set (docs/goals/robotics/GOAL.md, amended by the owner the same day: D-R08 / D-R09).
**Got to:** M1-M5 PASS. M0 stays FAIL as recorded (typed phrases); the hero is now **search by example**. M6, the benchmark against today's stack, is after the films.

```
M0 FAIL (not gating, D-R08)  p@10 phrase 0.36 (bar 0.6)
M1 PASS  open where it sits: tables equal pyarrow and SQL over the same files
M2 PASS  GPU decode (NVDEC, AV1) equals an independent CPU decode within 3/255; 1,591 frames/s at 640x480
M3 PASS  GPU search equals a NumPy brute force (ties, filters); the pool answers in < 1 s; by example R-precision 0.744
M4 PASS  export loads in lerobot 0.7; frames, actions and tasks equal lerobot's read of the source, bit for bit
M5 PASS  Python verbs + CLI (`python -m omxcore.robot`, JSON): search -> export -> lerobot loads it
M6 FAIL (not gating, D-R08)  not run yet
```

## The numbers for the films (one RTX 3090)
| | |
|---|---|
| Pool | 1,851 episodes, 8.3 h, 43 tasks, 4 datasets (LIBERO sim Panda 7.6 h; three real SO-100 sets 0.7 h), 29,124 moments |
| Decode on the GPU | 26,581 LIBERO frames in 7.7 s (3,450 frames/s); 6x the CPU (283) on 640x480 AV1 |
| Embed (EmbeddingGemma 2, 70 tokens a frame) | 122 frames/s; the whole pool in 4 min |
| One clip -> every clip like it | **0.744** R-precision over all 1,851 episodes (real robots 0.9-1.0); ranked in ~1 ms (41 ms with a robot filter) |
| A few clips -> more like these | 3 picked drawer clips -> 24 of 24 top results the same task |
| A typed phrase | 66 ms; a rough first cut (0.36 p@10): good on distinctive objects, weak between look-alike tasks |
| Export 9 episodes | 672 ms, no re-encode; `LeRobotDataset(root=...)` loads it |

## Run it
- Demo: `pixi run -e robotics python scripts/robotics/demo_server.py --pregen`, open http://localhost:8765.
- Pool (once, ~5 min): `pixi run -e robotics bash scripts/robotics/build_index.sh`.
- Checks: `pixi run -e robotics python scripts/check_robotics.py`.
- CLI: `python -m omxcore.robot search --index build/robotics/index.parquet --like lerobot/libero:7 --where "robot = 'panda'" --json`, then `export lerobot/libero --from-search hits.json --out my_set`.

## Shot list (weekend)
1. The pain, 10 s: hours of robot video, task strings missing or wrong, scrubbing by hand.
2. The pool: 1,851 episodes from Hugging Face opened where they sit; the beacon shows 8.3 h on one 3090.
3. Real SO-100 filter, click one sorting clip: the strip fills with the same task, "21 of 24", ranked in milliseconds.
4. Pick three drawer clips, "More like these": 24 of 24.
5. Export: the toast says lerobot loads it; cut to a notebook running `LeRobotDataset(root=...)`.
6. Honest close: typing a phrase is a rough first cut; showing one clip is the hero.

## Decisions worth a second look
1. D-R08: the hero is search by example; M0 stays FAIL in the record.
2. D-R09: the verbs are Python (pyarrow + torch) in `omxcore.robot`, not Mojo kernels yet; they are the contract the Mojo versions must equal.
3. D-R11: export hard-links whole source video files instead of cutting clips (exact frames, seconds to write; costs disk when not on the same filesystem).

## Not done
- M6, the side-by-side benchmark against LeRobot + Polars + torchcodec scripts.
- The `mx robot` CLI in Mojo; the omxplorer UI (a later goal, with that project's session).
- The reviewer subagent is not installed in this session, so no independent review ran; the tests and the live demo are the proof.
