# Robotics v1 autopilot: stopped at M0 (2026-11-13)

**Goal:** search community LeRobot data by a typed phrase, then export (docs/goals/robotics/GOAL.md). **Got to:** M0 FAIL, as the contract says, so M1-M6 were not started.

```
M0 FAIL  p@10 {'frame': 0.35, 'clip': 0.36, 'episode': 0.31}, frames/s {'frame': 103.7, 'clip': 50.0, 'episode': 48.5}
```

## What was learned (150 episodes, 43 tasks: LIBERO x 40 simulated, SO-100 x 3 real; EmbeddingGemma 2 on one 3090)
| Query | Score | Bar |
|---|---|---|
| a typed phrase, best of 3 modes, top 10 moments | 0.36 | 0.6 |
| a typed phrase, per episode (R-precision) | 0.45 | |
| **one example clip, find the rest of its task** (R-precision) | **0.75** (real robots 0.9-1.0) | |
| **one labelled clip per task, sort the other 107 into 43 tasks** | **0.81** | |

- Phrases work when the objects are distinctive (mug into the microwave 1.0, sorting cubes 0.9) and fail between look-alike tasks in one scene (ketchup vs nine other "X into the basket" 0.0).
- Speed: 12 → 118 frames/s by embedding on the GPU at the model's smallest token budget (vectors equal within 0.0034 cosine). 100 hours at 1 fps: under an hour.

## Decisions worth a second look
1. D-R07: M0 stays FAIL; the by-example numbers are offered as a pivot, not used to pass.
2. D-R06: 70 vision tokens a frame (10x faster); phrase quality was not better at 280.
3. D-R04: the robotics environment has no modular (transformers pin), so robotics code talks to the engine through files and the `mx` binary.

## Run it
`pixi run -e robotics python scripts/robotics/m0_spike.py` (decode, embed, score; ~3 min) then `scripts/robotics/m0_by_example.py`.

## Next (the owner's call)
Change the hero from "type a phrase" to "show one clip, get every clip like it" (phrases kept as a rough first cut, then refine by example or with a few labels, as omxplorer's Learn from labels does), then resume M1.
