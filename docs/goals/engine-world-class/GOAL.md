# GOAL: omxcore, world class for robot data (autopilot, owner asleep)

Owner, 2026-11-14 ~01:00: "I am sleeping now, I agree with you, run on autopilot and make it world class." Agreed plan: finish the core loop, then prove "fastest" head to head, then close the gaps the benchmark shows. The claim "fastest and best" is made only when the numbers back it (owner, 2026-11-13).

## Milestones (each: tests pass + `pixi run mojo-test` passes + an independent reviewer PASS before it counts)
- W1 · F-227 review fixes: paths from info.json cannot escape the dataset folder, symlinked folders are not followed, decoders capped (LRU) and budget-checked before opening, NUL in JSON refused, columns matched by name, nits. (Interrupted work saved: ~/.cache/f227-fixes-partial.patch.)
- W2 · F-229 native export: LeRobot v3 written by the engine (Mojo, C, Python), lerobot 0.7 loads it, frames / actions / tasks equal the source bit for bit; whole episodes and a moments (time range) form.
- W3 · F-231 `mx robot describe | search | export --json` and query-vector parameters for `mx sql`.
- W4 · F-232 head to head (docs/plan.md F-232): decode vs DALI / torchcodec / PyAV; search vs FAISS (GPU flat) / LanceDB; SQL vs DuckDB / Polars; the fused path vs the best assembled stack; numbers in docs/bench/robotics/ with setup, answers checked equal.
- W5 · Every test W4 shows we lose: a ticket, then the fix, re-measured.

## Out of bounds
No pushes, deploys, paid services, sign-ups or secrets; nothing outside this repo, the HF cache and the pixi envs; no deleting data; omxplorer / omxqua repos untouched. Packages only through pixi (robotics env for DALI / FAISS / LanceDB). Commit to main after review (Ship: direct).

## Decisions and journal
docs/goals/engine-world-class/decisions.md (one line a fork) and journal.md beside this file. The morning report: docs/goals/engine-world-class/report.md.
