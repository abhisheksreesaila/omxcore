# GOAL: omxcore, world class for robot data (autopilot, owner asleep)

Owner, 2026-11-14 ~01:00: "I am sleeping now, I agree with you, run on autopilot and make it world class." Agreed plan: finish the core loop, then prove "fastest" head to head, then close the gaps the benchmark shows. The claim "fastest and best" is made only when the numbers back it (owner, 2026-11-13).

## Milestones (each: tests pass + `pixi run mojo-test` passes + an independent reviewer PASS before it counts)
- W1 · F-227 review fixes: paths from info.json cannot escape the dataset folder, symlinked folders are not followed, decoders capped (LRU) and budget-checked before opening, NUL in JSON refused, columns matched by name, nits. (Interrupted work saved: ~/.cache/f227-fixes-partial.patch.)
- W2 · F-229 native export: LeRobot v3 written by the engine (Mojo, C, Python), lerobot 0.7 loads it, frames / actions / tasks equal the source bit for bit; whole episodes and a moments (time range) form.
- W3 · F-231 `mx robot describe | search | export --json` and query-vector parameters for `mx sql`.
- W4 · F-232 head to head (docs/plan.md F-232): decode vs DALI / torchcodec / PyAV; search vs FAISS (GPU flat) / LanceDB; SQL vs DuckDB / Polars; the fused path vs the best assembled stack; numbers in docs/bench/robotics/ with setup, answers checked equal.
- W5 · (owner, 2026-11-14: "don't get entangled in benchmarking and speed... if it's close to the best, move on") W4 is one measurement pass, not a tuning loop. Only a result more than 2x slower than the best competitor gets a ticket now; anything closer is recorded and left for later speed work.
- W6 · Easy to use: one obvious Python entry point (`import omxcore.robot as robot; ds = robot.open(...)`; `ds.sql`, `ds.frames`, `ds.search`, `ds.export`), the same verbs in C and `mx robot`, clear errors, sensible defaults (device auto, budgets), typed signatures and docstrings; a 10-line quick start that works from a fresh checkout.
- W7 · Modular code: the robot pieces as separable engine modules with small public surfaces (reader, video, vectors, export, C interface), no Python-only paths the native API lacks; dead reference code moved to tests or examples.
- W8 · Plugin model: embedders (exists), plus dataset readers (LeRobot built in; a documented reader interface so ROS 2 bag / MCAP / HDF5 / RLDS readers plug in) and video decoders (NVDEC built in; CPU / VideoToolbox as plugins), discovered the same way; one example plugin of each.
- W9 · Documentation: a robotics section on the docs site (concepts, quick starts in Python / C / SQL, the plugin guide, the C API reference generated or checked against the header, limits and errors), every example tested.

## Out of bounds
No pushes, deploys, paid services, sign-ups or secrets; nothing outside this repo, the HF cache and the pixi envs; no deleting data; omxplorer / omxqua repos untouched. Packages only through pixi (robotics env for DALI / FAISS / LanceDB). Commit to main after review (Ship: direct).

## Decisions and journal
docs/goals/engine-world-class/decisions.md (one line a fork) and journal.md beside this file. The morning report: docs/goals/engine-world-class/report.md.
