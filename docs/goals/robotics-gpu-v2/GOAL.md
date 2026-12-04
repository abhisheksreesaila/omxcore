# GOAL: Robotics v2 & GPU Unlock — Waves 3 & 4 (autopilot, owner asleep)

Owner, 2026-12-04 ~00:38: "I am sleeping go on autopilot" (continuing approved `docs/briefs/robotics-gpu-v2.md`).
Waves 1 (`F-244`, `F-245`, `F-248`) and 2 (`F-249`, `F-250`) are committed and reviewed on `main`.

## End goal
Complete the Linux + NVIDIA half of **Robotics v2 & GPU Unlock** (`F-251` zero-copy GPU training `DataLoader`, `F-252` resident GPU session & MCP server `mx serve`, and Linux/NVIDIA GPU `FLOAT` / register-private SQL kernel unlock from Wave 4), each verified by `scripts/check_robotics_v2.sh` and an independent `claude-sonnet-5-5` review, leaving only M4-hardware-dependent tickets (`F-253` VideoToolbox, `F-213` Metal shared storage, M4 half of `F-215`) for when the owner is back at the Mac.

## Milestones
- **M1 · `F-251` Zero-Copy GPU Training `DataLoader` (`omx_loader`, `ds.loader`):**
  Fused GPU/CPU `crop + align_corners=False bilinear resize + normalize` (`float32` and IEEE-754 RNE `bfloat16`), GOP-batched background `pthread` ring prefetcher on an isolated `FrameDecoder` cache, episode-clamped `delta_timestamps` horizons with `pad_mask` / `<key>_is_pad`, SQL `where` over `frames`/`episodes`/`tasks`/`moments`, deterministic `(seed, epoch)` SplitMix64 permutation, zero-copy DLPack / PyTorch CUDA handoff within `gpu_budget`, item-for-item parity with a reference PyTorch dataset on SO-100 fixtures, and Sonnet review PASS.
- **M2 · `F-252` Resident GPU Session Daemon & MCP Server (`mx serve`):**
  Zero-Python `mx serve [--mcp | --jsonl | --socket PATH]` keeping `Catalog`, `ViewCache`, `DeviceTable`s (bounded by `--gpu-budget` with LRU eviction), `MomentIndex`, and open `Dataset` decoder pools resident in process & VRAM across JSON-RPC 2.0 / MCP stdio and UNIX-domain-socket tool calls (`sql`, `explain`, `schema`, `robot_describe`, `robot_sql`, `robot_search`, `robot_decode`, `evict`, `stats`), verified end-to-end on CPU & GPU with Sonnet review PASS.
- **M3 · Wave 4 Linux/NVIDIA GPU `FLOAT` & Thread-Private Register SQL Kernels (`F-215` Linux/GPU slice):**
  Lift the GPU SQL executor's integer/decimal-only gate so `FLOAT` (`float64` and `F32_COLUMN` `float32`) columns, predicates, expressions, and `SUM`/`AVG`/`MIN`/`MAX`/`COUNT` aggregates execute natively on the GPU with expression registers in thread-private registers (`InlineArray` instead of shared memory), verified bit-for-bit / `1e-9` against CPU & DuckDB on single-threaded unit slices with Sonnet review PASS.

## Done means
`bash scripts/check_robotics_v2.sh` prints `PASS` for every milestone (`static`, `M1`, `M2`, `M3`), `claude-sonnet-5-5` review passes each ticket, and `docs/goals/robotics-gpu-v2/report.md` summarizes results, a 30-second demo, and key decisions.

## Out of bounds (Thermal / PSU & Repo Guardrails)
- **NEVER** run benchmarks (`scripts/bench/*`, `night_bench.sh`), parallel `pytest -n` sweeps (always `-n0` in default env), concurrent Mojo builds (run `build_robot_capi.sh` and `build_mx.sh` strictly sequentially), full `pixi run mojo-test`, or GPU stress loops.
- No pushes, deploys, paid services, sign-ups, secrets, or edits outside `/home/abhisheksreesaila/Projects/mxframe`.
- Commit directly to `main` after each milestone's checker + review pass (`Ship: direct`).

## Assumptions
- `F-253` (`VideoToolbox` Obj-C plugin) and `F-213` (Apple Metal shared-memory buffer wrapping) require macOS / M4 hardware to compile and verify (`docs/plan.md` explicitly notes "when back at the Mac"), so they remain untouched `[todo]` rather than shipping uncompiled stubs.
- Budget: 80 turns max; stop cleanly with `report.md` if hit.
