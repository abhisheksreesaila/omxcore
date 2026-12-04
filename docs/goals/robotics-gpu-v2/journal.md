# Journal — Robotics v2 & GPU Unlock Autopilot (`docs/goals/robotics-gpu-v2`)

## 2026-12-04 ~00:38 — Autopilot start (M1: `F-251`)
- Waves 1 (`bb8b3a9`, `3d6b5f4`, `7cc6dc2`) and 2 (`48f5112`, `53cb88f`) are complete and reviewed on `main`.
- `F-251` Mojo (`convert.mojo`, `loader.mojo`), C ABI (`include/omxcore_robot.h`, `mojo/capi/omxcore_robot.mojo`), Python (`robot/loader.py`, `robot/_lib.py`, `robot/dataset.py`, `robot/__init__.py`), and docs (`docs/design/robot-api.md`, `docs/c-api.md`) written; static checks (`check_list_lifetimes.py`, `check_robot_layers.py`, `check_robot_surface.py`) all exit 0.
- Initial `build_robot_capi.sh` surfaced 4 small Mojo syntax/type items (`UInt32(x.to_bits())` in `convert.mojo`, top-level `_get_or_expand_horizon` instead of nested closure, explicit column-wise `Table` clone for subquery `WHERE`, and `SqlResult.take_table()`); fixed all 4. Proceeding with sequential `build_robot_capi.sh` and `tests/test_f251_loader.py`.

## 2026-12-04 ~02:11 — Milestone 1 (`F-251`) complete & reviewed (`PASS`)
- Rebuilt `docs/site/robotics-c-api.html` via `pixi run python scripts/build_robotics_docs.py` (`tests/test_site_robotics.py` 29/29 passed; `--check` added to `scripts/check_robotics_v2.sh`).
- Sonnet Round 1 review caught a sticky worker-error consumer deadlock on `cv_cons`, `iter(loader)` epoch advancement when `shuffle=True`, `O(N)` `perm` copy under mutex, `OWN_FRAMES` raw `Dataset*` lifetime when `ds.close()` precedes `ldr.close()`, and extreme `deltas * 1e9` cast saturation. Fixed all items (`ArcPointer[OwnSource]`, `_PrefetchRing.sticky_err`, `[start, end)` batch slice copy, saturating nanosecond cast, consumer-owned `DeviceContext` in `omx_batch_tensor_copy_to_host`, `_epoch_armed` auto-advance in `robot/loader.py`, and 6 new edge-case regression tests in `tests/test_f251_loader.py`).
- `bash scripts/check_robotics_v2.sh m1` passed cleanly (`static` + 29 passed in `default` + 28 passed in `robotics`), and Sonnet Round 2 re-review returned **PASS** (`0 High, 0 Medium`). Committing M1 on `main` and advancing to Milestone 2 (`F-252` `mx serve`).

