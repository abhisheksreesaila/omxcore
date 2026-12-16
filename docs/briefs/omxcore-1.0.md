# omxcore 1.0: One Mojo Core Engine + Thin `pip install omxcore` Python Front-End

Status: approved (owner, 2026-12-16: "approved")
<!-- Written with the owner by /clarify, 2026-12-16. Revised with Claude Opus second-opinion edits. -->

## Why (the mission)
- **Why this exists, in one sentence:** `mojo/omxcore` (`omxcore.mojoc`) is our bread-and-butter native Mojo SQL + Parquet + GPU JIT engine — powering `omxplorer`, `omxcode`, and `mx` directly in Mojo — and `omxcore 1.0` puts a thin, zero-dependency Python front-end (`pip install omxcore`) over that exact same engine while retiring the legacy Oct-2026 Python `mxframe` wrapper.
- **Why now, and why us:** Wave 7C (`5800812`) proved single-brain Mojo → native PTX 7.0 & Metal 3.2 across scans, 1..4-stage fused joins, dense group-by, and coherent hashed group-by on both Mac and Linux (`4.88×` SUM on Apple M4, `2.46×` SUM on RTX 3090, 22/22 vs DuckDB on both). Nobody else gives Python users a ~15 MB `pip install` that runs SQL on CPU SIMD, Apple Silicon Metal unified memory, and NVIDIA CUDA GPUs with zero `modular`/CUDA/Xcode installs.
- **If it disappeared tomorrow:** External Python users stay stuck choosing between CPU-only DuckDB/Polars or multi-gigabyte NVIDIA-only cuDF wheels, while our repo keeps carrying ~40 dead Oct-2026 Python engine files alongside the real Mojo engine.

## Architecture: One Mojo Core, Two Doors
1. **Native Mojo core (`mojo/omxcore` → `omxcore.mojoc`) — our bread and butter:**
   - Zero Python, full native Mojo API (`Table`, `Frame`, `Query`, `sql`, `DeviceTable`, `read_parquet`, vector search, robotics) imported directly by `omxplorer`, `omxcode`, `mx` CLI, and any Mojo app. Nothing about the Mojo interface shrinks.
   - Retain `mxframe.mojoc` alias only if any downstream app (`STABLE.md`) still imports it; decide explicit removal timeline in `CHANGELOG.md`.
2. **Thin Python front-end (`python/omxcore` + `libomxcore.{so,dylib}`):**
   - Built by **extracting and sharing the C-ABI core** from `mojo/capi/omxcore_robot.mojo` / `include/omxcore_robot.h` (which already implement `omx_sql_device`, `omx_result_from_arrow_stream`, and Arrow C export — **one** shared library in-process, not two ~12 MB copies!).
   - Zero duplicated query planning/execution logic in Python.

## Who it's for
- **Internal / native products:** `omxplorer`, `omxcode`, and Mojo apps importing `omxcore.mojoc` directly.
- **External Python users:** Data engineers, ML/AI engineers, and solo builders on Apple Silicon Macs (M1–M4) or Linux workstations/servers (CPU or NVIDIA Ampere+ GPU) who want `pip install omxcore` to query Parquet files or PyArrow/Polars/Pandas/DuckDB DataFrames fast.
- **Honest performance story (three numbers, clearly separated):**
  - **CPU (`device="cpu"` or unpinned tables):** 1.6×–3.5× faster than DuckDB on TPC-H SF10 in-memory; works on every x86-64-v3 Linux and Apple Silicon Mac with zero setup.
  - **Apple Silicon Metal 3.2 (`pin()` / zero-copy unified memory):** `4.88×` SUM (`5.01×` geo mean, 22/22 wins) on M4 SF10, with `46 ms` zero-copy table pinning (0 bytes copied).
  - **NVIDIA GPU (`pin()` / `DeviceTable` in VRAM, Ampere `sm_80`+):** `2.46×` SUM (`3.55×` geo mean, 22/22 wins) on RTX 3090 SF10 once tables are pinned in VRAM.
  - **Explicit GPU scope in 1.0:** Integer/decimal/date/text/boolean SQL aggregates, filters, fused joins, and hashed group-by run on GPU; float64 aggregates, `COUNT(DISTINCT)`, medians, and non-aggregate queries run cleanly on our native Mojo CPU engine in `AUTO` mode.

## What it does
1. **Shared C-ABI library (`libomxcore.{so,dylib}` + `include/omxcore.h`):**
   - Extracted from `mojo/capi/omxcore_robot.mojo` so `omxcore` and `omxcore.robot` share **one** compiled engine `.so`/`.dylib` (built with `-D MXFRAME_NO_CODECS` so zero external `libzstd`/`libsnappy` deps, and `--target-cpu x86-64-v3` on Linux so wheels never SIGILL on non-AVX-512 CPUs).
   - Exposes opaque handles (`Catalog`/`Connection`, `Table`, `DeviceTable`, `SqlResult`, `Scan`) + `omx_pin_table` / `DeviceTable` residency + Arrow C Data/Stream export & import + clean error codes/messages (thread-safe handles, Ctrl-C-friendly boundaries).
   - On macOS arm64, ships `libomxmetal.dylib` beside `libomxcore.dylib`; Python sets `OMXCORE_METAL_LIB` to the wheel's exact absolute path before loading so `@executable_path` (which points to Python's bin dir) is never relied on.
   - On Linux x86_64, dlopens system `libcuda.so.1` at runtime for PTX 7.0 (`sm_80`+) JIT and falls back cleanly to CPU when no NVIDIA driver is present (verified in sandbox: needs only the 4 Mojo runtime `.so`s = 3.3 MB, no `libNVPTX.so`, no CUDA SDK, no `MODULAR_*` env vars).
2. **Clean, SQL-first Python front-end (`omxcore==1.0.0`, `dependencies = []`):**
   - Pure `ctypes` + Arrow PyCapsule (`__arrow_c_array__` / `__arrow_c_stream__`) — **zero required Python dependencies** (rewriting PyCapsule wiring in plain `ctypes` so `numpy`/`pyarrow` are strictly optional; works across Python 3.12, 3.13, 3.14+ from one `py3-none` wheel).
   - **Core API:**
     - `omxcore.connect()` → `Connection` with `.register(name, obj, *, pin=False)`, `.pin(name)` / `.unpin(name)`, `.unregister(name)`, `.sql(query, *, device="auto")`.
     - `omxcore.sql(query, *, tables=None, device="auto")` top-level shorthand.
     - `omxcore.read_parquet(path)`, `omxcore.scan_parquet(path)`, `omxcore.write_parquet(table, path)`.
     - `omxcore.gpu_available()`, `omxcore.device_info()`, `omxcore.DeviceTable(table_or_scan)`.
     - `Result` / `Table`: `__arrow_c_array__`, `__arrow_c_stream__`, `.to_arrow()`, `.to_polars()`, `.to_pandas()`, `.fetchall()`, `.rows`, `.columns`, `.device`, `.notes`, `.pin()`.
   - **Two-way Arrow interop:**
     - **Zero-copy export** (already in `mojo/omxcore/arrowc.mojo`, thread-safe `SharedTable` refcounts).
     - **Validated copy-on-import** (building on existing `import_stream` in `mojo/omxcore/arrowc.mojo:1924`), adding **`utf8_view` (`vu`)** (required for Polars string columns!) and dictionary/categorical import as **1.0 release blockers**, optimizing import throughput, documenting the RAM cap (half of RAM, max 16 GiB), and cleanly handling unsupported column types (e.g., allowing column projection or clear errors). *True zero-copy borrowed import is explicitly deferred to 1.1* to avoid a risky cross-engine `Column` refactor.
   - **Robotics facade (`omxcore.robot`):** Preserved under `python/omxcore/robot/` (updating checkout-relative paths in `_lib.py` / `plugins.py`), kept as an optional extra (`omxcore[robot]`) so the base wheel stays tiny and dependency-free.
3. **Safe, ordered retirement of legacy `mxframe`:**
   - **Step A:** Move `kernels_aot/*.mojo` (the **live native engine's** kernels!) into `mojo/omxcore/kernels/` and update `scripts/build_mojo_pkg.sh` and `ci/mac/run.sh`.
   - **Step B:** Port the ~25 hybrid tests that touch native code to pure native tests, and stand up native Linux + macOS GitHub Actions CI before deleting legacy CI workflows.
   - **Step C:** Delete the ~40 legacy Oct-2026 Python engine files at repo root (`custom_ops.py`, `native_exec.py`, `compiler.py`, `lazy_frame.py`, `compat/mxframe/`, root `kernels/`, legacy `kernels_aot/*.so`, `kernels.mojoc`, and legacy-only tests). No final `mxframe` PyPI release.
4. **Distribution artifacts:**
   - PyPI (`omxcore==1.0.0`, name verified available):
     - `omxcore-1.0.0-py3-none-manylinux_2_35_x86_64.whl` (exact glibc floor of `libAsyncRTRuntimeGlobals.so`: Ubuntu 22.04+, Debian 12+, Arch, Fedora 36+)
     - `omxcore-1.0.0-py3-none-macosx_15_0_arm64.whl` (Apple Silicon Metal 3.2)
     - Bundles `libomxcore`, `libomxmetal.dylib` (macOS), and the 4 Mojo runtime libs (~3.3 MB), with `LICENSE` (Apache-2.0 for omxcore code), Modular's license, and `Third-Party-Notices` (not mislabeled as pure Apache-2.0).
   - GitHub Releases: standalone `mx` binary (`x86-64-v3` Linux + `arm64` macOS) + `omxcore.mojoc`.

- **Not in 1.0:**
  - Python DataFrame/LazyFrame DSL (`df.filter().group_by()`), `read_parquet('x')` table functions inside SQL string literals (defer or evaluate separately), zero-copy borrowed Arrow import (1.1), CSV/JSON extras in Python API, `mx` console script inside wheel, Windows / Linux `aarch64` / Turing `sm_75` GPU wheels.
- **Never:**
  - Require `pip install modular`, CUDA toolkit, or Xcode to install or run `omxcore`.
  - Ship a second Python query planner/executor alongside Mojo.

## How we'll know it worked
1. **Clean-room wheel install (Ubuntu 22.04/24.04 x86_64 & macOS arm64):** Fresh Python 3.12+ venv with zero `pixi`, zero `modular`, zero `pyarrow` → `pip install omxcore-1.0.0-*.whl` succeeds, wheel `< 25 MB`, `omxcore.sql("SELECT 1 + 1").fetchall()` returns `[(2,)]`, and `ldd` / `otool -L` show zero leaked local paths and no `libpython`.
2. **Real-world DataFrame test (not just TPC-H):** Round-trip `Polars` (`utf8_view` strings + floats + ints + dates + nulls), `PyArrow`, `Pandas`, and `DuckDB` tables through `conn.register()` → `sql()` → `.to_arrow()` / `.to_polars()`, including float aggregates (clean CPU fallback in `AUTO`) and 1,000-iteration leak check.
3. **22/22 TPC-H SF10 from Python (`x86-64-v3` on Linux, `arm64` on M4):** Bit-exact parity vs DuckDB (`TOTAL FAILS: 0`) reporting **CPU, unpinned AUTO, and pinned (`pin()`) GPU/AUTO** numbers separately, with `< 1 ms` Python/C-ABI/Arrow overhead vs native Mojo.
4. **Licensing gate (blocks PyPI upload, not local build):** Confirm upgrade to a stable Modular release under the **Oct 21 MAX License** (MAX 26.7+) OR written Modular confirmation covering the 4 runtime libs before running `twine upload`, with Modular's license + `Third-Party-Notices` packaged inside the wheel.
5. **Native CI & repo hygiene:** Legacy `mxframe` Python files deleted after moving `kernels_aot/*.mojo` → `mojo/omxcore/kernels/`, porting the 25 hybrid tests, and verifying green native Linux + macOS CI and `omxcore.robot` regression checks.

## Ticket 1 Spike (first engineering step after approval)
Before building the wheel or moving files:
1. Build the extracted `libomxcore` shared library on **Linux (`--target-cpu x86-64-v3`)** and **macOS arm64**, and verify Wave 7C JIT (PTX 7.0 + Metal 3.2 via `OMXCORE_METAL_LIB`) runs from plain system Python `ctypes` inside a clean Ubuntu 22.04 container (glibc 2.35 + libstdc++ check) and clean macOS venv without `.pixi`.
2. Check if a stable Modular release under the Oct 21 MAX License is available in `pixi` (or post the license confirmation question to Modular).
