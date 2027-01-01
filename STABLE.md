# Stable engine version for apps

Apps that vendor the Mojo package (`omxcore.mojoc`, called `mxframe.mojoc` until the F-165 rename) read this file to know which commit to build from.
Scripts read the one-line file `STABLE` (just the commit). When a new version becomes stable, an issue labelled
`mxframe` (the label keeps its name) is also opened on the app's repo (abhisheksreesaila/mxapp), and the app's scheduled check updates itself.
Only commits listed here are stable: every ticket in them passed adversarial review, and the full test suites were
green. Anything newer on `main` may still be in review: don't vendor it.

## Current stable

**`fbf8a645`** (2026-12-31, **omxcore 1.0.4**, tag `v1.0.4`, on PyPI): **no wrong answers fixed since `d59d3d51` (1.0.3); queries that carry a job (every one from Python) up to 10 times faster on large tables (F-315), and a `GROUP BY` with millions of different keys no longer holds a Mac's GPU for minutes (F-318).**
Nothing to change in an app coming from `d59d3d51`: same packages, same names, same Mojo.
Includes everything in `548d1224` and earlier. Coming from `f3908df` (1.0.1) or before, read the tables below: a time in a CSV file was read as the date alone. Coming from `a1bf8b3` or before, read "In ad0a461" too.

**It needs Mojo 1.3 / MAX 26.8**, as `548d1224` (`ad0a461` was Mojo 1.1): a `.mojoc` loads only in the Mojo version that built it, so move the app's Mojo first.

```sh
git -C <omxcore> archive fbf8a645 | tar -x -C <empty scratch>
cd <scratch> && pixi run bash scripts/build_mojo_pkg.sh      # -> build/packages/{omxcore,omxcore_robot}.mojoc, and the old bundle build/omxcore.mojoc
cp build/packages/omxcore.mojoc build/packages/omxcore_robot.mojoc <app>/vendor/ && echo fbf8a645 > <app>/vendor/OMXCORE_COMMIT
pixi run bash scripts/build_mx.sh && pixi run bash scripts/build_robot_capi.sh   # build/mx, build/libomxcore.so (libomxcore_robot.so is a link to it)
```

Python apps: `pip install omxcore==1.0.4`.

Mac: `scripts/check_mac_link.sh` OK with `-D MXFRAME_SERIAL`. **An app linked on Linux against its own `libSystem.tbd` must add `___udivti3` to it** (new since `548d1224`; macOS has it). A Mac build that uses the GPU must be given `--target-accelerator metal:1`; the scripts do it
(`scripts/gpu_target.sh`), a bare `mojo build` does not and fails at its first kernel.

### Changed since `548d1224`

| Area | What to do, or what you get | Ticket |
|---|---|---|
| Mojo packages | the core (`omxcore`) and robotics (`omxcore_robot`) are two files. Vendor both and write `from omxcore_robot import ...` for `from omxcore.robot import ...`. **Nothing breaks yet:** the old bundle `build/omxcore.mojoc`, with `omxcore.robot` in it, is still built for this release. An app without robots needs the core alone | F-309, F-310, F-311 |
| Parquet | `read_parquet_text(path, column)` and `parquet_column_ranges(footer, footer_at, columns, path)`, for apps that used `_read_footer`, `_VecState` and other private names; those go after this release | F-312 |
| Parquet, damaged files | more of them are refused; a damaged list of strings could put a word into the next row | F-312 |
| Speed | `ORDER BY ... LIMIT` on a DOUBLE or a column with NULLs, and `GROUP BY` on parts of a time: 2 to 12 times faster on one core | F-304 |
| SQL | `EXTRACT(EPOCH FROM t)` for a time after April 1970, an error before | F-314 |

### Wrong answers fixed (also in `ad0a461`, 1.0.0 and before)

| What | Ticket |
|---|---|
| a date with a time in a CSV or TSV file (`2026-05-01 09:05:00`) was read as the date alone: hours were 0, `GROUP BY` and comparisons used whole days. `f3908df` has this too | F-305 |
| in a query with `SUM`, `AVG`, `COUNT` and the like, a `CASE`, `COALESCE`, `IFNULL` or `IS DISTINCT FROM` that mixed an INT or DECIMAL with a DOUBLE or REAL could return nonsense: `COALESCE(SUM(x), AVG(f))` gave 1.5e-323 for a sum of 3 | F-300 |

### Breaking, since `ad0a461` (already in `548d1224`)

| Area | What changes |
|---|---|
| Toolchain | Mojo 1.3 / MAX 26.8 |
| `read_csv`, `scan_csv`, `FROM 'f.csv'` (since `f3908df`) | a column with times is TIMESTAMP (nanoseconds; scale `TS_UTC` when a value has a zone), where it was DATE (days). Code that switches on a CSV column's kind needs the TIMESTAMP case; a DATE column can also become one when a time appears after the first 100,000 rows |
| Mojo code that loads a file for a query itself | a column the query does not name can be left undecoded; reading it is an error that names it, never zeros. `read_parquet()` still decodes every column |

### New since `ad0a461` (already in `548d1224`)

| Area | What you get | Ticket |
|---|---|---|
| SQL | `ROUND`, `FLOOR`, `CEIL`, `ABS`, `SQRT`, `GREATEST`, `LEAST`, `EXTRACT(EPOCH FROM a - b)` | F-299 |
| Files | `FROM 'f.parquet'` decodes only the columns it names, `COUNT(*)` none; `register` takes a CSV or TSV file | F-293 |
| GPUs | NVIDIA's T4 and RTX 20 series; an older card is called too old by name and the CPU answers | F-292 |

### Known open issues

- On a Mac, Mojo code that uses the GPU from several threads must hold `with gpu_turn():` around each use (the C and Python calls do it themselves): a Metal bug in Mojo, reported as modular/modular#8165.
- RTX PRO 6000 (Blackwell): not cleared. A run on it in December had 28 failing tests (F-258).
- A damaged picture inside a video decodes to a flat colour without an error (F-265).
- When the GPU gives up in the middle of a query, a few error paths do not wait for a copy that already started (F-289): found by reading, never seen.
- `median` of a DECIMAL column returns another type than DuckDB (F-208).
- On a Mac, a GPU query that Apple's run-time compiler can't take runs on the CPU, or fails if `libomxmetal.dylib` is not beside the library (F-291). GitHub's `apple-gpu` check is red for this reason: it asks for 12 of 12 queries on the GPU and gets 10; the answers are right.
- `EXISTS (SELECT * ...)` over a file still reads every column (F-303).



## In ad0a461, for apps

**Known to give wrong answers (F-300): move to the current version.**

**`ad0a461`** (2026-12-23): **two SQL wrong-answer bugs fixed that `a1bf8b3` still has** (first rows of the table below), one C library
and Python API over Arrow, training loader, ROS 2 bags, ASOF joins, video on the Mac's own decoder, and faster vector search. Includes everything in
`a1bf8b3` and earlier. 

```sh
git -C <omxcore> archive ad0a461 | tar -x -C <scratch>
cd <scratch> && pixi run bash scripts/build_mojo_pkg.sh      # -> build/omxcore.mojoc
cp build/omxcore.mojoc <app>/vendor/ && echo ad0a461 > <app>/vendor/OMXCORE_COMMIT
pixi run bash scripts/build_mx.sh && pixi run bash scripts/build_robot_capi.sh   # build/mx, build/libomxcore.so (libomxcore_robot.so is a link to it)
```

Mac: `scripts/check_mac_link.sh` OK with `-D MXFRAME_SERIAL` (no new libSystem symbols). A Mac build that uses the GPU must be given
`--target-accelerator metal:1`; the scripts do it (`scripts/gpu_target.sh`), a bare `mojo build` does not and fails at its first kernel.

### Wrong answers fixed (also in `a1bf8b3` and before)

| What | Ticket |
|---|---|
| `SELECT *` or `t.*` with a WHERE filter and an EXISTS / NOT EXISTS / IN subquery lost or mixed up columns | F-287 |
| a correlated subquery such as `x > (SELECT COALESCE(SUM(y), 0) ... WHERE i.k = o.k)` dropped the rows with no match | F-287 |
| an Arrow DECIMAL(38) column with values past int64: SQL read the lower 64 bits of each value. Such a column is refused by name now, unless the query does not read it | F-288 |
| GPU vector search from several threads could return another search's rows; a broken vector hid its group's good rows | F-281, F-274 |

### Breaking, since `a1bf8b3`

| Area | What changes |
|---|---|
| C headers | `omxcore_robot.h` includes `omxcore.h`: ship both. One library, `libomxcore` |
| Small columns from Parquet | `read_parquet()` keeps small numbers in 1 or 4 bytes (`compact=True`), so `Column.values` is empty for them: read through `col_view` / `get`, or pass `compact=False`. In C, `omx_result_column_data` returns NULL with `OMX_E_UNSUPPORTED` for those and for 128-bit columns: use `omx_result_int64`, `omx_result_wide_int128` or Arrow. `omx_result_int64` refuses 128-bit columns |
| LeRobot datasets | opened lazily: `ds.frames` has 0 rows until `frames_table()` or `ensure_frames()`; `Dataset.catalog()` raises; a data file without `timestamp` is refused |
| `MomentIndex` | `save()` and `rows_of()` take `mut self` |
| Moved or changed | `video.av1`'s `Av1Colour` / `stream_colour` are in `video/colour.mojo`; `rows.run_flags` returns `Bool` |
| Search | a score of +inf ranks first (it ranked last) |

### New since `a1bf8b3`

| Area | What you get | Ticket |
|---|---|---|
| C and Python | connections with registered tables, Arrow in and out (a table or a stream), GPU pinning, cancel; `omxcore.connect()` in Python | V1-001 to V1-006, F-235 |
| SQL | `ASOF JOIN`, `TIMESTAMP[ns]`, vector elements and vector aggregates; group-bys with millions of groups, row queries and small queries faster | F-249, F-245, F-203, F-255, F-271 |
| Vector search | faster on the GPU, and filters save time | F-270 |
| Video | H.264 and HEVC beside AV1; every NVDEC engine of the card at once; no slowdown past 16 files | F-248, F-269, F-263 |
| Mac | VideoToolbox decoder plugin, GPU conversion | F-253, F-279, F-282, F-283 |
| Robot data | training loader (`ds.loader`), ROS 2 `.mcap` bags, time windows | F-251, F-250, F-249 |
| GPUs | kernels run on the A100's family, not only the 3090's | F-257 |

## In a1bf8b3, for apps

**Known to give wrong answers: move to the current version.** See the lists above.

**`a1bf8b3`** (2026-12-02): **robot data in the engine** (search by example, GPU video decode, LeRobot export), plus
`mx --out` ACL/descriptor hardening (`F-231i`) and the Arrow import that copies each batch on arrival while refcounting
held dictionary batches (`F-247c`). Includes everything in `5194d77` / `834ef9a` and earlier, and the F-204 breaking
builder changes listed under "In 5194d77 (F-204)" below.

```sh
git -C <omxcore> archive a1bf8b3 | tar -x -C <scratch>
cd <scratch> && pixi run bash scripts/build_mojo_pkg.sh      # -> build/omxcore.mojoc
cp build/omxcore.mojoc <app>/vendor/ && echo a1bf8b3 > <app>/vendor/OMXCORE_COMMIT
pixi run bash scripts/build_mx.sh && pixi run bash scripts/build_robot_capi.sh   # build/mx, build/libomxcore_robot.so (Linux)
```

Mac: `scripts/check_mac_link.sh` OK with `-D MXFRAME_SERIAL` (no new libSystem symbols).

### For apps (omxplorer): the robot surface

One surface, four doors (docs/design/robot-api.md section 2.3 is the full line-up, checked against the code):
- **Mojo** (vendored package): `from omxcore.robot import open_dataset, frames_at, embed, MomentIndex, export`.
- **C** (`include/omxcore_robot.h`, `libomxcore_robot.so`): `omx_dataset_open`, `omx_dataset_sql`, `omx_dataset_frames`,
  `omx_index_open` / `omx_index_search` (`OMX_QUERY_LIKE`), `omx_dataset_export`; reference in `docs/c-api.md`.
- **`mx robot`** (one JSON object on stdout): `describe`, `sql`, `decode`, `embed`, `search --like ds:ep`, `export --from-search`.
- **Python** `omxcore.robot` (`robot.open`, `ds.search(like=...)`, `ds.export(...)`).

The demo flow: open the pool -> show one clip -> `search --like` (episodes like it, ranked in ~1 ms on the GPU) -> pick a
few -> "more like these" (several `--like`) -> `export` (LeRobot v3; `LeRobotDataset(root=...)` loads it).
Search by example needs only the index's vectors: no model at run time. A typed phrase needs an embedder with `embed_text`
(EmbeddingGemma is a Python plugin; `mx` links no Python). The demo index: `pixi run -e robotics bash scripts/robotics/build_index.sh`
-> `build/robotics/index.parquet` (1,851 episodes, 4 datasets). Reference UI: `scripts/robotics/demo_server.py` + `demo.html`.
Numbers for slides: `docs/goals/robotics/report.md`.

Decode: NVDEC on an NVIDIA GPU; elsewhere the `dav1d` decoder plugin (CPU AV1, `plugins/dav1d`). In `a1bf8b3` VideoToolbox
on the Mac was not built yet; the current version has it (F-253).

## Before that

**`834ef9a`** (2026-10-29): SQL CTEs, derived tables, views, subqueries (correlated ones too), UNION / INTERSECT /
EXCEPT and QUALIFY; GPU shared memory bounded by the device (omxcore#19). Includes everything in 5e4cdb1 and earlier.

```sh
# build the package from a clean copy of the stable commit (never from a working checkout), on Linux as before
git -C <omxcore> archive 834ef9a | tar -x -C <scratch>
cd <scratch> && pixi run bash scripts/build_mojo_pkg.sh      # -> build/omxcore.mojoc (and build/mxframe.mojoc)
cp build/omxcore.mojoc <app>/vendor/ && echo 834ef9a > <app>/vendor/OMXCORE_COMMIT
```

The Mac build commands are unchanged from 3d2455d (below). **No new libSystem symbols** (`scripts/check_mac_link.sh`
OK). For parallel saves in the app (built with `-D MXFRAME_SERIAL`), add `-D MXFRAME_JOB_THREADS` (the pthread symbols listed under
23edc59, nothing more); without it, the app's saves run on one thread. A default Mac build (F-210) runs saves on every thread.

## In 5194d77 (F-204), for apps: BREAKING builder changes

| Area | What changes | Ticket |
|---|---|---|
| **BREAKING** `Query.table` | the field is now `Query.base`, and `table` is a method: `q.table()` returns the rows the query reads (the table, a Frame's edited rows, or a joined query's joined rows). `q.table.rows()` no longer compiles; write `q.table().rows()`. A joined query's `base` is the joined schema with no rows, which is why the field is no longer called `table`. | F-204 |
| **BREAKING** `Query.join` | lazy: nothing is written until `compute` (fused like SQL, `QueryResult.notes` says `join path: fused`); `Frame` accepted on either side (`join(other: Frame, ...)`, `Query(frame).join`); `joined_table()` / `table()` write the joined rows; `on_device`, `view_sql`, `view_source` refuse a joined query; `compute(GPU)` after a join raises `device GPU: a Query that starts with a join runs on the CPU ...`; `Query.window` writes the joined rows first. | F-204 |
| **BREAKING** signatures | `Query.window(...)` and `ViewSource.view_source(...)` are now `raises`. | F-204 |
| **BREAKING** (macOS builds) all cores by default | a Mac build now runs every query kernel on all the cores, as Linux does, with Mojo's async runtime (it was one thread on every non-Linux target). That runtime is not in the omxplorer app's link (no `AsyncRT_*` / `KGEN_CompilerRT_*` symbols in its libSystem stub), **so the app must build with `-D MXFRAME_SERIAL`**, which is what `scripts/check_mac_link.sh` now builds and checks (no GPU, Python, async runtime or codec symbol, exactly the libSystem list below); `-D MXFRAME_JOB_THREADS` stays the way to get pthread jobs on that build. Native Mac builds (`mx`, tools, tests, an app that ships Mojo's runtime libraries) need no flag. The result never depends on the thread count; `PlannerOptions.threads` / `mx --threads N` cap it. On arm64 the tasks also keep denormal floats (Mojo's `parallelize` sets FPCR.FZ; `_fpenv` clears it) | F-210 |

## What changed since the previous stable (5e4cdb1), for apps

| Area | What you get | Ticket |
|---|---|---|
| SQL: CTEs, subqueries, set operations | `WITH` (a CTE read once runs in place, read more than once runs once; `MATERIALIZED` hints), derived tables in FROM (with column aliases), `Catalog.view`; scalar subqueries (empty → typed NULL, more than one row raises), `IN` / `EXISTS`, correlated ones decorrelated into a join; `UNION ALL` / `UNION` / `INTERSECT` / `EXCEPT` (TEXT dictionaries merged, numbers promoted as DuckDB does); `QUALIFY` and filtering on a window result; `SELECT` with no FROM. Equal to DuckDB; 21 of 22 TPC-H through `mx sql`. Refused by name: `WITH RECURSIVE`, `LATERAL`, correlated `NOT IN`, correlated subqueries outside WHERE or under OR, `INTERSECT` / `EXCEPT ALL`, `UNION BY NAME`. Every step's result is held in memory | F-159 |
| GPU shared memory | no kernel asks for more shared memory than the target has: the Python path's group kernel caps its table at 32 KB on an Apple GPU (8192 groups; 12288 on NVIDIA as before), and the pipeline kernel refuses a launch past `SMEM_LIMIT`. No change in answers; 10,000 groups on the GPU under Apple's plan equal the CPU | F-195 |

## What changed in 5e4cdb1 (since 5053a44), for apps

| Area | What you get | Ticket |
|---|---|---|
| Window functions | SQL `f(...) OVER (PARTITION BY … ORDER BY … [ROWS / RANGE frame])` in the select list and ORDER BY: `row_number`, `rank`, `dense_rank`, `percent_rank`, `cume_dist`, `ntile`, `lag` / `lead` (offset, default), `first_value` / `last_value` / `nth_value`, and `sum` / `count` / `avg` / `min` / `max` over a frame (running totals: `ROWS UNBOUNDED PRECEDING`; moving averages: `ROWS BETWEEN 6 PRECEDING AND CURRENT ROW`). With WHERE and GROUP BY, on a Table, Frame, Parquet or CSV scan. Builder: `Window().partition_by(…).order_by(…).rows(a, b)`, `Agg.over(w)`, `Query.window(...)`, `compute_windows(q, device)`. Equal to DuckDB; exact INT / DECIMAL; CPU only (AUTO says so). Not yet: filtering on a window result (QUALIFY / a subquery), windows bigger than memory | F-168 |
| Sort bigger than memory | `Frame.permutation(c, descending, job, budget=, spill_dir=)` and `permutation_job(..., budget=, spill_dir=)`: past the budget, sorted runs go to disk and merge into the same order as before (3M rows of a streamed file: 169 MB to 64 MB at a 16 MiB budget). Pass `budget` (e.g. a quarter of the memory the app allows itself; the default is a flat 2 GiB) and `spill_dir` (the app's temporary directory). SQL `ORDER BY` spills the same way (`PlannerOptions.sort_budget` / `spill_dir`), and `sql_to_parquet(cat, sql, path, options)` sorts straight into a Parquet file without holding the result. Spill files are unlinked as soon as they open | F-167 |
| GPU memory | the GPU never fails on data bigger than it: a `DeviceTable` over the GPU's free memory holds no device copy (`is_resident()` False); `compute(GPU)` then runs row ranges that fit and merges them, `compute(AUTO)` answers on the CPU with a `fallback_reason` naming the sizes; a failed GPU allocation reruns that piece on the CPU (same answer), and AUTO remembers it until much more memory is free. `QueryResult.pieces` / `gpu_pieces`; `device` says CPU when any piece ran there. On the Mac this matters most on small-memory machines | F-189 |

## What changed in 5053a44 (since 8017543), for apps

| Area | What you get | Ticket |
|---|---|---|
| Save memory | `write_parquet(..., budget=)` and `Frame.save(..., budget=)` (bytes; 0 = default): a parallel save keeps the pages it holds in flight, the coder's working memory included, within the budget, for any data. Defaults: 256 MB for a table, 57 MB for a streamed Frame. Same file bytes for any thread count and budget. Streamed saves keep 8017543's speed and peak; the fixed 4-thread cap is gone. A tiny budget (1-4 MB) saves one page at a time: a 125 MB table takes ~0.35 s instead of 0.06 s | F-188 |

## What changed in 8017543 (since 2585dc9), for apps

| Area | What you get | Ticket |
|---|---|---|
| Parallel saves | `write_parquet(..., threads=n)` (0 = every thread the build has) compresses a row group's pages on several threads: Linux and a default macOS build always; a serial build (`-D MXFRAME_SERIAL`, the app) with `-D MXFRAME_JOB_THREADS`; otherwise serial. The file is byte-identical for any thread count. 2M rows, zstd with the Mojo codec: 0.60 s before, 0.36 s on one thread, 0.06-0.07 s on 12 threads (libzstd: 0.22 s / 0.035 s). Saves of a streamed Frame used at most 4 threads (replaced by a byte budget in 5053a44) | F-187 |
| Pages | big columns are written as ~1 MB data pages (every build, Linux included): pyarrow and DuckDB read them, and files open faster (0.040 s to 0.022 s) because pages decode in parallel | F-187 |
| Size | zstd files within 0.2% of libzstd level 3 | F-187 |

## What changed in 2585dc9 (since 3d2455d), for apps

| Area | What you get | Ticket |
|---|---|---|
| Spread | `stddev` / `stddev_pop` / `variance` / `var_pop` (builder; SQL also `stddev_samp` / `var_samp`), per group and whole column, on a Table, Frame or scan. Float64 result, NULLs skipped, the sample forms NULL below two values; exact on data where DuckDB loses digits (1e15 + small numbers), equal to DuckDB elsewhere; NaN / inf among two or more values raises `out of range`, as DuckDB | F-177 |
| ISO weeks | `EXTRACT(week FROM d)`, `EXTRACT(isoyear FROM d)`, `week()`, `weekofyear()`, `isoyear()`: expressions and group keys, equal to DuckDB for every day 1900-2100 | F-177 |
| Quantile bins | SQL `quantile_bin(x, n)` as a GROUP BY key (bins 1..n, n at most 32; edge k is the value at sorted place ceil(k N / n) of the non-NULL values the WHERE keeps; ties share a bin; equals `ntile(n)` when n divides N). Builder: `q.quantile_bins(e, n)` then `.key(e)` / `.bins()` in `group_by` (bins 0..n-1). Elsewhere in a query it raises by name | F-177 |
| GPU and these | AUTO answers spread aggregates and quantile bins on the CPU (`fallback_reason` says so); `compute(GPU)` raises with the same words | F-177 |
| Streamed CSV | `scan_csv(path, CsvOptions(...))` (or `scan_csv_job`, with progress and cancel) opens a CSV of any size: queries, SQL (`Catalog.add_scan`), `Frame(scan)` edits and `save` (writes Parquet) work as on a Parquet scan. A 1.4 GB file peaks at ~60 MB (read_csv: 2 GB); opening ~165 MB/s on one thread. `scan.csv_report()` (per column failed / empty counts, ragged rows) and `failures()` (row, column, text, why): a failed cell is a NULL, so check the report. Kinds come from a sample cut at `block_bytes`: with very long rows they can differ from `read_csv` | F-178 |
| Undo for formulas | adding, replacing and removing a formula are steps of the Frame's one undo log; new `Frame.redo()` (every step kind; a new edit clears redo) and `Frame.remove_formula(m)` (refused while another formula reads it); `edits` advances on each step, undo and redo. Drop the app's second undo log | F-179 |
| Compressed Parquet everywhere | builds without C codecs (macOS, iOS) now write and read ZSTD and SNAPPY with codecs written in Mojo (no library to ship, no licence to carry); the same file size as libzstd level 3, zstd save ~2x slower than Linux's C library, open about the same; checksums verified. Linux is unchanged (libzstd / libsnappy). Write `.omx` files with ZSTD on every platform | F-180 |

**Not yet:** formula columns in `range_aggregate` / `read_block` still raise; saving a CSV scan as CSV; parallel zstd
compression; spread aggregates on the GPU.

## What changed in 3d2455d (since 23edc59), for apps

**Building the Mac app with the GPU.** The same `omxcore.mojoc` (built on Linux) gives the Apple GPU path when
the *app* is compiled for macOS with an Apple GPU as the accelerator; the switches resolve at the app's build, not the
package's. Metal kernels are compiled with Apple's Metal toolchain, so that build runs **on a Mac** (or a macOS runner):

```sh
xcodebuild -downloadComponent MetalToolchain                 # once per machine
mojo build -I vendor app_entry.mojo -o <app>                 # native build on Apple Silicon: the GPU is on, no -D flag
mojo build -I vendor --target-accelerator metal:1 ...        # only where MAX cannot name the GPU (GitHub's virtual one)
mojo build -I vendor -D MXFRAME_NO_GPU ...                   # opt out: CPU only, as before
```

A Linux cross-build of the Mac app (`--target-triple arm64-apple-macosx...` without a Metal accelerator) still has no
GPU and needs no flag: it links exactly as before (`scripts/check_mac_link.sh`).

| Area | What you get | Ticket |
|---|---|---|
| Apple GPU | `gpu_available()` is True on an Apple Silicon Mac built as above, and `DeviceTable` / `compute(GPU)` / `compute(AUTO)` run the kernels on Metal. `gpu_device()` returns "<name> · <api>" for the status bar ("Apple M4 · metal"; "" without a GPU); `QueryResult.device` (CPU / GPU) says where a query ran, `fallback_reason` why AUTO used the CPU | F-182 |
| How it runs there | Metal has no float64 and no general 64-bit atomics, so on an Apple GPU the kernel's word is an **Int64** and only the **atomic-free modes** run: 0 / 3 (few groups), 4 (the block's table in 32 KB of shared memory, up to 4,096 (slots + 1) x groups) and 5 (many groups: the table in device memory, one owner thread per group, up to 2^20). Plans are sized to **32 KB** of shared memory; big programs use 64-thread blocks. Device addresses become pointers in Metal's device address space (`addrspace(1)`). Results are exactly the CPU's (int64 totals, the same overflow error) | F-183, F-184, F-185 |
| When AUTO answers on the CPU (Mac) | a FLOAT column or float arithmetic (`mean` of INT / DECIMAL still runs on the GPU: its division is on the host); more than 2^20 (slots + 1) x groups; a program whose registers do not fit 64-thread blocks in 32 KB (more than ~44 aggregates); count_distinct / percentile / top_k (as on NVIDIA); a table under `AUTO_GPU_MIN_ROWS` (1M rows). `compute(GPU)` raises in those cases instead, with the same reason | F-184 |
| NVIDIA | unchanged: the kernels' PTX is byte-identical to 3a33697 (`ci/mac/nvidia_ptx.sha`), timings equal | F-186 |
| Name | `from omxcore import ...` (F-165). `mxframe.mojoc` is built one last time for code that still says `from mxframe` | F-165 |

Checked on GitHub's macos-26 runner (a virtual Apple GPU, M1 family: correctness only, not speed, not yet real
silicon): 12 orders queries on 1M rows equal pyarrow, including 5,000 groups and a 30-aggregate pivot
(`.github/workflows/apple-gpu.yml`, `scripts/check_apple_gpu.py`, `docs/goals/apple-gpu/report.md`).

## What changed in 23edc59 (since 321870f), for apps

| Area | What you get | Ticket |
|---|---|---|
| Background work | `compute_job`, `sql_job`, `read_csv_job`, `read_parquet_job`, `save_job`, `write_parquet_job`, `permutation_job` return a `Job[T]`: `poll()`, `wait()`, `result()`, `cancel()` (answered at once; a cancelled save keeps the old file), `progress()` (done / total / stage), an optional `JobDone` callback. On Linux each job runs on its own thread; on macOS / serial builds jobs run inside the start call unless the app builds with `-D MXFRAME_JOB_THREADS` and allows `_pthread_create _pthread_join _pthread_detach _pthread_attr_init _pthread_attr_setstacksize _pthread_attr_destroy _sched_yield` (check `JOBS_ARE_THREADED`) | F-175 |
| Ranges and blocks | `range_aggregate(source, [order,] cols, a, b)` (count / sum / mean / min / max per column, exact at each scale) and `read_block(source, [order,] cols, a, b, values, nulls)` (rows a..b of n columns in one call, column-major) over a Table or Frame (edits, merges, over a file); formula columns raise for now | F-176 |

## What changed in 321870f (since 1889b7f), for apps

| Area | What you get | Ticket |
|---|---|---|
| SQL | `sql(catalog, text) -> SqlResult` (an owned `Table`): SELECT, WHERE, GROUP BY (several keys, NULL is its own group), HAVING, ORDER BY (several keys, NULLS FIRST / LAST), LIMIT / OFFSET, `SELECT *`, DISTINCT, EXPLAIN [ANALYZE] | F-150, F-152 |
| Aggregates | sum, count, avg, min, max, count(DISTINCT), median, quantile_disc per group | F-148, F-150 |
| Expressions | CASE, COALESCE, NULLIF, CAST / TRY_CAST, long IN lists, text functions once per word (lower, upper, trim, substr, replace, LIKE / ILIKE, contains, `\|\|`), dates (EXTRACT year / quarter / month / dow, date_trunc, ± INTERVAL, date differences) | F-156 |
| Joins | inner, LEFT, SEMI, ANTI; IN / EXISTS / NOT IN subqueries; 3-9 tables with a cost-based planner | F-153..F-155 |
| Types | FLOAT64 columns (Parquet DOUBLE / FLOAT, CSV floats); `CsvOptions(decimal_columns=)` for exact money | F-157 |
| `mx` | command line for agents and scripts: SQL in, JSON / CSV / Parquet out | F-151 |

**API changes to check when you update:** `Frame` base nulls come from validity bits; `median` is interpolated (scale
+1); `word_count` / `text_of` / `code_of` raise; CSV columns with more than 4 decimal places read as FLOAT unless
named in `decimal_columns`.

**Mac link (apps that build for macOS):** allow these libSystem symbols in the app's stub and allowed list:
`_sysconf _memset_pattern16 _strtod _strtod_l _newlocale _freelocale` (the package's `scripts/check_mac_link.sh`
prints the current list).

## Asking for something
Open an issue on this repo with the label **`omxplorer`** (or your app's name): what you need, what you do meanwhile,
and a repro for a bug. Needs that are generic go into the engine; app-specific ones are built as plugins outside it.

## History
| Stable | Date | Highlights |
|---|---|---|
| `ad0a461` | 2026-12-23 | wrong answers of `a1bf8b3` fixed; one C and Python API over Arrow, ASOF joins, ROS 2 bags, training loader |
| `a1bf8b3` | 2026-12-02 | robot data in the engine, `mx --out` hardening |
| `5194d77` | 2026-11-15 | robot data in the engine (search by example, GPU video decode, LeRobot export, plugins); Arrow C import copy-on-arrival |
| `834ef9a` | 2026-10-29 | SQL CTEs, views, subqueries, set operations, QUALIFY; GPU shared memory bounded by the device |
| `5e4cdb1` | 2026-10-28 | window functions; sort bigger than memory (SQL and `permutation`); the GPU never fails on data bigger than it |
| `5053a44` | 2026-10-27 | a save's memory follows a byte budget (`budget=`) |
| `8017543` | 2026-10-26 | parallel zstd saves, faster Mojo encoder, ~1 MB pages |
| `2585dc9` | 2026-10-26 | stddev / variance, quantile bins, ISO week; streamed CSV; undo for formulas; compressed Parquet on the Mac |
| `3d2455d` | 2026-10-25 | Apple GPU (Metal): Int64 word, atomic-free modes, 32 KB; `gpu_device()`; the omxcore name |
| `23edc59` | 2026-10-20 | background jobs (cancel, progress), range aggregates and block reads |
| `321870f` | 2026-10-19 | SQL, joins, planner, expressions, FLOAT64, `mx` |
| `1889b7f` | 2026-10-19 | GPU for streamed files |
| `7cbcc04` | 2026-10-18 | editing streamed files, count distinct / median / top-k, faster streaming |
| `581250b` | 2026-10-18 | faster Parquet decode |
