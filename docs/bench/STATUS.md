# omxcore vs DuckDB: current numbers

Only the latest verified measurements are listed here. Older reports are in [archive/](archive/) and the per-milestone files in this folder, and they're history: don't quote them.

**Measured 2026-12-13 on `perf-beat-duckdb` (Waves 1–3 `f438b29` / `b8a27e0` / `24290f2` and Wave 4 `f23be42` / reviewed `61b4403`).** Earlier baseline (2026-11-12 at `2fadfb0`): [2026-11-12-night/summary.md](2026-11-12-night/summary.md).

**Method:**
- **Fresh-process CLI (`scripts/gate_scoreboard.py`):** `mx sql --stream never` against DuckDB 1.5.1, the 22 TPC-H SQL texts and 100 seeded random queries (`scripts/bench_random/`), on typed TPC-H Parquet. Fresh process per `(engine, query, run)`, tables loaded outside the clock, no warm-up, median of 3. Every result checked equal to DuckDB's (0 differences).
- **In-memory, Resident GPU & Resident AUTO:** Single process with all 8 TPC-H tables preloaded outside the clock (RAM for DuckDB & omxcore CPU; VRAM via `PlannerOptions.device_tables` for omxcore Resident GPU and Resident AUTO), median of 3 (SF10) or 2 (SF100), 22/22 bit-exact CPU/GPU/AUTO parity.

"Faster" counts queries where omxcore wins; ratios are DuckDB time / omxcore time (above 1x means omxcore is faster).

## Linux: 24-core CPU, RTX 3090 (24 GB), DuckDB 1.5.1

### Fresh-process CLI ([SF1](2026-12-13-wave3/sf1-cpu.md), [SF10 TPC-H](2026-12-13-wave3/sf10-tpch-cpu.md), [SF10 random (Nov 12)](2026-11-12-night/sf10-random-cpu.md))

| set | cpu (wins, geo. mean) | SUM (DuckDB vs omxcore) | equal DuckDB |
|---|---|---|---|
| random queries, SF1 | **94 / 100, 2.00x** (PASSES 90% gate) | — | 100 / 100 |
| random queries, SF10 *(2026-11-12)* | **74 / 100, 1.44x** | — | 100 / 100 |
| TPC-H, SF1 | **18 / 22, 1.33x** *(Wave 4 `cpu` & `auto` parity check: both 17/22, 1.33x)* | — | 22 / 22 |
| TPC-H, SF10 | **13 / 22, 1.16x** (16 within 10%) | 2,785 ms vs **2,165 ms (1.29x)** | 22 / 22 |

Load during 2026-12-13 SF10 CLI run: median 2.9, max 6.8 (including benchmark engines).

### In-memory, Resident GPU & Resident AUTO ([SF10 in-memory](2026-12-13-wave3/sf10-inmem.md))

| set | cpu (in-memory) | resident GPU (RTX 3090) | resident AUTO (Wave 4 `f23be42`, compact 3.0 GB VRAM) | equal DuckDB |
|---|---|---|---|---|
| TPC-H, SF10 (all 22 queries) | **15 / 22, 1.21x gm, 1.35x SUM** (2,141 ms vs 2,882 ms) | **22 / 22, 2.09x gm, 1.94x SUM** (1,484 ms Wave 3; 1,532 ms Wave 4) | **22 / 22, 1,540 ms** (matches GPU within 0.5%) | 22 / 22 |

Wave 4 compact `DeviceTable` (`UInt8`/`Int32`/`Int64`) cuts SF10 VRAM **2.9×** (`8,900 MB` → `3,079 MB`: `lineitem` `2,459 MB`, `orders` `386 MB`, `partsupp` `152 MB`, `part` `40 MB`, `customer` `37 MB`, `supplier` `5 MB`; uploaded in `1.40 s`).

## Colab A100: 12-core Xeon, NVIDIA A100-SXM4 (40 GB), 83 GB RAM, DuckDB 1.5.1

### TPC-H SF10 In-Memory ([A100 SF10 report](2026-12-13-wave3/sf10-inmem-a100.md))

Measured at `f438b29` (Wave 2E, prior to Wave 3 Q2 speedup and Wave 4 compact residency; 22/22 parity `TOTAL FAILS: 0`). Wave 4 (`61b4403`, with `AUTO`) re-run is currently in flight on Colab A100.

| set | cpu (12-core Xeon) | resident GPU (A100 40 GB) |
|---|---|---|
| TPC-H, SF10 (all 22 queries) | **19 / 22, 1.28x gm, 1.35x SUM** (4,626 ms vs 6,231 ms) | **21 / 22, 2.50x gm, 2.24x SUM** (2,788 ms vs 6,231 ms) |

Highlights on A100 SF10 Resident GPU: Q1 **21.23x** (19.2 ms vs 408.2 ms), Q19 **13.39x**, Q12 **5.91x**, Q4 **5.13x**, Q14 **5.04x**, Q6 **4.86x**, Q10 **3.86x**, Q18 **3.03x**, Q21 **2.59x**.

## Colab G4: 48-core Xeon, NVIDIA RTX PRO 6000 Blackwell (96 GB), 176 GB RAM, DuckDB 1.5.1

### Fresh-process CLI ([SF1](2026-12-13-wave3/sf1-cpu-g4-xeon48.md), [SF10](2026-12-13-wave3/sf10-cpu-g4-xeon48.md))

Measured at `24290f2` (Wave 3, 0 differences vs DuckDB 1.5.1):

| set | cpu (48-core Xeon) | equal DuckDB |
|---|---|---|
| random queries, SF1 | **94 / 100, 2.74x** (PASSES 90% gate) | 100 / 100 |
| TPC-H, SF1 | **19 / 22, 1.66x** (21/22 within 10%) | 22 / 22 |
| TPC-H, SF10 | **14 / 22, 1.25x** (18/22 within 10%) | 22 / 22 |

### TPC-H SF10 & SF100 In-Memory ([SF10 G4 report](2026-12-13-wave3/sf10-inmem-g4-blackwell.md), [SF100 G4 report](2026-12-13-wave3/sf100-g4-blackwell.md))

SF10 measured at `24290f2` (Wave 3, 22/22 parity `TOTAL FAILS: 0`); SF100 measured at `f438b29` (Wave 2E, 6 of 8 tables resident before Wave 4 compact residency). Wave 4 (`61b4403`) SF10/SF100 re-runs with `AUTO` are queued for G4/H100.

| set | cpu (48-core Xeon) | resident GPU (Blackwell 96 GB) |
|---|---|---|
| TPC-H, SF10 (all 22 queries) | **15 / 22, 1.35x gm, 1.41x SUM** (793 ms vs 1,118 ms) | **20 / 22, 1.84x gm, 1.72x SUM** (648 ms vs 1,118 ms) |
| TPC-H, SF100 (16 queries, 600M rows) | **15 / 16, 2.90x gm, 4.99x SUM** (7,674 ms vs 38,287 ms) | **15 / 16, 3.31x gm, 4.94x SUM** (7,743 ms vs 38,287 ms) |

Highlights on SF100 Resident GPU: Q18 **37.0x** (264 ms vs 9,748 ms), Q9 **11.1x** (1,110 ms vs 12,310 ms), Q12 **6.25x**, Q8 **5.67x**, Q17 **4.36x**, Q7 **3.70x**, Q14 **3.66x**, Q19 **3.54x**, Q6 **3.22x**.

## Colab H100: 26-core Xeon, NVIDIA H100 (80 GB HBM3), DuckDB 1.5.1

Pre-Wave 4 SF100 diagnostic run at `24290f2` ([H100 SF100 pre-Wave 4 report](2026-12-13-wave3/sf100-inmem-h100-pre-wave4.md)): CPU **11 / 16, 1.29x gm, 1.18x SUM** (`15,998 ms` vs `18,934 ms`). Uncompacted `lineitem` (`71.5 GiB` as 16×`Int64`) missed H100's 90% VRAM budget (`70.6 GiB`) by `< 1 GiB` and fell back to per-query PCIe uploads — directly driving Wave 4's compact `UInt8`/`Int32` residency (`~31 GiB` for all 8 SF100 tables), now queued for H100 SF10/SF100 re-runs.

## M4 Mac: 10-core CPU, Apple GPU, DuckDB 1.5.6 *(2026-11-12, pre-Waves 1–4)* ([SF1](2026-11-12-m4-night/sf1-all.md), [SF10 TPC-H](2026-11-12-m4-night/sf10-tpch.md), [SF10 random](2026-11-12-m4-night/sf10-random-cpu.md))

| set | cpu | auto | gpu (forced) |
|---|---|---|---|
| random queries, SF1 | **90 / 100, 2.01x** | 89 / 100, 2.01x | 47 / 100, 0.60x |
| random queries, SF10 | **87 / 100, 1.87x** | | |
| TPC-H, SF1 | 4 / 22, 0.68x | 4 / 22, 0.68x | 1 / 22, 0.22x |
| TPC-H, SF10 | 10 / 22, 0.83x | 11 / 22, 0.86x | 4 / 22, 0.44x |

## Where DuckDB still wins (and what Wave 4 just fixed)

- **Fresh-process CPU on narrow scans and a few SF10 shapes:** DuckDB compresses integer/date/decimal columns aggressively (4–16× narrower than uncompressed 8-byte `Int64`), keeping it slightly ahead on Q6, Q12, Q3, Q11, Q16, and Q20 on CPU.
- **Forced GPU (`--device gpu`) in a fresh process:** Uploading tables over PCIe per query costs ~170–280 ms on a 3090 (or seconds at SF100). `AUTO` stays on CPU for fresh-process queries (verified identical to CPU on SF1) and automatically uses GPU when tables are resident (`PlannerOptions.device_tables`: 22/22 SF10 wins on RTX 3090).
- **Fixed in Wave 4 (`61b4403`, awaiting Colab SF100 re-runs):**
  1. Compact `UInt8`/`Int32` GPU residency cuts SF100 VRAM from `~87 GiB` → `~31 GiB` (all 8 tables fit on H100 80 GB and Blackwell 96 GB, with 2.5–3.5× less HBM bandwidth).
  2. Lock-free Mode 0 GPU 128-bit wide sums (`SMALL=96`, `NWARPS*ns` SMEM) + SIMD `>> 32` shift/mask in `OP_IDIV`/`OP_IMOD` + upfront wide-sum prediction eliminate the SF100 Q1 SMEM atomic bottleneck, 6B 64-bit divisions, and doomed first pass.
  3. Dynamic VRAM-aware GPU hashed group-by cap up to 32M slots eliminates the SF100 Q4/Q10/Q13 4M-slot retries.
- **The Apple GPU** is slower than the M4's own CPU on scans (F-213, F-215).

Footprint: the `mx` binary 6.2 MB, kernels 3.5 MB and the Mojo runtime 3.3 MB, about 13 MB in all, against DuckDB's 60 MB library.
