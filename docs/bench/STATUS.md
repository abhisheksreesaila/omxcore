# omxcore vs DuckDB: current numbers

Only the latest verified measurements are listed here. Older reports are in [archive/](archive/) and the per-milestone files in this folder, and they're history: don't quote them.

**Measured 2026-12-13 at `perf-beat-duckdb` (`b8a27e0` / reviewed `e2f5c0b`, Waves 1–3).** Earlier baseline (2026-11-12 at `2fadfb0`): [2026-11-12-night/summary.md](2026-11-12-night/summary.md).

**Method:**
- **Fresh-process CLI (`scripts/gate_scoreboard.py`):** `mx sql --stream never` against DuckDB 1.5.1, the 22 TPC-H SQL texts and 100 seeded random queries (`scripts/bench_random/`), on typed TPC-H Parquet. Fresh process per `(engine, query, run)`, tables loaded outside the clock, no warm-up, median of 3. Every result checked equal to DuckDB's (0 differences).
- **In-memory & GPU-resident:** Single process with all 8 TPC-H tables preloaded outside the clock (RAM for DuckDB & omxcore CPU; VRAM via `PlannerOptions.device_tables` for omxcore Resident GPU), median of 3 (SF10) or 2 (SF100), 22/22 bit-exact CPU/GPU parity.

"Faster" counts queries where omxcore wins; ratios are DuckDB time / omxcore time (above 1x means omxcore is faster).

## Linux: 24-core CPU, RTX 3090 (24 GB), DuckDB 1.5.1

### Fresh-process CLI ([SF1](2026-12-13-wave3/sf1-cpu.md), [SF10 TPC-H](2026-12-13-wave3/sf10-tpch-cpu.md), [SF10 random (Nov 12)](2026-11-12-night/sf10-random-cpu.md))

| set | cpu (wins, geo. mean) | SUM (DuckDB vs omxcore) | equal DuckDB |
|---|---|---|---|
| random queries, SF1 | **94 / 100, 2.00x** (PASSES 90% gate) | — | 100 / 100 |
| random queries, SF10 *(2026-11-12)* | **74 / 100, 1.44x** | — | 100 / 100 |
| TPC-H, SF1 | **18 / 22, 1.33x** | — | 22 / 22 |
| TPC-H, SF10 | **13 / 22, 1.16x** (16 within 10%) | 2,785 ms vs **2,165 ms (1.29x)** | 22 / 22 |

Load during 2026-12-13 SF10 CLI run: median 2.9, max 6.8 (including benchmark engines).

### In-memory & Resident GPU ([SF10 in-memory](2026-12-13-wave3/sf10-inmem.md))

| set | cpu (in-memory) | resident GPU (RTX 3090) | equal DuckDB |
|---|---|---|---|
| TPC-H, SF10 (all 22 queries) | **15 / 22, 1.21x gm, 1.35x SUM** (2,141 ms vs 2,882 ms) | **22 / 22, 2.09x gm, 1.94x SUM** (1,484 ms vs 2,882 ms) | 22 / 22 |

## Colab G4: 48-core Xeon, NVIDIA RTX PRO 6000 Blackwell (96 GB), 176 GB RAM, DuckDB 1.5.1

### TPC-H SF100 In-Memory — 600M `lineitem` rows ([SF100 report](2026-12-13-wave3/sf100-g4-blackwell.md))

Measured at `f438b29` (Wave 2E, prior to Wave 3); 6 of 8 tables (`lineitem`, `orders`, `partsupp`, `supplier`, `nation`, `region`) uploaded to 96 GB VRAM in 3.5 s.

| set | cpu (48-core Xeon) | resident GPU (Blackwell 96 GB) |
|---|---|---|
| TPC-H, SF100 (16 queries) | **15 / 16, 2.90x gm, 4.99x SUM** (7,674 ms vs 38,287 ms) | **15 / 16, 3.31x gm, 4.94x SUM** (7,743 ms vs 38,287 ms) |

Highlights on SF100 Resident GPU: Q18 **37.0x** (264 ms vs 9,748 ms), Q9 **11.1x** (1,110 ms vs 12,310 ms), Q12 **6.25x**, Q8 **5.67x**, Q17 **4.36x**, Q7 **3.70x**, Q14 **3.66x**, Q19 **3.54x**, Q6 **3.22x**.

## M4 Mac: 10-core CPU, Apple GPU, DuckDB 1.5.6 *(2026-11-12, pre-Waves 1–3)* ([SF1](2026-11-12-m4-night/sf1-all.md), [SF10 TPC-H](2026-11-12-m4-night/sf10-tpch.md), [SF10 random](2026-11-12-m4-night/sf10-random-cpu.md))

| set | cpu | auto | gpu (forced) |
|---|---|---|---|
| random queries, SF1 | **90 / 100, 2.01x** | 89 / 100, 2.01x | 47 / 100, 0.60x |
| random queries, SF10 | **87 / 100, 1.87x** | | |
| TPC-H, SF1 | 4 / 22, 0.68x | 4 / 22, 0.68x | 1 / 22, 0.22x |
| TPC-H, SF10 | 10 / 22, 0.83x | 11 / 22, 0.86x | 4 / 22, 0.44x |

## Where DuckDB still wins

- **Fresh-process CPU on narrow scans and a few SF10 shapes:** DuckDB compresses integer/date/decimal columns aggressively (4–16× narrower than uncompressed 8-byte `Int64`), keeping it slightly ahead on Q6, Q12, Q3, Q11, Q16, and Q20 on CPU.
- **Forced GPU (`--device gpu`) in a fresh process:** Uploading tables over PCIe per query costs ~170–280 ms on a 3090 (or seconds at SF100). AUTO stays on CPU for fresh-process queries; GPU acceleration pays off when tables live on the device (`PlannerOptions.device_tables`).
- **SF100 GPU 128-bit overflow retry:** At SF100 (600M rows), Q1's scale-6 revenue sum overflows `int64` and retries in 128-bit mode on CPU (2,069 ms vs 1,422 ms CPU, still 3.20x faster than DuckDB's 6,612 ms).
- **The Apple GPU** is slower than the M4's own CPU on scans (F-213, F-215).

Footprint: the `mx` binary 6.2 MB, kernels 3.5 MB and the Mojo runtime 3.3 MB, about 13 MB in all, against DuckDB's 60 MB library.
