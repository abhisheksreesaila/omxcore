# omxcore vs DuckDB: current numbers

Only the latest quiet-machine measurement is listed here. Older reports are in [archive/](archive/) and the per-milestone files in this folder, and they're history: don't quote them.

**Measured 2026-11-12, 01:00-05:11 PST, at main 2fadfb0.** Full write-up, with the fix ranking and the worst queries: [2026-11-12-night/summary.md](2026-11-12-night/summary.md).

**Method:** `mx sql` against DuckDB, the 22 TPC-H SQL texts and 100 seeded random queries (`scripts/bench_random/`), on typed TPC-H Parquet. There's a fresh process for each engine, query and run, tables load outside the clock, there's no warm-up, and each figure is the median of 3. All results on both machines equal DuckDB's. "Faster" counts the queries where omxcore wins; the ratio is the geometric mean of DuckDB's time over omxcore's, so above 1x means omxcore is faster. Reproduce with `scripts/night_bench.sh`, or `scripts/gate_scoreboard.py --sf 1 --devices cpu --repeats 3 --random 100`.

## Linux: 24-core CPU, RTX 3090, DuckDB 1.5.1 ([SF1](2026-11-12-night/sf1-all.md), [SF10 TPC-H](2026-11-12-night/sf10-tpch.md), [SF10 random](2026-11-12-night/sf10-random-cpu.md))

| set | cpu | auto | gpu (forced) |
|---|---|---|---|
| random queries, SF1 | **85 / 100, 1.77x** | 86 / 100, 1.79x | 45 / 100, 0.36x |
| random queries, SF10 | **74 / 100, 1.44x** | | |
| TPC-H, SF1 | 8 / 22, 0.81x | 8 / 22, 0.81x | 1 / 22, 0.13x |
| TPC-H, SF10 | 4 / 22, 0.56x | 4 / 22, 0.55x | 0 / 22, 0.24x |

Load: median 2.0-2.8 and max 7, including the benchmark's own engines. No other jobs ran.

## M4 Mac: 10-core CPU, Apple GPU, DuckDB 1.5.6 ([SF1](2026-11-12-m4-night/sf1-all.md), [SF10 TPC-H](2026-11-12-m4-night/sf10-tpch.md), [SF10 random](2026-11-12-m4-night/sf10-random-cpu.md))

| set | cpu | auto | gpu (forced) |
|---|---|---|---|
| random queries, SF1 | **90 / 100, 2.01x** | 89 / 100, 2.01x | 47 / 100, 0.60x |
| random queries, SF10 | **87 / 100, 1.87x** | | |
| TPC-H, SF1 | 4 / 22, 0.68x | 4 / 22, 0.68x | 1 / 22, 0.22x |
| TPC-H, SF10 | 10 / 22, 0.83x | 11 / 22, 0.86x | 4 / 22, 0.44x |

Load: median 2.3-2.9, max 4.

## Where DuckDB still wins

- **TPC-H in total, on both machines.** The gap is in subquery-shaped plans (Q17, Q21, Q20, Q22, Q2, Q11) and multi-way joins (Q5, Q7, Q8, Q3): 2-7x behind on those.
- **The forced GPU** (`--device gpu`) in a fresh process. Each query pays for start-up and a table upload of about 170-280 ms on the 3090 before a few milliseconds of compute, and it pays this even when the query then runs on the CPU (F-216). AUTO sees the cost and stays on the CPU, so `auto` tracks `cpu`. The GPU only pays when the table already lives on it in a long-lived process, which this benchmark doesn't measure.
- **The Apple GPU** is slower than the M4's own CPU on scans (F-213, F-215).

Footprint: the `mx` binary 6.2 MB, kernels 3.5 MB and the Mojo runtime 3.3 MB, about 13 MB in all, against DuckDB's 60 MB library.
