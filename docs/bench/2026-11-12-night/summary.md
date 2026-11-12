# Night scoreboard 2026-11-12: Linux (24 cores + RTX 3090) and M4 Mac

`scripts/night_bench.sh`: `scripts/gate_scoreboard.py` in three stages per machine. Each stage is `mx sql` against DuckDB on typed TPC-H Parquet (DuckDB's dbgen), with a fresh process for each engine, query and run. Tables load outside the clock, there's no warm-up, and each figure is the median of 3. Every stage finished before the 06:00 deadline, so none is partial.

- **Linux**: main at 2fadfb0 (engine), driver a29c633, DuckDB 1.5.1, 00:58-05:11 PST. Reports: [sf1-all](sf1-all.md), [sf10-tpch](sf10-tpch.md), [sf10-random-cpu](sf10-random-cpu.md).
- **M4 Mac** (10 cores, 16 GB): main at 2fadfb0, DuckDB 1.5.6, 00:58-03:31 PST. Reports: [sf1-all](../2026-11-12-m4-night/sf1-all.md), [sf10-tpch](../2026-11-12-m4-night/sf10-tpch.md), [sf10-random-cpu](../2026-11-12-m4-night/sf10-random-cpu.md).

**Correctness: 1,488 of 1,488 results equal DuckDB on each machine** (every device, every query). No mismatches.

**Load.** Nothing else ran on either machine. The only other activity on Linux was a light HTML-editing session, and the Mac had no other jobs. The 1-minute load includes the benchmark's own engines, which use every core.

| machine | median load | max load | runs over 4 |
|---|---:|---:|---:|
| Linux | 2.0-2.8 | 7 | 218 of 2,328 (9%), mostly in the SF10 random stage |
| M4 | 2.3-2.9 | 4 | 15 of 2,328 |

By the "max under 4" rule only the M4 run counts as quiet. Linux was quiet apart from the benchmark itself.

## Ranking: what to fix first (owner 2026-11-12: beat DuckDB on Linux, fix on both machines)

Ordered by cost. There are no correctness mismatches to put first.

| # | cause | evidence (omxcore / DuckDB ms, cpu, median) | machines | ticket |
|---|---|---|---|---|
| 1 | Forced `--device gpu` pays for a GPU upload or start-up before it decides the query runs on the CPU | SF10 Q15 runs on the CPU but takes 996 ms vs 57 ms on the cpu device (Linux) and 3,681 vs 81 (M4); SF1 r17, a join on the CPU: 167 vs 1.1 ms | both | **F-216** (new) |
| 2 | Subquery-shaped plans: a correlated aggregate or a nested IN | SF10 Q17 310/57, Q21 1356/348, Q20 138/61, Q22 101/47, Q2 98/29 (Linux); M4 Q21 1708/501, Q17 465/146, Q2 64/18 | both | F-201 (gaps) |
| 3 | Multi-way join pipelines | SF10 Q5 334/76, Q7 228/92, Q8 168/74, Q3 206/91 (Linux); M4 SF1 Q3, Q5, Q7, Q8 at 2.3-3.1x | both | F-202, F-205 item 2, F-161 |
| 4 | Q11-shaped HAVING over a scalar subquery | SF10 Q11 117/17 (Linux), 73/10 (M4): the worst ratio on both | both | F-201 (gaps) |
| 5 | Random-suite losses | SF10 r68 316/69, r43 1283/428, r95 806/303, r70 91/30, r12 20/9 (Linux) | Linux mostly | F-207 follow-up |
| 6 | The forced GPU, even when it runs on the GPU: per-query start-up plus copy, about 170-280 ms on the 3090 and 25-150 ms on the M4 | Linux SF1 Q6 272/6.9; M4 SF10 Q6 3,243/126 | both | F-213 (M4), F-215 (M4 kernel); AUTO already avoids it |

AUTO matched the CPU device on every query: it never picked the GPU, since a fresh process has no table resident on the GPU. That's the cost rule working, not a loss.

## Linux: 24-core CPU, RTX 3090

| set | cpu | gpu (forced) | auto |
|---|---|---|---|
| random SF1 (100) | **85 / 100 faster, 1.77x** | 45 / 100, 0.36x | 86 / 100, 1.79x |
| random SF10 (100) | **74 / 100 faster, 1.44x** | not run | not run |
| TPC-H SF1 (22) | 8 / 22, 0.81x | 1 / 22, 0.13x | 8 / 22, 0.81x |
| TPC-H SF10 (22) | 4 / 22, 0.56x | 0 / 22, 0.24x | 4 / 22, 0.55x |

Ratios are geometric means of DuckDB's time over omxcore's, so above 1x means omxcore is faster. Total time:

| set | omxcore cpu | DuckDB |
|---|---:|---:|
| TPC-H SF1 | 592 ms | 453 ms |
| TPC-H SF10 | 5,356 ms | 2,888 ms |
| random SF1 | 1,319 ms | 1,516 ms |
| random SF10 | 11,523 ms | 12,034 ms |

Against the previous Linux run (2026-11-06, under load 11-13 and cut short):

| set | 2026-11-06 | now |
|---|---|---|
| random SF1 | 84 / 100, 1.58x | 85 / 100, 1.77x |
| random SF10 | 38 / 59, 1.26x | 74 / 100, 1.44x |
| TPC-H SF1 | 7 / 22, 0.76x | 8 / 22, 0.81x |
| TPC-H SF10 | 3 / 22, 0.51x | 4 / 22, 0.56x |

**NVIDIA RTX 3090: the first numbers on the current engine.** A forced `--device gpu` ran 39 of 144 queries on the GPU and the rest on the CPU (joins and queries without aggregates). On the GPU, each query uploads its tables in a fresh process. That costs about 170-280 ms at SF1 and 0.5-1 s at SF10, against a few milliseconds of compute. GPU over DuckDB was 0.01-0.38x at SF1. At SF10 the best were Q9 0.60x and Q13 0.56x. AUTO saw that cost and stayed on the CPU every time. The GPU only pays when the table is already on it (a `DeviceTable` in a long-lived process), which this one-process-per-query benchmark doesn't measure.

Worst cpu ratios (omxcore / DuckDB): SF10 Q11 6.7x, Q17 5.4x, r68 4.6x, Q5 4.4x, Q21 3.9x, Q2 3.4x, r43 3.0x, r70 3.0x; SF1 r95 2.8x, Q2 2.5x, Q11 2.5x, r73 2.4x, r43 2.3x.

## M4 Mac: 10-core CPU, Apple GPU

| set | cpu | gpu (forced) | auto |
|---|---|---|---|
| random SF1 (100) | **90 / 100 faster, 2.01x** | 47 / 100, 0.60x | 89 / 100, 2.01x |
| random SF10 (100) | **87 / 100 faster, 1.87x** | not run | not run |
| TPC-H SF1 (22) | 4 / 22, 0.68x | 1 / 22, 0.22x | 4 / 22, 0.68x |
| TPC-H SF10 (22) | **10 / 22, 0.83x** | 4 / 22, 0.44x | 11 / 22, 0.86x |

Total time:

| set | omxcore cpu | DuckDB |
|---|---:|---:|
| TPC-H SF1 | 417 ms | 286 ms |
| TPC-H SF10 | 7,320 ms | 5,717 ms |
| random SF1 | 661 ms | 1,094 ms |
| random SF10 | 10,156 ms | 19,022 ms |

Against 2026-11-06 (random SF1 over 50 queries, load about 2.6): random SF1 went from 45 / 50 at 1.89x to 90 / 100 at 2.01x, and TPC-H SF1 from 4 / 22 at 0.67x to 4 / 22 at 0.68x. SF10 is measured for the first time.

The forced Apple GPU ran 38 of 144 queries on the GPU. SF10 Q9 was 1.05x DuckDB and Q13 0.90x, but scans are 25x behind (SF10 Q6: 3,243 vs 126 ms). That's the upload and the kernel (F-213, F-215).

Worst cpu ratios: SF10 Q11 7.1x, Q2 3.5x, Q21 3.4x, Q17 3.2x; SF1 Q8 3.1x, Q11 2.7x, Q17 2.6x, Q22 (SF10) 2.4x, Q3 2.4x, r3 2.4x.

## What to quote

- **Random queries, SF1, CPU:** 85 / 100 faster than DuckDB at 1.77x on Linux, and 90 / 100 at 2.01x on the M4. These are the numbers for the forum reply. The old graphic's "85 / 100, 1.80x" sits within a few percent of the Linux run, and AUTO measured 86 / 100 at 1.79x.
- **TPC-H:** DuckDB is still ahead in total on both machines: 0.56x at SF10 on Linux, 0.83x on the M4. Say so.
- **The 0.6.0 claim "TPC-H SF10 3.15 s vs DuckDB 5.08 s" is retired.** It came from a different harness ([m2s-engine.md](../m2s-engine.md)): hand-written LazyFrame plans from Python, with some steps in PyArrow or NumPy, against DuckDB through Python. Tonight's run is the 22 standard SQL texts through `mx sql` on typed DECIMAL and DATE data, where DuckDB runs SF10 in 2.89 s.
