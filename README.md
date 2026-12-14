# omxcore

**The data engine for the agent era.**

omxcore runs SQL on your CPU *and* your GPU, over the CSV and Parquet files you already have. It's one native library,
written in Mojo, with no Python inside. Apps link it like SQLite. Agents talk to it in JSON.

### ✨ [Read the story →](https://abhisheksreesaila.github.io/omxcore/story.html) · ▶ [Watch it as slides](https://abhisheksreesaila.github.io/omxcore/deck.html)
The journey, why Mojo, why it's built for agents, the numbers, and where it's going.

[![Story](https://img.shields.io/badge/the%20story-read-0e7c86)](https://abhisheksreesaila.github.io/omxcore/story.html) [![Mojo](https://img.shields.io/badge/written%20in-Mojo%201.1-0e7c86)](https://github.com/abhisheksreesaila/omxcore/tree/main/mojo) [![PyPI](https://img.shields.io/pypi/v/mxframe?label=PyPI%20(mxframe)&color=5d6571)](https://pypi.org/project/mxframe/) [![License](https://img.shields.io/badge/license-Apache--2.0-5d6571)](LICENSE)

- **Your files stay yours.** No import, no new format. Point it at a CSV or a Parquet file and ask.
- **Your hardware, all of it.** CPU or GPU, chosen per query, with the reason.
- **Answers an agent can trust.** Exact decimals, errors with a line, a column and a hint, a note for every decision.

## Try it

```sh
mx sql "SELECT region, sum(revenue) AS revenue FROM 'orders.csv' GROUP BY region"    # JSON out, no Python
```

```python
import omxcore as mx   # 0.6.0 from PyPI: pip install "mxframe[runtime,sql]", then import mxframe as mx

out = mx.sql("SELECT dept, SUM(x) AS s FROM t GROUP BY dept ORDER BY dept", t=mx.scan_parquet("t.parquet").compute())
print(out.compute())
```

## Latest numbers (2026-12-13)

The `mx sql` engine against DuckDB 1.5.1, every answer verified equal to DuckDB's (0 mismatches). "Faster" counts queries where omxcore
wins; the ratio is the geometric mean of DuckDB's time over ours (above 1x means omxcore is faster).

### Fresh-process CLI (`mx sql`, CPU device, median of 3)

One fresh process per query, tables loaded outside the clock, no warm-up. Random queries are 100 seeded SQL queries over the TPC-H tables
(`scripts/bench_random/`).

| machine, CPU device | random SF1 | random SF10 | TPC-H SF1 | TPC-H SF10 |
|---|---|---|---|---|
| Linux, 24 cores (2026-12-13) | **94 / 100, 2.00x** | **74 / 100, 1.44x** *(Nov 12)* | **18 / 22, 1.33x** | **13 / 22, 1.16x** *(1.29x SUM)* |
| Colab G4 Xeon, 48 cores (2026-12-13) | **94 / 100, 2.74x** | — | **19 / 22, 1.66x** *(21/22 within 10%)* | **14 / 22, 1.25x** *(18/22 within 10%)* |
| M4 Mac, 10 cores *(2026-11-12)* | **90 / 100, 2.01x** | **87 / 100, 1.87x** | 4 / 22, 0.68x | 10 / 22, 0.83x |

### In-memory, GPU-resident & AUTO (tables preloaded in RAM / VRAM outside the clock)

When tables live in GPU memory (`PlannerOptions.device_tables`, stored compactly as `UInt8` / `Int32` / `Int64` — `3.0 GB` for all 8 SF10 tables, `~31 GB` at SF100) in a long-lived process — matching DuckDB's preloaded in-memory tables — omxcore fuses single/star joins, hashed group-by, and bitmask filters directly on the GPU, and `AUTO` automatically matches Resident GPU with zero manual device selection:

| hardware | workload | omxcore CPU vs DuckDB | omxcore Resident GPU vs DuckDB |
|---|---|---|---|
| Linux 24-core + RTX 3090 (24 GB) | TPC-H SF10 (all 22 queries) | **15 / 22, 1.21x gm (1.35x SUM)** | **22 / 22, 2.09x gm (1.94x SUM)** *(AUTO: 22/22, 1,540 ms)* |
| Colab 12-core Xeon + NVIDIA A100 (40 GB) | TPC-H SF10 (all 22 queries) | **19 / 22, 1.28x gm (1.35x SUM)** | **21 / 22, 2.50x gm (2.24x SUM)** |
| Colab 48-core Xeon + RTX PRO 6000 Blackwell (96 GB) | TPC-H SF10 (all 22 queries) | **15 / 22, 1.35x gm (1.41x SUM)** | **20 / 22, 1.84x gm (1.72x SUM)** |
| Colab 48-core Xeon + RTX PRO 6000 Blackwell (96 GB) | TPC-H SF100 (16 queries, 600M rows) | **15 / 16, 2.90x gm (4.99x SUM)** | **15 / 16, 3.31x gm (4.94x SUM)** |

Where it's behind: on fresh-process CPU at SF10, DuckDB still leads on narrow uncompressed scans (Q6, Q12) and a few single-table/subquery
shapes (Q3, Q11, Q16, Q20). In a fresh process, `AUTO` matches `CPU` identically (17/22, 1.33x vs 17/22, 1.33x on SF1) because copying a
table over PCIe costs more than a single query; with resident `device_tables`, `AUTO` tracks `GPU` (`1,540 ms` vs `1,532 ms` on SF10 RTX 3090).
Wave 4 (`61b4403`, reviewed `PASS`) fixes the SF100 GPU bottlenecks exposed by G4/H100 profiling (compact `UInt8`/`Int32` residency so all 8
SF100 tables fit in `~31 GB` on H100 80 GB & Blackwell 96 GB, lock-free Mode 0 128-bit wide sums with SIMD `>> 32` shift, and dynamic 32M
GPU hash group-by) — Colab Wave 4 SF10/SF100 re-runs are currently queued. Size: about 13 MB against DuckDB's 60 MB. Full per-query tables,
load averages, and reproduction commands: [docs/bench/STATUS.md](docs/bench/STATUS.md).

## Read on

| | |
|---|---|
| ✨ [The story](https://abhisheksreesaila.github.io/omxcore/story.html) | why omxcore, why Mojo, why it's built for agents |
| ⚡ [The engine](https://abhisheksreesaila.github.io/omxcore/engine.html) | what it does and how it got fast, every number ([long form](docs/mojo-engine.md)) |
| 📊 [Benchmarks](https://abhisheksreesaila.github.io/omxcore/benchmarks.html) | every TPC-H query against DuckDB and Polars |
| 🧭 [CPU or GPU](https://abhisheksreesaila.github.io/omxcore/auto-mode.html) | how AUTO decides where a query runs |
| 📘 [Reference](docs/reference.md) | install, the Python API tables, the latest release, the Mojo example |
| 🔥 [Mojo API](docs/omxcore-mojo-api.md) | tables, frames, SQL, jobs and blocks, with no Python |
| 🤖 [Robotics](examples/robot/) | LeRobot datasets: SQL, GPU video decode, search by example, export; `pixi run robot-quickstart-py` |
| 🧱 [Internals](https://abhisheksreesaila.github.io/omxcore/internals.html) | how a query runs, layer by layer |
| 🗺️ [Where it's going](docs/briefs/positioning.md) | the positioning and the path |

Build from source with [pixi](https://pixi.sh): `git clone https://github.com/abhisheksreesaila/omxcore && cd omxcore && pixi install && pixi run test`. [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · License: [Apache-2.0](LICENSE).
