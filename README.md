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

## Latest numbers (2026-12-14)

`omxcore` vs **DuckDB 1.5.1**, every answer verified equal to DuckDB (0 mismatches). Use **`AUTO`** — it picks GPU when tables are resident in VRAM (stored compactly as `UInt8` / `Int32` / `Int64`: `3.0 GB` for all 8 SF10 tables, `30.8 GB` for all 8 SF100 tables) and CPU automatically otherwise, with zero manual device flags.

| Machine | Mode | Random SF1 (CLI) | TPC-H SF1 (CLI) | TPC-H SF10 (In-Mem) | TPC-H SF100 (In-Mem, 600M rows) |
|---|---|---:|---:|---:|---:|
| **Colab G4 Blackwell** *(48c + RTX PRO 6000 96 GB)* | **AUTO** | **95 / 100** (2.89×) | **22 / 22** (1.87×) | **22 / 22** (**2.11× gm · 1.93× SUM**) | **21 / 22** (**4.53× gm · 7.41× SUM**) |
| | CPU | — | — | **18 / 22** (1.48× gm · 1.50× SUM) | **20 / 22** (3.08× gm · 5.12× SUM) |
| **Colab A100** *(12c + A100 40 GB)* | **AUTO** | — | — | **22 / 22** (**3.12× gm · 2.57× SUM**) | *queued* |
| | CPU | — | — | **20 / 22** (1.40× gm · 1.43× SUM) | *queued* |
| **Home Linux** *(24c + RTX 3090 24 GB)* | **AUTO** | **94 / 100** (2.00×) | 17 / 22 (1.33×) | **22 / 22** (**2.02× SUM**, 1,424 ms) | *exceeds 24 GB VRAM* |
| | CPU | **94 / 100** (2.00×) | 18 / 22 (1.33×) | 15 / 22 (1.21× gm) | — |
| **M4 Mac** *(10c, Nov 12)* | CPU | **90 / 100** (2.01×) | 4 / 22 (0.68×) | 10 / 22 (0.83× gm) | — |

- **Highlights:**
  - **22 / 22 PERFECT AUTO SWEEP on TPC-H SF10 across all three GPUs (Wave 5):** **A100** (`3.12×` gm · `2.57×` SUM, `2,320 ms` vs `5,967 ms`), **Blackwell G4** (`2.11×` gm · `1.93×` SUM, `581 ms` vs `1,123 ms` — plus **22 / 22** on SF1 CLI at `1.87×` and **95 / 100** on Random SF1 at `2.89×`), and **RTX 3090** (`2.02×` SUM, `1,424 ms`).
  - **Blackwell G4 SF100 AUTO (Wave 5, all 22 queries, 600M rows, `6.37 s` vs DuckDB `47.23 s`):** **21 / 22 wins, 7.41× SUM · 4.53× geo mean** (beating forced GPU `7.97 s` by 25%; Q18 **41.0×** in `268 ms`, Q1 **26.4×** in `258 ms`, Q9 **11.9×**, Q13 **10.2×**, Q19 **8.0×**, Q14 **6.6×**, Q2 **6.2×**; CPU alone wins **20 / 22** at **5.12× SUM**).
  - **1-Billion-Row Parquet → Compact GPU AUTO (Wave 6.2, Home RTX 3090):** streams `1,000,000,000` rows (`2.05 GB` ZSTD) directly into `13.0 GiB` compact VRAM without materializing a `40 GB` host table — **5 / 5 wins over DuckDB 1.5.1, 6.55× SUM** (`1.21 s` vs `7.94 s`, bit-exact parity): global agg **8.4×** (`97 ms`), 1M-group agg **17.0×** (`231 ms` vs `3,923 ms`), 1B×1M fused GPU join **3.8×** (`408 ms` vs `1,532 ms`).
- **Methodology:** CLI columns are fresh process per query (`--stream never`, tables loaded outside the clock, median of 3). In-Mem columns preload tables in RAM (DuckDB & omxcore CPU) or compact VRAM (omxcore Resident AUTO/GPU). Binary size: ~13 MB vs DuckDB's 60 MB. Full per-query tables and reproduction commands: [docs/bench/STATUS.md](docs/bench/STATUS.md).

## Read on

| | |
|---|---|
| ✨ [The story](https://abhisheksreesaila.github.io/omxcore/story.html) | why omxcore, why Mojo, why it's built for agents |
| ⚡ [The engine](https://abhisheksreesaila.github.io/omxcore/engine.html) | what it does and how it got fast, every number ([long form](docs/mojo-engine.md)) |
| 🚀 [GPU JIT](https://abhisheksreesaila.github.io/omxcore/gpu-jit.html) | why SQL needs a runtime GPU compiler (PTX & Metal), live animated simulator, and why vectorized engines retrofit GPUs |
| 📊 [Benchmarks](https://abhisheksreesaila.github.io/omxcore/benchmarks.html) | every TPC-H query against DuckDB and Polars |
| 🧭 [CPU or GPU](https://abhisheksreesaila.github.io/omxcore/auto-mode.html) | how AUTO decides where a query runs |
| 📘 [Reference](docs/reference.md) | install, the Python API tables, the latest release, the Mojo example |
| 🔥 [Mojo API](docs/omxcore-mojo-api.md) | tables, frames, SQL, jobs and blocks, with no Python |
| 🤖 [Robotics](examples/robot/) | LeRobot datasets: SQL, GPU video decode, search by example, export; `pixi run robot-quickstart-py` |
| 🧱 [Internals](https://abhisheksreesaila.github.io/omxcore/internals.html) | how a query runs, layer by layer |
| 🗺️ [Where it's going](docs/briefs/positioning.md) | the positioning and the path |

Build from source with [pixi](https://pixi.sh): `git clone https://github.com/abhisheksreesaila/omxcore && cd omxcore && pixi install && pixi run test`. [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · License: [Apache-2.0](LICENSE).
