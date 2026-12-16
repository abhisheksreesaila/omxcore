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

## Latest numbers (2026-12-16 · Wave 7C)

`omxcore` vs **DuckDB** (`1.5.1` Linux, `1.5.6` M4), every answer verified bit-exact (`0` mismatches). One ~13 MB Mojo engine with a runtime GPU JIT (pure Mojo → PTX 7.0 on NVIDIA, Metal 3.2 zero-copy unified memory on Apple Silicon).

| Machine | Mode | TPC-H SF10 *(60M rows, In-Mem)* | TPC-H SF100 *(600M rows, In-Mem)* |
|---|---|---:|---:|
| **Apple M4 Laptop** *(10c + Metal 3.2, 46 ms zero-copy pin)* | **GPU (Metal JIT)** | **22 / 22 · 4.88× SUM · 5.01× gm** *(1.44 s vs 7.01 s)* | — |
| | CPU | **22 / 22** · 3.48× SUM · 3.21× gm *(2.01 s)* | — |
| **Home Linux** *(24c + RTX 3090 24 GB, PTX 7.0 JIT)* | **GPU / AUTO** | **22 / 22 · 2.46× SUM · 3.55× gm** *(1.29 s vs 3.18 s)* | *exceeds 24 GB VRAM* |
| | CPU | **22 / 22** · 1.63× SUM · 1.59× gm *(1.96 s)* | — |
| **Colab G4 Blackwell** *(48c + RTX PRO 6000 96 GB, W6.4)* | **AUTO** | **22 / 22 · 2.04× SUM · 2.18× gm** *(550 ms vs 1.12 s)* | **22 / 22 · 9.29× SUM · 4.58× gm** *(5.81 s vs 53.94 s)* |
| **Colab H100** *(26c + H100 80 GB HBM3, W6.4)* | **AUTO** | **21 / 22 · 2.00× SUM · 2.26× gm** *(GPU 22/22 2.33×)* | **20 / 22 · 2.15× SUM · 2.37× gm** *(11.7 s vs 25.2 s)* |
| **Colab A100** *(12c + A100 40 GB, W6.4)* | **AUTO** | **22 / 22 · 2.60× SUM · 3.13× gm** *(2.22 s vs 5.77 s)* | *83 GB RAM: DuckDB spills* |

- **Apple M4 Laptop (Metal 3.2 zero-copy, 22/22 wins):** Q1 **45.8×** (`19.1 ms` vs `873 ms`), Q19 **44.7×** (`12.6 ms` vs `564 ms`), Q14 **27.7×** (`8.8 ms`), Q6 **16.9×** (`7.0 ms`), Q9 **5.2×** (`235 ms` vs `1.23 s`) — all 8 SF10 tables pinned in `45.8 ms` with zero bytes copied.
- **Home RTX 3090 (PTX 7.0 JIT, 22/22 wins):** Q1 **51.2×** (`3.0 ms` vs `155 ms`), Q6 **38.9×** (`1.2 ms` vs `49 ms`), Q19 **16.4×** (`9.7 ms`), Q14 **8.5×** (`8.5 ms`), Q18 **7.4×** (`54.8 ms` vs `406 ms`).
- **1-Billion-Row Parquet → Compact GPU AUTO (RTX 3090):** streams 1B rows (`2.05 GB` ZSTD) straight into `13.0 GiB` VRAM — **5 / 5 wins, 6.53× SUM** (`1.22 s` vs `7.94 s`; 1M-group agg **17.0×**).
- **Methodology:** In-memory preloaded (RAM for DuckDB & omxcore CPU; compact VRAM / zero-copy unified memory for Resident GPU/AUTO), median of 3 (SF10) or 2 (SF100). Binary footprint: ~13 MB vs DuckDB's 60 MB. Full per-query tables & CLI scoreboards: [docs/bench/STATUS.md](docs/bench/STATUS.md).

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
