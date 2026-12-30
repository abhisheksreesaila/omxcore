# omxcore

**Faster than DuckDB on all 22 TPC-H queries — on both Apple Silicon (M4) and Linux (RTX 3090), CPU and GPU.**

`omxcore` is one ~13 MB native Mojo SQL, Arrow, and GPU JIT engine with no Python inside. Native Mojo apps (`omxplorer`, `mx`) link `omxcore.mojoc` directly; Python users get a zero-dependency SQL + two-way Arrow PyCapsule front-end over one shared C-ABI library (`libomxcore`).

### ✨ [Live cover page & interactive results →](https://omxlabs.tech/omxcore/) · 🤗 [Reproduce on Hugging Face →](https://huggingface.co/datasets/omxlabs/omxcore-benchmarks) · 🚀 [GPU JIT deep dive →](https://abhisheksreesaila.github.io/omxcore/gpu-jit.html)

[![Benchmarks on HF](https://img.shields.io/badge/Hugging%20Face-omxlabs%2Fomxcore--benchmarks-0e7c86)](https://huggingface.co/datasets/omxlabs/omxcore-benchmarks) [![Site](https://img.shields.io/badge/omxlabs.tech-omxcore-0e7c86)](https://omxlabs.tech/omxcore/) [![Mojo](https://img.shields.io/badge/written%20in-Mojo-0e7c86)](https://github.com/abhisheksreesaila/omxcore/tree/main/mojo) [![License](https://img.shields.io/badge/license-MIT-5d6571)](https://github.com/abhisheksreesaila/omxcore/blob/main/LICENSE)

- **22 / 22 faster than DuckDB on Mac & Linux.** Beats DuckDB on CPU alone (`3.48×` M4, `1.63×` Linux) and pulls further ahead with runtime GPU JIT (`4.88×` Metal 3.2 zero-copy on M4, `2.46×` PTX 7.0 on RTX 3090, `9.29×` on SF100 Blackwell).
- **Open & reproducible.** Exact typed Parquet datasets (SF1 & SF10 + `SHA256SUMS`) and a 1-file verification script live at [`omxlabs/omxcore-benchmarks`](https://huggingface.co/datasets/omxlabs/omxcore-benchmarks). Run it on your hardware — if any answer disagrees with DuckDB, open an issue.
- **Zero-dependency Python + Arrow PyCapsule.** Pure stdlib `ctypes`, zero mandatory `numpy`/`pyarrow`/`modular` deps, two-way zero-copy Arrow interop with Polars, PyArrow, DuckDB, and Pandas.

## Try it in your browser

Nothing to install, and it works from Windows too. Three short lessons about real taxi rides, on Google's free computers:

1. **[Start here](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/01_start_here.ipynb)**: ask three million rides a question.
2. **[Why is it fast?](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/02_why_is_it_fast.ipynb)**: race it against pandas, Polars and DuckDB. It doesn't win them all.
3. **[Meet the GPU](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/03_meet_the_gpu.ipynb)**: the same questions on a graphics card Google lends you for free.

Then eleven smaller ones, in any order: [Bring your data](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/04_bring_your_data.ipynb) · [Take your answer with you](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/05_take_your_answer.ipynb) · [SQL in seven small steps](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/06_sql_basics.ipynb) · [Put two tables together](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/07_joining_tables.ipynb) · [Running totals, ranks and steps](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/08_windows_and_steps.ipynb) · [Dates, text and exact money](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/09_dates_text_money.ipynb) · [Read the plan](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/10_read_the_plan.ipynb) · [Files bigger than your memory](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/11_bigger_than_memory.ipynb) · [Let omxcore choose the chip](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/12_auto_mode.ipynb) · [To the GPU and back](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/13_to_the_gpu_and_back.ipynb) · [The big race](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/14_the_big_race.ipynb).

The ideas behind them, in plain words: [Learn omxcore](https://omxlabs.tech/omxcore/learn.html).

## Install

```sh
pip install omxcore              # Linux x86-64, or a Mac with an M-series chip. No dependencies, no GPU needed
pip install "omxcore[robot]"     # and robot datasets: LeRobot v3, ROS 2 .mcap bags, Hugging Face
```

```python
import omxcore

r = omxcore.sql("SELECT region, SUM(revenue) AS revenue FROM 'orders.csv' GROUP BY region")
print(r.fetchall())     # or r.to_polars(), r.to_pandas(), r.to_arrow()
print(r.notes)          # what the query did, and why it ran on the CPU or the GPU
```

```python
import omxcore.robot as robot

ds = robot.open("lerobot/svla_so100_pickplace")      # or a folder, or a .mcap bag
print(ds.sql("SELECT episode_index, length FROM episodes ORDER BY length DESC LIMIT 5").to_pylist())
ds.export("picked", episodes=[3, 5, 7])              # a new LeRobot v3 dataset
```

**[Get started](https://omxlabs.tech/omxcore/start.html)** has both with their output. [Python reference](https://github.com/abhisheksreesaila/omxcore/blob/main/docs/reference.md).

### Use it with your agent

Give this to Claude Code, Codex, Cursor or whichever agent you use:

```text
Read https://omxlabs.tech/omxcore/llms.txt and install omxcore in this project.
Open the robot dataset in ./data and tell me which five episodes are longest.
Export them as a new LeRobot dataset in ./longest.
```

### Build it yourself

With [pixi](https://pixi.sh): `pixi install`, then `pixi run build-capi` (the library Python loads), `pixi run build-mx` (the `mx` command
line) and `pixi run test`. A build needs Mojo 1.3, which pixi installs.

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
- **Methodology:** In-memory preloaded (RAM for DuckDB & omxcore CPU; compact VRAM / zero-copy unified memory for Resident GPU/AUTO), median of 3 (SF10) or 2 (SF100). Queries are TPC-H–derived (unofficial). Binary footprint: ~13 MB vs DuckDB's 60 MB. Full per-query tables & CLI scoreboards: [docs/bench/STATUS.md](https://github.com/abhisheksreesaila/omxcore/blob/main/docs/bench/STATUS.md).

## Reproduce on your hardware (Hugging Face)

Download the exact typed SF1 (`311 MiB`) or SF10 (`3.3 GiB`) Parquet files and run the standalone parity + latency verifier against DuckDB:

```bash
curl -fsSLO https://huggingface.co/datasets/omxlabs/omxcore-benchmarks/resolve/main/reproduce.py
python reproduce.py --repo omxlabs/omxcore-benchmarks --scale sf1 --verify-sha256 --out results.json
```

SF1 checks the answers; it is too small to show the gaps in the table above (on an M4 laptop omxcore and DuckDB come out about level). For those, use `--scale sf10`.

If any answer disagrees with DuckDB or your numbers look unexpected, [open an issue](https://github.com/abhisheksreesaila/omxcore/issues) with `results.json`.

## Read on

| | |
|---|---|
| 🤗 [Reproducible Benchmarks](https://huggingface.co/datasets/omxlabs/omxcore-benchmarks) | SF1 & SF10 typed Parquet + `SHA256SUMS` + `reproduce.py` on Hugging Face |
| 🚀 [GPU JIT](https://abhisheksreesaila.github.io/omxcore/gpu-jit.html) | why SQL needs a runtime GPU compiler (PTX & Metal), live animated simulator, and why vectorized engines retrofit GPUs |
| ✨ [The story](https://abhisheksreesaila.github.io/omxcore/story.html) | why omxcore, why Mojo, why it's built for agents |
| ⚡ [The engine](https://abhisheksreesaila.github.io/omxcore/engine.html) | what it does and how it got fast, every number ([long form](https://github.com/abhisheksreesaila/omxcore/blob/main/docs/mojo-engine.md)) |
| 📊 [Benchmarks](https://abhisheksreesaila.github.io/omxcore/benchmarks.html) | every TPC-H query against DuckDB and Polars |
| 📘 [Reference](https://github.com/abhisheksreesaila/omxcore/blob/main/docs/reference.md) | install, API tables, and examples |
| 🔥 [Mojo API](https://github.com/abhisheksreesaila/omxcore/blob/main/docs/omxcore-mojo-api.md) | tables, frames, SQL, jobs and blocks, with no Python |
| 🤖 [Robotics](https://github.com/abhisheksreesaila/omxcore/tree/main/examples/robot/) | `omxcore.robot` for LeRobot v3 datasets: SQL, GPU video decode, search by example, export |

Build from source with [pixi](https://pixi.sh): `git clone https://github.com/abhisheksreesaila/omxcore && cd omxcore && pixi install && pixi run build-capi && pixi run test`. [Changelog](https://github.com/abhisheksreesaila/omxcore/blob/main/CHANGELOG.md) · [Contributing](https://github.com/abhisheksreesaila/omxcore/blob/main/CONTRIBUTING.md) · License: [MIT](https://github.com/abhisheksreesaila/omxcore/blob/main/LICENSE).

The wheels on PyPI also contain Modular's runtime libraries, which are not MIT: they come under the [Modular MAX License](https://github.com/abhisheksreesaila/omxcore/blob/main/licenses/MODULAR_MAX_LICENSE.txt)
of 21 October 2026 ([third-party notices](https://github.com/abhisheksreesaila/omxcore/blob/main/THIRD_PARTY_NOTICES.md)). omxcore is independent, and not affiliated with or endorsed by Modular.
