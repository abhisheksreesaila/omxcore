# omxcore

**A small, fast SQL engine for your CPU and GPU.** Written in Mojo, about 13 MB, with no Python dependencies.

<!-- speed:lede -->
With the tables already on the GPU, it answers the 22 TPC-H queries faster than DuckDB in total, at 60 million rows: **2.3 times** on an NVIDIA L4 and **1.2 times** on an Apple M4 laptop. On the laptop it loses ten of the 22: [see all the numbers](#how-fast).
<!-- /speed -->

[![PyPI](https://img.shields.io/pypi/v/omxcore?color=0e7c86)](https://pypi.org/project/omxcore/) [![License](https://img.shields.io/badge/license-MIT-5d6571)](https://github.com/abhisheksreesaila/omxcore/blob/main/LICENSE)

**[Website](https://omxlabs.tech/omxcore/)** · **[Get started](https://omxlabs.tech/omxcore/start.html)** · **[Learn](https://omxlabs.tech/omxcore/learn.html)** · **[Benchmarks](https://omxlabs.tech/omxcore/benchmarks.html)** · **[Python reference](https://github.com/abhisheksreesaila/omxcore/blob/main/docs/reference.md)**

## Install

```sh
pip install omxcore      # Linux x86-64 or Apple Silicon, no GPU needed
```

```python
import omxcore

r = omxcore.sql("SELECT region, SUM(revenue) AS revenue FROM 'orders.csv' GROUP BY region")
print(r.fetchall())     # or r.to_polars(), r.to_pandas(), r.to_arrow()
print(r.notes)          # what ran, and why it chose the CPU or the GPU
```

**Try it in your browser**, free on Google Colab: [1. Start here](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/01_start_here.ipynb) · [2. Why is it fast?](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/02_why_is_it_fast.ipynb) · [3. Meet the GPU](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/03_meet_the_gpu.ipynb) · [11 more lessons](https://omxlabs.tech/omxcore/learn.html)

**Use it with your coding agent.** Paste this: `Read https://omxlabs.tech/omxcore/llms.txt and install omxcore in this project.`

## How fast

Total time for all 22 TPC-H queries at SF10 (60 million rows). Lower is better.

<!-- speed:table -->
| Machine | omxcore | DuckDB | Speedup | Queries won |
|---|---:|---:|---:|---:|
| Apple M4 laptop, tables on the GPU | **1.32 s** | 1.62 s | 1.2× | 12 / 22 |
| Apple M4 laptop, CPU only | 1.76 s | 1.62 s | 0.9× | 7 / 22 |
| NVIDIA L4 on Colab, tables on the GPU | **1.96 s** | 4.46 s | 2.3× | 22 / 22 |
| NVIDIA L4 on Colab, CPU only | **3.70 s** | 4.46 s | 1.2× | 15 / 22 |
<!-- /speed -->

<!-- speed:versions -->
omxcore 1.0.4 against DuckDB 2.0.1, measured on December 31, 2026 (L4) and January 1, 2027 (laptop).
<!-- /speed -->

Data is loaded, and for the first row of each machine put on the GPU with `conn.pin`, before the clock starts; omxcore then picks the chip for each query, and about ten of the 22 run partly on the CPU. Every answer matches DuckDB's. Loading is where omxcore is slow: on the L4 machine these tables take it about 77 seconds, and DuckDB 5. On small data, or when each query starts by reading files, the lead shrinks and DuckDB can win: at SF1 the M4 is about level. The numbers are medians of four runs on the L4 and seven on the laptop. The laptop ran one engine at a time, because 16 GB of memory doesn't hold both, without six columns that no query reads, and DuckDB on its own database file: with its tables in memory it runs short there, and our earlier 2.0× and 2.3× for the laptop were unfair to it. The L4 machine has 53 GB, and there the two ways are within 2%. [Every run, every query, and how to repeat it](https://github.com/abhisheksreesaila/omxcore/tree/main/docs/bench/2026-12-31-reproduce). Queries are derived from TPC-H and are not official TPC results.

**Check it yourself** with the [public dataset](https://huggingface.co/datasets/omxlabs/omxcore-benchmarks) (3.3 GB, and about 32 GB of memory; use `--scale sf1` on a smaller computer):

```sh
curl -fsSLO https://huggingface.co/datasets/omxlabs/omxcore-benchmarks/resolve/main/reproduce.py
python reproduce.py --repo omxlabs/omxcore-benchmarks --scale sf10 --verify-sha256 --out results.json
```

Got a different answer? [Open an issue](https://github.com/abhisheksreesaila/omxcore/issues) with `results.json`.

## Robot datasets

Query and export LeRobot v3 datasets and ROS 2 `.mcap` bags with SQL. Install with `pip install "omxcore[robot]"`.

```python
import omxcore.robot as robot

ds = robot.open("lerobot/svla_so100_pickplace")      # or a folder, or a .mcap bag
print(ds.sql("SELECT episode_index, length FROM episodes ORDER BY length DESC LIMIT 5").to_pylist())
ds.export("picked", episodes=[3, 5, 7])              # a new LeRobot v3 dataset
```

[More robot examples](https://github.com/abhisheksreesaila/omxcore/tree/main/examples/robot/)

## Go deeper

- **[The story](https://omxlabs.tech/omxcore/story.html)**: why omxcore, and why Mojo
- **[The engine](https://omxlabs.tech/omxcore/engine.html)**: how it works and how it got fast ([long version](https://github.com/abhisheksreesaila/omxcore/blob/main/docs/mojo-engine.md))
- **[The GPU compiler](https://omxlabs.tech/omxcore/gpu-jit.html)**: how SQL becomes GPU code while it runs
- **[Mojo API](https://github.com/abhisheksreesaila/omxcore/blob/main/docs/omxcore-mojo-api.md)**: use the engine from Mojo, with no Python

## Build from source

With [pixi](https://pixi.sh), which also installs Mojo:

```sh
git clone https://github.com/abhisheksreesaila/omxcore && cd omxcore
pixi install && pixi run build-capi && pixi run test
pixi run build-mx      # optional: the mx command line
```

[Contributing](https://github.com/abhisheksreesaila/omxcore/blob/main/CONTRIBUTING.md) · [Changelog](https://github.com/abhisheksreesaila/omxcore/blob/main/CHANGELOG.md)

## License

[MIT](https://github.com/abhisheksreesaila/omxcore/blob/main/LICENSE). The PyPI wheels also include Modular's runtime libraries under the [Modular MAX License](https://github.com/abhisheksreesaila/omxcore/blob/main/licenses/MODULAR_MAX_LICENSE.txt) ([third-party notices](https://github.com/abhisheksreesaila/omxcore/blob/main/THIRD_PARTY_NOTICES.md)). omxcore is independent, and not affiliated with or endorsed by Modular.
