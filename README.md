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

## Latest numbers (2026-11-12, quiet-machine run)

The `mx sql` engine against DuckDB, one fresh process per query, the median of 3, every answer equal to DuckDB's (1,488 of 1,488 on each
machine). "Faster" counts the queries where omxcore wins; the ratio is the geometric mean of DuckDB's time over ours (above 1x means
omxcore is faster). The random queries are 100 seeded SQL queries over the TPC-H tables (joins, groups, filters, distinct counts), not tuned
for; `scripts/bench_random/` generates them.

| machine, CPU device | random SF1 | random SF10 | TPC-H SF1 | TPC-H SF10 |
|---|---|---|---|---|
| Linux, 24 cores | **85 / 100, 1.77x** | **74 / 100, 1.44x** | 8 / 22, 0.81x | 4 / 22, 0.56x |
| M4 Mac, 10 cores | **90 / 100, 2.01x** | **87 / 100, 1.87x** | 4 / 22, 0.68x | 10 / 22, 0.83x |

Where it's behind: DuckDB is still faster on the TPC-H total, on subquery-shaped queries (Q17, Q21, Q11, Q2) and multi-way joins (Q5, Q7, Q8).
AUTO matches the CPU device here: a fresh process has no table on the GPU, and copying one there costs more than the query. Size: about
13 MB against DuckDB's 60 MB. Every number, the load during the run and how to reproduce it: [docs/bench/STATUS.md](docs/bench/STATUS.md).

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
