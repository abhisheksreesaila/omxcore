# omxcore 1.0: Python reference

Install, and a first run: [Get started](https://omxlabs.tech/omxcore/start.html). For an AI agent:
[llms.txt](https://omxlabs.tech/omxcore/llms.txt). Every Python example on this page is run by `tests/test_start_examples.py`, top to
bottom; the Mojo one by `scripts/mojo_test.sh`.

```sh
pip install omxcore              # no dependencies
pip install "omxcore[robot]"     # robot datasets: adds numpy, pyarrow, huggingface-hub
```

| Runs on | Needs | GPU |
|---|---|---|
| Linux, x86-64 | glibc 2.35 or newer (Ubuntu 22.04+), a CPU with AVX2 | optional: NVIDIA RTX 20 series, T4 or newer |
| macOS, M-series | macOS 15 or newer | the chip's own |

Python 3.10 or newer. There is no Windows, Intel Mac or Linux on ARM package.

> 0.6.0 and earlier were published as `mxframe`, with a DataFrame API (`LazyFrame`, `col`). 1.0 is a new, smaller package: SQL in, Arrow out.

## SQL over a file

```python
import omxcore

open("orders.csv", "w").write("region,qty,revenue\nWest,3,12.50\nEast,1,4.00\nWest,5,20.25\nNorth,4,9.99\nEast,7,30.00\n")
r = omxcore.sql("SELECT region, SUM(qty) AS qty FROM 'orders.csv' GROUP BY region ORDER BY region")
r.fetchall()       # -> [('East', 8), ('North', 4), ('West', 8)]
r.columns          # -> ['region', 'qty']
r.shape            # -> (3, 2)
r.device           # -> 'cpu'
```

`omxcore.sql(query, *, tables=None, device="auto", params=None)` runs one query. `tables={"name": table}` names tables for that query.

## A connection

A connection keeps tables between queries. It is safe to use from several threads.

```python
import polars as pl

conn = omxcore.connect()
conn.register("orders", "orders.csv")                                        # a Parquet, CSV or TSV file, a table, or a query's result
conn.register("regions", pl.DataFrame({"region": ["East", "West"], "head": ["Ana", "Bo"]}))
joined = conn.sql("SELECT head, SUM(revenue) AS total FROM orders JOIN regions ON orders.region = regions.region GROUP BY head ORDER BY head")
joined.to_pydict()["head"]        # -> ['Ana', 'Bo']
joined.to_polars().shape          # -> (2, 2)
```

| Call | What it does |
|---|---|
| `register(name, obj, *, pin=False)` | Name a Parquet, CSV or TSV file, a result, or a pyarrow, Polars or pandas table. `pin=True` also keeps it on the GPU |
| `pin(name)`, `unpin(name)`, `is_pinned(name)` | Move a table to the GPU, take it off, ask |
| `unregister(name)` | Forget a table |
| `sql(query, *, device="auto", params=None)` | Run a query |
| `cancel()` | Stop the running query, from another thread. Ctrl-C does it too |

## Results

| Call | What you get |
|---|---|
| `fetchall()`, `fetchone()` | Tuples of Python values. DECIMAL is `Decimal`, exact |
| `to_pydict()` | A dict of lists |
| `to_arrow()`, `to_polars()`, `to_pandas()` | That library's table (it has to be installed) |
| `write_parquet(path)` | A Parquet file |
| `rows`, `columns`, `shape` | Its size and names |
| `device` | `"cpu"` or `"gpu"`: where the query ran |
| `notes` | Text: how the query ran, step by step, and on the last line why that chip |

A result can be registered as a table, and any library that reads Arrow's PyCapsule interface can read it directly.

Also: `read_parquet(path)` reads a file into memory, `scan_parquet(path)` opens one without reading it, and
`write_parquet(table, path)` writes one.

## CPU or GPU

| `device=` | What happens |
|---|---|
| `"auto"` (default) | The GPU when the table is pinned there, big enough to gain from it, and the query can run there. Otherwise the CPU, and `notes` says why |
| `"cpu"` | Always the CPU |
| `"gpu"` | The GPU. `NoGPUError` when there isn't one. What the GPU can't run still goes to the CPU (plain sorts and float sums; on a Mac also more than 4,096 groups with keys close together): `device` and `notes` say so |

`gpu_available()` says whether there is a GPU omxcore can use, and `device_info()` names it.
[How auto decides](https://omxlabs.tech/omxcore/auto-mode.html).

## The SQL it understands

`SELECT` and `EXPLAIN SELECT`: `WHERE`, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`, `UNION`, joins (inner, left, semi, anti, `ASOF`), subqueries,
CTEs, window functions, `CASE`, `COALESCE`, `CAST`, `LIKE`, `COUNT(DISTINCT x)`, dates and intervals. All 22 TPC-H queries run.

Functions of numbers and times, with DuckDB's answers and types:

| Function | What it gives |
|---|---|
| `ROUND(x)`, `ROUND(x, n)` | Halves go away from zero. `n` is a constant, and may be negative: `ROUND(1250, -2)` is 1300. A DECIMAL stays exact, with up to `n` places |
| `FLOOR(x)`, `CEIL(x)` or `CEILING(x)` | A whole number: a DECIMAL for a DECIMAL, else a DOUBLE |
| `ABS(x)` | The type of `x` |
| `SQRT(x)` | A DOUBLE. A negative number is an error |
| `GREATEST(a, b, ...)`, `LEAST(a, b, ...)` | Numbers, dates and timestamps. A NULL is skipped |
| `EXTRACT(EPOCH FROM a - b)` | The seconds between two timestamps, a DOUBLE |
| `DATE_DIFF('minute', a, b)` | The minute marks passed from `a` to `b`, a whole number. Also `hour`, `day`, `second` and the rest |

A result past int64 is an error, where DuckDB's `ROUND` of a very large BIGINT wraps around. `ROUND(DECIMAL, -n)` always rounds; DuckDB gives 0 when `n` reaches
the digits its declared type has before the point (`ROUND(99.99, -2)` is 100 here, 0 there).

Not there:
- statements that change data: `INSERT`, `CREATE`, `COPY`, `DESCRIBE`;
- globs and folders as a table: one quoted path is one file;
- the difference of two timestamps as a value (an INTERVAL): use one of the two functions above;
- values as parameters: `params=` is for vectors, one for each `?` in `dot(column, ?)`.

## Errors

Every error is an `omxcore.OmxError`, including those from `omxcore.robot`. SQL errors name the line and column.

```python
try:
    omxcore.sql("SELECT nope FROM 'orders.csv'")
except omxcore.ArgError as e:
    message = str(e)
message          # -> 'OMX_E_ARG: SQL error at line 1, column 8: column `nope` not found in table `orders.csv`'
```

| Error | When |
|---|---|
| `ArgError` | A wrong query or argument |
| `FileError`, `FormatError` | A file is missing, or isn't what it says |
| `NoGPUError` | `device="gpu"` without a GPU |
| `UnsupportedError` | A type or feature the engine doesn't have |
| `BudgetError` | It would need more memory than allowed |
| `ClosedError`, `StateError` | A closed handle, or calls in the wrong order |

## Robot datasets

`omxcore.robot` opens a LeRobot v3 folder, a ROS 2 `.mcap` bag, or a Hugging Face dataset by name. It never changes the source.

```python
import omxcore.robot as robot

ds = robot.open("lerobot/svla_so100_pickplace")
ds.sql("SELECT episode_index, length FROM episodes ORDER BY length DESC LIMIT 2").to_pylist()    # -> [{'episode_index': 31, 'length': 575}, {'episode_index': 41, 'length': 475}]
ds.decode(3, fps=5).shape           # -> (70, 3, 480, 640)
```

| Call | What it does |
|---|---|
| `sql(query)` | SQL over `episodes`, `frames` and `tasks`; a pyarrow Table |
| `decode(episodes, times=None, *, fps=None, camera=None, device=None)` | Frames as uint8 `(n, 3, height, width)`. Linux and NVIDIA only |
| `loader(*, batch_size=32, ...)` | Training batches of frames, state and action |
| `embed(model, *, fps=1)`, `search(*, like=3, k=5)` | Rank episodes by example, with a model you bring |
| `export(folder, *, episodes=[...])` or `ranges=[(episode, start, end)]` | A new LeRobot v3 dataset |

To join a table of your own to a dataset, give both to `omxcore.sql`:

```python
import pyarrow as pa

labels = pa.table({"episode_index": [3, 31], "label": ["good", "bad"]})
rows = omxcore.sql("""SELECT e.episode_index, e.length, l.label
               FROM episodes e JOIN labels l ON e.episode_index = l.episode_index
               ORDER BY e.episode_index""",
            tables={"episodes": ds.episodes, "labels": labels})
rows.fetchall()    # -> [(3, 416, 'good'), (31, 575, 'bad')]
```

From a bag you get its joint states, IMU, twist and text topics, not its pictures. A time outside the episode gives its first or last frame. An exported dataset numbers its episodes from 0 again, and keeps the
source's video files whole (hard links when it can).

Full examples in Python, C and the shell: [quick starts](https://omxlabs.tech/omxcore/robotics-quickstart.html). Writing a model, reader or
decoder plugin: [plugins](https://omxlabs.tech/omxcore/robotics-plugins.html). [Limits and error codes](https://omxlabs.tech/omxcore/robotics-limits.html).

## Mojo and C

Native apps link the engine directly, with no Python. From Mojo:

```mojo
from omxcore import read_csv, CsvOptions, Query, Frame, col, sum, count, AUTO

var csv = read_csv("orders.csv", CsvOptions())       # parallel, typed, with an import report
var orders = csv.take_table().share()
var region = orders.column("region")
var out = (Query(orders).where(col("qty") > 2)
           .group_by(col("region"), groups=len(orders.dictionary(region)))
           .agg(sum(col("revenue")), count()).compute(AUTO))      # out.device: where it ran
var f = Frame(orders)                                 # a session's edits over shared data, no copy
f.set_text(f.column("revenue"), 0, "99.00"); f.formula("net = revenue - qty")
print(Query(f).agg(sum(col("net"))).compute().values(0)[0])     # decimals are exact scaled integers
```

Runnable as [`mojo/tools/readme_example.mojo`](https://github.com/abhisheksreesaila/omxcore/blob/main/mojo/tools/readme_example.mojo) (checked by `pixi run mojo-test`). Reference: [Mojo API](https://github.com/abhisheksreesaila/omxcore/blob/main/docs/omxcore-mojo-api.md) · [build switches](https://github.com/abhisheksreesaila/omxcore/blob/main/mojo/README.md) · build the package with `pixi run bash scripts/build_mojo_pkg.sh` → `build/omxcore.mojoc`.

C programs use [`include/omxcore.h`](https://github.com/abhisheksreesaila/omxcore/blob/main/include/omxcore.h):
[C API](https://omxlabs.tech/omxcore/robotics-c-api.html), [guide](c-api.md).
