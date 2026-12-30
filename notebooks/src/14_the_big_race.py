# %% [markdown]
# # The big race: pandas, Polars, DuckDB, omxcore
#
# COLAB_BUTTON
#
# Which tool is fastest? **It depends on the size of the table and on the question.** So we race four tools over five questions and three sizes, and keep every result, also the ones we lose. pandas and Polars are asked in Python, DuckDB and omxcore in SQL. omxcore runs twice: on the CPU, and on the GPU.
#
# **First, switch the GPU on. It's free.** In Colab's menu choose **Runtime → Change runtime type → T4 GPU → Save**. About eight minutes, most of it waiting for the race.

# %%
#! %pip install -q "omxcore>=1.0.1" "duckdb>=1.5" polars
from pathlib import Path
from urllib.request import urlretrieve
import time
import duckdb, omxcore, pandas as pd, polars as pl, pyarrow as pa

print("GPU:", omxcore.device_info() or "none: the race runs without it. Switch it on as described above to see all five.")
CITY = "https://d37ci6vzurychx.cloudfront.net/"

def fetch(path, file):
    if not Path(file).exists():
        urlretrieve(CITY + path, file)
    return file

zones = omxcore.sql(f"SELECT LocationID, Borough FROM '{fetch('misc/taxi_zone_lookup.csv', 'zones.csv')}'").to_arrow()
rides = pa.concat_tables([omxcore.sql(f"""
    SELECT payment_type, PULocationID AS pickup, DOLocationID AS dropoff,
           CAST(ROUND(tip_amount * 100) AS BIGINT) AS tip, CAST(ROUND(total_amount * 100) AS BIGINT) AS total
    FROM '{fetch(f"trip-data/yellow_tripdata_2024-{month}.parquet", f"taxi_{month}.parquet")}'
""").to_arrow() for month in ("01", "02", "03")])
print(f"{rides.num_rows:,} rides")

# %% [markdown]
# Money is in whole **cents** here, so nobody rounds and the answers can be compared exactly. It helps us too: the file's own amounts are slightly rounded numbers, and omxcore's GPU [leaves those to the CPU](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/12_auto_mode.ipynb).
#
# ## The five questions
#
# Each one in SQL for DuckDB and omxcore, and in the tools' own words for pandas and Polars. You don't have to read them all.

# %%
c = pl.col
questions = {
    "total of one column": (
        "SELECT SUM(total) AS total FROM rides",
        lambda p, z: p.total.sum(),
        lambda p, z: p.select(c("total").sum())),
    "tips by payment type": (
        "SELECT payment_type, SUM(tip) AS tip FROM rides GROUP BY payment_type",
        lambda p, z: p.groupby("payment_type", sort=False).tip.sum(),
        lambda p, z: p.group_by("payment_type").agg(c("tip").sum())),
    "money of every route": (
        "SELECT pickup, dropoff, SUM(total) AS total FROM rides GROUP BY pickup, dropoff",
        lambda p, z: p.groupby(["pickup", "dropoff"], sort=False).total.sum(),
        lambda p, z: p.group_by("pickup", "dropoff").agg(c("total").sum())),
    "money by borough (a join)": (
        "SELECT Borough, SUM(total) AS total FROM rides JOIN zones ON pickup = LocationID GROUP BY Borough",
        lambda p, z: p[["pickup", "total"]].merge(z, left_on="pickup", right_on="LocationID").groupby("Borough", sort=False, observed=True).total.sum(),
        lambda p, z: p.join(z, left_on="pickup", right_on="LocationID").group_by("Borough").agg(c("total").sum())),
    "ten biggest tips": (
        "SELECT tip FROM rides ORDER BY tip DESC LIMIT 10",
        lambda p, z: p.tip.nlargest(10),
        lambda p, z: p.select(c("tip").top_k(10))),
}

# %% [markdown]
# ## The rules
#
# - The table is in memory before the clock starts, and for the GPU it is on the GPU.
# - Each job runs once to warm up, then five times. We keep the middle time.
# - Each tool has to finish its answer in memory: pandas and Polars in their own kind of table, DuckDB and omxcore as an Arrow table, a format that many tools share.
# - No tool is asked to sort, or to carry columns it doesn't need.
# - **Before any timing, all answers must have the same number of rows and the same total.** A fast wrong answer is worth nothing.

# %%
def ms(job):
    job()
    times = []
    for _ in range(5):
        start = time.perf_counter()
        job()
        times.append(1000 * (time.perf_counter() - start))
    return sorted(times)[2]

def total(answer):
    """The money in the last column of an answer, added up: the same number from every tool."""
    if hasattr(answer, "to_pandas"):
        answer = answer.to_pandas()
    return int(answer if not hasattr(answer, "ndim") or answer.ndim == 0 else answer.sum() if answer.ndim == 1 else answer.iloc[:, -1].sum()), len(answer) if getattr(answer, "ndim", 0) else 1

def race(rows):
    table = rides.slice(0, rows)
    pan, pan_zones, pol, pol_zones = table.to_pandas(), zones.to_pandas(), pl.from_arrow(table).lazy(), pl.from_arrow(zones).lazy()
    duck, omx = duckdb.connect(), omxcore.connect()
    for name, data in {"rides": table, "zones": zones}.items():
        duck.register("source", data); duck.execute(f"CREATE TABLE {name} AS SELECT * FROM source")
        omx.register(name, data, pin=omxcore.gpu_available())
    results = {}
    for name, (sql, pandas_job, polars_job) in questions.items():
        jobs = {"pandas": lambda: pandas_job(pan, pan_zones), "Polars": lambda: polars_job(pol, pol_zones).collect(),
                "DuckDB": lambda: duck.sql(sql).to_arrow_table(), "omxcore CPU": lambda: omx.sql(sql, device="cpu").to_arrow()}
        if omx.sql(sql, device="gpu" if omxcore.gpu_available() else "cpu").device == "gpu":      # only where the GPU really does the work
            jobs["omxcore GPU"] = lambda: omx.sql(sql, device="gpu").to_arrow()
        answers = {tool: total(job()) for tool, job in jobs.items()}
        assert len(set(answers.values())) == 1, (name, answers)
        results[name] = {tool: ms(job) for tool, job in jobs.items()}
    duck.close()
    return pd.DataFrame(results).T

def show(table):
    return table.style.format("{:.2f}", na_rep="not on the GPU").highlight_min(axis=1, color="#9fe0c4")

# %% [markdown]
# ## A small table: 10,000 rides
#
# Times are in milliseconds, smaller is better, and the fastest in each row is marked.

# %%
small = race(10_000)
show(small)

# %% [markdown]
# Everything here takes a few milliseconds at most. At this size, use whatever you like best.
#
# *Not on the GPU* means: we asked for the GPU, and omxcore gave the job to the CPU, because the table is too small for it or because it's a job the GPU part can't do.
#
# ## A medium table: one million

# %%
medium = race(1_000_000)
show(medium)

# %% [markdown]
# ## A large table: nine and a half million

# %%
large = race(rides.num_rows)
show(large)

# %%
large.plot.barh(title="9.5 million rides: milliseconds, shorter is faster", logx=True, figsize=(8, 6)).invert_yaxis();

# %% [markdown]
# (The scale of the chart grows ten times with each step, so that the short bars stay visible.)
#
# ## What to make of it
#
# When we ran it on Colab's free T4 machine:
#
# - **Small table:** pandas, Polars and omxcore's CPU side share the wins. The GPU wins nothing.
# - **Medium table:** the GPU wins three. pandas is quickest at the total of one column, omxcore's CPU side at the ten biggest tips.
# - **Large table:** the GPU wins four of the five. DuckDB is quickest at the ten biggest tips.
# - **Large table, without the GPU:** DuckDB is quickest at three questions, Polars at one, omxcore at one.
#
# Three things to keep in mind. The GPU had its table before the clock started; [the trip there](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/13_to_the_gpu_and_back.ipynb) costs time too. pandas and Polars have GPU add-ons of their own, which don't race here. And this is a small rented computer, whose CPU does two things at a time. With a bigger CPU, the others get closer to the GPU, except pandas, which mostly does one thing at a time.
#
# **Your turn:** somewhere between 10,000 and a million rides the GPU starts to win. Change `race(10_000)` to `race(100_000)`, then go on from there, until you've found it. And if you like to write code: add a question of your own about `rides` to `questions`, with a whole number in the last column. The race that really counts is your own data on your own computer, and `ms` can time that too.
