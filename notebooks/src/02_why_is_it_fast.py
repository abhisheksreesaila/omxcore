# %% [markdown]
# # Why is it fast?
#
# COLAB_BUTTON
#
# In [lesson 1](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/01_start_here.ipynb) you asked three million taxi rides a question and the answer came back at once. How?
#
# There are three ideas behind it. You'll measure each one yourself. Then we race omxcore against three famous tools, and **it doesn't win every time**.
#
# About eight minutes. Run each box with **Shift + Enter**, top to bottom.

# %%
#! %pip install -q omxcore duckdb polars
from pathlib import Path
from urllib.request import urlretrieve
import time
import omxcore

if not Path("taxi.parquet").exists():
    urlretrieve("https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet", "taxi.parquet")

def stopwatch(job, tries=7):
    """Run a job several times and return its usual time, in milliseconds (thousandths of a second)."""
    times = []
    for _ in range(tries):
        start = time.perf_counter()
        job()
        times.append(1000 * (time.perf_counter() - start))
    return sorted(times)[tries // 2]

print("ready")

# %% [markdown]
# `stopwatch` runs a job seven times and keeps the middle time, because any single run can be unlucky.
#
# ## Idea 1: work in handfuls, not one by one
#
# Let's add up what three million riders paid. First the way you'd write it in plain Python: take one number, add it, take the next.

# %%
db = omxcore.connect()
db.register("taxi", "taxi.parquet")
paid = [row[0] for row in db.sql("SELECT total_amount FROM taxi").fetchall()]

def one_by_one():
    total = 0.0
    for amount in paid:
        total += amount
    return total

python_ms = stopwatch(one_by_one, tries=3)
omxcore_ms = stopwatch(lambda: db.sql("SELECT SUM(total_amount) AS total FROM taxi").fetchall())
print(f"Python loop: {python_ms:.0f} ms     omxcore: {omxcore_ms:.1f} ms     that is {python_ms / omxcore_ms:.0f} times faster")

# %% [markdown]
# Same sum, same computer. Python stops at every number to ask "what is this, and how do I add it?" omxcore already knows the whole column holds numbers, so it adds several at once with a single instruction. Modern chips can do that; most programs don't ask them to.
#
# ## Idea 2: read only what you need
#
# Picture the file as a spreadsheet with 19 columns. A Parquet file stores each column on its own, so a program can pick up one and leave the rest on the shelf.
#
# Here is one question that needs one column, and one that needs them all.

# %%
one_column = stopwatch(lambda: omxcore.sql("SELECT SUM(total_amount) AS total FROM 'taxi.parquet'").fetchall(), tries=5)
all_columns = stopwatch(lambda: omxcore.sql("SELECT * FROM 'taxi.parquet' LIMIT 1").fetchall(), tries=5)
print(f"One column: {one_column:.0f} ms     all 19: {all_columns:.0f} ms")

# %% [markdown]
# That's why it pays to name the columns you want instead of writing `SELECT *`.
#
# ## Idea 3: share the work
#
# A chip has several **cores**, and each can work on its own part of the table. This box asks the same question twice, in a fresh program each time: first allowed one core, then all of them.

# %%
import os, subprocess, sys

Path("ask.py").write_text("""
import time, omxcore
db = omxcore.connect()
db.register("taxi", "taxi.parquet")
question = "SELECT PULocationID, DOLocationID, COUNT(*) AS rides FROM taxi GROUP BY PULocationID, DOLocationID"
times = []
for _ in range(7):
    start = time.perf_counter()
    db.sql(question).fetchall()
    times.append(1000 * (time.perf_counter() - start))
print(sorted(times)[3])
""")
one_core = float(subprocess.run(["taskset", "-c", "0", sys.executable, "ask.py"], capture_output=True, text=True).stdout)
all_cores = float(subprocess.run([sys.executable, "ask.py"], capture_output=True, text=True).stdout)
print(f"1 core: {one_core:.0f} ms     {os.cpu_count()} cores: {all_cores:.0f} ms")

# %% [markdown]
# A free Colab machine has only two cores, so the gain is small here. Your laptop probably has eight or more.
#
# ## The race
#
# Other people know these ideas too. Let's put four tools side by side:
#
# - **pandas**, which most people learn first
# - **Polars** and **DuckDB**, two of the fastest there are
# - **omxcore**
#
# To be fair, each one gets the same rides, already loaded in memory, and does each job once before the clock starts. Don't worry about reading the pandas and Polars lines: they ask the same six questions in their own language.

# %%
import duckdb, polars as pl

wanted = "tpep_pickup_datetime, trip_distance, PULocationID, DOLocationID, payment_type, fare_amount, tip_amount, total_amount"
rides = db.sql(f"SELECT {wanted} FROM taxi").to_arrow()
omx = omxcore.connect(); omx.register("taxi", rides)
duck = duckdb.connect(); duck.execute("CREATE TABLE taxi AS SELECT * FROM rides")
pan, pol = rides.to_pandas(), pl.from_arrow(rides)
c = pl.col

race = {
    "Add up one column": (
        "SELECT SUM(total_amount) AS a FROM taxi",
        lambda: pan.total_amount.sum(),
        lambda: pol.lazy().select(c("total_amount").sum()).collect()),
    "Average tip on long card rides": (
        "SELECT AVG(tip_amount) AS a FROM taxi WHERE payment_type = 1 AND trip_distance > 5",
        lambda: pan.loc[(pan.payment_type == 1) & (pan.trip_distance > 5), "tip_amount"].mean(),
        lambda: pol.lazy().filter((c("payment_type") == 1) & (c("trip_distance") > 5)).select(c("tip_amount").mean()).collect()),
    "Average tip by payment type": (
        "SELECT payment_type, AVG(tip_amount) AS a FROM taxi GROUP BY payment_type ORDER BY payment_type",
        lambda: pan.groupby("payment_type").tip_amount.mean(),
        lambda: pol.lazy().group_by("payment_type").agg(c("tip_amount").mean()).sort("payment_type").collect()),
    "Fares by hour of the day": (
        "SELECT EXTRACT(HOUR FROM tpep_pickup_datetime) AS hour, SUM(fare_amount) AS a FROM taxi GROUP BY hour ORDER BY hour",
        lambda: pan.groupby(pan.tpep_pickup_datetime.dt.hour).fare_amount.sum(),
        lambda: pol.lazy().group_by(c("tpep_pickup_datetime").dt.hour()).agg(c("fare_amount").sum()).sort("tpep_pickup_datetime").collect()),
    "Average fare of every route": (
        "SELECT PULocationID, DOLocationID, AVG(fare_amount) AS a FROM taxi GROUP BY PULocationID, DOLocationID ORDER BY PULocationID, DOLocationID",
        lambda: pan.groupby(["PULocationID", "DOLocationID"]).fare_amount.mean(),
        lambda: pol.lazy().group_by("PULocationID", "DOLocationID").agg(c("fare_amount").mean()).sort("PULocationID", "DOLocationID").collect()),
    "The ten biggest tips": (
        "SELECT tip_amount AS a FROM taxi ORDER BY tip_amount DESC LIMIT 10",
        lambda: pan.tip_amount.nlargest(10),
        lambda: pol.lazy().select(c("tip_amount").top_k(10).sort(descending=True)).collect()),
}

# %% [markdown]
# A fast wrong answer is worth nothing. So before timing anything, this box checks that all four agree on all six.

# %%
import numpy as np

def last_column(answer):
    if hasattr(answer, "to_series"):                      # Polars
        return answer.to_numpy()[:, -1]
    if isinstance(answer, list):                          # omxcore and DuckDB: a list of rows
        return [row[-1] for row in answer]
    return np.atleast_1d(answer)                          # pandas

for name, (sql, pandas_job, polars_job) in race.items():
    answers = [last_column(a) for a in (omx.sql(sql).fetchall(), duck.execute(sql).fetchall(), pandas_job(), polars_job())]
    agree = all(len(a) == len(answers[0]) and np.allclose(np.array(a, float), np.array(answers[0], float)) for a in answers)
    print("same answer" if agree else "DIFFERENT!", "|", name)

# %% [markdown]
# Now the clock. Times are in milliseconds, so smaller is better, and the fastest in each row is marked.

# %%
import pandas as pd

results = {}
for name, (sql, pandas_job, polars_job) in race.items():
    jobs = {"pandas": pandas_job, "Polars": polars_job,
            "DuckDB": lambda: duck.execute(sql).fetchall(), "omxcore": lambda: omx.sql(sql).fetchall()}
    for job in jobs.values():
        job()
    results[name] = {tool: stopwatch(job) for tool, job in jobs.items()}

table = pd.DataFrame(results).T
print(table.round(1).to_string())
table.style.format("{:.1f}").highlight_min(axis=1, color="#9fe0c4")

# %% [markdown]
# ## What to make of it
#
# Look at who is marked in each row. On a small free machine it's a close race between tools that all use the three ideas, and different questions suit different tools. If yours came out differently from a friend's, that's normal: it depends on the chip and on who else is using it.
#
# So why another tool? Because omxcore was built for a fourth idea, one that this race leaves out: **handing the whole question to a graphics chip**, with thousands of small workers instead of two or eight. That's lesson 3.
#
# ## What you learned
#
# - Work in handfuls, not one number at a time.
# - Read only the columns you need. `SELECT *` costs you.
# - Share the work between cores.
# - Always check the answers before you compare the speed.
#
# *Taxi data: [New York City Taxi and Limousine Commission](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), downloaded from the city.*
