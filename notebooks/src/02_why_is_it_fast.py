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
#! %pip install -q "omxcore>=1.0.1" "duckdb>=1.5" polars
from pathlib import Path
from urllib.request import urlretrieve
import time
import omxcore

if not Path("taxi.parquet").exists():
    urlretrieve("https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet", "taxi.parquet")

def stopwatch(job, tries=7):
    """Run a job once to warm up, then several times. Return the middle time, in milliseconds (thousandths of a second)."""
    job()
    times = []
    for _ in range(tries):
        start = time.perf_counter()
        job()
        times.append(1000 * (time.perf_counter() - start))
    return sorted(times)[tries // 2]

print("ready")

# %% [markdown]
# `stopwatch` runs a job once to warm up, then seven times, and keeps the middle time, because any single run can be unlucky.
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
print(f"Python says {one_by_one():,.2f}     omxcore says {db.sql('SELECT SUM(total_amount) AS total FROM taxi').fetchall()[0][0]:,.2f}")
print(f"Python loop: {python_ms:.0f} ms     omxcore: {omxcore_ms:.1f} ms     that is {python_ms / omxcore_ms:.0f} times faster")

# %% [markdown]
# Same sum, same computer. Python stops at every number to ask "what is this, and how do I add it?" omxcore already knows the whole column holds numbers, so it adds several at once with a single instruction. Modern chips can do that; most programs don't ask them to.
#
# (To be exact: omxcore also shared this job between the parts of your chip. That's idea 3, and you'll measure it by itself.)
#
# ## Idea 2: read only what you need
#
# Picture the file as a spreadsheet with 19 columns. A Parquet file stores each column on its own, so a program can pick up one and leave the rest on the shelf.
#
# So let's read all three million rides from the file twice: first one column of them, then all 19.

# %%
one_column = stopwatch(lambda: omxcore.sql("SELECT total_amount FROM 'taxi.parquet'"), tries=5)
all_columns = stopwatch(lambda: omxcore.sql("SELECT * FROM 'taxi.parquet'"), tries=5)
print(f"One column: {one_column:.0f} ms     all 19: {all_columns:.0f} ms")

# %% [markdown]
# The same rides both times; only the number of columns changed. That's why it pays to name the columns you want instead of writing `SELECT *`.
#
# ## Idea 3: share the work
#
# A chip has several **cores**, and each can work on its own part of the table. This box asks the same question twice, in a fresh program each time: first allowed one core, then all of them.

# %%
import subprocess, sys

Path("ask.py").write_text("""
import time, omxcore
db = omxcore.connect()
db.register("taxi", "taxi.parquet")
question = "SELECT PULocationID, DOLocationID, COUNT(*) AS rides FROM taxi GROUP BY PULocationID, DOLocationID ORDER BY rides DESC LIMIT 5"
db.sql(question).fetchall()
times = []
for _ in range(7):
    start = time.perf_counter()
    db.sql(question).fetchall()
    times.append(1000 * (time.perf_counter() - start))
print(sorted(times)[3])
""")
one_core = float(subprocess.run(["taskset", "-c", "0", sys.executable, "ask.py"], capture_output=True, text=True, check=True).stdout)
all_cores = float(subprocess.run([sys.executable, "ask.py"], capture_output=True, text=True, check=True).stdout)
print(f"One core: {one_core:.1f} ms     every core: {all_cores:.1f} ms")

# %% [markdown]
# On a free Colab machine the two times come out about the same, because that machine has just one core. Your laptop probably has eight or more. On a desktop computer with 12 cores, this box said 19 ms for one core and 8 ms for all of them.
#
# Why not 12 times faster? The cores have to split the work up and put their answers together at the end, and that takes time too.
#
# ## The race
#
# Other people know these ideas too. Let's put four tools side by side:
#
# - **pandas**, which most people learn first
# - **Polars** and **DuckDB**, two of the fastest there are
# - **omxcore**
#
# To be fair, each one gets the same rides, already loaded in memory, does each job once before the clock starts, and hands back a table rather than Python lists. Don't worry about reading the pandas and Polars lines: they ask the same six questions in their own language.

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
# A fast wrong answer is worth nothing. So before timing anything, this box checks that all four agree on all six: every row, every column.

# %%
import numpy as np
import pandas as pd

def as_numbers(answer):
    """Any tool's answer as a plain grid of numbers."""
    if isinstance(answer, pd.Series) and any(answer.index.names):
        answer = answer.reset_index()                      # pandas keeps the groups beside the numbers
    if hasattr(answer, "to_pandas"):                       # Polars, DuckDB and omxcore
        answer = answer.to_pandas()
    grid = np.array(answer, float)
    return grid.reshape(len(grid), -1) if grid.ndim else grid.reshape(1, 1)

for name, (sql, pandas_job, polars_job) in race.items():
    answers = [as_numbers(a) for a in (omx.sql(sql).to_arrow(), duck.sql(sql).to_arrow_table(), pandas_job(), polars_job())]
    agree = all(a.shape == answers[0].shape and np.allclose(a, answers[0]) for a in answers)
    print("same answer" if agree else "DIFFERENT!", "|", name, "|", len(answers[0]), "rows")

# %% [markdown]
# Now the clock. Times are in milliseconds, so smaller is better, and the fastest in each row is marked.

# %%
results = {}
for name, (sql, pandas_job, polars_job) in race.items():
    jobs = {"pandas": pandas_job, "Polars": polars_job,
            "DuckDB": lambda: duck.sql(sql).to_arrow_table(), "omxcore": lambda: omx.sql(sql).to_arrow()}
    results[name] = {tool: stopwatch(job) for tool, job in jobs.items()}

table = pd.DataFrame(results).T
table.style.format("{:.1f}").highlight_min(axis=1, color="#9fe0c4")

# %% [markdown]
# ## What to make of it
#
# Look at who is marked in each row. When we ran this on a free Colab machine, DuckDB won three rows, Polars two and omxcore one. They all use the three ideas, and different questions suit different tools: DuckDB was far ahead on the ten biggest tips and on the hours of the day. If yours came out differently from a friend's, that's normal: it depends on the chip and on who else is using it.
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
