# %% [markdown]
# # Meet the GPU
#
# COLAB_BUTTON
#
# In [lesson 2](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/02_why_is_it_fast.ipynb) four fast tools ran a close race. Now we hand the same questions to a different kind of chip.
#
# **First, switch it on. It's free.** In Colab's menu choose **Runtime → Change runtime type → T4 GPU → Save**. Then run the boxes from top to bottom. About eight minutes.

# %%
#! %pip install -q "omxcore>=1.0.1" duckdb
import omxcore

if omxcore.gpu_available():
    print("Found a GPU:", omxcore.device_info())
else:
    print("No GPU yet. Choose Runtime > Change runtime type > T4 GPU, then run this box again.")
    print("Can't get one today? Read on: the results of an earlier run are saved below each box.")

# %% [markdown]
# ## What is a GPU?
#
# A CPU has a few very clever workers. Even a big one has a few dozen. A GPU has **thousands of simple ones**. It was made to colour millions of dots on a screen at once, and it turns out that adding up millions of taxi fares is much the same kind of job.
#
# Two things to know before we start:
#
# 1. **A GPU has its own memory.** The table has to be copied there first. omxcore calls that *pinning* it.
# 2. **omxcore's GPU works on exact numbers only.** The city stores a fare as a *float*, a number that is very slightly rounded. Add rounded numbers in a different order and the last digits change, and thousands of workers never add in the same order twice. Money shouldn't do that. So we first turn each fare into an exact `DECIMAL`: dollars with two digits after the point.

# %%
from pathlib import Path
from urllib.request import urlretrieve
import time

def month(number):
    """One month of taxi rides from 2024, with money as exact decimals."""
    file = f"taxi_{number:02}.parquet"
    if not Path(file).exists():
        urlretrieve(f"https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-{number:02}.parquet", file)
    return omxcore.sql(f"""
        SELECT tpep_pickup_datetime AS pickup, PULocationID, DOLocationID, payment_type, trip_distance,
               CAST(fare_amount AS DECIMAL(10, 2)) AS fare,
               CAST(tip_amount AS DECIMAL(10, 2)) AS tip,
               CAST(total_amount AS DECIMAL(10, 2)) AS total
        FROM '{file}'
    """).to_arrow()

january = month(1)
db = omxcore.connect()
db.register("taxi", january, pin=True)
print(f"{january.num_rows:,} rides are now in the GPU's memory")

# %% [markdown]
# ## The same question, two chips
#
# `device="cpu"` and `device="gpu"` tell omxcore where to work. Everything else stays the same. We time each question nine times and keep the middle one, in milliseconds (thousandths of a second).

# %%
def stopwatch(job, tries=9):
    job()                                     # once before the clock starts
    times = []
    for _ in range(tries):
        start = time.perf_counter()
        job()
        times.append(1000 * (time.perf_counter() - start))
    return sorted(times)[tries // 2]

questions = {
    "How much did all riders pay?": "SELECT SUM(total) AS money FROM taxi",
    "What do people tip, by payment type?": "SELECT payment_type, AVG(tip) AS tip FROM taxi GROUP BY payment_type ORDER BY payment_type",
    "How much is earned each hour of the day?": "SELECT EXTRACT(HOUR FROM pickup) AS hour, SUM(fare) AS fares FROM taxi GROUP BY hour ORDER BY hour",
    "Which ten routes are the busiest?": "SELECT PULocationID, DOLocationID, COUNT(*) AS rides FROM taxi GROUP BY PULocationID, DOLocationID ORDER BY rides DESC, PULocationID, DOLocationID LIMIT 10",
}

for name, sql in questions.items():
    on_cpu, on_gpu = db.sql(sql, device="cpu"), db.sql(sql, device="gpu")
    assert on_cpu.fetchall() == on_gpu.fetchall() and on_gpu.device == "gpu"          # same answer, and it really ran there
    cpu_ms = stopwatch(lambda: db.sql(sql, device="cpu").fetchall())
    gpu_ms = stopwatch(lambda: db.sql(sql, device="gpu").fetchall())
    print(f"{name:42} CPU {cpu_ms:6.1f} ms   GPU {gpu_ms:5.1f} ms   the GPU is {cpu_ms / gpu_ms:.1f} times as fast")

# %% [markdown]
# Every answer is checked: both chips agree to the cent.
#
# ## One question, up close
#
# How much money came in by card, and how much in cash, counting only rides of a mile or more? We first make a small table with just what the question needs: a word for how each ride was paid, and exact miles and money.
#
# omxcore writes a small GPU program for this one question, while it runs. Thousands of workers follow it, each on its own rides: read the miles, skip the ride if it's under one, and otherwise add its money.

# %%
# Money by payment type, for rides of a mile or more
rides = omxcore.sql("""
    SELECT CASE WHEN payment_type = 1 THEN 'card'
                WHEN payment_type = 2 THEN 'cash' ELSE 'other' END AS paid_by,
           CAST(trip_distance AS DECIMAL(10, 2)) AS miles,
           CAST(total_amount AS DECIMAL(10, 2)) AS total
    FROM 'taxi_01.parquet'
""").to_arrow()
db.register("rides", rides, pin=True)

answer = db.sql("""
    SELECT paid_by, SUM(total) AS money
    FROM rides
    WHERE miles >= 1
    GROUP BY paid_by
    ORDER BY money DESC
""")
print("worked out on the", answer.device)
print(answer.to_pandas())

# %% [markdown]
# ## When the GPU doesn't help
#
# It isn't magic, and it's worth knowing when to leave it alone.
#
# **Small tables.** Giving orders to thousands of workers takes a moment. For a thousand rows, the CPU is done before they've been told what to do.
#
# **Floats.** `trip_distance` is still a float, so a question that adds it up goes to the CPU, even if you ask for the GPU. omxcore doesn't hide that: `notes` says so.

# %%
db.register("few", january.slice(0, 1000), pin=True)      # the first 1,000 rides
small = "SELECT payment_type, SUM(tip) AS tips FROM few GROUP BY payment_type"
small_cpu = stopwatch(lambda: db.sql(small, device="cpu").fetchall())
small_gpu = stopwatch(lambda: db.sql(small, device="gpu").fetchall())
print(f"1,000 rides:   CPU {small_cpu:.2f} ms   GPU {small_gpu:.2f} ms")

miles = db.sql("SELECT SUM(trip_distance) AS miles FROM taxi", device="gpu")
print("Adding up floats:", miles.notes.splitlines()[-1])

# and without device=, omxcore picks the chip
print("Left to choose:   1,000 rides on the", db.sql(small).device + ", three million on the", db.sql(questions["How much did all riders pay?"]).device)

# %% [markdown]
# You don't have to remember any of this. As the last line shows, leave `device` out and omxcore chooses: small tables go to the CPU, big pinned ones to the GPU.
#
# ## Now make it bigger
#
# This is where a GPU earns its keep. We ask one hard question, "how many rides and how much money for every route?", of one month, then three, then six. That's about 20 million rides. DuckDB, the toughest rival from lesson 2, gets the same question and the same data.
#
# The download takes about a minute.

# %%
import duckdb, pyarrow as pa

hard = "SELECT PULocationID, DOLocationID, COUNT(*) AS rides, SUM(total) AS money FROM taxi GROUP BY PULocationID, DOLocationID ORDER BY money DESC, PULocationID, DOLocationID LIMIT 10"
results = []
for months in (1, 3, 6):
    rides = pa.concat_tables(month(m) for m in range(1, months + 1))      # the months, one after another
    db.register("taxi", rides, pin=True)
    duck = duckdb.connect()
    duck.execute("CREATE TABLE taxi AS SELECT * FROM rides")
    answers = [db.sql(hard, device="cpu").fetchall(), db.sql(hard, device="gpu").fetchall(), duck.execute(hard).fetchall()]
    assert answers[0] == answers[1] == answers[2]
    results.append({"million rides": round(rides.num_rows / 1e6, 1),
                    "DuckDB": stopwatch(lambda: duck.execute(hard).fetchall(), 5),
                    "omxcore on the CPU": stopwatch(lambda: db.sql(hard, device="cpu").fetchall(), 5),
                    "omxcore on the GPU": stopwatch(lambda: db.sql(hard, device="gpu").fetchall(), 5)})
    duck.close()

import pandas as pd
table = pd.DataFrame(results).set_index("million rides")
print(table.round(1).to_string())
table.plot(marker="o", ylabel="milliseconds (lower is faster)", title="One hard question, more and more rides", ylim=0);

# %% [markdown]
# Look at how the lines climb. The more rides, the wider the gap.
#
# ## Want to go further?
#
# - **A bigger GPU.** With Colab's paid plan, choose an L4 or A100 in the same menu and run this notebook again. Nothing in the code changes.
# - **Your own computer.** omxcore uses an NVIDIA card (RTX 20 series or newer, on Linux) or the GPU inside an Apple M-series Mac.
#
# ## What you learned
#
# - A GPU has thousands of simple workers and its own memory. `pin=True` puts a table there.
# - Give it big tables and exact numbers. Leave small tables and floats to the CPU.
# - Leave `device` out and omxcore decides. `notes` tells you what it chose, and why.
#
# *Taxi data: [New York City Taxi and Limousine Commission](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), downloaded from the city.*
