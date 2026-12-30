# %% [markdown]
# # Let omxcore choose the chip
#
# COLAB_BUTTON
#
# Your computer may have two chips that can answer a question: the CPU and the GPU ([lesson 3](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/03_meet_the_gpu.ipynb) introduces them). Which one is better depends on the question. If you say nothing, omxcore picks. This is **auto mode**, and it always tells you its reason.
#
# **First, switch the GPU on. It's free.** In Colab's menu choose **Runtime → Change runtime type → T4 GPU → Save**. About five minutes.

# %%
#! %pip install -q "omxcore>=1.0.1"
from pathlib import Path
from urllib.request import urlretrieve
import time
import omxcore

print("GPU:", omxcore.device_info() or "none yet: switch it on as described above, then run this box again")

if not Path("taxi.parquet").exists():
    urlretrieve("https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet", "taxi.parquet")

rides = omxcore.sql("""
    SELECT payment_type, PULocationID, trip_distance, CAST(tip_amount AS DECIMAL(10, 2)) AS tip
    FROM 'taxi.parquet'
""")

db = omxcore.connect()
db.register("rides", rides)                                    # three million rides, in the computer's memory
db.register("few", rides.to_arrow().slice(0, 1000))            # the first thousand of them

def who(question, device="auto"):
    """Which chip answered, and omxcore's reason."""
    print(db.sql(question, device=device).notes.splitlines()[-1])

# %% [markdown]
# ## The same question, three times
#
# First as things are. Then after **pinning** the table, which copies it to the GPU's own memory. Then on the small table, also pinned.

# %%
who("SELECT payment_type, SUM(tip) AS tips FROM rides GROUP BY payment_type")

db.pin("rides")
who("SELECT payment_type, SUM(tip) AS tips FROM rides GROUP BY payment_type")

db.pin("few")
who("SELECT payment_type, SUM(tip) AS tips FROM few GROUP BY payment_type")

# %% [markdown]
# The question never changed, but the answer to "which chip?" did:
#
# 1. Not on the GPU yet, and auto mode never copies a table there by itself: **CPU**.
# 2. Already there, and big: **GPU**.
# 3. There, but small. The CPU is done before the GPU gets started: **CPU**.
#
# ## Some questions always go to the CPU
#
# The table is pinned and big. Still:

# %%
who("SELECT SUM(trip_distance) AS miles FROM rides")               # adds up slightly rounded numbers
who("SELECT tip FROM rides ORDER BY tip DESC LIMIT 3")             # sorts, and adds nothing up

# %% [markdown]
# - **Rounded numbers** (`FLOAT`, `DOUBLE`): added in a different order, they give a slightly different sum, and thousands of GPU workers don't keep to one order. omxcore prefers the same answer every time. Exact `DECIMAL`s and whole numbers are fine.
# - **No adding up:** the GPU part of omxcore is made for totals, counts and averages.
#
# ## You can insist
#
# `device="gpu"` or `device="cpu"` overrules auto mode. If the GPU can't do it, omxcore still answers, on the CPU, and says so.

# %%
who("SELECT payment_type, SUM(tip) AS tips FROM few GROUP BY payment_type", device="gpu")
who("SELECT SUM(trip_distance) AS miles FROM rides", device="gpu")

# %% [markdown]
# ## Does it choose well?
#
# Don't take our word for it. For three questions, this times both chips and marks the one that auto mode picked.

# %%
def ms(question, device):
    db.sql(question, device=device).fetchall()                 # once before the clock starts
    times = []
    for _ in range(9):
        start = time.perf_counter()
        db.sql(question, device=device).fetchall()
        times.append(1000 * (time.perf_counter() - start))
    return sorted(times)[4]

for name, question in {
    "tips by payment type, 3 million rides": "SELECT payment_type, SUM(tip) AS tips FROM rides GROUP BY payment_type",
    "rides by zone, 3 million rides": "SELECT PULocationID, COUNT(*) AS n FROM rides GROUP BY PULocationID",
    "tips by payment type, 1,000 rides": "SELECT payment_type, SUM(tip) AS tips FROM few GROUP BY payment_type",
}.items():
    cpu, gpu, picked = ms(question, "cpu"), ms(question, "gpu"), db.sql(question).device
    print(f"{name:38} CPU {cpu:6.2f} ms   GPU {gpu:6.2f} ms   auto picked the {picked.upper()}")

# %% [markdown]
# Auto mode follows simple rules, not a stopwatch. A table counts as big from **one million rows** on. So close to that line it can be wrong, both ways: the GPU may win on a smaller table, and a strong CPU on a bigger one. Time it, and insist with `device`.
#
# ## What you learned
#
# - Leave `device` out, and pin the big tables you'll ask about again and again.
# - The last line of `notes` says which chip, and why.
# - Exact numbers, big tables, totals: GPU. Everything else: CPU.
#
# **Your turn:** make a table of 500,000 rides with `rides.to_arrow().slice(0, 500_000)`, pin it, and time both chips. Would you have chosen as auto mode does?
