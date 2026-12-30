# %% [markdown]
# # Read the plan
#
# COLAB_BUTTON
#
# You say **what** you want. A part of omxcore called the **planner** decides **how** to find it: what to read, what to throw away first, which table to start from. You can ask to see its plan.
#
# About five minutes.

# %%
#! %pip install -q "omxcore>=1.0.1"
from pathlib import Path
from urllib.request import urlretrieve
import omxcore

CITY = "https://d37ci6vzurychx.cloudfront.net/"
if not Path("taxi.parquet").exists():
    urlretrieve(CITY + "trip-data/yellow_tripdata_2024-01.parquet", "taxi.parquet")
if not Path("zones.csv").exists():
    urlretrieve(CITY + "misc/taxi_zone_lookup.csv", "zones.csv")

db = omxcore.connect()
db.register("taxi", "taxi.parquet")          # three million rides
db.register("zones", "zones.csv")            # 265 neighbourhoods

def plan(question):
    for (line,) in db.sql("EXPLAIN " + question).fetchall():
        print(line if len(line) < 150 else line[:100] + " ... " + line[-40:])      # a long line loses its middle

# %% [markdown]
# `plan` is a helper of ours: it puts the word `EXPLAIN` in front of a question and prints the answer line by line.
#
# ## `EXPLAIN`: show me, don't run it
#
# The question isn't run yet, so some choices are left open and some row counts are guesses. (Exception: steps you name with `WITH`, and questions inside the question, do run first.)

# %%
plan("SELECT payment_type, COUNT(*) AS rides FROM taxi WHERE trip_distance > 5 GROUP BY payment_type")

# %% [markdown]
# The top half, the **logical plan**, is your question as a stack of steps. Read it from the bottom up: scan the table, filter, make groups, show the result.
#
# The lower half, the **physical plan**, is how this computer will do it. The line to look for is `columns read`: 2 of 19. The other 17 are never touched.
#
# ## It moves your filter
#
# Here the `WHERE` is written after the join. Look where the planner puts the two filters.

# %%
plan("""
    SELECT zones.Zone, COUNT(*) AS rides
    FROM taxi JOIN zones ON taxi.PULocationID = zones.LocationID
    WHERE zones.Borough = 'Queens' AND taxi.trip_distance > 10
    GROUP BY zones.Zone
""")

# %% [markdown]
# Each filter sits right above the table it belongs to, **below** the join. Rows are thrown away before the matching starts, so there is less to match. You could have written the question that way yourself. You don't have to.
#
# ## It picks the order
#
# Three tables can be joined in several orders. Here the small table is written first. (`PU` in a column name is the pick-up, `DO` the drop-off.)

# %%
plan("""
    SELECT start.Zone AS start_zone, finish.Zone AS finish_zone, COUNT(*) AS rides
    FROM zones AS start
    JOIN taxi ON taxi.PULocationID = start.LocationID
    JOIN zones AS finish ON taxi.DOLocationID = finish.LocationID
    GROUP BY start.Zone, finish.Zone
""")

# %% [markdown]
# Find the line `join order`. The planner turned it round: it walks through the big table once, and looks each ride up in two small lists.
#
# ## `EXPLAIN ANALYZE`: run it, and show the times
#
# This one really does the work, so on a slow question you wait. In return it knows how long it took and how many rows came out: look at the last lines, under `Actual`.

# %%
plan("ANALYZE SELECT PULocationID, COUNT(*) AS rides FROM taxi GROUP BY PULocationID ORDER BY rides DESC LIMIT 3")

# %% [markdown]
# ## The same story, after any question
#
# Every answer carries the physical half, with the times, in `notes`. When something is slower than you expected, look here first.

# %%
answer = db.sql("SELECT AVG(tip_amount) AS tip FROM taxi WHERE payment_type = 1")
print(answer.notes)

# %% [markdown]
# ## What you learned
#
# - `EXPLAIN` shows the plan, `EXPLAIN ANALYZE` also runs it, `answer.notes` tells you afterwards.
# - The planner reads only the columns you name, filters before it joins, and picks the join order.
#
# **Your turn:** what does `columns read` say for `SELECT * FROM taxi WHERE trip_distance > 100`? And if you ask for `fare_amount` only?
