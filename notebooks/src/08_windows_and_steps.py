# %% [markdown]
# # Running totals, ranks and steps
#
# COLAB_BUTTON
#
# `GROUP BY` squeezes many rows into one. A **window** doesn't: every row stays, and gets to look at its neighbours. That's how you get a running total, a rank, or "how much more than yesterday?".
#
# About five minutes. You should know `GROUP BY` ([SQL in seven small steps](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/06_sql_basics.ipynb)).

# %%
#! %pip install -q "omxcore>=1.0.1"
import omxcore
import pandas as pd

db = omxcore.connect()
db.register("sales", pd.DataFrame({
    "day": [1, 1, 2, 2, 3, 3],
    "shop": ["North", "South", "North", "South", "North", "South"],
    "money": [10, 40, 30, 20, 20, 60]}))

def ask(question):
    return db.sql(question).to_pandas()

# %% [markdown]
# ## A running total
#
# `OVER (...)` is what makes a window. `PARTITION BY shop` says: only look at rows of your own shop. `ORDER BY day` puts those rows in order, so `SUM` can add from the first day up to this one, and `LAG` knows which row came before.

# %%
ask("""
    SELECT shop, day, money,
           SUM(money) OVER (PARTITION BY shop ORDER BY day) AS so_far,
           money - LAG(money) OVER (PARTITION BY shop ORDER BY day) AS change
    FROM sales
    ORDER BY shop, day
""")

# %% [markdown]
# `LAG(money)` is the money one row earlier. Day 1 has no day before it, so its `change` is empty.
#
# ## The best row of each group
#
# `ROW_NUMBER()` counts the rows 1, 2, 3... in the order you give. If two rows tie for first place, one of them gets the 1. `QUALIFY` then keeps the rows you want. It is to windows what `HAVING` is to groups.

# %%
ask("""
    SELECT shop, day, money
    FROM sales
    QUALIFY ROW_NUMBER() OVER (PARTITION BY shop ORDER BY money DESC) = 1
    ORDER BY shop
""")

# %% [markdown]
# Try that with `GROUP BY`: you'd find the biggest amount, but not **which day** it was.
#
# ## One step at a time: `WITH`
#
# A long question is easier in steps. `WITH name AS (...)` gives a step a name, and the next step uses it like a table. A question in brackets, like the one after `>`, is worked out first.

# %%
ask("""
    WITH per_day AS (
        SELECT day, SUM(money) AS money FROM sales GROUP BY day
    )
    SELECT day, money
    FROM per_day
    WHERE money > (SELECT AVG(money) FROM per_day)
""")

# %% [markdown]
# Only day 3 beat the average day.
#
# ## Now with three million taxi rides
#
# The same words, on New York's January 2024. Step 1 counts the rides of each day: `DATE_TRUNC('day', ...)` drops the clock time, and the `WHERE` drops a few rides with a wrong date. Step 2 averages each day with the six rows before it (`6 PRECEDING`), which smooths out the week. The first six days have fewer to average. (The download is about 50 MB.)

# %%
from pathlib import Path
from urllib.request import urlretrieve

if not Path("taxi.parquet").exists():
    urlretrieve("https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet", "taxi.parquet")

days = omxcore.sql("""
    WITH per_day AS (
        SELECT DATE_TRUNC('day', tpep_pickup_datetime) AS day, COUNT(*) AS rides
        FROM 'taxi.parquet'
        WHERE tpep_pickup_datetime >= TIMESTAMP '2024-01-01' AND tpep_pickup_datetime < TIMESTAMP '2024-02-01'
        GROUP BY day
    )
    SELECT day, rides, AVG(rides) OVER (ORDER BY day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS week_average
    FROM per_day
    ORDER BY day
""").to_pandas()
days.plot(x="day", y=["rides", "week_average"], ylim=0, title="Taxi rides a day, January 2024");

# %% [markdown]
# The jagged line is the days, with a dip every Sunday or Monday. The smooth one is the week's average.
#
# ## What you learned
#
# - A window keeps every row: `SUM(...) OVER (PARTITION BY ... ORDER BY ...)`.
# - `LAG` looks one row back. `ROW_NUMBER` with `QUALIFY` picks the best row of each group.
# - `WITH` cuts a long question into named steps.
#
# **Your turn:** in the box under *The best row of each group*, find each shop's **worst** day. You only have to remove one word.
