# %% [markdown]
# # Dates, text and exact money
#
# COLAB_BUTTON
#
# Three kinds of value that go wrong easily. Keep this page as a list to copy from.
#
# About four minutes.

# %%
#! %pip install -q "omxcore>=1.0.1"
from decimal import Decimal          # Python's exact numbers, for the money further down
import omxcore
import pandas as pd

visits = pd.DataFrame({
    "name": ["Ana Ruiz", "Bo Lind", "Cy Adler"],
    "arrived": pd.to_datetime(["2026-05-01 09:05", "2026-05-02 23:40", "2026-06-07 14:00"]),
    "left_at": pd.to_datetime(["2026-05-01 09:50", "2026-05-03 00:10", "2026-06-07 16:30"]),
    "paid": [Decimal("12.35"), Decimal("8.10"), Decimal("40.25")]})

db = omxcore.connect()
db.register("visits", visits)

def ask(question):
    return db.sql(question).to_pandas()

# %% [markdown]
# ## Take a date apart
#
# `EXTRACT` takes one part out. For `DOW`, the day of the week, Sunday is 0.

# %%
ask("""
    SELECT name,
           EXTRACT(MONTH FROM arrived) AS month,
           EXTRACT(DOW FROM arrived) AS weekday,
           EXTRACT(HOUR FROM arrived) AS hour
    FROM visits
""")

# %% [markdown]
# ## Put dates in piles, and measure between them
#
# `DATE_TRUNC('month', ...)` moves every date back to the first of its month, so a month becomes one pile.

# %%
print(ask("SELECT DATE_TRUNC('month', arrived) AS month, COUNT(*) AS visits FROM visits GROUP BY month ORDER BY month"), "\n")

ask("""
    SELECT name,
           EXTRACT(EPOCH FROM left_at - arrived) / 60 AS minutes,
           DATE_DIFF('day', arrived, left_at) AS midnights
    FROM visits
""")

# %% [markdown]
# Careful: `EPOCH` measures the time that went by, in seconds. That's why there is a `/ 60`. `DATE_DIFF('day', ...)` counts **midnights passed**. Bo stayed 30 minutes and gets a 1. (`left_at - arrived` alone isn't allowed: say in what you want it measured, as above.)
#
# To pick a period, compare with a date: `WHERE arrived >= TIMESTAMP '2026-06-01'`.
#
# **A trap in omxcore 1.0.1:** in a CSV file, a date *with a time* is read as the date alone, and every hour becomes 0. Until that is fixed, read such a file with pandas, `pd.read_csv("file.csv", parse_dates=["arrived"])`, and register the result. Parquet files are fine.
#
# ## Text
#
# `SUBSTRING(name, 1, 3)` takes three characters from the first one on, spaces included (SQL counts from 1, Python from 0). `||` glues texts together. In `LIKE`, `%` stands for any characters, or none.

# %%
ask("""
    SELECT UPPER(name) AS shout, LENGTH(name) AS length, SUBSTRING(name, 1, 3) AS start, name || '!' AS hey
    FROM visits
    WHERE name LIKE '%r%'
""")

# %% [markdown]
# Only Cy has a small `r`. Ana Ruiz has a capital `R`, and `LIKE` tells the two apart. To find both, write `UPPER(name) LIKE '%R%'`.
#
# ## Money: exact, or nearly exact?
#
# Computers often store numbers as `DOUBLE`, which is quick but slightly rounded. A `DECIMAL` is exact. See the difference (`fetchall()` gives the bare Python values):

# %%
print(db.sql("SELECT 0.1 + 0.2 AS exact, CAST(0.1 AS DOUBLE) + CAST(0.2 AS DOUBLE) AS nearly").fetchall())
print(db.sql("SELECT SUM(paid) AS total FROM visits").fetchall())

# %% [markdown]
# So for money, use `DECIMAL`. Prices in a CSV file arrive that way. If yours came as `DOUBLE`, turn it: `CAST(price AS DECIMAL(10, 2))` means up to 10 digits, 2 of them after the point. Only for a chart or NumPy, go the other way: `CAST(paid AS DOUBLE)`.
#
# ## Rounding

# %%
ask("""
    SELECT paid, ROUND(paid, 1) AS one_digit, ROUND(paid) AS whole, FLOOR(paid) AS down, CEIL(paid) AS up
    FROM visits
""")

# %% [markdown]
# `ROUND` sends a half away from zero: 12.35 becomes 12.4.
#
# ## What you learned
#
# - `EXTRACT` for a part, `DATE_TRUNC` for a pile, `EXTRACT(EPOCH FROM b - a)` for seconds.
# - `LIKE`, `UPPER`, `LENGTH`, `SUBSTRING`, `||` for text.
# - `DECIMAL` for money.
#
# **Your turn:** who came on a weekend? (`EXTRACT(DOW FROM arrived)` is 0 or 6.)
#
# Every function is in the [reference](https://github.com/abhisheksreesaila/omxcore/blob/main/docs/reference.md#the-sql-it-understands).
