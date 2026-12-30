# %% [markdown]
# # Put two tables together
#
# COLAB_BUTTON
#
# Orders in one table, customers in another. A **join** matches them up. There are only a few kinds, and the difference is what happens to rows **without** a match.
#
# About five minutes. You should know `SELECT` and `GROUP BY` ([SQL in seven small steps](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/06_sql_basics.ipynb)).

# %%
#! %pip install -q "omxcore>=1.0.1"
import omxcore
import pandas as pd

db = omxcore.connect()
db.register("orders", pd.DataFrame({"id": [1, 2, 3, 4], "customer": ["Ana", "Bo", "Ana", "Cy"], "paid": [5, 12, 12, 10]}))
db.register("customers", pd.DataFrame({"name": ["Ana", "Bo", "Dee"], "town": ["Oslo", "Lima", "Pune"]}))

def ask(question):
    return db.sql(question).to_pandas()

# %% [markdown]
# Two rows have no partner: **Cy** ordered but isn't in `customers`. **Dee** is a customer who never ordered. Watch what happens to them.
#
# ## `JOIN`: only rows that match

# %%
ask("SELECT id, customer, town, paid FROM orders JOIN customers ON orders.customer = customers.name ORDER BY id")

# %% [markdown]
# Cy's order is gone, without a warning. If you added up `paid` now, you'd be 10 short.
#
# ## `LEFT JOIN`: keep every row of the left table

# %%
ask("SELECT id, customer, town, paid FROM orders LEFT JOIN customers ON orders.customer = customers.name ORDER BY id")

# %% [markdown]
# Cy is back, and the town is empty.
#
# ## `SEMI JOIN` and `ANTI JOIN`: has a match, or hasn't
#
# These add no columns. They only answer yes or no for each row of the left table. (`fetchall()` gives the answer as plain Python rows.)

# %%
print("Have ordered:  ", db.sql("SELECT name FROM customers SEMI JOIN orders ON orders.customer = customers.name ORDER BY name").fetchall())
print("Never ordered: ", db.sql("SELECT name FROM customers ANTI JOIN orders ON orders.customer = customers.name").fetchall())

# %% [markdown]
# ## The classic mistake: a name that's there twice
#
# In the table `careless`, someone entered Ana a second time. Now each of Ana's orders finds two partners, and is counted twice.

# %%
db.register("careless", pd.DataFrame({"name": ["Ana", "Ana", "Bo", "Dee"], "town": ["Oslo", "Oslo", "Lima", "Pune"]}))

for table in ["customers", "careless"]:
    print(table, db.sql(f"SELECT SUM(paid) AS total FROM orders LEFT JOIN {table} AS c ON orders.customer = c.name").fetchall())

ask("SELECT name, COUNT(*) AS times FROM careless GROUP BY name HAVING COUNT(*) > 1")

# %% [markdown]
# 39 became 56, and nothing looked wrong. The last question is the one to ask **before** a join: is any name in there twice?
#
# ## `ASOF JOIN`: the latest one so far
#
# Clocks rarely agree. Here a price changes now and then, and we want the price that held at the moment of each sale. No times are equal, so a plain `JOIN` would find nothing.

# %%
def clock(times):
    return pd.to_datetime([f"2026-05-01 {t}" for t in times])

db.register("prices", pd.DataFrame({"since": clock(["09:00", "09:10", "09:20"]), "price": [100, 101, 99]}))
db.register("sales", pd.DataFrame({"at": clock(["09:05", "09:12", "09:40"]), "pieces": [1, 2, 3]}))
ask("SELECT at, pieces, price FROM sales ASOF JOIN prices ON sales.at >= prices.since ORDER BY at")

# %% [markdown]
# ## What you learned
#
# | Join | A left row without a match |
# |---|---|
# | `JOIN` | disappears |
# | `LEFT JOIN` | stays, with empty places |
# | `SEMI JOIN` | disappears, and nothing is added to the others |
# | `ANTI JOIN` | is all you get |
# | `ASOF JOIN` | disappears; "match" means the latest one at that time or before |
#
# omxcore has no `RIGHT JOIN` or `FULL JOIN` yet. For a `RIGHT JOIN`, swap the two tables and use `LEFT JOIN`.
#
# **Your turn:** list every customer with the money they spent, including the ones who never ordered.
#
# <details><summary>Show the answer</summary>
#
# `ask("SELECT name, SUM(paid) AS spent FROM customers LEFT JOIN orders ON customers.name = orders.customer GROUP BY name ORDER BY name")`
#
# Ana 17, Bo 12, and Dee's place is empty.
# </details>
