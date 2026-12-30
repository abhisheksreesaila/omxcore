# %% [markdown]
# # SQL in seven small steps
#
# COLAB_BUTTON
#
# SQL is a way to describe the answer you want. You don't say how to find it. This page shows the seven parts of a question, **a word or two at a time**, on a table small enough to check by eye.
#
# About five minutes.

# %%
#! %pip install -q "omxcore>=1.0.1"
from pathlib import Path
import omxcore

size = Path("orders.csv").write_text("""id,customer,item,qty,price
1,Ana,tea,2,2.50
2,Bo,mug,1,12.00
3,Ana,mug,1,12.00
4,Cy,tea,4,2.50
5,,tea,1,2.50
6,Bo,teapot,1,30.00
""")

def ask(question):
    return omxcore.sql(question).to_pandas()

ask("SELECT * FROM 'orders.csv'")

# %% [markdown]
# `*` means every column. `ask` is a helper of ours, so the boxes below stay short.
#
# Look at order 5: there is no customer. The empty place shows as `NaN`. SQL calls it **NULL**, "we don't know".
#
# ## 1. Pick columns, and make new ones

# %%
ask("SELECT id, item, qty * price AS paid FROM 'orders.csv'")

# %% [markdown]
# ## 2. Keep some rows: `WHERE`
#
# Text goes in single quotes. Join conditions with `AND` and `OR`.

# %%
ask("SELECT id, customer, item FROM 'orders.csv' WHERE item = 'tea' AND qty >= 2")

# %% [markdown]
# ## 3. Sort, and take the top: `ORDER BY` and `LIMIT`

# %%
ask("SELECT id, item, qty * price AS paid FROM 'orders.csv' ORDER BY paid DESC LIMIT 3")

# %% [markdown]
# ## 4. Make piles: `GROUP BY`
#
# One row for each item. Everything else in the `SELECT` has to boil a pile down to one value: `SUM`, `COUNT`, `AVG`, `MIN` or `MAX`.
#
# ## 5. Keep some piles: `HAVING`
#
# `WHERE` looks at rows before they are piled up. `HAVING` looks at finished piles.

# %%
ask("""
    SELECT item, COUNT(*) AS orders, SUM(qty * price) AS money
    FROM 'orders.csv'
    GROUP BY item
    HAVING COUNT(*) > 1
    ORDER BY money DESC
""")

# %% [markdown]
# The teapot is gone: only one order.
#
# ## 6. Decide row by row: `CASE`
#
# `CASE WHEN ... THEN ... ELSE ... END` is SQL's `if` and `else`. The box below calls each order big or small.
#
# ## 7. Handle the unknown: `NULL`
#
# Compare something with "unknown", and the answer is "we don't know": never yes. So `customer = NULL` finds nothing, and neither does `customer != NULL`. Even `customer != 'Ana'` leaves out order 5. Ask `customer IS NULL` or `customer IS NOT NULL`, or fill the hole with `COALESCE`, which takes the first value that is known.

# %%
print("= NULL finds ", len(ask("SELECT id FROM 'orders.csv' WHERE customer = NULL")), "rows")
print("IS NULL finds", len(ask("SELECT id FROM 'orders.csv' WHERE customer IS NULL")), "row")

ask("""
    SELECT COALESCE(customer, 'someone') AS customer,
           CASE WHEN qty * price >= 10 THEN 'big' ELSE 'small' END AS size
    FROM 'orders.csv'
    ORDER BY id
""")

# %% [markdown]
# ## The order things happen
#
# You write `SELECT` first, but it is worked out nearly last:
#
# `FROM` → `WHERE` → `GROUP BY` → `HAVING` → `SELECT` → `ORDER BY` → `LIMIT`
#
# That's why `WHERE paid >= 10` fails in step 1: `paid` gets its name later, in `SELECT`. Write `WHERE qty * price >= 10`.
#
# **Your turn:** which customer spent the most? Make one pile for each customer, and leave out the unknown one. Change any box above to try it.
#
# <details><summary>Show the answer</summary>
#
# `ask("SELECT customer, SUM(qty * price) AS spent FROM 'orders.csv' WHERE customer IS NOT NULL GROUP BY customer ORDER BY spent DESC LIMIT 1")`
#
# Bo, with 42.
# </details>
#
# Next: [Put two tables together](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/07_joining_tables.ipynb).
