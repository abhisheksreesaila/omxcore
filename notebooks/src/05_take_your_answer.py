# %% [markdown]
# # Take your answer with you
#
# COLAB_BUTTON
#
# omxcore found the answer. Now you want it in Python, in another table tool, in a machine learning model, or in a file for a colleague. **Most of these take one line.**
#
# About four minutes.

# %%
#! %pip install -q "omxcore>=1.0.1"
from pathlib import Path
import omxcore

size = Path("sales.csv").write_text("""day,item,cups,price
2026-05-01,tea,3,2.50
2026-05-01,coffee,5,3.20
2026-05-02,tea,4,2.50
2026-05-02,coffee,2,3.20
2026-05-02,cocoa,1,4.00
""")

answer = omxcore.sql("""
    SELECT item, SUM(cups) AS cups, SUM(cups * price) AS money
    FROM 'sales.csv' GROUP BY item ORDER BY money DESC
""")
answer

# %% [markdown]
# `answer` is a small table that omxcore holds for you. Nothing has been turned into Python yet.
#
# ## Plain Python
#
# `fetchall()` gives rows, `to_pydict()` gives columns.

# %%
for item, cups, money in answer.fetchall():
    print(item, "sold", cups, "cups for", money)

print(answer.to_pydict())

# %% [markdown]
# `Decimal('22.40')` is Python's exact kind of number. omxcore keeps money exact, so no cent gets lost to rounding.
#
# ## pandas, Polars and PyArrow
#
# Three Python tools for tables. Each one can take over `answer`.

# %%
import polars as pl

in_pandas = answer.to_pandas()
in_polars = pl.DataFrame(answer)
in_arrow = answer.to_arrow()
print(type(in_pandas), type(in_polars), type(in_arrow), sep="\n")
in_pandas

# %% [markdown]
# ## NumPy, and from there to machine learning
#
# NumPy and PyTorch want plain numbers, not exact decimals. So do charts: pandas refuses to plot a `Decimal`. So change the type **in the question**: `CAST(... AS DOUBLE)` gives an ordinary Python-style number, very slightly rounded. NumPy calls it `float64`.
#
# Then take each column, and set the two side by side: five rows, two columns.

# %%
import numpy as np

numbers = omxcore.sql("SELECT cups, CAST(price AS DOUBLE) AS price FROM 'sales.csv'").to_arrow()
grid = np.column_stack([numbers["cups"].to_numpy(), numbers["price"].to_numpy()])
print(grid.dtype, grid.shape)

try:
    import torch                                          # Colab has it; your computer may not
    print(torch.from_numpy(grid).mean(dim=0))
except ImportError:
    print("PyTorch isn't installed here")

# %% [markdown]
# ## A file
#
# Parquet is the best choice for data you'll read again: small, quick, and it remembers that a price is a price. CSV is for people and spreadsheets: it is only text, so the kinds of value are forgotten.

# %%
answer.write_parquet("answer.parquet")                    # omxcore writes this one itself
answer.to_pandas().to_csv("answer.csv", index=False)      # pandas writes CSV, Excel, JSON and more; index=False leaves out its row numbers

print(Path("answer.csv").read_text())
print(omxcore.sql("SELECT * FROM 'answer.parquet'").fetchall() == answer.fetchall())

# %% [markdown]
# `True`: the Parquet file gives back exactly what went in.
#
# ## Or ask it another question
#
# An answer is a table too. Register it and go on from there. DuckDB, another SQL tool, can even read `answer` by its Python name, because both speak **Apache Arrow**, a shared way to lay out a table in memory.

# %%
import duckdb

db = omxcore.connect()
db.register("by_item", answer)
print("omxcore:", db.sql("SELECT item FROM by_item WHERE money > 10 ORDER BY item").fetchall())
print("DuckDB: ", duckdb.sql("SELECT item FROM answer WHERE money > 10 ORDER BY item").fetchall())

# %% [markdown]
# ## What you learned
#
# | You want | Write |
# |---|---|
# | Python values | `answer.fetchall()` or `answer.to_pydict()` |
# | pandas, Arrow | `answer.to_pandas()`, `answer.to_arrow()` |
# | Polars | `pl.DataFrame(answer)` |
# | a chart | `CAST(... AS DOUBLE)` in the question; then `answer.to_pandas().plot(...)` |
# | NumPy, PyTorch | `CAST(... AS DOUBLE)` in the question; then `answer.to_arrow()["column"].to_numpy()` |
# | a Parquet file | `answer.write_parquet("name.parquet")` |
# | another question | `db.register("name", answer)` |
# | DuckDB | `duckdb.sql("... FROM answer")` |
#
# **Your turn:** in the last box, ask for the drinks that sold **fewer** than 5 cups.
