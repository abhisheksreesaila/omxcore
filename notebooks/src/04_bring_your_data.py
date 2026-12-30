# %% [markdown]
# # Bring your data
#
# COLAB_BUTTON
#
# Your data is already somewhere: a file, a pandas table, a database. This page shows how to hand each kind to omxcore. **It is always the same one step.**
#
# About four minutes. If SQL is new to you, do [Start here](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/01_start_here.ipynb) first.

# %%
#! %pip install -q "omxcore>=1.0.1" datasets
import os
from pathlib import Path
import omxcore

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"      # Hugging Face, further down: public data, so no account needed,
os.environ["HF_HUB_VERBOSITY"] = "error"               # and no messages about one

# %% [markdown]
# ## A file: put its name in quotes
#
# CSV, TSV and Parquet files need no preparation. `FROM 'cities.csv'` is enough.
#
# (One exception in omxcore 1.0.1: if a CSV has dates **with a time**, the time gets lost. Read that file with pandas and register it, as below.)

# %%
size = Path("cities.csv").write_text("""city,people
Oslo,700
Lima,10000
Pune,6800
""")

cities = omxcore.sql("SELECT * FROM 'cities.csv'")
cities.write_parquet("cities.parquet")                                     # the same three rows as a Parquet file
omxcore.sql("SELECT SUM(people) AS thousands FROM 'cities.parquet'").to_pandas()

# %% [markdown]
# ## A table from another tool: give it a name
#
# `register("cities", table)` tells omxcore: when I say `cities`, I mean this table. Here are the same three rows, held by six different tools.

# %%
import sqlite3
import duckdb, numpy as np, pandas as pd, polars as pl, pyarrow as pa

names, people = ["Oslo", "Lima", "Pune"], [700, 10000, 6800]
shop_database = sqlite3.connect(":memory:")
pd.DataFrame({"city": names, "people": people}).to_sql("cities", shop_database, index=False)

sources = {
    "pandas": pd.DataFrame({"city": names, "people": people}),
    "Polars": pl.DataFrame({"city": names, "people": people}),
    "PyArrow": pa.table({"city": names, "people": people}),
    "NumPy": pa.table({"city": names, "people": np.array(people)}),            # NumPy arrays have no column names: pa.table adds them
    "DuckDB": duckdb.sql("SELECT * FROM 'cities.csv'"),
    "SQLite": pd.read_sql("SELECT * FROM cities", shop_database),              # pandas can read most databases
}

db = omxcore.connect()
for tool, table in sources.items():
    db.register("cities", table)
    print(f"{tool:8}", db.sql("SELECT COUNT(*) AS cities, SUM(people) AS thousands FROM cities").fetchall())

# %% [markdown]
# Six tools, one answer. They can all do this because they share a way to lay out a table in memory, called **Apache Arrow**. A tool that speaks Arrow can pass its table to omxcore.
#
# ## Other kinds of file: let PyArrow open them
#
# omxcore doesn't read JSON, Feather or ORC files itself. PyArrow does, and hands the table over. It also reads a **whole folder** of Parquet files as one table.

# %%
import pyarrow.dataset, pyarrow.feather, pyarrow.json, pyarrow.orc

table = cities.to_arrow()
Path("cities.json").write_text('{"city": "Oslo", "people": 700}\n{"city": "Lima", "people": 10000}\n{"city": "Pune", "people": 6800}\n')
pa.feather.write_feather(table, "cities.feather")
pa.orc.write_table(pa.table({"city": names, "people": people}), "cities.orc")
Path("folder").mkdir(exist_ok=True)
for part in range(3):
    omxcore.write_parquet(table.slice(part, 1), f"folder/part{part}.parquet")      # one city in each file

for kind, opened in {
    "JSON": pa.json.read_json("cities.json"),
    "Feather": pa.feather.read_table("cities.feather"),
    "ORC": pa.orc.read_table("cities.orc"),
    "a folder": pa.dataset.dataset("folder").scanner().to_reader(),
}.items():
    db.register("cities", opened)
    print(f"{kind:8}", db.sql("SELECT COUNT(*) AS cities, SUM(people) AS thousands FROM cities").fetchall())

# %% [markdown]
# ## A dataset from Hugging Face
#
# Hugging Face hosts hundreds of thousands of public datasets. `with_format("arrow")[:]` asks for all rows as an Arrow table. This one is famous: 150 iris flowers, from a paper of 1936.

# %%
from datasets import load_dataset

iris = load_dataset("scikit-learn/iris", split="train")
db.register("iris", iris.with_format("arrow")[:])
db.sql("SELECT Species, COUNT(*) AS flowers, ROUND(AVG(PetalLengthCm), 2) AS petal_cm FROM iris GROUP BY Species ORDER BY petal_cm").to_pandas()

# %% [markdown]
# ## What won't fit
#
# A cell has to hold **one** value: a number, a text, a date, a time stamp, true or false. If it holds a small table of its own, omxcore says which column is the problem. PyArrow's `flatten()` often fixes it, by giving each inner value its own column.

# %%
nested = pa.table({"city": ["Oslo"], "place": [{"country": "Norway", "north": 59.9}]})
try:
    db.register("places", nested)
except omxcore.OmxError as problem:
    print(problem)

db.register("places", nested.flatten())
db.sql('SELECT city, "place.country" AS country FROM places').to_pandas()

# %% [markdown]
# ## What you learned
#
# - A CSV, TSV or Parquet file: write its name in quotes after `FROM`.
# - A table from pandas, Polars, PyArrow, DuckDB: `db.register("name", table)`.
# - Anything else: open it with PyArrow or pandas first, then register that.
#
# **Your turn:** click the folder icon on the left, drop in a file of your own, and ask for its first five rows.
#
# Next: [Take your answer with you](https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/05_take_your_answer.ipynb).
