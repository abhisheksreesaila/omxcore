# %% [markdown]
# # Files bigger than your memory
#
# COLAB_BUTTON
#
# A computer has two places for data: the **disk**, large and slow, and the **memory**, small and quick. What if a file is too big for memory? Then don't load it. Read it **piece by piece**, and keep only the answer.
#
# About five minutes.

# %%
#! %pip install -q "omxcore>=1.0.1"
from pathlib import Path
from urllib.request import urlretrieve
import pyarrow.parquet as pq
import omxcore

months = []
for month in ("01", "02", "03"):
    file = f"taxi_{month}.parquet"
    if not Path(file).exists():
        urlretrieve(f"https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-{month}.parquet", file)
    months.append(pq.ParquetFile(file))

# one big file, written in pieces of half a million rides
with pq.ParquetWriter("quarter.parquet", months[0].schema_arrow) as big:
    for month in months:
        for piece in month.iter_batches(500_000):
            big.write_batch(piece.cast(big.schema))

print(f"{Path('quarter.parquet').stat().st_size / 1e6:.0f} MB on disk")

# %% [markdown]
# ## Open it without loading it
#
# `scan_parquet` reads only the last page of the file, a table of contents. That is why it is instant.

# %%
rides = omxcore.scan_parquet("quarter.parquet")
print(rides)
print("pieces in the file:", pq.ParquetFile("quarter.parquet").num_row_groups)

# %% [markdown]
# Nearly ten million rides, and none of them is in memory yet.
#
# ## Ask it a question
#
# Register it like any table. The question looks the same as always.

# %%
db = omxcore.connect()
db.register("rides", rides)

answer = db.sql("SELECT payment_type, COUNT(*) AS rides, AVG(tip_amount) AS tip FROM rides GROUP BY payment_type ORDER BY rides DESC")
print([line for line in answer.notes.splitlines() if line.startswith(("ran", "columns"))])
answer.to_pandas()

# %% [markdown]
# `ran:` tells the story. omxcore went through all the pieces (**row groups**), added each to the running result, and let it go. And of 19 columns it read two.
#
# ## How much memory did that save?
#
# Let's measure. Each way gets a fresh program, which reports the most memory it used for the job. (It asks Linux for that number, as on Colab. On a Mac this box won't run.)

# %%
import subprocess, sys

Path("measure.py").write_text("""
import sys, time, omxcore
def most_memory():
    return int(next(l for l in open("/proc/self/status") if l.startswith("VmHWM")).split()[1]) / 1000
db = omxcore.connect()
before, start = most_memory(), time.perf_counter()
db.register("rides", omxcore.scan_parquet("quarter.parquet") if sys.argv[1] == "scan" else omxcore.read_parquet("quarter.parquet"))
for question in range(int(sys.argv[2])):
    db.sql("SELECT payment_type, AVG(tip_amount) AS tip FROM rides GROUP BY payment_type").fetchall()
print(f"{most_memory() - before:.0f} {1000 * (time.perf_counter() - start):.0f}")
""")

def measure(way, questions):
    out = subprocess.run([sys.executable, "measure.py", way, str(questions)], capture_output=True, text=True, check=True).stdout
    return [int(number) for number in out.split()]

for questions in (1, 50):
    for way, words in (("read", "load it all"), ("scan", "piece by piece")):
        memory, ms = measure(way, questions)
        print(f"{questions:2} question{'s' * (questions > 1):1}   {words:15} {memory:5} MB of memory   {ms:6} ms")

# %% [markdown]
# Notice how the file grew: it is packed tightly on disk, and takes several times as much room once it is loaded.
#
# For one question, piece by piece wins twice: far less memory, and quicker too, because it never loads the 17 columns it doesn't need.
#
# For fifty questions, loading pays off. Piece by piece has to read and unpack the file again every single time.
#
# ## What you learned
#
# - `omxcore.scan_parquet(file)` opens a Parquet file of any size at once and reads it in pieces. (Only Parquet: a CSV file is always loaded.)
# - Use it when the file is big, or you have only a question or two. What still has to fit: the pieces being worked on, and the **answer**. A million groups are a million rows in memory.
# - Load the file when it fits and you'll ask a lot. `db.register("rides", "file.parquet")` decides for you: it scans a Parquet file that is bigger, on disk, than a quarter of your memory, and loads a smaller one.
#
# **Your turn:** change `(1, 50)` to `(1, 5, 20, 50)`. After about how many questions does loading start to pay?
