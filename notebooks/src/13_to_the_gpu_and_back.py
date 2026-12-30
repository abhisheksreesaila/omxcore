# %% [markdown]
# # To the GPU and back
#
# COLAB_BUTTON
#
# A GPU works fast, but only on data in **its own memory**. So every question has a trip: the table goes over, the work happens there, the answer comes back to the CPU. This page follows the trip and measures it.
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

rides = omxcore.sql("SELECT payment_type, PULocationID, CAST(tip_amount AS DECIMAL(10, 2)) AS tip FROM 'taxi.parquet'")
rides.write_parquet("rides.parquet")

def ms(job, tries=7):
    job()                                                      # once before the clock starts
    times = []
    for _ in range(tries):
        start = time.perf_counter()
        job()
        times.append(1000 * (time.perf_counter() - start))
    return sorted(times)[tries // 2]

# %% [markdown]
# ## There: heavy. Back: light.
#
# `pin()` copies a table over. Compare what goes with what returns.

# %%
on_gpu = rides.pin()
db = omxcore.connect()
db.register("rides", on_gpu)

question = "SELECT payment_type, SUM(tip) AS tips FROM rides GROUP BY payment_type ORDER BY payment_type"
answer = db.sql(question)
print(f"went over:  {on_gpu.rows:,} rows, {on_gpu.bytes / 1e6:.0f} MB")
print(f"came back:  {answer.rows} rows, worked out on the {answer.device.upper()}")
answer.to_pandas()

# %% [markdown]
# Three million rows went over, five came back. That is why totals suit a GPU so well: almost nothing has to make the return trip.
#
# The answer is an ordinary table in the computer's memory again. `to_pandas()`, `fetchall()` and all the rest work as always.
#
# ## Pack once, or pack every time?
#
# With `device="gpu"` a table that isn't pinned gets copied **for each question**. Pinned, it stays there.

# %%
db.register("loose", omxcore.read_parquet("rides.parquet"))      # the same rides, read again: a table that isn't on the GPU
loose = question.replace("rides", "loose")

copy_each_time = ms(lambda: db.sql(loose, device="gpu").fetchall())
stays_there = ms(lambda: db.sql(question, device="gpu").fetchall())
only_cpu = ms(lambda: db.sql(loose, device="cpu").fetchall())
print(f"GPU, copied for each question: {copy_each_time:6.1f} ms")
print(f"CPU, nothing copied:           {only_cpu:6.1f} ms")
print(f"GPU, already there:            {stays_there:6.1f} ms")

# %% [markdown]
# Look at the first line against the last: at least half of the time was the trip, not the work. So pin a table if you'll ask it more than one question.
#
# And the CPU? On Colab's small one, even the GPU **with** the trip was quicker. On a desktop computer with a bigger CPU, the CPU beat the trip. And omxcore can't know how many questions you still have. So if you leave `device` out (**auto mode**), it never copies a table by itself: it waits for you to pin.
#
# ## Make room again
#
# `db` can pin a table by its name, and let it go again. After `unpin`, auto mode goes back to the CPU.

# %%
db.pin("loose")
print("pinned:  ", db.is_pinned("loose"), db.sql(loose).device)
db.unpin("loose")
print("unpinned:", db.is_pinned("loose"), db.sql(loose).device)

# %% [markdown]
# ## From a file straight to the GPU
#
# `scan_parquet` opens a file without loading it. Pin that, and the file goes to the GPU piece by piece, without ever sitting in the computer's memory as a whole. It has to fit on the GPU, though: if it doesn't, omxcore reads the file on the CPU instead.

# %%
from_file = omxcore.scan_parquet("rides.parquet").pin()
db.register("from_file", from_file)
same = db.sql(question.replace("rides", "from_file")).fetchall() == answer.fetchall()
print(from_file.rows, "rows, same answer:", same)

# %% [markdown]
# ## What if the GPU is too small?
#
# Then omxcore sends the table in slices, one after another: work on a slice, keep the running totals, make room for the next. We can act that out with a setting for tests that makes omxcore believe the GPU has just 20 MB. It has to be set before omxcore starts, so we use a fresh program.

# %%
import os, subprocess, sys

Path("small.py").write_text("""
import omxcore
rides = omxcore.read_parquet("rides.parquet")
on_gpu = rides.pin()
db = omxcore.connect()
db.register("rides", on_gpu)
answer = db.sql("SELECT payment_type, SUM(tip) AS tips FROM rides GROUP BY payment_type ORDER BY payment_type", device="gpu")
print("all of it stays on the GPU:", on_gpu.is_resident, "| worked out on the", answer.device.upper(), "|", answer.fetchall()[1])
""")
for size in ("the real size", "20M"):
    settings = dict(os.environ) if size == "the real size" else {**os.environ, "MXFRAME_GPU_MEM_BUDGET": size}
    print(f"{size:14}", subprocess.run([sys.executable, "small.py"], env=settings, capture_output=True, text=True, check=True).stdout.strip())

# %% [markdown]
# Both times the GPU did the work, and the totals agree to the cent. The small one just can't keep the table, so it pays for the trip with every question.
#
# ## What you learned
#
# - The trip over is the expensive part. The answer coming back is tiny.
# - `pin` a table you'll ask again, `unpin` it to make room.
# - A file that fits on the GPU can go straight there, piece by piece: `scan_parquet(file).pin()`.
# - A table in memory that is too big for the GPU still works, in slices, but pays for the trip each time.
#
# **Your turn:** ask a question with a **big** answer: `SELECT PULocationID, tip, COUNT(*) AS n FROM rides GROUP BY PULocationID, tip`. How many rows come back now?
