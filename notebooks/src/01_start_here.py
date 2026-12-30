# %% [markdown]
# # Start here: ask a file a question
#
# COLAB_BUTTON
#
# You have a file full of data and a question about it. **omxcore** is a small program that reads the file and answers, fast.
#
# This takes about five minutes. You need a little Python and nothing else.
#
# Click a grey box and press **Shift + Enter** to run it. Go from top to bottom.

# %%
#! %pip install -q omxcore
import omxcore
print("omxcore", omxcore.__version__, "is ready")

# %% [markdown]
# ## Five rows first
#
# Here is a tiny file: five orders from a shop.

# %%
open("orders.csv", "w").write("""region,qty,revenue
West,3,12.50
East,1,4.00
West,5,20.25
North,4,9.99
East,7,30.00
""");

# %% [markdown]
# **The question:** how much money did each region make?
#
# We write it in SQL, the language most data tools speak. It reads almost like English:
#
# - `SELECT region, SUM(revenue)`: show me each region and its total
# - `FROM 'orders.csv'`: look in this file
# - `GROUP BY region`: make one pile per region

# %%
answer = omxcore.sql("""
    SELECT region, SUM(revenue) AS total
    FROM 'orders.csv'
    GROUP BY region
    ORDER BY total DESC
""")
answer.to_pandas()

# %% [markdown]
# East made the most. You could have worked that out by hand.
#
# **Your turn:** change `SUM(revenue)` to `SUM(qty)` and run it again. Two regions tie: which ones?
#
# ## Now three million rows
#
# New York City publishes every yellow taxi ride. This downloads January 2024 (about 50 MB), and a small list of neighbourhood names.

# %%
from pathlib import Path
from urllib.request import urlretrieve

CITY = "https://d37ci6vzurychx.cloudfront.net/"
for address, name in [("trip-data/yellow_tripdata_2024-01.parquet", "taxi.parquet"),
                      ("misc/taxi_zone_lookup.csv", "zones.csv")]:
    if not Path(name).exists():
        urlretrieve(CITY + address, name)

omxcore.sql("SELECT COUNT(*) AS rides FROM 'taxi.parquet'").to_pandas()

# %% [markdown]
# Nearly three million rides. A spreadsheet stops at about one million rows.
#
# We'll ask this file several questions, so let's open it once and give it a short name, `taxi`.

# %%
db = omxcore.connect()
db.register("taxi", "taxi.parquet");

# %% [markdown]
# ### When is New York busiest?
#
# The same idea as before, with one pile per hour of the day.

# %%
by_hour = db.sql("""
    SELECT EXTRACT(HOUR FROM tpep_pickup_datetime) AS hour, COUNT(*) AS rides
    FROM taxi
    GROUP BY hour
    ORDER BY hour
""").to_pandas()

by_hour.plot.bar(x="hour", y="rides", legend=False, title="Taxi rides by hour, January 2024", rot=0, figsize=(10, 3));

# %% [markdown]
# Quiet before dawn, busiest at six in the evening.
#
# ### Where do people get in?
#
# The rides only hold a number for each neighbourhood. The names are in the other file, so we ask omxcore to match them up. That is what `JOIN` does.

# %%
db.sql("""
    SELECT zones.Zone AS neighbourhood, COUNT(*) AS rides
    FROM taxi JOIN 'zones.csv' AS zones ON taxi.PULocationID = zones.LocationID
    GROUP BY zones.Zone
    ORDER BY rides DESC
    LIMIT 5
""").to_pandas()

# %% [markdown]
# ### Do people tip more on long rides?
#
# `WHERE` keeps only some rows. Here: rides paid by card (`payment_type = 1`), because the city doesn't record cash tips.

# %%
db.sql("""
    SELECT CASE WHEN trip_distance < 2 THEN '1. under 2 miles'
                WHEN trip_distance < 10 THEN '2. 2 to 10 miles'
                ELSE '3. 10 miles or more' END AS ride,
           COUNT(*) AS rides,
           AVG(tip_amount) AS average_tip,
           100 * SUM(tip_amount) / SUM(fare_amount) AS tip_percent
    FROM taxi
    WHERE payment_type = 1 AND fare_amount > 0
    GROUP BY ride
    ORDER BY ride
""").to_pandas().round(2)

# %% [markdown]
# Longer rides get a bigger tip in dollars, but a smaller share of the fare.
#
# ## How long did that take?
#
# Let's time the last kind of question.

# %%
import time

start = time.perf_counter()
answer = db.sql("SELECT payment_type, COUNT(*) AS rides, AVG(tip_amount) AS tip FROM taxi GROUP BY payment_type")
print(f"{answer.rows} groups from three million rides in {1000 * (time.perf_counter() - start):.0f} thousandths of a second")

# %% [markdown]
# omxcore can also tell you what it did. Every answer carries `notes`. Two lines are worth knowing now:

# %%
for line in answer.notes.splitlines():
    if line.startswith(("columns read", "device")):
        print(line)

# %% [markdown]
# - **columns read:** it looked at 2 of the file's 19 columns, because the question only needed 2. That is one reason it's quick.
# - **device:** which chip did the work. Here it was the CPU, the chip every computer has. (The part in brackets is omxcore's reason. You can skip it for now.) Some computers have a GPU too, and lesson 3 is about that.
#
# ## Now try your file
#
# Click the folder icon on the left, drop in a `.csv` or `.parquet` file, put its name below, and remove the `#` signs.

# %%
# mine = "my_file.csv"
# omxcore.sql(f"SELECT * FROM '{mine}' LIMIT 5").to_pandas()

# %% [markdown]
# ## What you learned
#
# - SQL asks a question; omxcore reads the file and answers.
# - `GROUP BY` makes piles, `WHERE` picks rows, `JOIN` matches two files.
# - Five rows or three million, the question looks the same.
#
# **Something wrong or confusing?** [Tell us](https://github.com/abhisheksreesaila/omxcore/issues), with the question you asked and `answer.notes`.
#
# *Taxi data: [New York City Taxi and Limousine Commission](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), downloaded from the city.*
