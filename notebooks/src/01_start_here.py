# %% [markdown]
# # Start here: ask a file a question
#
# COLAB_BUTTON
#
# You have a file full of data and a question about it. **omxcore** is a small program that reads the file and answers, fast.
#
# This takes about five minutes. You need a little Python and, to run it on Colab, a free Google account.
#
# To run a code box, click it and press **Shift + Enter**, or press its ▶ button. Go from top to bottom. The first one installs omxcore.

# %%
#! %pip install -q omxcore
import omxcore
print("omxcore", omxcore.__version__, "is ready")

# %% [markdown]
# ## Five rows first
#
# This makes a tiny file: five orders from a shop.

# %%
from pathlib import Path

size = Path("orders.csv").write_text("""region,qty,revenue
West,3,12.50
East,1,4.00
West,5,20.25
North,4,9.99
East,7,30.00
""")

# %% [markdown]
# **The question:** how much money did each region make?
#
# We ask in SQL, a language most data tools speak. Line by line:
#
# - `SELECT region, SUM(revenue) AS total`: show each region and its added-up revenue, and call that column "total"
# - `FROM 'orders.csv'`: look in this file
# - `GROUP BY region`: make one pile per region
# - `ORDER BY total DESC`: biggest total first ("DESC" is short for descending)
#
# At the end, `.to_pandas()` turns the answer into a table that's nice to look at.

# %%
omxcore.sql("""
    SELECT region, SUM(revenue) AS total
    FROM 'orders.csv'
    GROUP BY region
    ORDER BY total DESC
""").to_pandas()

# %% [markdown]
# East made the most. You could have worked that out by hand.
#
# **Your turn:** change `SUM(revenue)` to `SUM(qty)` and run it again. Two regions tie: which ones?
#
# ## Now three million rows
#
# New York City publishes every yellow taxi ride. The next box downloads January 2024 (about 50 MB) and a small list of neighbourhood names.
#
# The big file ends in `.parquet`. That's a format for large tables: like a CSV, but smaller and quicker to read.
#
# Then it asks how many rides there are. `COUNT(*)` means "count the rows".

# %%
from urllib.request import urlretrieve

CITY = "https://d37ci6vzurychx.cloudfront.net/"
if not Path("taxi.parquet").exists():
    urlretrieve(CITY + "trip-data/yellow_tripdata_2024-01.parquet", "taxi.parquet")
if not Path("zones.csv").exists():
    urlretrieve(CITY + "misc/taxi_zone_lookup.csv", "zones.csv")

omxcore.sql("SELECT COUNT(*) AS rides FROM 'taxi.parquet'").to_pandas()

# %% [markdown]
# Nearly three million rides. A spreadsheet stops at about one million rows.
#
# ## When is New York busiest?
#
# We have several questions, so first we load the file once and give it a short name, `taxi`.
#
# Then it's the same idea as before: one pile per hour of the day. The city calls the start of a ride `tpep_pickup_datetime`, and `EXTRACT(HOUR FROM ...)` takes the hour out of it.

# %%
db = omxcore.connect()
db.register("taxi", "taxi.parquet")

by_hour = db.sql("""
    SELECT EXTRACT(HOUR FROM tpep_pickup_datetime) AS hour, COUNT(*) AS rides
    FROM taxi
    GROUP BY hour
    ORDER BY hour
""").to_pandas()
by_hour.plot.bar(x="hour", y="rides", title="Taxi rides by hour of the day (0 is midnight, 18 is 6 pm)");

# %% [markdown]
# Quiet before dawn, busiest at 6 in the evening.
#
# ## Where do people get in?
#
# Each ride only has a number for the neighbourhood where it started, `PULocationID` ("PU" is for pick-up). The names are in the other file, `zones.csv`.
#
# `JOIN` puts the two side by side, and `ON` says how they match: the number in one equals the number in the other. `LIMIT 5` shows only the first five rows.

# %%
db.sql("""
    SELECT zones.Zone AS neighbourhood, COUNT(*) AS rides
    FROM taxi JOIN 'zones.csv' AS zones
    ON taxi.PULocationID = zones.LocationID
    GROUP BY zones.Zone
    ORDER BY rides DESC
    LIMIT 5
""").to_pandas()

# %% [markdown]
# JFK Airport comes first.
#
# ## Do people tip more on long rides?
#
# One pile per mile. `CAST(trip_distance AS INTEGER)` turns 2.3 miles into a whole number, 2, and `AVG` gives the average tip in each pile.
#
# `WHERE` keeps only the rows we want. Here: rides under 20 miles, paid by card (the city writes that as `payment_type = 1`), because cash tips aren't recorded.
#
# We also time it, to see how long omxcore needs for three million rides.

# %%
import time

start = time.perf_counter()
tips = db.sql("""
    SELECT CAST(trip_distance AS INTEGER) AS miles, AVG(tip_amount) AS average_tip
    FROM taxi
    WHERE payment_type = 1 AND trip_distance < 20
    GROUP BY miles
    ORDER BY miles
""")
seconds = time.perf_counter() - start

tips.to_pandas().plot(x="miles", y="average_tip", title="Average tip in dollars, by length of ride")
print(f"Answered in {seconds:.2f} seconds")

# %% [markdown]
# Yes: a 15-mile ride earns several times the tip of a 1-mile ride.
#
# ## What did omxcore just do?
#
# Every answer carries `notes` about how it was found. Two lines are worth knowing now.

# %%
for line in tips.notes.splitlines():
    if line.startswith(("columns read", "device")):
        print(line)

# %% [markdown]
# - **columns read:** the table has 19 columns, and this question only needed 3, so omxcore left the other 16 alone. That's one reason it's quick.
# - **device:** which chip did the work. Here it was the CPU, the main chip in every computer. (After it comes omxcore's reason, which you can skip for now.) Lesson 3 is about a second kind of chip, the GPU, made for doing thousands of small sums at once.
#
# ## Now try your file
#
# In Colab, click the folder icon on the left and drop in a file ending in `.csv` or `.parquet`. Put its name in the next box, remove both `#` signs, and run it. `SELECT *` means "every column", so you'll see your first five rows.

# %%
# mine = "my_file.csv"
# omxcore.sql(f"SELECT * FROM '{mine}' LIMIT 5").to_pandas()

# %% [markdown]
# ## What you learned
#
# - SQL asks a question; omxcore reads the file and answers.
# - `GROUP BY` makes piles, `WHERE` picks rows, `JOIN` matches two tables.
# - Five rows or three million, the question looks the same.
#
# **Something wrong or confusing?** [Tell us](https://github.com/abhisheksreesaila/omxcore/issues), with the question you asked and the answer's `notes`.
#
# *Taxi data: [New York City Taxi and Limousine Commission](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), downloaded from the city.*
