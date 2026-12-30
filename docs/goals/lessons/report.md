# Report: 14 small lessons for omxcore

**North star:** "at least notebooks, very small, but educational: basic usage, SQL operations, performance (vs pandas, vs Polars, vs DuckDB), auto mode, streaming back to CPU, planner, import from the sources Arrow supports, export", then "10 to 15".

**How far:** 14 lessons, 11 of them new. Each is at most 14 boxes, runs in under two minutes with the omxcore anyone gets from PyPI (1.0.1), and has its outputs saved from Colab.

| You asked for | Lesson |
|---|---|
| Basic usage | 1 Start here · 2 Why is it fast? |
| Import | 4 Bring your data: CSV, TSV, Parquet, pandas, Polars, PyArrow, NumPy, DuckDB, SQLite, JSON, Feather, ORC, a folder, Hugging Face |
| Export | 5 Take your answer with you: Python, pandas, Polars, Arrow, NumPy, PyTorch, Parquet, CSV, DuckDB |
| SQL | 6 Basics · 7 Joins · 8 Windows and steps · 9 Dates, text, money |
| Planner | 10 Read the plan |
| Streaming | 11 Files bigger than your memory · 13 To the GPU and back |
| Auto mode | 12 Let omxcore choose the chip |
| Performance | 14 The big race (and 2) · 3 Meet the GPU |

**See it in 30 seconds:** open any `notebooks/*.ipynb` on this branch; `docs/site/learn.html` is the page that lists them. The Colab links work once the branch is on `main`.

**Checks:** `pixi run bash scripts/check_lessons.sh`: PASS for all 14; every claim in a lesson's text has an assertion. A reviewer of the other model family (Neon) read all 11 as a novice, twice: after the second read 7, 8 and 12 passed; the few points on the other eight were each tested, all were right, and all are fixed. The race was called fair to pandas, Polars and DuckDB. There was no third read.

**The race on Colab's free T4, 9.5 million rides, milliseconds:**

| | pandas | Polars | DuckDB | omxcore CPU | omxcore GPU |
|---|---|---|---|---|---|
| total of one column | 6.4 | 5.7 | 9.9 | 12.9 | **0.7** |
| tips by payment type | 121 | 80 | 61 | 89 | **13** |
| money of every route | 411 | 589 | 172 | 140 | **35** |
| money by borough (a join) | 1006 | 310 | 67 | 119 | **1.7** |
| ten biggest tips | 218 | 39 | **4.0** | 12 | not on the GPU |

The table is on the GPU before the clock starts. On the CPU alone, DuckDB beats omxcore on four of the five.

## Worth a second look
1. **F-305, a bug the lessons found:** a CSV column with a time (`2026-05-01 09:05`) loses the time without a word. In 1.0.0 and 1.0.1. The lessons warn of it; the fix deserves a 1.0.2.
2. **Whole cents in the race** (D-04): it keeps the answers exact and it also helps our GPU. The lesson says so.
3. **Three topics on one page** in lesson 9, windows and `WITH` in lesson 8 (D-07): the reviewer would have split them.

**Next:** F-305, then 1.0.2 with F-306 (`to_polars()` with Polars 2).
