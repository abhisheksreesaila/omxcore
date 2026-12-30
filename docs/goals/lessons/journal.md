# Journal
- 2026-12-30 · Probed the public 1.0.1 for every topic (`~/.cache/omxcore-lessons/p1..p6.py`). SQL equals DuckDB on 34 of 39 statements tried; not there: STRING_AGG, RIGHT / FULL JOIN, FILTER, ROLLUP (all refused by name).
- 2026-12-30 · Bug: `to_polars()` gives a one-column struct Series with Polars 2.2, not a DataFrame (it offers `__arrow_c_array__`, which Polars now prefers). `pl.DataFrame(result)` is right.
