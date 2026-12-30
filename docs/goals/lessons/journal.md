# Journal
- 2026-12-30 · Probed the public 1.0.1 for every topic (`~/.cache/omxcore-lessons/p1..p6.py`). SQL equals DuckDB on 34 of 39 statements tried; not there: STRING_AGG, RIGHT / FULL JOIN, FILTER, ROLLUP (all refused by name).
- 2026-12-30 · Bug: `to_polars()` gives a one-column struct Series with Polars 2.2, not a DataFrame (it offers `__arrow_c_array__`, which Polars now prefers). `pl.DataFrame(result)` is right.
- 2026-12-30 · All 11 written. Colab trial of 4, 5, 11 to 14 with PyPI's 1.0.1: all ran. It refuted a sentence of mine (copying a table for one question "isn't worth it": on Colab's T4 machine it was 10 ms against the CPU's 25).
- 2026-12-30 · Bug F-305 found by lesson 9: a CSV's time stamps are read as dates, the hour is lost silently.
- 2026-12-30 · The GPU join in the race (1.6 ms for 9.5M rides) looked like a cached answer: five different filters take the same 1 ms, with right totals. It is real.
- 2026-12-30 · The checker's one failure was a true fault: lesson 10's `plan()` cut off the "19 of 19" its exercise asks for.
- 2026-12-30 · Review of lessons 4 to 10 (Neon), round 1: about 30 wording points, most taken. Two true faults: lesson 7 left a doubled Ana in the table its exercise uses (34 instead of 17), lesson 9 said only Bo was missing from the `LIKE` answer (Ana was too). Rejected: its exercise for lesson 4 ("all six tools agree" after adding a city) is false for DuckDB, which reads the file; that became the exercise's question.
