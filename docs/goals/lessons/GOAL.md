# Goal: small, educational notebooks for everything omxcore does

Status: ready to push (2026-12-30; report.md) · Mode: autopilot (the owner is asleep) · Branch `lessons-2`, worktree `~/Projects/mxframe.worktrees/lessons-2`

## North star (the owner's words)
"We need at least notebook[s], very small, but educational notebooks. Basic usage, SQL operations, performance (vs pandas, vs Polars, vs DuckDB), auto mode,
streaming back to CPU, planner, import from various sources supported by Arrow, export to different sources via Arrow or NumPy or whatever we have used."
"At least 10 notebooks, 10-15." They should live up to lessons 1 to 3 (plain words, real taxi rides, claims that are measured).

## The set: 14 (3 exist, 11 new)
| No | Name | Teaches | Chip |
|---|---|---|---|
| 1-3 | start here, why is it fast, meet the GPU | exist | CPU, CPU, T4 |
| 4 | bring your data | import: CSV, Parquet, pandas, Polars, PyArrow, NumPy, DuckDB, SQLite, JSON, Feather, ORC, a folder, Hugging Face | CPU |
| 5 | take your answer | export: Python, pandas, Polars, Arrow, NumPy, PyTorch, DuckDB, Parquet, CSV, Feather | CPU |
| 6 | SQL basics | pick, filter, sort, group, HAVING, CASE, NULL | CPU |
| 7 | joining tables | inner, left, semi, anti, ASOF | CPU |
| 8 | windows and steps | CTEs, subqueries, running totals, ranks, moving averages | CPU |
| 9 | dates, text and exact money | date parts, DATE_TRUNC, LIKE, ROUND, DECIMAL against DOUBLE | CPU |
| 10 | read the plan | EXPLAIN, EXPLAIN ANALYZE, notes, join order | CPU |
| 11 | files bigger than memory | scan_parquet, row groups, peak memory measured | CPU |
| 12 | auto mode | how the chip is chosen, and each reason it gives | T4 |
| 13 | to the GPU and back | pin, unpin, what comes back to the CPU, what happens when the GPU is too small | T4 |
| 14 | the big race | pandas, Polars, DuckDB, omxcore on small, medium and large data, files and joins; losses shown | T4 |

## Milestones
- M1 **Checker**: `scripts/check_lessons.sh` prints PASS or FAIL per notebook.
- M2 **CPU lessons 4 to 11** pass it.
- M3 **GPU lessons 12 to 14** pass it.
- M4 **Colab**: all 11 run top to bottom on real Colab machines with the public omxcore from PyPI; their outputs are saved in the notebooks.
- M5 **Learn page** lists all 14 in order, and the README points there.
- M6 **Review**: the judged questions below, answered by a model of the other family from the notebooks alone, are all yes.

## Runnable check (per notebook)
Built from its source; at most 14 cells; at most 90 lines of code; runs in under 2 minutes; every claim in its text has an assertion in `tests/test_notebooks.py`; no errors or warnings in the output.

## Judged questions (per notebook, by a model of the other family, from the notebook alone)
1. Could someone who has done lesson 1 follow every sentence without looking anything up?
2. Is every sentence about the results true of the outputs shown?
3. Does it teach one idea, and is there something to change and try?
4. Is it honest: losses, limits and what isn't supported are named where a reader would meet them?
5. Is there nothing to cut?

## Done means
14 notebooks in `notebooks/`, all green in the check, 11 new ones with outputs saved from Colab, the reviewer's yes on every question, and the Learn page ready.

## Out of bounds
Pushing or deploying, PyPI, posting, spending beyond Colab's free kinds of machine (CPU, T4), changing engine behaviour. A bug found on the way becomes a ticket; a fix of a few lines in the Python front may be made on this branch.

## Assumptions
- "Notebook" had no number at first; the second message says 10 to 15: 14 in all.
- "Streaming back to CPU" means two things, and each gets a lesson: work that goes to the GPU and comes back (13), and files read in pieces on the CPU (11).
- Lessons use what the public 1.0.1 can do today, so they work the moment they are pushed.
- Ends at "ready to push": the owner says yes to `main` and to the site.

## Budget
80 turns.
