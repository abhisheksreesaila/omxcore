# Learn omxcore: lessons and Colab notebooks, novice to advanced

Status: approved (owner, 2026-12-29)

## Why (the mission)
- In one sentence: people who can't play with omxcore in one click will never use it.
- Why now: `pip install omxcore` works since 2026-12-27, and the owner wants to show it on YouTube.
- If it's never built: visitors read benchmark tables, can't feel them, and leave.

## Who it's for
- First: someone who knows a little Python and has never thought about query engines or GPUs, arriving from a YouTube video.
- Their trigger: a link under the video. No GPU, no setup, a free Google account.
- Later rungs serve data people (DuckDB, Polars, pandas users), then GPU people.

## What it does
- Core job: take a person from "what is this?" to "I understand why that was fast".
- Order (owner, 2026-12-29): understand first, then be amazed by the speed, later try their own data.
- v1:
  1. **Two engine fixes, released as 1.0.1.** A GPU we can't use (T4) is reported as such and queries run on the CPU with the reason in `notes`. Then one capped attempt (2 days of work at most) at real T4 support.
  2. **Three notebooks**, each 5 to 10 minutes, each with an "Open in Colab" button and one video's worth of story:
     - 1 **Start here** (free, CPU): what a query is, a first query on five rows, then the same on millions of real rows, and reading `notes` to see what happened. Last cell: "now try your file".
     - 2 **Why is it fast?** (free, CPU): columns and cores in plain words, then a live race against pandas, DuckDB and Polars, losses shown.
     - 3 **Meet the GPU** (T4 if support works, else L4): the same query on both chips, when the GPU doesn't help, then growing sizes and a chart, so a bigger GPU shows its worth.
     All three use one prepared public data file with exact decimals and whole numbers, hosted under omxlabs on Hugging Face (publishing it needs the owner's yes).
  3. **A Learn section** at omxlabs.tech/omxcore/learn: the path in order, one page per idea in plain words (what is a query engine, why columns, CPU against GPU, when a GPU loses, exact numbers against floats), and links to the notebooks and the reference.
- Not in v1: GitHub Wiki tab, video production, robot-data notebooks, accounts or progress tracking, Mojo lessons, a separate "your own data" lesson (notebook 1 ends with one cell for it).

## How it should look and feel
- Three words: calm, plain, surprising.
- omxqua's Editorial paper, as the rest of the site. Notebooks: a sentence or two, a cell, what you just saw.
- The screen that matters most: the Learn page, where a novice picks step 1 without thinking.

## How we'll know it worked
- A person with a free Google account runs notebook 1 from the link with no edits and no errors, in under 2 minutes.
- Every notebook runs top to bottom on a real Colab machine of the kind it names, before release and again for each PyPI version.
- Done for v1: three notebooks and the Learn section live, linked from the README, the site's front page and the PyPI page.

## Constraints and risks
- Riskiest assumption: free Colab can show enough speed. Measured 2026-12-29 on a T4 machine (2 cores), wheel 1.0.0: 20M rows with floats, omxcore CPU about 260 ms, DuckDB about 535. 10M rows of whole numbers: DuckDB 90, omxcore 124. So the lead depends on the query.
- Float columns run on the CPU even when the GPU is asked for: GPU lessons use whole numbers or exact decimals, and say why.
- L4 machines need paid Colab units; notebook 3 says so first and shows saved results for people who can't run them.
- Windows isn't supported: say so on the Learn page; Colab still works from Windows.
- Colab changes its Python and drivers without notice: a scripted rerun is part of v1.

## Decisions and trade-offs
- Lessons on our own site, not the GitHub Wiki. Pro: our design, tested code. Con: outsiders edit through pull requests.
- Understanding before speed. Pro: the races mean something. Con: the wow comes at notebook 2.
- Races are run live and losses stay in. Pro: trust. Con: some cells show DuckDB ahead.
- Real T4 support is capped (assumed: 2 days). Pro: free viewers may get GPU speed. Con: it may fail, then notebook 3 needs paid Colab.
- New York taxi trips as the data (assumed; licence checked before use), converted once: the official files store fares as floats, which our GPU path skips.
- Three notebooks, not five or one (Carbon argued for one). Pro: one per video, fewer start-ups. Con: each still installs and downloads for itself.
- Learn pages explain ideas and link to the existing CPU-or-GPU, GPU JIT and Get started pages, never repeat them.

## Open questions
- (none; items marked "assumed" are recommendations)
