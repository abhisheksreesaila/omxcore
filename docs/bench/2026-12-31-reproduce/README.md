# The 22 TPC-H queries at SF10, December 31, 2026

omxcore 1.0.4 against DuckDB 2.0.1, both with their default number of threads, data loaded before the clock starts. Every answer equals DuckDB's. This replaces the December 13 to 16 tables, which came from a Mojo program of our own.

- **NVIDIA L4 on Colab** (12 cores, 53 GB): [`reproduce.py`](https://huggingface.co/datasets/omxlabs/omxcore-benchmarks) as published, four runs: `runs/l4-?.json`. With the tables on the GPU every run wins all 22 queries.
- **Apple M4 laptop** (10 cores, 16 GB): [`one_engine.py`](one_engine.py), seven rounds taken in turn: `runs/m4-duckdb-*.json`, `runs/m4-omxcore-*.json`. omxcore took 1.32 to 1.35 s in every round; DuckDB took 2.5 to 4.5 s, so the medians are of seven rounds and not three. The same timing as `reproduce.py`, but one engine per process, because 16 GB doesn't hold both, and without the six columns no TPC-H query reads (`l_linenumber`, `l_comment`, `o_clerk`, `ps_comment`, `p_retailprice`, `p_comment`).
- **"Tables on the GPU"** means `conn.pin(table)` before the clock, then `device="auto"`: omxcore chooses the chip for each query, and part of ten of the 22 queries runs on the CPU on the L4 (`omx_pinned_device`). Without pinning, `auto` takes about as long as the CPU on the L4 machine (`omx_unpinned_ms`).
- Also in `runs/`: the M4 at SF1 with `reproduce.py` (`m4-sf1-*.json`, about level with DuckDB) and DuckDB 1.5.1 on an L4 machine (`l4-duckdb-1.5.1.json`, 5.9 s). Those three were measured before the release and say `omxcore 1.0.3`: the SF1 runs on 1.0.4's code before its version changed, the DuckDB 1.5.1 one on the published 1.0.3, which was slower (F-315).
- `m4-sf10.json` and `l4-sf10.json` hold the median of the runs, per query: [`collect.py`](collect.py) writes them, the front page's chart reads them, and `scripts/speed_numbers.py` writes the README's and the site's numbers from them.

Loading these tables takes omxcore about 77 seconds on the L4 machine, and DuckDB about 5.
