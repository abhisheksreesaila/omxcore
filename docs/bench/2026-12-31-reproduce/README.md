# The 22 TPC-H queries at SF10, December 31, 2026

omxcore 1.0.4 against DuckDB 2.0.1, both with their default number of threads, data loaded before the clock starts. Every answer equals DuckDB's. This replaces the December 13 to 16 tables, which came from a Mojo program of our own.

- **NVIDIA L4 on Colab** (12 cores, 53 GB): [`reproduce.py`](https://huggingface.co/datasets/omxlabs/omxcore-benchmarks) as published, four runs on two machines: `runs/l4-*.json`. On the GPU three of the four runs win all 22 queries; the other loses Q2, 41.9 ms to 36.3.
- **Apple M4 laptop** (10 cores, 16 GB): [`one_engine.py`](one_engine.py), three rounds taken in turn: `runs/m4-*.json`. The same timing as `reproduce.py`, but one engine per process, because 16 GB doesn't hold both, and without the six columns no TPC-H query reads (`l_linenumber`, `l_comment`, `o_clerk`, `ps_comment`, `p_retailprice`, `p_comment`).
- **"Tables on the GPU"** means `conn.pin(table)` before the clock, then `device="auto"`: omxcore chooses the chip for each query, and part of ten of the 22 queries runs on the CPU on the L4 (`omx_pinned_device`). Without pinning, `auto` takes about as long as the CPU on the L4 machine (`omx_unpinned_ms`).
- Also in `runs/`: the M4 at SF1 with `reproduce.py` (`m4-sf1-*.json`, about level with DuckDB) and DuckDB 1.5.1 on an L4 machine (`l4-duckdb-1.5.1.json`, 5.9 s).
- `m4-sf10.json` and `l4-sf10.json` hold the median of the runs, per query: [`collect.py`](collect.py) writes them, the front page's chart reads them, and `scripts/speed_numbers.py` writes the README's and the site's numbers from them.

Loading these tables takes omxcore about 75 seconds on the L4 machine, and DuckDB about 5.
