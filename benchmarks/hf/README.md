---
license: mit
task_categories:
  - tabular-to-text
tags:
  - sql
  - parquet
  - analytics
  - benchmark
  - gpu
  - mojo
  - omxcore
  - duckdb
pretty_name: omxcore Reproducible SQL & GPU Benchmarks
---

# omxcore Reproducible SQL & GPU Benchmarks

Exact typed Parquet datasets (`DATE`, `DECIMAL(15,2)`, `BIGINT`, `INTEGER`, `VARCHAR`) and a single self-contained reproduction script for verifying **omxcore** answer parity and query latency against **DuckDB** on your own CPU, NVIDIA GPU, or Apple Silicon Mac.

> **Fair-use disclaimer:** These datasets and queries are **TPC-H–derived (unofficial)**, generated via DuckDB's `tpch` extension (`CALL dbgen`), and are **not comparable to audited TPC-H benchmark results**.

## What is in this repository

| Path | Size | Contents |
|---|---|---|
| `tpch-sf1/` | ~311 MiB | 8 typed Parquet tables (SF1, ~6M `lineitem` rows) |
| `tpch-sf10/` | ~3.3 GiB | 8 typed Parquet tables (SF10, ~60M `lineitem` rows) |
| `queries.json` | ~15 KiB | Exact SQL text of all 22 queries (`Q01`–`Q22`) |
| `SHA256SUMS` | ~2 KiB | SHA-256 checksums for every Parquet file |
| `reproduce.py` | ~9 KiB | Single-file runner: verifies 22/22 parity vs DuckDB, times CPU / unpinned AUTO / pinned GPU, writes `results.json` |

## Reproduce in 3 commands

```bash
pip install omxcore duckdb huggingface_hub
curl -fsSLO https://huggingface.co/datasets/omxlabs/omxcore-benchmarks/resolve/main/reproduce.py
python reproduce.py --repo omxlabs/omxcore-benchmarks --scale sf1 --out results.json
```

For SF10 (~3.3 GiB download, ~60M rows):

```bash
python reproduce.py --repo omxlabs/omxcore-benchmarks --scale sf10 --out results_sf10.json
```

Already have local Parquet files? Run offline:

```bash
python reproduce.py --data-dir /path/to/tpch-sf10 --scale sf10 --out results_sf10.json
```

## Methodology & transparency

Every run of `reproduce.py`:
1. **Checks checksums** (`--verify-sha256`) so everyone benchmarks the exact same Parquet bytes and row groups.
2. **Verifies 22/22 answer parity first** against DuckDB on every mode (`CPU`, `Unpinned AUTO`, and `Pinned GPU/AUTO`). Any row-count, NULL, string, date, or numerical mismatch fails loudly with `TOTAL FAILS > 0`.
3. **Separates unpinned vs. GPU-pinned timings** and reports the one-time table load / GPU pin time explicitly alongside per-query latencies and Python+C-ABI round-trip overhead (`SELECT COUNT(*) FROM nation`).
4. **Records full hardware & version metadata** (`OS`, `CPU`, `GPU`, `RAM`, `Python`, `omxcore`, `duckdb`, thread count) in `results.json`.

## Reference runs (SF10, `omxcore 1.0.4`, DuckDB 2.0.1)

Raw runs and the method: <https://github.com/abhisheksreesaila/omxcore/tree/main/docs/bench/2026-12-31-reproduce>. SF10 needs about 32 GB of memory, because both engines hold the tables at once; on a smaller computer use `--scale sf1`, or `one_engine.py` from that folder.

## Found a disagreement?

Please open an issue at **<https://github.com/abhisheksreesaila/omxcore/issues>** and attach your `results.json` (plus any failing query number). Wrong answers are treated as P0 bugs; hardware-specific slowdowns help us tune the engine openly.
