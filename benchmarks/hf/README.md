---
license: apache-2.0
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

## Reference run (SF10, Linux x86_64 + RTX 3090, `omxcore 1.0.0`)

- **Parity:** `22/22` queries match DuckDB (`TOTAL FAILS: 0`) across CPU, Unpinned AUTO, and Pinned AUTO
- **Python + C-ABI + `fetchall()` overhead (`SELECT COUNT(*) FROM nation`):** `0.077 ms/call`
- **Pin all 8 SF10 tables to VRAM:** `353.2 ms`
- **22-query sum (`min` of timed runs):**
  - `omxcore` CPU: `4,711.6 ms`
  - `omxcore` Unpinned AUTO: `4,314.1 ms`
  - `omxcore` Pinned AUTO (RTX 3090): `2,166.8 ms` (e.g., Q01 `3.20 ms`, Q06 `1.09 ms`, Q11 `4.68 ms`, Q19 `8.43 ms`)

## Found a disagreement?

Please open an issue at **<https://github.com/abhisheksreesaila/omxcore/issues>** and attach your `results.json` (plus any failing query number). Wrong answers are treated as P0 bugs; hardware-specific slowdowns help us tune the engine openly.
