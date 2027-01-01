# omxcore vs DuckDB: current numbers

> **Quote [2026-12-31-reproduce/](2026-12-31-reproduce/) for the in-memory TPC-H totals, not the tables below.** Those below were measured in December 2026 by a Mojo program of our own against DuckDB 1.5. From Python, versions 1.0.0 to 1.0.3 were slower than they say (F-315), and DuckDB 2.0.1 is about a quarter faster than 1.5.

Only the latest verified measurements are listed here. Older reports are in [archive/](archive/) and the per-milestone files in this folder, and they're history: don't quote them.

**Measured 2026-12-13–16 (Wave 7C `5800812` on Apple M4 10c + Metal 3.2 JIT and Home Linux 24c + RTX 3090 PTX 7.0 JIT; Wave 6.4 `2a13ce8` across Colab G4 SF10/SF100, Colab H100 SF10/SF100, and Colab A100 SF10 — Wave 7C queued in `colab-lab/queue/0000-w7c-sf100`; Wave 6.2 `c42cce2` 1-billion-row RTX 3090 Resident AUTO).** Earlier baseline (2026-11-12 at `2fadfb0`): [2026-11-12-night/summary.md](2026-11-12-night/summary.md).

**Method:**
- **Fresh-process CLI (`scripts/gate_scoreboard.py`):** `mx sql --stream never` against DuckDB 1.5.1, the 22 TPC-H SQL texts and 100 seeded random queries (`scripts/bench_random/`), on typed TPC-H Parquet. Fresh process per `(engine, query, run)`, tables loaded outside the clock, no warm-up, median of 3. Every result checked equal to DuckDB's (0 differences).
- **In-memory, Resident GPU & Resident AUTO:** Single process with all 8 TPC-H tables preloaded outside the clock (RAM for DuckDB & omxcore CPU; compact VRAM via `PlannerOptions.device_tables` for omxcore Resident GPU and Resident AUTO), median of 3 (SF10) or 2 (SF100), 22/22 bit-exact CPU/GPU/AUTO parity (`TOTAL FAILS: 0`).

"Faster" counts queries where omxcore wins; ratios are DuckDB time / omxcore time (above 1x means omxcore is faster).

## Summary scorecard (AUTO-first)

| Machine | Mode | Random SF1 (CLI) | TPC-H SF1 (CLI) | TPC-H SF10 (In-Mem) | TPC-H SF100 (In-Mem, 600M rows) |
|---|---|---:|---:|---:|---:|
| **Colab G4 Blackwell** *(48c + RTX PRO 6000 96 GB)* | **AUTO** | **95 / 100** (2.89×) | **22 / 22** (1.87×) | **22 / 22** (**2.18× gm · 2.04× SUM**) *(W6.4)* | **22 / 22** (**4.58× gm · 9.29× SUM**) *(W6.4)* |
| | CPU | — | — | **21 / 22** (1.66× gm · 1.65× SUM) *(W6.4)* | **21 / 22** (3.34× gm · 7.09× SUM) *(W6.4)* |
| **Colab H100** *(26c + H100 80 GB HBM3)* | **AUTO** | — | — | **21 / 22** (**2.26× gm · 2.00× SUM**) *(W6.4; GPU 22/22 2.33×)* | **20 / 22** (**2.37× gm · 2.15× SUM**) *(W6.4)* |
| | CPU | — | — | **18 / 22** (1.41× gm · 1.39× SUM) *(W6.4)* | **15 / 22** (1.37× gm · 1.33× SUM) *(W6.4)* |
| **Colab A100** *(12c + A100 40 GB)* | **AUTO** | — | — | **22 / 22** (**3.13× gm · 2.60× SUM**) *(W6.4)* | *83 GB RAM: DuckDB spills* |
| | CPU | — | — | **21 / 22** (1.49× gm · 1.44× SUM) *(W6.4)* | — |
| **Home Linux** *(24c + RTX 3090 24 GB)* | **AUTO** | **94 / 100** (2.00×) | 17 / 22 (1.33×) | **22 / 22** (**3.35× gm · 2.42× SUM**, 1,314 ms; GPU **3.55× gm · 2.46× SUM**, 1,294 ms) *(W7C)* | *exceeds 24 GB VRAM* |
| | CPU | **94 / 100** (2.00×) | 18 / 22 (1.33×) | **22 / 22** (1.59× gm · 1.63× SUM, 1,957 ms) *(W7C)* | — |
| **Apple M4 Mac** *(10c + M4 GPU Metal 3.2)* | **GPU / AUTO** | — | — | **22 / 22** (**5.01× gm · 4.88× SUM**, 1,438 ms; AUTO **4.56× gm · 4.46× SUM**, 1,572 ms) *(W7C)* | — |
| | CPU | **90 / 100** (2.01×, Nov 12) | 4 / 22 (0.68×, Nov 12) | **22 / 22** (3.21× gm · 3.48× SUM, 2,013 ms) *(W7C)* | — |

## Linux: 24-core CPU, RTX 3090 (24 GB), DuckDB 1.5.1

### Fresh-process CLI ([SF1](2026-12-13-wave3/sf1-cpu.md), [SF10 TPC-H](2026-12-13-wave3/sf10-tpch-cpu.md), [SF10 random (Nov 12)](2026-11-12-night/sf10-random-cpu.md))

| set | cpu (wins, geo. mean) | SUM (DuckDB vs omxcore) | equal DuckDB |
|---|---|---|---|
| random queries, SF1 | **94 / 100, 2.00x** (PASSES 90% gate) | — | 100 / 100 |
| random queries, SF10 *(2026-11-12)* | **74 / 100, 1.44x** | — | 100 / 100 |
| TPC-H, SF1 | **18 / 22, 1.33x** *(Wave 4 `cpu` & `auto` parity check: both 17/22, 1.33x)* | — | 22 / 22 |
| TPC-H, SF10 | **13 / 22, 1.16x** (16 within 10%) | 2,785 ms vs **2,165 ms (1.29x)** | 22 / 22 |

### In-memory, Resident GPU & Resident AUTO ([SF10 Wave 7C RTX 3090](2026-12-16-wave7c/rtx3090-sf10-inmem.md), [SF10 Wave 3](2026-12-13-wave3/sf10-inmem.md))

| set | cpu (in-memory, W7C) | resident GPU (RTX 3090, W7C PTX 7.0 JIT) | resident AUTO (RTX 3090, W7C PTX 7.0 JIT) | equal DuckDB |
|---|---|---|---|---|
| TPC-H, SF10 (all 22 queries, W7C `5800812`) | **22 / 22, 1.59x gm, 1.63x SUM** (1,957 ms vs 3,182 ms) | **22 / 22, 3.55x gm, 2.46x SUM** (**1,294 ms** vs 3,182 ms) | **22 / 22, 3.35x gm, 2.42x SUM** (**1,314 ms** vs 3,182 ms) | 22 / 22 |

Highlights on RTX 3090 SF10 Resident GPU (Wave 7C `5800812`, **22/22 sweep** vs DuckDB 1.5.1): Q1 **51.16x** (3.0 ms vs 154.6 ms), Q6 **38.90x** (1.2 ms vs 48.6 ms), Q19 **16.35x** (9.7 ms vs 158.3 ms), Q14 **8.48x** (8.5 ms vs 71.6 ms), Q18 **7.40x** (54.8 ms vs 405.7 ms), Q10 **4.34x** (55.2 ms vs 239.4 ms), Q4 **4.09x**, Q12 **3.93x**, Q11 **3.65x**. Compact `DeviceTable` (`UInt8`/`Int32`/`Int64`) fits all 8 SF10 tables in `3.0 GB` VRAM (uploaded in `593 ms`).

### 1-Billion-Row Parquet → Compact GPU AUTO (Wave 6.2, RTX 3090 24 GB)

`DeviceTable(scan_parquet(...))` streams `1,000,000,000` rows (`2.05 GB` ZSTD, 999 row groups) directly into `13.0 GiB` compact VRAM (`UInt8`/`UInt8`/`Int32`/`Int32`/`Int32`, vs `40 GB` Int64) in `8.4 s` without materializing a host table. All 5 queries verified bit-exact vs DuckDB 1.5.1 (median of 3):

| 1-Billion-Row Query | DuckDB 1.5.1 (24c) | omxcore W6.0b CPU stream | **omxcore W6.2 Resident AUTO (RTX 3090)** | **AUTO vs DuckDB** |
|---|---:|---:|---:|---:|
| Global filter + 4 aggs | 819 ms | 3,332 ms | **97.1 ms** | **8.43x** |
| Dense 1,000 groups | 1,040 ms | 4,794 ms | **267.4 ms** | **3.89x** |
| Wide sum (10 groups) | 629 ms | 2,506 ms | **211.4 ms** | **2.98x** |
| 1M-group dense agg + Top-20 | 3,923 ms *(9.3 GB RAM)* | 7,528 ms | **231.5 ms** | **16.95x** |
| 1B × 1M fused join + 150 groups | 1,532 ms | 5,393 ms | **408.1 ms** | **3.75x** |
| **SUM (5 × 1B-row queries)** | **7,943 ms** | **23,553 ms** | **1,215.5 ms** | **6.53x** |

## Colab A100: 12-core Xeon, NVIDIA A100-SXM4 (40 GB), 83 GB RAM, DuckDB 1.5.1

### TPC-H SF10 In-Memory ([Wave 6.4 A100 SF10 report](2026-12-14-wave6/a100-sf10-inmem.md), [Wave 5 report](2026-12-14-wave5/a100-sf10-inmem.md))

Measured at `2a13ce8` (Wave 6.4: W6.3 compact host columns + zero-copy typed join keys + W6.4 adaptive `column_ndv`; 22/22 parity `TOTAL FAILS: 0`; GPU upload `1,591 → 1,059 ms`, **1.50× faster**):

| set | cpu (12-core Xeon) | resident GPU (A100 40 GB) | resident AUTO (A100 40 GB) |
|---|---|---|---|
| TPC-H, SF10 (all 22 queries, W6.4) | **21 / 22, 1.49x gm, 1.44x SUM** (4,007 ms vs 5,767 ms) | **22 / 22, 3.05x gm, 2.55x SUM** (2,263 ms vs 5,767 ms) | **22 / 22, 3.13x gm, 2.60x SUM** (2,222 ms vs 5,767 ms) |
| TPC-H, SF10 (Wave 5 `56e6d0b`) | 20 / 22, 1.40x gm, 1.43x SUM (4,186 ms vs 5,967 ms) | 22 / 22, 2.77x gm, 2.32x SUM (2,574 ms vs 5,967 ms) | 22 / 22, 3.12x gm, 2.57x SUM (2,320 ms vs 5,967 ms) |

Highlights on A100 SF10 Resident AUTO (W6.4, 22/22 sweep, **every query ≥ 1.60×**): Q1 **18.24x** (21.1 ms vs 384.7 ms), Q19 **14.20x**, Q6 **8.77x**, Q12 **6.53x**, Q14 **5.38x**, Q4 **5.22x**, Q10 **4.03x**, Q15 **3.61x**, Q18 **3.24x**, Q5 **2.58x**, Q17 **2.56x**, Q11 **2.48x**, Q21 **2.32x**, Q3 **1.98x**, Q20 **1.81x**, Q9 **1.69x**, Q13 **1.66x**, Q7 **1.64x**, Q22 **1.62x**, Q2 **1.60x**, Q8 **1.60x**, Q16 **1.60x**.

## Colab G4: 48-core Xeon, NVIDIA RTX PRO 6000 Blackwell (96 GB), 176 GB RAM, DuckDB 1.5.1

### Fresh-process CLI ([Wave 5 G4 SF1](2026-12-14-wave5/g4-sf1-cli.md), [Wave 5 G4 SF10](2026-12-14-wave5/g4-sf10-cli.md))

Measured at `56e6d0b` (Wave 5, 0 differences vs DuckDB 1.5.1):

| set | auto (48-core Xeon) | 90% gate | equal DuckDB |
|---|---|---|---|
| random queries, SF1 | **95 / 100, 2.89x** (96/100 within 10%) | **PASS** | 100 / 100 |
| TPC-H, SF1 | **22 / 22, 1.87x** (100% sweep!) | **PASS** | 22 / 22 |
| TPC-H, SF10 | **17 / 22, 1.33x** (19/22 within 10%) | — | 22 / 22 |

### TPC-H SF10 & SF100 In-Memory ([Wave 6.4 G4 SF10](2026-12-14-wave6/g4-sf10-inmem.md), [Wave 6.4 G4 SF100 all 22 queries](2026-12-14-wave6/g4-sf100-inmem.md), [Wave 5 SF100](2026-12-14-wave5/g4-sf100-inmem.md))

Measured at `2a13ce8` (Wave 6.4, 22/22 parity `TOTAL FAILS: 0`; all 8 SF100 tables resident in `30.8 GiB` compact VRAM).

| set | cpu (48-core Xeon) | resident GPU (Blackwell 96 GB) | resident AUTO (Blackwell 96 GB) |
|---|---|---|---|
| TPC-H, SF10 (all 22 queries, W6.4) | **21 / 22, 1.66x gm, 1.65x SUM** (679 ms vs 1,122 ms) | **22 / 22, 2.16x gm, 2.00x SUM** (560 ms vs 1,122 ms) | **22 / 22, 2.18x gm, 2.04x SUM** (550 ms vs 1,122 ms) |
| TPC-H, SF100 (all 22 queries, 600M rows, W6.4) | **21 / 22, 3.34x gm, 7.09x SUM** (7,608 ms vs 53,940 ms) | **22 / 22, 4.51x gm, 9.15x SUM** (5,895 ms vs 53,940 ms) | **22 / 22, 4.58x gm, 9.29x SUM** (5,806 ms vs 53,940 ms) |
| TPC-H, SF100 (Wave 5 `56e6d0b`) | 20 / 22, 3.08x gm, 5.12x SUM (9,229 ms vs 47,228 ms) | 21 / 22, 3.75x gm, 5.92x SUM (7,974 ms vs 47,228 ms) | 21 / 22, 4.53x gm, 7.41x SUM (6,373 ms vs 47,228 ms) |

Highlights on W6.4 SF100 Resident AUTO (**22/22 sweep**, 600M `lineitem` rows): Q18 **56.52x** (243 ms vs 13,750 ms), Q1 **26.93x** (259 ms vs 6,965 ms), Q5 flipped from `0.62x` (691 ms) → **2.47x** (162 ms) thanks to adaptive `column_ndv`.

## Colab H100: 26-core Xeon, NVIDIA H100 (80 GB HBM3), DuckDB 1.5.1

### TPC-H SF10 & SF100 In-Memory ([Wave 6.4 H100 SF10](2026-12-14-wave6/h100-sf10-inmem.md), [Wave 6.4 H100 SF100](2026-12-14-wave6/h100-sf100-inmem.md), [Wave 5 SF10](2026-12-14-wave5/h100-sf10-inmem.md))

Measured at `2a13ce8` (Wave 6.4, 22/22 parity `TOTAL FAILS: 0`):

| set | cpu (26-core Xeon) | resident GPU (H100 80 GB) | resident AUTO (H100 80 GB) |
|---|---|---|---|
| TPC-H, SF10 (all 22 queries, W6.4) | **18 / 22, 1.41x gm, 1.39x SUM** (1,545 ms vs 2,154 ms) | **22 / 22, 2.33x gm, 2.11x SUM** (1,021 ms vs 2,154 ms) | **21 / 22, 2.26x gm, 2.00x SUM** (1,076 ms vs 2,154 ms) |
| TPC-H, SF100 (all 22 queries, 600M rows, W6.4) | **15 / 22, 1.37x gm, 1.33x SUM** (18,860 ms vs 25,170 ms) | **20 / 22, 2.42x gm, 2.15x SUM** (11,711 ms vs 25,170 ms) | **20 / 22, 2.37x gm, 2.15x SUM** (11,688 ms vs 25,170 ms) |

Pre-Wave 4 SF100 diagnostic run at `24290f2` ([H100 SF100 pre-Wave 4 report](2026-12-13-wave3/sf100-inmem-h100-pre-wave4.md)): CPU **11 / 16, 1.29x gm, 1.18x SUM** (`15,998 ms` vs `18,934 ms`). Uncompacted `lineitem` (`71.5 GiB` as 16×`Int64`) missed H100's 90% VRAM budget (`70.6 GiB`) by `< 1 GiB` — directly driving Wave 4's compact `UInt8`/`Int32` residency (`30.8 GiB` for all 8 SF100 tables).

## M4 Mac: 10-core CPU, Apple M4 GPU (Metal 3.2), DuckDB 1.5.6

### Wave 7C Full 22-Query TPC-H SF10 Sweep (`5800812`, measured 2026-12-16 on Apple M4 16 GB, [full report](2026-12-16-wave7c/m4-sf10-inmem.md))

Extends the Wave 7A/7B runtime GPU JIT across **1..4-stage fused joins**, **dense group-by up to 4,096 groups**, **coherent Metal 3.2 hashed group-by** (`memory_order_seq_cst` device fences + wait-free 96-bit signed `ISUM` + sign-flipped 64-bit `MIN`/`MAX` + direct unified-memory host compaction), and dictionary `LIKE`/`IN` (`OP_I2F` + `OP_IN_SET`). All 8 SF10 tables pin zero-copy in **`45.8 ms`** (0 extra RAM copied); **22/22 bit-exact parity (`TOTAL FAILS: 0`)**:

| set (60M rows, SF10) | omxcore CPU (M4 10c) | **omxcore Resident GPU (M4 Metal 3.2 JIT)** | **omxcore Resident AUTO (M4)** | equal DuckDB |
|---|---|---|---|---|
| TPC-H, SF10 (all 22 queries, W7C `5800812`) | **22 / 22, 3.21x gm, 3.48x SUM** (2,013 ms vs 7,010 ms) | **22 / 22, 5.01x gm, 4.88x SUM** (**1,438 ms** vs 7,010 ms) | **22 / 22, 4.56x gm, 4.46x SUM** (**1,572 ms** vs 7,010 ms) | 22 / 22 |

Highlights on Apple M4 Metal 3.2 JIT (22/22 sweep vs DuckDB 1.5.6): Q1 **45.76x** (19.1 ms vs 872.7 ms), Q19 **44.74x** (12.6 ms vs 564.2 ms), Q14 **27.65x** (8.8 ms vs 242.6 ms), Q6 **16.92x** (7.0 ms vs 118.2 ms), Q20 **6.95x**, Q15 **5.62x**, Q4 **5.26x**, Q9 **5.23x** (234.8 ms vs 1,229.0 ms), Q12 **5.12x**, Q8 **5.00x**, Q7 **4.67x**, Q5 **4.44x**, Q18 **4.35x**.

### Wave 7A Native Metal JIT + Zero-Copy Unified Memory (`5d88458`, measured 2026-12-15 on Apple M4 16 GB)

Direct 1-pass `Program → MSL` JIT (`c/omx_metal_jit.m` + `mojo/omxcore/metal_jit.mojo`) with persistent zero-copy `MTLBuffer` pinning (`DeviceTable(lineitem 60M rows)` pins in **2.38 ms**, 0 extra RAM), backward-dataflow conjunctive `OP_AND` short-circuiting, static SSA accumulators (`G ≤ 8`), and atomic-free dense mode (`G = 9..4096`). Measured end-to-end through `sql()` on 60M-row TPC-H SF10 (`exact = True`):

| Query (60M rows, SF10) | DuckDB (M4) | omxcore CPU (M4) | Old M4 GPU *(Nov 12; crashes macOS 26)* | **Wave 7A M4 Metal JIT** | **vs Old GPU** | **vs CPU** | **vs DuckDB** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Q6** | 125.8 ms | 95.4 ms | 3,242.5 ms | **6.92 ms** *(first: 39.5 ms)* | **468×** | **13.8×** | **18.2×** |
| **Q1** | 329.6 ms | 172.0 ms | 5,229.5 ms | **17.52 ms** *(first: 30.2 ms)* | **298×** | **9.8×** | **18.8×** |

### Wave 7B Direct NVIDIA PTX 7.0 (`sm_80`) JIT (`5d88458`, measured 2026-12-15 on RTX 3090)

Pure-Mojo 1-pass `Program → PTX 7.0` JIT over `libcuda.so.1` (`mojo/omxcore/cuda_jit.mojo`, zero NVRTC/C shim) with rolled `RPT = 8` grid-stride loop, runtime constants buffer, hardware `mul.hi.s64` overflow checks, and predicated warp-shuffle reductions. Measured end-to-end through `sql()` on 60M-row TPC-H SF10 (`exact = True`):

| Query (60M rows, SF10) | omxcore CPU (24c) | Old GPU Interpreter (RTX 3090) | **Wave 7B PTX JIT (RTX 3090)** | **vs Old GPU** | **vs 24c CPU** |
|---|---:|---:|---:|---:|---:|
| **Q6** | 25.70 ms | 13.86 ms | **1.18 ms** *(cold: 31.9 ms)* | **11.7×** | **21.8×** |
| **Q1** | 98.79 ms | 43.50 ms | **2.68 ms** *(cold: 338.6 ms)* | **16.2×** | **36.9×** |

### Earlier M4 Mac Baseline *(2026-11-12, pre-Waves 1–7)* ([SF1](2026-11-12-m4-night/sf1-all.md), [SF10 TPC-H](2026-11-12-m4-night/sf10-tpch.md), [SF10 random](2026-11-12-m4-night/sf10-random-cpu.md))

| set | cpu | auto | gpu (forced) |
|---|---|---|---|
| random queries, SF1 | **90 / 100, 2.01x** | 89 / 100, 2.01x | 47 / 100, 0.60x |
| random queries, SF10 | **87 / 100, 1.87x** | | |
| TPC-H, SF1 | 4 / 22, 0.68x | 4 / 22, 0.68x | 1 / 22, 0.22x |
| TPC-H, SF10 | 10 / 22, 0.83x | 11 / 22, 0.86x | 4 / 22, 0.44x |

## What Waves 4 & 5 fixed (and where DuckDB still leads)

- **Wave 4 (`61b4403`, verified on G4 & A100):**
  1. Compact `UInt8`/`Int32` GPU residency cut SF100 VRAM from `~87 GiB` → `30.8 GiB` (all 8 tables fit on H100 80 GB and Blackwell 96 GB, with 2.5–3.5× less HBM bandwidth).
  2. Lock-free Mode 0 GPU 128-bit wide sums (`SMALL=96`, `NWARPS*ns` SMEM) + SIMD `>> 32` shift/mask in `OP_IDIV`/`OP_IMOD` + upfront wide-sum prediction drove SF100 Q1 to **256 ms (26.7× vs DuckDB)** and SF100 AUTO to **16/16 wins, 12.36× SUM**.
  3. Dynamic VRAM-aware GPU hashed group-by cap up to 32M slots eliminated SF100 Q4/Q10/Q13 4M-slot retries.
- **Wave 5 (`56e6d0b`, reviewed & verified locally, queued on Colab G4/A100/H100):**
  1. `MODE_BITS` semi-join hash sizing (`sqlexec.mojo`) eliminated 2–3× GPU overflow passes on Q11 (`29.8 → 10.8 ms`) and Q20 (`90.2 → 56.3 ms`).
  2. Parallel direct TEXT compaction (`exec.mojo`) + sparse `run_topk_rows` `text_ranks` (`rows.mojo`) cut Q2 (`24.0 → 15.7 ms`) while keeping 100% compact output dictionaries (zero leaked filtered-out values).
  3. Atomic `SharedTable` `ndv_cache` + parallel join-edge `column_ndv` (`table.mojo`, `joincore.mojo`, `sqlexec.mojo`) cut cold-start SF1 CLI join-NDV planning **5–6×** (Q3 `2.42 → 0.39 ms`, Q5 `3.66 → 0.58 ms`, Q8 `5.03 → 0.93 ms`).
- **Where DuckDB still leads:** fresh-process CLI cold scans on narrow uncompressed columns (Q6, Q12) where DuckDB's compressed column formats read fewer bytes from disk than uncompressed `Int64`. On preloaded in-memory TPC-H SF10, Wave 7C wins **22 / 22** on both Apple M4 (`4.88×` SUM) and RTX 3090 (`2.46×` SUM).

Footprint: the `mx` binary 6.2 MB, kernels 3.5 MB and the Mojo runtime 3.3 MB, about 13 MB in all, against DuckDB's 60 MB library.
