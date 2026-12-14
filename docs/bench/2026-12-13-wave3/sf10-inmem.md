# TPC-H SF10 In-Memory (Resident GPU & CPU) vs DuckDB 1.5.1: 2026-12-13

**Hardware:** Linux, 24-core CPU, NVIDIA RTX 3090 (24 GB). **Commit:** `perf-beat-duckdb` Wave 3 (`b8a27e0` / reviewed `e2f5c0b`).
**Method:** Single-process in-memory execution with all 8 typed TPC-H SF10 tables preloaded outside the clock (RAM for DuckDB and omxcore CPU; VRAM via `PlannerOptions.device_tables` for omxcore Resident GPU), median of 3 runs, 22/22 bit-exact CPU/GPU parity and 22/22 exact DuckDB parity.

| Query | DuckDB (ms) | omxcore CPU (ms) | CPU vs Duck | omxcore Resident GPU (ms) | GPU vs Duck |
|---|---:|---:|---:|---:|---:|
| Q1 | 148.4 | 117.5 | 1.26x | 27.0 | 5.49x |
| Q2 | 31.1 | 24.2 | 1.28x | 22.1 | 1.41x |
| Q3 | 89.9 | 105.8 | 0.85x | 85.2 | 1.06x |
| Q4 | 99.5 | 62.7 | 1.59x | 43.4 | 2.29x |
| Q5 | 73.9 | 76.3 | 0.97x | 44.8 | 1.65x |
| Q6 | 43.4 | 49.3 | 0.88x | 7.6 | 5.73x |
| Q7 | 93.8 | 90.1 | 1.04x | 78.9 | 1.19x |
| Q8 | 67.7 | 63.4 | 1.07x | 51.8 | 1.31x |
| Q9 | 449.0 | 357.5 | 1.26x | 308.7 | 1.45x |
| Q10 | 218.9 | 113.0 | 1.94x | 66.7 | 3.28x |
| Q11 | 16.7 | 23.5 | 0.71x | 12.5 | 1.33x |
| Q12 | 79.2 | 97.0 | 0.82x | 22.6 | 3.50x |
| Q13 | 268.1 | 205.9 | 1.30x | 160.3 | 1.67x |
| Q14 | 66.4 | 48.0 | 1.38x | 15.5 | 4.29x |
| Q15 | 53.0 | 53.7 | 0.99x | 26.8 | 1.98x |
| Q16 | 86.3 | 76.2 | 1.13x | 73.1 | 1.18x |
| Q17 | 62.4 | 46.2 | 1.35x | 26.0 | 2.40x |
| Q18 | 348.1 | 95.0 | 3.66x | 70.0 | 4.97x |
| Q19 | 147.6 | 71.7 | 2.06x | 31.4 | 4.70x |
| Q20 | 63.7 | 74.7 | 0.85x | 54.5 | 1.17x |
| Q21 | 329.2 | 245.4 | 1.34x | 211.1 | 1.56x |
| Q22 | 46.0 | 44.3 | 1.04x | 44.1 | 1.04x |
| **SUM** | **2882.3** | **2141.2** | **1.35x** | **1484.2** | **1.94x** |

- **CPU (in-memory):** **15 / 22** faster than DuckDB, SUM **1.35x**, geometric mean **1.21x**
- **Resident GPU (RTX 3090):** **22 / 22** faster than DuckDB, SUM **1.94x**, geometric mean **2.09x**
