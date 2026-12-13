# omxcore perf-beat-duckdb (f438b29b) vs DuckDB 1.5.1 — TPC-H SF100 In-Memory

- **GPU:** NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB, 12.0
- **CPUs:** 48 | **Method:** preloaded in-memory (RAM for DuckDB & CPU; VRAM for Resident GPU), median of runs.

| Query | DuckDB (ms) | omxcore CPU (ms) | CPU vs Duck | omxcore GPU (ms) | GPU vs Duck |
|---|---:|---:|---:|---:|---:|
| Q1 | 6611.7 | 1422.2 | 4.65x | 2069.3 | 3.20x |
| Q3 | 808.6 | 740.6 | 1.09x | 520.5 | 1.55x |
| Q4 | 880.2 | 386.5 | 2.28x | 653.6 | 1.35x |
| Q5 | 461.5 | 560.8 | 0.82x | 455.1 | 1.01x |
| Q6 | 132.3 | 107.9 | 1.23x | 41.0 | 3.22x |
| Q7 | 761.0 | 235.0 | 3.24x | 205.5 | 3.70x |
| Q8 | 1206.3 | 238.1 | 5.07x | 212.9 | 5.67x |
| Q9 | 12310.0 | 1795.4 | 6.86x | 1110.3 | 11.09x |
| Q10 | 900.8 | 326.4 | 2.76x | 833.5 | 1.08x |
| Q12 | 586.2 | 318.6 | 1.84x | 93.8 | 6.25x |
| Q13 | 2130.5 | 593.8 | 3.59x | 630.4 | 3.38x |
| Q14 | 214.9 | 147.2 | 1.46x | 58.8 | 3.66x |
| Q15 | 222.8 | 135.2 | 1.65x | 255.2 | 0.87x |
| Q17 | 585.7 | 168.0 | 3.49x | 134.3 | 4.36x |
| Q18 | 9748.0 | 324.5 | 30.04x | 263.7 | 36.97x |
| Q19 | 725.9 | 173.7 | 4.18x | 205.0 | 3.54x |
| **SUM** | **38286.6** | **7674.0** | **4.99x** | **7742.9** | **4.94x** |

- **CPU:** 15/16 wins, SUM 4.99x, geo mean 2.90x
- **Resident GPU:** 15/16 wins, SUM 4.94x, geo mean 3.31x
