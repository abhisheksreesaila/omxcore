# F-232 search

Run 2026-12-22 19:04:57 on NVIDIA L4, 23034 MiB, 580.82.07, 3, 16; engine 99384156 (lib 313958fe92f2).

Machine before: load [1.31, 2.5, 2.55], GPU 0, 0, 23034, 54, 210, 17.82, GPU processes []; quiet: quiet.
Machine after: load [1.52, 3.47, 2.91], GPU 0, 0, 23034, 46, 210, 17.02.

Versions: numpy 2.2.6, pyarrow 26.0.1, torch 2.15.0+cu132, torchcodec 0.17.0+cu130, av 15.1.0, PyNvVideoCodec 3.0.0, nvidia.dali 2.4.0, faiss 1.14.1, lancedb 0.41.0, duckdb 1.5.6, polars 1.34.0, lerobot 0.7.0, torch.cuda 13.2

| pool | case | tool | ms/query median (min-max) | build ms | check |
|---|---|---|---|---|---|
| pool30k | k10_none | engine_gpu | 0.521 (0.514-0.548) | 457.3 | equal |
| pool30k | k10_none | engine_cpu | 6.583 (6.491-6.871) | 193.4 | equal |
| pool30k | k10_none | engine_sql_gpu | 0.708 (0.693-0.850) | - | equal |
| pool30k | k10_none | engine_sql_cpu | 7.377 (7.099-7.630) | - | equal |
| pool30k | k10_none | faiss_gpu | 0.483 (0.474-0.521) | 782.8 | equal |
| pool30k | k10_none | faiss_cpu | 9.941 (9.794-10.242) | 454.5 | equal |
| pool30k | k10_none | torch_gpu | 0.509 (0.498-0.566) | 292.9 | equal |
| pool30k | k10_none | lancedb_flat | 92.755 (89.983-98.283) | 2091.6 | equal |
| pool30k | k10_f10 | engine_gpu | 0.536 (0.530-0.549) | 457.3 | equal |
| pool30k | k10_f10 | engine_cpu | 0.580 (0.568-0.640) | 193.4 | equal |
| pool30k | k10_f10 | engine_sql_gpu | 0.881 (0.855-0.914) | - | equal |
| pool30k | k10_f10 | engine_sql_cpu | 0.923 (0.891-1.477) | - | equal |
| pool30k | k10_f10 | faiss_gpu | 0.074 (0.072-0.086) | 782.8 | equal |
| pool30k | k10_f10 | faiss_cpu | 1.024 (1.015-1.050) | 454.5 | equal |
| pool30k | k10_f10 | torch_gpu | 0.515 (0.506-0.531) | 292.9 | equal |
| pool30k | k10_f10 | lancedb_flat | 95.994 (92.237-100.930) | 2091.6 | equal |
| pool30k | k10_f50 | engine_gpu | 0.537 (0.529-0.545) | 457.3 | equal |
| pool30k | k10_f50 | engine_cpu | 3.584 (3.431-3.968) | 193.4 | equal |
| pool30k | k10_f50 | engine_sql_gpu | 0.932 (0.915-0.982) | - | equal |
| pool30k | k10_f50 | engine_sql_cpu | 4.702 (4.538-4.952) | - | equal |
| pool30k | k10_f50 | faiss_gpu | 0.117 (0.113-0.135) | 782.8 | equal |
| pool30k | k10_f50 | faiss_cpu | 5.761 (5.611-5.995) | 454.5 | equal |
| pool30k | k10_f50 | torch_gpu | 0.513 (0.506-0.616) | 292.9 | equal |
| pool30k | k10_f50 | lancedb_flat | 125.242 (105.478-136.536) | 2091.6 | equal |
| pool30k | k100_none | engine_gpu | 0.520 (0.515-0.534) | 457.3 | equal |
| pool30k | k100_none | engine_cpu | 7.044 (6.538-8.762) | 193.4 | equal |
| pool30k | k100_none | engine_sql_gpu | 0.957 (0.935-1.023) | - | equal |
| pool30k | k100_none | engine_sql_cpu | 7.803 (7.650-8.036) | - | equal |
| pool30k | k100_none | faiss_gpu | 0.509 (0.489-0.535) | 782.8 | equal |
| pool30k | k100_none | faiss_cpu | 9.977 (9.762-10.273) | 454.5 | equal |
| pool30k | k100_none | torch_gpu | 0.512 (0.506-0.528) | 292.9 | equal |
| pool30k | k100_none | lancedb_flat | 93.129 (77.481-96.607) | 2091.6 | equal |
| pool30k | k100_f10 | engine_gpu | 0.537 (0.532-0.550) | 457.3 | equal |
| pool30k | k100_f10 | engine_cpu | 0.722 (0.653-0.964) | 193.4 | equal |
| pool30k | k100_f10 | engine_sql_gpu | 1.121 (1.098-1.193) | - | equal |
| pool30k | k100_f10 | engine_sql_cpu | 1.225 (1.189-1.813) | - | equal |
| pool30k | k100_f10 | faiss_gpu | 0.085 (0.080-0.102) | 782.8 | equal |
| pool30k | k100_f10 | faiss_cpu | 1.052 (1.034-1.172) | 454.5 | equal |
| pool30k | k100_f10 | torch_gpu | 0.519 (0.513-0.541) | 292.9 | equal |
| pool30k | k100_f10 | lancedb_flat | 97.466 (83.390-102.280) | 2091.6 | equal |
| pool30k | k100_f50 | engine_gpu | 0.538 (0.532-0.554) | 457.3 | equal |
| pool30k | k100_f50 | engine_cpu | 4.094 (3.769-5.544) | 193.4 | equal |
| pool30k | k100_f50 | engine_sql_gpu | 1.192 (1.141-1.294) | - | equal |
| pool30k | k100_f50 | engine_sql_cpu | 4.830 (4.552-5.220) | - | equal |
| pool30k | k100_f50 | faiss_gpu | 0.142 (0.132-0.159) | 782.8 | equal |
| pool30k | k100_f50 | faiss_cpu | 5.910 (5.438-6.231) | 454.5 | equal |
| pool30k | k100_f50 | torch_gpu | 0.528 (0.511-0.566) | 292.9 | equal |
| pool30k | k100_f50 | lancedb_flat | 122.332 (100.758-137.738) | 2091.6 | equal |
| pool30k | by_example_k10 | engine_gpu | 0.124 (0.116-0.134) | 457.3 | equal |
| pool30k | by_example_k10 | engine_cpu | 0.278 (0.267-0.308) | 193.4 | equal |
| pool30k | by_example_k10 | faiss_gpu | 0.087 (0.079-0.107) | 782.8 | equal |
| pool30k | by_example_k10 | faiss_cpu | 0.496 (0.481-0.509) | 454.5 | equal |
| pool30k | by_example_k10 | torch_gpu | 0.173 (0.163-0.200) | 292.9 | equal |
| pool30k | by_example_k10 | lancedb_flat | 6.100 (5.667-7.188) | 2091.6 | equal |
| rand1m_64 | k10_none | engine_gpu | 1.479 (1.431-1.593) | 820.8 | equal |
| rand1m_64 | k10_none | engine_cpu | 4.359 (4.243-7.139) | 522.8 | equal |
| rand1m_64 | k10_none | engine_sql_gpu | 1.603 (1.575-1.659) | - | equal |
| rand1m_64 | k10_none | engine_sql_cpu | 7.118 (6.108-7.402) | - | equal |
| rand1m_64 | k10_none | faiss_gpu | 2.898 (2.887-2.928) | 1615.7 | equal |
| rand1m_64 | k10_none | faiss_cpu | 23.759 (22.890-26.159) | 1259.0 | equal |
| rand1m_64 | k10_none | torch_gpu | 1.211 (1.197-1.263) | 350.9 | equal |
| rand1m_64 | k10_none | lancedb_flat | 206.372 (202.208-222.454) | 2205.1 | equal |
| rand1m_64 | k10_none | lancedb_ivf | 5.121 (4.808-6.028) | 5861.7 | approximate: recall@10 0.325 |
| rand1m_64 | k10_f10 | engine_gpu | 2.066 (2.032-2.518) | 820.8 | equal |
| rand1m_64 | k10_f10 | engine_cpu | 1.954 (1.888-2.167) | 522.8 | equal |
| rand1m_64 | k10_f10 | engine_sql_gpu | 3.103 (3.037-3.172) | - | equal |
| rand1m_64 | k10_f10 | engine_sql_cpu | 4.337 (3.497-4.513) | - | equal |
| rand1m_64 | k10_f10 | faiss_gpu | 0.247 (0.244-0.261) | 1615.7 | equal |
| rand1m_64 | k10_f10 | faiss_cpu | 12.588 (12.115-13.638) | 1259.0 | equal |
| rand1m_64 | k10_f10 | torch_gpu | 1.246 (1.231-1.302) | 350.9 | equal |
| rand1m_64 | k10_f10 | lancedb_flat | 219.060 (214.658-234.629) | 2205.1 | equal |
| rand1m_64 | k10_f10 | lancedb_ivf | 28.192 (26.049-30.774) | 5861.7 | approximate: recall@10 0.287 |
| rand1m_64 | k10_f50 | engine_gpu | 2.053 (2.035-2.102) | 820.8 | equal |
| rand1m_64 | k10_f50 | engine_cpu | 4.578 (4.379-6.809) | 522.8 | equal |
| rand1m_64 | k10_f50 | engine_sql_gpu | 4.157 (3.900-4.693) | - | equal |
| rand1m_64 | k10_f50 | engine_sql_cpu | 8.879 (6.361-9.350) | - | equal |
| rand1m_64 | k10_f50 | faiss_gpu | 1.478 (1.470-1.498) | 1615.7 | equal |
| rand1m_64 | k10_f50 | faiss_cpu | 24.532 (23.210-30.445) | 1259.0 | equal |
| rand1m_64 | k10_f50 | torch_gpu | 1.246 (1.236-1.261) | 350.9 | equal |
| rand1m_64 | k10_f50 | lancedb_flat | 258.502 (251.958-272.910) | 2205.1 | equal |
| rand1m_64 | k10_f50 | lancedb_ivf | 39.167 (37.456-43.410) | 5861.7 | approximate: recall@10 0.350 |
| rand1m_64 | k100_none | engine_gpu | 1.556 (1.489-1.593) | 820.8 | equal |
| rand1m_64 | k100_none | engine_cpu | 4.576 (4.427-7.357) | 522.8 | equal |
| rand1m_64 | k100_none | engine_sql_gpu | 1.732 (1.700-1.822) | - | equal |
| rand1m_64 | k100_none | engine_sql_cpu | 7.527 (4.945-7.760) | - | equal |
| rand1m_64 | k100_none | faiss_gpu | 3.091 (3.072-3.155) | 1615.7 | equal |
| rand1m_64 | k100_none | faiss_cpu | 23.994 (23.209-26.298) | 1259.0 | equal |
| rand1m_64 | k100_none | torch_gpu | 1.216 (1.206-1.237) | 350.9 | equal |
| rand1m_64 | k100_none | lancedb_flat | 216.112 (211.945-231.045) | 2205.1 | equal |
| rand1m_64 | k100_none | lancedb_ivf | 5.883 (5.481-6.454) | 5861.7 | approximate: recall@100 0.300 |
| rand1m_64 | k100_f10 | engine_gpu | 2.119 (2.085-2.238) | 820.8 | equal |
| rand1m_64 | k100_f10 | engine_cpu | 2.100 (2.024-2.251) | 522.8 | equal |
| rand1m_64 | k100_f10 | engine_sql_gpu | 3.241 (3.152-3.543) | - | equal |
| rand1m_64 | k100_f10 | engine_sql_cpu | 4.658 (4.213-5.809) | - | equal |
| rand1m_64 | k100_f10 | faiss_gpu | 0.289 (0.281-0.305) | 1615.7 | equal |
| rand1m_64 | k100_f10 | faiss_cpu | 13.386 (12.836-14.236) | 1259.0 | equal |
| rand1m_64 | k100_f10 | torch_gpu | 1.246 (1.231-1.317) | 350.9 | equal |
| rand1m_64 | k100_f10 | lancedb_flat | 219.044 (213.480-234.870) | 2205.1 | equal |
| rand1m_64 | k100_f10 | lancedb_ivf | 29.136 (26.700-31.947) | 5861.7 | approximate: recall@100 0.266 |
| rand1m_64 | k100_f50 | engine_gpu | 2.105 (2.084-2.183) | 820.8 | equal |
| rand1m_64 | k100_f50 | engine_cpu | 4.647 (4.559-6.471) | 522.8 | equal |
| rand1m_64 | k100_f50 | engine_sql_gpu | 4.331 (4.168-4.503) | - | equal |
| rand1m_64 | k100_f50 | engine_sql_cpu | 9.076 (6.570-10.386) | - | equal |
| rand1m_64 | k100_f50 | faiss_gpu | 1.577 (1.564-1.595) | 1615.7 | equal |
| rand1m_64 | k100_f50 | faiss_cpu | 23.906 (23.623-24.624) | 1259.0 | equal |
| rand1m_64 | k100_f50 | torch_gpu | 1.243 (1.235-1.268) | 350.9 | equal |
| rand1m_64 | k100_f50 | lancedb_flat | 259.053 (252.333-272.062) | 2205.1 | equal |
| rand1m_64 | k100_f50 | lancedb_ivf | 40.752 (38.040-44.679) | 5861.7 | approximate: recall@100 0.326 |
| rand1m_64 | by_example_k10 | engine_gpu | 0.166 (0.160-0.187) | 820.8 | equal |
| rand1m_64 | by_example_k10 | engine_cpu | 0.150 (0.147-0.177) | 522.8 | equal |
| rand1m_64 | by_example_k10 | faiss_gpu | 0.091 (0.089-0.126) | 1615.7 | equal |
| rand1m_64 | by_example_k10 | faiss_cpu | 0.171 (0.169-0.191) | 1259.0 | equal |
| rand1m_64 | by_example_k10 | torch_gpu | 0.185 (0.174-0.219) | 350.9 | equal |
| rand1m_64 | by_example_k10 | lancedb_flat | 4.674 (4.396-5.220) | 2205.1 | equal |
| rand1m_768 | k10_none | engine_gpu | 12.751 (12.727-12.914) | 6775.8 | equal |
| rand1m_768 | k10_none | engine_cpu | 48.673 (46.735-71.867) | 5860.2 | equal |
| rand1m_768 | k10_none | engine_sql_gpu | 12.927 (12.882-12.969) | - | equal |
| rand1m_768 | k10_none | engine_sql_cpu | 49.682 (47.749-81.646) | - | equal |
| rand1m_768 | k10_none | faiss_gpu | 14.842 (14.830-14.883) | 14366.7 | equal |
| rand1m_768 | k10_none | faiss_cpu | 326.782 (314.501-331.221) | 14891.8 | equal |
| rand1m_768 | k10_none | torch_gpu | 12.094 (12.070-12.157) | 940.8 | equal |
| rand1m_768 | k10_none | lancedb_flat | 2165.979 (2130.357-2236.031) | 13820.3 | equal |
| rand1m_768 | k10_none | lancedb_ivf | 13.405 (12.870-14.401) | 37614.6 | approximate: recall@10 0.062 |
| rand1m_768 | k10_f10 | engine_gpu | 13.159 (13.113-13.617) | 6775.8 | equal |
| rand1m_768 | k10_f10 | engine_cpu | 7.713 (7.464-8.612) | 5860.2 | equal |
| rand1m_768 | k10_f10 | engine_sql_gpu | 14.546 (14.424-14.686) | - | equal |
| rand1m_768 | k10_f10 | engine_sql_cpu | 12.029 (8.487-12.683) | - | equal |
| rand1m_768 | k10_f10 | faiss_gpu | 1.536 (1.530-1.605) | 14366.7 | equal |
| rand1m_768 | k10_f10 | faiss_cpu | 47.421 (46.959-48.112) | 14891.8 | equal |
| rand1m_768 | k10_f10 | torch_gpu | 12.131 (12.109-12.197) | 940.8 | equal |
| rand1m_768 | k10_f10 | lancedb_flat | 2220.572 (2175.709-2293.759) | 13820.3 | equal |
| rand1m_768 | k10_f10 | lancedb_ivf | 28.896 (26.555-33.749) | 37614.6 | approximate: recall@10 0.038 |
| rand1m_768 | k10_f50 | engine_gpu | 13.143 (13.107-13.248) | 6775.8 | equal |
| rand1m_768 | k10_f50 | engine_cpu | 29.138 (28.518-44.752) | 5860.2 | equal |
| rand1m_768 | k10_f50 | engine_sql_gpu | 15.532 (14.978-16.026) | - | equal |
| rand1m_768 | k10_f50 | engine_sql_cpu | 29.754 (29.272-30.563) | - | equal |
| rand1m_768 | k10_f50 | faiss_gpu | 7.458 (7.438-7.520) | 14366.7 | equal |
| rand1m_768 | k10_f50 | faiss_cpu | 198.145 (191.827-202.112) | 14891.8 | equal |
| rand1m_768 | k10_f50 | torch_gpu | 12.129 (12.106-12.210) | 940.8 | equal |
| rand1m_768 | k10_f50 | lancedb_flat | 2877.373 (2757.858-3039.189) | 13820.3 | equal |
| rand1m_768 | k10_f50 | lancedb_ivf | 43.088 (41.089-46.241) | 37614.6 | approximate: recall@10 0.025 |
| rand1m_768 | k100_none | engine_gpu | 12.823 (12.794-12.900) | 6775.8 | equal |
| rand1m_768 | k100_none | engine_cpu | 51.710 (46.546-83.360) | 5860.2 | equal |
| rand1m_768 | k100_none | engine_sql_gpu | 13.203 (13.153-13.389) | - | equal |
| rand1m_768 | k100_none | engine_sql_cpu | 46.886 (46.241-48.223) | - | equal |
| rand1m_768 | k100_none | faiss_gpu | 15.040 (15.019-15.117) | 14366.7 | equal |
| rand1m_768 | k100_none | faiss_cpu | 331.462 (319.829-339.528) | 14891.8 | equal |
| rand1m_768 | k100_none | torch_gpu | 12.141 (12.085-12.273) | 940.8 | equal |
| rand1m_768 | k100_none | lancedb_flat | 2144.729 (2120.864-2186.311) | 13820.3 | equal |
| rand1m_768 | k100_none | lancedb_ivf | 13.476 (12.979-14.956) | 37614.6 | approximate: recall@100 0.083 |
| rand1m_768 | k100_f10 | engine_gpu | 13.206 (13.177-13.296) | 6775.8 | equal |
| rand1m_768 | k100_f10 | engine_cpu | 7.676 (7.461-11.242) | 5860.2 | equal |
| rand1m_768 | k100_f10 | engine_sql_gpu | 14.822 (14.533-15.229) | - | equal |
| rand1m_768 | k100_f10 | engine_sql_cpu | 11.595 (8.635-12.564) | - | equal |
| rand1m_768 | k100_f10 | faiss_gpu | 1.577 (1.569-1.593) | 14366.7 | equal |
| rand1m_768 | k100_f10 | faiss_cpu | 47.953 (47.494-48.597) | 14891.8 | equal |
| rand1m_768 | k100_f10 | torch_gpu | 12.200 (12.157-12.310) | 940.8 | equal |
| rand1m_768 | k100_f10 | lancedb_flat | 2214.246 (2171.519-2304.748) | 13820.3 | equal |
| rand1m_768 | k100_f10 | lancedb_ivf | 30.555 (26.808-34.454) | 37614.6 | approximate: recall@100 0.070 |
| rand1m_768 | k100_f50 | engine_gpu | 13.195 (13.163-13.248) | 6775.8 | equal |
| rand1m_768 | k100_f50 | engine_cpu | 30.352 (29.369-47.719) | 5860.2 | equal |
| rand1m_768 | k100_f50 | engine_sql_gpu | 15.986 (15.379-16.330) | - | equal |
| rand1m_768 | k100_f50 | engine_sql_cpu | 33.835 (29.613-48.307) | - | equal |
| rand1m_768 | k100_f50 | faiss_gpu | 7.554 (7.538-7.617) | 14366.7 | equal |
| rand1m_768 | k100_f50 | faiss_cpu | 201.778 (196.440-205.779) | 14891.8 | equal |
| rand1m_768 | k100_f50 | torch_gpu | 12.213 (12.166-12.357) | 940.8 | equal |
| rand1m_768 | k100_f50 | lancedb_flat | 2869.593 (2721.548-3025.412) | 13820.3 | equal |
| rand1m_768 | k100_f50 | lancedb_ivf | 44.720 (42.322-50.053) | 37614.6 | approximate: recall@100 0.088 |
| rand1m_768 | by_example_k10 | engine_gpu | 0.198 (0.192-0.207) | 6775.8 | equal |
| rand1m_768 | by_example_k10 | engine_cpu | 1.911 (1.863-1.987) | 5860.2 | equal |
| rand1m_768 | by_example_k10 | faiss_gpu | 0.109 (0.104-0.147) | 14366.7 | equal |
| rand1m_768 | by_example_k10 | faiss_cpu | 3.101 (2.953-3.359) | 14891.8 | equal |
| rand1m_768 | by_example_k10 | torch_gpu | 0.187 (0.179-0.230) | 940.8 | equal |
| rand1m_768 | by_example_k10 | lancedb_flat | 16.555 (15.825-29.167) | 13820.3 | equal |
| rand10m_64 | k10_none | engine_gpu | 13.370 (13.275-13.696) | 6171.8 | equal |
| rand10m_64 | k10_none | engine_cpu | 44.356 (41.587-67.757) | 5182.3 | equal |
| rand10m_64 | k10_none | engine_sql_gpu | 13.400 (12.956-13.720) | - | equal |
| rand10m_64 | k10_none | engine_sql_cpu | 47.256 (43.127-68.648) | - | equal |
| rand10m_64 | k10_none | faiss_gpu | 28.941 (28.909-29.017) | 8288.5 | equal |
| rand10m_64 | k10_none | faiss_cpu | 233.145 (228.613-246.026) | 7743.3 | equal |
| rand10m_64 | k10_none | torch_gpu | 10.556 (10.399-10.728) | 887.5 | equal |
| rand10m_64 | k10_none | lancedb_flat | 2003.608 (1961.207-2079.054) | 7892.9 | equal |
| rand10m_64 | k10_none | lancedb_ivf | 8.415 (7.686-9.283) | 109609.4 | approximate: recall@10 0.213 |
| rand10m_64 | k10_f10 | engine_gpu | 18.746 (18.533-19.020) | 6171.8 | equal |
| rand10m_64 | k10_f10 | engine_cpu | 21.926 (21.537-29.715) | 5182.3 | equal |
| rand10m_64 | k10_f10 | engine_sql_gpu | 23.320 (20.750-23.785) | - | equal |
| rand10m_64 | k10_f10 | engine_sql_cpu | 31.360 (26.720-38.198) | - | equal |
| rand10m_64 | k10_f10 | faiss_gpu | 2.881 (2.869-2.943) | 8288.5 | equal |
| rand10m_64 | k10_f10 | faiss_cpu | 133.663 (131.930-137.247) | 7743.3 | equal |
| rand10m_64 | k10_f10 | torch_gpu | 10.779 (10.620-10.983) | 887.5 | equal |
| rand10m_64 | k10_f10 | lancedb_flat | 2143.749 (2106.120-2208.152) | 7892.9 | equal |
| rand10m_64 | k10_f10 | lancedb_ivf | 256.025 (229.596-278.775) | 109609.4 | approximate: recall@10 0.100 |
| rand10m_64 | k10_f50 | engine_gpu | 18.776 (18.573-19.184) | 6171.8 | equal |
| rand10m_64 | k10_f50 | engine_cpu | 43.568 (43.019-66.350) | 5182.3 | equal |
| rand10m_64 | k10_f50 | engine_sql_gpu | 29.121 (28.235-33.408) | - | equal |
| rand10m_64 | k10_f50 | engine_sql_cpu | 57.331 (56.352-76.010) | - | equal |
| rand10m_64 | k10_f50 | faiss_gpu | 14.563 (14.525-14.661) | 8288.5 | equal |
| rand10m_64 | k10_f50 | faiss_cpu | 235.739 (230.566-241.402) | 7743.3 | equal |
| rand10m_64 | k10_f50 | torch_gpu | 10.800 (10.692-11.049) | 887.5 | equal |
| rand10m_64 | k10_f50 | lancedb_flat | 2551.004 (2504.590-2607.112) | 7892.9 | equal |
| rand10m_64 | k10_f50 | lancedb_ivf | 366.113 (350.699-389.909) | 109609.4 | approximate: recall@10 0.200 |
| rand10m_64 | k100_none | engine_gpu | 13.659 (13.494-13.926) | 6171.8 | equal |
| rand10m_64 | k100_none | engine_cpu | 42.407 (41.853-68.231) | 5182.3 | equal |
| rand10m_64 | k100_none | engine_sql_gpu | 13.709 (13.013-14.041) | - | equal |
| rand10m_64 | k100_none | engine_sql_cpu | 46.275 (43.056-68.082) | - | equal |
| rand10m_64 | k100_none | faiss_gpu | 30.769 (30.698-30.849) | 8288.5 | equal |
| rand10m_64 | k100_none | faiss_cpu | 234.161 (227.417-243.944) | 7743.3 | equal |
| rand10m_64 | k100_none | torch_gpu | 10.571 (10.428-10.771) | 887.5 | equal |
| rand10m_64 | k100_none | lancedb_flat | 2056.393 (2021.505-2112.568) | 7892.9 | equal |
| rand10m_64 | k100_none | lancedb_ivf | 8.601 (8.067-9.283) | 109609.4 | approximate: recall@100 0.237 |
| rand10m_64 | k100_f10 | engine_gpu | 18.925 (18.691-19.415) | 6171.8 | equal |
| rand10m_64 | k100_f10 | engine_cpu | 29.024 (21.935-31.343) | 5182.3 | equal |
| rand10m_64 | k100_f10 | engine_sql_gpu | 24.007 (21.126-24.881) | - | equal |
| rand10m_64 | k100_f10 | engine_sql_cpu | 27.730 (27.233-37.724) | - | equal |
| rand10m_64 | k100_f10 | faiss_gpu | 3.069 (3.052-3.093) | 8288.5 | equal |
| rand10m_64 | k100_f10 | faiss_cpu | 132.399 (131.730-135.494) | 7743.3 | equal |
| rand10m_64 | k100_f10 | torch_gpu | 10.795 (10.649-10.996) | 887.5 | equal |
| rand10m_64 | k100_f10 | lancedb_flat | 2158.479 (2117.681-2209.256) | 7892.9 | equal |
| rand10m_64 | k100_f10 | lancedb_ivf | 251.504 (232.092-264.159) | 109609.4 | approximate: recall@100 0.191 |
| rand10m_64 | k100_f50 | engine_gpu | 18.989 (18.701-19.350) | 6171.8 | equal |
| rand10m_64 | k100_f50 | engine_cpu | 44.028 (43.207-64.414) | 5182.3 | equal |
| rand10m_64 | k100_f50 | engine_sql_gpu | 30.048 (28.325-34.271) | - | equal |
| rand10m_64 | k100_f50 | engine_sql_cpu | 64.838 (56.153-76.173) | - | equal |
| rand10m_64 | k100_f50 | faiss_gpu | 15.469 (15.449-15.531) | 8288.5 | equal |
| rand10m_64 | k100_f50 | faiss_cpu | 237.294 (233.843-244.044) | 7743.3 | equal |
| rand10m_64 | k100_f50 | torch_gpu | 10.801 (10.713-11.028) | 887.5 | equal |
| rand10m_64 | k100_f50 | lancedb_flat | 2568.910 (2510.548-2630.725) | 7892.9 | equal |
| rand10m_64 | k100_f50 | lancedb_ivf | 367.168 (348.275-394.475) | 109609.4 | approximate: recall@100 0.230 |
| rand10m_64 | by_example_k10 | engine_gpu | 0.201 (0.198-0.217) | 6171.8 | equal |
| rand10m_64 | by_example_k10 | engine_cpu | 0.476 (0.438-0.600) | 5182.3 | equal |
| rand10m_64 | by_example_k10 | faiss_gpu | 0.248 (0.243-0.255) | 8288.5 | equal |
| rand10m_64 | by_example_k10 | faiss_cpu | 1.604 (1.586-1.795) | 7743.3 | equal |
| rand10m_64 | by_example_k10 | torch_gpu | 0.261 (0.248-0.296) | 887.5 | equal |
| rand10m_64 | by_example_k10 | lancedb_flat | 18.662 (17.557-20.334) | 7892.9 | equal |

Notes:
- time = per-query latency (batch 1), median (min-max) over repeats x queries; build = load + index + upload, outside the query times
- equal = k distinct ids passing the filter whose exact float64 scores equal the exact top-k within 2e-05
- 10M x 768 (30.7 GB float32) is not run: no exact index of it fits the 3090's 24 GB
- engine_sql_* runs rows only: SQL has no group-mean unit (VEC_GROUP_MAX only); its time includes parse and plan
