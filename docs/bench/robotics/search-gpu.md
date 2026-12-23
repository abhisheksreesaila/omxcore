# F-232 search

Run 2026-12-23 18:34:12 on NVIDIA L4, 23034 MiB, 580.82.07, 3, 16; engine 1e1ef625 (lib 8b50ffe74420).

Machine before: load [1.18, 2.34, 2.41], GPU 0, 0, 23034, 38, 210, 16.42, GPU processes []; quiet: quiet.
Machine after: load [1.25, 1.5, 1.86], GPU 0, 0, 23034, 39, 210, 16.51.

Versions: numpy 2.2.6, pyarrow 26.0.1, torch 2.15.0+cu132, torchcodec 0.17.0+cu130, av 15.1.0, PyNvVideoCodec 3.0.0, nvidia.dali 2.4.0, faiss 1.14.1, lancedb 0.41.0, duckdb 1.5.6, polars 1.34.0, lerobot 0.7.0, torch.cuda 13.2

| pool | case | tool | ms/query median (min-max) | build ms | check |
|---|---|---|---|---|---|
| pool30k | k10_none | engine_gpu | 0.530 (0.523-0.606) | 292.7 | equal |
| pool30k | k10_none | engine_cpu | 6.719 (6.520-7.204) | 27.2 | equal |
| pool30k | k10_none | engine_sql_gpu | 0.622 (0.610-0.661) | - | equal |
| pool30k | k10_none | torch_gpu | 0.508 (0.499-0.552) | 515.6 | equal |
| pool30k | k10_none | faiss_gpu | 0.480 (0.473-0.496) | 707.8 | equal |
| pool30k | k10_f10 | engine_gpu | 0.186 (0.182-0.228) | 292.7 | equal |
| pool30k | k10_f10 | engine_cpu | 0.589 (0.556-0.619) | 27.2 | equal |
| pool30k | k10_f10 | engine_sql_gpu | 0.412 (0.391-0.466) | - | equal |
| pool30k | k10_f10 | torch_gpu | 0.514 (0.507-0.582) | 515.6 | equal |
| pool30k | k10_f10 | faiss_gpu | 0.075 (0.071-0.090) | 707.8 | equal |
| pool30k | k10_f50 | engine_gpu | 0.224 (0.217-0.238) | 292.7 | equal |
| pool30k | k10_f50 | engine_cpu | 3.619 (3.520-4.111) | 27.2 | equal |
| pool30k | k10_f50 | engine_sql_gpu | 0.521 (0.505-0.581) | - | equal |
| pool30k | k10_f50 | torch_gpu | 0.513 (0.504-0.534) | 515.6 | equal |
| pool30k | k10_f50 | faiss_gpu | 0.115 (0.112-0.133) | 707.8 | equal |
| pool30k | k100_none | engine_gpu | 0.523 (0.518-0.569) | 292.7 | equal |
| pool30k | k100_none | engine_cpu | 7.287 (7.000-8.145) | 27.2 | equal |
| pool30k | k100_none | engine_sql_gpu | 0.871 (0.849-0.944) | - | equal |
| pool30k | k100_none | torch_gpu | 0.528 (0.507-0.583) | 515.6 | equal |
| pool30k | k100_none | faiss_gpu | 0.507 (0.490-0.545) | 707.8 | equal |
| pool30k | k100_f10 | engine_gpu | 0.187 (0.183-0.206) | 292.7 | equal |
| pool30k | k100_f10 | engine_cpu | 0.700 (0.651-0.765) | 27.2 | equal |
| pool30k | k100_f10 | engine_sql_gpu | 0.666 (0.638-0.739) | - | equal |
| pool30k | k100_f10 | torch_gpu | 0.534 (0.514-0.594) | 515.6 | equal |
| pool30k | k100_f10 | faiss_gpu | 0.089 (0.080-0.103) | 707.8 | equal |
| pool30k | k100_f50 | engine_gpu | 0.232 (0.220-0.374) | 292.7 | equal |
| pool30k | k100_f50 | engine_cpu | 3.928 (3.767-4.701) | 27.2 | equal |
| pool30k | k100_f50 | engine_sql_gpu | 0.770 (0.737-0.826) | - | equal |
| pool30k | k100_f50 | torch_gpu | 0.526 (0.510-0.655) | 515.6 | equal |
| pool30k | k100_f50 | faiss_gpu | 0.141 (0.129-0.163) | 707.8 | equal |
| pool30k | by_example_k10 | engine_gpu | 0.134 (0.129-0.146) | 292.7 | equal |
| pool30k | by_example_k10 | engine_cpu | 0.279 (0.270-0.311) | 27.2 | equal |
| pool30k | by_example_k10 | torch_gpu | 0.171 (0.158-0.197) | 515.6 | equal |
| pool30k | by_example_k10 | faiss_gpu | 0.087 (0.079-0.100) | 707.8 | equal |
| rand1m_64 | k10_none | engine_gpu | 1.214 (1.195-1.239) | 376.2 | equal |
| rand1m_64 | k10_none | engine_cpu | 4.559 (4.278-5.018) | 78.6 | equal |
| rand1m_64 | k10_none | engine_sql_gpu | 1.306 (1.282-1.415) | - | equal |
| rand1m_64 | k10_none | torch_gpu | 1.209 (1.189-1.264) | 281.6 | equal |
| rand1m_64 | k10_none | faiss_gpu | 2.907 (2.891-2.945) | 1533.5 | equal |
| rand1m_64 | k10_f10 | engine_gpu | 0.829 (0.805-1.211) | 376.2 | equal |
| rand1m_64 | k10_f10 | engine_cpu | 1.954 (1.871-2.267) | 78.6 | equal |
| rand1m_64 | k10_f10 | engine_sql_gpu | 0.824 (0.805-0.903) | - | equal |
| rand1m_64 | k10_f10 | torch_gpu | 1.242 (1.221-1.264) | 281.6 | equal |
| rand1m_64 | k10_f10 | faiss_gpu | 0.246 (0.237-0.282) | 1533.5 | equal |
| rand1m_64 | k10_f50 | engine_gpu | 1.196 (1.177-1.236) | 376.2 | equal |
| rand1m_64 | k10_f50 | engine_cpu | 4.509 (4.428-4.866) | 78.6 | equal |
| rand1m_64 | k10_f50 | engine_sql_gpu | 1.190 (1.161-1.243) | - | equal |
| rand1m_64 | k10_f50 | torch_gpu | 1.244 (1.232-1.322) | 281.6 | equal |
| rand1m_64 | k10_f50 | faiss_gpu | 1.485 (1.473-1.546) | 1533.5 | equal |
| rand1m_64 | k100_none | engine_gpu | 1.497 (1.440-1.567) | 376.2 | equal |
| rand1m_64 | k100_none | engine_cpu | 4.597 (4.468-5.619) | 78.6 | equal |
| rand1m_64 | k100_none | engine_sql_gpu | 1.618 (1.583-1.693) | - | equal |
| rand1m_64 | k100_none | torch_gpu | 1.218 (1.203-1.245) | 281.6 | equal |
| rand1m_64 | k100_none | faiss_gpu | 3.097 (3.083-3.141) | 1533.5 | equal |
| rand1m_64 | k100_f10 | engine_gpu | 1.077 (1.049-1.156) | 376.2 | equal |
| rand1m_64 | k100_f10 | engine_cpu | 2.180 (2.006-2.488) | 78.6 | equal |
| rand1m_64 | k100_f10 | engine_sql_gpu | 1.161 (1.125-1.250) | - | equal |
| rand1m_64 | k100_f10 | torch_gpu | 1.247 (1.226-1.335) | 281.6 | equal |
| rand1m_64 | k100_f10 | faiss_gpu | 0.289 (0.280-0.301) | 1533.5 | equal |
| rand1m_64 | k100_f50 | engine_gpu | 1.438 (1.424-1.503) | 376.2 | equal |
| rand1m_64 | k100_f50 | engine_cpu | 4.916 (4.677-6.303) | 78.6 | equal |
| rand1m_64 | k100_f50 | engine_sql_gpu | 1.517 (1.489-1.599) | - | equal |
| rand1m_64 | k100_f50 | torch_gpu | 1.250 (1.233-1.278) | 281.6 | equal |
| rand1m_64 | k100_f50 | faiss_gpu | 1.580 (1.568-1.609) | 1533.5 | equal |
| rand1m_64 | by_example_k10 | engine_gpu | 0.164 (0.160-0.173) | 376.2 | equal |
| rand1m_64 | by_example_k10 | engine_cpu | 0.144 (0.136-0.193) | 78.6 | equal |
| rand1m_64 | by_example_k10 | torch_gpu | 0.184 (0.171-0.222) | 281.6 | equal |
| rand1m_64 | by_example_k10 | faiss_gpu | 0.091 (0.088-0.108) | 1533.5 | equal |
| rand1m_768 | k10_none | engine_gpu | 12.454 (12.429-12.607) | 1297.1 | equal |
| rand1m_768 | k10_none | engine_cpu | 52.060 (46.705-83.450) | 401.4 | equal |
| rand1m_768 | k10_none | engine_sql_gpu | 12.606 (12.535-12.678) | - | equal |
| rand1m_768 | k10_none | torch_gpu | 12.139 (12.102-12.220) | 923.7 | equal |
| rand1m_768 | k10_none | faiss_gpu | 14.871 (14.841-14.970) | 14418.2 | equal |
| rand1m_768 | k10_f10 | engine_gpu | 1.897 (1.879-1.972) | 1297.1 | equal |
| rand1m_768 | k10_f10 | engine_cpu | 7.830 (7.469-11.594) | 401.4 | equal |
| rand1m_768 | k10_f10 | engine_sql_gpu | 1.946 (1.926-2.013) | - | equal |
| rand1m_768 | k10_f10 | torch_gpu | 12.231 (12.195-12.344) | 923.7 | equal |
| rand1m_768 | k10_f10 | faiss_gpu | 1.537 (1.529-1.568) | 14418.2 | equal |
| rand1m_768 | k10_f50 | engine_gpu | 6.786 (6.763-6.929) | 1297.1 | equal |
| rand1m_768 | k10_f50 | engine_cpu | 29.201 (28.228-43.092) | 401.4 | equal |
| rand1m_768 | k10_f50 | engine_sql_gpu | 6.817 (6.792-6.904) | - | equal |
| rand1m_768 | k10_f50 | torch_gpu | 12.178 (12.142-12.270) | 923.7 | equal |
| rand1m_768 | k10_f50 | faiss_gpu | 7.463 (7.448-7.512) | 14418.2 | equal |
| rand1m_768 | k100_none | engine_gpu | 12.723 (12.687-12.818) | 1297.1 | equal |
| rand1m_768 | k100_none | engine_cpu | 48.361 (47.027-71.757) | 401.4 | equal |
| rand1m_768 | k100_none | engine_sql_gpu | 13.094 (13.036-13.185) | - | equal |
| rand1m_768 | k100_none | torch_gpu | 12.127 (12.082-12.303) | 923.7 | equal |
| rand1m_768 | k100_none | faiss_gpu | 15.091 (15.044-15.181) | 14418.2 | equal |
| rand1m_768 | k100_f10 | engine_gpu | 2.141 (2.123-2.229) | 1297.1 | equal |
| rand1m_768 | k100_f10 | engine_cpu | 7.821 (7.507-11.396) | 401.4 | equal |
| rand1m_768 | k100_f10 | engine_sql_gpu | 2.400 (2.377-2.545) | - | equal |
| rand1m_768 | k100_f10 | torch_gpu | 12.132 (12.102-12.181) | 923.7 | equal |
| rand1m_768 | k100_f10 | faiss_gpu | 1.584 (1.572-1.682) | 14418.2 | equal |
| rand1m_768 | k100_f50 | engine_gpu | 7.034 (6.996-7.194) | 1297.1 | equal |
| rand1m_768 | k100_f50 | engine_cpu | 34.773 (28.993-48.536) | 401.4 | equal |
| rand1m_768 | k100_f50 | engine_sql_gpu | 7.299 (7.254-7.413) | - | equal |
| rand1m_768 | k100_f50 | torch_gpu | 12.178 (12.131-12.259) | 923.7 | equal |
| rand1m_768 | k100_f50 | faiss_gpu | 7.570 (7.547-7.619) | 14418.2 | equal |
| rand1m_768 | by_example_k10 | engine_gpu | 0.193 (0.189-0.213) | 1297.1 | equal |
| rand1m_768 | by_example_k10 | engine_cpu | 1.864 (1.671-2.552) | 401.4 | equal |
| rand1m_768 | by_example_k10 | torch_gpu | 0.190 (0.181-0.212) | 923.7 | equal |
| rand1m_768 | by_example_k10 | faiss_gpu | 0.107 (0.098-0.122) | 14418.2 | equal |
| rand10m_64 | k10_none | engine_gpu | 10.067 (10.007-10.422) | 1550.4 | equal |
| rand10m_64 | k10_none | engine_cpu | 46.914 (41.111-70.172) | 717.7 | equal |
| rand10m_64 | k10_none | engine_sql_gpu | 10.249 (10.088-10.513) | - | equal |
| rand10m_64 | k10_none | torch_gpu | 10.583 (10.431-10.802) | 854.8 | equal |
| rand10m_64 | k10_none | faiss_gpu | 29.017 (28.952-29.124) | 8192.0 | equal |
| rand10m_64 | k10_f10 | engine_gpu | 7.160 (7.103-7.542) | 1550.4 | equal |
| rand10m_64 | k10_f10 | engine_cpu | 21.723 (20.688-29.007) | 717.7 | equal |
| rand10m_64 | k10_f10 | engine_sql_gpu | 5.078 (5.040-5.210) | - | equal |
| rand10m_64 | k10_f10 | torch_gpu | 10.800 (10.634-11.112) | 854.8 | equal |
| rand10m_64 | k10_f10 | faiss_gpu | 2.885 (2.874-2.918) | 8192.0 | equal |
| rand10m_64 | k10_f50 | engine_gpu | 9.770 (9.727-9.834) | 1550.4 | equal |
| rand10m_64 | k10_f50 | engine_cpu | 43.051 (42.492-66.031) | 717.7 | equal |
| rand10m_64 | k10_f50 | engine_sql_gpu | 7.875 (7.765-8.132) | - | equal |
| rand10m_64 | k10_f50 | torch_gpu | 10.778 (10.687-11.069) | 854.8 | equal |
| rand10m_64 | k10_f50 | faiss_gpu | 14.582 (14.545-14.672) | 8192.0 | equal |
| rand10m_64 | k100_none | engine_gpu | 10.210 (10.152-10.537) | 1550.4 | equal |
| rand10m_64 | k100_none | engine_cpu | 47.663 (41.792-73.415) | 717.7 | equal |
| rand10m_64 | k100_none | engine_sql_gpu | 10.577 (10.307-10.775) | - | equal |
| rand10m_64 | k100_none | torch_gpu | 10.596 (10.517-10.784) | 854.8 | equal |
| rand10m_64 | k100_none | faiss_gpu | 30.866 (30.790-31.024) | 8192.0 | equal |
| rand10m_64 | k100_f10 | engine_gpu | 7.256 (7.220-8.058) | 1550.4 | equal |
| rand10m_64 | k100_f10 | engine_cpu | 21.315 (20.864-29.170) | 717.7 | equal |
| rand10m_64 | k100_f10 | engine_sql_gpu | 5.449 (5.278-5.612) | - | equal |
| rand10m_64 | k100_f10 | torch_gpu | 10.869 (10.673-11.119) | 854.8 | equal |
| rand10m_64 | k100_f10 | faiss_gpu | 3.093 (3.074-3.136) | 8192.0 | equal |
| rand10m_64 | k100_f50 | engine_gpu | 9.873 (9.835-9.981) | 1550.4 | equal |
| rand10m_64 | k100_f50 | engine_cpu | 43.135 (42.640-58.979) | 717.7 | equal |
| rand10m_64 | k100_f50 | engine_sql_gpu | 8.185 (8.092-8.405) | - | equal |
| rand10m_64 | k100_f50 | torch_gpu | 10.883 (10.760-11.126) | 854.8 | equal |
| rand10m_64 | k100_f50 | faiss_gpu | 15.532 (15.487-15.610) | 8192.0 | equal |
| rand10m_64 | by_example_k10 | engine_gpu | 0.211 (0.208-0.225) | 1550.4 | equal |
| rand10m_64 | by_example_k10 | engine_cpu | 0.574 (0.544-0.621) | 717.7 | equal |
| rand10m_64 | by_example_k10 | torch_gpu | 0.264 (0.246-0.340) | 854.8 | equal |
| rand10m_64 | by_example_k10 | faiss_gpu | 0.254 (0.249-0.279) | 8192.0 | equal |

Notes:
- time = per-query latency (batch 1), median (min-max) over repeats x queries; build = load + index + upload, outside the query times
- equal = k distinct ids passing the filter whose exact float64 scores equal the exact top-k within 2e-05
- 10M x 768 (30.7 GB float32) is not run: no exact index of it fits a 24 GB card
- engine_sql_* runs rows only: SQL has no group-mean unit (VEC_GROUP_MAX only); its time includes parse and plan
