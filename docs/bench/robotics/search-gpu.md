# F-232 search

Run 2026-12-22 23:01:15 on NVIDIA L4, 23034 MiB, 580.82.07, 3, 16; engine 22f8b6ee (lib 3778d1a11499).

Machine before: load [1.57, 3.89, 2.75], GPU 0, 0, 23034, 34, 210, 13.06, GPU processes []; quiet: quiet.
Machine after: load [1.35, 3.54, 2.68], GPU 4, 0, 23034, 38, 2040, 31.37.

Versions: numpy 2.2.6, pyarrow 26.0.1, torch 2.15.0+cu132, torchcodec 0.17.0+cu130, av 15.1.0, PyNvVideoCodec 3.0.0, nvidia.dali 2.4.0, faiss 1.14.1, lancedb 0.41.0, duckdb 1.5.6, polars 1.34.0, lerobot 0.7.0, torch.cuda 13.2

| pool | case | tool | ms/query median (min-max) | build ms | check |
|---|---|---|---|---|---|
| pool30k | k10_none | engine_gpu | 0.522 (0.515-0.792) | 325.0 | equal |
| pool30k | k10_none | engine_cpu | 6.858 (6.668-8.134) | 27.4 | equal |
| pool30k | k10_none | engine_sql_gpu | 0.708 (0.684-0.754) | - | equal |
| pool30k | k10_none | torch_gpu | 0.507 (0.500-0.537) | 463.8 | equal |
| pool30k | k10_none | faiss_gpu | 0.482 (0.473-0.498) | 705.5 | equal |
| pool30k | k10_f10 | engine_gpu | 0.186 (0.183-0.241) | 325.0 | equal |
| pool30k | k10_f10 | engine_cpu | 0.621 (0.595-0.647) | 27.4 | equal |
| pool30k | k10_f10 | engine_sql_gpu | 0.523 (0.500-0.583) | - | equal |
| pool30k | k10_f10 | torch_gpu | 0.514 (0.505-0.530) | 463.8 | equal |
| pool30k | k10_f10 | faiss_gpu | 0.075 (0.071-0.092) | 705.5 | equal |
| pool30k | k10_f50 | engine_gpu | 0.220 (0.216-0.231) | 325.0 | equal |
| pool30k | k10_f50 | engine_cpu | 3.775 (3.708-4.026) | 27.4 | equal |
| pool30k | k10_f50 | engine_sql_gpu | 0.632 (0.606-0.762) | - | equal |
| pool30k | k10_f50 | torch_gpu | 0.513 (0.504-0.535) | 463.8 | equal |
| pool30k | k10_f50 | faiss_gpu | 0.115 (0.112-0.135) | 705.5 | equal |
| pool30k | k100_none | engine_gpu | 0.523 (0.518-0.573) | 325.0 | equal |
| pool30k | k100_none | engine_cpu | 6.955 (6.786-7.539) | 27.4 | equal |
| pool30k | k100_none | engine_sql_gpu | 0.964 (0.930-1.065) | - | equal |
| pool30k | k100_none | torch_gpu | 0.510 (0.503-0.524) | 463.8 | equal |
| pool30k | k100_none | faiss_gpu | 0.507 (0.487-0.538) | 705.5 | equal |
| pool30k | k100_f10 | engine_gpu | 0.187 (0.184-0.234) | 325.0 | equal |
| pool30k | k100_f10 | engine_cpu | 0.691 (0.644-1.027) | 27.4 | equal |
| pool30k | k100_f10 | engine_sql_gpu | 0.784 (0.758-0.887) | - | equal |
| pool30k | k100_f10 | torch_gpu | 0.516 (0.506-0.536) | 463.8 | equal |
| pool30k | k100_f10 | faiss_gpu | 0.088 (0.080-0.102) | 705.5 | equal |
| pool30k | k100_f50 | engine_gpu | 0.223 (0.218-0.263) | 325.0 | equal |
| pool30k | k100_f50 | engine_cpu | 4.028 (3.850-4.221) | 27.4 | equal |
| pool30k | k100_f50 | engine_sql_gpu | 0.869 (0.844-0.941) | - | equal |
| pool30k | k100_f50 | torch_gpu | 0.517 (0.507-0.542) | 463.8 | equal |
| pool30k | k100_f50 | faiss_gpu | 0.154 (0.137-0.258) | 705.5 | equal |
| pool30k | by_example_k10 | engine_gpu | 0.124 (0.122-0.139) | 325.0 | equal |
| pool30k | by_example_k10 | engine_cpu | 0.283 (0.278-0.304) | 27.4 | equal |
| pool30k | by_example_k10 | torch_gpu | 0.163 (0.157-0.209) | 463.8 | equal |
| pool30k | by_example_k10 | faiss_gpu | 0.093 (0.090-0.114) | 705.5 | equal |
| rand1m_64 | k10_none | engine_gpu | 1.212 (1.195-1.228) | 369.7 | equal |
| rand1m_64 | k10_none | engine_cpu | 4.396 (4.256-6.875) | 78.2 | equal |
| rand1m_64 | k10_none | engine_sql_gpu | 1.387 (1.362-1.427) | - | equal |
| rand1m_64 | k10_none | torch_gpu | 1.204 (1.191-1.242) | 340.4 | equal |
| rand1m_64 | k10_none | faiss_gpu | 2.905 (2.890-2.978) | 1540.4 | equal |
| rand1m_64 | k10_f10 | engine_gpu | 0.838 (0.819-0.895) | 369.7 | equal |
| rand1m_64 | k10_f10 | engine_cpu | 2.163 (2.061-2.929) | 78.2 | equal |
| rand1m_64 | k10_f10 | engine_sql_gpu | 2.044 (1.879-2.401) | - | equal |
| rand1m_64 | k10_f10 | torch_gpu | 1.238 (1.222-1.265) | 340.4 | equal |
| rand1m_64 | k10_f10 | faiss_gpu | 0.247 (0.237-0.334) | 1540.4 | equal |
| rand1m_64 | k10_f50 | engine_gpu | 1.196 (1.175-1.237) | 369.7 | equal |
| rand1m_64 | k10_f50 | engine_cpu | 4.672 (4.556-6.811) | 78.2 | equal |
| rand1m_64 | k10_f50 | engine_sql_gpu | 3.778 (3.640-4.070) | - | equal |
| rand1m_64 | k10_f50 | torch_gpu | 1.239 (1.224-1.271) | 340.4 | equal |
| rand1m_64 | k10_f50 | faiss_gpu | 1.483 (1.473-1.517) | 1540.4 | equal |
| rand1m_64 | k100_none | engine_gpu | 1.461 (1.442-1.501) | 369.7 | equal |
| rand1m_64 | k100_none | engine_cpu | 4.570 (4.462-5.032) | 78.2 | equal |
| rand1m_64 | k100_none | engine_sql_gpu | 1.694 (1.666-1.761) | - | equal |
| rand1m_64 | k100_none | torch_gpu | 1.217 (1.199-1.275) | 340.4 | equal |
| rand1m_64 | k100_none | faiss_gpu | 3.093 (3.078-3.160) | 1540.4 | equal |
| rand1m_64 | k100_f10 | engine_gpu | 1.078 (1.054-1.166) | 369.7 | equal |
| rand1m_64 | k100_f10 | engine_cpu | 2.259 (2.111-3.532) | 78.2 | equal |
| rand1m_64 | k100_f10 | engine_sql_gpu | 2.416 (2.169-2.718) | - | equal |
| rand1m_64 | k100_f10 | torch_gpu | 1.245 (1.228-1.365) | 340.4 | equal |
| rand1m_64 | k100_f10 | faiss_gpu | 0.287 (0.276-0.298) | 1540.4 | equal |
| rand1m_64 | k100_f50 | engine_gpu | 1.437 (1.417-1.488) | 369.7 | equal |
| rand1m_64 | k100_f50 | engine_cpu | 4.685 (4.606-4.851) | 78.2 | equal |
| rand1m_64 | k100_f50 | engine_sql_gpu | 3.939 (3.458-4.136) | - | equal |
| rand1m_64 | k100_f50 | torch_gpu | 1.241 (1.226-1.299) | 340.4 | equal |
| rand1m_64 | k100_f50 | faiss_gpu | 1.579 (1.566-1.611) | 1540.4 | equal |
| rand1m_64 | by_example_k10 | engine_gpu | 0.166 (0.164-0.181) | 369.7 | equal |
| rand1m_64 | by_example_k10 | engine_cpu | 0.139 (0.137-0.177) | 78.2 | equal |
| rand1m_64 | by_example_k10 | torch_gpu | 0.179 (0.167-0.213) | 340.4 | equal |
| rand1m_64 | by_example_k10 | faiss_gpu | 0.090 (0.086-0.103) | 1540.4 | equal |
| rand1m_768 | k10_none | engine_gpu | 12.449 (12.434-12.552) | 1320.3 | equal |
| rand1m_768 | k10_none | engine_cpu | 49.330 (46.296-79.469) | 493.0 | equal |
| rand1m_768 | k10_none | engine_sql_gpu | 12.649 (12.609-12.778) | - | equal |
| rand1m_768 | k10_none | torch_gpu | 12.135 (12.081-12.231) | 925.2 | equal |
| rand1m_768 | k10_none | faiss_gpu | 14.873 (14.833-14.946) | 14365.4 | equal |
| rand1m_768 | k10_f10 | engine_gpu | 1.908 (1.887-2.296) | 1320.3 | equal |
| rand1m_768 | k10_f10 | engine_cpu | 7.753 (7.586-11.476) | 493.0 | equal |
| rand1m_768 | k10_f10 | engine_sql_gpu | 3.315 (3.182-3.563) | - | equal |
| rand1m_768 | k10_f10 | torch_gpu | 12.138 (12.109-12.211) | 925.2 | equal |
| rand1m_768 | k10_f10 | faiss_gpu | 1.536 (1.527-1.589) | 14365.4 | equal |
| rand1m_768 | k10_f50 | engine_gpu | 6.777 (6.747-6.871) | 1320.3 | equal |
| rand1m_768 | k10_f50 | engine_cpu | 29.307 (28.354-45.858) | 493.0 | equal |
| rand1m_768 | k10_f50 | engine_sql_gpu | 9.218 (9.043-9.443) | - | equal |
| rand1m_768 | k10_f50 | torch_gpu | 12.150 (12.111-12.195) | 925.2 | equal |
| rand1m_768 | k10_f50 | faiss_gpu | 7.454 (7.437-7.540) | 14365.4 | equal |
| rand1m_768 | k100_none | engine_gpu | 12.714 (12.674-12.792) | 1320.3 | equal |
| rand1m_768 | k100_none | engine_cpu | 47.258 (46.820-59.565) | 493.0 | equal |
| rand1m_768 | k100_none | engine_sql_gpu | 13.179 (13.115-13.257) | - | equal |
| rand1m_768 | k100_none | torch_gpu | 12.114 (12.091-12.203) | 925.2 | equal |
| rand1m_768 | k100_none | faiss_gpu | 15.050 (15.025-15.115) | 14365.4 | equal |
| rand1m_768 | k100_f10 | engine_gpu | 2.143 (2.117-2.198) | 1320.3 | equal |
| rand1m_768 | k100_f10 | engine_cpu | 7.737 (7.636-8.139) | 493.0 | equal |
| rand1m_768 | k100_f10 | engine_sql_gpu | 3.608 (3.415-4.047) | - | equal |
| rand1m_768 | k100_f10 | torch_gpu | 12.130 (12.106-12.189) | 925.2 | equal |
| rand1m_768 | k100_f10 | faiss_gpu | 1.578 (1.567-1.610) | 14365.4 | equal |
| rand1m_768 | k100_f50 | engine_gpu | 7.018 (6.997-7.074) | 1320.3 | equal |
| rand1m_768 | k100_f50 | engine_cpu | 43.593 (28.532-46.413) | 493.0 | equal |
| rand1m_768 | k100_f50 | engine_sql_gpu | 9.752 (9.617-10.284) | - | equal |
| rand1m_768 | k100_f50 | torch_gpu | 12.140 (12.103-12.173) | 925.2 | equal |
| rand1m_768 | k100_f50 | faiss_gpu | 7.570 (7.541-7.631) | 14365.4 | equal |
| rand1m_768 | by_example_k10 | engine_gpu | 0.190 (0.186-0.221) | 1320.3 | equal |
| rand1m_768 | by_example_k10 | engine_cpu | 1.568 (1.512-1.707) | 493.0 | equal |
| rand1m_768 | by_example_k10 | torch_gpu | 0.187 (0.180-0.219) | 925.2 | equal |
| rand1m_768 | by_example_k10 | faiss_gpu | 0.107 (0.098-0.118) | 14365.4 | equal |
| rand10m_64 | k10_none | engine_gpu | 10.052 (10.012-10.382) | 1719.1 | equal |
| rand10m_64 | k10_none | engine_cpu | 41.407 (40.968-54.132) | 667.6 | equal |
| rand10m_64 | k10_none | engine_sql_gpu | 10.257 (10.151-10.620) | - | equal |
| rand10m_64 | k10_none | torch_gpu | 10.587 (10.398-10.771) | 859.9 | equal |
| rand10m_64 | k10_none | faiss_gpu | 28.994 (28.949-29.079) | 7827.2 | equal |
| rand10m_64 | k10_f10 | engine_gpu | 7.163 (7.138-7.270) | 1719.1 | equal |
| rand10m_64 | k10_f10 | engine_cpu | 21.370 (21.152-28.955) | 667.6 | equal |
| rand10m_64 | k10_f10 | engine_sql_gpu | 15.173 (12.095-15.969) | - | equal |
| rand10m_64 | k10_f10 | torch_gpu | 10.809 (10.655-10.967) | 859.9 | equal |
| rand10m_64 | k10_f10 | faiss_gpu | 2.887 (2.870-2.985) | 7827.2 | equal |
| rand10m_64 | k10_f50 | engine_gpu | 9.789 (9.749-9.978) | 1719.1 | equal |
| rand10m_64 | k10_f50 | engine_cpu | 42.998 (42.449-66.112) | 667.6 | equal |
| rand10m_64 | k10_f50 | engine_sql_gpu | 22.986 (22.241-28.007) | - | equal |
| rand10m_64 | k10_f50 | torch_gpu | 10.835 (10.710-11.062) | 859.9 | equal |
| rand10m_64 | k10_f50 | faiss_gpu | 14.568 (14.540-14.630) | 7827.2 | equal |
| rand10m_64 | k100_none | engine_gpu | 10.241 (10.188-10.611) | 1719.1 | equal |
| rand10m_64 | k100_none | engine_cpu | 48.886 (41.747-69.982) | 667.6 | equal |
| rand10m_64 | k100_none | engine_sql_gpu | 10.537 (10.382-10.811) | - | equal |
| rand10m_64 | k100_none | torch_gpu | 10.591 (10.463-10.890) | 859.9 | equal |
| rand10m_64 | k100_none | faiss_gpu | 30.803 (30.739-30.951) | 7827.2 | equal |
| rand10m_64 | k100_f10 | engine_gpu | 7.297 (7.257-7.429) | 1719.1 | equal |
| rand10m_64 | k100_f10 | engine_cpu | 21.563 (21.216-29.266) | 667.6 | equal |
| rand10m_64 | k100_f10 | engine_sql_gpu | 14.871 (12.366-16.277) | - | equal |
| rand10m_64 | k100_f10 | torch_gpu | 10.807 (10.644-10.989) | 859.9 | equal |
| rand10m_64 | k100_f10 | faiss_gpu | 3.074 (3.054-3.208) | 7827.2 | equal |
| rand10m_64 | k100_f50 | engine_gpu | 9.924 (9.872-10.127) | 1719.1 | equal |
| rand10m_64 | k100_f50 | engine_cpu | 42.923 (42.209-65.398) | 667.6 | equal |
| rand10m_64 | k100_f50 | engine_sql_gpu | 26.877 (23.206-30.596) | - | equal |
| rand10m_64 | k100_f50 | torch_gpu | 10.785 (10.703-11.088) | 859.9 | equal |
| rand10m_64 | k100_f50 | faiss_gpu | 15.491 (15.473-15.588) | 7827.2 | equal |
| rand10m_64 | by_example_k10 | engine_gpu | 0.210 (0.207-0.222) | 1719.1 | equal |
| rand10m_64 | by_example_k10 | engine_cpu | 0.470 (0.413-0.853) | 667.6 | equal |
| rand10m_64 | by_example_k10 | torch_gpu | 0.266 (0.251-0.314) | 859.9 | equal |
| rand10m_64 | by_example_k10 | faiss_gpu | 0.248 (0.244-0.258) | 7827.2 | equal |

Notes:
- time = per-query latency (batch 1), median (min-max) over repeats x queries; build = load + index + upload, outside the query times
- equal = k distinct ids passing the filter whose exact float64 scores equal the exact top-k within 2e-05
- 10M x 768 (30.7 GB float32) is not run: no exact index of it fits a 24 GB card
- engine_sql_* runs rows only: SQL has no group-mean unit (VEC_GROUP_MAX only); its time includes parse and plan
