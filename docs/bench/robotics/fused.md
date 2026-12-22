# F-232 fused

Run 2026-12-22 19:01:17 on NVIDIA L4, 23034 MiB, 580.82.07, 3, 16; engine 99384156 (lib 313958fe92f2).

Machine before: load [1.46, 3.59, 2.83], GPU 0, 0, 23034, 39, 210, 13.06, GPU processes []; quiet: quiet.
Machine after: load [1.43, 2.54, 2.56], GPU 0, 0, 23034, 54, 210, 17.81.

Versions: numpy 2.2.6, pyarrow 26.0.1, torch 2.15.0+cu132, torchcodec 0.17.0+cu130, av 15.1.0, PyNvVideoCodec 3.0.0, nvidia.dali 2.4.0, faiss 1.14.1, lancedb 0.41.0, duckdb 1.5.6, polars 1.34.0, lerobot 0.7.0, torch.cuda 13.2

| dataset | stack | stage | ms median (min-max) | check |
|---|---|---|---|---|
| lerobot/svla_so100_pickplace | engine | open | 2.592 (2.390-2.701) |  |
| lerobot/svla_so100_pickplace | engine | select | 0.733 (0.680-0.850) |  |
| lerobot/svla_so100_pickplace | engine | decode | 397.996 (380.521-403.247) |  |
| lerobot/svla_so100_pickplace | engine | embed (plugin) | 34.711 (34.667-34.744) |  |
| lerobot/svla_so100_pickplace | engine | search | 0.761 (0.706-0.802) |  |
| lerobot/svla_so100_pickplace | engine | export | 43.748 (43.140-44.730) |  |
| lerobot/svla_so100_pickplace | engine | **total (without embed)** | 446.264 (427.688-451.730) | equal |
| lerobot/svla_so100_pickplace | stack | open | 21.511 (20.728-22.889) |  |
| lerobot/svla_so100_pickplace | stack | select | 1.035 (0.948-1.202) |  |
| lerobot/svla_so100_pickplace | stack | decode | 439.538 (436.420-458.202) |  |
| lerobot/svla_so100_pickplace | stack | embed (plugin) | 34.689 (34.674-34.705) |  |
| lerobot/svla_so100_pickplace | stack | search | 1.209 (1.082-1.293) |  |
| lerobot/svla_so100_pickplace | stack | export | 57.830 (54.670-61.038) |  |
| lerobot/svla_so100_pickplace | stack | **total (without embed)** | 519.649 (515.363-541.298) | equal |
| lerobot/libero | engine | open | 20.751 (20.590-20.944) |  |
| lerobot/libero | engine | select | 0.902 (0.831-2.168) |  |
| lerobot/libero | engine | decode | 4209.121 (4135.270-4537.488) |  |
| lerobot/libero | engine | embed (plugin) | 165.892 (165.869-165.971) |  |
| lerobot/libero | engine | search | 2.661 (2.574-3.033) |  |
| lerobot/libero | engine | export | 19.070 (18.427-19.561) |  |
| lerobot/libero | engine | **total (without embed)** | 4252.461 (4179.518-4581.161) | equal |
| lerobot/libero | stack | open | 11.204 (10.191-11.792) |  |
| lerobot/libero | stack | select | 1.355 (1.309-2.324) |  |
| lerobot/libero | stack | decode | 5735.190 (5451.689-6326.141) |  |
| lerobot/libero | stack | embed (plugin) | 165.837 (165.788-165.878) |  |
| lerobot/libero | stack | search | 4.748 (4.508-5.395) |  |
| lerobot/libero | stack | export | 309.429 (299.669-329.106) |  |
| lerobot/libero | stack | **total (without embed)** | 6060.029 (5769.590-6655.153) | equal |

Notes:
- every run opens the dataset afresh; ms = median (min-max) over repeats after one warm-up run
- both sides open the dataset and its video decoders in every run; torchcodec opens in approximate mode (no scan of the file)
- export: the engine's Dataset.export (F-229) vs tests/reference/robot_ref/exporter.py for the stack; their data Parquet checked equal
- engine search: the index reads the vectors from GPU memory (VectorIndex.add_rows takes the CUDA tensor)
