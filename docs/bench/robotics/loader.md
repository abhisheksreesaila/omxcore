# F-232 loader

Run 2026-12-22 17:23:33 on NVIDIA L4, 23034 MiB, 580.82.07, 3, 16; engine 489f4915 (lib be0efc082593).

Machine before: load [1.34, 3.55, 2.71], GPU 0, 0, 23034, 44, 210, 13.45, GPU processes []; quiet: quiet.
Machine after: load [2.29, 2.5, 2.15], GPU 0, 0, 23034, 49, 210, 21.43.

Versions: numpy 2.2.6, pyarrow 26.0.1, torch 2.15.0+cu132, torchcodec 0.17.0+cu130, av 15.1.0, PyNvVideoCodec 3.0.0, nvidia.dali 2.4.0, faiss 1.14.1, lancedb 0.41.0, duckdb 1.5.6, polars 1.34.0, lerobot 0.7.0, torch.cuda 13.2

| case | work | tool | epoch ms median (min-max) | frames/s | first batch ms | max MAD / why not counted |
|---|---|---|---|---|---|---|
| libero_scan | 9482 frames / 36 files | engine | 849.227 (847.061-905.039) | 11,165 | 2610.46 | - |
| libero_scan | 9482 frames / 36 files | dali | 1760.371 (1755.210-1801.023) | 5,386 | 4091.91 | 1.123 |
| libero_scan | 9482 frames / 36 files | torchcodec_gpu | 1816.873 (1542.889-2002.285) | 5,219 | 3419.92 | 0.007 |
| libero_scan | 9482 frames / 36 files | torchcodec_cpu | 2009.536 (1968.732-2044.468) | 4,719 | 17826.16 | 0.807 |
| libero_scan | 9482 frames / 36 files | pynvvideocodec | 2408.545 (2383.183-2448.148) | 3,937 | 1863.08 | 0.02 |
| libero_scan | 9482 frames / 36 files | pynv_simple | 2457.337 (2350.349-2661.675) | 3,859 | 1823.02 | 0.02 |
| libero_shuffled | 9482 frames / 36 files | engine | 2126.374 (2116.544-2319.938) | 4,459 | 3017.52 | - |
| libero_shuffled | 9482 frames / 36 files | dali | 71049.580 (70207.163-71769.298) | 133 | 74172.69 | 1.119 |
| libero_shuffled | 9482 frames / 36 files | dali_own_shuffle | 71086.555 (70605.592-71607.295) | 133 | 4418.14 | 1.119 |
| libero_shuffled | 9482 frames / 36 files | torchcodec_gpu | 4310.345 (4025.086-4795.756) | 2,200 | 3965.17 | 0.009 |
| libero_shuffled | 9482 frames / 36 files | torchcodec_cpu | 3113.951 (3029.483-3146.226) | 3,045 | 18230.88 | 0.797 |
| libero_shuffled | 9482 frames / 36 files | pynvvideocodec | 5342.329 (5283.589-5430.908) | 1,775 | 2207.07 | 0.027 |
| libero_shuffled | 9482 frames / 36 files | pynv_simple | 10784.972 (10596.102-11898.624) | 879 | 2565.15 | 0.027 |
| so100_scan | 3965 frames / 1 files | engine | 1012.403 (1012.169-1055.776) | 3,916 | 1961.32 | - |
| so100_scan | 3965 frames / 1 files | dali | 1367.694 (1359.869-1405.959) | 2,899 | 2484.31 | 1.104 |
| so100_scan | 3965 frames / 1 files | torchcodec_gpu | 1415.826 (1382.455-1537.145) | 2,800 | 3360.88 | 0.006 |
| so100_scan | 3965 frames / 1 files | torchcodec_cpu | 3332.036 (3300.894-3516.030) | 1,190 | 18158.41 | 0.58 |
| so100_scan | 3965 frames / 1 files | pynvvideocodec | 2069.773 (2057.586-2101.252) | 1,916 | 1869.9 | 0.016 |
| so100_scan | 3965 frames / 1 files | pynv_simple | 2241.061 (2223.030-2355.534) | 1,769 | 1912.97 | 0.016 |
| so100_shuffled | 3965 frames / 1 files | engine | 1969.159 (1966.289-1997.517) | 2,014 | 1998.5 | - |
| so100_shuffled | 3965 frames / 1 files | dali | 2201.962 (2184.746-2252.144) | 1,801 | 35886.01 | 1.108 |
| so100_shuffled | 3965 frames / 1 files | dali_own_shuffle | 2205.936 (2185.688-2315.859) | 1,797 | 2515.52 | 1.108 |
| so100_shuffled | 3965 frames / 1 files | torchcodec_gpu | 2454.365 (2383.585-2551.222) | 1,615 | 3430.15 | 0.006 |
| so100_shuffled | 3965 frames / 1 files | torchcodec_cpu | 4942.771 (4764.486-5137.176) | 802 | 19183.19 | 0.58 |
| so100_shuffled | 3965 frames / 1 files | pynvvideocodec | 2940.917 (2909.208-2977.988) | 1,348 | 1983.64 | 0.015 |
| so100_shuffled | 3965 frames / 1 files | pynv_simple | 3403.728 (3390.965-3579.640) | 1,165 | 1942.73 | 0.015 |

Notes:
- float32 [0,1] (B,3,H,W) on the GPU, batches of 32, one frame a sample, no resize; the consumer does no work
- shuffled: the engine's own order, replayed by every tool except dali_own_shuffle, whose shuffle only mixes frames within a 1024-frame buffer
