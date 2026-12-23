# F-232 loader

Run 2026-12-23 01:43:05 on NVIDIA L4, 23034 MiB, 580.82.07, 3, 16; engine 92afa1a4 (lib 095d7979310c).

Machine before: load [1.19, 3.29, 2.58], GPU 0, 0, 23034, 42, 2040, 28.36, GPU processes []; quiet: quiet.
Machine after: load [1.11, 1.96, 1.93], GPU 0, 0, 23034, 64, 210, 22.37.

Versions: numpy 2.2.6, pyarrow 26.0.1, torch 2.15.0+cu132, torchcodec 0.17.0+cu130, av 15.1.0, PyNvVideoCodec 3.0.0, nvidia.dali 2.4.0, faiss 1.14.1, lancedb 0.41.0, duckdb 1.5.6, polars 1.34.0, lerobot 0.7.0, torch.cuda 13.2

| case | work | tool | epoch ms median (min-max) | frames/s | first batch ms | max MAD / why not counted |
|---|---|---|---|---|---|---|
| libero_scan | 9482 frames / 36 files | engine | 818.599 (812.018-866.448) | 11,583 | 2629.4 | - |
| libero_scan | 9482 frames / 36 files | dali | 1772.191 (1735.523-1978.044) | 5,350 | 4124.24 | 1.123 |
| libero_scan | 9482 frames / 36 files | torchcodec_gpu | 1715.456 (1532.208-2066.825) | 5,527 | 3456.69 | 0.007 |
| libero_scan | 9482 frames / 36 files | torchcodec_cpu | 2031.926 (1999.400-2040.591) | 4,667 | 17231.24 | 0.807 |
| libero_scan | 9482 frames / 36 files | pynvvideocodec | 2381.689 (2352.137-2435.524) | 3,981 | 1795.43 | 0.02 |
| libero_scan | 9482 frames / 36 files | pynv_simple | 2389.720 (2360.432-2532.290) | 3,968 | 1923.59 | 0.02 |
| libero_shuffled | 9482 frames / 36 files | engine | 910.964 (707.658-1006.745) | 10,409 | 2999.12 | - |
| libero_shuffled | 9482 frames / 36 files | dali | 70393.140 (70187.147-70598.072) | 135 | 73986.88 | 1.119 |
| libero_shuffled | 9482 frames / 36 files | dali_own_shuffle | 71478.324 (70995.371-71803.428) | 133 | 4463.55 | 1.119 |
| libero_shuffled | 9482 frames / 36 files | torchcodec_gpu | 4324.003 (3968.908-4880.479) | 2,193 | 3935.7 | 0.009 |
| libero_shuffled | 9482 frames / 36 files | torchcodec_cpu | 3131.373 (3072.526-3206.051) | 3,028 | 17944.22 | 0.797 |
| libero_shuffled | 9482 frames / 36 files | pynvvideocodec | 5285.911 (5253.666-5345.457) | 1,794 | 2146.11 | 0.027 |
| libero_shuffled | 9482 frames / 36 files | pynv_simple | 10826.752 (10658.629-11212.206) | 876 | 2598.38 | 0.027 |
| so100_scan | 3965 frames / 1 files | engine | 1013.932 (1013.103-1052.542) | 3,911 | 1979.98 | - |
| so100_scan | 3965 frames / 1 files | dali | 1369.058 (1356.561-1390.502) | 2,896 | 2528.63 | 1.104 |
| so100_scan | 3965 frames / 1 files | torchcodec_gpu | 1381.743 (1367.111-1437.022) | 2,870 | 3385.0 | 0.006 |
| so100_scan | 3965 frames / 1 files | torchcodec_cpu | 3304.057 (3144.620-3484.738) | 1,200 | 18047.74 | 0.58 |
| so100_scan | 3965 frames / 1 files | pynvvideocodec | 2072.691 (2059.142-2087.318) | 1,913 | 1909.74 | 0.016 |
| so100_scan | 3965 frames / 1 files | pynv_simple | 2300.416 (2222.375-2341.641) | 1,724 | 1912.56 | 0.016 |
| so100_shuffled | 3965 frames / 1 files | engine | 1706.273 (1701.503-1731.704) | 2,324 | 1975.68 | - |
| so100_shuffled | 3965 frames / 1 files | dali | 2196.958 (2174.957-2311.327) | 1,805 | 34660.59 | 1.108 |
| so100_shuffled | 3965 frames / 1 files | dali_own_shuffle | 2217.510 (2184.813-2273.351) | 1,788 | 2481.0 | 1.108 |
| so100_shuffled | 3965 frames / 1 files | torchcodec_gpu | 2364.619 (2326.354-2474.671) | 1,677 | 3377.11 | 0.006 |
| so100_shuffled | 3965 frames / 1 files | torchcodec_cpu | 4789.846 (4681.873-5232.456) | 828 | 17861.85 | 0.58 |
| so100_shuffled | 3965 frames / 1 files | pynvvideocodec | 2926.130 (2896.966-2957.023) | 1,355 | 1934.2 | 0.015 |
| so100_shuffled | 3965 frames / 1 files | pynv_simple | 3396.952 (3381.484-3520.359) | 1,167 | 1927.32 | 0.015 |

Notes:
- float32 [0,1] (B,3,H,W) on the GPU, batches of 32, one frame a sample, no resize; the consumer does no work
- shuffled: the engine's own order, replayed by every tool except dali_own_shuffle, whose shuffle only mixes frames within a 1024-frame buffer
