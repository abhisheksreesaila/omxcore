# F-232 loader

Run 2026-12-23 05:39:01 on NVIDIA L4, 23034 MiB, 580.82.07, 3, 16; engine 95ad4211 (lib 1dec204fa53b).

Machine before: load [1.09, 2.43, 2.53], GPU 0, 0, 23034, 55, 2040, 30.70, GPU processes []; quiet: quiet.
Machine after: load [1.43, 2.4, 2.06], GPU 0, 0, 23034, 49, 210, 21.59.

Versions: numpy 2.2.6, pyarrow 26.0.1, torch 2.15.0+cu132, torchcodec 0.17.0+cu130, av 15.1.0, PyNvVideoCodec 3.0.0, nvidia.dali 2.4.0, faiss 1.14.1, lancedb 0.41.0, duckdb 1.5.6, polars 1.34.0, lerobot 0.7.0, torch.cuda 13.2

| case | work | tool | epoch ms median (min-max) | frames/s | first batch ms | max MAD / why not counted |
|---|---|---|---|---|---|---|
| libero_scan | 9482 frames / 36 files | engine | 648.533 (405.795-854.196) | 14,621 | 2676.41 | - |
| libero_scan | 9482 frames / 36 files | dali | 1766.997 (1740.622-1918.898) | 5,366 | 4081.17 | 1.123 |
| libero_scan | 9482 frames / 36 files | torchcodec_gpu | 1759.150 (1534.789-1980.025) | 5,390 | 3407.69 | 0.007 |
| libero_scan | 9482 frames / 36 files | torchcodec_cpu | 2035.578 (1975.048-2064.632) | 4,658 | 17470.41 | 0.807 |
| libero_scan | 9482 frames / 36 files | pynvvideocodec | 2389.353 (2370.352-2418.244) | 3,968 | 1895.44 | 0.02 |
| libero_scan | 9482 frames / 36 files | pynv_simple | 2334.957 (2323.677-2642.096) | 4,061 | 1857.11 | 0.02 |
| libero_shuffled | 9482 frames / 36 files | engine | 823.227 (710.681-948.735) | 11,518 | 3000.07 | - |
| libero_shuffled | 9482 frames / 36 files | dali | 73997.996 (70383.938-75366.857) | 128 | 77018.14 | 1.119 |
| libero_shuffled | 9482 frames / 36 files | dali_own_shuffle | 73835.372 (71627.574-75863.731) | 128 | 4508.32 | 1.119 |
| libero_shuffled | 9482 frames / 36 files | torchcodec_gpu | 4293.170 (4060.632-4684.950) | 2,209 | 4074.1 | 0.009 |
| libero_shuffled | 9482 frames / 36 files | torchcodec_cpu | 3103.898 (3037.992-3160.354) | 3,055 | 18325.95 | 0.797 |
| libero_shuffled | 9482 frames / 36 files | pynvvideocodec | 5346.780 (5312.172-5419.831) | 1,773 | 2120.47 | 0.027 |
| libero_shuffled | 9482 frames / 36 files | pynv_simple | 11048.520 (10849.452-11660.215) | 858 | 2629.59 | 0.027 |
| so100_scan | 3965 frames / 1 files | engine | 441.822 (391.629-520.732) | 8,974 | 2090.95 | - |
| so100_scan | 3965 frames / 1 files | dali | 1446.404 (1375.136-1452.371) | 2,741 | 2535.47 | 1.104 |
| so100_scan | 3965 frames / 1 files | torchcodec_gpu | 1410.944 (1390.867-1518.839) | 2,810 | 3524.66 | 0.006 |
| so100_scan | 3965 frames / 1 files | torchcodec_cpu | 3436.813 (3259.481-3521.541) | 1,154 | 18620.99 | 0.58 |
| so100_scan | 3965 frames / 1 files | pynvvideocodec | 2086.503 (2071.359-2107.696) | 1,900 | 1863.2 | 0.016 |
| so100_scan | 3965 frames / 1 files | pynv_simple | 2286.047 (2233.376-2396.218) | 1,734 | 1964.01 | 0.016 |
| so100_shuffled | 3965 frames / 1 files | engine | 709.776 (707.423-765.226) | 5,586 | 2112.29 | - |
| so100_shuffled | 3965 frames / 1 files | dali | 2208.470 (2194.369-2291.285) | 1,795 | 36786.96 | 1.108 |
| so100_shuffled | 3965 frames / 1 files | dali_own_shuffle | 2214.983 (2192.162-2250.037) | 1,790 | 2540.41 | 1.108 |
| so100_shuffled | 3965 frames / 1 files | torchcodec_gpu | 2450.352 (2395.931-2541.519) | 1,618 | 3426.66 | 0.006 |
| so100_shuffled | 3965 frames / 1 files | torchcodec_cpu | 5008.021 (4811.669-5256.037) | 792 | 18703.85 | 0.58 |
| so100_shuffled | 3965 frames / 1 files | pynvvideocodec | 2957.242 (2940.580-3002.296) | 1,341 | 1961.05 | 0.015 |
| so100_shuffled | 3965 frames / 1 files | pynv_simple | 3381.345 (3363.517-3567.866) | 1,173 | 1987.71 | 0.015 |

Notes:
- float32 [0,1] (B,3,H,W) on the GPU, batches of 32, one frame a sample, no resize; the consumer does no work
- shuffled: the engine's own order, replayed by every tool except dali_own_shuffle, whose shuffle only mixes frames within a 1024-frame buffer
