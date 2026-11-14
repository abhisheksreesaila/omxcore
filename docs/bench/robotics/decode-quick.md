# F-232 decode (quick: small sizes, correctness first; times are not for publication)

Run 2026-11-14 01:10:06 on NVIDIA GeForce RTX 3090, 24576 MiB, 615.78.08, 4, 16; engine ec196a6 (lib 39e2efc0f939).

Machine before: load [7.17, 7.3, 8.46], GPU 0, 1071, 24576, 53, 1785, 121.14, GPU processes ['3163, voxtype-osd-gtk4, 6 MiB', '3517, 1password, 6 MiB', '13476, chromium, 6 MiB', '246198, python, 1011 MiB']; quiet: 1 other compute process(es) on GPU 0: ['246198, python, 1011 MiB']; load average 7.17 > 2.0.
Machine after: load [6.24, 6.86, 8.19], GPU 1, 584, 24576, 52, 1785, 36.93.

Versions: numpy 2.2.6, pyarrow 26.0.1, torch 2.15.0+cu132, torchcodec 0.17.0+cu130, av 15.1.0, nvidia.dali 2.4.0, faiss 1.14.1, lancedb 0.41.0, duckdb 1.5.6, polars 1.34.0, lerobot 0.7.0, torch.cuda 13.2

| case | work | tool | warm ms median (min-max) | frames/s | first call ms | max MAD / why not counted |
|---|---|---|---|---|---|---|
| sparse_libero | 194 frames / 6 files | engine_device | 37.861 (37.763-39.204) | 5,124 | 653.05 | - |
| sparse_libero | 194 frames / 6 files | engine_host | 47.154 (46.837-48.327) | 4,114 | 654.7 | 0.0 |
| sparse_libero | 194 frames / 6 files | dali | 165.125 (164.173-165.401) | 1,175 | 3484.85 | 1.055 |
| sparse_libero | 194 frames / 6 files | torchcodec | 42.803 (41.374-44.526) | 4,532 | 420.82 | 0.007 |
| sparse_libero | 194 frames / 6 files | torchcodec_approx | 41.356 (41.124-45.432) | 4,691 | 363.09 | 0.007 |
| sparse_libero | 194 frames / 6 files | pyav | 92.624 (91.793-97.316) | 2,094 | 111.59 | 0.809 |
| dense_libero | 120 frames / 2 files | engine_device | 11.091 (11.073-11.117) | 10,820 | 518.98 | - |
| dense_libero | 120 frames / 2 files | engine_host | 13.537 (13.504-15.795) | 8,864 | 528.03 | 0.0 |
| dense_libero | 120 frames / 2 files | dali | 40.562 (39.520-40.617) | 2,958 | 354.37 | 1.053 |
| dense_libero | 120 frames / 2 files | torchcodec | 15.707 (15.691-17.185) | 7,640 | 288.88 | 0.001 |
| dense_libero | 120 frames / 2 files | torchcodec_approx | 15.877 (15.744-16.182) | 7,558 | 262.12 | 0.001 |
| dense_libero | 120 frames / 2 files | pyav | 18.249 (17.381-19.958) | 6,576 | 27.48 | 0.797 |
| manyfiles_libero | 16 frames / 4 files | engine_device | 2.991 (2.989-2.998) | 5,350 | 516.6 | - |
| manyfiles_libero | 16 frames / 4 files | engine_host | 3.335 (3.305-4.528) | 4,798 | 540.02 | 0.0 |
| manyfiles_libero | 16 frames / 4 files | dali | 68.370 (68.023-74.785) | 234 | 661.83 | 1.085 |
| manyfiles_libero | 16 frames / 4 files | torchcodec | 3.804 (3.774-4.100) | 4,206 | 341.07 | 0.001 |
| manyfiles_libero | 16 frames / 4 files | torchcodec_approx | 3.660 (3.656-3.804) | 4,371 | 328.67 | 0.001 |
| manyfiles_libero | 16 frames / 4 files | pyav | 6.642 (6.143-6.896) | 2,409 | 15.8 | 0.723 |
| sparse_so100 | 84 frames / 1 files | engine_device | 41.339 (41.325-42.209) | 2,032 | 321.43 | - |
| sparse_so100 | 84 frames / 1 files | engine_host | 51.423 (51.128-51.440) | 1,634 | 245.76 | 0.0 |
| sparse_so100 | 84 frames / 1 files | dali | 43.662 (40.793-44.104) | 1,924 | 1253.27 | 1.097 |
| sparse_so100 | 84 frames / 1 files | torchcodec | 48.919 (47.919-53.901) | 1,717 | 367.44 | 0.006 |
| sparse_so100 | 84 frames / 1 files | torchcodec_approx | 47.851 (44.378-48.478) | 1,755 | 316.0 | 0.006 |
| sparse_so100 | 84 frames / 1 files | pyav | 663.820 (657.855-674.551) | 127 | 741.62 | 0.54 |
| dense_so100 | 180 frames / 1 files | engine_device | 47.856 (47.700-47.864) | 3,761 | 338.54 | - |
| dense_so100 | 180 frames / 1 files | engine_host | 82.356 (77.843-96.255) | 2,186 | 261.79 | 0.0 |
| dense_so100 | 180 frames / 1 files | dali | 66.899 (66.835-69.088) | 2,691 | 374.83 | 1.078 |
| dense_so100 | 180 frames / 1 files | torchcodec | 62.305 (60.908-62.306) | 2,889 | 347.68 | 0.006 |
| dense_so100 | 180 frames / 1 files | torchcodec_approx | 58.017 (57.559-58.203) | 3,103 | 261.82 | 0.006 |
| dense_so100 | 180 frames / 1 files | pyav | 150.526 (146.780-154.915) | 1,196 | 152.81 | 0.535 |

Notes:
- frames/s = frames / warm median; first_call = opening decoders (and DALI reading the files into memory) plus the first decode
- check: per-frame mean absolute difference vs engine_device <= 3.0/255 (every frame in --quick, 400 evenly spaced in a full run)
- DALI's AV1 support on Ampere: fn.decoders.video ('mixed') and fn.experimental.readers.video decode AV1 on the 3090; the legacy fn.readers.video refuses it ('Unhandled codec 222')
