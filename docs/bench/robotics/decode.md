# F-232 decode

Run 2026-12-22 16:20:58 on NVIDIA L4, 23034 MiB, 580.82.07, 3, 16; engine 82216fbe (lib a81bf1bf7d83).

Machine before: load [1.51, 3.72, 2.87], GPU 0, 0, 23034, 39, 210, 12.80, GPU processes []; quiet: quiet.
Machine after: load [2.26, 2.83, 2.76], GPU 0, 0, 23034, 44, 210, 16.81.

Versions: numpy 2.2.6, pyarrow 26.0.1, torch 2.15.0+cu132, torchcodec 0.17.0+cu130, av 15.1.0, PyNvVideoCodec 3.0.0, nvidia.dali 2.4.0, faiss 1.14.1, lancedb 0.41.0, duckdb 1.5.6, polars 1.34.0, lerobot 0.7.0, torch.cuda 13.2

| case | work | tool | warm ms median (min-max) | frames/s | of the decoder's ceiling | first call ms | max MAD / why not counted |
|---|---|---|---|---|---|---|---|
| sparse_libero | 6453 frames / 35 files | engine_device | 1401.355 (1217.922-1414.409) | 4,605 | 14% | 2506.58 | - |
| sparse_libero | 6453 frames / 35 files | engine_host | 1706.161 (1664.995-1854.397) | 3,782 | 12% | 2445.49 | 0.0 |
| sparse_libero | 6453 frames / 35 files | dali | 3311.472 (3267.942-3464.243) | 1,949 | 6% | 54996.95 | 1.119 |
| sparse_libero | 6453 frames / 35 files | torchcodec | 2012.731 (1757.457-2129.406) | 3,206 | 10% | 4198.05 | 0.006 |
| sparse_libero | 6453 frames / 35 files | torchcodec_approx | 1834.501 (1682.150-2102.775) | 3,518 | 11% | 3068.17 | 0.006 |
| sparse_libero | 6453 frames / 35 files | pynvvideocodec | 792.040 (780.846-893.811) | 8,147 | 25% | 2930.56 | 0.018 |
| sparse_libero | 6453 frames / 35 files | pynv_simple | 2208.104 (2000.636-2732.398) | 2,922 | 9% | 5206.04 | 0.018 |
| sparse_libero | 6453 frames / 35 files | pyav | 4424.937 (4279.936-5366.803) | 1,458 | 5% | 4383.13 | 0.814 |
| dense_libero | 600 frames / 10 files | engine_device | 52.973 (52.882-52.992) | 11,327 | 35% | 649.48 | - |
| dense_libero | 600 frames / 10 files | engine_host | 95.999 (95.537-96.406) | 6,250 | 19% | 645.25 | 0.0 |
| dense_libero | 600 frames / 10 files | dali | 164.871 (163.711-167.646) | 3,639 | 11% | 954.58 | 1.062 |
| dense_libero | 600 frames / 10 files | torchcodec | 93.761 (93.346-94.025) | 6,399 | 20% | 956.71 | 0.006 |
| dense_libero | 600 frames / 10 files | torchcodec_approx | 94.019 (93.106-95.844) | 6,382 | 20% | 643.71 | 0.006 |
| dense_libero | 600 frames / 10 files | pynvvideocodec | 77.460 (67.963-80.108) | 7,746 | 24% | 2111.15 | 0.017 |
| dense_libero | 600 frames / 10 files | pynv_simple | 158.076 (156.653-160.026) | 3,796 | 12% | 2295.61 | 0.017 |
| dense_libero | 600 frames / 10 files | pyav | 166.872 (162.050-173.189) | 3,596 | 11% | 179.53 | 0.808 |
| manyfiles_libero | 148 frames / 37 files | engine_device | 30.409 (30.223-30.522) | 4,867 | 15% | 759.61 | - |
| manyfiles_libero | 148 frames / 37 files | engine_host | 41.211 (41.022-43.574) | 3,591 | 11% | 758.29 | 0.0 |
| manyfiles_libero | 148 frames / 37 files | dali | 347.229 (343.421-351.670) | 426 | 1% | 3190.49 | 1.113 |
| manyfiles_libero | 148 frames / 37 files | torchcodec | 47.390 (46.812-47.709) | 3,123 | 10% | 2423.64 | 0.001 |
| manyfiles_libero | 148 frames / 37 files | torchcodec_approx | 52.242 (46.633-55.524) | 2,833 | 9% | 1326.14 | 0.001 |
| manyfiles_libero | 148 frames / 37 files | pynvvideocodec | 42.030 (38.706-42.423) | 3,521 | 11% | 2114.5 | 0.001 |
| manyfiles_libero | 148 frames / 37 files | pynv_simple | 106.143 (104.948-107.563) | 1,394 | 4% | 3197.78 | 0.001 |
| manyfiles_libero | 148 frames / 37 files | pyav | 109.824 (106.105-124.894) | 1,348 | 4% | 153.36 | 0.808 |
| sparse_so100 | 1329 frames / 1 files | engine_device | 667.024 (651.717-668.341) | 1,992 | 18% | 1365.39 | - |
| sparse_so100 | 1329 frames / 1 files | engine_host | 1082.908 (1069.168-1096.662) | 1,227 | 11% | 1349.92 | 0.0 |
| sparse_so100 | 1329 frames / 1 files | dali | 794.546 (773.541-799.490) | 1,673 | 15% | 12255.12 | 1.105 |
| sparse_so100 | 1329 frames / 1 files | torchcodec | 846.171 (793.815-849.280) | 1,571 | 14% | 1191.66 | 0.006 |
| sparse_so100 | 1329 frames / 1 files | torchcodec_approx | 791.819 (782.948-808.154) | 1,678 | 15% | 1062.83 | 0.006 |
| sparse_so100 | 1329 frames / 1 files | pynvvideocodec | 882.481 (868.162-899.414) | 1,506 | 13% | 2674.1 | 0.015 |
| sparse_so100 | 1329 frames / 1 files | pynv_simple | 1007.630 (976.283-1035.177) | 1,319 | 12% | 2920.16 | 0.015 |
| sparse_so100 | 1329 frames / 1 files | pyav | 25619.805 (25524.670-25873.614) | 52 | 0% | 25900.46 | 0.578 |
| dense_so100 | 900 frames / 1 files | engine_device | 213.319 (213.130-213.563) | 4,219 | 38% | 784.63 | - |
| dense_so100 | 900 frames / 1 files | engine_host | 504.286 (501.471-512.667) | 1,785 | 16% | 775.7 | 0.0 |
| dense_so100 | 900 frames / 1 files | dali | 299.020 (296.969-305.065) | 3,010 | 27% | 805.58 | 1.108 |
| dense_so100 | 900 frames / 1 files | torchcodec | 315.515 (312.134-317.477) | 2,852 | 26% | 726.53 | 0.006 |
| dense_so100 | 900 frames / 1 files | torchcodec_approx | 315.781 (313.578-347.702) | 2,850 | 26% | 590.16 | 0.006 |
| dense_so100 | 900 frames / 1 files | pynvvideocodec | 423.202 (417.790-441.519) | 2,127 | 19% | 2282.4 | 0.015 |
| dense_so100 | 900 frames / 1 files | pynv_simple | 492.027 (480.624-510.331) | 1,829 | 16% | 2384.97 | 0.015 |
| dense_so100 | 900 frames / 1 files | pyav | 1496.236 (1475.695-1557.088) | 602 | 5% | 1586.92 | 0.58 |

Notes:
- the decoder's ceiling for lerobot/libero: 32,228 pictures/s with 4 sessions at once (12,373 with one)
- the decoder's ceiling for lerobot/svla_so100_pickplace: 11,161 pictures/s with 8 sessions at once (4,338 with one)
- the ceiling is raw NVDEC on one of the case's files, no conversion or copy (ceiling.py); a sparse case must decode more pictures than it returns, so its share understates how busy the decoder is; pyav runs on the CPU, its share only compares
- frames/s = frames / warm median; first_call = opening decoders (and DALI reading the files into memory) plus the first decode
- check: per-frame mean absolute difference vs engine_device <= 3.0/255 (every frame in --quick, 400 evenly spaced in a full run)
- DALI's AV1 support, checked on the 3090 (Ampere) before this run: fn.decoders.video ('mixed') and fn.experimental.readers.video decode AV1 on the 3090; the legacy fn.readers.video refuses it ('Unhandled codec 222')
