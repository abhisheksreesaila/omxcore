# F-232 decode

Run 2026-12-23 00:11:40 on NVIDIA L4, 23034 MiB, 580.82.07, 3, 16; engine 60a2a97e (lib f5850e802339).

Machine before: load [0.81, 2.65, 2.48], GPU 0, 0, 23034, 43, 795, 22.14, GPU processes []; quiet: quiet.
Machine after: load [2.05, 2.62, 2.56], GPU 0, 0, 23034, 40, 210, 17.00.

Versions: numpy 2.2.6, pyarrow 26.0.1, torch 2.15.0+cu132, torchcodec 0.17.0+cu130, av 15.1.0, PyNvVideoCodec 3.0.0, nvidia.dali 2.4.0, faiss 1.14.1, lancedb 0.41.0, duckdb 1.5.6, polars 1.34.0, lerobot 0.7.0, torch.cuda 13.2

| case | work | tool | warm ms median (min-max) | frames/s | of the decoder's ceiling | first call ms | max MAD / why not counted |
|---|---|---|---|---|---|---|---|
| sparse_libero | 6453 frames / 35 files | engine_device | 277.023 (272.395-285.088) | 23,294 | 72% | 1439.03 | - |
| sparse_libero | 6453 frames / 35 files | engine_host | 729.172 (721.606-736.712) | 8,850 | 27% | 1433.59 | 0.0 |
| sparse_libero | 6453 frames / 35 files | dali | 3371.372 (3283.465-3417.938) | 1,914 | 6% | 53738.06 | 1.119 |
| sparse_libero | 6453 frames / 35 files | torchcodec | 2096.266 (1840.143-2135.419) | 3,078 | 10% | 4074.25 | 0.006 |
| sparse_libero | 6453 frames / 35 files | torchcodec_approx | 1842.283 (1647.683-2090.309) | 3,503 | 11% | 2991.9 | 0.006 |
| sparse_libero | 6453 frames / 35 files | pynvvideocodec | 806.446 (736.713-866.842) | 8,002 | 25% | 2989.14 | 0.018 |
| sparse_libero | 6453 frames / 35 files | pynv_simple | 2398.642 (2107.433-2555.507) | 2,690 | 8% | 5242.16 | 0.018 |
| sparse_libero | 6453 frames / 35 files | pyav | 4561.932 (4325.943-4806.134) | 1,415 | 4% | 4433.49 | 0.814 |
| dense_libero | 600 frames / 10 files | engine_device | 17.917 (17.492-21.150) | 33,487 | 104% | 612.08 | - |
| dense_libero | 600 frames / 10 files | engine_host | 61.496 (60.564-62.078) | 9,757 | 30% | 606.65 | 0.0 |
| dense_libero | 600 frames / 10 files | dali | 169.479 (167.304-173.223) | 3,540 | 11% | 935.41 | 1.062 |
| dense_libero | 600 frames / 10 files | torchcodec | 102.677 (93.649-109.741) | 5,844 | 18% | 959.1 | 0.006 |
| dense_libero | 600 frames / 10 files | torchcodec_approx | 94.993 (94.144-97.181) | 6,316 | 20% | 638.08 | 0.006 |
| dense_libero | 600 frames / 10 files | pynvvideocodec | 74.576 (67.350-82.207) | 8,045 | 25% | 2176.15 | 0.017 |
| dense_libero | 600 frames / 10 files | pynv_simple | 158.752 (156.860-161.186) | 3,779 | 12% | 2345.49 | 0.017 |
| dense_libero | 600 frames / 10 files | pyav | 165.322 (164.381-176.371) | 3,629 | 11% | 184.98 | 0.808 |
| manyfiles_libero | 148 frames / 37 files | engine_device | 8.195 (7.800-8.438) | 18,060 | 56% | 748.16 | - |
| manyfiles_libero | 148 frames / 37 files | engine_host | 14.735 (14.375-20.477) | 10,044 | 31% | 742.58 | 0.0 |
| manyfiles_libero | 148 frames / 37 files | dali | 347.701 (335.967-361.701) | 426 | 1% | 3194.98 | 1.113 |
| manyfiles_libero | 148 frames / 37 files | torchcodec | 47.612 (47.243-52.633) | 3,108 | 10% | 2423.63 | 0.001 |
| manyfiles_libero | 148 frames / 37 files | torchcodec_approx | 48.529 (48.067-50.281) | 3,050 | 9% | 1331.4 | 0.001 |
| manyfiles_libero | 148 frames / 37 files | pynvvideocodec | 40.882 (39.528-43.071) | 3,620 | 11% | 2127.41 | 0.001 |
| manyfiles_libero | 148 frames / 37 files | pynv_simple | 106.954 (106.600-112.566) | 1,384 | 4% | 3200.63 | 0.001 |
| manyfiles_libero | 148 frames / 37 files | pyav | 112.239 (108.076-116.017) | 1,319 | 4% | 167.08 | 0.808 |
| sparse_so100 | 1329 frames / 1 files | engine_device | 178.283 (176.283-181.746) | 7,454 | 67% | 985.6 | - |
| sparse_so100 | 1329 frames / 1 files | engine_host | 611.446 (603.675-619.602) | 2,174 | 19% | 947.11 | 0.0 |
| sparse_so100 | 1329 frames / 1 files | dali | 787.856 (770.962-798.290) | 1,687 | 15% | 12484.35 | 1.105 |
| sparse_so100 | 1329 frames / 1 files | torchcodec | 789.585 (785.200-827.469) | 1,683 | 15% | 1185.46 | 0.006 |
| sparse_so100 | 1329 frames / 1 files | torchcodec_approx | 797.600 (785.162-828.180) | 1,666 | 15% | 1048.81 | 0.006 |
| sparse_so100 | 1329 frames / 1 files | pynvvideocodec | 881.878 (870.940-908.778) | 1,507 | 13% | 2692.18 | 0.015 |
| sparse_so100 | 1329 frames / 1 files | pynv_simple | 997.246 (969.547-1034.196) | 1,333 | 12% | 2921.81 | 0.015 |
| sparse_so100 | 1329 frames / 1 files | pyav | 25600.769 (25506.706-25692.720) | 52 | 0% | 25672.95 | 0.578 |
| dense_so100 | 900 frames / 1 files | engine_device | 74.582 (72.283-76.526) | 12,067 | 108% | 737.3 | - |
| dense_so100 | 900 frames / 1 files | engine_host | 362.712 (357.640-367.410) | 2,481 | 22% | 729.0 | 0.0 |
| dense_so100 | 900 frames / 1 files | dali | 297.624 (296.563-315.942) | 3,024 | 27% | 802.76 | 1.108 |
| dense_so100 | 900 frames / 1 files | torchcodec | 313.626 (311.154-315.594) | 2,870 | 26% | 730.59 | 0.006 |
| dense_so100 | 900 frames / 1 files | torchcodec_approx | 333.971 (311.733-350.628) | 2,695 | 24% | 577.43 | 0.006 |
| dense_so100 | 900 frames / 1 files | pynvvideocodec | 421.623 (420.813-451.041) | 2,135 | 19% | 2332.3 | 0.015 |
| dense_so100 | 900 frames / 1 files | pynv_simple | 499.258 (482.502-516.759) | 1,803 | 16% | 2387.39 | 0.015 |
| dense_so100 | 900 frames / 1 files | pyav | 1476.122 (1458.237-1562.713) | 610 | 5% | 1643.88 | 0.58 |

Notes:
- the decoder's ceiling for lerobot/libero: 32,223 pictures/s with 4 sessions at once (12,374 with one)
- the decoder's ceiling for lerobot/svla_so100_pickplace: 11,200 pictures/s with 8 sessions at once (4,339 with one)
- the ceiling is raw NVDEC on one of the case's files, no conversion or copy (ceiling.py); a sparse case must decode more pictures than it returns, so its share understates how busy the decoder is; pyav runs on the CPU, its share only compares
- frames/s = frames / warm median; first_call = opening decoders (and DALI reading the files into memory) plus the first decode
- check: per-frame mean absolute difference vs engine_device <= 3.0/255 (every frame in --quick, 400 evenly spaced in a full run)
- DALI's AV1 support, checked on the 3090 (Ampere) before this run: fn.decoders.video ('mixed') and fn.experimental.readers.video decode AV1 on the 3090; the legacy fn.readers.video refuses it ('Unhandled codec 222')
