# F-232 decode

Run 2026-12-23 03:54:26 on Apple M4 GPU, memory shared with the CPU; engine b342dd6c (lib 7a74785456d8).

Machine before: load [1.92, 3.01, 2.77], GPU load not readable on a Mac, GPU processes []; quiet: quiet.
Machine after: load [3.8, 3.53, 3.03], GPU load not readable on a Mac.

Versions: numpy 2.5.4, pyarrow 22.0.0, torch not importable: ModuleNotFoundError, torchcodec not importable: ModuleNotFoundError, av 18.0.0, PyNvVideoCodec not importable: ModuleNotFoundError, nvidia.dali not importable: ModuleNotFoundError, faiss not importable: ModuleNotFoundError, lancedb not importable: ModuleNotFoundError, duckdb 1.5.6, polars 1.34.0, lerobot not importable: ModuleNotFoundError

| case | work | tool | warm ms median (min-max) | frames/s | of the decoder's ceiling | first call ms | max MAD / why not counted |
|---|---|---|---|---|---|---|---|
| sparse_libero | 6453 frames / 35 files | engine_device | 2386.453 (2354.206-2403.055) | 2,704 | - | 3065.71 | - |
| sparse_libero | 6453 frames / 35 files | engine_host | 2860.743 (2833.323-2882.437) | 2,256 | - | 2922.38 | 0.0 |
| sparse_libero | 6453 frames / 35 files | pyav | 1983.996 (1973.309-2082.672) | 3,253 | - | 2024.44 | 0.266 |
| dense_libero | 600 frames / 10 files | engine_device | 107.574 (107.357-108.017) | 5,578 | - | 256.06 | - |
| dense_libero | 600 frames / 10 files | engine_host | 153.624 (153.063-154.124) | 3,906 | - | 259.51 | 0.0 |
| dense_libero | 600 frames / 10 files | pyav | 78.022 (76.907-79.202) | 7,690 | - | 82.81 | 0.258 |
| manyfiles_libero | 148 frames / 37 files | engine_device | 177.618 (168.314-178.205) | 833 | - | 261.64 | - |
| manyfiles_libero | 148 frames / 37 files | engine_host | 192.423 (187.566-195.938) | 769 | - | 252.84 | 0.0 |
| manyfiles_libero | 148 frames / 37 files | pyav | 41.170 (40.279-41.892) | 3,595 | - | 55.53 | 0.254 |
| sparse_so100 | 1329 frames / 1 files | engine_device | 991.130 (753.631-1071.067) | 1,341 | - | 1898.05 | - |
| sparse_so100 | 1329 frames / 1 files | engine_host | 1476.933 (1194.065-1490.251) | 900 | - | 1259.78 | 0.0 |
| sparse_so100 | 1329 frames / 1 files | pyav | 11650.274 (11623.817-12026.294) | 114 | - | 11666.14 | 0.32 |
| dense_so100 | 900 frames / 1 files | engine_device | 200.911 (198.640-205.627) | 4,480 | - | 582.71 | - |
| dense_so100 | 900 frames / 1 files | engine_host | 524.710 (509.422-532.090) | 1,715 | - | 576.72 | 0.0 |
| dense_so100 | 900 frames / 1 files | pyav | 638.190 (621.991-680.481) | 1,410 | - | 621.4 | 0.314 |

Notes:
- frames/s = frames / warm median; first_call = opening decoders (and DALI reading the files into memory) plus the first decode
- check: per-frame mean absolute difference vs engine_device <= 3.0/255 (every frame in --quick, 400 evenly spaced in a full run)
- the engine decodes through plugins/videotoolbox (the Mac's media engine). Its pictures arrive in host memory: engine_device copies them to Metal and converts there, frames left on the GPU; engine_host also brings the finished frames back
- pyav is FFmpeg on the CPU: PyAV could not drive Apple's AV1 decoder, so no rival here uses the media engine
