# F-232 decode

Run 2026-12-23 07:42:43 on Apple M4 GPU, memory shared with the CPU; engine 44383cb0 (lib 828486dcfdcb).

Machine before: load [1.83, 2.05, 2.29], GPU load not readable on a Mac, GPU processes []; quiet: quiet.
Machine after: load [5.4, 4.08, 3.14], GPU load not readable on a Mac.

Versions: numpy 2.5.4, pyarrow 22.0.0, torch not importable: ModuleNotFoundError, torchcodec not importable: ModuleNotFoundError, av 18.0.0, PyNvVideoCodec not importable: ModuleNotFoundError, nvidia.dali not importable: ModuleNotFoundError, faiss not importable: ModuleNotFoundError, lancedb not importable: ModuleNotFoundError, duckdb 1.5.6, polars 1.34.0, lerobot not importable: ModuleNotFoundError

| case | work | tool | warm ms median (min-max) | frames/s | of the decoder's ceiling | first call ms | max MAD / why not counted |
|---|---|---|---|---|---|---|---|
| sparse_libero | 6453 frames / 35 files | engine_device | 677.794 (650.442-726.254) | 9,521 | - | 1358.38 | - |
| sparse_libero | 6453 frames / 35 files | engine_host | 527.798 (525.691-535.906) | 12,226 | - | 603.3 | 0.0 |
| sparse_libero | 6453 frames / 35 files | pyav | 1982.172 (1951.594-2150.056) | 3,256 | - | 2153.05 | 0.266 |
| dense_libero | 600 frames / 10 files | engine_device | 58.605 (57.205-60.698) | 10,238 | - | 212.94 | - |
| dense_libero | 600 frames / 10 files | engine_host | 33.302 (33.160-33.640) | 18,017 | - | 108.94 | 0.0 |
| dense_libero | 600 frames / 10 files | pyav | 77.690 (74.658-80.845) | 7,723 | - | 84.13 | 0.258 |
| manyfiles_libero | 148 frames / 37 files | engine_device | 31.056 (29.396-31.934) | 4,766 | - | 134.29 | - |
| manyfiles_libero | 148 frames / 37 files | engine_host | 13.608 (13.514-13.897) | 10,876 | - | 95.65 | 0.0 |
| manyfiles_libero | 148 frames / 37 files | pyav | 41.278 (40.437-42.393) | 3,585 | - | 58.88 | 0.254 |
| sparse_so100 | 1329 frames / 1 files | engine_device | 269.296 (263.394-288.949) | 4,935 | - | 795.23 | - |
| sparse_so100 | 1329 frames / 1 files | engine_host | 216.781 (214.669-222.702) | 6,131 | - | 276.54 | 0.0 |
| sparse_so100 | 1329 frames / 1 files | pyav | 11665.375 (11634.403-11899.818) | 114 | - | 11665.5 | 0.32 |
| dense_so100 | 900 frames / 1 files | engine_device | 163.397 (161.179-172.897) | 5,508 | - | 580.45 | - |
| dense_so100 | 900 frames / 1 files | engine_host | 84.169 (82.609-86.596) | 10,693 | - | 145.66 | 0.0 |
| dense_so100 | 900 frames / 1 files | pyav | 614.936 (611.361-635.681) | 1,464 | - | 612.0 | 0.314 |

Notes:
- frames/s = frames / warm median; first_call = opening decoders (and DALI reading the files into memory) plus the first decode
- check: per-frame mean absolute difference vs engine_device <= 3.0/255 (every frame in --quick, 400 evenly spaced in a full run)
- the engine decodes through plugins/videotoolbox (the Mac's media engine). Its pictures arrive in host memory: engine_device copies them to Metal and converts there, frames left on the GPU; engine_host converts them on the CPU, in the threads that decode
- pyav is FFmpeg on the CPU: PyAV could not drive Apple's AV1 decoder, so no rival here uses the media engine
- a process's first call includes about 37 ms in which macOS starts its video decoder (once per process); on small files that leaves the engine's first call behind PyAV's, every later call is ahead
