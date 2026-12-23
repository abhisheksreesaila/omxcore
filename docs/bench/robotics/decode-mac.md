# F-232 decode

Run 2026-12-23 06:59:08 on Apple M4 GPU, memory shared with the CPU; engine d5e7927c (lib fcea1de2537b).

Machine before: load [1.34, 2.0, 2.58], GPU load not readable on a Mac, GPU processes []; quiet: quiet.
Machine after: load [4.48, 4.0, 3.38], GPU load not readable on a Mac.

Versions: numpy 2.5.4, pyarrow 22.0.0, torch not importable: ModuleNotFoundError, torchcodec not importable: ModuleNotFoundError, av 18.0.0, PyNvVideoCodec not importable: ModuleNotFoundError, nvidia.dali not importable: ModuleNotFoundError, faiss not importable: ModuleNotFoundError, lancedb not importable: ModuleNotFoundError, duckdb 1.5.6, polars 1.34.0, lerobot not importable: ModuleNotFoundError

| case | work | tool | warm ms median (min-max) | frames/s | of the decoder's ceiling | first call ms | max MAD / why not counted |
|---|---|---|---|---|---|---|---|
| sparse_libero | 6453 frames / 35 files | engine_device | 678.718 (625.316-683.893) | 9,508 | - | 1413.46 | - |
| sparse_libero | 6453 frames / 35 files | engine_host | 530.189 (528.255-538.782) | 12,171 | - | 619.98 | 0.0 |
| sparse_libero | 6453 frames / 35 files | pyav | 2027.343 (1967.586-2248.378) | 3,183 | - | 2005.75 | 0.266 |
| dense_libero | 600 frames / 10 files | engine_device | 59.161 (53.843-62.620) | 10,142 | - | 218.15 | - |
| dense_libero | 600 frames / 10 files | engine_host | 33.649 (33.408-33.850) | 17,831 | - | 124.2 | 0.0 |
| dense_libero | 600 frames / 10 files | pyav | 84.292 (80.653-91.713) | 7,118 | - | 84.19 | 0.258 |
| manyfiles_libero | 148 frames / 37 files | engine_device | 30.907 (30.021-32.410) | 4,789 | - | 135.99 | - |
| manyfiles_libero | 148 frames / 37 files | engine_host | 13.729 (13.612-13.845) | 10,780 | - | 107.5 | 0.0 |
| manyfiles_libero | 148 frames / 37 files | pyav | 44.973 (40.483-46.462) | 3,291 | - | 56.14 | 0.254 |
| sparse_so100 | 1329 frames / 1 files | engine_device | 269.038 (264.729-282.610) | 4,940 | - | 783.37 | - |
| sparse_so100 | 1329 frames / 1 files | engine_host | 217.266 (213.657-222.563) | 6,117 | - | 289.92 | 0.0 |
| sparse_so100 | 1329 frames / 1 files | pyav | 11659.523 (11620.013-11821.484) | 114 | - | 11634.89 | 0.32 |
| dense_so100 | 900 frames / 1 files | engine_device | 159.658 (140.901-166.502) | 5,637 | - | 577.05 | - |
| dense_so100 | 900 frames / 1 files | engine_host | 83.006 (82.420-83.861) | 10,843 | - | 162.71 | 0.0 |
| dense_so100 | 900 frames / 1 files | pyav | 616.796 (612.704-648.518) | 1,459 | - | 610.8 | 0.314 |

Notes:
- frames/s = frames / warm median; first_call = opening decoders (and DALI reading the files into memory) plus the first decode
- check: per-frame mean absolute difference vs engine_device <= 3.0/255 (every frame in --quick, 400 evenly spaced in a full run)
- the engine decodes through plugins/videotoolbox (the Mac's media engine). Its pictures arrive in host memory: engine_device copies them to Metal and converts there, frames left on the GPU; engine_host converts them on the CPU, in the threads that decode
- pyav is FFmpeg on the CPU: PyAV could not drive Apple's AV1 decoder, so no rival here uses the media engine
