# F-232 fused

Run 2026-12-23 00:28:05 on NVIDIA L4, 23034 MiB, 580.82.07, 3, 16; engine 60a2a97e (lib f5850e802339).

Machine before: load [1.24, 2.36, 2.47], GPU 0, 0, 23034, 39, 210, 16.90, GPU processes []; quiet: quiet.
Machine after: load [2.01, 2.24, 2.39], GPU 0, 0, 23034, 46, 210, 17.39.

Versions: numpy 2.2.6, pyarrow 26.0.1, torch 2.15.0+cu132, torchcodec 0.17.0+cu130, av 15.1.0, PyNvVideoCodec 3.0.0, nvidia.dali 2.4.0, faiss 1.14.1, lancedb 0.41.0, duckdb 1.5.6, polars 1.34.0, lerobot 0.7.0, torch.cuda 13.2

| dataset | stack | stage | ms median (min-max) | check |
|---|---|---|---|---|
| lerobot/svla_so100_pickplace | engine | open | 2.568 (2.368-2.687) |  |
| lerobot/svla_so100_pickplace | engine | select | 0.752 (0.715-0.803) |  |
| lerobot/svla_so100_pickplace | engine | decode | 215.634 (213.544-218.657) |  |
| lerobot/svla_so100_pickplace | engine | embed (plugin) | 34.718 (34.708-34.757) |  |
| lerobot/svla_so100_pickplace | engine | search | 0.780 (0.746-0.802) |  |
| lerobot/svla_so100_pickplace | engine | export | 43.979 (43.000-45.110) |  |
| lerobot/svla_so100_pickplace | engine | **total (without embed)** | 263.981 (260.694-267.965) | equal |
| lerobot/svla_so100_pickplace | stack | open | 21.762 (21.217-22.428) |  |
| lerobot/svla_so100_pickplace | stack | select | 1.053 (0.991-1.222) |  |
| lerobot/svla_so100_pickplace | stack | decode | 445.749 (439.635-482.016) |  |
| lerobot/svla_so100_pickplace | stack | embed (plugin) | 34.696 (34.661-34.723) |  |
| lerobot/svla_so100_pickplace | stack | search | 1.229 (1.124-1.275) |  |
| lerobot/svla_so100_pickplace | stack | export | 56.050 (54.530-62.976) |  |
| lerobot/svla_so100_pickplace | stack | **total (without embed)** | 528.455 (519.029-568.234) | equal |
| lerobot/svla_so100_pickplace | stack_pynv | open | 21.773 (21.251-25.807) |  |
| lerobot/svla_so100_pickplace | stack_pynv | select | 1.099 (0.950-1.153) |  |
| lerobot/svla_so100_pickplace | stack_pynv | decode | 499.627 (486.305-526.201) |  |
| lerobot/svla_so100_pickplace | stack_pynv | embed (plugin) | 34.673 (34.657-34.712) |  |
| lerobot/svla_so100_pickplace | stack_pynv | search | 1.269 (1.138-1.344) |  |
| lerobot/svla_so100_pickplace | stack_pynv | export | 62.039 (58.331-68.642) |  |
| lerobot/svla_so100_pickplace | stack_pynv | **total (without embed)** | 586.463 (571.253-614.289) | equal |
| lerobot/libero | engine | open | 20.786 (20.571-21.001) |  |
| lerobot/libero | engine | select | 0.885 (0.854-0.948) |  |
| lerobot/libero | engine | decode | 1649.008 (1266.350-2339.572) |  |
| lerobot/libero | engine | embed (plugin) | 165.871 (165.822-165.933) |  |
| lerobot/libero | engine | search | 2.632 (2.591-2.705) |  |
| lerobot/libero | engine | export | 19.268 (18.395-20.441) |  |
| lerobot/libero | engine | **total (without embed)** | 1691.819 (1309.642-2383.424) | equal |
| lerobot/libero | stack | open | 11.135 (10.337-11.586) |  |
| lerobot/libero | stack | select | 1.344 (1.278-1.846) |  |
| lerobot/libero | stack | decode | 5675.332 (5451.636-6098.022) |  |
| lerobot/libero | stack | embed (plugin) | 165.826 (165.770-165.849) |  |
| lerobot/libero | stack | search | 4.731 (4.675-4.800) |  |
| lerobot/libero | stack | export | 304.155 (300.676-314.717) |  |
| lerobot/libero | stack | **total (without embed)** | 5999.837 (5770.809-6423.358) | equal |
| lerobot/libero | stack_pynv | open | 11.258 (10.600-11.586) |  |
| lerobot/libero | stack_pynv | select | 1.365 (1.249-1.469) |  |
| lerobot/libero | stack_pynv | decode | 2509.936 (2424.877-2671.149) |  |
| lerobot/libero | stack_pynv | embed (plugin) | 165.825 (165.796-165.883) |  |
| lerobot/libero | stack_pynv | search | 4.922 (4.847-5.014) |  |
| lerobot/libero | stack_pynv | export | 309.233 (305.223-326.325) |  |
| lerobot/libero | stack_pynv | **total (without embed)** | 2838.369 (2758.587-2994.630) | equal |

Notes:
- every run opens the dataset afresh; ms = median (min-max) over repeats after one warm-up run
- every side opens the dataset and its video decoders in every run (stack_pynv: below); torchcodec opens in approximate mode (no scan of the file)
- stack_pynv: the stack with PyNvVideoCodec 3's MultiVideoDecoder for the decode; its decoder object is kept for the process (making one takes ~2 s)
- export: the engine's Dataset.export (F-229) vs tests/reference/robot_ref/exporter.py for the stack; their data Parquet checked equal
- engine search: the index reads the vectors from GPU memory (VectorIndex.add_rows takes the CUDA tensor)
