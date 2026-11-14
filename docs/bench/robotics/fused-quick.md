# F-232 fused (quick: small sizes, correctness first; times are not for publication)

Run 2026-11-14 01:13:21 on NVIDIA GeForce RTX 3090, 24576 MiB, 615.78.08, 4, 16; engine ec196a6 (lib 39e2efc0f939).

Machine before: load [9.76, 8.15, 8.54], GPU 0, 53, 24576, 45, 210, 27.51, GPU processes ['3163, voxtype-osd-gtk4, 6 MiB', '3517, 1password, 6 MiB', '13476, chromium, 6 MiB']; quiet: load average 9.76 > 2.0.
Machine after: load [9.95, 8.57, 8.67], GPU 0, 53, 24576, 49, 390, 36.73.

Versions: numpy 2.2.6, pyarrow 26.0.1, torch 2.15.0+cu132, torchcodec 0.17.0+cu130, av 15.1.0, nvidia.dali 2.4.0, faiss 1.14.1, lancedb 0.41.0, duckdb 1.5.6, polars 1.34.0, lerobot 0.7.0, torch.cuda 13.2

| dataset | stack | stage | ms median (min-max) | check |
|---|---|---|---|---|
| lerobot/svla_so100_pickplace | engine | open | 14.039 (13.851-27.659) |  |
| lerobot/svla_so100_pickplace | engine | select | 0.616 (0.469-0.822) |  |
| lerobot/svla_so100_pickplace | engine | decode | 126.380 (110.272-128.210) |  |
| lerobot/svla_so100_pickplace | engine | embed (plugin) | 3.123 (3.083-3.144) |  |
| lerobot/svla_so100_pickplace | engine | search | 0.695 (0.490-0.950) |  |
| lerobot/svla_so100_pickplace | engine | export (python, both stacks) | 42.337 (26.990-47.438) |  |
| lerobot/svla_so100_pickplace | engine | **total (without embed)** | 189.169 (152.073-199.978) | equal |
| lerobot/svla_so100_pickplace | stack | open | 11.966 (11.742-13.318) |  |
| lerobot/svla_so100_pickplace | stack | select | 0.871 (0.669-0.880) |  |
| lerobot/svla_so100_pickplace | stack | decode | 160.770 (158.542-165.370) |  |
| lerobot/svla_so100_pickplace | stack | embed (plugin) | 3.040 (3.034-3.044) |  |
| lerobot/svla_so100_pickplace | stack | search | 0.561 (0.509-0.602) |  |
| lerobot/svla_so100_pickplace | stack | export (python, both stacks) | 25.937 (25.497-26.168) |  |
| lerobot/svla_so100_pickplace | stack | **total (without embed)** | 200.163 (197.675-205.566) | equal |
| lerobot/libero | engine | open | 272.052 (267.001-273.246) |  |
| lerobot/libero | engine | select | 0.586 (0.553-0.650) |  |
| lerobot/libero | engine | decode | 710.216 (686.604-890.265) |  |
| lerobot/libero | engine | embed (plugin) | 8.424 (8.381-8.452) |  |
| lerobot/libero | engine | search | 3.733 (3.375-4.441) |  |
| lerobot/libero | engine | export (python, both stacks) | 173.805 (171.938-232.877) |  |
| lerobot/libero | engine | **total (without embed)** | 1158.167 (1138.038-1395.136) | equal |
| lerobot/libero | stack | open | 6.346 (6.320-6.738) |  |
| lerobot/libero | stack | select | 0.884 (0.759-0.976) |  |
| lerobot/libero | stack | decode | 841.798 (840.852-921.144) |  |
| lerobot/libero | stack | embed (plugin) | 8.850 (8.845-8.861) |  |
| lerobot/libero | stack | search | 0.868 (0.857-1.102) |  |
| lerobot/libero | stack | export (python, both stacks) | 163.303 (162.388-164.720) |  |
| lerobot/libero | stack | **total (without embed)** | 1012.460 (1012.159-1094.436) | equal |

Notes:
- every run opens the dataset afresh; ms = median (min-max) over repeats after one warm-up run
- export is robot/exporter.py in both stacks (F-229 native export not merged): equal by construction
- engine search includes a host round trip of the vectors (VectorIndex takes host rows only)
