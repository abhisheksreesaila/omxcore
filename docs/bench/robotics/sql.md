# F-232 sql

Run 2026-12-23 18:32:33 on NVIDIA L4, 23034 MiB, 580.82.07, 3, 16; engine 1e1ef625 (lib 8b50ffe74420).

Machine before: load [0.72, 2.6, 2.49], GPU 0, 0, 23034, 40, 210, 16.56, GPU processes []; quiet: quiet.
Machine after: load [1.64, 2.67, 2.51], GPU 0, 0, 23034, 39, 210, 16.51.

Versions: numpy 2.2.6, pyarrow 26.0.1, torch 2.15.0+cu132, torchcodec 0.17.0+cu130, av 15.1.0, PyNvVideoCodec 3.0.0, nvidia.dali 2.4.0, faiss 1.14.1, lancedb 0.41.0, duckdb 1.5.6, polars 1.34.0, lerobot 0.7.0, torch.cuda 13.2

| dataset | query | tool | ms median (min-max) | check |
|---|---|---|---|---|
| lerobot/svla_so100_pickplace | (open: load into memory) | engine | 46.1 | - |
| lerobot/svla_so100_pickplace | (open: load into memory) | duckdb | 38.4 | - |
| lerobot/svla_so100_pickplace | (open: load into memory) | polars | 23.2 | - |
| lerobot/svla_so100_pickplace | episodes_per_task | engine | 0.196 (0.182-0.220) | equal |
| lerobot/svla_so100_pickplace | episodes_per_task | duckdb | 1.165 (1.057-1.595) | reference |
| lerobot/svla_so100_pickplace | episodes_per_task | polars | 0.095 (0.087-0.123) | equal |
| lerobot/svla_so100_pickplace | frames_in_window | engine | 0.574 (0.554-0.599) | equal |
| lerobot/svla_so100_pickplace | frames_in_window | duckdb | 1.681 (1.596-1.737) | reference |
| lerobot/svla_so100_pickplace | frames_in_window | polars | 0.845 (0.707-0.991) | equal |
| lerobot/svla_so100_pickplace | second_half_by_task | engine | 0.590 (0.574-0.623) | equal |
| lerobot/svla_so100_pickplace | second_half_by_task | duckdb | 2.862 (2.650-3.005) | reference |
| lerobot/svla_so100_pickplace | second_half_by_task | polars | 0.849 (0.706-0.972) | equal |
| lerobot/svla_so100_pickplace | per_task_aggregates | engine | 0.445 (0.428-0.481) | equal |
| lerobot/svla_so100_pickplace | per_task_aggregates | duckdb | 1.332 (1.247-1.470) | reference |
| lerobot/svla_so100_pickplace | per_task_aggregates | polars | 0.574 (0.512-0.644) | equal |
| lerobot/svla_so100_pickplace | long_episodes | engine | 0.151 (0.141-0.171) | equal |
| lerobot/svla_so100_pickplace | long_episodes | duckdb | 1.759 (1.647-1.866) | reference |
| lerobot/svla_so100_pickplace | long_episodes | polars | 0.255 (0.207-0.318) | equal |
| lerobot/svla_so100_pickplace | frames_join_tasks | engine | 0.518 (0.501-0.548) | equal |
| lerobot/svla_so100_pickplace | frames_join_tasks | duckdb | 1.871 (1.751-2.313) | reference |
| lerobot/svla_so100_pickplace | frames_join_tasks | polars | 0.562 (0.489-0.707) | equal |
| lerobot/svla_so100_pickplace | moment_lookup | engine | 0.241 (0.228-0.287) | equal |
| lerobot/svla_so100_pickplace | moment_lookup | duckdb | 1.042 (0.969-1.089) | reference |
| lerobot/svla_so100_pickplace | moment_lookup | polars | 0.295 (0.241-0.360) | equal |
| lerobot/svla_so100_pickplace | nearest_action_k10 | engine | 0.372 (0.358-0.408) | equal |
| lerobot/svla_so100_pickplace | nearest_action_k10 | duckdb | 2.374 (2.195-2.860) | reference |
| lerobot/svla_so100_pickplace | nearest_action_k10 | polars | 1.996 (1.934-2.097) | equal |
| lerobot/svla_so100_pickplace | nearest_action_filtered | engine | 0.465 (0.444-0.486) | equal |
| lerobot/svla_so100_pickplace | nearest_action_filtered | duckdb | 2.144 (2.011-2.378) | reference |
| lerobot/svla_so100_pickplace | nearest_action_filtered | polars | 1.331 (1.296-1.393) | equal |
| lerobot/svla_so100_pickplace | best_moment_per_episode | engine | 0.348 (0.332-0.386) | equal |
| lerobot/svla_so100_pickplace | best_moment_per_episode | duckdb | 1.510 (1.420-1.897) | reference |
| lerobot/svla_so100_pickplace | best_moment_per_episode | polars | 2.055 (1.945-2.262) | equal |
| lerobot/libero | (open: load into memory) | engine | 232.7 | - |
| lerobot/libero | (open: load into memory) | duckdb | 193.7 | - |
| lerobot/libero | (open: load into memory) | polars | 111.1 | - |
| lerobot/libero | episodes_per_task | engine | 0.258 (0.238-0.295) | equal |
| lerobot/libero | episodes_per_task | duckdb | 1.746 (1.482-2.145) | reference |
| lerobot/libero | episodes_per_task | polars | 0.767 (0.645-1.034) | equal |
| lerobot/libero | frames_in_window | engine | 2.120 (2.026-2.293) | equal |
| lerobot/libero | frames_in_window | duckdb | 4.602 (4.441-6.645) | reference |
| lerobot/libero | frames_in_window | polars | 2.645 (2.148-3.195) | equal |
| lerobot/libero | second_half_by_task | engine | 1.518 (1.466-1.735) | equal |
| lerobot/libero | second_half_by_task | duckdb | 7.263 (6.797-11.801) | reference |
| lerobot/libero | second_half_by_task | polars | 4.447 (3.783-6.404) | equal |
| lerobot/libero | per_task_aggregates | engine | 1.264 (1.181-1.304) | equal |
| lerobot/libero | per_task_aggregates | duckdb | 2.576 (2.397-3.199) | reference |
| lerobot/libero | per_task_aggregates | polars | 1.154 (1.087-1.750) | equal |
| lerobot/libero | long_episodes | engine | 0.191 (0.178-0.214) | equal |
| lerobot/libero | long_episodes | duckdb | 1.878 (1.734-2.728) | reference |
| lerobot/libero | long_episodes | polars | 0.284 (0.243-0.370) | equal |
| lerobot/libero | frames_join_tasks | engine | 1.282 (1.269-1.308) | equal |
| lerobot/libero | frames_join_tasks | duckdb | 3.374 (3.237-4.262) | reference |
| lerobot/libero | frames_join_tasks | polars | 10.799 (9.754-14.223) | equal |
| lerobot/libero | moment_lookup | engine | 0.525 (0.497-0.646) | equal |
| lerobot/libero | moment_lookup | duckdb | 1.170 (1.137-1.242) | reference |
| lerobot/libero | moment_lookup | polars | 0.544 (0.491-0.897) | equal |
| lerobot/libero | nearest_action_k10 | engine | 1.010 (0.978-1.080) | equal |
| lerobot/libero | nearest_action_k10 | duckdb | 5.425 (5.066-7.995) | reference |
| lerobot/libero | nearest_action_k10 | polars | 26.807 (25.764-29.992) | equal |
| lerobot/libero | nearest_action_filtered | engine | 1.632 (1.535-1.843) | equal |
| lerobot/libero | nearest_action_filtered | duckdb | 4.794 (4.625-6.307) | reference |
| lerobot/libero | nearest_action_filtered | polars | 15.829 (15.272-18.012) | equal |
| lerobot/libero | best_moment_per_episode | engine | 2.192 (2.112-2.514) | equal |
| lerobot/libero | best_moment_per_episode | duckdb | 4.475 (4.214-6.791) | reference |
| lerobot/libero | best_moment_per_episode | polars | 21.584 (21.061-22.443) | equal |

Notes:
- DuckDB's answer is the reference; ms = warm median (min-max); open = loading the three tables into memory
- Polars' mean of the float32 `timestamp` is cast to float64 first (its float32 mean differs at the 7th digit; DuckDB and the engine accumulate in float64)
- Polars' dot product is written as a sum of list.get(i) * q[i] in float64 (it has no array dot)
- lerobot/svla_so100_pickplace: the engine's open alone, frames left on disk, 11.9 ms; its device (AUTO) by query: episodes_per_task, long_episodes: CPU (AUTO: the table has 50 rows, under the 1000000 AUTO runs on the GPU); frames_in_window, per_task_aggregates, moment_lookup: CPU (AUTO: the table has 19631 rows, under the 1000000 AUTO runs on the GPU); second_half_by_task, frames_join_tasks: CPU (AUTO: a join runs on the CPU); nearest_action_k10, nearest_action_filtered, best_moment_per_episode: CPU, VectorIndex's SIMD dot products and top-k; AUTO: 19,631 rows (the GPU is used from 1,000,000 rows, or with a DeviceTable attached)
- lerobot/libero: the engine's open alone, frames left on disk, 30.4 ms; its device (AUTO) by query: episodes_per_task, long_episodes: CPU (AUTO: the table has 1693 rows, under the 1000000 AUTO runs on the GPU); frames_in_window, per_task_aggregates, moment_lookup: CPU (AUTO: the table has 273465 rows, under the 1000000 AUTO runs on the GPU); second_half_by_task, frames_join_tasks: CPU (AUTO: a join runs on the CPU); nearest_action_k10, nearest_action_filtered, best_moment_per_episode: CPU, VectorIndex's SIMD dot products and top-k; AUTO: 273,465 rows (the GPU is used from 1,000,000 rows, or with a DeviceTable attached)
