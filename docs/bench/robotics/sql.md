# F-232 sql

Run 2026-12-22 19:00:47 on NVIDIA L4, 23034 MiB, 580.82.07, 3, 16; engine 99384156 (lib 313958fe92f2).

Machine before: load [1.56, 3.82, 2.88], GPU 0, 0, 23034, 39, 210, 12.65, GPU processes []; quiet: quiet.
Machine after: load [1.59, 3.65, 2.84], GPU 0, 0, 23034, 39, 210, 12.85.

Versions: numpy 2.2.6, pyarrow 26.0.1, torch 2.15.0+cu132, torchcodec 0.17.0+cu130, av 15.1.0, PyNvVideoCodec 3.0.0, nvidia.dali 2.4.0, faiss 1.14.1, lancedb 0.41.0, duckdb 1.5.6, polars 1.34.0, lerobot 0.7.0, torch.cuda 13.2

| dataset | query | tool | ms median (min-max) | check |
|---|---|---|---|---|
| lerobot/svla_so100_pickplace | (open: load into memory) | engine | 12.5 | - |
| lerobot/svla_so100_pickplace | (open: load into memory) | duckdb | 38.7 | - |
| lerobot/svla_so100_pickplace | (open: load into memory) | polars | 22.8 | - |
| lerobot/svla_so100_pickplace | episodes_per_task | engine | 0.325 (0.307-0.364) | equal |
| lerobot/svla_so100_pickplace | episodes_per_task | duckdb | 1.205 (1.124-1.509) | reference |
| lerobot/svla_so100_pickplace | episodes_per_task | polars | 0.092 (0.073-0.203) | equal |
| lerobot/svla_so100_pickplace | frames_in_window | engine | 0.793 (0.760-0.827) | equal |
| lerobot/svla_so100_pickplace | frames_in_window | duckdb | 1.707 (1.636-2.156) | reference |
| lerobot/svla_so100_pickplace | frames_in_window | polars | 0.793 (0.684-1.033) | equal |
| lerobot/svla_so100_pickplace | second_half_by_task | engine | 0.733 (0.715-0.772) | equal |
| lerobot/svla_so100_pickplace | second_half_by_task | duckdb | 2.804 (2.677-3.639) | reference |
| lerobot/svla_so100_pickplace | second_half_by_task | polars | 0.800 (0.664-1.093) | equal |
| lerobot/svla_so100_pickplace | per_task_aggregates | engine | 0.564 (0.545-0.587) | equal |
| lerobot/svla_so100_pickplace | per_task_aggregates | duckdb | 1.285 (1.242-1.405) | reference |
| lerobot/svla_so100_pickplace | per_task_aggregates | polars | 0.561 (0.475-0.710) | equal |
| lerobot/svla_so100_pickplace | long_episodes | engine | 0.436 (0.414-0.471) | equal |
| lerobot/svla_so100_pickplace | long_episodes | duckdb | 1.705 (1.569-1.816) | reference |
| lerobot/svla_so100_pickplace | long_episodes | polars | 0.281 (0.216-0.838) | equal |
| lerobot/svla_so100_pickplace | frames_join_tasks | engine | 0.542 (0.524-0.563) | equal |
| lerobot/svla_so100_pickplace | frames_join_tasks | duckdb | 1.786 (1.741-1.881) | reference |
| lerobot/svla_so100_pickplace | frames_join_tasks | polars | 0.545 (0.457-0.728) | equal |
| lerobot/svla_so100_pickplace | moment_lookup | engine | 0.392 (0.369-0.413) | equal |
| lerobot/svla_so100_pickplace | moment_lookup | duckdb | 0.989 (0.952-1.046) | reference |
| lerobot/svla_so100_pickplace | moment_lookup | polars | 0.298 (0.257-0.359) | equal |
| lerobot/svla_so100_pickplace | nearest_action_k10 | engine | 0.577 (0.555-0.600) | equal |
| lerobot/svla_so100_pickplace | nearest_action_k10 | duckdb | 2.266 (2.121-2.646) | reference |
| lerobot/svla_so100_pickplace | nearest_action_k10 | polars | 1.981 (1.932-2.080) | equal |
| lerobot/svla_so100_pickplace | nearest_action_filtered | engine | 0.668 (0.652-0.706) | equal |
| lerobot/svla_so100_pickplace | nearest_action_filtered | duckdb | 2.055 (1.951-2.364) | reference |
| lerobot/svla_so100_pickplace | nearest_action_filtered | polars | 1.345 (1.276-1.515) | equal |
| lerobot/svla_so100_pickplace | best_moment_per_episode | engine | 0.526 (0.505-0.546) | equal |
| lerobot/svla_so100_pickplace | best_moment_per_episode | duckdb | 1.479 (1.407-1.821) | reference |
| lerobot/svla_so100_pickplace | best_moment_per_episode | polars | 2.360 (1.983-3.017) | equal |
| lerobot/libero | (open: load into memory) | engine | 30.6 | - |
| lerobot/libero | (open: load into memory) | duckdb | 191.8 | - |
| lerobot/libero | (open: load into memory) | polars | 102.7 | - |
| lerobot/libero | episodes_per_task | engine | 0.448 (0.429-0.522) | equal |
| lerobot/libero | episodes_per_task | duckdb | 1.669 (1.490-2.403) | reference |
| lerobot/libero | episodes_per_task | polars | 0.740 (0.616-0.921) | equal |
| lerobot/libero | frames_in_window | engine | 2.674 (2.415-2.819) | equal |
| lerobot/libero | frames_in_window | duckdb | 4.564 (4.447-5.465) | reference |
| lerobot/libero | frames_in_window | polars | 2.243 (2.095-3.066) | equal |
| lerobot/libero | second_half_by_task | engine | 2.245 (2.217-2.469) | equal |
| lerobot/libero | second_half_by_task | duckdb | 7.146 (6.688-8.430) | reference |
| lerobot/libero | second_half_by_task | polars | 4.272 (3.829-6.358) | equal |
| lerobot/libero | per_task_aggregates | engine | 1.889 (1.784-1.956) | equal |
| lerobot/libero | per_task_aggregates | duckdb | 2.504 (2.342-3.161) | reference |
| lerobot/libero | per_task_aggregates | polars | 1.147 (1.103-1.285) | equal |
| lerobot/libero | long_episodes | engine | 0.567 (0.534-0.655) | equal |
| lerobot/libero | long_episodes | duckdb | 1.802 (1.675-2.265) | reference |
| lerobot/libero | long_episodes | polars | 0.308 (0.247-0.368) | equal |
| lerobot/libero | frames_join_tasks | engine | 2.053 (1.735-2.517) | equal |
| lerobot/libero | frames_join_tasks | duckdb | 3.219 (3.004-3.908) | reference |
| lerobot/libero | frames_join_tasks | polars | 10.239 (9.534-15.114) | equal |
| lerobot/libero | moment_lookup | engine | 1.092 (0.856-1.340) | equal |
| lerobot/libero | moment_lookup | duckdb | 1.196 (1.147-1.329) | reference |
| lerobot/libero | moment_lookup | polars | 0.547 (0.473-0.591) | equal |
| lerobot/libero | nearest_action_k10 | engine | 1.658 (1.256-1.781) | equal |
| lerobot/libero | nearest_action_k10 | duckdb | 5.067 (4.815-5.855) | reference |
| lerobot/libero | nearest_action_k10 | polars | 26.749 (25.611-27.759) | equal |
| lerobot/libero | nearest_action_filtered | engine | 2.256 (2.174-2.470) | equal |
| lerobot/libero | nearest_action_filtered | duckdb | 4.707 (4.582-6.462) | reference |
| lerobot/libero | nearest_action_filtered | polars | 15.468 (14.964-17.060) | equal |
| lerobot/libero | best_moment_per_episode | engine | 2.857 (2.826-2.984) | equal |
| lerobot/libero | best_moment_per_episode | duckdb | 4.196 (4.113-6.637) | reference |
| lerobot/libero | best_moment_per_episode | polars | 21.252 (20.437-22.431) | equal |

Notes:
- DuckDB's answer is the reference; ms = warm median (min-max); open = loading the three tables into memory
- Polars' mean of the float32 `timestamp` is cast to float64 first (its float32 mean differs at the 7th digit; DuckDB and the engine accumulate in float64)
- Polars' dot product is written as a sum of list.get(i) * q[i] in float64 (it has no array dot)
