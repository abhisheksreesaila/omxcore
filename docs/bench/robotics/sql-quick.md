# F-232 sql (quick: small sizes, correctness first; times are not for publication)

Run 2026-11-14 01:13:11 on NVIDIA GeForce RTX 3090, 24576 MiB, 615.78.08, 4, 16; engine ec196a6 (lib 39e2efc0f939).

Machine before: load [8.43, 7.86, 8.45], GPU 0, 53, 24576, 45, 210, 21.21, GPU processes ['3163, voxtype-osd-gtk4, 6 MiB', '3517, 1password, 6 MiB', '13476, chromium, 6 MiB']; quiet: load average 8.43 > 2.0.
Machine after: load [9.76, 8.15, 8.54], GPU 0, 53, 24576, 44, 210, 20.53.

Versions: numpy 2.2.6, pyarrow 26.0.1, torch 2.15.0+cu132, torchcodec 0.17.0+cu130, av 15.1.0, nvidia.dali 2.4.0, faiss 1.14.1, lancedb 0.41.0, duckdb 1.5.6, polars 1.34.0, lerobot 0.7.0, torch.cuda 13.2

| dataset | query | tool | ms median (min-max) | check |
|---|---|---|---|---|
| lerobot/svla_so100_pickplace | (open: load into memory) | engine | 23.9 | - |
| lerobot/svla_so100_pickplace | (open: load into memory) | duckdb | 23.5 | - |
| lerobot/svla_so100_pickplace | (open: load into memory) | polars | 28.2 | - |
| lerobot/svla_so100_pickplace | episodes_per_task | engine | 0.126 (0.118-0.128) | equal |
| lerobot/svla_so100_pickplace | episodes_per_task | duckdb | 1.190 (0.787-1.265) | reference |
| lerobot/svla_so100_pickplace | episodes_per_task | polars | 0.080 (0.069-0.091) | equal |
| lerobot/svla_so100_pickplace | frames_in_window | engine | 0.273 (0.268-0.281) | equal |
| lerobot/svla_so100_pickplace | frames_in_window | duckdb | 0.932 (0.901-0.996) | reference |
| lerobot/svla_so100_pickplace | frames_in_window | polars | 0.838 (0.799-0.928) | equal |
| lerobot/svla_so100_pickplace | second_half_by_task | engine | 0.361 (0.356-0.373) | equal |
| lerobot/svla_so100_pickplace | second_half_by_task | duckdb | 2.146 (1.605-2.270) | reference |
| lerobot/svla_so100_pickplace | second_half_by_task | polars | 0.720 (0.716-0.823) | equal |
| lerobot/svla_so100_pickplace | per_task_aggregates | engine | 0.206 (0.202-0.207) | equal |
| lerobot/svla_so100_pickplace | per_task_aggregates | duckdb | 0.729 (0.691-0.748) | reference |
| lerobot/svla_so100_pickplace | per_task_aggregates | polars | 0.575 (0.535-0.607) | equal |
| lerobot/svla_so100_pickplace | long_episodes | engine | 0.152 (0.150-0.156) | equal |
| lerobot/svla_so100_pickplace | long_episodes | duckdb | 0.858 (0.790-0.907) | reference |
| lerobot/svla_so100_pickplace | long_episodes | polars | 0.188 (0.181-0.212) | equal |
| lerobot/svla_so100_pickplace | frames_join_tasks | engine | 0.283 (0.279-0.288) | equal |
| lerobot/svla_so100_pickplace | frames_join_tasks | duckdb | 0.993 (0.946-1.058) | reference |
| lerobot/svla_so100_pickplace | frames_join_tasks | polars | 0.744 (0.671-0.771) | equal |
| lerobot/svla_so100_pickplace | moment_lookup | engine | 0.131 (0.127-0.140) | equal |
| lerobot/svla_so100_pickplace | moment_lookup | duckdb | 0.511 (0.447-0.531) | reference |
| lerobot/svla_so100_pickplace | moment_lookup | polars | 0.422 (0.394-0.429) | equal |
| lerobot/svla_so100_pickplace | nearest_action_k10 | engine | 0.212 (0.200-0.213) | equal |
| lerobot/svla_so100_pickplace | nearest_action_k10 | duckdb | 1.375 (1.283-1.399) | reference |
| lerobot/svla_so100_pickplace | nearest_action_k10 | polars | 1.309 (1.075-1.398) | equal |
| lerobot/svla_so100_pickplace | nearest_action_filtered | engine | 0.276 (0.259-0.299) | equal |
| lerobot/svla_so100_pickplace | nearest_action_filtered | duckdb | 1.136 (1.051-1.275) | reference |
| lerobot/svla_so100_pickplace | nearest_action_filtered | polars | 1.528 (1.113-1.664) | equal |
| lerobot/svla_so100_pickplace | best_moment_per_episode | engine | 0.189 (0.179-0.193) | equal |
| lerobot/svla_so100_pickplace | best_moment_per_episode | duckdb | 0.873 (0.837-0.940) | reference |
| lerobot/svla_so100_pickplace | best_moment_per_episode | polars | 1.036 (0.985-1.200) | equal |
| lerobot/libero | (open: load into memory) | engine | 337.8 | - |
| lerobot/libero | (open: load into memory) | duckdb | 131.5 | - |
| lerobot/libero | (open: load into memory) | polars | 176.8 | - |
| lerobot/libero | episodes_per_task | engine | 0.172 (0.171-0.179) | equal |
| lerobot/libero | episodes_per_task | duckdb | 1.901 (1.528-2.774) | reference |
| lerobot/libero | episodes_per_task | polars | 0.706 (0.656-0.707) | equal |
| lerobot/libero | frames_in_window | engine | 1.376 (1.300-1.497) | equal |
| lerobot/libero | frames_in_window | duckdb | 3.054 (3.014-3.176) | reference |
| lerobot/libero | frames_in_window | polars | 23.642 (15.254-24.316) | equal |
| lerobot/libero | second_half_by_task | engine | 1.313 (1.245-1.818) | equal |
| lerobot/libero | second_half_by_task | duckdb | 4.902 (4.891-5.518) | reference |
| lerobot/libero | second_half_by_task | polars | 22.765 (19.257-23.248) | equal |
| lerobot/libero | per_task_aggregates | engine | 1.152 (0.975-1.191) | equal |
| lerobot/libero | per_task_aggregates | duckdb | 2.618 (2.582-2.627) | reference |
| lerobot/libero | per_task_aggregates | polars | 27.415 (26.228-30.932) | equal |
| lerobot/libero | long_episodes | engine | 0.333 (0.270-0.348) | equal |
| lerobot/libero | long_episodes | duckdb | 1.768 (1.689-1.885) | reference |
| lerobot/libero | long_episodes | polars | 0.495 (0.256-1.688) | equal |
| lerobot/libero | frames_join_tasks | engine | 1.431 (1.419-1.793) | equal |
| lerobot/libero | frames_join_tasks | duckdb | 2.812 (2.800-3.867) | reference |
| lerobot/libero | frames_join_tasks | polars | 15.336 (14.168-18.797) | equal |
| lerobot/libero | moment_lookup | engine | 0.732 (0.689-0.820) | equal |
| lerobot/libero | moment_lookup | duckdb | 0.882 (0.855-0.883) | reference |
| lerobot/libero | moment_lookup | polars | 21.139 (18.400-26.498) | equal |
| lerobot/libero | nearest_action_k10 | engine | 0.943 (0.877-1.131) | equal |
| lerobot/libero | nearest_action_k10 | duckdb | 3.064 (2.943-4.046) | reference |
| lerobot/libero | nearest_action_k10 | polars | 75.143 (73.994-80.065) | equal |
| lerobot/libero | nearest_action_filtered | engine | 1.689 (1.491-1.922) | equal |
| lerobot/libero | nearest_action_filtered | duckdb | 2.793 (2.671-3.077) | reference |
| lerobot/libero | nearest_action_filtered | polars | 58.632 (46.566-68.621) | equal |
| lerobot/libero | best_moment_per_episode | engine | 1.191 (1.111-1.484) | equal |
| lerobot/libero | best_moment_per_episode | duckdb | 2.380 (2.330-2.565) | reference |
| lerobot/libero | best_moment_per_episode | polars | 68.078 (36.798-79.450) | equal |

Notes:
- DuckDB's answer is the reference; ms = warm median (min-max); open = loading the three tables into memory
- Polars' mean of the float32 `timestamp` is cast to float64 first (its float32 mean differs at the 7th digit; DuckDB and the engine accumulate in float64)
- Polars' dot product is written as a sum of list.get(i) * q[i] in float64 (it has no array dot)
- engine refuses `SELECT episode_index, avg("observation.state"[1]) FROM frames GROUP BY episode_index`: OMX_E_ARG: SQL error at line 1, column 46: unexpected character `[`
- engine refuses `SELECT episode_index, avg(action) FROM frames GROUP BY episode_index`: OMX_E_ARG: SQL error at line 1, column 27: column `action` is a VECTOR: SQL reads it only as nearest-k, `ORDER BY dot(action, ?) DESC LIMIT k` with the query vector as a parameter (docs/omxcore-mojo-api.md, Vectors); name the other columns instead of `*`
