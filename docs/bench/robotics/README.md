# Robot data, head to head (F-232)

The engine (omxcore's native robot-data primitives through its C library) against the strongest specialists, on the
same GPU and the same data, with answers checked equal before any time counts. "Fastest" is claimed only
where these numbers say so.

## Run it

```bash
pixi run bash scripts/build_robot_capi.sh                                       # build/libomxcore_robot.so
pixi run bash scripts/mojo_build.sh mojo/tools/sql_probe.mojo build/sql_probe   # SQL nearest-k over any Parquet
pixi run -e robotics python scripts/bench/robotics/run_all.py --quick           # small sizes, every answer checked
pixi run -e robotics python scripts/bench/robotics/run_all.py --require-quiet   # the full suite, for publication
```

One area: `python scripts/bench/robotics/<decode|loader|search|sql|fused>.py [--quick] [--tools a,b] [--repeats n]`
(`search.py --sizes=pool30k,rand1m_768`). `F232_GPU` picks the physical GPU (default 0), `F232_CACHE` the scratch folder
(default `~/.cache/f232-bench`: generated vectors, Lance tables, answers, exports; nothing generated goes in the repo).
Data: the LeRobot datasets in `~/.cache/huggingface/hub` (lerobot/libero, lerobot/svla_so100_pickplace) and the 29,124-moment
pool `build/robotics/index.parquet` (a worktree falls back to the main checkout's).

`--require-quiet` refuses to start an area while another process computes on the GPU, its utilisation is above 5% or the
load average is above 2; every report records the machine's load before and after, versions and hardware. Numbers in a
`*-quick.md` file come from small sizes and usually a busy machine: correctness evidence, not results.

## What is compared

Every tool runs in its own process (its own GPU memory), warmed up, then timed over repeated runs (median, min-max, IQR
and every run in the JSON). The parent compares answers first; a tool whose answer differs gets no time, only the reason.

| area | engine | competitors | equal means |
| --- | --- | --- | --- |
| decode (`decode.py`): 1 frame every 0.5 s over many episodes, dense runs, one episode from each of many files; LIBERO 256x256 and SO-100 640x480 AV1 | `Dataset.frames_device` (NVDEC from Mojo, frames stay on the GPU) and `frames_at` (to the host) | DALI 2.4 `readers.video` (GPU, NVDEC; `decoders.video` as an extra tool), torchcodec 0.17 CUDA (NVDEC backend; exact and approximate seek), PyNvVideoCodec 3.0 (NVDEC, a decode thread a file; and its SimpleDecoder), PyAV 15 / libdav1d (CPU, files in parallel) | every frame within 3/255 mean absolute difference of the engine's |
| loader (`loader.py`): a whole epoch in batches of 32, in order and shuffled; LIBERO and SO-100 | the engine's loader (F-251), float32 on the GPU | DALI 2.4 (our order, and its own shuffle), torchcodec 0.17 (GPU; CPU in a torch DataLoader), PyNvVideoCodec 3.0 | as decode |
| search (`search.py`): exact top-k, k 10 / 100, no filter / 10% / 50%, by-example group mean; 30k x 768 real, 1M x 768, 1M x 64, 10M x 64 random unit vectors | native `VectorIndex` (GPU and CPU) and SQL nearest-k (`sql_probe`, DeviceTable attached) | FAISS 1.14 GpuIndexFlatIP and IndexFlatIP, torch matmul + topk, LanceDB 0.41 flat (exact); LanceDB IVF_FLAT reported separately as approximate with recall | k distinct ids passing the filter whose exact float64 scores match the exact top-k within 2e-5 |
| SQL (`sql.py`): 10 queries over episodes / frames / tasks (group by task, time windows, frames x episodes join, aggregates, moment lookup, nearest-k over `action`, best moment per episode) | `Dataset.sql` (omx_dataset_sql) | DuckDB 1.5 (in-memory tables), Polars 1.34 (expressions over in-memory frames) | rows equal to DuckDB's (floats 1e-9 relative; nearest-k by score) |
| fused (`fused.py`): open, select episodes by SQL, decode, embed (the plugin's, timed apart), nearest-k by example, export | the engine end to end | LeRobot 0.7 metadata + Polars + torchcodec + FAISS GPU | same episodes, frames, top-k and exported data rows (types and values) |

Fairness choices (each in `docs/goals/engine-world-class/decisions.md`, D-W232-*): mid-frame sample times; DALI through its
file reader (its in-memory decoder decodes each file from the start per call); FAISS GPU filters through an index per
filter built ahead (its GPU flat index silently ignores ID selectors); the engine's search filter given as a ready
bitmap, as FAISS's selector is; FAISS GPU resources and the engine's GPU context both kept for the process; Polars'
float32 mean cast to float64; export is the engine's own (F-229) against the reference Python exporter. Not run: 10M x 768
(30.7 GB, past a 24 GB card for any exact GPU index).

## Engine API gaps the harness found

All closed since: SQL over any table or file from C, group means and vector aggregates in SQL, vectors handed over from GPU memory (F-245), and
opening a dataset without reading its data files (F-244).

## Results

`decode.md`, `loader.md`, `search.md`, `search-gpu.md`, `sql.md` and `fused.md` from the full runs (`*-quick.md` from the correctness runs).

**Decode, full run, 2026-12-22, one Colab L4** (NVIDIA L4 24 GB, 12 vCPUs; engine 82216fb; frames/s, frames left on the GPU, higher is better):

| case | omxcore | best competitor | omxcore against it |
| --- | --- | --- | --- |
| sparse LIBERO, 35 files | 4,605 | PyNvVideoCodec 8,147 | **0.57x (a loss, F-269)** |
| dense LIBERO, 10 files | 11,327 | PyNvVideoCodec 7,746 | 1.46x |
| many files, LIBERO, 37 files | 4,867 | PyNvVideoCodec 3,521 | 1.38x |
| sparse SO-100, 1 file | 1,992 | torchcodec (approximate seek) 1,678 | 1.19x |
| dense SO-100, 1 file | 4,219 | DALI 3,010 | 1.40x |

With frames copied to the host (`engine_host`) the engine is slower than the best tool that leaves them on the GPU in every case but one
(many files). The L4 can decode 32,228 LIBERO pictures/s with four sessions; the engine uses one at a time (F-269), so its best case is 35% of that.
The SO-100 file's ceiling is 11,161 pictures/s with eight sessions and 4,338 with one: dense SO-100 is at 38% of the first and 97% of the second.
DALI's frames come back channels last, the others' channels first.

**Loader, full run, 2026-12-22, one Colab L4** (another VM of the same kind; engine 489f491, the same engine code; a whole epoch in batches of 32,
frames/s, higher is better):

| case | omxcore | best competitor | omxcore against it |
| --- | --- | --- | --- |
| LIBERO in order, 36 files | 11,165 | DALI 5,386 | 2.07x |
| LIBERO shuffled, 36 files | 4,459 | torchcodec on the CPU 3,045 | 1.46x |
| SO-100 in order, 1 file | 3,916 | DALI 2,899 | 1.35x |
| SO-100 shuffled, 1 file | 2,014 | DALI 1,801 | 1.12x |

This is the most a loader can deliver: no resize, no state or action columns, and a consumer that does nothing. It is not training speed. When shuffled over
LIBERO's 36 files, two rivals do far worse than in the decode table: DALI (133 frames/s) and PyNvVideoCodec (1,775). Both are called the way their
interface allows, frame by frame or batch by batch; a tuned setup might do better.

**SQL and the whole flow, full run, 2026-12-22, one Colab L4** (a third VM of the same kind; engine 9938415, the same engine code).
Every exact answer was checked equal. All times in ms, lower is better; ratios are the other tool's time over ours, above 1 we are faster,
**bold is a loss of more than 5%**.

**SQL** (warm median, tables in memory; DuckDB and Polars on the CPU, omxcore left to choose the device, and the report does not record its choice). Against DuckDB: ahead in all 20. Against Polars: ahead in 10, level (within 1%) in 3,
**behind in 7** (F-271): the smallest group-bys, lookups and time windows. The heaviest ones go the other way (nearest-k, joins, best moment).

| data | query | omxcore | DuckDB | ratio | Polars | ratio |
| --- | --- | --- | --- | --- | --- | --- |
| SO-100 | episodes_per_task | 0.325 | 1.205 | 3.71x | 0.092 | **0.28x** |
| SO-100 | frames_in_window | 0.793 | 1.707 | 2.15x | 0.793 | 1.00x |
| SO-100 | second_half_by_task | 0.733 | 2.804 | 3.83x | 0.800 | 1.09x |
| SO-100 | per_task_aggregates | 0.564 | 1.285 | 2.28x | 0.561 | 1.00x |
| SO-100 | long_episodes | 0.436 | 1.705 | 3.91x | 0.281 | **0.65x** |
| SO-100 | frames_join_tasks | 0.542 | 1.786 | 3.29x | 0.545 | 1.01x |
| SO-100 | moment_lookup | 0.392 | 0.989 | 2.52x | 0.298 | **0.76x** |
| SO-100 | nearest_action_k10 | 0.577 | 2.266 | 3.93x | 1.981 | 3.43x |
| SO-100 | nearest_action_filtered | 0.668 | 2.055 | 3.08x | 1.345 | 2.01x |
| SO-100 | best_moment_per_episode | 0.526 | 1.479 | 2.81x | 2.360 | 4.49x |
| LIBERO | episodes_per_task | 0.448 | 1.669 | 3.73x | 0.740 | 1.65x |
| LIBERO | frames_in_window | 2.674 | 4.564 | 1.71x | 2.243 | **0.84x** |
| LIBERO | second_half_by_task | 2.245 | 7.146 | 3.18x | 4.272 | 1.90x |
| LIBERO | per_task_aggregates | 1.889 | 2.504 | 1.33x | 1.147 | **0.61x** |
| LIBERO | long_episodes | 0.567 | 1.802 | 3.18x | 0.308 | **0.54x** |
| LIBERO | frames_join_tasks | 2.053 | 3.219 | 1.57x | 10.2 | 4.99x |
| LIBERO | moment_lookup | 1.092 | 1.196 | 1.10x | 0.547 | **0.50x** |
| LIBERO | nearest_action_k10 | 1.658 | 5.067 | 3.06x | 26.7 | 16.13x |
| LIBERO | nearest_action_filtered | 2.256 | 4.707 | 2.09x | 15.5 | 6.86x |
| LIBERO | best_moment_per_episode | 2.857 | 4.196 | 1.47x | 21.3 | 7.44x |

Two things about Polars: it has no dot product for these columns, so the three vector queries, where we lead most, are written as a sum over list
elements; and its queries are plans built before the clock, where DuckDB and omxcore parse SQL text each time and hand back an Arrow table.

The `open` rows in `sql.md` do not compare like with like: DuckDB and Polars load all three tables there, omxcore reads the frames when the first query
needs them (F-244), before its timed runs.

**Search, raced again the same day after F-270** (engine 22f8b6e, a fourth VM of the same kind; exact top 10, one query at a time; k = 100 is in the reports).
The first race lost 27 of 28 GPU cases to the faster of torch and FAISS. Now: **ahead of torch in 20 of 28, within 5% in 6 more, and 20% and 16% slower in 2**
(1M x 64, k = 100, without a filter and with the 50% one); ahead of FAISS in 13 of 28; ahead of both in 8. `search-gpu.md` is this race, `search.md` the
first one, which also has LanceDB and FAISS on the CPU (not raced again).

| pool, case | omxcore GPU, before | omxcore GPU | torch GPU | ratio | FAISS GPU | ratio | omxcore CPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 29k x 768 (real), no filter | 0.521 | 0.522 | 0.507 | 0.97x | 0.482 | **0.92x** | 6.858 |
| 29k x 768 (real), filter keeps 50% | 0.537 | 0.220 | 0.513 | 2.33x | 0.115 | **0.52x** | 3.775 |
| 29k x 768 (real), filter keeps 10% | 0.536 | 0.186 | 0.514 | 2.76x | 0.075 | **0.40x** | 0.621 |
| 29k x 768 (real), by example | 0.124 | 0.124 | 0.163 | 1.31x | 0.093 | **0.75x** | 0.283 |
| 1M x 64, no filter | 1.479 | 1.212 | 1.204 | 0.99x | 2.905 | 2.40x | 4.396 |
| 1M x 64, filter keeps 50% | 2.053 | 1.196 | 1.239 | 1.04x | 1.483 | 1.24x | 4.672 |
| 1M x 64, filter keeps 10% | 2.066 | 0.838 | 1.238 | 1.48x | 0.247 | **0.29x** | 2.163 |
| 1M x 64, by example | 0.166 | 0.166 | 0.179 | 1.07x | 0.090 | **0.54x** | 0.139 |
| 1M x 768, no filter | 12.8 | 12.4 | 12.1 | 0.97x | 14.9 | 1.19x | 49.3 |
| 1M x 768, filter keeps 50% | 13.1 | 6.777 | 12.2 | 1.79x | 7.454 | 1.10x | 29.3 |
| 1M x 768, filter keeps 10% | 13.2 | 1.908 | 12.1 | 6.36x | 1.536 | **0.81x** | 7.753 |
| 1M x 768, by example | 0.198 | 0.190 | 0.187 | 0.99x | 0.107 | **0.56x** | 1.568 |
| 10M x 64, no filter | 13.4 | 10.1 | 10.6 | 1.05x | 29.0 | 2.88x | 41.4 |
| 10M x 64, filter keeps 50% | 18.8 | 9.789 | 10.8 | 1.11x | 14.6 | 1.49x | 43.0 |
| 10M x 64, filter keeps 10% | 18.7 | 7.163 | 10.8 | 1.51x | 2.887 | **0.40x** | 21.4 |
| 10M x 64, by example | 0.201 | 0.210 | 0.266 | 1.27x | 0.248 | 1.18x | 0.470 |

- With a filter, FAISS searches an index of only the matching rows, built before the clock starts: its GPU index has no per-query filter. That suits a
  filter known in advance, and it is why FAISS leads when few rows pass. torch scores every row and applies a mask already on the GPU. We take a new
  bitmap from the host with each query and skip the rows it rules out.
- By example (ranking episodes by their mean vector) FAISS leads on the three smaller pools, by 0.03 to 0.08 ms.
- The two losses to torch come from a size rule (from how many scores on a shortcut replaces a full sort) measured on an RTX 3090. The L4 would switch
  earlier: with the shortcut on, the same two cases were 6% and 2% slower than torch in a race an hour before (engine 6f32912; its tables are not kept here).
- On the CPU we were ahead of FAISS in all 28 cases of the first race, 1.1 to 6.8 times. Our CPU path beats our GPU path in one case (by example, 1M x 64).
- Asked through SQL, a filtered GPU search costs 1.4 to 4.2 times the native call (F-273): the WHERE runs on the CPU for every query.
- Building our GPU index takes 0.7 to 2.0 times torch's setup (up to 7.2 times before). It is outside the query times.
- LanceDB runs on the CPU, from local files already in memory. Its exact search is slower than ours everywhere. Its approximate index is faster in one pool (10M x 64 without a filter, 8.4 against
  10.1 ms) but returned 21% of the true top 10 there, looking at 32 of about 3,162 partitions: random vectors have no clusters, the worst case for such an index.
- The 1M and 10M pools are random vectors; only the 29k pool is real data: 1,851 episodes, 8.3 hours of robot video from four datasets. 10M x 768 was not run (30.7 GB, more than the card has).

**The whole flow** (open, select, decode, search, export; the embedding model is a plugin, both sides pay the same for it and it is left out):

| data | omxcore | LeRobot + Polars + torchcodec + FAISS | ratio | decode alone | the rest |
| --- | --- | --- | --- | --- | --- |
| SO-100 | 446 | 520 | 1.16x | 398 against 440 | 48 against 80 |
| LIBERO | 4,252 | 6,060 | 1.43x | 4,209 against 5,735 | 43 against 325 |

Decode is 85% to 99% of the time on both sides, so this result is mostly the decode result ("the rest" is the total less decode). Read it with care:

- **The other stack decodes with torchcodec, not with the fastest decoder.** PyNvVideoCodec beats both sides on warm sparse LIBERO reads (8,147 frames/s, ours
  4,605, torchcodec 3,518). Every run here opens its decoders afresh and then
  decodes far more frames than that case (20,573 on LIBERO); a stack built on PyNvVideoCodec has not been timed, so which way it would go is not known (F-269).
- The stack's export opens the dataset's metadata again inside the timed stage and is our own reference exporter in Python, not a tuned tool. That
  is part of the 19 against 309 ms on LIBERO.
- The vectors stay on the GPU, but the example's group mean goes to the host and back as the query.
- Opening LIBERO is slower with us (20.8 against 11.2 ms).

### What these numbers support

- Ahead: the loader (4 of 4), the whole flow against a torchcodec stack (2 of 2), decode except the large sparse read (sparse LIBERO, 4 of 5), SQL against DuckDB (20 of 20), exact search on the CPU (28 of 28).
- Level with torch or ahead in 26 of 28 GPU searches; behind FAISS where it has an index prepared for the filter, and in most searches by example.
- Behind: the large sparse decode, small SQL queries against Polars.
- So "fastest for robot data" is not a claim we can make today. One card (L4), one run a case set, four VMs: ratios within about 5% are level.
