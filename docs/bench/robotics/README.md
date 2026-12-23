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
| fused (`fused.py`): open, select episodes by SQL, decode, embed (the plugin's, timed apart), nearest-k by example, export | the engine end to end | LeRobot 0.7 metadata + Polars + torchcodec or PyNvVideoCodec + FAISS GPU | same episodes, frames, top-k and exported data rows (types and values) |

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

**Decode, full run, 2026-12-23, one Colab L4** (NVIDIA L4 24 GB, 12 vCPUs; engine 60a2a97; frames/s, frames left on the GPU, higher is better):

| case | omxcore | best competitor | omxcore against it | omxcore before F-269 |
| --- | --- | --- | --- | --- |
| sparse LIBERO, 35 files | 23,294 | PyNvVideoCodec 8,002 | 2.9x | 4,605 (behind) |
| dense LIBERO, 10 files | 33,487 | PyNvVideoCodec 8,045 | 4.2x | 11,327 |
| many files, LIBERO, 37 files | 18,060 | PyNvVideoCodec 3,620 | 5.0x | 4,867 |
| sparse SO-100, 1 file | 7,454 | DALI 1,687 | 4.4x | 1,992 |
| dense SO-100, 1 file | 12,067 | DALI 3,024 | 4.0x | 4,219 |

What changed (F-269): the L4 has four hardware decoders and the engine now feeds them all, several files or parts of one long file at a time; and a jump
to another keyframe no longer makes the decoder wait (AV1, which both datasets are). On a card with one decoder (RTX 3090) only the second helps: sparse LIBERO 1,040 -> 840 ms (measured with mojo/tools/decode_side.mojo, no report kept). Read it with care:

- The dense cases run at the card's ceiling, measured apart (32,223 LIBERO and 11,200 SO-100 pictures/s; 4% and 8% above it here: it is measured on other pictures of the file).
- Decoding of small pictures (LIBERO) sometimes falls to about half of these speeds for a while: measured apart, in 2 of 12 fresh processes. In those
  spells the CPU thread that makes the driver calls runs at half its speed and the card waits; sharing the calls among 2, 4 or 8 threads makes it worse, not better (F-275).
- With frames copied to the host (`engine_host`) the engine is still ahead of the best GPU tool in four of five cases, behind DALI in dense SO-100 (2,481 against 3,024).
- DALI's frames come back channels last, the others' channels first.

**Loader, full run, 2026-12-23, one Colab L4** (another VM of the same kind; engine 95ad421; a whole epoch in batches of 32, frames/s, median of 9 epochs, higher is better):

| case | omxcore | best competitor | omxcore against it | omxcore before F-276 | before F-269 |
| --- | --- | --- | --- | --- | --- |
| LIBERO in order, 36 files | 14,621 | torchcodec on the GPU 5,390 | 2.7x | 11,583 | 11,165 |
| LIBERO shuffled, 36 files | 11,518 | torchcodec on the CPU 3,055 | 3.8x | 10,409 | 4,459 |
| SO-100 in order, 1 file | 8,974 | torchcodec on the GPU 2,810 | 3.2x | 3,911 | 3,916 |
| SO-100 shuffled, 1 file | 5,586 | DALI 1,795 | 3.1x | 2,324 | 2,014 |

What changed (F-276): a batch of 32 frames from one file is now decoded in parts of 8 on the card's four decoders, where one decoder did it all.
**LIBERO in order is unsteady**: its nine epochs, all in one process, took 406 to 854 ms (11,000 to 23,400 frames/s); shuffled, 711 to 949 ms, as before F-276.
The slowest is still ahead of every rival's fastest. It is not how decoders are spread over the engines, nor that one thread makes the driver calls (F-275).
The columns before F-276 and F-269 were measured on other VMs of the same kind.
This is the most a loader can deliver: no resize, no state or action columns, and a consumer that does nothing. It is not training speed. When shuffled over
LIBERO's 36 files, two rivals do far worse than in the decode table: DALI (128 frames/s) and PyNvVideoCodec (1,773). Both are called the way their
interface allows, frame by frame or batch by batch; a tuned setup might do better.

**SQL, full run, 2026-12-23, one Colab L4** (another VM of the same kind; engine 1e1ef62, after F-271; three runs, the tables are the first, the others agree).
Every exact answer was checked equal. All times in ms, lower is better; ratios are the other tool's time over ours, above 1 we are faster,
**bold is a loss of more than 5%**.

**SQL** (warm median, tables in memory; all on the CPU: omxcore chose it too, as every table here is under the size where it takes the GPU). Against DuckDB:
ahead in all 20. Against Polars: ahead in 17, level (within 5%) in 1, **behind in 2** (it was 7 before F-271): `episodes_per_task` on SO-100, a table of 50 rows,
where parsing and planning the statement take as long as Polars' whole query (0.1 ms), and `per_task_aggregates` on LIBERO, by 0.1 ms.

| data | query | omxcore | DuckDB | ratio | Polars | ratio |
| --- | --- | --- | --- | --- | --- | --- |
| SO-100 | episodes_per_task | 0.196 | 1.165 | 5.94x | 0.095 | **0.48x** |
| SO-100 | frames_in_window | 0.574 | 1.681 | 2.93x | 0.845 | 1.47x |
| SO-100 | second_half_by_task | 0.590 | 2.862 | 4.85x | 0.849 | 1.44x |
| SO-100 | per_task_aggregates | 0.445 | 1.332 | 2.99x | 0.574 | 1.29x |
| SO-100 | long_episodes | 0.151 | 1.759 | 11.65x | 0.255 | 1.69x |
| SO-100 | frames_join_tasks | 0.518 | 1.871 | 3.61x | 0.562 | 1.08x |
| SO-100 | moment_lookup | 0.241 | 1.042 | 4.32x | 0.295 | 1.22x |
| SO-100 | nearest_action_k10 | 0.372 | 2.374 | 6.38x | 1.996 | 5.37x |
| SO-100 | nearest_action_filtered | 0.465 | 2.144 | 4.61x | 1.331 | 2.86x |
| SO-100 | best_moment_per_episode | 0.348 | 1.510 | 4.34x | 2.055 | 5.91x |
| LIBERO | episodes_per_task | 0.258 | 1.746 | 6.77x | 0.767 | 2.97x |
| LIBERO | frames_in_window | 2.120 | 4.602 | 2.17x | 2.645 | 1.25x |
| LIBERO | second_half_by_task | 1.518 | 7.263 | 4.78x | 4.447 | 2.93x |
| LIBERO | per_task_aggregates | 1.264 | 2.576 | 2.04x | 1.154 | **0.91x** |
| LIBERO | long_episodes | 0.191 | 1.878 | 9.83x | 0.284 | 1.49x |
| LIBERO | frames_join_tasks | 1.282 | 3.374 | 2.63x | 10.8 | 8.42x |
| LIBERO | moment_lookup | 0.525 | 1.170 | 2.23x | 0.544 | 1.04x |
| LIBERO | nearest_action_k10 | 1.010 | 5.425 | 5.37x | 26.8 | 26.54x |
| LIBERO | nearest_action_filtered | 1.632 | 4.794 | 2.94x | 15.8 | 9.70x |
| LIBERO | best_moment_per_episode | 2.192 | 4.475 | 2.04x | 21.6 | 9.85x |

Two things about Polars: it has no dot product for these columns, so the three vector queries, where we lead most, are written as a sum over list
elements; and its queries are plans built before the clock, where DuckDB and omxcore parse SQL text each time and hand back an Arrow table.

**Loading the tables into memory we lost in this race**: LIBERO (377 data files) 233 ms against Polars' 111 and DuckDB's 194, SO-100 46 against 23 and 38.
The cause was the reading of vector columns, a value at a time (F-284). It is fixed since and not raced again
yet: on the RTX 3090 PC held to 6 cores our own time went from 121 to 57 ms on LIBERO (medians of 3 fresh processes, no report kept).

**Search, raced again the same day after F-270** (engine 22f8b6e, a fourth VM of the same kind; exact top 10, one query at a time; k = 100 is in the reports).
The first race lost 27 of 28 GPU cases to the faster of torch and FAISS. Now: **ahead of torch in 20 of 28, within 5% in 6 more, and 20% and 16% slower in 2**
(1M x 64, k = 100, without a filter and with the 50% one); ahead of FAISS in 13 of 28; ahead of both in 8. `search-gpu.md` is the race after this one (2026-12-23, engine 1e1ef62, the same picture), `search.md` the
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
- Asked through SQL, a filtered GPU search took 1.4 to 4.2 times the native call then. After F-273 (`search-gpu.md`, raced again 2026-12-23): 0.7 to 1.1 times on
  1M and 10M rows, and on the 29k pool still 2.2 to 3.6 times, 0.2 to 0.5 ms that a statement costs whatever the size.
- Building our GPU index takes 0.7 to 2.0 times torch's setup (up to 7.2 times before). It is outside the query times.
- LanceDB runs on the CPU, from local files already in memory. Its exact search is slower than ours everywhere. Its approximate index is faster in one pool (10M x 64 without a filter, 8.4 against
  10.1 ms) but returned 21% of the true top 10 there, looking at 32 of about 3,162 partitions: random vectors have no clusters, the worst case for such an index.
- The 1M and 10M pools are random vectors; only the 29k pool is real data: 1,851 episodes, 8.3 hours of robot video from four datasets. 10M x 768 was not run (30.7 GB, more than the card has).

**The whole flow, 2026-12-23** (engine 60a2a97; ms; open, select, decode, search, export; the embedding model is a plugin, every side pays the same for it
and it is left out). The rival is LeRobot + Polars + FAISS with one of two decoders:

| data | omxcore | rival with torchcodec | rival with PyNvVideoCodec | against the better one | our decode alone | the rest, ours against theirs |
| --- | --- | --- | --- | --- | --- | --- |
| SO-100 | 264 | 528 | 586 | 2.0x | 216 | 48 against 83 |
| LIBERO | 1,692 | 6,000 | 2,838 | 1.7x | 1,649 | 43 against 328 |

Decode is most of the time on every side, so this is mostly the decode result ("the rest" is the total less decode). Read it with care:

- Every run opens its files and decoders afresh, except that PyNvVideoCodec's decoder object is kept, in its favour (making one takes about 2 s).
- Our LIBERO decode varies from 1,266 to 2,340 ms between runs of the same work (the slow spells of F-275). The slowest is still ahead of
  the rival's fastest (2,425).
- The stack's export opens the dataset's metadata again inside the timed stage and is our own reference exporter in Python, not a tuned tool. That
  is part of the 19 against 309 ms on LIBERO.
- The vectors stay on the GPU, but the example's group mean goes to the host and back as the query.
- Opening LIBERO is slower with us (20.8 against 11.1 and 11.3 ms).

### What these numbers support

- Ahead: decode (5 of 5), the loader (4 of 4), the whole flow against both stacks (2 of 2), SQL against DuckDB (20 of 20), exact search on the CPU (28 of 28).
- Level with torch or ahead in 26 of 28 GPU searches; behind FAISS where it has an index prepared for the filter, and in most searches by example.
- Behind: small SQL queries against Polars.
- So "fastest for robot data" is not a claim we can make today. One card (L4), one run a case set, one VM an area: ratios within about 5% are level.
