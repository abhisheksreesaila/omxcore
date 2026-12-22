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

One area: `python scripts/bench/robotics/<decode|search|sql|fused>.py [--quick] [--tools a,b] [--repeats n]`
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
| decode (`decode.py`): 1 frame every 0.5 s over many episodes, dense runs, one episode from each of many files; LIBERO 256x256 and SO-100 640x480 AV1 | `Dataset.frames_device` (NVDEC from Mojo, frames stay on the GPU) and `frames_at` (to the host) | DALI 2.4 `readers.video` (GPU, NVDEC; `decoders.video` as an extra tool), torchcodec 0.17 CUDA (NVDEC backend; exact and approximate seek), PyAV 15 / libdav1d (CPU, files in parallel) | every frame within 3/255 mean absolute difference of the engine's |
| search (`search.py`): exact top-k, k 10 / 100, no filter / 10% / 50%, by-example group mean; 30k x 768 real, 1M x 768, 1M x 64, 10M x 64 random unit vectors | native `VectorIndex` (GPU and CPU) and SQL nearest-k (`sql_probe`, DeviceTable attached) | FAISS 1.14 GpuIndexFlatIP and IndexFlatIP, torch matmul + topk, LanceDB 0.41 flat (exact); LanceDB IVF_FLAT reported separately as approximate with recall | k distinct ids passing the filter whose exact float64 scores match the exact top-k within 2e-5 |
| SQL (`sql.py`): 10 queries over episodes / frames / tasks (group by task, time windows, frames x episodes join, aggregates, moment lookup, nearest-k over `action`, best moment per episode) | `Dataset.sql` (omx_dataset_sql) | DuckDB 1.5 (in-memory tables), Polars 1.34 (expressions over in-memory frames) | rows equal to DuckDB's (floats 1e-9 relative; nearest-k by score) |
| fused (`fused.py`): open, select episodes by SQL, decode, embed (the plugin's, timed apart), nearest-k by example, export | the engine end to end | LeRobot 0.7 metadata + Polars + torchcodec + FAISS GPU | same episodes, frames, top-k and exported Parquet bytes |

Fairness choices (each in `docs/goals/engine-world-class/decisions.md`, D-W232-*): mid-frame sample times; DALI through its
file reader (its in-memory decoder decodes each file from the start per call); FAISS GPU filters through an index per
filter built ahead (its GPU flat index silently ignores ID selectors); the engine's search filter given as a ready
bitmap, as FAISS's selector is; FAISS GPU resources and the engine's GPU context both kept for the process; Polars'
float32 mean cast to float64; export is the same Python code in both fused stacks until F-229 lands. Not run: 10M x 768
(30.7 GB, past the 3090's memory for any exact GPU index).

## Engine API gaps the harness found

- SQL over an arbitrary in-memory table or Parquet file is reachable only through the Mojo API or the `sql_probe` tool:
  the C library's SQL is the LeRobot dataset's three tables (`omx_dataset_sql`), so SQL nearest-k over generated vectors
  runs as a separate process timed by the engine's own per-statement clock.
- No group-mean unit in SQL (only `max(dot(v, ?)) ... GROUP BY`); by-example search is the native index only.
- A VECTOR column cannot be aggregated or indexed in SQL (`avg("observation.state"[1])`, `avg(action)` are refused).
- `VectorIndex.add_rows` takes host memory only: vectors embedded on the GPU go to the host and back (fused flow).
- `omx_dataset_open` reads every data file into the frames table: LIBERO's 377 files cost ~260 ms before an
  episodes-only question can run, where LeRobot's metadata opens in ~7 ms (fused flow, LIBERO).

## Results

`decode.md`, `search.md`, `sql.md`, `fused.md` and `summary.md` from the full run (`*-quick.md` from the correctness runs).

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

**Loader, full run, 2026-12-22, one Colab L4** (another VM of the same kind; engine 489f491, the same engine code; a whole epoch in batches of 32,
frames/s, higher is better):

| case | omxcore | best competitor | omxcore against it |
| --- | --- | --- | --- |
| LIBERO in order, 36 files | 11,165 | DALI 5,386 | 2.07x |
| LIBERO shuffled, 36 files | 4,459 | torchcodec on the CPU 3,045 | 1.46x |
| SO-100 in order, 1 file | 3,916 | DALI 2,899 | 1.35x |
| SO-100 shuffled, 1 file | 2,014 | DALI 1,801 | 1.12x |
