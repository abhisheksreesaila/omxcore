# Multimodal data for robotics: what the engine should become

Research for Om Explorer's compute engine. Written 2026-11-12.
Sources are primary (specs, docs, papers) unless marked *(secondary)*. Numbers are the sources' own; none were re-measured here. Rough arithmetic is marked *(estimate)*.

**The question:** mxframe is a relational engine (columns of numbers, decimals, dates, dictionary text). Robotics data is many time-stamped streams of very different widths, where the biggest bytes (video) live in compressed files. Bolting a `BLOB` column onto the current engine would hold the bytes. It would not make the engine good at this data. This note covers what the data looks like, what other systems do, what the GPU can decode, and a first slice to build.

## 1. What the data looks like

### Containers on disk

| Format | Layout | Time | Where the big bytes go |
| --- | --- | --- | --- |
| **MCAP** (ROS 2 default since Iron) | Row-oriented log of `Message` records grouped into compressed `Chunk`s (zstd or lz4). Each message points to a `Channel` (topic, `message_encoding`, metadata), which points to a `Schema` (name, encoding, data) embedded in the file. | Each message has `log_time` and `publish_time`, uint64 nanoseconds from an epoch the writer picks (Unix or boot time). | Inside the message bytes: a raw `sensor_msgs/Image` is the whole frame. |
| **LeRobot v3** | `data/*.parquet`: one row per frame (state, action, timestamp, indices), many episodes per file. `videos/<camera>/*.mp4`: one MP4 per camera per shard, many episodes concatenated. `meta/episodes/*.parquet`: per-episode lengths, tasks and offsets into the shared files. `meta/info.json`: features, shapes, dtypes, fps. | `timestamp` (seconds) per frame row, at a fixed fps. | MP4, referenced by episode offsets and timestamps. |
| **RLDS** (Open X-Embodiment, DROID's training copy) | TFRecord files of episodes, each a sequence of steps (`observation`, `action`, `reward`, `is_first`, `is_last`, `language_instruction`...). | Implicit: step index at a fixed rate. | JPEG/PNG-encoded images inside each step. |
| **DROID raw** | Per-episode folder: `trajectory.h5` (state and action), `*.mp4` per camera, stereo MP4, ZED `.svo`, `metadata_*.json`. | HDF5 time index. | MP4 and SVO files. |

Sources: [MCAP spec](https://mcap.dev/spec), [rosbag2 README](https://github.com/ros2/rosbag2/blob/master/README.md) and [Foxglove on the Iron default](https://foxglove.dev/blog/mcap-as-the-ros2-default-bag-format), [LeRobot v3 docs](https://huggingface.co/docs/lerobot/lerobot-dataset-v3), [Open X-Embodiment repo](https://github.com/google-deepmind/open_x_embodiment), [DROID dataset page](https://droid-dataset.github.io/droid/the-droid-dataset).

MCAP's index helps here. The summary section has one `Chunk Index` per chunk, with `message_start_time`, `message_end_time` and the chunk's offset. Inside each chunk there is one `Message Index` per channel, mapping `log_time` to offsets. So "topic X between t0 and t1" reads only the chunks that overlap, without scanning the file ([MCAP spec](https://mcap.dev/spec)). Foxglove suggests chunks under about 1 MiB so time-bounded reads fetch little ([Foxglove, index in place](https://foxglove.dev/blog/index-in-place-for-self-hosted-sites)).

ROS 2 messages are nested and partly variable-length. `JointState` has parallel arrays `name[]`, `position[]`, `velocity[]` and `effort[]`. `PointCloud2` has a `fields[]` descriptor plus one opaque `data` byte array. `Image` has `height`, `width`, `encoding`, `step` and `data`. A useful engine has to turn these into typed columns. Kept as opaque bytes, they can't be queried.

### Public datasets, for scale

| Dataset | Size | Shape |
| --- | --- | --- |
| DROID | 76k trajectories, ~350 h, 564 scenes, recorded at 15 Hz ([paper](https://arxiv.org/pdf/2403.12945)) | 3 cameras (2 exterior, 1 wrist), raw 1280x720 stereo. RLDS copy: **1.7 TB**, images downsized to 180x320x3; joint_position (7), cartesian_position (6), gripper (1); a 7-d action; up to 3 language instructions. Raw stereo MP4: **8.7 TB** ([DROID page](https://droid-dataset.github.io/droid/the-droid-dataset)). The episode counts differ between the paper, RLDS and the LeRobot conversion ([NVIDIA's card](https://huggingface.co/datasets/nvidia/Cosmos3-DROID)). |
| Open X-Embodiment | 22 robots, 21 institutions, 527 skills, 160,266 tasks ([abstract](https://arxiv.org/abs/2310.08864)). Over 1M trajectories and about 4 TB of RLDS *(secondary; I did not confirm it in the paper)*. | 60-odd source datasets in RLDS, each with its own observation keys. |

### Rates and bytes per stream

| Stream | Typical rate | Bytes | Note |
| --- | --- | --- | --- |
| RGB camera | 15–60 Hz ([Rerun](https://rerun.io/blog/dataframe)) | 1280x720x3 raw = 2.8 MB/frame, **83 MB/s at 30 fps**; as H.264 roughly 0.3–1 MB/s *(estimate)* | Raw on the wire in ROS, video on disk in LeRobot and DROID |
| Depth | 15–30 Hz | 640x480 uint16 = 0.6 MB/frame, 18 MB/s at 30 fps *(estimate)* | Usually stored raw or PNG, rarely in video (lossy codecs damage depth) |
| Lidar (VLP-16 class) | 10–20 Hz sweeps | ~300k points/s x 16 B ≈ 4.8 MB/s, ~17 GB/hour *(estimate)*. A user reports a 1-hour Ouster bag at 211 GB *(secondary, [forum](https://answers.ros.org/question/365180/why-is-the-pointcloud2-message-large-compared-to-raw-sensor-data))* | `PointCloud2`: variable point count per message |
| IMU | 100–1000 Hz (500–1000 per [Rerun](https://rerun.io/blog/dataframe)) | ~300 B/msg in ROS | Tall and narrow |
| Joint state / action | 10–1000 Hz (DROID 15, LeRobot often 30; force control loops 500–1000) | tens of floats | The "spine" most queries join onto |
| Audio | 16–48 kHz | 48 kHz 16-bit mono = 96 KB/s | Packetised in ~10–20 ms frames |
| Language | per episode or per segment | bytes | `tasks.parquet`, `language_instruction` |

The shape that matters: a few **wide, low-rate** streams (images, clouds) hold almost all the bytes. Many **tall, narrow, high-rate** streams (IMU, joints) hold almost all the rows. Every stream is already **sorted by time** within an episode or file.

### What people do with it

1. **Align streams by time.** For each action row, take the latest camera frame and IMU sample at or before it (as-of / latest-at), sometimes within a tolerance.
2. **Resample** to a fixed rate (forward-fill or interpolate). Rerun has a whole guide for it ([dataset resampling](https://rerun.io/docs/howto/query-and-transform/dataset_resampling)).
3. **Windows around a time.** LeRobot's `delta_timestamps` returns, for example, frames at t-0.2 s, t-0.1 s and t ([docs](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)).
4. **Slice episodes** and **filter by events** (gripper closes, contact force spikes, a failure flag, a language label). Then cut clips around those events.
5. **Extract frames** at chosen timestamps, which means decoding video from the nearest keyframe.
6. **Export training sets**: shuffled batches of (frames, state, action) tensors, often straight to the GPU.
7. **Curate**: add scores, embeddings or labels as new columns without rewriting the video ([LanceDB LeRobot guide](https://docs.lancedb.com/training/lerobot)).

## 2. How existing systems handle it

| System | Model | Gets right | Gets wrong for Om |
| --- | --- | --- | --- |
| **Lance / LanceDB** | Columnar file built for random access. Values of 128 B or more use the "full-zip" layout (at most 2 IOPS per variable-width value); small values use 4–8 KiB "mini-blocks" ([paper](https://arxiv.org/html/2504.15247v1)). Blob columns (`lance-encoding:blob`) come back as lazy file-like `BlobFile`s via `take_blobs` ([docs](https://lancedb.github.io/lance/blob.html)). | Random row access (Parquet needs heavy tuning to get close: about 60x over its defaults, per the paper). Videos kept as blobs without re-encoding; frames are a separate table pointing to a `video_row_id`. On DROID, data wait fell from 37.4% to 1.7% of each training step ([LanceDB](https://docs.lancedb.com/training/lerobot)). Add columns without rewriting. | Nothing for time: no as-of join or resampling. Decoding is left to the caller (PyAV, torchcodec), on the CPU by default. Format versions 2.0, 2.1 and 2.2 each change blob handling. |
| **Rerun** | Entity path x component x timeline. A chunk is an Arrow table for one entity: row IDs, one or more time columns, and component columns as lists ([chunks](https://rerun.io/docs/concepts/chunks)). An in-memory store indexed by entity, component, timeline and time, with O(log N) queries ([re_chunk_store](https://ref.rerun.io/docs/rust/head/re_chunk_store/index.html)). | Time is the model. **Several timelines per row** (log time, frame number, sensor time). Latest-at is its "AsOf join"; a range query also returns the last value before the range starts. Chunks keep wide and tall streams at sensible sizes. Video stored as MP4 (`AssetVideo`), not frames ([blog](https://rerun.io/blog/dataframe)). | Built for a viewer. Queries are lookups and fills, not joins, aggregates or SQL. CPU only. The store wants chunks sorted before insertion. The API is unstable across 0.2x releases. |
| **Daft** | A distributed dataframe with `Image`, `Tensor` and URL types; `download()` then `decode_image()` ([docs](https://docs.daft.ai/en/stable/modalities/images/)). Reads LeRobot. | URLs and images as first-class columns, decoded lazily in the plan. Errors become nulls (`on_error="null"`). | Images, not video streams. No time model. Built for a cluster, not one GPU. |
| **Polars** | `join_asof` with backward, forward or nearest, a tolerance (`"5m"`), and `by` groups; both sides must be sorted ([API](https://docs.pola.rs/api/python/stable/reference/lazyframe/api/polars.LazyFrame.join_asof.html)). `Array` is a fixed-shape type and can be multi-dimensional, e.g. 640x480x3 ([guide](https://docs.pola.rs/user-guide/expressions/lists-and-arrays/)). | The right verbs and the right tensor type. `set_sorted` flags. | CPU only. No media. With `by` groups it can't check sortedness. |
| **DuckDB** | `ASOF JOIN` in SQL. A sort-merge plan, or a loop join when the probe side has at most 64 rows (`asof_loop_join_threshold`); the sort-merge plan needs ~48 GB at 1B rows ([DuckDB](https://duckdb.org/2025/02/19/asof-plans)). Fixed `ARRAY` type ([docs](https://duckdb.org/docs/sql/data_types/array)). | SQL agents already know. Extensions. | Re-sorts inputs that are already sorted. No media. CPU. |
| **Ray Data** | Streaming batches across CPU and GPU stages with backpressure. The paper claims 2.5–12x over batch and stream baselines ([arXiv 2501.12407](https://arxiv.org/html/2501.12407v5)). | The pipelining idea: decode, transform and infer overlap. | A cluster framework. Video in the docs is `read_binary` then CPU decode ([Anyscale](https://www.anyscale.com/blog/streaming-distributed-execution-across-cpus-and-gpus)). |
| **NVIDIA DALI** | GPU data loader. `fn.readers.video` decodes with NVDEC into sequences (`sequence_length`, `stride`) ([docs](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/operations/nvidia.dali.fn.readers.video.html)). | Frames decoded straight to GPU tensors. | A loader, not a query engine: no joins, no time alignment with other streams. |
| **cuDF** | GPU dataframe with list and struct columns. libcudf has nested row operators for joins, sorts and groupbys ([NVIDIA](https://developer.nvidia.com/blog/streamline-etl-workflows-with-nested-data-types-in-rapids-libcudf)). | Nested types work on the GPU, which is the proof that shredded ROS messages can live there. | No media and no time model beyond pandas `merge_asof` semantics *(I did not check its GPU path)*. |
| **Foxglove** | Viewer plus a data platform that queries MCAP in place by device, time range, event and topic ([docs](https://docs.foxglove.dev/docs/data/search)). | Keeps the original files and indexes them. Search by events. | Search and view, not compute. |

**The takeaway:** nobody puts all three together. Lance has storage and random access, Rerun has time, DALI and PyNvVideoCodec have GPU decode. People glue them together in Python. An engine with time-aware joins, lazy media columns and decode on the same GPU would fill a real gap. The gap is also exactly where the glue costs most: LeRobot's loader spent 37% of each step waiting on data.

## 3. GPU video and audio decode

**NVDEC on Ampere (RTX 3090).** NVIDIA's table, per engine at 1080p 4:2:0, SDK 13.0: **H.264 748 fps, HEVC 1415 fps, AV1 790 fps** ([NVDEC note 13.0](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvdec-application-note/index.html)). Throughput scales with the video clock, and decode sessions have no fixed cap ("subject to the hardware performance limit and available memory"). *Uncertain:* how many NVDEC engines the RTX 3090 has. GeForce GA102 is usually listed with **one**; check with `nvidia-smi -q` on the box. In practice: one 3090 decodes about 25 streams of 1080p30 H.264 or 47 of HEVC in real time *(estimate)*, or 6 to 12x that at DROID's training size of 180x320 *(estimate: decode cost is not perfectly linear in pixels)*.

**NVENC** (for exporting clips). Consumer GPUs are capped at **8 concurrent encode sessions per system** ([NVENC note 12.2](https://docs.nvidia.com/video-technologies/video-codec-sdk/12.2/nvenc-application-note/index.html)). The cap was 3, then 5, in earlier drivers ([Tom's Hardware](https://www.tomshardware.com/news/amd-intel-nvidia-video-encoding-performance-quality-tested) *(secondary)*).

**Keeping frames on the GPU.** NVDEC writes NV12 surfaces into device memory. PyNvVideoCodec exposes frames through DLPack (`torch.from_dlpack`), with `seek_to_index` and slicing ([API](https://docs.nvidia.com/video-technologies/pynvvideocodec/pynvc-api-reference/decoder.html), [vLLM's use](https://docs.vllm.ai/en/latest/api/vllm/multimodal/video_decoders/pynvvideocodec/)). One catch: the decoder owns the buffer, so a frame must be used or copied before the next batch is decoded ([CV-CUDA interop](https://cvcuda.github.io/CV-CUDA/interop/pynvvideocodec.html)). For mxframe, that means a decoded frame becomes a borrowed device buffer, and a GPU kernel (NV12 to RGB, resize, crop) copies it into an engine-owned tensor column. That copy is device to device, never through the host. Calling `cuvid*` from Mojo via FFI is unproven; PyNvVideoCodec is the low-risk start.

**Seeking is the real cost.** A frame can only be decoded starting from the previous keyframe. Random frame access therefore costs up to one GOP of decodes. GOP settings differ between LeRobot encoders; I did not confirm the defaults. Two designs fix this: index keyframes (pts, byte offset) at import, so the planner can batch requests per GOP and decode each GOP once; or re-encode with short GOPs (e.g. every 10–30 frames) as an import option.

**Audio.** There is no hardware audio decoder on NVIDIA GPUs. Decode AAC or Opus on the CPU (cheap: ~100 KB/s of PCM per stream) and upload the PCM. Spectrograms and resampling are ordinary GPU kernels.

**Mac (Apple Silicon).** `VTDecompressionSession` decodes into IOSurface-backed `CVPixelBuffer`s. `CVMetalTextureCache` (or `newTextureWithDescriptor:iosurface:plane:`) wraps them as Metal textures without a copy. Hold a use count until the GPU work finishes, or the pool recycles the surface ([WWDC20 10090](https://developer.apple.com/videos/play/wwdc2020/10090/), [forum](https://developer.apple.com/forums/thread/670457)). Unified memory means "on the GPU" and "in RAM" are the same bytes. *Uncertain:* the M4's decode throughput per codec; Apple publishes no table, so measure it on the M4 box.

## 4. Design options for mxframe

### 4.1 Where payloads live

| Option | How | For | Against |
| --- | --- | --- | --- |
| A. Payload in the row (`binary` / `large_binary`) | Bytes in the column, like RLDS | Simple; one file | Every scan drags the bytes. Re-encoding video as frames loses 10–100x compression. Breaks row-group sizing. |
| B. **Reference column + lazy decode** | `video_frame` = (file id, stream, pts) or (blob id, pts); decoded only when a query projects pixels | Filters, joins and aggregates touch 16 bytes per frame. The file stays bit-identical (LeRobot, DROID MP4). Decode is batched per GOP. | The engine has to own a decode operator and a file catalogue. Moving or editing a file breaks references. |
| C. Columnar blob store (Lance-style full-zip) | Images and point clouds as values in a random-access format | Fast random reads for things that are not video (depth PNGs, clouds, JPEG frames) | A second file format to own |

**Lean:** B for video and audio, A or C for per-message blobs (point clouds, depth, JPEG). The dictionary-string columns already do something similar (codes in, values out late), so "late materialisation" is not a new idea in this engine.

### 4.2 Time as a first-class key

- **A timestamp type with a unit (ns), plus a `sorted` flag** on columns and per row group (min and max). Imported streams are sorted, so as-of becomes a **merge, not a sort**. DuckDB's plan re-sorts and needs tens of GB at 1B rows.
- **As-of join on the GPU:** for each left row, a binary search into the right side's time column (`searchsorted`). That is O(n log m), embarrassingly parallel, and has no hash table. Strategy backward, forward or nearest, a tolerance, and `by` (episode, robot), matching Polars.
- **Resample and windows:** `resample(every=33ms, fill=latest|linear)` and `window(t-0.2s..t)`; both reduce to as-of against a generated time column.
- **Several timelines** (log time, sensor time, frame index), as Rerun has them. Clocks differ by offsets and drift between sensors; an explicit per-stream `clock offset` column is honest, while silent alignment is not.

### 4.3 Nested messages shredded into columns

At import, walk the ROS 2 `.msg` definitions or the protobuf or JSON schemas embedded in the MCAP, and emit one table per topic:

- Scalars become columns (`header.stamp` becomes the time column).
- Fixed arrays (`float64[9] orientation_covariance`) become a fixed-size list or tensor column.
- Variable arrays become list columns.
- `PointCloud2.data` becomes a list of structs per point, or stays a blob with its `fields[]` decoded into the schema.
- `JointState` becomes **long form** (t, joint, position, velocity, effort) or wide form (`position[7]`). Wide is better for training and long is better for "which joint spiked". Offer both as views.

Schemaless JSON: infer types over a sample, keep the rest as a JSON string column.

### 4.4 Tensors and fixed-size lists

Add `FixedSizeList<T, n>` and `Tensor<T, shape>` (Arrow's fixed-shape tensor extension type) as column types. They are dense, so a column is one contiguous buffer of n x prod(shape) values: zero-copy into DLPack or Torch, and GPU kernels see a strided array. Elementwise ops, norms, dot products (embeddings) and reductions along an axis cover most of the need. Variable-shape tensors can wait.

### 4.5 Placement and indexing

- **Time-chunked storage.** Each stream is stored in chunks of about 1 MiB to a few MiB, with a (t_min, t_max) zone map, like MCAP chunks, Rerun chunks and Parquet row groups. A time-range query is then pruning, not scanning. "Automatic indexing" mostly means keeping these zone maps plus a keyframe index per video.
- **Tiers.** Tall streams of one episode fit easily in 24 GB, so pin them. Frames live in video files on disk and are decoded on demand into a bounded GPU frame cache. The existing spill, residency and GPU budget code applies to the tall columns. Frames need an LRU keyed by (file, GOP).
- **Streaming.** Training export is a stream: plan by episode, decode by GOP, emit batches. That is the existing morsel model with a decode source.

### 4.6 Easy for agents

- **Self-describing catalogue:** `describe()` returns per stream the topic, rate, time range, row count, dtype and shape, units, frame id, and whether it is media. That is MCAP's summary section plus LeRobot's `info.json`, as one call.
- **A small set of verbs**, the same in SQL and Python: `streams`, `select`, `filter`, `asof`, `resample`, `window`, `episodes`, `events` (rising edge of a predicate gives time intervals), `frames(at=)`, `export`.
- **Errors that name the fix** (the engine's habit already): "stream /imu is not sorted by log_time; call sort or set clock=publish_time".

## 5. Recommendation

**First slice: "align and extract", on DROID's LeRobot copy (or a small LeRobot Hub dataset first), on one 3090.**

1. Import a LeRobot v3 dataset as-is: Parquet becomes the tall table, and each MP4 becomes a `video` reference column (file, pts) with a keyframe index built at import. No re-encode.
2. Add a `timestamp[ns]` type with a sorted flag, and a GPU `asof` (backward, tolerance, `by=episode`).
3. Add a `frames()` operator: take references, group by (file, GOP), decode with NVDEC via PyNvVideoCodec, convert NV12 to RGB and resize on the GPU, and output a `Tensor<uint8, [H,W,3]>` column that stays on the device.
4. Prove it with one query and one export: "every frame within 0.5 s after the gripper closes, with the state at that time, for all episodes" (an `events` + `window` + `asof` + `frames` query), then export the result as shuffled batches. Compare the time and correctness against LeRobot's own loader and against Polars `join_asof` plus torchcodec. Report the data-wait share of a training loop, the measure LanceDB used.
5. Then MCAP: import one public ROS 2 bag (e.g. a Foxglove or Autoware sample), shredding `Imu` and `JointState` into typed tables. That checks the schema walker on real nested messages.

Why this slice: no new file format, public data, and it tests the three bets (time key, lazy media, decode on the GPU) with a number others can reproduce.

**Open questions for the owner**

1. **Own a file format, or adopt one?** Read LeRobot, MCAP and Lance in place and keep a sidecar index, or write a native "Om" format (time-chunked, tensor-aware)? I lean towards reading in place first.
2. **Editing.** Excel means edits. Do edits rewrite media (crop a clip) or only tables (labels, scores)? Append-only columns, Lance-style, are much simpler.
3. **Decode stack:** PyNvVideoCodec through Python now, or the Video Codec SDK through Mojo FFI later? And is the Mac a first-class target for decode, or view-only?
4. **Clock model:** trust `log_time`, or model per-sensor offsets and drift explicitly?
5. **Long or wide** as the default shape for multi-joint and multi-channel streams?
6. **Point clouds:** a first-class type (list of xyz structs with spatial ops) in the first year, or blobs until someone asks?
7. **Scope versus the TPC-H engine:** does relational speed work pause while the first slice is built?
