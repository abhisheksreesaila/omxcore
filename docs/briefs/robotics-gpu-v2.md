# Robotics v2 & GPU Unlock: Own the Multimodal Data Plane, Keep the GPU Warm

Status: approved (owner, 2026-12-02; guardrail: no heavy benchmarks or parallel stress runs while away)

## Why (the mission)
- **Why this exists, in one sentence:** Robot learning and physical AI choke on Python glue—stitching `LeRobot`, `Polars`, `torchcodec`, `FAISS`, and `rosbag2` across separate runtimes and host-device copies; `omxcore` can own the entire multimodal data plane (tables, time-aligned sensor streams, embeddings, and GPU-decoded video) inside one zero-Python Mojo engine where data stays resident on the GPU.
- **Why "Own Robotics" and "Unlock GPU" are one goal:** Cold-process one-shot SQL queries structurally penalize the GPU (~200 ms context + upload tax for 2 ms of compute). Robotics workloads are heavy, multi-stage, and session-oriented: opening multi-hundred-file datasets, aligning 500 Hz joint/IMU streams to 30 Hz cameras, decoding H.264/HEVC/AV1 on NVDEC, scoring embeddings, and streaming zero-copy batches straight into PyTorch. Keeping tables, indexes, and frames on the GPU turns stitched seconds into sub-millisecond operations.

## Principles & Guardrails
1. **No heavy benchmarks or GPU power spikes while unattended:** Development uses targeted single-threaded unit tests on small fixtures (`pixi run test tests/test_<slice>.py`), static checks (`check_list_lifetimes.py`, `check_robot_layers.py`, `check_robot_surface.py`), and oracle checks against PyArrow/DuckDB/PyAV on tiny slices. Full quiet-machine scoreboards (`F-232`, `night_bench.sh`) wait until the owner is back at the machine.
2. **The engine owns the multimodal data plane; models stay outside (`ADR 0001`):** Vectors, time keys, video demuxing/decoding, and batch sampling live in `mojo/omxcore/`; neural networks stay behind the `omx_plugin` ABI.
3. **Zero unnecessary copies:** Device buffers stay on the device (`DeviceTable`, `MomentIndex`, `Frames` via DLPack / Arrow C Data Interface). Host files stay where they sit until queried.
4. **Every verb works across all four doors:** Mojo (`omxcore.robot`), C (`include/omxcore_robot.h`), Python (`omxcore.robot`), and CLI (`mx robot` / `mx serve`).

---

## Wave 1: Instant Open, Multi-Codec NVDEC & Zero-Copy GPU Vectors (`F-244`, `F-245`, `F-248`)
Close every remaining friction point in the v1 LeRobot + GPU surface:
1. **Lazy `robot.open` (`F-244`):** `open_lerobot` reads `meta/info.json`, `tasks.parquet`, and `meta/episodes/**/*.parquet` immediately (~6 ms even on 377-file LIBERO), deferring `data/**/*.parquet` reads until `.frames`, `sql(...)` referencing `frames`, or `export` actually needs them—with column pruning when SQL only reads a subset of columns.
2. **GPU-resident vectors & complete vector SQL (`F-245`):**
   - Accept GPU device pointers directly into `MomentIndex` / `VectorIndex` (`omx_vec_add_rows_device`, `omx_index_add_device`) so GPU embedders never round-trip embeddings through host RAM.
   - Complete SQL vector verbs in `vecsql.mojo`: `v[i]` element access, `vector_dim(v)`, element-wise `avg(v)` / `min(v)` / `max(v)` for state/action analytics and episode centroids, and SQL search-by-example (`VEC_GROUP_MEAN`).
   - General SQL over arbitrary Parquet/Arrow tables through the C ABI (`omx_sql`).
3. **H.264 & HEVC on NVDEC (`F-248`):** Extend `mp4.mojo` (`avcC` / `hvcC` NAL length-prefixed Annex-B bitstream framing) and `nvdec.mojo` (`cudaVideoCodec_H264`, `cudaVideoCodec_HEVC`) behind the `F-240` `FrameDecoder` contract so DROID, ALOHA MP4s, and standard robot cameras decode on GPU alongside AV1.

## Wave 2: Time as a First-Class Key & Native ROS 2 MCAP (`F-249`, `F-250`)
Own raw robot logs before they ever become curated LeRobot datasets:
1. **`TIMESTAMP[ns]` & GPU `ASOF JOIN` (`F-249`):**
   - Nanosecond timestamp column kind (Parquet `TIMESTAMP(NANOS/MICROS/MILLIS)` and Arrow `"tsn:*"` zero-copy) carrying the `F-222` sortedness metadata.
   - Parallel binary-search `ASOF JOIN` (`BACKWARD`, `FORWARD`, `NEAREST`, optional `TOLERANCE`, partitioned `BY episode` / topic) on both GPU and SIMD CPU—zero hash tables, O(N log M) embarrassingly parallel.
   - `delta_timestamps` window expansion (`t - 0.2s, t - 0.1s, t`) as a fused gather for policy observation histories.
2. **Native Mojo MCAP Reader (`F-250`):**
   - Built-in reader (`mojo/omxcore/robot/readers/mcap.mojo`) reading ROS 2 `.mcap` summary sections (`Channel`, `Schema`, `ChunkIndex`, `MessageIndex`) in place without scanning untouched chunks.
   - Shreds standard robotics schemas (`sensor_msgs/JointState`, `sensor_msgs/Imu`, `geometry_msgs/Twist`, `sensor_msgs/CompressedImage` / video refs) into typed columns, aligns multi-rate topics via GPU `ASOF JOIN`, and exports directly to LeRobot v3 (`F-229`).

## Wave 3: Zero-Copy GPU Training `DataLoader` (`F-251`)
Eliminate LeRobot's ~37% training data-wait bottleneck:
- Native streaming batch loader (`omx_loader` in C, `ds.loader(...)` in Python yielding DLPack / PyTorch batches):
  - Filters episodes/moments via SQL, expands `delta_timestamps` action/observation horizons, groups frame requests by `(mp4_file, GOP)` across background worker threads, decodes via NVDEC into double-buffered device memory, runs fused GPU `resize + crop + normalize` in `convert.mojo`, and hands `{camera: Tensor[B, T, 3, H, W], state: Tensor[B, T, Ds], action: Tensor[B, H_act, Da]}` to PyTorch on CUDA with **zero host pixel copies**.

## Wave 4: Resident GPU Engine Across Sessions & Targets (`F-252`, `F-213`, `F-215`, `F-253`)
Unlock the GPU for interactive apps, AI agents, and Apple Silicon:
1. **Resident GPU Session / `mx serve` (`F-252`, evolves `F-169`):** Lightweight zero-Python JSON-RPC / MCP stdio & UNIX-socket daemon mode in `mx` that keeps `Catalog`, `DeviceTable`, `MomentIndex`, and open `Dataset` decoder pools warm in VRAM across agent/CLI calls—eliminating the ~200 ms cold GPU context + upload tax so repeat SQL and vector searches answer in `< 1 ms`.
2. **Register-fused `float32` / `int64` GPU SQL kernels & Apple Unified Memory (`F-213`, `F-215`, `F-253`):**
   - Support `FLOAT32` columns and arithmetic natively on GPU (full-rate FP32 on GeForce and Metal).
   - Move hot expression registers from shared/threadgroup memory into thread-private registers (`F-215`).
   - Zero-copy Metal buffer wrapping (`F-213`) + `VideoToolbox` hardware decoder plugin (`F-253`) when back on the M4 Mac.

---

## Sequence & Milestones
1. **Clear `STABLE` (`d43b01a`+):** Adversarial review of `F-247c` and `F-231i` (complete: static + targeted unit checks PASS) → advance `STABLE` when ready.
2. **Wave 1 (`F-244` → `F-245` → `F-248`):** Lazy open first (immediate architectural win, touches `dataset.mojo` / `lerobot.mojo`), then GPU vector handoff & vector SQL, then H.264/HEVC NVDEC.
3. **Wave 2 (`F-249` → `F-250`):** `TIMESTAMP[ns]` + GPU `ASOF JOIN`, then native MCAP reader + bag-to-LeRobot export.
4. **Wave 3 (`F-251`):** GPU training `DataLoader` (`ds.loader`).
5. **Wave 4 (`F-252`, `F-253`, `F-213`, `F-215`):** `mx serve` warm GPU daemon + MCP, GPU FP32/register kernels, and Mac unified-memory + VideoToolbox.
