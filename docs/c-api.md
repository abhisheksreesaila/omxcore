# omxcore's C interface and embedder plugins (F-230)

The engine stands alone. omxplorer is one program that uses it; any other program (C, C++, Rust, Go, Zig, Python,
anything that can call C) connects through the same documented interface. Models stay outside the engine
(`docs/adr/0001-engine-owns-multimodal-data.md`): an **embedder plugin** owns a model and hands the engine vectors.

| What | Where |
| --- | --- |
| The core header (unified SQL, Parquet, Arrow, GPU pinning, connections) | `include/omxcore.h` |
| The robotics header (includes `include/omxcore.h` + vector/video/dataset/plugins/loader) | `include/omxcore_robot.h` |
| The unified library | `build/libomxcore.so` (macOS: `build/libomxcore.dylib` + `build/libomxmetal.dylib`), built by `pixi run bash scripts/build_capi.sh` (`scripts/build_robot_capi.sh` wraps it and symlinks `build/libomxcore_robot.so` for `-lomxcore_robot` compatibility) |
| Its source (Mojo, single `@export` root + helpers) | `mojo/capi/libomxcore.mojo` (`_core_impl.mojo`, `_handles.mojo`) |
| Python over it (ctypes, no torch) | `omxcore.robot` (`robot.open`, the facade) over the ctypes layer `omxcore.robot._lib` (`robot/_lib.py`) |
| The plugin contract in Python | `omxcore.robot.plugins` (`robot/plugins.py`) |
| The plugin registry (embedders, readers, decoders; F-238) | `mojo/omxcore/plugins.mojo`, header section "plugins", [Plugins](#plugins-one-registry-for-embedders-readers-and-decoders-f-238) below |
| The quick start (open, SQL, decode, embed, search, export) | `examples/robot/quickstart.c`, `pixi run robot-quickstart-c` (the same flow in Python and `mx robot` beside it; F-242) |
| Example plugins | `plugins/embeddinggemma/` (EmbeddingGemma 2, Python, package `omx_embeddinggemma`), `plugins/meancolor/` (a native C embedder with no model: [The embed pipeline](#the-embed-pipeline-f-239)) |
| The embed pipeline (F-239) | `mojo/omxcore/robot/embed.mojo`, `omx_dataset_embed` (header section "the embed pipeline") |
| Tests | `tests/c/test_robot_capi.c` (run by `tests/test_robot_capi.py`), `tests/test_robot_native_capi.py`, `tests/test_robot_plugins.py`, `tests/c/test_robot_plugins.c` + `tests/c/plugin_fixture.c` (run by `tests/test_robot_plugin_registry.py`), `tests/c/test_robot_embed.c` (run by `tests/test_robot_embed.py`) |

What it covers today: vector indexes with exact nearest-k on the GPU or the CPU (`vector.mojo`), MP4 video decoded
on the GPU by NVDEC (`video/nvdec.mojo`, `video/mp4.mojo`; AV1), and LeRobot v3 datasets opened where they sit, with SQL over their
tables and frames through their video reference columns (`robot/readers/lerobot.mojo`, F-227; below). Export (F-229) joins the same
interface when it is native.

## Rules that hold for every function

- **Status codes.** Functions return `omx_status`: `OMX_OK` (0) or a negative `OMX_E_*` code.
- **Getters, one rule.** Given a NULL handle a getter sets the last error and returns a value no real answer has,
  false where the getter is a flag: counts and sizes `OMX_E_HANDLE` (negative), flags (`omx_vec_normalized`,
  `omx_vec_on_gpu`) 0, pointers NULL / 0, `omx_video_duration` -1.0. So `if (omx_vec_on_gpu(h))` is never true by
  accident.

  | Code | Python (`omxcore.robot.errors`) | Meaning |
  | --- | --- | --- |
  | `OMX_E_ARG` (-1) | `ArgError` (a `ValueError`) | a bad argument: k outside 1..512, a query whose length is not the index's dimension, an unknown unit or device, a group id out of range, a buffer too small, NULL data, a NaN or infinity in a query, a NaN time or a time past the end of a video, an episode or camera the dataset does not have, SQL the front end refuses |
  | `OMX_E_HANDLE` (-2) | `ClosedError` (a `ValueError`) | a NULL handle (in Python: a closed object) |
  | `OMX_E_STATE` (-3) | `StateError` (a `RuntimeError`) | an index searched before `omx_vec_build` (or rows added since), or asked for the GPU when built for the CPU, or an embedder recorded on an index that already holds rows |
  | `OMX_E_NO_GPU` (-4) | `NoGPUError` (a `RuntimeError`) | a GPU or NVDEC was asked for and there is none |
  | `OMX_E_IO` (-5) | `FileError` (a `FileNotFoundError`) | a file or folder cannot be opened for reading (missing, not a regular file such as a directory, no permission) |
  | `OMX_E_FORMAT` (-6) | `FormatError` (a `ValueError`) | a malformed or truncated MP4 (every table and byte range is checked when the file is opened, before any decode), JSON or Parquet; a dataset whose files disagree or point outside its folder |
  | `OMX_E_UNSUPPORTED` (-7) | `UnsupportedError` (a `NotImplementedError`) | valid input the engine does not handle yet: a codec other than AV1, video not 8-bit 4:2:0, LeRobot before v3, an SQL feature it does not have |
  | `OMX_E_FAILED` (-8) | `InternalError` (a `RuntimeError`) | the engine raised past the checks (a value a query cannot convert, a CUDA call that failed); the message says why |
  | `OMX_E_BUDGET` (-9) | `BudgetError` (a `MemoryError`) | the frames of one call do not fit the GPU memory that can be used now; `omx_last_error_budget` gives the numbers |
  | `OMX_E_MISMATCH` (-10) | `EmbedderMismatch` (a `ValueError`) | another model, or another vector width, than the index records (`omx_vec_set_embedder` with another dim) |
  | `OMX_E_PLUGIN` (-11) | `PluginError` (a `LookupError`) | a plugin not found, of another ABI, or breaking its contract (Python plugins today; the native registry lands with F-238) |

  Existing codes keep their values (ABI 2 only adds). `omx_status_name(status)` gives the name ("OMX_E_BUDGET"), a
  static string, "OMX_E_UNKNOWN" for a value that is no status.
- **Messages and hints.** A failing call sets the calling thread's last error: `omx_last_error()` the message (without
  the code: that is the status), `omx_last_error_hint()` the fix when it is obvious ("re-encode the video as AV1",
  "ask for at most 812 frames a call ...", "" otherwise), and after an `OMX_E_BUDGET` refusal
  `omx_last_error_budget(out3)` returns 1 with the bytes the call needs, the bytes it could use now and how many frames
  of that size one call can surely ask for (else 0 and -1s; it sets no error). A successful call leaves them alone, so
  read them right after the failure. None is ever NULL. Nothing is printed and nothing aborts your process: sizes are
  checked before any allocation (a request for more frames than the GPU holds is `OMX_E_BUDGET`, not an out-of-memory
  report), and `tests/test_robot_capi.py` asserts the C test, which calls every error path, writes nothing to stderr
  (`tests/test_robot_errors.py` does the same for one real failing call per status from Python).
- **ABI 2 (F-234).** Existing codes keep their values and messages their text, except that a newline inside a message
  now reads as the two characters `\n`. What changed for an ABI 1 caller (ABI 1 -> ABI 2; `tests/test_robot_errors.py`
  pins this list against the header):
  - frames that do not fit the GPU memory that can be used now (`omx_video_frames`, `omx_video_frames_device`,
    `omx_dataset_frames`, `omx_dataset_frames_device`): `OMX_E_ARG` -> `OMX_E_BUDGET`, and `OMX_E_FAILED` ->
    `OMX_E_BUDGET` when the decode finds it
  - `omx_vec_set_embedder` with another width than the index: `OMX_E_ARG` -> `OMX_E_MISMATCH`
  - an episode row that names no video file for the camera (`omx_dataset_frames`, `omx_dataset_frames_device`,
    `omx_dataset_frame_size`): `OMX_E_ARG` -> `OMX_E_FORMAT`
  - video the decoder does not handle (not `8-bit 4:2:0`, a picture size that changes inside the file, an MP4 edit
    list or sample table it does not read), from `omx_video_open` or a decoding call: `OMX_E_FORMAT` or `OMX_E_FAILED`
    -> `OMX_E_UNSUPPORTED`
  - a malformed or truncated MP4 found by a decoding call (`omx_video_frames`, `omx_video_frames_device`,
    `omx_dataset_frames`, `omx_dataset_frames_device`, `omx_dataset_frame_size`; the dataset calls open their files as
    they decode): `OMX_E_FAILED` -> `OMX_E_FORMAT`
  - a dataset's video file that cannot be opened, or shrinks, after the call's checks (`omx_dataset_frames`,
    `omx_dataset_frames_device`, `omx_dataset_frame_size`): `OMX_E_FAILED` -> `OMX_E_IO`; a file that shrinks while
    `omx_video_open` opens it: `OMX_E_FORMAT` -> `OMX_E_IO`
  - one call's files of different picture sizes, and an episodes table without the camera's from_timestamp and
    to_timestamp (`omx_dataset_frames`, `omx_dataset_frames_device`): `OMX_E_FAILED` -> `OMX_E_FORMAT`
  - a dataset file whose path cannot be resolved to check where it points, found while decoding or exporting:
    `OMX_E_FAILED` -> `OMX_E_FORMAT`
  - a GPU context that `omx_video_open` cannot create: `OMX_E_FORMAT` -> `OMX_E_FAILED`
  - `omx_dataset_open`: a folder with no `meta/info.json` or no `meta/tasks.parquet`, and a `meta/info.json` that
    cannot be read: `OMX_E_FORMAT` -> `OMX_E_IO`
  - `omx_dataset_export`, `omx_dataset_export_moments`: a dataset that cannot be exported (frames without a FLOAT
    timestamp column or INT episode_index and frame_index columns, an episode with no rows in the data files, an
    episode that names no video file for a camera): `OMX_E_ARG` -> `OMX_E_FORMAT`; a malformed `meta/info.json` or
    `meta/stats.json`: `OMX_E_FAILED` -> `OMX_E_FORMAT`
  - `omx_dataset_sql`: an error that says "not supported" or "no GPU" only where it quotes the query (a CAST error
    quotes the expression) or after a name of the user's: `OMX_E_UNSUPPORTED` or `OMX_E_NO_GPU` -> `OMX_E_FAILED` (the
    engine's own refusals keep `OMX_E_UNSUPPORTED` and `OMX_E_NO_GPU`)
- **Ownership.** Arrays you pass in are borrowed for the call (`omx_vec_add_rows` copies the rows). Output buffers
  are yours, sized as the header says. A handle is yours until its `omx_*_free`, called once; `omx_*_free(NULL)` does
  nothing.
- **Threads.** A handle is not locked: use each handle from one thread at a time. Different handles can be used
  from different threads at once (the C test searches two indexes from two threads). The last error is per thread. On a Mac
  the calls that may use the GPU take turns, because Metal through MAX cannot be shared by threads (F-280). Your
  callbacks (an embedder, a reader, an Arrow stream) run outside a turn, so they may call the engine or wait for a thread that does.
- **Integers** are `int64_t` (counts, ids, k, flags); statuses are `int32_t`.
- **Values** are not checked in an index without a normalised embedder: a row holding NaN or infinity is accepted.
  A row whose score is NaN or -infinity is never an answer; one that scores +infinity ranks first, as in SQL. Other rows of
  its group still answer, but the group has no mean and never answers by `OMX_VEC_GROUP_MEAN`. With `omx_vec_set_embedder(..., normalized = 1)` every row must have unit
  length (a NaN row fails that). Record the embedder on the empty index: after rows it is `OMX_E_STATE`.
- **Unloading.** The per-thread last error is freed by a destructor inside the library: do not `dlclose` it while a
  thread that called it is alive.

## A worked example in C

Find the episodes most like episode 3, leaving out episode 3 itself, then fetch two frames of a video, from C:

```c
#include <stdio.h>
#include "omxcore_robot.h"

#define CHECK(call) do { omx_status s_ = (call); if (s_ != OMX_OK) { \
    fprintf(stderr, "%s: %d %s\n", #call, s_, omx_last_error()); return 1; } } while (0)

int main(void) {
    enum { DIM = 4, N = 6 };
    float rows[N * DIM] = {1, 0, 0, 0,  0.9f, 0.1f, 0, 0,  0, 1, 0, 0,  0, 0.8f, 0.2f, 0,  0, 0, 1, 0,  0.7f, 0.3f, 0, 0};
    int64_t episode[N] = {3, 3, 5, 5, 8, 9};           /* a group id per row; ids need not be dense */

    omx_vec *idx = NULL;
    CHECK(omx_vec_create(DIM, &idx));
    CHECK(omx_vec_set_embedder(idx, "example/my-model@1", DIM, 0));   /* who made the rows */
    CHECK(omx_vec_add_rows(idx, rows, N, episode));                   /* copied */
    CHECK(omx_vec_build(idx, 1));                                     /* uploads to the GPU when there is one */

    int64_t like[1] = {3};
    float q[DIM];
    CHECK(omx_vec_group_vector(idx, like, 1, q));                     /* "like episode 3" */
    int64_t ids[5], n = 0;
    float scores[5];
    CHECK(omx_vec_search(idx, q, DIM, 5, OMX_VEC_GROUP_MEAN, NULL, 0, like, 1, OMX_DEVICE_AUTO, ids, scores, &n));
    for (int64_t i = 0; i < n; i++) printf("episode %lld  %.3f\n", (long long)ids[i], scores[i]);
    omx_vec_free(idx);

    omx_video *v = NULL;
    if (omx_video_open("file-000.mp4", &v) != OMX_OK) {               /* OMX_E_IO, _FORMAT, _NO_GPU, _UNSUPPORTED */
        fprintf(stderr, "video: %s\n", omx_last_error());
        return 0;
    }
    double times[2] = {0.0, 1.5};
    int64_t w = omx_video_width(v), h = omx_video_height(v);
    static uint8_t frames[2 * 3 * 640 * 480];
    if (2 * 3 * w * h <= (int64_t)sizeof frames)
        CHECK(omx_video_frames(v, times, 2, frames, sizeof frames)); /* uint8 (2, 3, h, w), planar RGB */
    omx_video_free(v);
    return 0;
}
```

Build and run (from the repo root, after `pixi run bash scripts/build_robot_capi.sh`):

```sh
cc -std=c11 example.c -I include -L build -lomxcore_robot -Wl,-rpath,$PWD/build -o example && ./example
```

The library finds the Mojo runtime through its RUNPATH, two entries and nothing looser:

- `$ORIGIN/../.pixi/envs/default/lib`: `build/` in a checkout uses its own pixi environment;
- `$ORIGIN`: an install. Put `libomxcore_robot.so` in one directory with the Mojo runtime libraries it needs,
  `libKGENCompilerRTShared.so` and `libAsyncRTMojoBindings.so` and the libraries they load (all in the pixi
  environment's `lib/`; `ldd build/libomxcore_robot.so` lists them), e.g. `/opt/omxcore/lib`, and link with
  `-L/opt/omxcore/lib -Wl,-rpath,/opt/omxcore/lib`. Or keep them elsewhere and set `LD_LIBRARY_PATH`.

No Python is linked.

### Zero-copy frames on the GPU

`omx_video_frames_device` keeps the frames in device memory and returns an `omx_frames` handle:

- `omx_frames_device_ptr(f)` is a CUDA device address of `n * 3 * height * width` bytes (`omx_frames_shape`), in the
  **primary context** of device `omx_frames_device_id(f)`: the context the CUDA runtime, PyTorch and CuPy use, so
  they read it directly with no copy.
- The frames are **complete when the call returns** (the engine synchronises its stream): no event or stream wait
  before reading.
- The memory lives **until `omx_frames_free(f)`**, independent of the video (free the video first if you like).
  Never `cudaFree` it.
- **Finish reading before `omx_frames_free`.** The block belongs to the engine's caching allocator: the free hands it
  back at once and the next `omx_video_frames_device` may decode into the same block on the engine's stream. A kernel
  still queued on your stream would read other frames, silently. So synchronise the stream you read on
  (`cudaStreamSynchronize`, or an event recorded after your last kernel and `cudaEventSynchronize`), then free.
  The Python `DeviceFrames` does this for you (below).
- One call's frames must fit the GPU's free memory (90% of what the CUDA runtime reports free; 90% of 1 GiB when it
  cannot report it): more is `OMX_E_BUDGET` before any allocation (`omx_last_error_budget` says how many fit).

### A file that states another size than its pictures

The MP4 header (the sample description) states a picture size, which `omx_video_width` / `omx_video_height` report
until the first decode; a rare file states one its pictures do not have. The first call that decodes learns the real
size, and from then on the getters report it:

- `omx_video_frames` copies nothing and returns `OMX_E_ARG`, "picture size changed: re-read width/height and retry",
  even when your buffer is big enough (the frames would not have the layout you sized for). Read the size again, size
  the buffer again, call again. The Python `Video.frames` does this for you.
- `omx_video_frames_device` retries by itself: it checks the output at the real size against the GPU's free memory
  again (`OMX_E_BUDGET` when it no longer fits, nothing printed) and decodes once more; `omx_frames_shape` has the size.
- In Mojo, `VideoDecoder.frames` raises `RESIZED_MESSAGE` (and `resized()` is True) with no retry inside;
  `frames_within(times, budget)` checks the budget and asks again at the real size.

## LeRobot datasets and SQL results (F-227)

`omx_dataset_open(folder, &d)` opens a LeRobot v3 dataset where it sits (`meta/info.json`, `meta/tasks.parquet`,
`meta/episodes/**/*.parquet`, `data/**/*.parquet`; the engine's own Parquet and JSON readers, no Python). Three tables:

| Table | Columns |
| --- | --- |
| `episodes` | every non-`stats/` column of the episodes files (episode_index, length, `videos/<camera>/chunk_index`, `file_index`, `from_timestamp`, `to_timestamp`, LeRobot's `tasks` as TEXT ...), sorted by episode_index; then `task` (TEXT: the task of the episode's lowest task_index), `seconds` (FLOAT: length / fps), `robot` (TEXT) |
| `frames` | every column of the data files (`observation.state`, `action` as VECTOR), then per camera `<camera>.file` (TEXT: the MP4 path) and `<camera>.ts` (FLOAT: from_timestamp + timestamp) |
| `tasks` | task_index (INT), task (TEXT) |

**SQL.** `omx_dataset_sql(d, query, params, param_lens, n_params, &r)` runs one query of the engine's SQL over them
(quote names with dots: `"observation.state"`); `params` are the `?` vectors of a nearest-k query, float32, one after
another. `omx_sql(query, table_names, tables, n_tables, params, param_lens, n_params, &r)` (F-245; Python `robot.sql`) runs
the same SQL without a dataset over `n_tables` named `omx_result` handles (imported via `omx_result_from_arrow_stream` or
shared from an existing result) and/or Parquet, CSV and TSV files named directly in `FROM` / `JOIN` (`FROM 'moments.parquet'`).
`omx_dataset_sql_device` and `omx_sql_device` (F-249) take an explicit `device` (`OMX_DEVICE_AUTO`, `OMX_DEVICE_CPU` or
`OMX_DEVICE_GPU`) to steer GPU-capable SQL operators such as parallel binary-search `ASOF JOIN ... ON ... [BY ...] [TOLERANCE ...]`.
Vector columns support nearest-k by row (`dot(v, ?)`), best row per group (`max(dot(v, ?)) ... GROUP BY g`), and group mean
(`dot(mean_by(v, g), ?)`, `dot(unit_mean(v), ?)`, and scalar `VECTOR` subqueries `(SELECT group_vector(v, g) FROM ...)`), plus
1-based / negative element subscripting (`v[i]`, `array_extract(v, i)`), `length(v)` / `vector_dim(v)`, `list_avg` / `list_min` /
`list_max` / `list_sum`, and element-wise `VECTOR(dim)` aggregates (`avg(v)`, `min(v)`, `max(v)`, `sum(v)`, `unit_mean(v)`).
A query the SQL front end refuses (syntax, an unknown name, a parameter of the wrong length; the message starts
`SQL error at line L, column C`) is `OMX_E_ARG`; a feature it does not have yet `OMX_E_UNSUPPORTED`; anything the engine
raises while running the query `OMX_E_FAILED`. `omx_dataset_table(d, "frames", &r)` hands one of
the tables itself out as a result, shared, no copy.

**`delta_timestamps` horizon windows** (F-249). `omx_dataset_windows(d, deltas_sec, n_deltas, columns, n_columns, anchors,
by_col, time_col, tolerance_sec, direction, device, &r)` and `omx_asof_windows(source, anchors, deltas_sec, n_deltas, by_col,
time_col, columns, n_columns, tolerance_sec, direction, device, &r)` (Python `ds.windows` and `robot.windows`) expand `N`
anchor rows across `n_deltas` offsets in seconds (e.g. `{-0.2, -0.1, 0.0}`), clamping each target `t + delta` into its
partition's `[ep_min, ep_max]` span in the source table as LeRobot's `delta_timestamps` does and matching via parallel binary
search (`OMX_ASOF_BACKWARD`, `OMX_ASOF_FORWARD` or `OMX_ASOF_NEAREST`) on CPU or GPU (`OMX_DEVICE_AUTO` / `_CPU` / `_GPU`).
The result holds `N * n_deltas` rows in `(anchor_row, step)` order with `is_pad` (`1` when clamped or past `tolerance_sec >= 0`)
and any `VECTOR(D)` columns laid out contiguously as `[N, n_deltas, D]`.

**Results** (`omx_result`) are read column by column into your buffers, nothing to parse. This was chosen over Arrow IPC
bytes: no flatbuffers to write or read, every value is a plain C array, and a client in any language needs a dozen
calls, not an Arrow library. `omx_result_rows`, `omx_result_columns`, `omx_result_column_name / kind / scale / dim`,
then per column: `omx_result_valid` (1 a value, 0 NULL), `omx_result_int64` (INT; DECIMAL as the scaled integer; DATE as
days since 1970; TIMESTAMP as nanoseconds since 1970, `scale == 1` for UTC and `0` for naive; BOOL 0 / 1; TEXT as
dictionary codes, with `omx_result_word_count` / `omx_result_word(code)` for the
words), `omx_result_float64` (FLOAT), `omx_result_vectors` (VECTOR: rows * dim float32, row-major). A buffer is at least
rows (or rows * dim) values; a smaller one, or a reader of another kind, is `OMX_E_ARG`. A result outlives its dataset.
For Arrow consumers the same tables also go out zero copy through the Arrow C Data Interface (F-235, the next section).

**Frames.** `omx_dataset_frames(d, camera, episodes, times, n, dst, dst_bytes)` returns uint8 `(n, 3, H, W)` for n
(episode, seconds) rows, seconds from each episode's start clamped into it (`[0, to - from - 1 ms]`, as
`omxcore.robot.frames`), in your order, from any number of files; `omx_dataset_frame_size(d, camera, episode, hw)`
gives H and W. A decoder per MP4 file (NVDEC, or the one `omx_dataset_set_decoder` chose, F-240) is opened on first use and kept, at most 16 at once
(`omx_dataset_decoders_open(d)` says how many). A file past the 16th takes over the hardware decoder of the least recently used file with the
same codec and picture size, or, with none like that, the least recently used one's is destroyed and a new one made (`omx_dataset_decoders_made(d)` counts the ones created; F-263). All are closed by `omx_dataset_free`. A dav1d
decoder runs min(cores, 8) threads a session (`OMX_DAV1D_THREADS=N` sets it; 0 = every core), so 16 open decoders stay
within a few times the machine's cores. Every
check comes before any file is opened or anything allocated: camera, episodes and NaN times (`OMX_E_ARG`), each file
inside the dataset's folder with links resolved, or in its Hugging Face repo's blobs (`OMX_E_FORMAT`, the trust model
below), files (`OMX_E_IO`), NVDEC (`OMX_E_NO_GPU`), `dst_bytes`, and the device memory the call holds at its
peak (the output, plus the largest file's batch when the rows span several files; the size from info.json's
`video.height` / `video.width`) against 90% of the GPU's free memory (`OMX_E_BUDGET`).

**An untrusted folder.** `omx_dataset_open` is `OMX_E_FORMAT` for a `video_path`, camera key or `data_path` that makes an
absolute path or one with a `..` part, a backslash or a NUL, and for a `\u0000` in info.json (`omx_dataset_robot` and
`omx_dataset_camera` hand out C strings, one copy per value). Folders that are links are not entered when the Parquet
files are found (16 folders deep, 100,000 files of one kind and 1,000,000 entries walked at most).

**The trust model.** A dataset folder is untrusted: anyone may have made it (an extracted tarball, a download), and the
library reads from it only files that belong to it. Every file it opens (meta/info.json, meta/tasks.parquet, every
episodes and data file, every MP4 before a decoder opens it) must, with every link resolved, be inside the dataset's
folder, or, when the folder is a Hugging Face snapshot `<hub>/datasets--<org>--<name>/snapshots/<rev>`, in that same
repo's `blobs/` (or the hub-wide `<hub>/blobs/<xx>/` store some installs keep, reached through the repo's own `blobs/`,
and only when `<hub>` is the caller's real Hugging Face cache: `HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`).
Anything else is `OMX_E_FORMAT` ("... is outside the dataset folder ...: refused"): a link in the folder cannot hand the
library another dataset's MP4 or any Parquet file the calling user can read. Links that stay inside the folder are read.
On Linux the file that was opened is checked again by the real path of `/proc/self/fd/N` and read through it, so a link
swapped between the check and the open is refused too (macOS: the check before the open only). A folder that resolves
to `/` is refused, and so is a path that exists but cannot be resolved (fail closed). Hard links cannot be told apart
from the file itself: a local user who can hard-link another file into the folder can have it read (an extracted tarball
cannot create hard links to outside files). The library does not judge what a file holds beyond parsing it (a malformed one is `OMX_E_FORMAT`),
and it trusts the links inside the caller's own Hugging Face cache (huggingface_hub writes them). `omx_dataset_frames_device` keeps the frames on the GPU as an
`omx_frames` handle (the rules above).

From Python (`robot.open(folder)`, the facade over `omxcore.robot._lib.Dataset`):

```python
import omxcore.robot as robot

with robot.open(folder) as ds:
    ds.sql("SELECT task, count(*) AS n FROM episodes GROUP BY task")           # a pyarrow Table
    ds.sql('SELECT "index", dot("observation.state", ?) AS s FROM frames ORDER BY s DESC LIMIT 10', q)
    ds.table("frames")                                                         # the whole table, zero copy (F-235; VECTOR as fixed_size_list)
    ds.decode(17, [0.0, 0.5])                                                  # Frames uint8 (2, 3, H, W), first camera
    ds.decode([(0, 1.0), (49, 2.5)], camera="observation.images.wrist")
```

**Export** (F-229). `omx_dataset_export(d, episodes, n, out_dir)` writes n whole episodes (int64 `episode_index`
values, renumbered 0..n-1 in that order) as a LeRobot v3 dataset in `out_dir` that `lerobot` loads unchanged;
`omx_dataset_export_moments(d, episodes, t0, t1, n, out_dir)` writes n ranges instead, range i the rows of
`episodes[i]` with `t0[i] <= timestamp < t1[i]`, re-based as new episode i (frame_index and timestamp from 0). Video is
never re-encoded: the source MP4 files are hard-linked (else copied) at their original paths and each episode points at
its original span of them (a range's span starts at its first frame). The folder must be new or empty and outside the
source. `OMX_E_ARG`: n outside 1 .. 2^24, a NULL array, an unknown or repeated episode, a range with a NaN, `t1 <= t0`
or no rows, an output folder that is not empty or is inside the source, an info.json video or data path that is not the
export's own (a video path not an `.mp4` or under `meta/`, a data path not a `.parquet` or under `meta/`); `OMX_E_IO`: a
file could not be read or written; `OMX_E_FORMAT`: a dataset file outside the dataset folder. Refusals write nothing, and
a failure while writing removes what was written (`out_dir` is as it was); nothing is ever written through an existing
file or link. The status comes from the prefix the export puts on its message. What each file holds:
`docs/omxcore-mojo-api.md` section 8f, "Export".

```
int64_t eps[3] = {31, 4, 17};
if (omx_dataset_export(d, eps, 3, "out/picked") != OMX_OK) fprintf(stderr, "%s\n", omx_last_error());
int64_t ep[2] = {4, 17}; double t0[2] = {1.0, 0.5}, t1[2] = {3.0, 2.0};
omx_dataset_export_moments(d, ep, t0, t1, 2, "out/moments");
```

From Python: `ds.export(out, episodes=[31, 4, 17])` (or a table with an `episode_index` column, a search result's
rows) and `ds.export(out, ranges=[(4, 1.0, 3.0)])` return the folder; a non-empty folder raises `FileExistsError`,
other refusals `ValueError`.

Tests: `tests/c/test_robot_capi.c` (every function and its error paths on SO-100 pick-place),
`tests/test_robot_export_native.py` (lerobot loads the export), `tests/test_robot_dataset_native.py` (robotics env: the tables equal the oracle's,
`tests/reference/robot_ref/dataset.py`, column by column on SO-100 and LIBERO, SQL equals DuckDB over the oracle's tables, frames within 3/255
of `tests/reference/robot_ref/decode.py`).

## Tables through the Arrow C Data Interface (F-235)

A result, or a dataset's table, also goes out as the Arrow project's C structs, so pyarrow, Polars, DuckDB, arrow-rs or
nanoarrow read it with no copy of its big columns and no Arrow library on the engine's side. The structs
(`struct ArrowSchema`, `struct ArrowArray`, `struct ArrowArrayStream`) are declared in `omxcore_robot.h` under the spec's
own guards (`ARROW_C_DATA_INTERFACE`, `ARROW_C_STREAM_INTERFACE`), so they come from the header alone, or from Arrow's own
header when a program includes that first. The spec: <https://arrow.apache.org/docs/format/CDataInterface.html>.

| Call | What it writes |
| --- | --- |
| `omx_result_arrow(r, &schema, &array)` | the result as one struct array (`"+s"`, a child a column); either pointer may be NULL |
| `omx_result_arrow_stream(r, chunk_rows, &stream)` | an `ArrowArrayStream` of batches of `chunk_rows` rows (0: one batch; no rows: no batch) |
| `omx_dataset_table_arrow(d, "frames", &schema, &array)` | the same for a dataset's table, without a result handle |
| `omx_dataset_table_arrow_stream(d, "frames", chunk_rows, &stream)` | the stream form |
| `omx_result_column_data(r, c)` | the engine's own buffer of column c: 8-byte slots, or a VECTOR's float32 rows; NULL with `OMX_E_UNSUPPORTED` for a column kept in narrower values (small numbers read from Parquet) and for a 128-bit wide one |

| Engine kind | Arrow type (format) | Crosses |
| --- | --- | --- |
| INT | int64 (`l`) | **zero copy**: the engine's value slots |
| FLOAT | float64 (`g`) | **zero copy**: the slots hold the float64's bits |
| TIMESTAMP | timestamp[ns] (`tsn:` / `tsn:UTC`) | **zero copy**: int64 nanoseconds since 1970-01-01 |
| TEXT | dictionary: int64 indices (`l`) over utf8 words (`u`; large_utf8 `U` past 2^31 - 1 bytes) | indices **zero copy** (the codes); the words copied once a call |
| VECTOR | fixed_size_list<float32, d> (`+w:d`, child `item` `f`) | **zero copy**: the row-major float32 rows |
| BOOL | boolean (`b`) | converted: bits from the 0 / 1 slots |
| DATE | date32 (`tdD`) | converted: int32 days |
| DECIMAL | decimal128(19, scale) (`d:19,s`) | converted: 16-byte little-endian integers (an int64 holds 19 digits) |
| a total past int64 (wide SUM) | decimal128(38, scale) (`d:38,s`) | converted from the lower and upper words |

Validity bitmaps are the engine's own (Arrow's layout already) for zero-copy columns; a column with no NULL in the rows
exported has no bitmap. In a batch that does not start at row 0 the zero-copy columns carry `offset` = its first row; the
converted ones start at 0 (their bitmap shifted when the batch does not start on a byte).

**Ownership, the spec's release rules.** What these calls write is yours to release, once, through its own `release`
callback; a released struct has `release == NULL` (this library's callbacks do nothing when called again). Each exported
array holds a reference to the engine's columns itself, so `omx_result_free` and `omx_dataset_free` may come first: the
arrays stay valid until released. A child may be moved out of an array (the spec's "moving child arrays") and released
after its parent; release may run on any thread. On a failure the outputs are left released. Errors: `OMX_E_HANDLE`,
`OMX_E_ARG` (NULL outputs, a negative `chunk_rows`, an unknown table), `OMX_E_FAILED` (out of memory for the dictionaries
or converted buffers); a stream's `get_schema` / `get_next` return 0 or `ENOMEM` with `get_last_error` saying why.

```
struct ArrowArrayStream st;
if (omx_dataset_table_arrow_stream(d, "frames", 65536, &st) != OMX_OK) fprintf(stderr, "%s\n", omx_last_error());
omx_dataset_free(d);                                   /* the stream keeps the table */
struct ArrowSchema sch;
struct ArrowArray batch;
st.get_schema(&st, &sch);
while (st.get_next(&st, &batch) == 0 && batch.release != NULL) {
    /* batch.children[c]->buffers[1] is the engine's int64 / float64 / float32 data, from batch.children[c]->offset */
    batch.release(&batch);
}
sch.release(&sch);
st.release(&st);
```

From Python, `native.Dataset.table(name)`, `.sql(query)` and `Result.to_arrow()` come back through the stream
(`pa.RecordBatchReader._import_from_c`): pyarrow tables whose buffers are the engine's, alive after the dataset is
closed; `Result.to_reader(chunk_rows)` / `Dataset.table_reader(name, chunk_rows)` give the batches, and a `Result` has
`__arrow_c_stream__`, so `polars.DataFrame(result)` and DuckDB's `FROM result` read it directly. TEXT columns are
dictionary columns (`.cast(pa.string())` decodes them). The column-by-column copy stays for one release:
`to_arrow(copy=True)`, `table(name, copy=True)`, and it is used by a library built before F-235.
Tests: `tests/c/test_robot_capi.c` (`test_arrow`: struct offsets from the header alone, zero-copy addresses, reads after
both frees, a moved child, a stream in 5,000-row batches, BOOL / DATE / DECIMAL and NULLs in 13-row batches),
`mojo/tests/test_arrowc.mojo` (every kind with NULLs, a NULL vector row, a wide column, chunks off a byte boundary),
`tests/test_robot_arrow.py` (pyarrow, Polars and DuckDB: equal to the copy path on the four cached datasets and to
pyarrow reading the Parquet; the buffer addresses; many tables alive at once).

## The moments index and search (F-237)

An `omx_index` is a moments table (`dataset`, `robot`, `episode`, `t`, `task`, `seconds`, `vector`: the format
`omxcore.robot` saves, so pools made by either side load in the other), the embedder that made its vectors, and the engine's
ranking over them (CPU SIMD or the GPU kernels of `omx_vec`, built on the first search). Make one from a saved pool
(`omx_index_open`) or from a dataset plus vectors you computed (`omx_index_create`, then `omx_index_add` for host vectors or
`omx_index_add_device` for float32 vectors already in GPU memory on `device_id` 0 — `omx_vec_add_rows_device` is the matching
GPU handoff on `omx_vec`, keeping vectors on the device with no host round trip; F-245); save it
with `omx_index_save` (Parquet; the embedder's JSON under the key-value key `omxcore.embedder`, written back byte for byte as it
was read).

```
omx_index *idx;
omx_status s = omx_index_open("build/robotics/index.parquet", &idx);
const char *names[1] = {"lerobot/svla_so100_pickplace"};
int64_t eps[1] = {3};
omx_search_query q = {0};
q.size = sizeof q;                                   /* fields added later go after `device` */
q.kind = OMX_QUERY_LIKE;                             /* or OMX_QUERY_VECTOR with q.vector / q.dim */
q.n_like = 1; q.like_datasets = names; q.like_episodes = eps;
q.where = "t > 2 AND task LIKE '%cube%'";           /* SQL over the moments' columns, run by the engine's filter */
q.k = 5; q.unit = OMX_UNIT_EPISODE; q.exclude_examples = 1; q.device = OMX_DEVICE_AUTO;
omx_result *hits;
s = omx_index_search(idx, &q, &hits);                /* dataset, episode, task, robot, score, row: best first */
```

The rules (the torch reference's, which the tests compare in every unit on the 29,124-moment pool, CPU and GPU): by a vector, unit
episode ranks each episode by its best moment and unit moment every moment; by example, the query is the mean of the examples'
episodes' normalised mean vectors, normalised, unit episode ranks the episodes' own mean vectors, and the examples are left out
unless `exclude_examples` is 0. `where` selects moments (so `t` works in both units: an episode answers with its best kept moment,
or, by example, when one of its moments is kept); `keep` is your own bitmap over the moments, ANDed with it. Ties go to the lower
row. A phrase is a vector in C: embed it with the index's embedder, and ask `omx_index_check_embedder` first (`OMX_E_MISMATCH` for
another model or width). `omx_dataset_attach_index(d, idx, name)` registers the index's moments of that dataset as SQL table
`moments` of `d`, so `SELECT episode, max(dot(vector, ?)) AS s FROM moments WHERE ... GROUP BY episode ORDER BY s DESC LIMIT k`
ranks as the search does. In Python: `robot.load_index(path)` (`robot.MomentIndex`), `index.search(like= | phrase= | vector=,
where=, k=, unit=)` (a pyarrow table), `ds.use_index(path_or_index)` + `ds.search(...)` (limited to the dataset), `index.add(ds,
episodes, t, vectors)`, `index.save(path)`.

Tests: `tests/c/test_robot_capi.c` (`test_index`: every function and refusal against a brute force, CPU and GPU, save / open,
the SQL table), `tests/test_robot_index_native.py` (equal to the reference on the real pool; where masks equal DuckDB's; the
embedder metadata byte-stable; two datasets added equal the reference's concatenated pool).

## A worked example in Python

The engine's primitives `robot.VectorIndex` and `robot.Video` (from the ctypes layer `omxcore.robot._lib`; no torch needed):

```python
import numpy as np
import omxcore.robot as robot

idx = robot.VectorIndex(768, model_id="google/embeddinggemma-2", normalized=True)
idx.add_rows(vectors, groups)          # float32 (n, 768), int64 (n,) or None; unit-length rows are checked
idx.build(gpu=True)

q = idx.group_vector([3, 9])           # "like episodes 3 and 9"
ids, scores = idx.search(q, k=24, unit="group_mean", exclude=[3, 9])
ids, scores = idx.search(phrase_vec, k=10, unit="group_max", keep=robot_is_panda)   # boolean mask over rows

with robot.Video("file-000.mp4") as v:
    frames = v.frames([0.0, 1.5])      # NumPy uint8 (2, 3, H, W)
    dev = v.frames_device([0.0, 1.5])  # stays on the GPU

import torch
t = torch.as_tensor(dev, device="cuda")   # zero copy through __cuda_array_interface__; keep `dev` alive while t is used
x = t.float().mean()                       # queued on torch's stream
dev.release()                              # waits for torch's streams on the device, then frees (also close(), `with`, GC)
dev.release(stream=s)                      # or wait on just the stream (or event) the frames were read on
```

`keep=` is a boolean mask (one entry an id); a filter already packed as the engine's bitmap goes in `bitmap=`
(`omxcore.robot._lib.bitmap(mask)` packs one). A `keep` of any other dtype raises `TypeError`, since a uint8 array of 0 / 1 and a
packed bitmap look alike. Its length must be the unit's id count exactly (rows for `rows` and `group_max`, groups for
`group_mean`; `ceil(ids / 8)` bytes for `bitmap=`), else `ValueError`: a mask one short packs into the same bytes and
would drop the last id silently. A closed `VectorIndex`, `Video` or `DeviceFrames` raises `robot.ClosedError` (a
`ValueError`) from every method.

Errors raise the `omxcore.robot.errors` class of the status (the table above): each is an `OmxError` with `.status`
(-6), `.code` ("OMX_E_FORMAT"), `.message` and `.hint`, and also the builtin it was before ABI 2 (`ArgError` a
`ValueError`, `FileError` a `FileNotFoundError` ...), so `except ValueError` still catches a bad argument. `BudgetError`
(a `MemoryError`) has `.needed`, `.available` and `.max_frames`. `_lib.EngineError` is `OmxError` and
`_lib.NoGPUError` the errors module's, kept for one release. `str(e)` is "OMX_E_FORMAT: message", then the hint. The
library is found at `$OMXCORE_ROBOT_LIB`, else `build/libomxcore_robot.so`.

The torch implementation (`tests/reference/robot_ref/search.py`, the tests' oracle since F-243) is the reference:
`tests/test_robot_native_capi.py` checks the C interface gives its answers on the 29,124-moment pool in every unit, on
the CPU and the GPU, and that frames equal PyAV's (mean absolute difference under 1/255 on the LeRobot files).

A saved pool (`idx.save(path)`, `python -m omxcore.robot embed`) records its embedder (`model_id`, `dim`, `normalized`)
in the Parquet key-value metadata under `omxcore.embedder` (JSON). `robot.load_index(path)` reads it, and a phrase embedded
by a plugin of another model, width or normalisation (`search --embedder`, `idx.search(phrase=..., embedder=plugin)`,
`idx.check_embedder(plugin)`) is refused with `EmbedderMismatch` (`OMX_E_MISMATCH`, a `ValueError`; `robot.EmbedderMismatch`,
also in `omxcore.robot.errors`), as is a query vector of another width. With no `embedder=`, a phrase is embedded by the
plugin the index records (`robot.plugins.get("embedder", name)`: made once, then reused).

`python -m omxcore.robot` answers every error the same way: with `--json`, `{"error": {"code": "OMX_E_UNSUPPORTED",
"message": "...", "hint": "..."}}` on stdout and nothing on stderr; otherwise one line on stderr, `python -m
omxcore.robot: error: <message> (hint: ...)`, no traceback. Exit status 0 success, 1 an error, 2 a usage error (the
command line, and an `--embedder` of another model than the index records).

## Embedder plugins

The engine never loads a model. A plugin owns one and hands the engine float32 rows; the engine records what made them.

**The contract** is three facts and two functions:

| | Meaning |
| --- | --- |
| `model_id` | a stable model name and revision, e.g. `google/embeddinggemma-2` |
| `dim` | the width of every vector |
| `normalized` | every vector has unit length (so dot product = cosine); the engine then checks each row it is given |
| `embed_frames(frames)` | uint8 `(n, 3, H, W)` (host, or on the GPU as `omx_video_frames_device` gives them) to float32 `(n, dim)` |
| `embed_text(texts)` | strings to float32 `(n, dim)` (a frames-only model may refuse) |

Since F-239 the engine runs the whole flow itself through a registered plugin's function table: `omx_dataset_embed`
(`ds.embed(...)`, `mx robot embed`), [below](#the-embed-pipeline-f-239). The primitive flow stays for vectors made
outside the engine. In C the facts are `omx_embedder_info` and `omx_vec_set_embedder`; the functions are the plugin's own (the
engine calls them only through the table). The primitive flow is the same in every language:

1. `omx_vec_create(info.dim)`, `omx_vec_set_embedder(h, info.model_id, info.dim, info.normalized)`;
2. per batch: decode frames with `omx_video_frames` / `omx_video_frames_device`, embed them in the plugin, then
   `omx_vec_add_rows(h, rows, n, episode_ids)`;
3. `omx_vec_build(h, 1)`; a phrase goes through the plugin's `embed_text` to the query of `omx_vec_search`.

In Python a plugin is any object with those attributes and methods (`omxcore.robot.plugins.Embedder`, checked by
`check_embedder`), found by name:

```python
import omxcore.robot as robot

gemma = robot.plugins.get("embedder", "embeddinggemma")   # the model loads on first use, not here
idx = robot.VectorIndex.for_embedder(gemma)    # records model_id, dim, normalized
idx.add_rows(gemma.embed_frames(frames_on_gpu), episode_ids)
idx.build()
ids, scores = idx.search(gemma.embed_text(["put the mug in the microwave"])[0], k=10, unit="group_max")
```

**Writing one.** A package `omx_<name>` with a factory `plugin(**kwargs)` returning the object, declared as an entry point
(F-238: the group `omxcore.plugins`; the object also says `kind = "embedder"`, `name`, `version`, `abi = 1`, `caps`, see
[Plugins](#plugins-one-registry-for-embedders-readers-and-decoders-f-238)):

```toml
[project.entry-points."omxcore.plugins"]
mymodel = "omx_mymodel:plugin"
```

`pip install` it beside omxcore and `robot.plugins.get("embedder", "mymodel")` finds it (the older group
`omxcore.embedders` and `load_embedder("mymodel")` still work for one release, with a `DeprecationWarning`). In a source checkout,
`plugins/<name>/omx_<name>/` is found without installing. `plugins/embeddinggemma/` is the worked example (EmbeddingGemma
2, 768-d, unit length, 70 vision tokens a frame, image processing on the GPU); `python -m omxcore.robot embed
<datasets> --out pool.parquet [--embedder NAME]` runs a plugin over LeRobot datasets, and `tests/test_robot_plugins.py`
has a ten-line text embedder going end to end through the C interface.

## The embed pipeline (F-239)

`omx_dataset_embed(d, embedder, &opts, &index, &stats)` embeds a dataset's moments with a registered embedder and keeps the
vectors in a moments index. The engine samples the moments (each episode at `i / fps`, `i < max(int(seconds * fps), 1)`),
decodes them with the dataset's decoder ([Video decoders](#video-decoders-f-240): NVDEC on the GPU, else a CPU decoder plugin
such as `plugins/dav1d`) in batches (`opts.batch`, default 256, cut further until a batch fits the memory budget), hands each
batch to the plugin's `embed_frames` (device frames, no host copy, to a plugin with `OMX_CAP_DEVICE_INPUT` when the process has a
GPU; host frames otherwise; `opts.device` can ask for either), checks every row the plugin wrote and adds them to the index,
which records the embedder (`model_id`, `dim`, `normalized`, and the plugin's name and version). The model stays in the plugin:
the engine only calls its table. Without a GPU (`CUDA_VISIBLE_DEVICES=""`, or none) the same call decodes on the CPU through
dav1d and gives the same rows; every plugin then reads host frames (a device-only plugin, or `device` GPU, is `OMX_E_NO_GPU`).

| `omx_embed_options` (72 bytes) | |
| --- | --- |
| `size` | `sizeof(omx_embed_options)` |
| `fps` | moments a second, (0, 1000]; 0 means 1 |
| `camera` | the video feature; NULL: the first |
| `episodes`, `n_episodes` | these episodes in this order; NULL / 0: all |
| `per_task` | at most this many of them per task (0: all) |
| `batch` | frames a call of `embed_frames` (0: 256) |
| `device` | `OMX_EMBED_DEVICE_AUTO` (0) / `_CPU` (1, host frames) / `_GPU` (2, device frames): its own values, not `OMX_DEVICE_*`, so a zeroed struct means AUTO |
| `dataset` | the index's `dataset` value (NULL: the folder name; pass the repo id to match `omxcore.robot`'s pools) |

A struct zeroed with `memset` and given its `size` is the defaults (fps 1, batch 256, device AUTO, every episode, the first
camera). `*into` NULL makes a new index (free it with `omx_index_free`); an index passed in gets the moments added, and must record the
same model (`OMX_E_MISMATCH`). `omx_embed_stats` (may be NULL) gets frames, episodes, batches, `decode_s`, `embed_s`, `wall_s`
and `on_device`.

**What the engine checks** before it keeps a batch, each refusal `OMX_E_PLUGIN` naming the plugin and the row, with nothing
added: the plugin's status (its `last_error` text in the message), a write past `n * dim` floats (rows wider than it declares),
a NaN or an infinity (the buffer starts as NaN, so a row it did not write is caught), and, when it declares `normalized`, a
squared length off 1 by more than 2e-3. The width check reads a guard region of `n * dim` floats past the rows, so a plugin
writing wider rows is caught while its writes stay inside `2 x n x dim` floats; past that it has corrupted memory before the
engine can look. A descriptor the registry does not hold, or one that cannot read the frames `device`
asks for, is `OMX_E_PLUGIN` too. `embed_frames` must be done reading the frames when it returns. A plugin without
`OMX_CAP_THREAD_SAFE` is called by one thread at a time: the engine holds the plugin's call guard around each call, and a
caller that calls the plugin's table itself takes the same guard (`omx_plugin_call_begin(p, &token)` ...
`omx_plugin_call_end(token)`; Python's `NativePlugin.lock()` does), so its calls and the engine's never overlap. The guard is
not re-entrant: never hold it around an engine call into the same plugin.

```
const omx_embedder *mc = (const omx_embedder *)omx_plugin_find(OMX_PLUGIN_EMBEDDER, "meancolor");
omx_embed_options o = { .size = sizeof o, .fps = 1.0, .device = OMX_EMBED_DEVICE_AUTO, .dataset = "lerobot/svla_so100_pickplace" };
omx_index *idx = NULL;
omx_embed_stats st;
if (omx_dataset_embed(d, mc, &o, &idx, &st) == OMX_OK) {        /* a new index recording meancolor */
    omx_index_save(idx, "so100.parquet");                       /* mx robot search so100.parquet --like ...:3 */
    omx_index_free(idx);
}
```

**meancolor** (`plugins/meancolor/`, one C file of 80 lines, `bash plugins/meancolor/build.sh` builds
`plugins/meancolor/build/libomx_meancolor.so`, which the registry finds in a checkout) is the native example: each frame's
mean colour over a 4 x 4 grid (48 values: `mean / 255` per cell and channel), L2-normalised; host frames, no text, thread
safe. It needs no model and no GPU of its own, so the C test (`tests/c/test_robot_embed.c`), Python (`ds.embed("meancolor")`,
`robot.embed([...], "meancolor")`) and `mx robot embed <dataset> --embedder meancolor --out idx.parquet` run the whole flow, and
make the same index bit for bit (`tests/test_robot_embed.py`). Over the three SO-100 datasets it finds an episode of the same
task by example better than chance (R-precision 0.47, chance 0.33): a test embedder, not a model. In Python the same call takes
any plugin, a Python one too (`ds.embed("embeddinggemma")`: its adapter's table is called like a native one, device frames in).

## Plugins: one registry for embedders, readers and decoders (F-238)

One registry inside the engine (`mojo/omxcore/plugins.mojo`) holds every plugin of three kinds, keyed by kind and
name: **embedders** (frames or text in, float32 rows out), **dataset readers** (a source in, the episodes / frames / tasks
tables out) and **video decoders** (packets in, YUV pictures out). C, `mx` and Python see the same registry: C and `mx`
directly (native plugins only: `mx` links no Python), Python through `omxcore.robot.plugins`, which also adapts Python
plugins into it. The rules in full are in the header's "plugins" section; the design is docs/design/robot-api.md 4.

### The descriptor

A plugin is a **descriptor**: a C struct that starts with the common header `omx_plugin`, then its kind's function table.
Offsets on a 64-bit machine (`tests/c/test_robot_plugins.c` checks each with `offsetof`; the engine reads these offsets,
`omxcore.robot.plugins`' ctypes structs are checked against the same numbers, and so is this table:
`tests/test_robot_plugin_registry.py::test_the_docs_layout_table_matches_c`):

| struct (size) | fields (byte offset) |
| --- | --- |
| `omx_plugin` (56) | `size` 0 (int64: sizeof the kind's struct), `abi` 8 (int32: `OMX_PLUGIN_ABI_VERSION`, 1), `kind` 12 (int32: `OMX_PLUGIN_EMBEDDER` 1, `_READER` 2, `_DECODER` 3), `name` 16, `version` 24, `caps` 32 (uint64 `OMX_CAP_*`), `self` 40 (passed back to every function), `last_error` 48 (`const char *(*)(void *self)`, may be NULL) |
| `omx_embedder` (112) | `base` 0, `info` 56 (`omx_embedder_info`, 40 bytes, at 56 .. 95: `model_id` 56, `dim` 64, `normalized` 72, `plugin` 80, `plugin_version` 88), `embed_frames` 96, `embed_text` 104 (NULL without `OMX_CAP_TEXT`) |
| `omx_reader` (112) | `base` 0, `probe` 56, `open` 64, `info` 72, `table` 80 (an Arrow C stream), `decode` 88 and `frame_size` 96 (`OMX_CAP_OWN_FRAMES` only), `close` 104 |
| `omx_decoder` (104) | `base` 0, `codecs` 56 (`"av01"`, `"avc1,hvc1"`), `open` 64, `send` 72, `receive` 80 (`OMX_DECODER_AGAIN` when it needs more input), `flush` 88, `close` 96 |
| `omx_frames_view` (56) | what `embed_frames` reads: `n`, `channels`, `height`, `width`, `on_device`, `device_id`, `data` (uint8 planar RGB) |
| `omx_picture` (96) | what `receive` writes: `width`, `height`, `on_device`, `device_id`, `plane[3]`, `pitch[3]`, `layout` (`OMX_YUV_I420` / `OMX_YUV_NV12`), `pts` |

Capability flags (`caps`): `OMX_CAP_THREAD_SAFE` (bit 0, any kind); embedders `OMX_CAP_TEXT`, `OMX_CAP_DEVICE_INPUT`,
`OMX_CAP_HOST_INPUT` (bits 8-10); readers `OMX_CAP_VIDEO_REFS`, `OMX_CAP_OWN_FRAMES`, `OMX_CAP_VECTORS` (bits 16-18); decoders
`OMX_CAP_HOST_OUTPUT`, `OMX_CAP_DEVICE_OUTPUT` (bits 24-25). Python plugins name the same flags in a set:
`caps = {"text", "device_input"}`.

**Versioning.** `size` says how much of the struct the plugin was built with; the engine reads nothing past it. A later
plugin ABI adds optional fields at the end (gated by `size` and a cap flag) without a bump; only a change to an existing
field bumps `OMX_PLUGIN_ABI_VERSION`, and a descriptor of another ABI is refused. `omx_plugin_entry` receives the engine's
ABI, so one library can serve several.

**What the engine checks** when it registers a descriptor (each refusal is `OMX_E_PLUGIN`, its message naming the plugin,
the library and the rule): `size` at least the header (56) and, for a library, the kind's whole struct; `abi` 1; a known
`kind`; `name` 1 .. 64 of `[a-z0-9_]`; `version` 1 .. 256 bytes of text; the kind's functions not NULL (embedder
`embed_frames`, and `embed_text` with `OMX_CAP_TEXT`; reader `probe`, `open`, `info`, `table`, `close`, and `decode` /
`frame_size` with `OMX_CAP_OWN_FRAMES`; decoder `codecs`, `open`, `send`, `receive`, `flush`, `close`, and an output cap);
an embedder's `info` (`model_id` 1 .. 4096 bytes, `dim` 1 .. 65536, `normalized` 0 / 1); no plugin of the same kind and
name already registered. A plugin's functions return `omx_status`, never abort or print, and leave the reason for
`last_error(self)`, which the engine copies at once. The engine calls one plugin session from one thread at a time unless
the plugin sets `OMX_CAP_THREAD_SAFE`: the engine holds a mutex of that plugin's around each call into it, and Python's
`NativePlugin` a lock of its own per descriptor (`with plugin.lock(): ...` when you call `.table` yourself). The two locks are
separate: a Python call and an engine call into one plugin can overlap until the engine exports its guard (D-W238-12, F-239),
so a plugin without `OMX_CAP_THREAD_SAFE` should be called from one side at a time.

### Where plugins come from

**Trust.** A plugin is code running inside your process, with your rights: there is no sandbox. Opening a library runs its
constructors at once, before the engine reads `omx_plugin_entry` or checks a single field, so every check on a descriptor
protects against mistakes, not against a hostile library. What the engine controls is which files it opens, and so anyone who
can write to a folder it scans can run code in every program that uses the engine. The scan therefore refuses (each listed
under `refused` with the reason, nothing in it opened):

- a relative folder in `OMXCORE_PLUGIN_PATH` (`.`, `build/plugins`): it would be read against whatever the current directory
  happens to be; empty entries are skipped (never "the current directory");
- a folder owned by neither you nor root, or writable by group or others unless it is sticky (a `/tmp`-like folder, where
  others can add files but each file is then judged by its owner);
- a library file, scanned or passed to `omx_plugin_load`, owned by neither you nor root, writable by group or others, or named
  by a link owned by someone else.

Libraries open `RTLD_NOW | RTLD_LOCAL`, so one plugin's exported symbols never bind another's (a refused library's neither;
it stays loaded, since its constructors may have left threads or handlers behind). The checks run just before `dlopen`: a
folder you own and keep `go-w` is what makes them mean anything.

In this order of precedence (a later plugin with a kind and name already taken is refused, and listed with the reason):

1. **Built in**: readers `lerobot` and `mcap` (declared by the robot code, `robot/readers/`, F-310), decoder `nvdec` (the core's). Their descriptors are header-only (`size` 56: the engine runs them
   itself; F-240 / F-241 put them behind the same tables).
2. **Libraries**: on the registry's first use in a process (any `omx_plugin_*` call), every `*.so` / `*.dylib` in, in order,
   the folders of **`OMXCORE_PLUGIN_PATH`** (colon-separated, absolute), `<the folder of libomxcore_robot.so>/omxcore/plugins/`,
   and in a source checkout `plugins/<name>/build/` (sorted). A checkout is the library's parent folder holding
   `include/omxcore_robot.h`, `plugins/` *and* a `.git` (folder, or a worktree's file): the header and `plugins/` alone also
   match a conda / pixi prefix that installs the header, which must not scan `$PREFIX/plugins/*/build`. A library that does not load, exports no `omx_plugin_entry`, serves no
   descriptor for this ABI or returns one that breaks a rule is refused whole; during this scan a refusal is not an error of
   the call that triggered it (`omx_plugin_registry_json` lists it). `omx_plugin_load(path)` loads one more at any time and
   returns the refusal as its status (`OMX_E_IO` for a missing file). A library is read once (the same real path again is
   `OMX_OK`) and never unloaded.
3. **In process**: `omx_plugin_register(&descriptor)`, for a program that links a plugin in, and for Python's adapters.
   A registered descriptor may be header-only (a front end runs it).

### The calls

| | |
| --- | --- |
| `omx_plugin_register(p)` | register an in-process descriptor (valid for the process) |
| `omx_plugin_load(path)` | load a library now |
| `omx_plugin_count(kind)` | plugins of a kind, `0` for every kind |
| `omx_plugin_at(kind, i)` | the i-th, in registration order (built-ins first) |
| `omx_plugin_find(kind, name)` | by name; NULL with `OMX_E_PLUGIN` naming what is there and the folders searched |
| `omx_plugin_info_json(p)` | `{"kind", "name", "version", "abi", "size", "caps", "caps_bits", "source", "path", "table", ...}` plus embedder `model_id` / `dim` / `normalized`, decoder `codecs` |
| `omx_plugin_registry_json()` | `{"abi", "search_path", "plugins": [...], "refused": [{"path", "kind", "name", "reason"}]}` |
| `omx_plugin_call_begin(p, &token)`, `omx_plugin_call_end(token)` | hold the plugin's call guard around your own call into its table (token NULL for a thread-safe plugin): the mutex the engine holds around its calls, so they never overlap; not re-entrant (F-239b) |

A found plugin is called through its table: cast the `const omx_plugin *` to the kind's struct when its `size` covers it.
```
const omx_plugin *p = omx_plugin_find(OMX_PLUGIN_EMBEDDER, "meancolor");
const omx_embedder *e = (const omx_embedder *)p;           /* p->size >= sizeof(omx_embedder) */
omx_frames_view v = { .n = n, .channels = 3, .height = h, .width = w, .data = frames };
void *token;                                               /* the engine may call the plugin from another thread now */
omx_plugin_call_begin(p, &token);                          /* waits for its call to end (NULL: a thread-safe plugin) */
omx_status s = e->embed_frames(p->self, &v, rows);          /* rows: n * e->info.dim floats */
omx_plugin_call_end(token);
```

A plugin's `last_error(self)` returns a NUL-terminated string that stays valid until its next call; the engine copies at most
4,096 bytes of it at once (non-printable bytes as `?`).

### A minimal plugin in C

One embedder (each frame's mean red, green and blue, plus a constant, normalised to unit length), the whole library. Build
it with `cc -shared -fPIC -I include meanrgb.c -o build/plugins/libmeanrgb.so -lm` and point `OMXCORE_PLUGIN_PATH` at
`$PWD/build/plugins`, an absolute path (relative entries are refused; the docs test compiles and loads it):

```c plugin
#include <math.h>
#include <stddef.h>
#include "omxcore_robot.h"

static const char *last_error(void *self) { (void)self; return "frames must have 3 channels"; }

static omx_status embed_frames(void *self, const omx_frames_view *f, float *out) {
    (void)self;
    if (f->channels != 3 || f->on_device) return OMX_E_ARG;
    int64_t px = f->height * f->width;
    for (int64_t i = 0; i < f->n; i++) {
        double v[4] = { 0, 0, 0, 255 }, norm = 0;
        for (int c = 0; c < 3; c++) {
            for (int64_t k = 0; k < px; k++) v[c] += f->data[(i * 3 + c) * px + k];
            v[c] /= (double)px;
        }
        for (int j = 0; j < 4; j++) norm += v[j] * v[j];
        for (int j = 0; j < 4; j++) out[i * 4 + j] = (float)(v[j] / sqrt(norm));
    }
    return OMX_OK;
}

static const omx_embedder meanrgb = {
    .base = { .size = sizeof(omx_embedder), .abi = OMX_PLUGIN_ABI_VERSION, .kind = OMX_PLUGIN_EMBEDDER,
              .name = "meanrgb", .version = "1.0", .caps = OMX_CAP_HOST_INPUT | OMX_CAP_THREAD_SAFE,
              .self = NULL, .last_error = last_error },
    .info = { .model_id = "example/meanrgb@1", .dim = 4, .normalized = 1 },
    .embed_frames = embed_frames,
    .embed_text = NULL,                          /* no OMX_CAP_TEXT */
};

const omx_plugin *const *omx_plugin_entry(int32_t host_abi, int64_t *count) {
    static const omx_plugin *entries[] = { &meanrgb.base };
    if (host_abi != OMX_PLUGIN_ABI_VERSION) { *count = 0; return NULL; }
    *count = 1;
    return entries;
}
```

### Python

```python
import omxcore.robot as robot

robot.plugins.list()                              # every plugin: PluginInfo(kind, name, version, abi, caps, source, path, ...)
robot.plugins.list("decoder")                     # one kind
m = robot.plugins.get("embedder", "meanrgb")      # a native plugin: NativePlugin (model_id, dim, embed_frames(frames) over its table)
g = robot.plugins.get("embedder", "embeddinggemma")   # a Python plugin: the object its factory made
robot.plugins.load_library("build/plugins/libmeanrgb.so")   # a library now (else found on OMXCORE_PLUGIN_PATH)
robot.plugins.register(MyEmbedder())              # an object of your own, now in the engine's registry too
robot.plugins.refused()                           # what was refused, with the reason
```

Python plugins are found through the entry point group **`omxcore.plugins`**: an entry point loads to a factory
`plugin(**options)` (cheap: load a model on first use, since `list()` makes one of each) returning an object with `kind`,
`name`, `version`, `abi`, `caps` and its kind's methods, or to a string, the path of a native library. The group
`omxcore.embedders` is still read as embedders for one release (`DeprecationWarning`), as is `load_embedder(name)`; an
F-230 embedder without `kind` / `name` / `version` / `caps` gets kind embedder, the entry point's name and `text` in its
caps. A Python plugin is adapted into the engine's registry when first made: an embedder gets a full `omx_embedder` table
whose functions are ctypes callbacks into the object (so C code, and the engine's embed pipeline in F-239, call it like a
native one; `tests/test_robot_plugin_registry.py` calls one from C), a reader a full `omx_reader` table likewise (F-241,
"Reader plugins" below), decoders a header-only entry until their adapter.

## Video decoders (F-240)

A decoder plugin is codec-level: packets in, 8-bit YUV 4:2:0 pictures out (`omx_decoder`, `omx_picture`; the header's
"How the engine drives a decoder" has the rules). The engine keeps the MP4 file, the seek plan, batching, budgets and the
YUV -> RGB conversion, so every decoder's frames are the same bytes. `nvdec` is built in; `plugins/dav1d` (AV1 on the CPU,
`bash plugins/dav1d/build.sh`) is the example plugin, and with it a machine without a GPU decodes (host frames only: the
`_device` calls are `OMX_E_NO_GPU` there). `plugins/videotoolbox` (macOS, `bash plugins/videotoolbox/build.sh`) decodes H.264,
HEVC and AV1 on a Mac's media engine; its pictures go to the GPU through host memory (F-253).
On a Mac ask for frames in host memory: they are faster than frames on the GPU (M4, 24% to 128% more frames a second),
because MAX cannot read a Metal buffer it did not make, so frames for the GPU always cost a copy there (F-262).

```
omx_dataset_set_decoder(d, "dav1d");            /* "auto" (default): NVDEC on a GPU, else the first CPU plugin for the codec
                                                   whose session opens (one that cannot, e.g. libdav1d missing, is skipped) */
omx_dataset_frames(d, cam, eps, ts, n, dst, dst_bytes);
omx_video *v;
omx_video_open_with("file.mp4", "auto", &v);    /* omx_video_open stays NVDEC only */
puts(omx_video_decoder(v));                     /* "nvdec", "dav1d", "videotoolbox" */
```

A plugin's statuses, picture layout, sizes and pitches (U and V of one pitch) are checked, a decoder that yields pictures for
ever or never is refused, and nothing it does wrong (short of handing out bad plane addresses: those are trusted) crashes the
process, with or without a GPU
(tests/test_robot_decoders.py, tests/c/decoder_misbehave.c).


## Reader plugins: any source into the engine's three tables (F-241)

A reader turns a source (a folder of HDF5 episodes, an MCAP bag, a TFRecord set) into the tables every verb works on:
`episodes`, `frames`, `tasks`, plus an info JSON object. Its descriptor is `omx_reader` (the header has the table and,
under "dataset readers (F-241)", the rules in full); tables cross as **Arrow C streams**, so a Python reader hands back
pyarrow tables and a C reader uses nanoarrow or Arrow C++. The built-in `lerobot` reader fills the same `Dataset` itself
and meets the same checks.

```
omx_dataset *d;
omx_dataset_open_with("data/sim_insertion", "auto", &d);   /* or a reader's name; omx_dataset_open(path) is "auto" */
omx_dataset_open_options("bag.mcap", "mcap", "{\"fps\":50}", &d);   /* F-250: built-in MCAP reader with options JSON */
puts(omx_dataset_reader(d));                                /* "lerobot", "mcap", "aloha_hdf5", ... */
puts(omx_dataset_info_json(d));                             /* {"fps": 50.0, "robot": "aloha_sim", "cameras": [...], ...} */
omx_dataset_frames(d, "top", eps, ts, n, dst, dst_bytes);   /* an OWN_FRAMES reader's decode; else the video decoders */

omx_result *topic_tbl;
int64_t chunks_total = 0, chunks_read = 0;
omx_mcap_topic_table("bag.mcap", "/joint_states", 1, t0_ns, 1, t1_ns, &chunks_total, &chunks_read, &topic_tbl);
```

| What a reader hands over | Checked (OMX_E_FORMAT names the reader, table and column) |
| --- | --- |
| info | a JSON object with `fps` > 0; `repo`, `robot`, `cameras`, `license`, `source_format` read, everything kept |
| episodes | `episode_index` INT (unique), `length` INT, `task` TEXT optional, `seconds` FLOAT optional (the engine adds `task`, `seconds`, `robot` when absent) |
| frames | `episode_index`, `frame_index`, `index`, `task_index` INT, `timestamp` FLOAT; with `VIDEO_REFS` `<camera>.file` TEXT and `<camera>.ts` FLOAT |
| tasks | `task_index` INT, `task` TEXT |
| the tables together (F-241b; every reader, `lerobot` too) | each frame's `episode_index` listed in episodes; each episode's `length` present, 0 or more, and its frames' count; each episode's `seconds` present, finite and 0 or more; every `timestamp` present and finite; a frame with a `<camera>.file` has a present, finite `<camera>.ts` |

Pixels come one of two ways. `OMX_CAP_VIDEO_REFS`: `<camera>.file` names a video the engine's decoders open (one file an
episode and camera); the same trust rule as LeRobot's paths applies to every path a reader reports: no `..` part,
backslash or NUL, and (links resolved) inside the dataset folder, or the open is refused. `OMX_CAP_OWN_FRAMES`: the reader
keeps its source open and answers `frame_size` and `decode` (planar RGB into the engine's host buffer; the engine then
copies to the GPU for `omx_dataset_frames_device`). `decode` gets the caller's times as given, not clamped into the
episode: the reader picks the frame for any time (aloha_hdf5 clamps to the first / last frame) or refuses it. Export refuses a dataset another reader filled (`OMX_E_UNSUPPORTED`:
an OWN_FRAMES source has no video to keep, and export never re-encodes).

**The import.** `omx_result_from_arrow_stream(stream, &result)` is the same import as a public call (any producer's stream
into a result; the stream is released either way). It takes integers, floats, booleans, dates, decimal128 (scale 0 .. 18),
utf8 / large_utf8 and dictionaries of them, and float32 / float64 fixed-size or constant-length lists (as VECTOR); the
header lists them and the refusals. The C Data Interface carries no buffer sizes, so the engine trusts the buffer
addresses and nothing else: lengths, offsets, null counts, buffer and child counts, offsets buffers, dictionary indices
and UTF-8 are all checked before a value is read, and a struct that breaks the spec is refused (`OMX_E_FORMAT`), a
failing or missing callback is `OMX_E_PLUGIN` with the producer's `get_last_error`. Values are copied into the engine's
columns (they are its own Lists) as each batch arrives: the importer pulls one batch, checks it whole, copies it and
releases it before it pulls the next, so a malformed batch 7 of 20 stops the pull at 7 (every batch pulled is released
once, the stream once) and what the import keeps alive is the engine's columns and the one batch in hand. A column grows
as batches arrive; a regrow copies its old buffer 4 MB at a time and hands each copied piece's pages back to the OS before
the old buffer is freed (Mojo's allocator keeps freed buffers resident, so a plain regrow kept them all). Since only
lengths are stated, the import keeps one running total for the whole stream of what it keeps alive, and refuses the
stream before an allocation that would take the total past the budget, half the machine's memory, at most 16 GiB
(`OMX_E_FORMAT`, inside a reader `OMX_E_PLUGIN`). The total is the engine's columns (8 bytes a value and 1 of validity a
row of each column, a DECIMAL 8 more; each vector row's floats, 4 bytes a float, NULL rows too, once the width is known:
the schema's, or a list's first non-NULL row; each distinct word a TEXT column keeps, its bytes twice plus 192, the word
list's slot and the lookup map's entry) and the batch in hand: 1.6 KB an array of it for the producer's own state (the
struct, each column, a list's child, a dictionary) and each buffer it states, counted from the buffer's start to the end
of its rows (offset + length: values, validity, offsets, text bytes to the last offset, a vector's floats, its
dictionary), so a slice counts what it reaches into the array it slices. The batch's share is given back when it is
released, except when the batch brings a dictionary: then the whole batch is kept, unreleased and counted (its share, and
the dictionary's remap at 8 bytes a word), until a batch brings a different dictionary for that column (several dictionary
columns share one kept batch; it is released once, when the last lets go, or at the stream's end or refusal), so the
batches sharing a dictionary cost their rows only and at most one batch more a dictionary column is alive. A later batch's
dictionary is taken for the held one when its length, offset, validity bitmap and three buffer addresses equal it: sound
only because its batch is alive. What this asks of a producer: a kept batch's buffers do not change while it is
unreleased (the interface's immutability), and a dictionary's buffers live at least as long as its batch (they may be
freed with it; a dictionary is never moved out of its batch). A producer that rewrites a kept batch's buffers is refused
or read wrong, never read past what was checked: a word first looked up after its batch was checked is checked again.
`string_view` (`vu`) columns and dictionaries of `string_view` (Polars' native export of strings and categoricals) are imported directly, with all variadic data buffers counted in the budget and slice amplification bounded. A regrow's piece in flight must fit what is left; a column of 32 MB or more regrows 8x (its unwritten part is
address space only, never past the budget). An in-memory int64 table counts about 9.5 bytes a row (the engine's 9 and its largest batch).

What the total cannot see is memory the producer keeps that no buffer of the batch in hand states, and the import's real
peak is the engine's columns plus that. Measured (peak at the smallest budget that imports, decision D-W247-1): the peak is
at most the total for streams made batch by batch (numpy or pyarrow's pool, 0.89 .. 0.90), in-memory tables (0.86), slices
with an offset (0.90 .. 0.94), words and dictionaries (0.64 .. 0.94), 768-float vectors (1.00), DuckDB's batches (0.57 ..
0.98), polars' one-row batches, and Parquet read through `ParquetFile.iter_batches` from zstd files with 1M-row groups
(0.90 .. 0.94). It is above the total by the producer's own
working memory when that is larger than the slack in the count: a batch that is a view into a much larger buffer at
offset 0 (the first rows of a decoded chunk: the whole chunk is alive, so the peak exceeds the total by up to that buffer,
1.20 for a 1/8 view), Parquet's column chunk and pages for uncompressed files or 20M-row groups (1.03),
a producer that keeps its previous chunk while it makes the next, and above all a producer that reads ahead of the consumer
(`pyarrow.dataset` scanners queue batches while the import copies: 1.8). Budget a reader's own memory beside the import's.
A
stream is also capped at 2^31 rows: a 3-row column relabelled 2^31 rows cannot be told from a table too large to import
whole, and neither is a reader table. `OMXCORE_IMPORT_BUDGET` (bytes) lowers the budget for tests; it never raises it.

**Trust.** A reader is a plugin: code in the process (section "Where plugins come from"). The checks above guard against
mistakes, a reader that answers its probe outside 0 .. 100 is skipped by "auto", and every call into one (its stream's
callbacks too) holds its call lock unless it declares `OMX_CAP_THREAD_SAFE`. A probe that never returns hangs
`omx_dataset_open` / `robot.open(path)` with "auto" (no call into a plugin has a timeout): name the reader to skip probing.
A Python reader's own exceptions: an `OmxError` keeps its code (raise `FormatError` for a malformed file, `ArgError` for
a bad option), anything else is `OMX_E_PLUGIN`.

From Python: `robot.open(path, reader="auto" | name)` registers the Python readers first (entry points `omxcore.plugins`,
the checkout's `plugins/*/`), and `omxcore.robot._lib.result_from_arrow(table)` is the import. `plugins/aloha_hdf5` is the
example reader (Python over h5py, ALOHA / ACT `episode_N.hdf5` folders, `OWN_FRAMES`, JPEG-compressed episodes through
OpenCV or Pillow). `mx robot ... --reader NAME` picks a native reader (mx links no Python, so it sees no Python reader).
Tests: `tests/test_robot_arrow_import.py` (every type, NULLs, batches, offsets, and the malformed streams),
`tests/test_robot_reader_plugins.py` (the contract with readers made in the test: checks, probes, misbehaviour, trust, a
VECTORS reader indexed with no model), `tests/test_robot_aloha_hdf5.py` (the example on generated ALOHA files: SQL, decode,
search, export refused), `tests/test_mx_robot_reader.py`.

## Getters and flags, one line each (F-242)

The header names every function in its own section; these small ones are not spelled out above. Each follows the getter
rule (section "Rules that hold for every function": a NULL handle gives a value no real answer has and sets the last error).

| Function | Returns |
| --- | --- |
| `omx_robot_abi_version()` | `OMX_ROBOT_ABI_VERSION` of the library loaded (compare with the header's to catch a stale library) |
| `omx_gpu_available()` | 1 when the engine can use a GPU here, else 0 |
| `omx_nvdec_available()` | 1 when NVDEC video decode works here (NVIDIA driver and GPU), else 0 |
| `omx_vec_dim(h)`, `omx_vec_rows(h)` | the index's width, and the rows added |
| `omx_vec_groups(h)` | after `omx_vec_build`: the largest group id + 1 (0 without groups, or before the build) |
| `omx_vec_model_id(h)` | the model recorded by `omx_vec_set_embedder` ("" before it; owned by the handle) |
| `omx_video_frame_count(h)` | samples in the video track |
| `omx_frames_copy_to_host(f, dst, dst_bytes)` | copies device frames into `dst` (`n * 3 * h * w` bytes, `omx_frames_shape`); a status |
| `omx_dataset_episodes(d)`, `omx_dataset_frame_count(d)` | rows of the `episodes` and `frames` tables |
| `omx_dataset_fps(d)` | `meta/info.json`'s fps (a reader plugin's info); -1 for NULL |
| `omx_dataset_camera_count(d)` | the cameras (video features), in info.json's order; `omx_dataset_camera(d, i)` names each |
| `omx_result_column_kind(r, c)` | `OMX_KIND_*` of column `c` |
| `omx_result_column_scale(r, c)` | a DECIMAL's places; 32 for a FLOAT the file stored as float32 |
| `omx_result_column_dim(r, c)` | a VECTOR's values a row; 0 for other kinds |
| `omx_index_rows(idx)`, `omx_index_episodes(idx)`, `omx_index_dim(idx)` | moments, (dataset, episode) groups, and the vectors' width |
| `omx_index_embedder(idx, &info)` | the recorded embedder into an `omx_embedder_info` (strings owned by the handle; "" and 0 when none); a status |
| `omx_index_embedder_json(idx)` | the `omxcore.embedder` JSON as recorded, "" when none (owned by the handle) |
| `omx_index_table(idx, &r)` | the moments table as a result, shared with the index (no copy); free it with `omx_result_free` |

## Training loader: zero-copy GPU / CPU policy batches (F-251)

`omx_loader` streams policy-training batches directly from an `omx_dataset` without Python worker multiprocessing:
anchor filtering (`episodes` + SQL `where` over `frames`, `episodes`, `tasks`, `moments`), deterministic SplitMix64
`(seed, epoch)` Fisher-Yates permutation, `delta_timestamps` horizon expansion with LeRobot episode clamping and
`<key>_is_pad` / `pad_mask` tensors, frame deduplication + GOP decode on an isolated `FrameDecoder` cache, fused
`crop + align_corners=False bilinear resize + (px / 255 - mean) / std` into contiguous `[B, T, 3, H, W]` `float32` or
IEEE-754 RNE `bfloat16` tensors, and background `pthread` ring prefetching bounded up front by `gpu_budget` (`OMX_E_BUDGET`
with `omx_last_error_budget`). The budget counts the batches and the frames being decoded; one hardware decoder a camera (about 10 MB at 640x480) comes on
top of it, and on a card with several decoders more are used only as far as the budget has room for them.

```
omx_loader_options opts = { .size = sizeof(omx_loader_options), .batch_size = 32, .shuffle = 1, .seed = 42, .prefetch = 2 };
omx_loader *ldr;
omx_loader_create(d, &opts, &ldr);
for (int64_t ep = 0; ep < 3; ep++) {
    omx_loader_set_epoch(ldr, ep);
    for (omx_batch *b; omx_loader_next(ldr, &b) == OMX_OK && b != NULL; omx_batch_free(b)) {
        int64_t idx = omx_batch_find_tensor(b, "frames");
        uintptr_t ptr = omx_batch_tensor_ptr(b, idx);   /* CUDA CUdeviceptr when omx_batch_on_gpu(b) == 1 */
        (void)ptr;
    }
}
omx_loader_free(ldr);
```

| Function | Description |
| --- | --- |
| `omx_loader_create(d, &opts, &ldr)` | build a loader over `d` (`opts->size == sizeof(omx_loader_options)`); checks `gpu_budget` up front |
| `omx_loader_free(ldr)` | stop the prefetch thread, drain queued batches, and free the loader |
| `omx_loader_anchor_count(ldr)`, `omx_loader_batch_count(ldr)` | matched anchor frames and batches per epoch (-1 for NULL) |
| `omx_loader_on_gpu(ldr)` | 1 when batches materialize in CUDA device memory, 0 on host (-1 for NULL) |
| `omx_loader_epoch(ldr)`, `omx_loader_set_epoch(ldr, epoch)`, `omx_loader_reset(ldr)` | read/set the active epoch (re-permutes deterministically and restarts prefetch) or rewind the current epoch |
| `omx_loader_next(ldr, &b)` | pop the next `omx_batch *` (`*b = NULL` with `OMX_OK` at end of epoch) |
| `omx_batch_free(b)` | release a batch and its independently owned device/host buffers |
| `omx_batch_size(b)`, `omx_batch_on_gpu(b)`, `omx_batch_device_id(b)` | batch row count `B`, GPU flag (1/0), and CUDA device id (`-1` on host) |
| `omx_batch_tensor_count(b)`, `omx_batch_tensor_name(b, i)`, `omx_batch_find_tensor(b, name)` | inspect named tensors in `b` (`find_tensor` returns index or `-1` when absent) |
| `omx_batch_tensor_ptr(b, i)`, `omx_batch_tensor_dtype(b, i)`, `omx_batch_tensor_bytes(b, i)` | raw device/host address, `OMX_LOADER_DTYPE_*` code, and byte size |
| `omx_batch_tensor_ndim(b, i)`, `omx_batch_tensor_shape(b, i, dims, max_dims)` | tensor rank and dimensions (`OMX_E_ARG` if `max_dims < ndim`) |
| `omx_batch_tensor_copy_to_host(b, i, dst, dst_bytes)` | copy tensor `i` (device or host) into `dst` (`dst_bytes >= omx_batch_tensor_bytes(b, i)`) |

## Unified Core C-ABI (`include/omxcore.h`, V1-002)

`include/omxcore.h` exposes the standalone SQL, Parquet, Arrow, and GPU-pinning core from `libomxcore.{so,dylib}`
(`include/omxcore_robot.h` includes `include/omxcore.h` so robotics callers share the same single in-process library):

| Function | Description |
| --- | --- |
| `omx_abi_version()` | core C-ABI version (`OMX_ABI_VERSION`, currently 1) |
| `omx_device_info(dst, dst_bytes)` | GPU description `"<name> · <api>"` (or `""` when no GPU), returns bytes needed including NUL |
| `omx_result_device(r)`, `omx_result_notes(r, dst, dst_bytes)` | device a SQL result ran on (`OMX_DEVICE_CPU` / `OMX_DEVICE_GPU`) and newline-joined execution notes |
| `omx_result_column_is_wide(r, c)`, `omx_result_wide_int128(r, c, dst_lo, dst_hi, n)` | detect and read 128-bit wide `INT`/`DECIMAL` columns without truncation (`omx_result_int64` refuses wide columns with `OMX_E_UNSUPPORTED`) |
| `omx_read_parquet(path, &out)`, `omx_write_parquet(r, path)` | read a Parquet file into an `omx_result` or write an `omx_result` to Parquet |
| `omx_scan_parquet(path, &out)`, `omx_scan_free(s)`, `omx_scan_rows(s)`, `omx_scan_columns(s)` | open/inspect/free a lazy `ParquetScan` handle |
| `omx_device_table_from_result(r, &out)`, `omx_device_table_from_scan(s, &out)`, `omx_device_table_free(dt)` | create/free a standalone GPU-resident `DeviceTable` handle (VRAM on CUDA, zero-copy pinned unified memory on Apple Metal) |
| `omx_device_table_rows(dt)`, `omx_device_table_bytes(dt)`, `omx_device_table_is_resident(dt)` | inspect a `DeviceTable`'s row count, device bytes, and residency state |
| `omx_connect(&c)`, `omx_close(c)` | open/close a thread-safe persistent `Catalog` connection (internal per-connection mutex) |
| `omx_conn_register_result(c, name, r, pin)`, `omx_conn_register_scan(c, name, s, pin)`, `omx_conn_register_device_table(c, name, dt)` | register an in-memory table, lazy scan, or `DeviceTable` under `name` (case-insensitive; replaces existing entry and evicts stale pin) |
| `omx_conn_register_parquet(c, name, path, pin)`, `omx_conn_register_arrow_stream(c, name, stream, pin)` | load/import a Parquet file (or CSV / TSV, by its extension) or an Arrow C stream directly into `c` (always releases `stream` on both success and failure) |
| `omx_conn_unregister(c, name)` | remove `name` from `c`'s catalog and drop any GPU pin for it |
| `omx_conn_pin(c, name)`, `omx_conn_unpin(c, name)`, `omx_conn_is_pinned(c, name)` | pin/unpin/query GPU residency for a registered table (`PlannerOptions.device_tables` wired automatically into `omx_conn_sql*`) |
| `omx_conn_sql(c, query, device, &out)`, `omx_conn_sql_params(c, query, params, param_lens, n_params, device, &out)` | run SQL over registered tables (and ad-hoc file paths) with pinned `DeviceTable`s attached |
| `omx_conn_cancel(c)` | lock-free atomic cancellation signal for an in-flight `omx_conn_sql*` call on `c` (Ctrl-C interrupt hook); must not race with `omx_close(c)` |

**`-lomxcore_robot` compatibility note:** `scripts/build_robot_capi.sh` (with no arguments) builds
`build/libomxcore.{so,dylib}` via `scripts/build_capi.sh` and symlinks `build/libomxcore_robot.{so,dylib} ->
libomxcore.{so,dylib}` so core and robotics callers share **one** engine library in-process. On macOS,
`libomxcore.dylib` carries the install name `@rpath/libomxcore.dylib`, so downstream bundles linking `-lomxcore_robot`
must ship `libomxcore.dylib` alongside the symlink (not only the `_robot` file). Passing an explicit output path to
`scripts/build_robot_capi.sh <path>` writes a standalone library at `<path>` rather than a symlink.

`scripts/check_robot_surface.py` (run by `tests/test_robot_surface.py`) fails when a function the header declares is not
named in this document.
