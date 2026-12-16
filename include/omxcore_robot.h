/*
 * omxcore_robot.h: the C interface to omxcore's robot-data primitives (F-230).
 *
 * The library is libomxcore_robot.so (build: `bash scripts/build_robot_capi.sh`, output build/libomxcore_robot.so).
 * It holds:
 *   - omx_vec    a vector index: float32 rows with an optional group id per row (an episode), exact nearest-k by dot
 *                product on the GPU or the CPU, three ranking units (rows, a group's best row, a group's mean)
 *   - omx_video  an MP4 video file decoded on the GPU by NVIDIA's hardware decoder (NVDEC; AV1 today), frames at times
 *   - omx_frames decoded frames kept in device memory, for a consumer on the same CUDA device (zero copy)
 * Models stay outside the engine (docs/adr/0001-engine-owns-multimodal-data.md): an embedder plugin turns frames or
 * text into float32 rows; the engine calls its function table (omx_dataset_embed, F-239: sample, decode, batch, check, index)
 * or takes rows made outside (omx_vec_add_rows, omx_index_add); see "Embedder plugins", "plugins" and "the embed pipeline"
 * below and docs/c-api.md.
 *
 * Linking: cc app.c -I include -L build -lomxcore_robot -Wl,-rpath,<dir of the library>. The library needs the Mojo
 * runtime libraries (libKGENCompilerRTShared.so, libAsyncRTMojoBindings.so and what they load), found through its
 * RUNPATH: $ORIGIN/../.pixi/envs/default/lib (build/ in a checkout) and $ORIGIN (an install: put the library in one
 * directory with those runtime libraries, see docs/c-api.md). No Python is linked.
 * Unloading: the per-thread error message is freed by a destructor that lives in the library, so do not dlclose it
 * while any thread that called it is still alive.
 *
 * Conventions, for every function:
 *   - Status: functions return omx_status, 0 (OMX_OK) on success and a negative OMX_E_* code on failure.
 *   - Getters (one rule): given a NULL handle a getter sets the last error and returns a value no real answer has
 *     that is false in C where the getter is a flag: counts and sizes OMX_E_HANDLE (negative), flags
 *     (omx_vec_normalized, omx_vec_on_gpu) 0, pointers NULL / 0, omx_video_duration -1.0.
 *   - Errors: a failing call sets the calling thread's last error: omx_last_error() the message, omx_last_error_hint()
 *     the fix when it is obvious ("" otherwise), omx_last_error_budget() the numbers of an OMX_E_BUDGET refusal, and
 *     omx_status_name(status) names the code. A successful call leaves them unchanged, so read them right after the
 *     failing call. Nothing is printed and nothing aborts the process: bad arguments, missing files and malformed or
 *     truncated MP4 files come back as codes.
 *   - Ownership: every array you pass in is borrowed for the call and copied when it must outlive it (omx_vec_add_rows
 *     copies the rows). Every output buffer is yours, sized as each function says. A handle you get from
 *     omx_*_create / omx_*_open / omx_video_frames_device is yours until you pass it to its omx_*_free, exactly once.
 *     omx_*_free(NULL) does nothing. Using a handle after its free is undefined behaviour.
 *   - Threads: a handle is not locked: use each handle from one thread at a time (calls on one handle from several
 *     threads at once need your own lock). Different handles may be used from different threads at the same time.
 *     omx_last_error() is per thread. (tests/c/test_robot_capi.c searches two indexes from two threads at once.)
 *   - Integers: every count, index and flag is int64_t (it is a machine word in the engine); statuses are int32_t.
 */
#ifndef OMXCORE_ROBOT_H
#define OMXCORE_ROBOT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* omx_robot_abi_version() returns this; a change that breaks callers bumps it. ABI 2 (F-234): three new status codes
 * (OMX_E_BUDGET, OMX_E_MISMATCH, OMX_E_PLUGIN) and omx_status_name, omx_last_error_hint, omx_last_error_budget. Every
 * existing code keeps its value and every message its text (without the code: omx_status_name gives it), except that a
 * newline inside a message now reads as the two characters \n. What changed for ABI 1 callers (ABI 1 -> ABI 2;
 * tests/test_robot_errors.py pins this list):
 *   - frames that do not fit the GPU memory that can be used now (omx_video_frames, omx_video_frames_device,
 *     omx_dataset_frames, omx_dataset_frames_device): OMX_E_ARG -> OMX_E_BUDGET, and OMX_E_FAILED -> OMX_E_BUDGET when
 *     the decode finds it
 *   - omx_vec_set_embedder with another width than the index: OMX_E_ARG -> OMX_E_MISMATCH
 *   - an episode row that names no video file for the camera (omx_dataset_frames, omx_dataset_frames_device,
 *     omx_dataset_frame_size): OMX_E_ARG -> OMX_E_FORMAT
 *   - video the decoder does not handle (not 8-bit 4:2:0, a picture size that changes inside the file, an MP4 edit
 *     list or sample table it does not read), from omx_video_open or a decoding call: OMX_E_FORMAT or OMX_E_FAILED ->
 *     OMX_E_UNSUPPORTED
 *   - a malformed or truncated MP4 found by a decoding call (omx_video_frames, omx_video_frames_device,
 *     omx_dataset_frames, omx_dataset_frames_device, omx_dataset_frame_size; the dataset calls open their files as
 *     they decode): OMX_E_FAILED -> OMX_E_FORMAT
 *   - a dataset's video file that cannot be opened, or shrinks, after the call's checks (omx_dataset_frames,
 *     omx_dataset_frames_device, omx_dataset_frame_size): OMX_E_FAILED -> OMX_E_IO; a file that shrinks while
 *     omx_video_open opens it: OMX_E_FORMAT -> OMX_E_IO
 *   - one call's files of different picture sizes, and an episodes table without the camera's from_timestamp and
 *     to_timestamp (omx_dataset_frames, omx_dataset_frames_device): OMX_E_FAILED -> OMX_E_FORMAT
 *   - a dataset file whose path cannot be resolved to check where it points, found while decoding or exporting:
 *     OMX_E_FAILED -> OMX_E_FORMAT
 *   - a GPU context that omx_video_open cannot create: OMX_E_FORMAT -> OMX_E_FAILED
 *   - omx_dataset_open: a folder with no meta/info.json or no meta/tasks.parquet, and a meta/info.json that cannot be
 *     read: OMX_E_FORMAT -> OMX_E_IO
 *   - omx_dataset_export, omx_dataset_export_moments: a dataset that cannot be exported (frames without a FLOAT
 *     timestamp column or INT episode_index and frame_index columns, an episode with no rows in the data files, an
 *     episode that names no video file for a camera): OMX_E_ARG -> OMX_E_FORMAT; a malformed meta/info.json or
 *     meta/stats.json: OMX_E_FAILED -> OMX_E_FORMAT
 *   - omx_dataset_sql: an error that says "not supported" or "no GPU" only where it quotes the query (a CAST error
 *     quotes the expression) or after a name of the user's: OMX_E_UNSUPPORTED or OMX_E_NO_GPU -> OMX_E_FAILED (the
 *     engine's own refusals keep OMX_E_UNSUPPORTED and OMX_E_NO_GPU) */
#define OMX_ROBOT_ABI_VERSION 2

typedef int32_t omx_status;
#define OMX_OK              0
#define OMX_E_ARG          -1   /* a bad argument: a range (k, unit, device, ids), a size (buffer), NULL data, a NaN, SQL refused */
#define OMX_E_HANDLE       -2   /* a NULL handle */
#define OMX_E_STATE        -3   /* the handle is not ready: an index searched before omx_vec_build, or not on the GPU */
#define OMX_E_NO_GPU       -4   /* a GPU or NVDEC was asked for and this machine (or build) has none */
#define OMX_E_IO           -5   /* a file or folder could not be opened for reading (missing, no permission) */
#define OMX_E_FORMAT       -6   /* a file is malformed or truncated (MP4, JSON, Parquet), or a dataset is inconsistent */
#define OMX_E_UNSUPPORTED  -7   /* valid input the engine does not handle yet (a codec other than AV1, LeRobot before v3) */
#define OMX_E_FAILED       -8   /* the engine raised past the argument checks; omx_last_error() says why */
#define OMX_E_BUDGET       -9   /* the call does not fit the GPU memory that can be used now (omx_last_error_budget); ABI 2 */
#define OMX_E_MISMATCH    -10   /* another model or another vector width than the index records; ABI 2 */
#define OMX_E_PLUGIN      -11   /* a plugin not found, of another ABI, or breaking its contract; ABI 2 (the omx_plugin_* calls, F-238) */

int32_t omx_robot_abi_version(void);

/* The code's name ("OMX_E_BUDGET"; "OMX_OK" for 0), a static string; "OMX_E_UNKNOWN" for a value that is no status. */
const char *omx_status_name(omx_status status);

/* The calling thread's last error message (UTF-8, NUL-terminated); "" when no call on this thread has failed. Never
 * NULL (if the message could not be copied it reads "out of memory ..."). The string is owned by the library and
 * valid until the next failing call on the same thread, or until the thread ends. */
const char *omx_last_error(void);

/* The fix for the calling thread's last error when it is obvious ("ask for at most 812 frames a call ..."), else "".
 * Never NULL; valid as long as omx_last_error()'s string. */
const char *omx_last_error_hint(void);

/* When the calling thread's last error is an OMX_E_BUDGET refusal, returns 1 and writes out3 = { bytes the call needs,
 * bytes it could use now, frames of that size one call can surely ask for (0 when not even one fits) }; otherwise
 * returns 0 and writes -1, -1, -1 (out3 NULL: only the answer). Sets no error. */
int32_t omx_last_error_budget(int64_t out3[3]);

int32_t omx_gpu_available(void);         /* 1 when the engine can use a GPU here, else 0 */
int32_t omx_nvdec_available(void);       /* 1 when NVDEC video decode works here (NVIDIA driver + GPU), else 0 */

/* ---- vector index -------------------------------------------------------------------------------------------- */

typedef struct omx_vec omx_vec;

#define OMX_VEC_ROWS        0   /* rank every row by dot(row, q); ids are row numbers (0 = the first row added) */
#define OMX_VEC_GROUP_MAX   1   /* rank every group by its best kept row: max dot(row, q); ids are group ids */
#define OMX_VEC_GROUP_MEAN  2   /* rank every group by dot(normalised mean of its rows, q); ids are group ids */
#define OMX_VEC_MAX_K       512

#define OMX_DEVICE_AUTO    -1   /* the GPU when the index was built on one, else the CPU */
#define OMX_DEVICE_CPU      0
#define OMX_DEVICE_GPU      1

/* A new, empty index of `dim`-wide float32 rows (1 <= dim <= 65536). *out = the handle (NULL on failure). */
omx_status omx_vec_create(int64_t dim, omx_vec **out);
void       omx_vec_free(omx_vec *h);

/* Append n rows: `vectors` is n * dim float32, row-major; `groups` is n int64 group ids (0 .. 2^31 - 1), or NULL when
 * the index has no groups. Every row has a group id or none does. Both arrays are copied. Group ids need not be
 * dense: an id with no rows is simply never an answer. If the index records a normalised embedder
 * (omx_vec_set_embedder), a row whose squared length is off 1 by more than 2e-3 is refused (OMX_E_ARG) and nothing
 * is added. Without a normalised embedder the values are not checked: a row holding a NaN or an infinity is
 * accepted, its scores are NaN and it is never an answer (nor is a group whose mean it makes NaN). Adding rows
 * unbuilds the index: call omx_vec_build again before searching. */
omx_status omx_vec_add_rows(omx_vec *h, const float *vectors, int64_t n, const int64_t *groups);

/* As omx_vec_add_rows, with `vectors_device` a CUDA device address (CUdeviceptr) of n * dim float32 in the primary
 * context of device `device_id` (0: the engine's GPU context; OMX_E_ARG for another ordinal, OMX_E_NO_GPU without a GPU).
 * Copied device-to-device on the GPU (no host round trip); the caller's stream must have finished writing `vectors_device`
 * before this call. When the index records a normalised embedder, unit length is checked on the GPU (OMX_E_ARG and nothing
 * added when off 1 by more than 2e-3). */
omx_status omx_vec_add_rows_device(omx_vec *h, uintptr_t vectors_device, int64_t device_id, int64_t n,
                                   const int64_t *groups);

/* Group order and per-group mean vectors; with use_gpu = 1 and a GPU present, one upload of everything a search
 * reads. use_gpu is a preference: without a GPU the index builds for the CPU (omx_vec_on_gpu says which). */
omx_status omx_vec_build(omx_vec *h, int64_t use_gpu);

int64_t omx_vec_dim(const omx_vec *h);
int64_t omx_vec_rows(const omx_vec *h);
int64_t omx_vec_groups(const omx_vec *h);   /* after build: max group id + 1; 0 without groups or before build */
int32_t omx_vec_on_gpu(const omx_vec *h);   /* 1 when the last build uploaded the index to the GPU; 0 for NULL */

/* The query for "like these groups": the mean of the groups' (normalised) mean vectors, normalised, written into
 * out_q[dim]. n >= 1 group ids, each 0 .. omx_vec_groups(h) - 1. Needs omx_vec_build. */
omx_status omx_vec_group_vector(omx_vec *h, const int64_t *groups, int64_t n, float *out_q);

/* The exact top k (1 .. OMX_VEC_MAX_K), best first; ties go to the lower id, a NaN score or a group without usable
 * rows is never an answer.
 *   q, q_len     the query, q_len must equal the index's dim (cosine similarity when rows and q are unit length)
 *   unit         OMX_VEC_ROWS / OMX_VEC_GROUP_MAX / OMX_VEC_GROUP_MEAN (the group units need group ids)
 *   keep         optional filter bitmap (NULL: everything), Arrow layout: id i is kept when bit (i % 8) of byte
 *                i / 8 is set. Over rows for OMX_VEC_ROWS and OMX_VEC_GROUP_MAX (a group's best is over its kept
 *                rows), over groups for OMX_VEC_GROUP_MEAN. keep_bytes must cover every id (ceil(ids / 8)).
 *   exclude      optional list of n_exclude group ids never to answer (the examples of a "like these" query)
 *   device       OMX_DEVICE_AUTO / _CPU / _GPU (OMX_E_NO_GPU without a GPU, OMX_E_STATE when built for the CPU)
 *   out_ids      int64[k]: row or group ids;  out_scores float[k];  *out_count: how many were written (<= k)
 * The CPU and GPU answers are equal (scores within float32 rounding of the sum order). */
omx_status omx_vec_search(omx_vec *h, const float *q, int64_t q_len, int64_t k, int64_t unit,
                          const uint8_t *keep, int64_t keep_bytes, const int64_t *exclude, int64_t n_exclude,
                          int64_t device, int64_t *out_ids, float *out_scores, int64_t *out_count);

/* ---- embedder plugins ---------------------------------------------------------------------------------------- */
/*
 * The engine never loads a model. An embedder plugin (a Python package, a C++ runner, a service) owns its model and
 * hands the engine its output, and the engine records what made it:
 *   1. omx_vec_create(info.dim, &h), then omx_vec_set_embedder(h, info.model_id, info.dim, info.normalized);
 *   2. per batch: the plugin turns frames (omx_video_frames / omx_video_frames_device) or text into n * dim float32
 *      rows and calls omx_vec_add_rows(h, rows, n, group_ids);
 *   3. omx_vec_build(h, 1); a text or image query goes through the same plugin to a q[dim] for omx_vec_search.
 * The struct below is the description a plugin publishes (the Python plugins expose the same three fields).
 */
typedef struct omx_embedder_info {
    const char *model_id;   /* stable model name and revision, e.g. "google/embeddinggemma-2" */
    int64_t     dim;        /* the width of every vector it makes */
    int64_t     normalized; /* 1: every vector has unit length (dot = cosine); the engine then checks each row */
    const char *plugin;         /* F-237: the plugin's name, e.g. "embeddinggemma" (NULL or "": unknown) */
    const char *plugin_version; /* F-237: the plugin's own version, free text (NULL or "": unknown) */
} omx_embedder_info;

/* Record the embedder that makes this index's rows. dim must equal the index's (OMX_E_MISMATCH otherwise); normalized is
 * 0 or 1; model_id (1 .. 4096 bytes, copied). Only on an empty index: once rows were added it is OMX_E_STATE (they
 * were never checked against it), so the normalisation check covers every row. */
omx_status  omx_vec_set_embedder(omx_vec *h, const char *model_id, int64_t dim, int64_t normalized);
const char *omx_vec_model_id(const omx_vec *h);   /* owned by the handle; "" before omx_vec_set_embedder; NULL for NULL */
int32_t     omx_vec_normalized(const omx_vec *h); /* 1 / 0 as recorded; 0 for NULL */

/* ---- video ----------------------------------------------------------------------------------------------------- */

typedef struct omx_video omx_video;
typedef struct omx_frames omx_frames;

/* Open an MP4 file for decoding on the GPU (device 0): reads and checks its sample table and starts an NVDEC session
 * that is kept between omx_video_frames calls. Errors: OMX_E_IO (missing, not a regular file such as a directory, no
 * permission), OMX_E_NO_GPU (no NVDEC),
 * OMX_E_FORMAT (malformed or truncated file: every table and byte range is checked here, before any decode),
 * OMX_E_UNSUPPORTED (a codec other than AV1). *out = the handle (NULL on failure). */
omx_status omx_video_open(const char *path, omx_video **out);
void       omx_video_free(omx_video *h);

int64_t omx_video_width(const omx_video *h);        /* pixels; the decoder's size once a frame was decoded */
int64_t omx_video_height(const omx_video *h);
int64_t omx_video_frame_count(const omx_video *h);  /* samples in the video track */
double  omx_video_duration(const omx_video *h);     /* seconds: the latest time omx_video_frames accepts; -1 for NULL */

/* The frame played at each of n times (seconds in the file, 0 .. duration; 1 <= n <= 1,048,576), uint8 planar RGB
 * (n, 3, height, width) in C order, copied into your host buffer `dst` of dst_bytes >= n * 3 * height * width.
 * Times may come in any order and repeat; the output keeps your order. A NaN or a time past the end is OMX_E_ARG.
 * The size: read omx_video_width / omx_video_height before the call; dst_bytes is checked against them before
 * anything is decoded. In the rare file whose header states another size than its pictures, the first call learns
 * the real one, copies nothing and returns OMX_E_ARG with "picture size changed: re-read width/height and retry"
 * (whatever dst_bytes is: the frames would not have the layout you sized for); omx_video_width / omx_video_height
 * then give the real size, so read them again, size dst again and repeat the call.
 * Device memory: the frames are decoded into one device buffer of the output's size, so a call whose output does
 * not fit what the GPU can give now is OMX_E_BUDGET before any allocation (OMX_E_ARG in ABI 1); ask for fewer frames a
 * call (omx_last_error_budget says how many fit). What it can
 * give: 90% of the free memory the CUDA runtime reports; if the runtime cannot report it, 90% of 1 GiB (refusing
 * larger calls rather than risking an out-of-memory report). */
omx_status omx_video_frames(omx_video *h, const double *times, int64_t n, uint8_t *dst, int64_t dst_bytes);

/* As omx_video_frames, but the frames stay in device memory: *out = an omx_frames handle you free with
 * omx_frames_free. Zero copy for a consumer on the same device:
 *   - omx_frames_device_ptr is a CUDA device address (CUdeviceptr) of n * 3 * height * width bytes, allocated in
 *     the primary context of device omx_frames_device_id (the context the CUDA runtime, PyTorch and CuPy use), so
 *     any of them reads it directly (in Python: __cuda_array_interface__, see docs/c-api.md).
 *   - The frames are complete when this call returns (the engine synchronises its stream), so no stream ordering is
 *     needed before reading them.
 *   - The memory is valid until omx_frames_free, independent of the omx_video it came from (the video may be freed
 *     first). Do not free it with cudaFree; do not write past its size. Writing into it is allowed (it is yours).
 *   - Before omx_frames_free, finish every read: synchronise the stream your kernels read it on (cudaStreamSynchronize,
 *     or record an event after the last kernel and cudaEventSynchronize it). The memory belongs to the engine's
 *     caching allocator: omx_frames_free hands it back at once and the next omx_video_frames_device may decode into
 *     the same block on the engine's own stream, which knows nothing of yours, so a kernel still queued on your
 *     stream would read other frames. The same holds for writes.
 *   - One call's frames must fit the GPU's free memory, as for omx_video_frames (OMX_E_BUDGET before any allocation).
 *   - A file whose header states another size than its pictures needs no retry here: the call learns the real size,
 *     checks the output at that size against the GPU's free memory again (OMX_E_BUDGET, nothing allocated or printed,
 *     when it no longer fits) and decodes once more. omx_frames_shape gives the real size. */
omx_status omx_video_frames_device(omx_video *h, const double *times, int64_t n, omx_frames **out);
uintptr_t  omx_frames_device_ptr(const omx_frames *f);          /* 0 for NULL */
omx_status omx_frames_shape(const omx_frames *f, int64_t out4[4]);   /* n, 3, height, width */
int64_t    omx_frames_device_id(const omx_frames *f);           /* CUDA device ordinal */
omx_status omx_frames_copy_to_host(const omx_frames *f, uint8_t *dst, int64_t dst_bytes);
void       omx_frames_free(omx_frames *f);



/* ---- LeRobot v3 datasets and SQL results (F-227) ---------------------------------------------------------------------
 * omx_dataset: a LeRobot v3 dataset opened where it sits (meta/info.json, meta/tasks.parquet, meta/episodes/ and data/
 * Parquet; video stays in its MP4 files). Its tables, as the engine's Mojo API has them (docs/omxcore-mojo-api.md, LeRobot):
 *   episodes  every non-`stats/` column of the episodes files, sorted by episode_index, then task (TEXT), seconds (FLOAT:
 *             length / fps), robot (TEXT)
 *   frames    every column of the data files (state / action as VECTOR), then per camera `<camera>.file` (TEXT: the MP4 path)
 *             and `<camera>.ts` (FLOAT: from_timestamp + timestamp)
 *   tasks     task_index (INT), task (TEXT)
 * omx_result: a table of results (SQL, or one of the dataset's tables), read column by column into your buffers: no
 * format to parse. A column has a kind (OMX_KIND_*); every reader takes a buffer of at least rows (or rows * dim) values
 * and is OMX_E_ARG for a smaller one or a column of another kind. A result is independent of its dataset (free either first). */
typedef struct omx_dataset omx_dataset;
typedef struct omx_result omx_result;

#define OMX_KIND_INT      0   /* omx_result_int64: the value */
#define OMX_KIND_DECIMAL  1   /* omx_result_int64: the scaled integer (value * 10^scale, omx_result_column_scale) */
#define OMX_KIND_TEXT     2   /* omx_result_int64: dictionary codes; omx_result_word(code) is the text */
#define OMX_KIND_DATE     3   /* omx_result_int64: days since 1970-01-01 */
#define OMX_KIND_BOOL     4   /* omx_result_int64: 0 / 1 */
#define OMX_KIND_FLOAT     5   /* omx_result_float64 */
#define OMX_KIND_VECTOR    6   /* omx_result_vectors: rows * dim float32, row-major (omx_result_column_dim) */
#define OMX_KIND_TIMESTAMP 7   /* omx_result_int64: nanoseconds since 1970-01-01 (scale 1 = UTC, 0 = naive) */

/* Open the dataset in folder `path`. Errors: OMX_E_IO (not a folder this process can read, no meta/info.json or
 * meta/tasks.parquet, a file that cannot be read), OMX_E_UNSUPPORTED (a LeRobot version other than v3), OMX_E_FORMAT
 * (anything else wrong: malformed JSON or Parquet, a \u0000 in
 * info.json, missing columns, a video_path / data_path / camera key that is absolute or has a `..` part, a backslash or a
 * NUL; the message names the file). Folders that are symbolic links are not entered when the data and episodes files are
 * found (files that are links are read: a Hugging Face snapshot). Nothing is decoded: video files are opened on the first
 * frames call, one decoder per file, at most 16 kept open at once (one more closes the least recently used), all closed by
 * omx_dataset_free. *out = the handle (NULL on failure). */
omx_status  omx_dataset_open(const char *path, omx_dataset **out);
void        omx_dataset_free(omx_dataset *d);
int64_t     omx_dataset_episodes(const omx_dataset *d);       /* rows of the episodes table */
int64_t     omx_dataset_frame_count(const omx_dataset *d);    /* rows of the frames table */
double      omx_dataset_fps(const omx_dataset *d);            /* info.json's fps; -1 for NULL */
const char *omx_dataset_robot(omx_dataset *d);                /* robot_type ("unknown" without one); valid until omx_dataset_free; NULL for NULL */
int64_t     omx_dataset_camera_count(const omx_dataset *d);   /* the video features, in info.json's order */
const char *omx_dataset_camera(omx_dataset *d, int64_t i);    /* camera i's name (valid until omx_dataset_free); NULL past the end */
int64_t     omx_dataset_decoders_open(const omx_dataset *d);  /* video decoders the dataset holds open now: 0 .. 16 */

/* One SQL query over the tables "episodes", "frames" and "tasks" (the engine's SQL: docs/omxcore-mojo-api.md section 8;
 * quote names with dots: "observation.state"). `params` holds the query's `?` vectors (float32) one after another,
 * `param_lens[i]` values each, in the order the `?`s are written (n_params 0 .. 64; NULL / NULL / 0 for none):
 *   SELECT "index", dot("observation.state", ?) AS s FROM frames ORDER BY s DESC LIMIT 10
 * A query the SQL front end refuses (syntax, an unknown name, a VECTOR outside nearest-k, a parameter of the wrong length:
 * the message starts "SQL error at line L, column C") is OMX_E_ARG; a feature it does not have yet OMX_E_UNSUPPORTED; anything
 * the engine raises while running it OMX_E_FAILED. *out = the result (NULL on failure); free it with omx_result_free. */
omx_status omx_dataset_sql(omx_dataset *d, const char *query, const float *params, const int64_t *param_lens, int64_t n_params,
                           omx_result **out);
/* One of the tables itself as a result ("episodes", "frames" or "tasks"), shared with the dataset (no copy). */
omx_status omx_dataset_table(omx_dataset *d, const char *name, omx_result **out);
/* One SQL query over `n_tables` named result tables (0 .. 4096; `table_names[i]` -> `tables[i]`, shared without copying;
 * pass an Arrow table in with omx_result_from_arrow_stream) and/or Parquet / CSV / TSV files named directly in FROM / JOIN
 * (`FROM 'path.parquet'`). `params` / `param_lens` / `n_params` bind `?` vectors as omx_dataset_sql does. Errors: OMX_E_ARG
 * (a bad argument, a duplicate or empty table name, SQL refused), OMX_E_HANDLE (a NULL `tables[i]`), OMX_E_IO (a file in FROM
 * cannot be read), OMX_E_FORMAT (a malformed Parquet / CSV file), OMX_E_UNSUPPORTED, OMX_E_FAILED. *out = the result. */
omx_status omx_sql(const char *query, const char *const *table_names, const omx_result *const *tables, int64_t n_tables,
                   const float *params, const int64_t *param_lens, int64_t n_params, omx_result **out);
/* As omx_dataset_sql and omx_sql, with `device` one of OMX_DEVICE_AUTO (-1), OMX_DEVICE_CPU (0) or OMX_DEVICE_GPU (1):
 * OMX_DEVICE_GPU runs GPU-capable SQL operators (such as parallel binary-search ASOF JOIN) on the GPU, returning OMX_E_NO_GPU
 * when no GPU is available. */
omx_status omx_dataset_sql_device(omx_dataset *d, const char *query, const float *params, const int64_t *param_lens,
                                  int64_t n_params, int64_t device, omx_result **out);
omx_status omx_sql_device(const char *query, const char *const *table_names, const omx_result *const *tables, int64_t n_tables,
                          const float *params, const int64_t *param_lens, int64_t n_params, int64_t device, omx_result **out);

/* ---- delta_timestamps horizon windows (F-249) ------------------------------------------------------------------------
 * Expands N anchor rows across n_deltas (1 .. 4096) finite time offsets in seconds (`deltas_sec`, e.g. {-0.2, -0.1, 0.0}),
 * clamping each target `t + delta` into its partition's [ep_min, ep_max] timestamp span in the source table (LeRobot's rule)
 * and matching via parallel binary search (`direction`: OMX_ASOF_BACKWARD = 0, OMX_ASOF_FORWARD = 1, OMX_ASOF_NEAREST = 2) on
 * `device` (OMX_DEVICE_AUTO / _CPU / _GPU). Returns an omx_result of N * n_deltas rows in (anchor_row, step) order with
 * columns: anchor_row (INT), `by_col` (when non-empty), anchor_<time_col>, step (INT), query_<time_col>, matched_<time_col>,
 * is_pad (BOOL: 1 when unclamped target fell outside [ep_min, ep_max] or past tolerance_sec >= 0), and the gathered source
 * columns (`columns` / `n_columns`: NULL / 0 gathers all non-BY/non-time source columns, VECTOR(D) laid out contiguously as
 * [N, n_deltas, D]). `tolerance_sec < 0` disables tolerance padding; `anchors == NULL` uses the source table itself
 * (`ds.frames` for omx_dataset_windows; `by_col` NULL defaults to "episode_index" on a dataset and "" on omx_asof_windows;
 * `time_col` NULL defaults to "timestamp"). */
#define OMX_ASOF_BACKWARD 0
#define OMX_ASOF_FORWARD  1
#define OMX_ASOF_NEAREST  2

omx_status omx_dataset_windows(omx_dataset *d, const double *deltas_sec, int64_t n_deltas,
                               const char *const *columns, int64_t n_columns, const omx_result *anchors,
                               const char *by_col, const char *time_col, double tolerance_sec,
                               int64_t direction, int64_t device, omx_result **out);
omx_status omx_asof_windows(const omx_result *source, const omx_result *anchors, const double *deltas_sec, int64_t n_deltas,
                            const char *by_col, const char *time_col, const char *const *columns, int64_t n_columns,
                            double tolerance_sec, int64_t direction, int64_t device, omx_result **out);

/* Frames for n (episode, seconds) rows (1 <= n <= 1,048,576) from `camera`: seconds from the episode's start, clamped into
 * the episode as omxcore.robot.frames does ([0, to - from - 1 ms]); each row's file and time come from the episodes table.
 * uint8 planar RGB (n, 3, height, width) in your order, copied into `dst` of dst_bytes >= n * 3 * height * width (height
 * and width: omx_dataset_frame_size, or info.json's video.height / video.width; every file of one call must have one size,
 * else OMX_E_FORMAT). Decoded per file by the dataset's decoder (omx_dataset_set_decoder; "auto": NVDEC on the GPU, else a CPU
 * decoder plugin, F-240), the decoders kept with the dataset (at most 16). Checked before
 * any file is opened or anything allocated: the camera, every episode, NaN times (OMX_E_ARG), each file's folder inside
 * the dataset's folder with links resolved (OMX_E_FORMAT; the file itself may be a link), the files readable (OMX_E_IO),
 * a decoder that can run (OMX_E_NO_GPU: neither NVDEC nor a CPU decoder plugin), dst_bytes, and the device memory the call holds at its peak (the output, plus the largest file's
 * batch when the rows span several files; sized from info.json, or the first file when it states no size) against 90% of
 * the GPU's free memory, as omx_video_frames does (OMX_E_BUDGET: ask for fewer frames a call). An episode or camera the
 * dataset does not have is OMX_E_ARG; an episode row that names no video file for the camera OMX_E_FORMAT. */
omx_status omx_dataset_frames(omx_dataset *d, const char *camera, const int64_t *episodes, const double *times, int64_t n,
                              uint8_t *dst, int64_t dst_bytes);
/* As omx_dataset_frames, the frames left in device memory: an omx_frames handle (the rules of omx_video_frames_device). */
omx_status omx_dataset_frames_device(omx_dataset *d, const char *camera, const int64_t *episodes, const double *times, int64_t n,
                                     omx_frames **out);
/* out2[2] = height, width of `camera`'s frames of `episode` (opens, and keeps, that file's decoder). */
omx_status omx_dataset_frame_size(omx_dataset *d, const char *camera, int64_t episode, int64_t out2[2]);

void       omx_result_free(omx_result *r);
int64_t    omx_result_rows(const omx_result *r);
int64_t    omx_result_columns(const omx_result *r);
/* Device the SQL query ran on: OMX_DEVICE_CPU (0) or OMX_DEVICE_GPU (1), or a negative status (NULL handle). Non-SQL results report CPU (0). */
int32_t    omx_result_device(const omx_result *r);
/* Copies newline-joined SQL execution notes (UTF-8, NUL-terminated; empty for non-SQL results) into dst when dst_bytes is enough;
 * returns the bytes needed with its NUL (pass dst NULL or dst_bytes 0 to ask), or a negative status (NULL handle). */
int64_t    omx_result_notes(const omx_result *r, char *dst, int64_t dst_bytes);
/* Copies column c's name (UTF-8, NUL-terminated) into dst when dst_bytes is enough; returns the bytes it needs with its NUL
 * (dst NULL / 0 to ask), or a negative status. */
int64_t    omx_result_column_name(const omx_result *r, int64_t c, char *dst, int64_t dst_bytes);
int64_t    omx_result_column_kind(const omx_result *r, int64_t c);    /* OMX_KIND_* */
int64_t    omx_result_column_scale(const omx_result *r, int64_t c);   /* a DECIMAL's places; 32 for a FLOAT the file stored as float32 */
int64_t    omx_result_column_dim(const omx_result *r, int64_t c);     /* a VECTOR's values a row, 0 for other kinds */
omx_status omx_result_valid(const omx_result *r, int64_t c, uint8_t *dst, int64_t n);    /* 1 a value, 0 NULL */
omx_status omx_result_int64(const omx_result *r, int64_t c, int64_t *dst, int64_t n);    /* INT, DECIMAL, TEXT codes, DATE, BOOL; 0 when NULL */
omx_status omx_result_float64(const omx_result *r, int64_t c, double *dst, int64_t n);   /* FLOAT; 0.0 when NULL */
omx_status omx_result_vectors(const omx_result *r, int64_t c, float *dst, int64_t n);    /* VECTOR: n >= rows * dim; zeros when NULL */
int64_t    omx_result_word_count(const omx_result *r, int64_t c);     /* a TEXT column's dictionary size */
const char *omx_result_word(omx_result *r, int64_t c, int64_t code);  /* dictionary word `code`, valid until omx_result_free; NULL on an error */

/* ---- export a LeRobot v3 dataset (F-229) -----------------------------------------------------------------------------
 * The chosen episodes, or time ranges of them, written as a LeRobot v3 dataset that `lerobot` loads unchanged, in folder
 * out_dir (made when absent; it must be empty, and not inside the source's folder). Video is never cut or re-encoded: the
 * source MP4 files are hard-linked (else copied) at their original chunk / file paths and each new episode points at its
 * original span of them. Data rows are renumbered (episode_index 0..n-1 in the order given, a contiguous index) into one
 * Parquet file; per-episode stats, meta/stats.json and meta/info.json are recomputed; meta/tasks.parquet is copied.
 * Errors: OMX_E_ARG (n outside 1 .. 2^24, a NULL array, no such episode, an episode listed twice, a range with a NaN, t1 <= t0
 * or no rows, out_dir not an empty folder or inside the source), OMX_E_IO (a file could not be read or written), OMX_E_FORMAT
 * (a video file outside the dataset's folder). Nothing is written when the arguments are refused; an I/O error leaves what was
 * written. The rules in full: docs/omxcore-mojo-api.md section 8f. */
omx_status omx_dataset_export(omx_dataset *d, const int64_t *episodes, int64_t n, const char *out_dir);
/* The moments form: range i is the rows of episodes[i] with t0[i] <= timestamp < t1[i] (seconds from the episode's start),
 * re-based as new episode i (frame_index from 0, timestamp from 0), its video span moved to start at its first frame.
 * An episode may appear in several ranges. */
omx_status omx_dataset_export_moments(omx_dataset *d, const int64_t *episodes, const double *t0, const double *t1, int64_t n,
                                      const char *out_dir);

/* ---- tables through the Arrow C Data Interface (F-235) -----------------------------------------------------------------
 * A result, or a dataset's table, handed to any Arrow consumer (pyarrow, Polars, DuckDB, arrow-rs, nanoarrow ...) without
 * copying its big columns. The structs are the Arrow project's (https://arrow.apache.org/docs/format/CDataInterface.html and
 * CStreamInterface.html), declared here under their standard guards, so no Arrow header or library is needed; a program that
 * includes Arrow's own declarations first gets the same structs.
 *
 * A table is a struct array ("+s"), one child a column, its name the column's, every child nullable. The kinds:
 *   OMX_KIND_INT      int64 ("l")                         zero copy
 *   OMX_KIND_FLOAT    float64 ("g")                       zero copy
 *   OMX_KIND_TEXT     dictionary: int64 indices ("l"),    the indices zero copy (the engine's codes); the words copied once a
 *                     utf8 words ("u")                    call (large_utf8 "U" when they hold more than 2^31 - 1 bytes)
 *   OMX_KIND_VECTOR     fixed_size_list<float32, d>       zero copy (the row-major rows; the child "item" covers every row of
 *                       ("+w:d", child "f")               the table, a chunk is the parent's offset)
 *   OMX_KIND_TIMESTAMP  timestamp[ns] ("tsn:" / "tsn:UTC") zero copy (int64 nanoseconds since 1970-01-01)
 *   OMX_KIND_BOOL       boolean ("b")                     converted: bits from the engine's 0 / 1 values
 *   OMX_KIND_DATE     date32 ("tdD")                      converted: int32 days since 1970-01-01
 *   OMX_KIND_DECIMAL  decimal128(19, scale) ("d:19,s")    converted: 16-byte little-endian integers
 *   a total past int64 (a wide SUM): decimal128(38, scale) ("d:38,s"; scale 0 for an INT), converted
 * Validity bitmaps are the engine's own for zero-copy columns (Arrow's layout already); a column with no NULL in the rows
 * exported has none (buffer NULL, null_count 0). A zero-copy column of a batch that does not start at row 0 has `offset` set
 * to its first row; converted columns start at offset 0.
 *
 * Ownership, the spec's rules: what these calls write is yours to release, once, with its own `release` callback (a struct
 * whose `release` is NULL is released already; calling it twice is not allowed by the spec, but this library's callbacks do
 * nothing the second time). Every exported array keeps the engine's columns alive itself, so free the omx_result and the
 * omx_dataset whenever you like: the arrays stay valid until released. Children may be moved out of an array (the spec's
 * "moving child arrays") and released after their parent. Release may be called from any thread. The data is read-only.
 * On a failure the output structs are left released (their `release` NULL): nothing to free.
 * Errors: OMX_E_HANDLE (a NULL result or dataset), OMX_E_ARG (NULL outputs, a negative chunk_rows, no such table name),
 * OMX_E_FAILED (out of memory for the dictionaries or converted buffers). A stream's get_schema / get_next return 0 or ENOMEM
 * (12) and its get_last_error says why. Nothing is printed. */
#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE

#define ARROW_FLAG_DICTIONARY_ORDERED 1
#define ARROW_FLAG_NULLABLE 2
#define ARROW_FLAG_MAP_KEYS_SORTED 4

struct ArrowSchema {
    /* Array type description */
    const char *format;
    const char *name;
    const char *metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema **children;
    struct ArrowSchema *dictionary;
    /* Release callback */
    void (*release)(struct ArrowSchema *);
    /* Opaque producer-specific data */
    void *private_data;
};

struct ArrowArray {
    /* Array data description */
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void **buffers;
    struct ArrowArray **children;
    struct ArrowArray *dictionary;
    /* Release callback */
    void (*release)(struct ArrowArray *);
    /* Opaque producer-specific data */
    void *private_data;
};

#endif /* ARROW_C_DATA_INTERFACE */

#ifndef ARROW_C_STREAM_INTERFACE
#define ARROW_C_STREAM_INTERFACE

struct ArrowArrayStream {
    /* Callbacks providing stream functionality */
    int (*get_schema)(struct ArrowArrayStream *, struct ArrowSchema *out);
    int (*get_next)(struct ArrowArrayStream *, struct ArrowArray *out);
    const char *(*get_last_error)(struct ArrowArrayStream *);
    /* Release callback */
    void (*release)(struct ArrowArrayStream *);
    /* Opaque producer-specific data */
    void *private_data;
};

#endif /* ARROW_C_STREAM_INTERFACE */

/* The result as one struct array: its schema into *schema and its rows into *array. Either may be NULL (schema only, or rows
 * only), not both. */
omx_status omx_result_arrow(const omx_result *r, struct ArrowSchema *schema, struct ArrowArray *array);
/* The result as a stream of batches of chunk_rows rows each (the last one shorter; 0: every row in one batch; a result with
 * no rows has a schema and no batch). Batches are made when get_next asks for them; the stream holds the table until its
 * release, the batches until theirs. */
omx_status omx_result_arrow_stream(const omx_result *r, int64_t chunk_rows, struct ArrowArrayStream *out);
/* The same for one of the dataset's tables ("episodes", "frames", "tasks"), without making a result. */
omx_status omx_dataset_table_arrow(omx_dataset *d, const char *name, struct ArrowSchema *schema, struct ArrowArray *array);
omx_status omx_dataset_table_arrow_stream(omx_dataset *d, const char *name, int64_t chunk_rows, struct ArrowArrayStream *out);
/* The engine's own storage of column c, the buffer zero-copy exports point at: rows int64 values (every kind but VECTOR: the
 * kind's stored integer, a FLOAT's bits, a TEXT's codes) or rows * dim float32 values (VECTOR). Valid while the result or an
 * export of it is alive; read only. NULL on an error or for a column with no rows. */
const void *omx_result_column_data(const omx_result *r, int64_t c);


/* ---- the moments index and search (F-237) -----------------------------------------------------------------------------
 * omx_index: one moments table, the reference's format (omxcore.robot's Index):
 *   dataset TEXT (the repo id), robot TEXT, episode INT, t FLOAT (seconds from the episode's start), task TEXT,
 *   seconds FLOAT (the episode's length), vector VECTOR (dim float32)
 * plus the embedder that made the vectors and a ranking over them (built on the first search, on the GPU when the search runs
 * there). Moments are grouped by episode, an episode a (dataset, episode) pair in the order the moments first name it.
 * Saved as Parquet with the embedder's JSON under the key-value key "omxcore.embedder" ({"model_id", "dim", "normalized",
 * "plugin", "plugin_version"}); a pool that records none (saved before F-230) loads and is searched without the check. One
 * handle is not for two threads at once; separate handles are independent.
 *
 * Search (omx_index_search): by a vector (OMX_QUERY_VECTOR: unit episode ranks each episode by its best moment, unit moment
 * every moment), or by example (OMX_QUERY_LIKE: one or several (dataset, episode); the query is the mean of their episodes'
 * normalised mean vectors, normalised; unit episode ranks each episode's own mean vector, unit moment every moment; the
 * examples' episodes are left out unless exclude_examples is 0). A phrase is a vector: embed it with the index's embedder
 * (omx_index_check_embedder first). `where` is one SQL boolean over the moments table's columns (t included), run by the
 * engine's filter: it selects moments; an episode answers with its best kept moment (by vector) or when one of its moments is
 * kept (by example). `keep` is your own bitmap over the moments (bit i of byte i / 8; ANDed with where). Ties go to the lower
 * row; fewer than k come back when fewer pass. The result's columns: dataset, episode, task, robot, score (FLOAT), row (INT:
 * the moment's row, or the episode's number for unit episode), and t for unit moment, best first.
 * Errors: OMX_E_ARG (a bad field, k outside 1 .. OMX_VEC_MAX_K, an example the index does not hold, a where the SQL front end
 * refuses: the message starts "SQL error"), OMX_E_MISMATCH (a vector of another width, another model than the index records),
 * OMX_E_IO (a file that cannot be read or written), OMX_E_FORMAT (a file that is not a moments index, an embedder record
 * that is malformed or of another width than the vectors), OMX_E_NO_GPU (OMX_DEVICE_GPU without one). */
typedef struct omx_index omx_index;

#define OMX_QUERY_VECTOR  0
#define OMX_QUERY_LIKE    1
#define OMX_UNIT_EPISODE  0
#define OMX_UNIT_MOMENT   1

typedef struct omx_search_query {
    int64_t            size;             /* sizeof(omx_search_query): fields added later go after `device` */
    int64_t            kind;             /* OMX_QUERY_VECTOR / OMX_QUERY_LIKE */
    const float       *vector;           /* OMX_QUERY_VECTOR: dim values (copied) */
    int64_t            dim;
    int64_t            n_like;           /* OMX_QUERY_LIKE: 1 .. 65,536 examples */
    const char *const *like_datasets;    /*   their dataset names, as the index's `dataset` column holds them */
    const int64_t     *like_episodes;    /*   and episodes */
    const char        *where;            /* SQL over the moments' columns, or NULL */
    const uint8_t     *keep;             /* a bitmap over the moments (ceil(rows / 8) bytes), or NULL */
    int64_t            keep_bytes;
    int64_t            k;                /* 1 .. OMX_VEC_MAX_K */
    int64_t            unit;             /* OMX_UNIT_EPISODE / OMX_UNIT_MOMENT */
    int64_t            exclude_examples; /* 1: leave the examples' episodes out of the answer (the default to use) */
    int64_t            device;           /* OMX_DEVICE_AUTO (the GPU when there is one) / _CPU / _GPU */
} omx_search_query;

/* An empty index for vectors of info->dim recording info's embedder (model_id NULL or "": none, the width only). */
omx_status  omx_index_create(const omx_embedder_info *info, omx_index **out);
/* A saved pool (OMX_E_IO when it cannot be read, OMX_E_FORMAT when it is not one). */
omx_status  omx_index_open(const char *path, omx_index **out);
void        omx_index_free(omx_index *idx);
/* Parquet at path (written to a temporary name, then renamed into place); the embedder's JSON exactly as it was read. */
omx_status  omx_index_save(omx_index *idx, const char *path);
/* Append n moments of dataset d under the name `dataset` (NULL: the dataset's folder name; use the repo id to match pools made
 * by omxcore.robot): episodes[i] at t[i] seconds, row i of `vectors` (n * dim float32; copied). robot, task and seconds come
 * from d's episodes table. Every row is checked first (an episode d lacks, a time or a vector not finite, a vector off unit
 * length when the embedder is normalised: OMX_E_ARG) and nothing is added on a refusal. */
omx_status  omx_index_add(omx_index *idx, omx_dataset *d, const char *dataset, const int64_t *episodes, const double *t,
                          int64_t n, const float *vectors);
/* As omx_index_add, with `vectors_device` a CUDA device address (CUdeviceptr) of n * dim float32 in the primary context of
 * device `device_id` (0: the engine's GPU context; OMX_E_ARG for another ordinal, OMX_E_NO_GPU without a GPU). Every row is
 * checked on the GPU first (finiteness, and unit length when the embedder is normalised: OMX_E_ARG) and copied device-to-device
 * into the index with no host round trip; the vectors are materialised to the host only when omx_index_table / omx_index_save /
 * omx_dataset_attach_index / CPU search needs them. */
omx_status  omx_index_add_device(omx_index *idx, omx_dataset *d, const char *dataset, const int64_t *episodes, const double *t,
                                 int64_t n, uintptr_t vectors_device, int64_t device_id);
int64_t     omx_index_rows(const omx_index *idx);       /* moments */
int64_t     omx_index_episodes(const omx_index *idx);   /* (dataset, episode) groups */
int64_t     omx_index_dim(const omx_index *idx);        /* the vectors' width */
/* The recorded embedder into *out (its strings owned by the handle); model_id, plugin and plugin_version "" and normalized 0
 * when none is recorded (dim is the width either way). */
omx_status  omx_index_embedder(omx_index *idx, omx_embedder_info *out);
const char *omx_index_embedder_json(omx_index *idx);    /* the omxcore.embedder JSON, "" when none; owned by the handle */
/* OMX_OK when vectors of `info`'s model can search the index; OMX_E_MISMATCH for another model (when one is recorded:
 * model_id, dim and normalized must all equal) or another width. */
omx_status  omx_index_check_embedder(const omx_index *idx, const omx_embedder_info *info);
/* The moments table as a result (shared, no copy). */
omx_status  omx_index_table(omx_index *idx, omx_result **out);
omx_status  omx_index_search(omx_index *idx, const omx_search_query *query, omx_result **out);
/* The index's moments of this dataset (named `dataset` in the index; NULL: d's folder name) become SQL table "moments" of d
 * (a copy: free the index whenever you like): SELECT episode, max(dot(vector, ?)) AS s FROM moments GROUP BY episode ORDER BY
 * s DESC LIMIT k ranks as omx_index_search by that vector. idx NULL drops the table. OMX_E_ARG when the index holds none. */
omx_status  omx_dataset_attach_index(omx_dataset *d, omx_index *idx, const char *dataset);
/* ---- plugins (F-238) -------------------------------------------------------------------------------------------------
 * One registry in the engine for three kinds of plugin: embedders (frames or text -> vectors), dataset readers (a source ->
 * the episodes / frames / tasks tables) and video decoders (packets -> YUV pictures). Every front end sees the same registry
 * (C, `mx`, and Python through these calls). docs/c-api.md, "Plugins", has the rules in full and a plugin skeleton.
 *
 * A plugin is a descriptor: a struct that starts with the common header omx_plugin, then its kind's function table
 * (omx_embedder, omx_reader, omx_decoder below). A plugin library exports one function,
 *     const omx_plugin *const *omx_plugin_entry(int32_t host_abi, int64_t *count);
 * that writes how many descriptors it returns (1 .. 64) into *count and returns an array of that many (host_abi is
 * OMX_PLUGIN_ABI_VERSION of the engine that loads it, so one library may serve several). The descriptors, their strings and
 * their functions must stay valid for the process: the engine never unloads a plugin library.
 *
 * Where plugins come from, in this order of precedence (a later plugin with a kind and name already registered is refused
 * with OMX_E_PLUGIN, and listed under "refused" by omx_plugin_registry_json):
 *   1. built in: reader "lerobot", decoder "nvdec" (header-only descriptors, size == sizeof(omx_plugin): the engine runs them);
 *   2. libraries: on the registry's first use (any omx_plugin_* call), once a process, every *.so / *.dylib in the folders of
 *      OMXCORE_PLUGIN_PATH (colon-separated, in order, absolute folders only), then <the folder of libomxcore_robot.so>/
 *      omxcore/plugins/, then, in a source checkout (the library folder's parent holds include/omxcore_robot.h, plugins/ and
 *      a .git, so an installed prefix with the header is not one), plugins/<name>/build/ (sorted by name); and
 *      omx_plugin_load(path) at any time. Libraries open RTLD_NOW | RTLD_LOCAL. A library that cannot be
 *      loaded, exports no omx_plugin_entry, or returns a descriptor that breaks the rules is refused whole (none of its
 *      descriptors registered); during the scan that is not an error of the call that triggered it (it is listed);
 *   3. in-process: omx_plugin_register(descriptor), for a program that links a plugin, and for Python's adapters.
 *
 * Trust: a plugin is code in this process with its rights. Opening a library runs its constructors before any check below,
 * so the checks guard against mistakes, not hostile code, and anyone who can write to a scanned folder can run code in the
 * engine. What the engine decides is what it opens; refused (listed with the reason, never opened): a relative folder in
 * OMXCORE_PLUGIN_PATH (it would be read against the current directory); a folder owned by neither you nor root, or writable
 * by group or others unless sticky; a library file (scanned or omx_plugin_load's) owned by neither you nor root, writable by
 * group or others, or named by a link someone else owns. docs/c-api.md, "Where plugins come from".
 *
 * The rules a descriptor is checked against when registered (each a refusal with OMX_E_PLUGIN naming the plugin and the rule):
 *   - size >= sizeof(omx_plugin); abi == OMX_PLUGIN_ABI_VERSION (another plugin ABI is refused); kind one of OMX_PLUGIN_*;
 *     name 1 .. 64 characters of [a-z0-9_]; version 1 .. 256 bytes of text (no control characters);
 *   - size >= sizeof the kind's struct (a library must give the whole table; omx_plugin_register also takes a header-only
 *     descriptor, size == sizeof(omx_plugin), whose functions a front end runs). The engine reads only the fields inside
 *     `size`: growth appends optional fields gated by size (and a cap flag); a change to an existing field bumps
 *     OMX_PLUGIN_ABI_VERSION;
 *   - the kind's functions not NULL: embedder embed_frames (embed_text too with OMX_CAP_TEXT), info.model_id 1 .. 4096
 *     bytes, info.dim 1 .. 65536, info.normalized 0 or 1; reader probe, open, info, table, close (decode and frame_size too with
 *     OMX_CAP_OWN_FRAMES); decoder codecs (1 .. 256 bytes, e.g. "av01" or "avc1,hvc1"), open, send, receive, flush, close, and
 *     OMX_CAP_HOST_OUTPUT and / or OMX_CAP_DEVICE_OUTPUT. last_error may be NULL (the plugin then gives no message);
 *   - no other plugin of the same kind and name, and no descriptor registered twice.
 * Plugin functions: return omx_status (OMX_OK, or a negative OMX_E_* code with the reason from last_error(self): a NUL-terminated
 * string, valid until the plugin's next call, of which the engine copies at most 4,096 bytes at once); never abort, never print; the engine passes `self` back to every function; buffers are the
 * caller's, sized as each function says; the engine calls into a plugin from one thread at a time (it holds a mutex of
 * that plugin's around each call, the guard omx_plugin_call_begin hands out) unless the plugin sets OMX_CAP_THREAD_SAFE. The registry calls themselves are thread safe; a plugin library must not call them while it is
 * being loaded (from a constructor or omx_plugin_entry): that is refused (OMX_E_PLUGIN). */
#define OMX_PLUGIN_ABI_VERSION 1

#define OMX_PLUGIN_EMBEDDER 1
#define OMX_PLUGIN_READER   2
#define OMX_PLUGIN_DECODER  3

/* capability flags (uint64_t caps): bit 0 for every kind, bits 8.. embedders, 16.. readers, 24.. decoders */
#define OMX_CAP_THREAD_SAFE   (1ull << 0)    /* the plugin's functions may be called from several threads at once */
#define OMX_CAP_TEXT          (1ull << 8)    /* embedder: embed_text works (a frames-only model leaves it NULL) */
#define OMX_CAP_DEVICE_INPUT  (1ull << 9)    /* embedder: reads frames in GPU memory (omx_frames_view.on_device = 1) */
#define OMX_CAP_HOST_INPUT    (1ull << 10)   /* embedder: reads frames in host memory */
#define OMX_CAP_VIDEO_REFS    (1ull << 16)   /* reader: the frames table references video files the decoders read */
#define OMX_CAP_OWN_FRAMES    (1ull << 17)   /* reader: decodes its own pixels (decode, frame_size) */
#define OMX_CAP_VECTORS       (1ull << 18)   /* reader: tables carry precomputed embeddings (info.embedders) */
#define OMX_CAP_HOST_OUTPUT   (1ull << 24)   /* decoder: pictures in host memory */
#define OMX_CAP_DEVICE_OUTPUT (1ull << 25)   /* decoder: pictures in CUDA device memory */

/* The common header every descriptor starts with (56 bytes on a 64-bit machine). */
typedef struct omx_plugin {
    int64_t     size;          /* sizeof the kind's struct as the plugin was built: the engine reads only fields inside it */
    int32_t     abi;           /* OMX_PLUGIN_ABI_VERSION the plugin was built against */
    int32_t     kind;          /* OMX_PLUGIN_* */
    const char *name;          /* registry name: 1 .. 64 of [a-z0-9_], e.g. "dav1d" */
    const char *version;       /* the plugin's own version, free text, recorded (an index's embedder info) */
    uint64_t    caps;          /* OMX_CAP_* flags */
    void       *self;          /* passed back to every function */
    const char *(*last_error)(void *self);   /* the plugin's message after a failing call (copied by the engine); may be NULL */
} omx_plugin;

/* ---- embedders: frames or text in, float32 rows out (112 bytes). The engine never loads a model (ADR 0001). */
typedef struct omx_frames_view {
    int64_t        n, channels, height, width;   /* uint8 planar RGB (n, channels = 3, height, width), C order */
    int32_t        on_device;                    /* 1: data is a CUDA device address on device_id; 0: host memory */
    int64_t        device_id;
    const uint8_t *data;
} omx_frames_view;

typedef struct omx_embedder {
    omx_plugin        base;          /* kind OMX_PLUGIN_EMBEDDER */
    omx_embedder_info info;          /* model_id, dim, normalized (each output row of unit length when 1) */
    omx_status (*embed_frames)(void *self, const omx_frames_view *frames, float *out /* n * dim, row-major */);
    omx_status (*embed_text)(void *self, const char *const *texts, int64_t n, float *out /* n * dim */);  /* NULL without OMX_CAP_TEXT */
} omx_embedder;

/* ---- video decoders: codec-level, packets in, 8-bit YUV 4:2:0 pictures out (104 bytes). The engine keeps the MP4
 * container, the seek plan, batching, order, budgets and the YUV -> RGB conversion, so every decoder's frames are equal. */
#define OMX_YUV_I420 0                /* three planes: Y, U, V */
#define OMX_YUV_NV12 1                /* two planes: Y, then U and V interleaved */
#define OMX_DECODER_AGAIN 1           /* receive: no picture yet, send more packets (not an error) */

typedef struct omx_picture {
    int64_t        width, height;
    int32_t        on_device;         /* 1: the planes are CUDA device addresses on device_id */
    int64_t        device_id;
    const uint8_t *plane[3];          /* plane[2] NULL for NV12 */
    int64_t        pitch[3];          /* bytes a row of each plane */
    int32_t        layout;            /* OMX_YUV_I420 | OMX_YUV_NV12 */
    int64_t        pts;               /* the pts of the packet it came from (as given to send) */
} omx_picture;

typedef struct omx_decoder {
    omx_plugin  base;                 /* kind OMX_PLUGIN_DECODER */
    const char *codecs;               /* the MP4 sample entries it decodes, comma-separated: "av01", "avc1,hvc1" */
    /* a session for one stream: config is the codec configuration box's payload (av1C / avcC / hvcC), device_id -1 for the host */
    omx_status (*open)(void *self, const char *codec, const uint8_t *config, int64_t config_len,
                       int64_t width, int64_t height, int64_t device_id, void **session);
    omx_status (*send)(void *self, void *session, const uint8_t *packet, int64_t len, int64_t pts, int32_t keyframe);
    omx_status (*receive)(void *self, void *session, omx_picture *out);   /* OMX_OK with a picture, OMX_DECODER_AGAIN for none */
    omx_status (*flush)(void *self, void *session);                       /* end of stream, or before the engine seeks */
    void       (*close)(void *self, void *session);
} omx_decoder;
/* How the engine drives a decoder (F-240; the engine keeps the MP4 container, the seek plan, batching, order, budgets and
 * the YUV -> RGB conversion):
 *   - open once a file, on the first frames call, or when "auto" chooses it (codec: the sample entry, e.g. "av01"; config:
 *     the av1C configOBUs, the sequence header; width / height: what the file states; device_id -1: host pictures are asked
 *     for); "auto" skips a decoder whose open fails (a missing library) for the next one;
 *   - a run starts at a keyframe (keyframe = 1) and sends the following samples in decode order, pts the sample's
 *     presentation time in the file's timescale; after every send the engine calls receive until OMX_DECODER_AGAIN;
 *   - flush = end of the run: receive then hands out every picture the decoder still holds, then OMX_DECODER_AGAIN, and the
 *     next send starts a new run at a keyframe (the engine flushes before each seek and at the end of each call);
 *   - each picture's pts is the pts of the packet that shows it (display order); the engine matches pictures to the frames
 *     asked for by pts alone and converts each one at once.
 * A picture is valid until the next receive or flush on that session. The engine checks what it reads: statuses outside
 * the contract (the engine's own OMX_E_BUDGET / _MISMATCH / _HANDLE / _STATE from a decoder are OMX_E_PLUGIN), a layout
 * other than I420 / NV12, NULL planes, pitches narrower than the picture, I420 U and V planes of different pitches, a
 * picture size larger than the stream's, a size that changes inside a file, more pictures than packets (beyond a few)
 * and frames never produced (a decoder that answers OMX_DECODER_AGAIN for ever) are refused with OMX_E_PLUGIN or
 * OMX_E_UNSUPPORTED naming the decoder; plane addresses themselves are trusted (the engine cannot check them; it reads
 * only the bytes the checked size and pitches cover). Pictures in device memory (on_device = 1) are not read from a
 * plugin yet (OMX_E_PLUGIN); a decoder that offers only OMX_CAP_DEVICE_OUTPUT is not chosen. */

/* ---- dataset readers: a source -> info JSON + the tables "episodes", "frames", "tasks" as Arrow C streams (112 bytes).
 * What the tables must hold: docs/design/robot-api.md 4.5 (the engine checks it when it opens the source). */
typedef struct omx_reader {
    omx_plugin  base;                 /* kind OMX_PLUGIN_READER */
    int32_t    (*probe)(void *self, const char *path);                     /* 0 .. 100: how sure it can open path (cheap checks) */
    omx_status (*open)(void *self, const char *path, const char *options_json, void **source);   /* options_json may be NULL */
    omx_status (*info)(void *self, void *source, const char **json);       /* owned by the source until close */
    omx_status (*table)(void *self, void *source, const char *name, struct ArrowArrayStream *out);
    omx_status (*decode)(void *self, void *source, const char *camera, const int64_t *episodes, const double *times, int64_t n,
                         uint8_t *dst, int64_t dst_bytes);                /* OMX_CAP_OWN_FRAMES: planar RGB (n, 3, H, W) */
    omx_status (*frame_size)(void *self, void *source, const char *camera, int64_t episode, int64_t out2[2]);   /* OWN_FRAMES */
    void       (*close)(void *self, void *source);
} omx_reader;

/* ---- dataset readers (F-241) ------------------------------------------------------------------------------------------
 * How the engine runs a reader (docs/design/robot-api.md 4.5; docs/c-api.md, "Reader plugins"):
 *   - "auto" asks every registered reader: the built-in "lerobot" scores 100 for a folder holding meta/info.json, a plugin its
 *     probe(path) (0 .. 100; any other answer and the plugin is skipped); the highest opens the path, ties to the earlier
 *     registered; when none scores above 0 the LeRobot reader opens it and says why it is not a LeRobot dataset;
 *   - open(path, options_json NULL, &source), then info(source, &json): a JSON object with "fps" (> 0, required), "repo",
 *     "robot", "cameras" (names, in order), "license", "source_format", and anything else (kept: omx_dataset_info_json);
 *   - table(source, name, stream) for "tasks", "frames", "episodes": each stream is read to its end and released by the
 *     engine (see omx_result_from_arrow_stream for what it takes), with the plugin's call lock held while its callbacks run;
 *   - the tables are checked (OMX_E_FORMAT naming the reader, table and column): episodes episode_index INT (unique), length
 *     INT, task TEXT optional; frames episode_index, frame_index, index, task_index INT, timestamp FLOAT, and with
 *     OMX_CAP_VIDEO_REFS per camera <camera>.file TEXT and <camera>.ts FLOAT; tasks task_index INT, task TEXT. The engine adds
 *     episodes' task (the frames' lowest task_index), seconds (length / fps) and robot when the reader leaves them out;
 *   - then the tables against each other, for every reader and the built-in "lerobot" (OMX_E_FORMAT naming the reader): each
 *     frame's episode_index is listed in episodes; each episode's length is present, 0 or more, and its frames' count; every
 *     timestamp is present and finite; a frame with a <camera>.file has a present, finite <camera>.ts;
 *   - OMX_CAP_VIDEO_REFS: each <camera>.file is a video the engine's decoders open (one file an episode and camera); a path
 *     with a `..` part, a backslash or a NUL, or one that (links resolved) is outside the dataset folder, is refused at open
 *     (OMX_E_FORMAT). The source is closed once the tables are read;
 *   - OMX_CAP_OWN_FRAMES: the source stays open until omx_dataset_free; the frames calls ask frame_size(camera, episode)
 *     (each side 1 .. 65,536; one size a call) and decode(camera, episodes, times, n, dst, n * 3 * H * W) for planar RGB in
 *     host memory (omx_dataset_frames_device then copies it to the GPU); the reader picks the frame for each time, the times
 *     as the caller gave them (not clamped into the episode: a reader clamps or refuses them itself).
 * A status outside OMX_OK .. OMX_E_PLUGIN from any function is refused (OMX_E_PLUGIN); a failing one is passed on with the
 * plugin's last_error. Export (omx_dataset_export*) refuses a dataset another reader filled (OMX_E_UNSUPPORTED). */

/* The dataset at `path` (a folder; a reader plugin may also open a file) read by `reader`: NULL or "auto" (the rule above),
 * "lerobot", or a registered reader plugin's name (OMX_E_PLUGIN naming the readers there are). omx_dataset_open(path) is
 * omx_dataset_open_with(path, "auto") for a folder. Errors as omx_dataset_open, plus the reader's own. */
omx_status  omx_dataset_open_with(const char *path, const char *reader, omx_dataset **out);
/* As omx_dataset_open_with, passing `options_json` (UTF-8 JSON object or NULL / "" for defaults) to the reader (F-250: e.g.
 * `"mcap"` options `fps`, `spine_topic`, `topics`, `feature_map`, `direction`, `tolerance_s`, `start_ns`, `end_ns`,
 * `robot_type`, `task`, or a reader plugin's `options_json`). */
omx_status  omx_dataset_open_options(const char *path, const char *reader, const char *options_json, omx_dataset **out);
/* Read one ROS 2 topic `topic` directly from `.mcap` bag `path` into `*out` (`TIMESTAMP[ns]` + `VECTOR` / `INT` / `TEXT`
 * columns, F-250), pruning chunks and `MessageIndex` records outside `[start_ns, end_ns)` (`has_start` / `has_end` != 0)
 * in place without decompressing skipped chunks. When `out_chunks_total` / `out_chunks_read` are non-NULL, writes the
 * bag's total chunk count and the number of chunks decoded for this read. */
omx_status  omx_mcap_topic_table(const char *path, const char *topic, int32_t has_start, int64_t start_ns,
                                 int32_t has_end, int64_t end_ns, int64_t *out_chunks_total,
                                 int64_t *out_chunks_read, omx_result **out);
/* The reader that filled the dataset ("lerobot", "mcap", or the plugin's name), and its info JSON (LeRobot: meta/info.json as read
 * at open); valid until omx_dataset_free; NULL for NULL. */
const char *omx_dataset_reader(omx_dataset *d);
const char *omx_dataset_info_json(omx_dataset *d);
/* An Arrow C stream read into a new result (the values copied into the engine's columns; the stream is released, also when
 * refused). Taken, by Arrow format: int8 .. int64, uint8 .. uint64 (a value past int64 refused) and null as INT; float64,
 * float32 as FLOAT; boolean BOOL; date32, date64 DATE; decimal128 (scale 0 .. 18) DECIMAL (wide past int64); utf8,
 * large_utf8 and dictionaries of them over any integer index as TEXT; fixed_size_list<float32 | float64, d>, and list /
 * large_list of them whose non-NULL rows all hold d values, as VECTOR (d). Errors: OMX_E_UNSUPPORTED (another type, no
 * columns), OMX_E_FORMAT (a struct that breaks the C data interface: a wrong n_buffers or n_children, a negative or short
 * length, offsets going down or past their values, a dictionary index outside its dictionary, text that is not UTF-8, a
 * null_count without a bitmap, a schema without a release callback, a released stream; a list column of two widths, a NULL
 * inside a vector), OMX_E_PLUGIN (a callback NULL or failing: get_last_error's text in the message). Only buffer addresses are
 * trusted (the interface carries no buffer sizes). At most 2^24 batches, 2^31 rows, 65,536 columns. Each batch is pulled,
 * checked whole, copied and released before the next is pulled (a malformed batch stops the pull there; every batch is
 * released once). One running total a stream of what the import keeps alive must stay within half this machine's memory, at
 * most 16 GiB, checked before each allocation: the engine's columns (each row's values and validity, each vector row's
 * floats, NULL rows included, each distinct word at 2 x its bytes + 192) and the batch in hand (1.6 KB an array of it for
 * the producer's state, and each buffer it states from the buffer's start to the end of its rows, offset + length, so a
 * slice counts its reach), given back when the batch is released. A batch that brings a dictionary is kept unreleased
 * and counted (with 8 bytes a word of its remap) until a batch brings another for that column (dictionary columns share
 * one kept batch, released once when the last lets go, at the end or on a refusal): batches sharing a dictionary cost
 * their rows only, one batch more a dictionary column is alive. The producer must not change a kept batch's buffers while
 * it is unreleased, and a dictionary's buffers must live as long as its batch (a later dictionary at the held one's
 * length, offset and buffer addresses is taken for it unchecked); a producer that rewrites them is refused or read wrong,
 * never read past what was checked. string_view (`vu`) is refused, as a column or a dictionary's values (Polars' native
 * categoricals: export with an older compat level). A batch's values are not read before its rows fit
 * (OMX_E_FORMAT: lengths past their buffers cannot be told from a table too large to import whole; OMXCORE_IMPORT_BUDGET, in
 * bytes, lowers the budget, for tests). The total does not see memory the producer keeps that the batch in hand does not
 * state: a batch that is a view into a much larger buffer (offset 0) keeps that buffer alive, so the peak then exceeds the
 * total by up to that buffer; a reader's own chunks, pages and read-ahead are the producer's (docs/c-api.md has the
 * measured peaks). */
omx_status  omx_result_from_arrow_stream(struct ArrowArrayStream *stream, omx_result **out);

/* ---- decoders (F-240) -------------------------------------------------------------------------------------------------
 * Which decoder turns a file's packets into pictures. "auto": the built-in "nvdec" when this process has an NVIDIA GPU with
 * NVDEC and the codec is one it decodes (AV1), else the first registered decoder plugin (registration order) whose codecs
 * hold the file's and that gives host pictures (plugins/dav1d: AV1 on the CPU), else OMX_E_NO_GPU (AV1; the hint names
 * plugins/dav1d) or OMX_E_UNSUPPORTED (another codec). A name picks that decoder. Every decoder's frames go through the
 * engine's one conversion, so they are the same bytes for the same stream (AV1 decoding is bit-exact). Without a GPU the
 * frames are decoded and converted on the CPU and returned in host memory (the _device calls are then OMX_E_NO_GPU).
 * omx_video_open is unchanged: NVDEC on the GPU (OMX_E_NO_GPU without it). */

/* The decoder the dataset's frames calls use from now on: "auto" (the default), "nvdec", or a registered decoder plugin's
 * name (OMX_E_PLUGIN for none of that name). A new choice closes the decoders the dataset holds open. */
omx_status  omx_dataset_set_decoder(omx_dataset *d, const char *name);
/* As omx_video_open, decoded by `decoder` (NULL or "auto": the rule above). OMX_E_PLUGIN for an unknown name, OMX_E_UNSUPPORTED
 * when that decoder does not take the file's codec, OMX_E_NO_GPU for "nvdec" (or "auto" with no decoder) without NVDEC. A video
 * decoded on the CPU gives host frames only (omx_video_frames_device: OMX_E_NO_GPU). */
omx_status  omx_video_open_with(const char *path, const char *decoder, omx_video **out);
/* The name of the decoder the handle runs ("nvdec", "dav1d", ...), valid until omx_video_free; NULL for NULL. */
const char *omx_video_decoder(omx_video *h);

/* Register an in-process descriptor (it must stay valid for the process). OMX_E_PLUGIN when it breaks a rule above or its
 * kind and name are taken; OMX_E_ARG for NULL. */
omx_status omx_plugin_register(const omx_plugin *p);
/* Load a plugin library now and register every descriptor it returns, or none: OMX_E_IO (no such file), OMX_E_PLUGIN (it
 * does not load: dlopen's message; no omx_plugin_entry; no descriptor for this ABI; a descriptor breaking a rule; a
 * duplicate). A library already registered (the same real path) is OMX_OK and read once. */
omx_status omx_plugin_load(const char *path);
/* How many plugins of `kind` (0: every kind) are registered; OMX_E_ARG (negative) for another kind. */
int64_t    omx_plugin_count(int32_t kind);
/* The i-th plugin of `kind` (0: every kind) in registration order (built-ins first); NULL past the end (OMX_E_ARG). */
const omx_plugin *omx_plugin_at(int32_t kind, int64_t i);
/* The plugin of `kind` (1 .. 3) named `name`; NULL with OMX_E_PLUGIN when there is none (the message lists those of the kind
 * and the folders searched). Cast it to the kind's struct to call its table, when its size covers the table. */
const omx_plugin *omx_plugin_find(int32_t kind, const char *name);
/* A registered plugin's facts as JSON: {"kind", "name", "version", "abi", "size", "caps": [names], "caps_bits", "source":
 * "builtin" | "library" | "registered", "path" (the library or null), "table" (size covers the kind's table), and the kind's
 * facts: embedder "model_id", "dim", "normalized"; decoder "codecs"}. Owned by the library, valid for the process; NULL for
 * an address that is no registered plugin (OMX_E_ARG) or NULL (OMX_E_HANDLE). */
const char *omx_plugin_info_json(const omx_plugin *p);
/* The whole registry as JSON: {"abi": 1, "search_path": [folders, in order], "plugins": [the info of each], "refused":
 * [{"path", "kind", "name", "reason"}]} (unknown fields null). Owned by the library, valid for the process. */
const char *omx_plugin_registry_json(void);

/* ---- the embed pipeline (F-239) ------------------------------------------------------------------------------------------
 * omx_dataset_embed runs a registered embedder over a dataset and keeps the vectors in a moments index (omx_index, above): the
 * engine samples moments (per episode, i / fps for i < max(int(seconds * fps), 1): the reference's rule), decodes them (the
 * dataset's decoder: NVDEC on the GPU, else a CPU decoder plugin such as plugins/dav1d, section "decoders") in batches that fit the
 * memory budget, hands each batch to the plugin's embed_frames (device frames, with no host copy, when the plugin declares
 * OMX_CAP_DEVICE_INPUT and the process has a GPU; host frames otherwise), checks what it wrote and adds the rows. Without a GPU
 * the frames decode on the CPU and every plugin gets host frames (a device-only plugin: OMX_E_NO_GPU). The model stays in the
 * plugin (ADR 0001); docs/c-api.md, "The embed pipeline", has a worked example with plugins/meancolor.
 *
 * The plugin's rows are checked before any is kept, each failure OMX_E_PLUGIN naming the plugin and the row: its status (with its
 * last_error), a write past n * dim floats (rows wider than info.dim), a NaN or an infinity (the buffer starts as NaN, so a row it
 * did not write is one), and with info.normalized a row whose squared length is off 1 by more than 2e-3. On any error nothing is
 * added. The width check reads a guard region of n * dim floats past the rows, so a row wider than dim is caught only while the
 * plugin's writes stay inside 2 x n x dim floats (wider writes corrupt memory before the engine can look). embed_frames must have
 * finished reading the frames when it returns (the engine frees them then). A plugin without OMX_CAP_THREAD_SAFE is called by one
 * thread at a time (its call guard, section "the per-plugin call guard"); the dataset and the index are one thread at a time, as
 * everywhere. */
#define OMX_EMBED_DEVICE_AUTO 0    /* omx_embed_options.device: 0, so a zeroed struct (memset, then size) picks for the plugin */
#define OMX_EMBED_DEVICE_CPU  1    /* host frames (decoded on the GPU when there is one, then copied) */
#define OMX_EMBED_DEVICE_GPU  2    /* device frames (OMX_E_PLUGIN for a plugin without OMX_CAP_DEVICE_INPUT, OMX_E_NO_GPU without a GPU) */

typedef struct omx_embed_options {
    int64_t        size;        /* sizeof(omx_embed_options) (72): fields added later go after `dataset` */
    double         fps;         /* moments a second of each episode, (0, 1000]; 0 means 1 */
    const char    *camera;      /* the video feature to embed; NULL: the dataset's first camera */
    const int64_t *episodes;    /* the episodes, in this order (NULL and n_episodes 0: every episode, in the episodes table's order) */
    int64_t        n_episodes;
    int64_t        per_task;    /* > 0: at most this many of those episodes for each task (the first ones); 0: all */
    int64_t        batch;       /* frames a call of embed_frames, 1 .. 65,536 (0: 256); cut further when a batch does not fit the budget */
    int64_t        device;      /* OMX_EMBED_DEVICE_AUTO (0: device frames for a DEVICE_INPUT plugin on a GPU, else host) / _CPU (host
                                   frames) / _GPU (device frames): not the OMX_DEVICE_* values, so a zeroed struct means AUTO */
    const char    *dataset;     /* the index's `dataset` value for these moments; NULL: the dataset's folder name (pass the repo id
                                   to match pools made by omxcore.robot) */
} omx_embed_options;

typedef struct omx_embed_stats {   /* what the call did (written on success; zeros on an error) */
    int64_t frames;                /* moments embedded and added */
    int64_t episodes;
    int64_t batches;               /* calls of embed_frames */
    double  decode_s;              /* seconds decoding (and copying to the host for a host-input plugin) */
    double  embed_s;               /* seconds inside embed_frames */
    double  wall_s;                /* seconds of the whole call */
    int64_t on_device;             /* 1: the plugin read device frames */
} omx_embed_stats;

/* Embed d's moments with `embedder` (a registered descriptor: from omx_plugin_find / omx_plugin_at, or one you passed to
 * omx_plugin_register; anything else is OMX_E_PLUGIN) into *into: when *into is NULL a new index recording the embedder
 * (info.model_id, dim, normalized, and the header's name and version as plugin / plugin_version) is made and stored there (free it
 * with omx_index_free); otherwise the moments are added to that index, which must record the same model (OMX_E_MISMATCH; an empty
 * index that records none takes the embedder's). opts NULL: the defaults; stats may be NULL. Errors: OMX_E_ARG (an option out of
 * range, an episode d lacks, an unknown camera), OMX_E_PLUGIN (above, or a plugin that cannot read the frames `device` asks for),
 * OMX_E_MISMATCH, OMX_E_BUDGET (not one frame fits), OMX_E_NO_GPU (no decoder can run here: neither NVDEC nor a CPU decoder
 * plugin; or device GPU without a GPU), the decode's errors (OMX_E_IO, OMX_E_FORMAT, OMX_E_UNSUPPORTED). */
omx_status omx_dataset_embed(omx_dataset *d, const omx_embedder *embedder, const omx_embed_options *opts, omx_index **into,
                             omx_embed_stats *stats);

/* ---- the per-plugin call guard (F-239b) -------------------------------------------------------------------------------
 * The engine calls a plugin without OMX_CAP_THREAD_SAFE from one thread at a time: it holds that plugin's guard (a mutex) around
 * each of its own calls (embed, decode). A caller that calls the plugin's table itself, at the same time as the engine may, takes
 * the same guard around each call, so the two never overlap inside the plugin (Python's NativePlugin.lock() does):
 *     void *token;
 *     if (omx_plugin_call_begin(&mc->base, &token) == OMX_OK) { mc->embed_frames(mc->base.self, &view, out); omx_plugin_call_end(token); }
 * begin waits for another thread's call to end; *token is NULL for a thread-safe plugin (nothing held). The guard is not
 * re-entrant: begin twice on one thread without end, or an engine call into the same plugin (omx_dataset_embed) while holding it,
 * deadlocks; end it on the thread that began it. OMX_E_ARG for a plugin the registry does not hold (or a NULL token pointer),
 * OMX_E_HANDLE for NULL; end: OMX_E_ARG for a token begin never wrote (nothing is released). */
omx_status omx_plugin_call_begin(const omx_plugin *p, void **token);
omx_status omx_plugin_call_end(void *token);

/* ---- streaming training DataLoader (F-251) ----------------------------------------------------------------------------
 * omx_loader streams shuffled or sequential policy training batches directly from an omx_dataset on GPU or CPU:
 *   - filters anchor frames by `episodes` and SQL `where` (over `frames`, with `episodes`, `tasks`, and attached `moments`
 *     in scope for `IN (SELECT ...)` subqueries);
 *   - permutes anchor indices deterministically per `(seed, epoch)` via SplitMix64 Fisher-Yates without copying tables;
 *   - expands per-camera, `state`, and `action` `delta_timestamps` horizons (`OMX_ASOF_NEAREST` / `_BACKWARD` / `_FORWARD`,
 *     optional `tolerance_sec`) with LeRobot episode-boundary clamping and `<key>_is_pad` / `pad_mask` tensors;
 *   - deduplicates repeated `(episode, frame)` steps within each batch, decodes unique frames per MP4 file in monotonic GOP
 *     order on the loader's isolated `FrameDecoder` cache, and runs fused `crop + align_corners=False bilinear resize +
 *     (px / 255 - mean) / std` into contiguous `[B, T, 3, H, W]` `float32` or IEEE-754 RNE `bfloat16` tensors;
 *   - prefetches up to `prefetch` batches ahead on a dedicated background pthread (`prefetch = 0` -> default 2;
 *     `prefetch < 0` -> synchronous 0), bounded up front by `gpu_budget` (`OMX_E_BUDGET` with `omx_last_error_budget`).
 *
 * Ownership: each `omx_batch *` returned by `omx_loader_next` owns its `DeviceBuffer`s independently of `omx_loader` and
 * `omx_dataset`, so freeing or advancing the loader leaves previously returned batches valid until `omx_batch_free`. On GPU,
 * every tensor pointer (`omx_batch_tensor_ptr`) is a CUDA device address in the primary context of `omx_batch_device_id(b)`,
 * ready for zero-copy DLPack / `__cuda_array_interface__` wrap; synchronize consumer CUDA streams before `omx_batch_free`.
 * At end of epoch `omx_loader_next` writes `*out = NULL` and returns `OMX_OK`; call `omx_loader_set_epoch(l, next_epoch)` or
 * `omx_loader_reset(l)` to start the next pass. */
typedef struct omx_loader omx_loader;
typedef struct omx_batch  omx_batch;

#define OMX_LOADER_DEVICE_AUTO 0   /* 0 so memset(&opts, 0, sizeof(opts)) selects GPU when usable, else CPU */
#define OMX_LOADER_DEVICE_CPU  1
#define OMX_LOADER_DEVICE_GPU  2

#define OMX_LOADER_DTYPE_F32   0
#define OMX_LOADER_DTYPE_BF16  1
#define OMX_LOADER_DTYPE_I64   2
#define OMX_LOADER_DTYPE_F64   3
#define OMX_LOADER_DTYPE_BOOL  4   /* 1 byte per element: 0 or 1 */

typedef struct omx_loader_options {
    int64_t                   size;             /* sizeof(omx_loader_options) (368): fields added later go after `decoder` */
    int64_t                   batch_size;       /* 1 .. 65,536 (0: 32) */
    int64_t                   has_cameras;      /* 0: default (first camera when dataset has one); non-zero: cameras[0..n_cameras) */
    const char *const        *cameras;          /* camera names when has_cameras != 0 (n_cameras == 0: state/action only) */
    int64_t                   n_cameras;
    const double *const      *cam_deltas;       /* optional per-camera delta arrays: n_cam_deltas arrays (1 broadcasts, or n_cameras) */
    const int64_t            *cam_n_deltas;     /* length of each cam_deltas[i] (1 .. 4,096) */
    int64_t                   n_cam_deltas;     /* 0 ({0.0}), 1 (broadcast to every camera), or n_cameras */
    int64_t                   disable_state;    /* 0: load state_col (default "observation.state" if present); non-zero: omit state */
    const char               *state_col;        /* NULL or "": "observation.state" when the dataset has it */
    const double             *state_deltas;     /* NULL and n_state_deltas 0: {0.0} */
    int64_t                   n_state_deltas;
    int64_t                   disable_action;   /* 0: load action_col (default "action" if present); non-zero: omit action */
    const char               *action_col;       /* NULL or "": "action" when the dataset has it */
    const double             *action_deltas;    /* NULL and n_action_deltas 0: {0.0} */
    int64_t                   n_action_deltas;
    int64_t                   has_crop;         /* 0: full frame; non-zero: crop (crop_top, crop_left, crop_height, crop_width) */
    int64_t                   crop_top;
    int64_t                   crop_left;
    int64_t                   crop_height;
    int64_t                   crop_width;
    int64_t                   resize_height;    /* 0 with resize_width 0: keep cropped size; else both 1 .. 16,384 */
    int64_t                   resize_width;
    int64_t                   dtype;            /* camera output dtype: OMX_LOADER_DTYPE_F32 (0) or OMX_LOADER_DTYPE_BF16 (1) */
    int64_t                   has_norm;         /* 0: mean = {0,0,0}, std = {1,1,1}; non-zero: read mean[3] and std[3] (> 0) */
    double                    mean[3];
    double                    std[3];
    const int64_t            *episodes;         /* episode allowlist (NULL and n_episodes 0: every episode) */
    int64_t                   n_episodes;
    const char               *where;            /* SQL boolean expression over `frames` (`episodes`/`tasks`/`moments` in catalog), or NULL */
    int64_t                   shuffle;          /* non-zero: deterministic SplitMix64 Fisher-Yates per (seed, epoch) */
    uint64_t                  seed;
    int64_t                   drop_last;        /* non-zero: drop trailing batch smaller than batch_size */
    int64_t                   prefetch;         /* 0: default (2); < 0: synchronous (0 threads); 1 .. 16: ring slots */
    int64_t                   device;           /* OMX_LOADER_DEVICE_AUTO (0), _CPU (1), _GPU (2) */
    int64_t                   has_gpu_budget;   /* 0: default 90% free memory; non-zero: gpu_budget >= 0 in bytes */
    int64_t                   gpu_budget;
    int64_t                   has_tolerance;    /* 0: no tolerance check; non-zero: tolerance_sec >= 0 */
    double                    tolerance_sec;
    int64_t                   has_direction;    /* 0: OMX_ASOF_NEAREST; non-zero: OMX_ASOF_BACKWARD / _FORWARD / _NEAREST */
    int64_t                   direction;
    const char               *decoder;          /* NULL or "": dataset's decoder ("auto", "nvdec", "dav1d", ...) */
} omx_loader_options;

omx_status  omx_loader_create(omx_dataset *d, const omx_loader_options *opts, omx_loader **out);
void        omx_loader_free(omx_loader *l);
int64_t     omx_loader_anchor_count(const omx_loader *l);
int64_t     omx_loader_batch_count(const omx_loader *l);
int32_t     omx_loader_on_gpu(const omx_loader *l);
int64_t     omx_loader_epoch(const omx_loader *l);
omx_status  omx_loader_set_epoch(omx_loader *l, int64_t epoch);
omx_status  omx_loader_reset(omx_loader *l);
omx_status  omx_loader_next(omx_loader *l, omx_batch **out);

void        omx_batch_free(omx_batch *b);
int64_t     omx_batch_size(const omx_batch *b);
int32_t     omx_batch_on_gpu(const omx_batch *b);
int64_t     omx_batch_device_id(const omx_batch *b);
int64_t     omx_batch_tensor_count(const omx_batch *b);
const char *omx_batch_tensor_name(omx_batch *b, int64_t i);
int64_t     omx_batch_find_tensor(const omx_batch *b, const char *name);
uintptr_t   omx_batch_tensor_ptr(const omx_batch *b, int64_t i);
int64_t     omx_batch_tensor_dtype(const omx_batch *b, int64_t i);
int64_t     omx_batch_tensor_bytes(const omx_batch *b, int64_t i);
int64_t     omx_batch_tensor_ndim(const omx_batch *b, int64_t i);
omx_status  omx_batch_tensor_shape(const omx_batch *b, int64_t i, int64_t *out_dims, int64_t max_dims);
omx_status  omx_batch_tensor_copy_to_host(const omx_batch *b, int64_t i, void *dst, int64_t dst_bytes);

#ifdef __cplusplus
}
#endif

#endif /* OMXCORE_ROBOT_H */
