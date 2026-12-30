/*
 * omxcore.h: the unified C interface to the omxcore SQL, Parquet, Arrow and GPU engine (V1-002).
 *
 * The library is libomxcore.so (Linux) / libomxcore.dylib (macOS), built by `bash scripts/build_capi.sh`.
 * It exports both the core engine API declared here and the optional robotics extensions declared in
 * `include/omxcore_robot.h` from one shared library, with zero Python linkage.
 *
 * Linking: cc app.c -I include -L build -lomxcore -Wl,-rpath,<dir of the library>.
 * Unloading: the per-thread error message is freed by a pthread key destructor inside the library, so do not
 * dlclose it while any thread that called it is still alive.
 *
 * Thread safety:
 *   - `omx_conn *` holds an internal per-connection mutex: concurrent calls on one connection handle from
 *     multiple threads (including Python `ctypes` with the GIL released) serialize safely. Separate connections
 *     run in parallel, except that a single `omx_device_table *` registered on multiple connections must not be
 *     queried concurrently across those connections (over-budget residency state on one `DeviceTable` is mutated
 *     without a cross-connection lock).
 *   - `omx_conn_cancel()` is lock-free atomic and safe to call from another thread or signal handler while
 *     `omx_conn_sql*()` is running on a live connection. `omx_close(c)` destroys the connection and its mutex and
 *     must NOT race with any other call on `c`, including `omx_conn_cancel(c)`.
 *   - `omx_result *`, `omx_scan *`, and `omx_device_table *` are read-only once created (except lazy word
 *     materialization in `omx_result_word`); use each mutable handle from one thread at a time.
 *   - `omx_last_error()` / `omx_last_error_hint()` / `omx_last_error_budget()` are per thread.
 */
#ifndef OMXCORE_H
#define OMXCORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OMX_ABI_VERSION 1

typedef int32_t omx_status;
#define OMX_OK              0
#define OMX_E_ARG          -1   /* a bad argument: a range (k, unit, device, ids), a size (buffer), NULL data, a NaN, SQL refused */
#define OMX_E_HANDLE       -2   /* a NULL handle */
#define OMX_E_STATE        -3   /* the handle is not ready: an index searched before omx_vec_build, or a released DeviceTable */
#define OMX_E_NO_GPU       -4   /* a GPU or NVDEC was asked for and this machine (or build) has none */
#define OMX_E_IO           -5   /* a file or folder could not be opened for reading or writing (missing, no permission) */
#define OMX_E_FORMAT       -6   /* a file is malformed or truncated (MP4, JSON, Parquet, Arrow), or a dataset is inconsistent */
#define OMX_E_UNSUPPORTED  -7   /* valid input the engine does not handle yet (e.g. 128-bit column in omx_result_int64) */
#define OMX_E_FAILED       -8   /* the engine raised past the argument checks (including query cancellation); omx_last_error() says why */
#define OMX_E_BUDGET       -9   /* the call does not fit the GPU memory that can be used now (omx_last_error_budget) */
#define OMX_E_MISMATCH    -10   /* another model or another vector width than the index records */
#define OMX_E_PLUGIN      -11   /* a plugin not found, of another ABI, or breaking its contract */

#define OMX_DEVICE_AUTO    -1   /* GPU when resident/beneficial, else CPU */
#define OMX_DEVICE_CPU      0
#define OMX_DEVICE_GPU      1

#define OMX_KIND_INT       0    /* omx_result_int64 (or omx_result_wide_int128 when wide): the value */
#define OMX_KIND_DECIMAL   1    /* omx_result_int64 (or omx_result_wide_int128 when wide): scaled integer (value * 10^scale) */
#define OMX_KIND_TEXT      2    /* omx_result_int64: dictionary codes; omx_result_word(code) is the text */
#define OMX_KIND_DATE      3    /* omx_result_int64: days since 1970-01-01 */
#define OMX_KIND_BOOL      4    /* omx_result_int64: 0 / 1 */
#define OMX_KIND_FLOAT     5    /* omx_result_float64 */
#define OMX_KIND_VECTOR    6    /* omx_result_vectors: rows * dim float32, row-major (omx_result_column_dim) */
#define OMX_KIND_TIMESTAMP 7    /* omx_result_int64: nanoseconds since 1970-01-01 (scale 1 = UTC, 0 = naive) */

/* ---- version, errors & device discovery ---------------------------------------------------------------------- */

int32_t     omx_abi_version(void);
const char *omx_status_name(omx_status status);
const char *omx_last_error(void);
const char *omx_last_error_hint(void);
int32_t     omx_last_error_budget(int64_t out3[3]);
int32_t     omx_gpu_available(void);
/* Copies "<device name> · <api>" (UTF-8, NUL-terminated; "" when no GPU) into dst when dst_bytes is enough;
 * returns the bytes needed including NUL (pass dst NULL or dst_bytes 0 to ask). */
int64_t     omx_device_info(char *dst, int64_t dst_bytes);

/* ---- core handles -------------------------------------------------------------------------------------------- */

typedef struct omx_conn         omx_conn;
typedef struct omx_result       omx_result;
typedef struct omx_scan         omx_scan;
typedef struct omx_device_table omx_device_table;

/* ---- Arrow C Data & Stream Interface structs ----------------------------------------------------------------- */

#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE

#define ARROW_FLAG_DICTIONARY_ORDERED 1
#define ARROW_FLAG_NULLABLE 2
#define ARROW_FLAG_MAP_KEYS_SORTED 4

struct ArrowSchema {
    const char *format;
    const char *name;
    const char *metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema **children;
    struct ArrowSchema *dictionary;
    void (*release)(struct ArrowSchema *);
    void *private_data;
};

struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void **buffers;
    struct ArrowArray **children;
    struct ArrowArray *dictionary;
    void (*release)(struct ArrowArray *);
    void *private_data;
};

#endif /* ARROW_C_DATA_INTERFACE */

#ifndef ARROW_C_STREAM_INTERFACE
#define ARROW_C_STREAM_INTERFACE

struct ArrowArrayStream {
    int (*get_schema)(struct ArrowArrayStream *, struct ArrowSchema *out);
    int (*get_next)(struct ArrowArrayStream *, struct ArrowArray *out);
    const char *(*get_last_error)(struct ArrowArrayStream *);
    void (*release)(struct ArrowArrayStream *);
    void *private_data;
};

#endif /* ARROW_C_STREAM_INTERFACE */

/* ---- result tables ------------------------------------------------------------------------------------------- */

void        omx_result_free(omx_result *r);
int64_t     omx_result_rows(const omx_result *r);
int64_t     omx_result_columns(const omx_result *r);
int32_t     omx_result_device(const omx_result *r);
int64_t     omx_result_notes(const omx_result *r, char *dst, int64_t dst_bytes);
int64_t     omx_result_column_name(const omx_result *r, int64_t c, char *dst, int64_t dst_bytes);
int64_t     omx_result_column_kind(const omx_result *r, int64_t c);
int64_t     omx_result_column_scale(const omx_result *r, int64_t c);
int64_t     omx_result_column_dim(const omx_result *r, int64_t c);
/* 1 when column c has 128-bit wide storage (wide SUM / DECIMAL), 0 otherwise, or negative status on error. */
int32_t     omx_result_column_is_wide(const omx_result *r, int64_t c);
omx_status  omx_result_valid(const omx_result *r, int64_t c, uint8_t *dst, int64_t n);
/* Refuses 128-bit wide columns with OMX_E_UNSUPPORTED (use omx_result_wide_int128 or Arrow export). */
omx_status  omx_result_int64(const omx_result *r, int64_t c, int64_t *dst, int64_t n);
/* Reads INT or DECIMAL column c (wide or narrow) as signed 128-bit two's complement pairs:
 * value = ((__int128)dst_hi[i] << 64) | (uint64_t)dst_lo[i]. Writes (0, 0) in NULL rows. */
omx_status  omx_result_wide_int128(const omx_result *r, int64_t c, int64_t *dst_lo, int64_t *dst_hi, int64_t n);
omx_status  omx_result_float64(const omx_result *r, int64_t c, double *dst, int64_t n);
omx_status  omx_result_vectors(const omx_result *r, int64_t c, float *dst, int64_t n);
int64_t     omx_result_word_count(const omx_result *r, int64_t c);
const char *omx_result_word(omx_result *r, int64_t c, int64_t code);
/* The engine's own storage of column c, valid until the result is freed: 8-byte slots (int64, or a FLOAT's double), or a VECTOR's
 * float32 rows. NULL for a column with no rows, on an error, and for a column the engine keeps in narrower values
 * (OMX_E_UNSUPPORTED; common in results read from Parquet): use omx_result_int64 or omx_result_arrow for those. NULL with
 * OMX_E_UNSUPPORTED also for a 128-bit wide column: use omx_result_wide_int128 or omx_result_arrow. */
const void *omx_result_column_data(const omx_result *r, int64_t c);

/* Two-way Arrow C Data / Stream Interface on results:
 *   - Export (`omx_result_arrow`, `omx_result_arrow_stream`): exports the table as a nullable struct array ("+s"),
 *     zero-copy for INT ("l"), FLOAT ("g"), TEXT dictionary codes ("l"), VECTOR ("+w:d"), and TIMESTAMP ("tsn:");
 *     converted for BOOL ("b"), DATE ("tdD"), and DECIMAL ("d:19,s" / wide "d:38,s"). Exported arrays retain the
 *     underlying columns until their `release` callback runs (free `omx_result` in any order; release from any
 *     thread). On failure, output structs are left released (`release == NULL`).
 *     `chunk_rows == 0` emits one batch; `chunk_rows < 0` returns `OMX_E_ARG`.
 *   - Import (`omx_result_from_arrow_stream`): consumes and ALWAYS releases `stream` (on both success and refusal).
 *     Supports int8..64, uint8..64 (values > INT64_MAX refused), null, float32/64, bool, date32/64, decimal128
 *     (scale 0..18, wide past int64), timestamp, utf8 ("u"), large_utf8 ("U"), utf8_view ("vu"), signed/unsigned
 *     dictionaries over u/U/vu, and fixed_size_list/list/large_list of float32/64 as VECTOR. Enforces a running
 *     memory budget of half of RAM (max 16 GiB, overridable via `OMXCORE_IMPORT_BUDGET`), <= 2^24 batches,
 *     <= 2^31 rows, <= 65,536 columns. Errors: OMX_E_UNSUPPORTED (unsupported type / 0 columns), OMX_E_FORMAT
 *     (malformed Arrow struct / bad UTF-8 / out-of-bounds view or offset), OMX_E_PLUGIN (callback failure). */
omx_status  omx_result_arrow(const omx_result *r, struct ArrowSchema *schema, struct ArrowArray *array);
omx_status  omx_result_arrow_stream(const omx_result *r, int64_t chunk_rows, struct ArrowArrayStream *out);
omx_status  omx_result_from_arrow_stream(struct ArrowArrayStream *stream, omx_result **out);

/* ---- standalone SQL & Parquet -------------------------------------------------------------------------------- */

/* One SQL query over `n_tables` named result tables (0 .. 4096; `table_names[i]` -> `tables[i]`, shared without
 * copying) and/or Parquet / CSV / TSV files named directly in FROM / JOIN (`FROM 'path.parquet'`). `params` holds
 * float32 `?` query vectors sequentially (`param_lens[i]` floats each, `n_params` 0 .. 64; NULL / NULL / 0 for none).
 * `omx_sql_device` accepts `device` in { OMX_DEVICE_AUTO (-1), OMX_DEVICE_CPU (0), OMX_DEVICE_GPU (1) }.
 * Errors: OMX_E_ARG (bad args, duplicate/empty table name, SQL refused), OMX_E_HANDLE (NULL `tables[i]`),
 * OMX_E_NO_GPU (GPU requested without one), OMX_E_IO (unreadable file), OMX_E_FORMAT (malformed file),
 * OMX_E_UNSUPPORTED, OMX_E_FAILED. `*out` is NULL on failure; free with `omx_result_free`. */
omx_status  omx_sql(const char *query, const char *const *table_names, const omx_result *const *tables, int64_t n_tables,
                    const float *params, const int64_t *param_lens, int64_t n_params, omx_result **out);
omx_status  omx_sql_device(const char *query, const char *const *table_names, const omx_result *const *tables, int64_t n_tables,
                           const float *params, const int64_t *param_lens, int64_t n_params, int64_t device, omx_result **out);

omx_status  omx_read_parquet(const char *path, omx_result **out);
omx_status  omx_write_parquet(const omx_result *r, const char *path);
omx_status  omx_scan_parquet(const char *path, omx_scan **out);
void        omx_scan_free(omx_scan *s);
int64_t     omx_scan_rows(const omx_scan *s);
int64_t     omx_scan_columns(const omx_scan *s);

/* ---- GPU DeviceTable handles --------------------------------------------------------------------------------- */

omx_status  omx_device_table_from_result(const omx_result *r, omx_device_table **out);
omx_status  omx_device_table_from_scan(const omx_scan *s, omx_device_table **out);
void        omx_device_table_free(omx_device_table *dt);
int64_t     omx_device_table_rows(const omx_device_table *dt);
int64_t     omx_device_table_bytes(const omx_device_table *dt);
int32_t     omx_device_table_is_resident(const omx_device_table *dt);

/* ---- persistent Catalog connections with GPU pinning & thread-safe locking ----------------------------------- */

omx_status  omx_connect(omx_conn **out);
void        omx_close(omx_conn *c);

/* Register a table, scan, DeviceTable, Parquet file (or CSV / TSV, by its extension), or Arrow C stream under `name` (case-insensitive).
 * Re-registering an existing name replaces the table and evicts any prior GPU pin for that name.
 * When `pin != 0`, pins the table on the GPU atomically (returns OMX_E_NO_GPU without modifying the catalog if no GPU).
 * `omx_conn_register_arrow_stream` always releases `stream` on both success and failure. */
omx_status  omx_conn_register_result(omx_conn *c, const char *name, const omx_result *r, int32_t pin);
omx_status  omx_conn_register_scan(omx_conn *c, const char *name, const omx_scan *s, int32_t pin);
omx_status  omx_conn_register_device_table(omx_conn *c, const char *name, const omx_device_table *dt);
omx_status  omx_conn_register_parquet(omx_conn *c, const char *name, const char *path, int32_t pin);
omx_status  omx_conn_register_arrow_stream(omx_conn *c, const char *name, struct ArrowArrayStream *stream, int32_t pin);
omx_status  omx_conn_unregister(omx_conn *c, const char *name);

/* Pin/unpin a registered table on the GPU (`PlannerOptions.device_tables`).
 * Pinning is idempotent; unpinning an unpinned registered table is OMX_OK.
 * Freeing the original `omx_result *` or `omx_device_table *` while pinned is safe (reference-counted). */
omx_status  omx_conn_pin(omx_conn *c, const char *name);
omx_status  omx_conn_unpin(omx_conn *c, const char *name);
int32_t     omx_conn_is_pinned(omx_conn *c, const char *name);

/* Execute SQL over registered tables (and any Parquet/CSV paths named directly in FROM/JOIN) with pinned
 * DeviceTables attached. Thread-safe via the connection's internal mutex. */
omx_status  omx_conn_sql(omx_conn *c, const char *query, int64_t device, omx_result **out);
omx_status  omx_conn_sql_params(omx_conn *c, const char *query, const float *params, const int64_t *param_lens,
                                int64_t n_params, int64_t device, omx_result **out);

/* Lock-free atomic cancellation signal for an in-flight `omx_conn_sql*` call on `c` (Ctrl-C interrupt hook). */
void        omx_conn_cancel(omx_conn *c);

#ifdef __cplusplus
}
#endif

#endif /* OMXCORE_H */
