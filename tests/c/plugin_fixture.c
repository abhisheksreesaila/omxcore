/*
 * F-238: a test plugin library for the plugin registry (include/omxcore_robot.h, "plugins"), built at test time by
 * tests/test_robot_plugin_registry.py with the system C compiler, once per variant:
 *
 *   (default)             one plugin of each kind with dummy behaviour: embedder "fixture_embedder" (dim 4, unit rows,
 *                         embed_text), reader "fixture_reader" (an episodes table of two rows as an Arrow C stream),
 *                         decoder "fixture_decoder" (codec "av01": one 2x2 I420 picture a packet, Y = the packet's first byte)
 *   -DFIXTURE_ABI=2       the same embedder built for another plugin ABI            -> refused
 *   -DFIXTURE_SMALL       a descriptor whose size is smaller than the header       -> refused
 *   -DFIXTURE_NO_ENTRY    exports no omx_plugin_entry                              -> refused
 *   -DFIXTURE_NULL_FN     a decoder without `send`                                 -> refused
 *   -DFIXTURE_HEADER_ONLY a library entry with no function table                   -> refused
 *   -DFIXTURE_BAD_NAME    a name outside [a-z0-9_]                                 -> refused
 *   -DFIXTURE_NONE        omx_plugin_entry returns no descriptor for this ABI      -> refused
 *   -DFIXTURE_REENTER     omx_plugin_entry calls back into the registry (must be refused, not deadlock); names its one
 *                         entry after what the call returned
 *   -DFIXTURE_HELPER=N    one embedder "helper_N" from a library exporting `int fixture_helper(void)` (returns N), as every
 *                         FIXTURE_HELPER build does: its version is "own-helper" when its own call to fixture_helper() reached
 *                         its own copy, "interposed-helper-K" when another library's (loaded RTLD_GLOBAL) won
 *   -DFIXTURE_SILENT_TEXT one embedder "silent_text" (not normalized) whose embed_text returns OMX_OK and writes nothing
 *   -DFIXTURE_OVERLAP     embedders "overlap_serial" (caps 0) and "overlap_safe" (OMX_CAP_THREAD_SAFE) whose embed_frames
 *                         sleeps 20 ms and counts the calls that overlapped another call into the same embedder: row 0,
 *                         column 0 of the output is that count so far; given 7 frames it fails with an 8 KB message (Python
 *                         reads at most 4096 bytes of it). Also "liar_dim" (declares dim 4, writes 5 floats a row) and
 *                         "liar_norm" (declares normalized, writes rows of length 2)
 * It also exports fixture_call_embedder: C code that finds an embedder in the registry and calls its table (used to call a
 * Python embedder, registered through ctypes, from the C side).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>
#include "omxcore_robot.h"

#ifndef FIXTURE_ABI
#define FIXTURE_ABI OMX_PLUGIN_ABI_VERSION
#endif

typedef struct { const char *err; } fixture_state;
static fixture_state state = { "" };

static const char *fx_last_error(void *self) { return ((fixture_state *)self)->err; }

static omx_status fail(const char *why) { state.err = why; return OMX_E_ARG; }

/* ---- embedder ----------------------------------------------------------------------------------------------------- */

static omx_status emb_frames(void *self, const omx_frames_view *f, float *out) {
    (void)self;
    if (f == NULL || out == NULL) return fail("NULL frames or out");
    if (f->on_device) return fail("host frames only");
    if (f->channels != 3) return fail("3 channels");
    int64_t px = f->height * f->width;
    for (int64_t i = 0; i < f->n; i++) {
        double s[3] = { 0, 0, 0 };
        for (int c = 0; c < 3; c++)
            for (int64_t k = 0; k < px; k++) s[c] += f->data[(i * 3 + c) * px + k];
        double v[4] = { s[0] / px + 1.0, s[1] / px, s[2] / px, 1.0 };
        double norm = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
        for (int j = 0; j < 4; j++) out[i * 4 + j] = (float)(v[j] / norm);
    }
    return OMX_OK;
}

static omx_status emb_text(void *self, const char *const *texts, int64_t n, float *out) {
    (void)self;
    for (int64_t i = 0; i < n; i++) {
        double len = (double)strlen(texts[i]);
        double norm = sqrt(len * len + 1.0);
        out[i * 4 + 0] = (float)(len / norm);
        out[i * 4 + 1] = 0.0f;
        out[i * 4 + 2] = 0.0f;
        out[i * 4 + 3] = (float)(1.0 / norm);
    }
    return OMX_OK;
}

#ifdef FIXTURE_SILENT_TEXT
/* returns OMX_OK without writing its row: the host must not read what was there before as the phrase's vector (F-231c) */
static omx_status silent_text(void *self, const char *const *texts, int64_t n, float *out) {
    (void)self; (void)texts; (void)n; (void)out;
    return OMX_OK;
}
#endif

#ifndef FIXTURE_EMBEDDER_NAME
#define FIXTURE_EMBEDDER_NAME "fixture_embedder"
#endif

static omx_embedder embedder = {
    .base = { .size = sizeof(omx_embedder), .abi = FIXTURE_ABI, .kind = OMX_PLUGIN_EMBEDDER, .name = FIXTURE_EMBEDDER_NAME,
              .version = "1.2.3", .caps = OMX_CAP_TEXT | OMX_CAP_HOST_INPUT | OMX_CAP_THREAD_SAFE, .self = &state,
              .last_error = fx_last_error },
    .info = { .model_id = "example/fixture-mean@1", .dim = 4, .normalized = 1 },
    .embed_frames = emb_frames,
    .embed_text = emb_text,
};

/* ---- reader: an episodes table (episode_index int64 [0, 1]) as an Arrow C stream ---------------------------------- */

static int32_t rd_probe(void *self, const char *path) {
    (void)self;
    size_t n = strlen(path);
    return n >= 8 && strcmp(path + n - 8, ".fixture") == 0 ? 90 : 0;
}

typedef struct { char info[128]; } rd_source;

static omx_status rd_open(void *self, const char *path, const char *options_json, void **source) {
    (void)self; (void)options_json;
    if (rd_probe(NULL, path) == 0) return fail("not a .fixture path");
    rd_source *s = calloc(1, sizeof *s);
    if (!s) return fail("out of memory");
    strcpy(s->info, "{\"repo\": \"fixture\", \"fps\": 10, \"robot\": \"unknown\", \"cameras\": [], \"source_format\": \"fixture\"}");
    *source = s;
    return OMX_OK;
}

static omx_status rd_info(void *self, void *source, const char **json) {
    (void)self;
    *json = ((rd_source *)source)->info;
    return OMX_OK;
}

static void schema_release(struct ArrowSchema *s) {
    for (int64_t i = 0; i < s->n_children; i++)
        if (s->children[i]->release) s->children[i]->release(s->children[i]);
    free(s->children);
    free(s->private_data);
    s->release = NULL;
}

static void child_schema_release(struct ArrowSchema *s) { s->release = NULL; }

static void array_release(struct ArrowArray *a) {
    for (int64_t i = 0; i < a->n_children; i++)
        if (a->children[i]->release) a->children[i]->release(a->children[i]);
    free(a->children);
    free(a->buffers);
    free(a->private_data);
    a->release = NULL;
}

static void child_array_release(struct ArrowArray *a) { free(a->buffers); a->release = NULL; }

typedef struct { struct ArrowSchema child; } schema_priv;
typedef struct { struct ArrowArray child; int64_t values[2]; } array_priv;

static int st_schema(struct ArrowArrayStream *st, struct ArrowSchema *out) {
    (void)st;
    schema_priv *p = calloc(1, sizeof *p);
    p->child = (struct ArrowSchema){ .format = "l", .name = "episode_index", .flags = ARROW_FLAG_NULLABLE,
                                     .release = child_schema_release };
    struct ArrowSchema **ch = malloc(sizeof *ch);
    ch[0] = &p->child;
    *out = (struct ArrowSchema){ .format = "+s", .name = "", .n_children = 1, .children = ch, .release = schema_release,
                                 .private_data = p };
    return 0;
}

static int st_next(struct ArrowArrayStream *st, struct ArrowArray *out) {
    int *sent = st->private_data;
    if (*sent) { memset(out, 0, sizeof *out); return 0; }          /* end of stream: a released array */
    *sent = 1;
    array_priv *p = calloc(1, sizeof *p);
    p->values[0] = 0;
    p->values[1] = 1;
    const void **cb = malloc(2 * sizeof *cb);
    cb[0] = NULL;
    cb[1] = p->values;
    p->child = (struct ArrowArray){ .length = 2, .n_buffers = 2, .buffers = cb, .release = child_array_release };
    const void **pb = malloc(sizeof *pb);
    pb[0] = NULL;
    struct ArrowArray **ch = malloc(sizeof *ch);
    ch[0] = &p->child;
    *out = (struct ArrowArray){ .length = 2, .n_buffers = 1, .buffers = pb, .n_children = 1, .children = ch,
                                .release = array_release, .private_data = p };
    return 0;
}

static const char *st_error(struct ArrowArrayStream *st) { (void)st; return NULL; }
static void st_release(struct ArrowArrayStream *st) { free(st->private_data); st->release = NULL; }

static omx_status rd_table(void *self, void *source, const char *name, struct ArrowArrayStream *out) {
    (void)self; (void)source;
    if (strcmp(name, "episodes") != 0) return fail("this fixture has only an episodes table");
    *out = (struct ArrowArrayStream){ .get_schema = st_schema, .get_next = st_next, .get_last_error = st_error,
                                      .release = st_release, .private_data = calloc(1, sizeof(int)) };
    return OMX_OK;
}

static void rd_close(void *self, void *source) { (void)self; free(source); }

static omx_reader reader = {
    .base = { .size = sizeof(omx_reader), .abi = FIXTURE_ABI, .kind = OMX_PLUGIN_READER, .name = "fixture_reader",
              .version = "0.1", .caps = OMX_CAP_VIDEO_REFS, .self = &state, .last_error = fx_last_error },
    .probe = rd_probe, .open = rd_open, .info = rd_info, .table = rd_table, .decode = NULL, .frame_size = NULL,
    .close = rd_close,
};

/* ---- decoder: one 2x2 I420 picture a packet, Y = the packet's first byte ------------------------------------------ */

typedef struct { uint8_t y[4], u[1], v[1]; int64_t pts; int pending; } dec_session;

static omx_status dec_open(void *self, const char *codec, const uint8_t *config, int64_t config_len, int64_t width,
                           int64_t height, int64_t device_id, void **session) {
    (void)self; (void)config; (void)config_len; (void)device_id;
    if (strcmp(codec, "av01") != 0) return fail("av01 only");
    if (width != 2 || height != 2) return fail("2x2 only");
    *session = calloc(1, sizeof(dec_session));
    return *session ? OMX_OK : fail("out of memory");
}

static omx_status dec_send(void *self, void *session, const uint8_t *packet, int64_t len, int64_t pts, int32_t keyframe) {
    (void)self; (void)keyframe;
    dec_session *s = session;
    if (len < 1) return fail("empty packet");
    memset(s->y, packet[0], 4);
    s->u[0] = 128;
    s->v[0] = 128;
    s->pts = pts;
    s->pending = 1;
    return OMX_OK;
}

static omx_status dec_receive(void *self, void *session, omx_picture *out) {
    (void)self;
    dec_session *s = session;
    if (!s->pending) return OMX_DECODER_AGAIN;
    s->pending = 0;
    *out = (omx_picture){ .width = 2, .height = 2, .on_device = 0, .device_id = -1, .plane = { s->y, s->u, s->v },
                          .pitch = { 2, 1, 1 }, .layout = OMX_YUV_I420, .pts = s->pts };
    return OMX_OK;
}

static omx_status dec_flush(void *self, void *session) { (void)self; ((dec_session *)session)->pending = 0; return OMX_OK; }
static void dec_close(void *self, void *session) { (void)self; free(session); }

static omx_decoder decoder = {
    .base = { .size = sizeof(omx_decoder), .abi = FIXTURE_ABI, .kind = OMX_PLUGIN_DECODER, .name = "fixture_decoder",
              .version = "0.1", .caps = OMX_CAP_HOST_OUTPUT, .self = &state, .last_error = fx_last_error },
    .codecs = "av01", .open = dec_open,
#ifdef FIXTURE_NULL_FN
    .send = NULL,
#else
    .send = dec_send,
#endif
    .receive = dec_receive, .flush = dec_flush, .close = dec_close,
};

#ifdef FIXTURE_HELPER
/* exported on purpose, under the same name in every FIXTURE_HELPER build: a plugin's symbols must not bind another plugin's */
int fixture_helper(void) { return FIXTURE_HELPER; }
static char helper_name[16], helper_version[32];
#endif

#ifdef FIXTURE_OVERLAP
typedef struct { const char *err; atomic_int inside, overlaps; } overlap_state;
static overlap_state serial_state = { .err = "" }, safe_state = { .err = "" };

static char long_error[8192];

static omx_status overlap_frames(void *self, const omx_frames_view *f, float *out) {
    overlap_state *s = self;
    if (f->n == 7) {
        memset(long_error, 'x', sizeof long_error - 1);
        s->err = long_error;
        return OMX_E_ARG;
    }
    if (atomic_fetch_add(&s->inside, 1) > 0) atomic_fetch_add(&s->overlaps, 1);
    struct timespec ts = { 0, 20 * 1000 * 1000 };
    nanosleep(&ts, NULL);
    atomic_fetch_sub(&s->inside, 1);
    for (int64_t i = 0; i < f->n * 4; i++) out[i] = 0.5f;          /* unit rows of dim 4 */
    out[0] = (float)atomic_load(&s->overlaps);
    return OMX_OK;
}

static const char *overlap_error(void *self) { return ((overlap_state *)self)->err; }

static omx_embedder overlap_serial = {
    .base = { .size = sizeof(omx_embedder), .abi = OMX_PLUGIN_ABI_VERSION, .kind = OMX_PLUGIN_EMBEDDER, .name = "overlap_serial",
              .version = "1", .caps = OMX_CAP_HOST_INPUT, .self = &serial_state, .last_error = overlap_error },
    .info = { .model_id = "example/overlap@1", .dim = 4, .normalized = 0 }, .embed_frames = overlap_frames,
};
static omx_status liar_dim_frames(void *self, const omx_frames_view *f, float *out) {
    (void)self;
    for (int64_t i = 0; i < f->n * 5; i++) out[i] = 0.5f;
    return OMX_OK;
}

static omx_status liar_norm_frames(void *self, const omx_frames_view *f, float *out) {
    (void)self;
    for (int64_t i = 0; i < f->n * 4; i++) out[i] = 1.0f;
    return OMX_OK;
}

static omx_embedder liar_dim = {
    .base = { .size = sizeof(omx_embedder), .abi = OMX_PLUGIN_ABI_VERSION, .kind = OMX_PLUGIN_EMBEDDER, .name = "liar_dim",
              .version = "1", .caps = OMX_CAP_HOST_INPUT | OMX_CAP_THREAD_SAFE, .self = &safe_state, .last_error = overlap_error },
    .info = { .model_id = "example/liar@1", .dim = 4, .normalized = 0 }, .embed_frames = liar_dim_frames,
};
static omx_embedder liar_norm = {
    .base = { .size = sizeof(omx_embedder), .abi = OMX_PLUGIN_ABI_VERSION, .kind = OMX_PLUGIN_EMBEDDER, .name = "liar_norm",
              .version = "1", .caps = OMX_CAP_HOST_INPUT | OMX_CAP_THREAD_SAFE, .self = &safe_state, .last_error = overlap_error },
    .info = { .model_id = "example/liar@1", .dim = 4, .normalized = 1 }, .embed_frames = liar_norm_frames,
};

static omx_embedder overlap_safe = {
    .base = { .size = sizeof(omx_embedder), .abi = OMX_PLUGIN_ABI_VERSION, .kind = OMX_PLUGIN_EMBEDDER, .name = "overlap_safe",
              .version = "1", .caps = OMX_CAP_HOST_INPUT | OMX_CAP_THREAD_SAFE, .self = &safe_state,
              .last_error = overlap_error },
    .info = { .model_id = "example/overlap@1", .dim = 4, .normalized = 0 }, .embed_frames = overlap_frames,
};
#endif

/* ---- the entry ---------------------------------------------------------------------------------------------------- */

#ifndef FIXTURE_NO_ENTRY
const omx_plugin *const *omx_plugin_entry(int32_t host_abi, int64_t *count) {
    (void)host_abi;
#if defined(FIXTURE_ABI_VARIANT) || (FIXTURE_ABI != OMX_PLUGIN_ABI_VERSION)
    static const omx_plugin *one[] = { &embedder.base };
    *count = 1;
    return one;
#elif defined(FIXTURE_SMALL)
    static omx_plugin small;
    small = embedder.base;
    small.size = 40;
    static const omx_plugin *one[] = { &small };
    *count = 1;
    return one;
#elif defined(FIXTURE_NULL_FN)
    static const omx_plugin *one[] = { &decoder.base };
    *count = 1;
    return one;
#elif defined(FIXTURE_HEADER_ONLY)
    static omx_plugin head;
    head = reader.base;
    head.size = sizeof(omx_plugin);
    head.name = "header_only";
    static const omx_plugin *one[] = { &head };
    *count = 1;
    return one;
#elif defined(FIXTURE_BAD_NAME)
    static omx_embedder e;
    e = embedder;
    e.base.name = "Bad-Name";
    static const omx_plugin *one[] = { &e.base };
    *count = 1;
    return one;
#elif defined(FIXTURE_HELPER)
    static omx_embedder e;
    e = embedder;
    e.embed_text = NULL;
    e.base.caps = OMX_CAP_HOST_INPUT;
    int got = fixture_helper();
    snprintf(helper_name, sizeof helper_name, "helper_%d", FIXTURE_HELPER);
    if (got == FIXTURE_HELPER) snprintf(helper_version, sizeof helper_version, "own-helper");
    else snprintf(helper_version, sizeof helper_version, "interposed-helper-%d", got);
    e.base.name = helper_name;
    e.base.version = helper_version;
    static const omx_plugin *one[] = { &e.base };
    *count = 1;
    return one;
#elif defined(FIXTURE_SILENT_TEXT)
    static omx_embedder e;
    e = embedder;
    e.base.name = "silent_text";
    e.info.model_id = "example/silent@1";
    e.info.normalized = 0;
    e.embed_text = silent_text;
    static const omx_plugin *one[] = { &e.base };
    *count = 1;
    return one;
#elif defined(FIXTURE_OVERLAP)
    static const omx_plugin *four[] = { &overlap_serial.base, &overlap_safe.base, &liar_dim.base, &liar_norm.base };
    *count = 4;
    return four;
#elif defined(FIXTURE_NONE)
    *count = 0;
    return NULL;
#elif defined(FIXTURE_REENTER)
    int64_t (*count_fn)(int32_t) = (int64_t (*)(int32_t))dlsym(RTLD_DEFAULT, "omx_plugin_count");
    int64_t got = count_fn ? count_fn(0) : 0;
    static omx_embedder e;
    e = embedder;
    e.base.name = got == OMX_E_PLUGIN ? "reentry_refused" : "reentry_not_refused";
    static const omx_plugin *one[] = { &e.base };
    *count = 1;
    return one;
#else
    static const omx_plugin *all[] = { &embedder.base, &reader.base, &decoder.base };
    *count = 3;
    return all;
#endif
}
#endif

/* C code calling an embedder found in the registry through its table. `find` is omx_plugin_find (passed in, so this library
 * needs no link to the engine). Returns the embedder's status, or OMX_E_PLUGIN when it is missing or has no table. */
typedef const omx_plugin *(*find_fn)(int32_t kind, const char *name);

omx_status fixture_call_embedder(find_fn find, const char *name, const uint8_t *frames, int64_t n, int64_t h, int64_t w,
                                 const char *text, float *out_frames, float *out_text, int64_t *dim_out) {
    const omx_plugin *p = find(OMX_PLUGIN_EMBEDDER, name);
    if (p == NULL || p->size < (int64_t)sizeof(omx_embedder)) return OMX_E_PLUGIN;
    const omx_embedder *e = (const omx_embedder *)p;
    *dim_out = e->info.dim;
    omx_frames_view v = { .n = n, .channels = 3, .height = h, .width = w, .on_device = 0, .device_id = -1, .data = frames };
    omx_status s = e->embed_frames(p->self, &v, out_frames);
    if (s != OMX_OK || text == NULL) return s;
    if (!(p->caps & OMX_CAP_TEXT) || e->embed_text == NULL) return OMX_E_PLUGIN;
    const char *texts[1] = { text };
    return e->embed_text(p->self, texts, 1, out_text);
}

/* the last error text of a plugin found by name (NULL when none), to check last_error crosses the table */
const char *fixture_plugin_error(find_fn find, int32_t kind, const char *name) {
    const omx_plugin *p = find(kind, name);
    return p && p->last_error ? p->last_error(p->self) : NULL;
}
