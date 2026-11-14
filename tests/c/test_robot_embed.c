/* F-239: the embed pipeline through the C interface alone (tests/test_robot_embed.py builds and runs it).
 *
 *   test_robot_embed <dataset folder> <repo id> <out.parquet> [cpu]
 *
 * With `cpu` (run with CUDA_VISIBLE_DEVICES="" and plugins/dav1d built, F-239b): episodes 0, 1, 2 embedded with a zeroed
 * omx_embed_options (memset, then size) through dav1d on the CPU are saved to <out.parquet> (Python compares them with the GPU's),
 * and device frames are OMX_E_NO_GPU (OMX_EMBED_DEVICE_GPU, or a device-input-only plugin).
 *
 * meancolor (plugins/meancolor, found by the registry in this checkout) embeds the dataset: the index records it, its rows equal
 * meancolor's own embed_frames over omx_dataset_frames of the same moments, more datasets' moments go into the same index, and the
 * whole dataset's index is saved to <out.parquet> (Python and mx compare theirs with it). Misbehaving embedders registered here
 * (rows wider than they declare, a NaN, rows off unit length, a failing call) are refused with OMX_E_PLUGIN naming them, and nothing
 * is added. Prints "ok <checks>" and exits 0 when every check passes. */
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "omxcore_robot.h"

static int checks = 0, failed = 0;

#define CHECK(cond, ...) do { checks++; if (!(cond)) { failed++; printf("FAILED %s:%d: ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf(" (last error: %s)\n", omx_last_error() ? omx_last_error() : "NULL"); } } while (0)

static int has(const char *text, const char *part) { return text != NULL && strstr(text, part) != NULL; }

/* ---- misbehaving embedders, registered in process ---------------------------------------------------------------- */
enum { WIDE, NAN_ROW, NON_UNIT, FAILS, MODES };
static const char *names[MODES] = { "bad_wide", "bad_nan", "bad_nonunit", "bad_fails" };
static int modes[MODES] = { WIDE, NAN_ROW, NON_UNIT, FAILS };

static const char *bad_error(void *self) { (void)self; return "boom: the model is not loaded"; }

static omx_status bad_frames(void *self, const omx_frames_view *f, float *out) {
    int mode = *(const int *)self;
    if (mode == FAILS) return OMX_E_ARG;
    int64_t dim = 4, w = mode == WIDE ? dim + 1 : dim;
    for (int64_t i = 0; i < f->n; i++)
        for (int64_t j = 0; j < w; j++) out[i * w + j] = j == 0 ? 1.0f : 0.0f;
    if (mode == NAN_ROW && f->n > 0) out[(f->n - 1) * dim + 2] = NAN;
    if (mode == NON_UNIT && f->n > 0) out[0] = 2.0f;
    return OMX_OK;
}

static omx_embedder bad[MODES];

static void make_bad(void) {
    for (int k = 0; k < MODES; k++) {
        omx_embedder e = {
            .base = { .size = sizeof(omx_embedder), .abi = OMX_PLUGIN_ABI_VERSION, .kind = OMX_PLUGIN_EMBEDDER, .name = names[k],
                      .version = "0.1", .caps = OMX_CAP_HOST_INPUT, .self = &modes[k], .last_error = bad_error },
            .info = { .model_id = "test/bad@1", .dim = 4, .normalized = 1 },
            .embed_frames = bad_frames,
        };
        bad[k] = e;
    }
}

/* a device-input-only embedder: records what it was handed, writes unit rows (it never reads the pixels) */
static int64_t dev_seen_on_device = -1, dev_calls = 0;
static omx_status dev_frames(void *self, const omx_frames_view *f, float *out) {
    (void)self;
    dev_seen_on_device = f->on_device;
    dev_calls++;
    for (int64_t i = 0; i < f->n; i++)
        for (int j = 0; j < 4; j++) out[i * 4 + j] = j == 0 ? 1.0f : 0.0f;
    return OMX_OK;
}
static omx_embedder dev_only = {
    .base = { .size = sizeof(omx_embedder), .abi = OMX_PLUGIN_ABI_VERSION, .kind = OMX_PLUGIN_EMBEDDER, .name = "dev_only",
              .version = "0.1", .caps = OMX_CAP_DEVICE_INPUT, .self = NULL, .last_error = NULL },
    .info = { .model_id = "test/dev-only@1", .dim = 4, .normalized = 1 },
    .embed_frames = dev_frames,
};

/* the defaults: a zeroed struct with its size (D-W239-6; device 0 is OMX_EMBED_DEVICE_AUTO, F-239b) */
static omx_embed_options options(void) {
    omx_embed_options o;
    memset(&o, 0, sizeof o);
    o.size = sizeof o;
    return o;
}

static int cpu_mode(omx_dataset *d, const omx_embedder *mc, const char *repo, const char *out_path) {
    CHECK(omx_gpu_available() == 0, "the GPU is hidden (CUDA_VISIBLE_DEVICES=\"\")");
    int64_t eps[3] = { 0, 1, 2 };
    omx_embed_options o = options();
    o.episodes = eps;
    o.n_episodes = 3;
    o.dataset = repo;
    omx_index *idx = NULL;
    omx_embed_stats st;
    CHECK(omx_dataset_embed(d, mc, &o, &idx, &st) == OMX_OK && idx != NULL && st.on_device == 0 && st.episodes == 3,
          "a zeroed options struct embeds on the CPU (dav1d)");
    CHECK(idx != NULL && omx_index_save(idx, out_path) == OMX_OK, "save %s", out_path);
    omx_index_free(idx);
    omx_index *none = NULL;
    o.device = OMX_EMBED_DEVICE_GPU;
    CHECK(omx_dataset_embed(d, mc, &o, &none, NULL) == OMX_E_PLUGIN, "device GPU for a host-input plugin: OMX_E_PLUGIN first");
    CHECK(omx_plugin_register(&dev_only.base) == OMX_OK, "register dev_only");
    CHECK(omx_dataset_embed(d, &dev_only, &o, &none, NULL) == OMX_E_NO_GPU && has(omx_last_error(), "needs a GPU"), "device GPU without a GPU");
    o.device = OMX_EMBED_DEVICE_AUTO;
    CHECK(omx_dataset_embed(d, &dev_only, &o, &none, NULL) == OMX_E_NO_GPU && has(omx_last_error(), "dev_only") &&
          has(omx_last_error(), "device frames only") && none == NULL && dev_calls == 0, "a device-only plugin without a GPU");
    omx_dataset_free(d);
    if (failed) { printf("%d of %d checks failed\n", failed, checks); return 1; }
    printf("ok %d checks\n", checks);
    return 0;
}

static int64_t index_rows(omx_index *idx) { return idx ? omx_index_rows(idx) : -1; }

int main(int argc, char **argv) {
    if (argc != 4 && !(argc == 5 && strcmp(argv[4], "cpu") == 0)) {
        fprintf(stderr, "usage: %s <dataset folder> <repo id> <out.parquet> [cpu]\n", argv[0]);
        return 2;
    }
    const char *root = argv[1], *repo = argv[2], *out_path = argv[3];
    CHECK(sizeof(omx_embed_options) == 72 && offsetof(omx_embed_options, fps) == 8 && offsetof(omx_embed_options, camera) == 16 &&
          offsetof(omx_embed_options, episodes) == 24 && offsetof(omx_embed_options, n_episodes) == 32 &&
          offsetof(omx_embed_options, per_task) == 40 && offsetof(omx_embed_options, batch) == 48 &&
          offsetof(omx_embed_options, device) == 56 && offsetof(omx_embed_options, dataset) == 64, "omx_embed_options layout");
    CHECK(sizeof(omx_embed_stats) == 56 && offsetof(omx_embed_stats, decode_s) == 24 && offsetof(omx_embed_stats, on_device) == 48,
          "omx_embed_stats layout");

    omx_dataset *d = NULL;
    CHECK(omx_dataset_open(root, &d) == OMX_OK, "open %s", root);
    if (d == NULL) { printf("cannot open the dataset\n"); return 1; }
    const omx_plugin *p = omx_plugin_find(OMX_PLUGIN_EMBEDDER, "meancolor");
    CHECK(p != NULL, "meancolor is found in the checkout (plugins/meancolor/build)");
    if (p == NULL) return 1;
    const omx_embedder *mc = (const omx_embedder *)p;
    CHECK(mc->info.dim == 48 && mc->info.normalized == 1 && (p->caps & OMX_CAP_HOST_INPUT), "meancolor's facts");
    if (argc == 5) return cpu_mode(d, mc, repo, out_path);

    /* a zeroed struct (with its size) embeds on the GPU, and AUTO hands a device-input-only plugin device frames */
    CHECK(omx_gpu_available() == 1, "a GPU");
    CHECK(omx_plugin_register(&dev_only.base) == OMX_OK, "register dev_only");
    int64_t ep0[1] = { 0 };
    omx_embed_options z;
    memset(&z, 0, sizeof z);
    z.size = sizeof z;
    z.episodes = ep0;
    z.n_episodes = 1;
    omx_index *zi = NULL;
    omx_embed_stats zs;
    CHECK(omx_dataset_embed(d, &dev_only, &z, &zi, &zs) == OMX_OK && zs.on_device == 1 && dev_seen_on_device == 1 && dev_calls >= 1,
          "a zeroed options struct: device frames to a device-input-only plugin");
    omx_index_free(zi);
    zi = NULL;
    CHECK(omx_dataset_embed(d, mc, &z, &zi, &zs) == OMX_OK && zs.on_device == 0 && zs.frames > 0, "a zeroed options struct: meancolor");
    omx_index_free(zi);
    zi = NULL;
    z.device = -1;                                 /* OMX_DEVICE_AUTO is the vector search's value, not embed's */
    CHECK(omx_dataset_embed(d, mc, &z, &zi, NULL) == OMX_E_ARG && has(omx_last_error(), "OMX_EMBED_DEVICE_AUTO"), "device -1 refused");
    z.device = 3;
    CHECK(omx_dataset_embed(d, mc, &z, &zi, NULL) == OMX_E_ARG && zi == NULL, "device 3 refused");

    /* the per-plugin call guard (F-239b): NULL for a thread-safe plugin, a token for another; checked arguments */
    void *tok = (void *)1;
    CHECK(omx_plugin_call_begin(p, &tok) == OMX_OK && tok == NULL && omx_plugin_call_end(tok) == OMX_OK, "meancolor is thread safe");
    CHECK(omx_plugin_call_begin(&dev_only.base, &tok) == OMX_OK && tok != NULL, "dev_only's guard");
    CHECK(omx_plugin_call_end(tok) == OMX_OK, "end it");
    CHECK(omx_plugin_call_begin(&dev_only.base, &tok) == OMX_OK && omx_plugin_call_end(tok) == OMX_OK, "again (released)");
    int junk = 0;
    CHECK(omx_plugin_call_end(&junk) == OMX_E_ARG && has(omx_last_error(), "token"), "a token begin never wrote");
    omx_embedder stray = dev_only;
    CHECK(omx_plugin_call_begin(&stray.base, &tok) == OMX_E_ARG && tok == NULL, "an unregistered descriptor");
    CHECK(omx_plugin_call_begin(NULL, &tok) == OMX_E_HANDLE && omx_plugin_call_begin(p, NULL) == OMX_E_ARG, "NULLs");

    /* a few episodes: the index records meancolor, the rows are meancolor's own over the same frames */
    int64_t eps[3] = { 0, 1, 2 };
    omx_embed_options o = options();
    o.episodes = eps;
    o.n_episodes = 3;
    o.dataset = repo;
    o.batch = 7;                                    /* several batches */
    omx_index *idx = NULL;
    omx_embed_stats st;
    CHECK(omx_dataset_embed(d, mc, &o, &idx, &st) == OMX_OK && idx != NULL, "embed three episodes");
    int64_t n = index_rows(idx);
    CHECK(n > 3 && st.frames == n && st.episodes == 3 && st.batches == (n + 6) / 7 && st.on_device == 0 && st.wall_s > 0,
          "stats: %lld frames %lld episodes %lld batches", (long long)st.frames, (long long)st.episodes, (long long)st.batches);
    omx_embedder_info info;
    CHECK(omx_index_embedder(idx, &info) == OMX_OK && strcmp(info.model_id, "omxcore/meancolor-grid4@1") == 0 && info.dim == 48 &&
          info.normalized == 1 && strcmp(info.plugin, "meancolor") == 0 && strcmp(info.plugin_version, "1.0.0") == 0,
          "the index records meancolor");
    CHECK(has(omx_index_embedder_json(idx), "\"plugin\": \"meancolor\""), "the embedder JSON names the plugin");

    omx_result *t = NULL;
    CHECK(omx_index_table(idx, &t) == OMX_OK && omx_result_rows(t) == n, "the moments table");
    if (t != NULL && n > 0) {
        int64_t *te = calloc((size_t)n, sizeof *te);
        double *tt = calloc((size_t)n, sizeof *tt);
        float *tv = calloc((size_t)(n * 48), sizeof *tv), *mine = calloc((size_t)(n * 48), sizeof *mine);
        CHECK(omx_result_int64(t, 2, te, n) == OMX_OK && omx_result_float64(t, 3, tt, n) == OMX_OK &&
              omx_result_vectors(t, 6, tv, n * 48) == OMX_OK, "read the moments");
        CHECK(te[0] == 0 && tt[0] == 0.0 && (n < 2 || tt[1] == 1.0), "moments at i / fps from each episode's start");
        int64_t hw[2];
        CHECK(omx_dataset_frame_size(d, omx_dataset_camera(d, 0), 0, hw) == OMX_OK, "frame size");
        int64_t bytes = n * 3 * hw[0] * hw[1];
        uint8_t *px = malloc((size_t)bytes);
        CHECK(omx_dataset_frames(d, omx_dataset_camera(d, 0), te, tt, n, px, bytes) == OMX_OK, "decode the same moments");
        omx_frames_view v = { .n = n, .channels = 3, .height = hw[0], .width = hw[1], .on_device = 0, .device_id = -1, .data = px };
        CHECK(mc->embed_frames(p->self, &v, mine) == OMX_OK, "meancolor directly");
        CHECK(memcmp(mine, tv, (size_t)(n * 48) * sizeof(float)) == 0, "the pipeline's rows are meancolor's, bit for bit");
        double len2 = 0;
        for (int j = 0; j < 48; j++) len2 += (double)tv[j] * tv[j];
        CHECK(fabs(len2 - 1) < 1e-5, "unit length");
        free(te); free(tt); free(tv); free(mine); free(px);
    }
    omx_result_free(t);

    /* more moments into the same index; batch 1 is one call a frame; per_task keeps the first episode of each task */
    int64_t more[1] = { 3 };
    o.episodes = more;
    o.n_episodes = 1;
    o.batch = 1;
    omx_index *same = idx;
    CHECK(omx_dataset_embed(d, mc, &o, &same, &st) == OMX_OK && same == idx && index_rows(idx) == n + st.frames &&
          st.batches == st.frames && omx_index_episodes(idx) == 4, "add an episode to the same index");
    int64_t before = index_rows(idx);
    omx_embed_options pt = options();
    pt.per_task = 1;
    pt.dataset = repo;
    omx_index *one = NULL;
    CHECK(omx_dataset_embed(d, mc, &pt, &one, &st) == OMX_OK && st.episodes == 1 && omx_index_episodes(one) == 1, "per_task 1");
    omx_index_free(one);

    /* refusals: nothing added, *into left alone */
    omx_index *none = NULL;
    o = options();
    CHECK(omx_dataset_embed(NULL, mc, &o, &none, NULL) == OMX_E_HANDLE && none == NULL, "NULL dataset");
    CHECK(omx_dataset_embed(d, NULL, &o, &none, NULL) == OMX_E_ARG, "NULL embedder");
    CHECK(omx_dataset_embed(d, mc, &o, NULL, NULL) == OMX_E_ARG, "NULL into");
    omx_embed_options small = options();
    small.size = 16;
    CHECK(omx_dataset_embed(d, mc, &small, &none, NULL) == OMX_E_ARG && has(omx_last_error(), "sizeof(omx_embed_options)"), "a short struct");
    o.fps = -1;
    CHECK(omx_dataset_embed(d, mc, &o, &none, NULL) == OMX_E_ARG && has(omx_last_error(), "fps"), "fps -1");
    o = options();
    o.batch = 1 << 20;
    CHECK(omx_dataset_embed(d, mc, &o, &none, NULL) == OMX_E_ARG && has(omx_last_error(), "batch"), "batch too large");
    o = options();
    int64_t missing[1] = { 999999 }, twice[2] = { 1, 1 };
    o.episodes = missing;
    o.n_episodes = 1;
    CHECK(omx_dataset_embed(d, mc, &o, &none, NULL) == OMX_E_ARG && has(omx_last_error(), "999999"), "an episode the dataset lacks");
    o.episodes = twice;
    o.n_episodes = 2;
    CHECK(omx_dataset_embed(d, mc, &o, &none, NULL) == OMX_E_ARG && has(omx_last_error(), "twice"), "an episode twice");
    o = options();
    o.camera = "observation.images.nope";
    CHECK(omx_dataset_embed(d, mc, &o, &none, NULL) == OMX_E_ARG && has(omx_last_error(), "nope"), "an unknown camera");
    o = options();
    o.device = OMX_EMBED_DEVICE_GPU;
    CHECK(omx_dataset_embed(d, mc, &o, &none, NULL) == OMX_E_PLUGIN && has(omx_last_error(), "meancolor") &&
          has(omx_last_error(), "host frames only"), "device frames for a host-input plugin");
    omx_embedder copy = *mc;                       /* the same table, never registered */
    o = options();
    CHECK(omx_dataset_embed(d, &copy, &o, &none, NULL) == OMX_E_PLUGIN && has(omx_last_error(), "not registered"), "an unregistered descriptor");
    CHECK(none == NULL && index_rows(idx) == before, "nothing was added by the refusals");

    /* the index's model */
    omx_embedder_info other = { .model_id = "someone/else@1", .dim = 48, .normalized = 1 };
    omx_index *theirs = NULL;
    CHECK(omx_index_create(&other, &theirs) == OMX_OK, "another model's index");
    o = options();
    CHECK(omx_dataset_embed(d, mc, &o, &theirs, NULL) == OMX_E_MISMATCH && index_rows(theirs) == 0, "another model: OMX_E_MISMATCH");
    omx_index_free(theirs);
    omx_embedder_info width = { .model_id = NULL, .dim = 4, .normalized = 0 };
    omx_index *narrow = NULL, *blank = NULL;
    CHECK(omx_index_create(&width, &narrow) == OMX_OK && omx_dataset_embed(d, mc, &o, &narrow, NULL) == OMX_E_MISMATCH, "another width");
    omx_index_free(narrow);
    omx_embedder_info w48 = { .model_id = NULL, .dim = 48, .normalized = 0 };
    o.episodes = more;
    o.n_episodes = 1;
    CHECK(omx_index_create(&w48, &blank) == OMX_OK && omx_dataset_embed(d, mc, &o, &blank, NULL) == OMX_OK &&
          omx_index_embedder(blank, &info) == OMX_OK && strcmp(info.plugin, "meancolor") == 0 && info.normalized == 1,
          "an empty index that records none takes the plugin's record");
    omx_index_free(blank);

    /* misbehaving plugins: OMX_E_PLUGIN naming the plugin and what is wrong; nothing kept */
    make_bad();
    const char *want[MODES] = { "wrote past", "NaN", "length^2", "boom" };
    for (int k = 0; k < MODES; k++) {
        CHECK(omx_plugin_register(&bad[k].base) == OMX_OK, "register %s", names[k]);
        omx_index *b = NULL;
        o = options();
        o.episodes = eps;
        o.n_episodes = 2;
        omx_status s = omx_dataset_embed(d, &bad[k], &o, &b, &st);
        CHECK(s == OMX_E_PLUGIN && b == NULL && st.frames == 0, "%s refused (status %d)", names[k], (int)s);
        CHECK(has(omx_last_error(), names[k]) && has(omx_last_error(), want[k]), "%s: the message names it and says `%s`", names[k], want[k]);
    }
    CHECK(has(omx_last_error(), "OMX_E_ARG"), "a failing call's status is named");

    /* the whole dataset, saved for Python and mx to compare */
    omx_index *all = NULL;
    o = options();
    o.dataset = repo;
    CHECK(omx_dataset_embed(d, mc, &o, &all, &st) == OMX_OK && st.episodes == omx_dataset_episodes(d) && index_rows(all) == st.frames,
          "the whole dataset");
    CHECK(omx_index_save(all, out_path) == OMX_OK, "save %s", out_path);
    printf("whole dataset: %lld moments, decode %.3f s, embed %.3f s, wall %.3f s\n", (long long)st.frames, st.decode_s, st.embed_s,
           st.wall_s);
    omx_index_free(all);
    omx_index_free(idx);
    omx_dataset_free(d);
    if (failed) { printf("%d of %d checks failed\n", failed, checks); return 1; }
    printf("ok %d checks\n", checks);
    return 0;
}
