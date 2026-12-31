/*
 * F-238: the plugin registry through the C interface alone (include/omxcore_robot.h, "plugins"). Run by
 * tests/test_robot_plugin_registry.py, which builds tests/c/plugin_fixture.c into its variants first:
 *
 *   test_robot_plugins layout            the descriptor layout (sizeof / offsetof), one JSON object, for the ctypes mirror
 *   test_robot_plugins path <dir>        OMXCORE_PLUGIN_PATH names <dir> (libfixture.so in it): found by the scan, from four
 *                                        threads at once, then the tables called
 *   test_robot_plugins load <dir>        no path: every variant loaded by omx_plugin_load, each refusal checked, the
 *                                        tables called, the built-ins and in-process registration, and two plugins
 *                                        exporting the same symbol each calling their own (libraries open RTLD_LOCAL)
 * Prints "ok ..." lines and PASS last; exits 1 on the first failed check.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "omxcore_robot.h"

static int checks = 0;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); \
    printf(" (last error: %s)\n", omx_last_error()); exit(1); } } while (0)

/* the layout the engine reads (mojo/omxcore/plugins.mojo's offsets), checked at compile time */
_Static_assert(sizeof(omx_plugin) == 56, "omx_plugin");
_Static_assert(offsetof(omx_plugin, abi) == 8 && offsetof(omx_plugin, kind) == 12 && offsetof(omx_plugin, name) == 16 &&
               offsetof(omx_plugin, version) == 24 && offsetof(omx_plugin, caps) == 32 && offsetof(omx_plugin, self) == 40 &&
               offsetof(omx_plugin, last_error) == 48, "omx_plugin fields");
_Static_assert(sizeof(omx_embedder) == 112 && offsetof(omx_embedder, info) == 56 && offsetof(omx_embedder, embed_frames) == 96 &&
               offsetof(omx_embedder, embed_text) == 104, "omx_embedder");
_Static_assert(sizeof(omx_reader) == 112 && offsetof(omx_reader, probe) == 56 && offsetof(omx_reader, open) == 64 &&
               offsetof(omx_reader, info) == 72 && offsetof(omx_reader, table) == 80 && offsetof(omx_reader, decode) == 88 &&
               offsetof(omx_reader, frame_size) == 96 && offsetof(omx_reader, close) == 104, "omx_reader");
_Static_assert(sizeof(omx_decoder) == 104 && offsetof(omx_decoder, codecs) == 56 && offsetof(omx_decoder, open) == 64 &&
               offsetof(omx_decoder, send) == 72 && offsetof(omx_decoder, receive) == 80 && offsetof(omx_decoder, flush) == 88 &&
               offsetof(omx_decoder, close) == 96, "omx_decoder");

static void layout(void) {
#define F(T, f) printf("\"%s.%s\": %zu, ", #T, #f, offsetof(T, f))
    printf("{");
    F(omx_plugin, size); F(omx_plugin, abi); F(omx_plugin, kind); F(omx_plugin, name); F(omx_plugin, version);
    F(omx_plugin, caps); F(omx_plugin, self); F(omx_plugin, last_error);
    F(omx_embedder, info); F(omx_embedder, embed_frames); F(omx_embedder, embed_text);
    F(omx_embedder_info, model_id); F(omx_embedder_info, dim); F(omx_embedder_info, normalized); F(omx_embedder_info, plugin);
    F(omx_embedder_info, plugin_version);
    F(omx_frames_view, n); F(omx_frames_view, channels); F(omx_frames_view, height); F(omx_frames_view, width);
    F(omx_frames_view, on_device); F(omx_frames_view, device_id); F(omx_frames_view, data);
    F(omx_reader, probe); F(omx_reader, open); F(omx_reader, info); F(omx_reader, table); F(omx_reader, decode);
    F(omx_reader, frame_size); F(omx_reader, close);
    F(omx_decoder, codecs); F(omx_decoder, open); F(omx_decoder, send); F(omx_decoder, receive); F(omx_decoder, flush);
    F(omx_decoder, close);
    F(omx_picture, width); F(omx_picture, height); F(omx_picture, on_device); F(omx_picture, device_id);
    F(omx_picture, plane); F(omx_picture, pitch); F(omx_picture, layout); F(omx_picture, pts);
    printf("\"sizeof.omx_plugin\": %zu, \"sizeof.omx_embedder\": %zu, \"sizeof.omx_reader\": %zu, \"sizeof.omx_decoder\": %zu, "
           "\"sizeof.omx_frames_view\": %zu, \"sizeof.omx_picture\": %zu, \"sizeof.omx_embedder_info\": %zu}\n", sizeof(omx_plugin),
           sizeof(omx_embedder), sizeof(omx_reader), sizeof(omx_decoder), sizeof(omx_frames_view), sizeof(omx_picture),
           sizeof(omx_embedder_info));
#undef F
}

static int has(const char *text, const char *part) { return text != NULL && strstr(text, part) != NULL; }

/* calls each table of the default fixture */
static void call_tables(void) {
    const omx_plugin *p = omx_plugin_find(OMX_PLUGIN_EMBEDDER, "fixture_embedder");
    CHECK(p != NULL && p->size == (int64_t)sizeof(omx_embedder), "embedder found");
    const omx_embedder *e = (const omx_embedder *)p;
    CHECK(e->info.dim == 4 && e->info.normalized == 1 && strcmp(e->info.model_id, "example/fixture-mean@1") == 0, "embedder info");
    uint8_t px[2 * 3 * 2 * 2];
    for (int i = 0; i < 24; i++) px[i] = (uint8_t)(i < 12 ? 10 : 200);
    omx_frames_view v = { .n = 2, .channels = 3, .height = 2, .width = 2, .on_device = 0, .device_id = -1, .data = px };
    float out[8];
    CHECK(e->embed_frames(p->self, &v, out) == OMX_OK, "embed_frames");
    double n0 = 0, n1 = 0;
    for (int j = 0; j < 4; j++) { n0 += out[j] * out[j]; n1 += out[4 + j] * out[4 + j]; }
    CHECK(n0 > 0.999 && n0 < 1.001 && n1 > 0.999 && n1 < 1.001 && out[0] != out[4], "unit rows, one a frame");
    const char *texts[2] = { "pick", "open the drawer" };
    CHECK(e->embed_text(p->self, texts, 2, out) == OMX_OK && out[0] < out[4], "embed_text");
    omx_frames_view bad = v;
    bad.channels = 4;
    CHECK(e->embed_frames(p->self, &bad, out) == OMX_E_ARG && has(p->last_error(p->self), "3 channels"), "the plugin's own error");
    printf("ok tables: embedder (frames, text, its error)\n");

    p = omx_plugin_find(OMX_PLUGIN_READER, "fixture_reader");
    CHECK(p != NULL && p->size == (int64_t)sizeof(omx_reader), "reader found");
    const omx_reader *r = (const omx_reader *)p;
    CHECK(r->probe(p->self, "/data/x.fixture") == 90 && r->probe(p->self, "/data/x.mp4") == 0, "probe");
    void *src = NULL;
    CHECK(r->open(p->self, "/data/x.fixture", NULL, &src) == OMX_OK && src != NULL, "open");
    const char *info = NULL;
    CHECK(r->info(p->self, src, &info) == OMX_OK && has(info, "\"source_format\": \"fixture\""), "info");
    struct ArrowArrayStream st;
    CHECK(r->table(p->self, src, "episodes", &st) == OMX_OK, "table");
    struct ArrowSchema sc;
    CHECK(st.get_schema(&st, &sc) == 0 && strcmp(sc.format, "+s") == 0 && sc.n_children == 1 &&
          strcmp(sc.children[0]->name, "episode_index") == 0, "schema");
    sc.release(&sc);
    struct ArrowArray a;
    CHECK(st.get_next(&st, &a) == 0 && a.release != NULL && a.length == 2 &&
          ((const int64_t *)a.children[0]->buffers[1])[1] == 1, "one batch");
    a.release(&a);
    CHECK(st.get_next(&st, &a) == 0 && a.release == NULL, "end of stream");
    st.release(&st);
    CHECK(r->table(p->self, src, "frames", &st) == OMX_E_ARG, "unknown table");
    r->close(p->self, src);
    printf("ok tables: reader (probe, open, info, an Arrow stream, close)\n");

    p = omx_plugin_find(OMX_PLUGIN_DECODER, "fixture_decoder");
    CHECK(p != NULL && p->size == (int64_t)sizeof(omx_decoder), "decoder found");
    const omx_decoder *d = (const omx_decoder *)p;
    CHECK(strcmp(d->codecs, "av01") == 0 && (p->caps & OMX_CAP_HOST_OUTPUT), "decoder facts");
    void *ses = NULL;
    CHECK(d->open(p->self, "av01", NULL, 0, 2, 2, -1, &ses) == OMX_OK, "open");
    omx_picture pic;
    CHECK(d->receive(p->self, ses, &pic) == OMX_DECODER_AGAIN, "no picture before a packet");
    uint8_t pkt[1] = { 77 };
    CHECK(d->send(p->self, ses, pkt, 1, 3003, 1) == OMX_OK, "send");
    CHECK(d->receive(p->self, ses, &pic) == OMX_OK && pic.width == 2 && pic.layout == OMX_YUV_I420 && pic.pts == 3003 &&
          pic.plane[0][3] == 77 && pic.plane[1][0] == 128, "a picture");
    CHECK(d->flush(p->self, ses) == OMX_OK && d->receive(p->self, ses, &pic) == OMX_DECODER_AGAIN, "flush");
    d->close(p->self, ses);
    CHECK(d->open(p->self, "avc1", NULL, 0, 2, 2, -1, &ses) == OMX_E_ARG && has(p->last_error(p->self), "av01 only"), "codec refused");
    printf("ok tables: decoder (open, send, receive, flush, close)\n");
}

static void *count_all(void *arg) {
    *(int64_t *)arg = omx_plugin_count(0);
    return NULL;
}

static char *path_in(const char *dir, const char *name) {
    static char buf[8][4096];
    static int k = 0;
    char *b = buf[k++ % 8];
    snprintf(b, 4096, "%s/%s", dir, name);
    return b;
}

static void refused(const char *dir, const char *lib, omx_status want, const char *part) {
    omx_status s = omx_plugin_load(path_in(dir, lib));
    CHECK(s == want && has(omx_last_error(), part), "%s: status %d (%s), want %d and \"%s\"", lib, s, omx_status_name(s), want, part);
    printf("ok refused %s: %s\n", lib, omx_last_error());
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "layout") == 0) {
        layout();
        return 0;
    }
    if (argc < 3) {
        fprintf(stderr, "usage: test_robot_plugins layout | path <dir> | load <dir>\n");
        return 2;
    }
    const char *mode = argv[1], *dir = argv[2];

    /* the built-ins are there before anything else */
    if (strcmp(mode, "path") == 0) {
        pthread_t t[4];
        int64_t n[4];
        for (int i = 0; i < 4; i++) pthread_create(&t[i], NULL, count_all, &n[i]);    /* the first use, from four threads */
        for (int i = 0; i < 4; i++) pthread_join(t[i], NULL);
        /* 2 built in + the fixture's 3 (+ any plugin a later ticket builds into the checkout's plugins/<name>/build/) */
        CHECK(n[0] >= 5 && n[1] == n[0] && n[2] == n[0] && n[3] == n[0], "one answer on every thread: %lld %lld %lld %lld",
              (long long)n[0], (long long)n[1], (long long)n[2], (long long)n[3]);
        const omx_plugin *p = omx_plugin_find(OMX_PLUGIN_DECODER, "fixture_decoder");
        CHECK(p != NULL, "found by OMXCORE_PLUGIN_PATH");
        const char *j = omx_plugin_info_json(p);
        CHECK(has(j, "\"source\": \"library\"") && has(j, "libfixture.so") && has(j, "\"codecs\": \"av01\"") &&
              has(j, "\"caps\": [\"host_output\"]"), "info: %s", j);
        const char *reg = omx_plugin_registry_json();
        CHECK(has(reg, dir) && has(reg, "\"search_path\": [\"") && !has(reg, "is a duplicate"), "search path listed: %s", reg);
        printf("ok found by OMXCORE_PLUGIN_PATH: %s\n", j);
        call_tables();
        CHECK(omx_plugin_load(path_in(dir, "libfixture.so")) == OMX_OK && omx_plugin_count(0) == n[0], "loading it again: once");
        printf("PASS %d checks\n", checks);
        return 0;
    }
    if (strcmp(mode, "load") != 0) return 2;

    /* the counts before loading anything: the built-ins (+ any plugin a later ticket builds into plugins/<name>/build/) */
    int64_t b0 = omx_plugin_count(0), be = omx_plugin_count(OMX_PLUGIN_EMBEDDER), br = omx_plugin_count(OMX_PLUGIN_READER),
            bd = omx_plugin_count(OMX_PLUGIN_DECODER);
    CHECK(b0 >= 3 && br >= 2 && bd >= 1 && be >= 0 && b0 == be + br + bd, "the built-ins, counted by kind");
    const omx_plugin *lr = omx_plugin_find(OMX_PLUGIN_READER, "lerobot");
    const omx_plugin *nv = omx_plugin_find(OMX_PLUGIN_DECODER, "nvdec");
    CHECK(lr != NULL && nv != NULL && lr == omx_plugin_at(0, 0) && omx_plugin_find(OMX_PLUGIN_READER, "mcap") == omx_plugin_at(0, 1) &&
          nv == omx_plugin_at(0, 2), "lerobot, mcap and nvdec, in order");
    CHECK(lr->size == (int64_t)sizeof(omx_plugin) && lr->abi == OMX_PLUGIN_ABI_VERSION && (lr->caps & OMX_CAP_VIDEO_REFS) &&
          (nv->caps & OMX_CAP_DEVICE_OUTPUT), "built-ins are header-only, with their caps");
    CHECK(has(omx_plugin_info_json(lr), "\"source\": \"builtin\"") && has(omx_plugin_info_json(nv), "\"table\": false"), "builtin info");
    printf("ok built in: %s\n", omx_plugin_info_json(nv));

    /* arguments */
    CHECK(omx_plugin_count(9) == OMX_E_ARG && omx_plugin_count(-1) == OMX_E_ARG, "count of another kind");
    CHECK(omx_plugin_at(0, b0) == NULL && has(omx_last_error(), "is past the"), "at past the end");
    CHECK(omx_plugin_at(0, -1) == NULL && omx_plugin_at(7, 0) == NULL, "at: a negative index, another kind");
    CHECK(omx_plugin_find(0, "lerobot") == NULL && has(omx_last_error(), "kind 0"), "find needs a kind");
    CHECK(omx_plugin_find(OMX_PLUGIN_READER, NULL) == NULL, "find NULL");
    CHECK(omx_plugin_find(OMX_PLUGIN_DECODER, "no_such_decoder") == NULL && has(omx_last_error(), "no decoder plugin `no_such_decoder`") &&
          has(omx_last_error(), "decoders: nvdec") && has(omx_last_error_hint(), "OMXCORE_PLUGIN_PATH"), "not found says what is there");
    printf("ok not found: %s (hint: %s)\n", omx_last_error(), omx_last_error_hint());
    CHECK(omx_plugin_info_json(NULL) == NULL && has(omx_last_error(), "NULL"), "info NULL");
    omx_plugin stray = *lr;
    CHECK(omx_plugin_info_json(&stray) == NULL && has(omx_last_error(), "no registered plugin"), "info of an unregistered address");
    CHECK(omx_plugin_register(NULL) == OMX_E_ARG && omx_plugin_load(NULL) == OMX_E_ARG, "NULL descriptor, NULL path");

    /* the default fixture: three plugins */
    CHECK(omx_plugin_load(path_in(dir, "libfixture.so")) == OMX_OK, "load the fixture");
    CHECK(omx_plugin_count(0) == b0 + 3 && omx_plugin_count(OMX_PLUGIN_EMBEDDER) == be + 1 &&
          omx_plugin_count(OMX_PLUGIN_READER) == br + 1 && omx_plugin_count(OMX_PLUGIN_DECODER) == bd + 1, "one of each kind added");
    CHECK(omx_plugin_at(OMX_PLUGIN_READER, br) == omx_plugin_find(OMX_PLUGIN_READER, "fixture_reader"), "at by kind");
    const char *ej = omx_plugin_info_json(omx_plugin_find(OMX_PLUGIN_EMBEDDER, "fixture_embedder"));
    CHECK(has(ej, "\"kind\": \"embedder\"") && has(ej, "\"version\": \"1.2.3\"") && has(ej, "\"abi\": 1") && has(ej, "\"size\": 112") &&
          has(ej, "\"caps\": [\"thread_safe\", \"text\", \"host_input\"]") && has(ej, "\"model_id\": \"example/fixture-mean@1\"") &&
          has(ej, "\"dim\": 4") && has(ej, "\"normalized\": true") && has(ej, "\"table\": true"), "embedder facts: %s", ej);
    printf("ok facts: %s\n", ej);
    call_tables();
    CHECK(omx_plugin_load(path_in(dir, "libfixture.so")) == OMX_OK && omx_plugin_count(0) == b0 + 3, "the same library again: read once");

    /* every refusal (nothing of a refused library is registered) */
    refused(dir, "missing.so", OMX_E_IO, "does not exist");
    refused(dir, "libgarbage.so", OMX_E_PLUGIN, "could not be loaded");
    refused(dir, "libnoentry.so", OMX_E_PLUGIN, "exports no `omx_plugin_entry`");
    refused(dir, "libabi2.so", OMX_E_PLUGIN, "built for plugin ABI 2; this engine speaks plugin ABI 1");
    CHECK(has(omx_last_error_hint(), "rebuild"), "ABI hint");
    refused(dir, "libsmall.so", OMX_E_PLUGIN, "size 40 is smaller than the omx_plugin header (56 bytes)");
    refused(dir, "libnullfn.so", OMX_E_PLUGIN, "its `send` function is NULL");
    refused(dir, "libheaderonly.so", OMX_E_PLUGIN, "smaller than the reader's descriptor (omx_reader, 112 bytes");
    refused(dir, "libbadname.so", OMX_E_PLUGIN, "its name `Bad-Name` is not 1 .. 64 characters");
    refused(dir, "libnone.so", OMX_E_PLUGIN, "returned no plugin for host plugin ABI 1");
    refused(dir, "libdup.so", OMX_E_PLUGIN, "is a duplicate");
    CHECK(has(omx_last_error(), "already registered from `") && has(omx_last_error(), "libfixture.so"), "the duplicate names the first");
    CHECK(omx_plugin_count(0) == b0 + 3, "nothing of a refused library registered");

    /* a library that calls the registry while it loads is refused inside, not deadlocked */
    CHECK(omx_plugin_load(path_in(dir, "libreenter.so")) == OMX_OK, "the re-entering library loads");
    CHECK(omx_plugin_find(OMX_PLUGIN_EMBEDDER, "reentry_refused") != NULL, "its call back into the registry was refused");
    printf("ok a call back into the registry during a load is refused\n");

    /* plugins open RTLD_LOCAL: libhelper1 and libhelper2 both export fixture_helper(), and each one's call reaches its own */
    CHECK(omx_plugin_load(path_in(dir, "libhelper1.so")) == OMX_OK && omx_plugin_load(path_in(dir, "libhelper2.so")) == OMX_OK,
          "two libraries exporting the same symbol load");
    const omx_plugin *h1 = omx_plugin_find(OMX_PLUGIN_EMBEDDER, "helper_1"), *h2 = omx_plugin_find(OMX_PLUGIN_EMBEDDER, "helper_2");
    CHECK(h1 != NULL && h2 != NULL && strcmp(h1->version, "own-helper") == 0 && strcmp(h2->version, "own-helper") == 0,
          "each called its own fixture_helper: %s / %s", h1 ? h1->version : "-", h2 ? h2->version : "-");
    /* the control: a library this program opens RTLD_GLOBAL does bind the next one's call (so the probe can see it) */
    void *g = dlopen(path_in(dir, "libhelper3.so"), RTLD_NOW | RTLD_GLOBAL);
    CHECK(g != NULL, "dlopen libhelper3 RTLD_GLOBAL: %s", dlerror());
    CHECK(omx_plugin_load(path_in(dir, "libhelper4.so")) == OMX_OK, "libhelper4 loads");
    const omx_plugin *h4 = omx_plugin_find(OMX_PLUGIN_EMBEDDER, "helper_4");
    CHECK(h4 != NULL && strcmp(h4->version, "interposed-helper-3") == 0, "a global library interposes (control): %s",
          h4 ? h4->version : "-");
    printf("ok libraries open RTLD_LOCAL: %s, %s (control with a global library: %s)\n", h1->version, h2->version, h4->version);

    /* in-process registration */
    static omx_embedder mine;
    mine = *(const omx_embedder *)omx_plugin_find(OMX_PLUGIN_EMBEDDER, "fixture_embedder");
    mine.base.name = "linked_in";
    CHECK(omx_plugin_register(&mine.base) == OMX_OK, "register");
    CHECK(has(omx_plugin_info_json(&mine.base), "\"source\": \"registered\"") && has(omx_plugin_info_json(&mine.base), "\"path\": null"),
          "registered info");
    CHECK(omx_plugin_register(&mine.base) == OMX_E_PLUGIN && has(omx_last_error(), "duplicate"), "registered twice");
    static omx_plugin head;
    head = (omx_plugin){ .size = sizeof(omx_plugin), .abi = OMX_PLUGIN_ABI_VERSION, .kind = OMX_PLUGIN_READER, .name = "python_side",
                         .version = "0.0.1", .caps = OMX_CAP_OWN_FRAMES };
    CHECK(omx_plugin_register(&head) == OMX_OK && has(omx_plugin_info_json(&head), "\"table\": false"), "a header-only registration");
    static omx_embedder no_text;
    no_text = mine;
    no_text.base.name = "no_text";
    no_text.embed_text = NULL;
    CHECK(omx_plugin_register(&no_text.base) == OMX_E_PLUGIN && has(omx_last_error(), "`embed_text` function is NULL (it declares OMX_CAP_TEXT)"),
          "TEXT without embed_text");
    no_text.base.caps = 0;
    CHECK(omx_plugin_register(&no_text.base) == OMX_OK, "a frames-only embedder");
    static omx_embedder wide;
    wide = mine;
    wide.base.name = "wide";
    wide.info.dim = 0;
    CHECK(omx_plugin_register(&wide.base) == OMX_E_PLUGIN && has(omx_last_error(), "info.dim must be 1 .. 65536, not 0"), "dim 0");
    static omx_plugin kind7;
    kind7 = head;
    kind7.kind = 7;
    kind7.name = "kind7";
    CHECK(omx_plugin_register(&kind7) == OMX_E_PLUGIN && has(omx_last_error(), "kind 7 is not"), "an unknown kind");
    static omx_plugin noversion;
    noversion = head;
    noversion.name = "noversion";
    noversion.version = NULL;
    CHECK(omx_plugin_register(&noversion) == OMX_E_PLUGIN && has(omx_last_error(), "`version` is NULL"), "no version");
    static omx_decoder nocaps;
    nocaps = *(const omx_decoder *)omx_plugin_find(OMX_PLUGIN_DECODER, "fixture_decoder");
    nocaps.base.name = "nocaps";
    nocaps.base.caps = 0;
    CHECK(omx_plugin_register(&nocaps.base) == OMX_E_PLUGIN && has(omx_last_error(), "OMX_CAP_HOST_OUTPUT"), "a decoder with no output cap");
    printf("ok in-process registration and its refusals\n");

    /* the listing: every plugin, and every refusal with its reason */
    const char *reg = omx_plugin_registry_json();
    CHECK(has(reg, "\"abi\": 1") && has(reg, "\"name\": \"linked_in\"") && has(reg, "\"name\": \"python_side\"") &&
          has(reg, "libdup.so") && has(reg, "is a duplicate") && has(reg, "libabi2.so") && has(reg, "\"name\": \"wide\"") &&
          has(reg, "\"kind\": \"embedder\", \"name\": \"no_text\", \"reason\""), "registry: %s", reg);
    CHECK(omx_plugin_registry_json() == reg, "the same text until the registry changes");
    printf("ok registry json (%zu bytes)\n", strlen(reg));
    printf("PASS %d checks\n", checks);
    return 0;
}
