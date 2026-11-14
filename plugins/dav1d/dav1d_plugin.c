/*
 * plugins/dav1d: an omxcore decoder plugin over libdav1d (AV1 on the CPU), F-240. docs/design/robot-api.md 4.4.
 *
 * Codec-level, as the contract says: packets in, 8-bit I420 pictures out (host memory). The engine keeps the MP4 file, the
 * seek plan, batching, budgets and the YUV -> RGB conversion, so this file only drives dav1d's send / get-picture loop.
 *
 * libdav1d is the system's (or an environment's): opened with dlopen(RTLD_LOCAL) by the soname of the header this file was
 * built with (libdav1d.so.<API major>), never linked, so another libdav1d in the process (PyAV / FFmpeg's) cannot capture its
 * symbols, and a machine without it still lists the plugin (opening a session says what is missing). Build: build.sh.
 */
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <dav1d/dav1d.h>
#include "omxcore_robot.h"

#define STR_(x) #x
#define STR(x) STR_(x)
#define SONAME "libdav1d.so." STR(DAV1D_API_VERSION_MAJOR)
#define QUEUE 64                       /* pictures taken out while a packet waits to be accepted (dav1d's delay is far smaller) */

static struct {
    void (*default_settings)(Dav1dSettings *);
    int (*open)(Dav1dContext **, const Dav1dSettings *);
    int (*send_data)(Dav1dContext *, Dav1dData *);
    int (*get_picture)(Dav1dContext *, Dav1dPicture *);
    void (*close)(Dav1dContext **);
    void (*flush)(Dav1dContext *);
    uint8_t *(*data_create)(Dav1dData *, size_t);
    void (*data_unref)(Dav1dData *);
    void (*picture_unref)(Dav1dPicture *);
    unsigned (*version_api)(void);
    const char *(*version)(void);
} A;
static pthread_once_t loaded = PTHREAD_ONCE_INIT;
static char load_error[512];
static __thread char message[512];

static omx_status fail(omx_status code, const char *fmt, const char *arg, int n) {
    snprintf(message, sizeof message, fmt, arg, n);
    return code;
}

static void load(void) {
    const char *lib = getenv("OMX_DAV1D_LIB");
    void *h = dlopen(lib && *lib ? lib : SONAME, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        snprintf(load_error, sizeof load_error, "libdav1d could not be loaded (%s): %s", lib && *lib ? lib : SONAME, dlerror());
        return;
    }
#define SYM(f, name) if (!(*(void **)&A.f = dlsym(h, name))) { snprintf(load_error, sizeof load_error, "libdav1d has no %s", name); return; }
    SYM(default_settings, "dav1d_default_settings") SYM(open, "dav1d_open") SYM(send_data, "dav1d_send_data")
    SYM(get_picture, "dav1d_get_picture") SYM(close, "dav1d_close") SYM(flush, "dav1d_flush")
    SYM(data_create, "dav1d_data_create") SYM(data_unref, "dav1d_data_unref") SYM(picture_unref, "dav1d_picture_unref")
    SYM(version_api, "dav1d_version_api") SYM(version, "dav1d_version")
#undef SYM
    if (DAV1D_API_MAJOR(A.version_api()) != DAV1D_API_VERSION_MAJOR) {
        snprintf(load_error, sizeof load_error, "libdav1d %s has API %u, this plugin was built for API %d", A.version(),
                 DAV1D_API_MAJOR(A.version_api()), DAV1D_API_VERSION_MAJOR);
        return;
    }
    load_error[0] = 0;
}

typedef struct {
    Dav1dContext *c;
    Dav1dPicture cur;                  /* the picture handed out last (valid until the next receive or flush) */
    int have_cur;
    Dav1dPicture q[QUEUE];             /* pictures dav1d gave while a packet waited */
    int qn, qh;
    int eos;                           /* flush was called: receive drains, the next send starts a new run */
    int retried;                       /* receive retried once after EAGAIN in eos (dav1d drains on its second call) */
    uint8_t *config;                   /* av1C's configOBUs, sent before the first packet of every run */
    int64_t config_len;
} session;

static const char *last_error(void *self) { (void)self; return message; }

/* dav1d's threads a session: OMX_DAV1D_THREADS (1 .. 256; 0 = every core), else min(cores, 8). A dataset keeps up to 16
 * decoders open and this plugin is thread-safe (no lock), so "every core a session" would put cores x 16 threads on the
 * machine; 8 keeps one session near its best (dav1d's frame threads stop paying off past a few) while sessions share cores. */
#define DEFAULT_THREADS 8
static int threads(void) {
    const char *th = getenv("OMX_DAV1D_THREADS");
    if (th && *th) {
        char *end = NULL;
        long n = strtol(th, &end, 10);
        if (end && *end == 0 && n >= 0 && n <= 256) return (int)n;
    }
    long cores = sysconf(_SC_NPROCESSORS_ONLN);
    return cores < 1 ? 1 : cores < DEFAULT_THREADS ? (int)cores : DEFAULT_THREADS;
}

static omx_status dav1d_err(int rc, const char *what) {
    snprintf(message, sizeof message, "dav1d: %s failed: %s", what, strerror(rc < 0 ? -rc : rc));
    return rc == DAV1D_ERR(ENOMEM) ? OMX_E_FAILED : OMX_E_FORMAT;     /* anything else is the stream's fault */
}

static omx_status s_open(void *self, const char *codec, const uint8_t *config, int64_t config_len, int64_t width, int64_t height,
                         int64_t device_id, void **out) {
    (void)self; (void)width; (void)height; (void)device_id;
    if (!out) return fail(OMX_E_ARG, "dav1d: session is NULL%s", "", 0);
    *out = NULL;
    if (!codec || strcmp(codec, "av01") != 0) return fail(OMX_E_UNSUPPORTED, "dav1d decodes AV1 (av01), not `%s`", codec ? codec : "", 0);
    if (config_len < 0 || config_len > (1 << 20) || (config_len > 0 && !config)) return fail(OMX_E_ARG, "dav1d: bad config (%s%d bytes)", "", (int)config_len);
    pthread_once(&loaded, load);
    if (load_error[0] || !A.open) return fail(OMX_E_UNSUPPORTED, "%s", load_error[0] ? load_error : "libdav1d was not loaded", 0);
    session *s = calloc(1, sizeof *s);
    if (!s) return fail(OMX_E_FAILED, "dav1d: out of memory%s", "", 0);
    if (config_len > 0) {
        s->config = malloc((size_t)config_len);
        if (!s->config) { free(s); return fail(OMX_E_FAILED, "dav1d: out of memory%s", "", 0); }
        memcpy(s->config, config, (size_t)config_len);
        s->config_len = config_len;
    }
    Dav1dSettings st;
    A.default_settings(&st);
    st.n_threads = threads();
    st.logger.callback = NULL;                    /* dav1d's messages ("Unknown OBU type 12") went to stderr: nothing is printed;
                                                     a corrupt stream is the failing call's status and message */
    st.all_layers = 0;                            /* one picture a temporal unit (the highest spatial layer) */
    int rc = A.open(&s->c, &st);
    if (rc < 0) { free(s->config); free(s); return dav1d_err(rc, "dav1d_open"); }
    *out = s;
    return OMX_OK;
}

static void release_cur(session *s) {
    if (s->have_cur) { A.picture_unref(&s->cur); s->have_cur = 0; }
}

/* Feed one buffer (copied: dav1d keeps references to its input across calls); pictures it returns meanwhile go to the queue. */
static omx_status feed(session *s, const uint8_t *bytes, int64_t len, int64_t pts) {
    Dav1dData d;
    memset(&d, 0, sizeof d);
    uint8_t *buf = A.data_create(&d, (size_t)len);
    if (!buf) return fail(OMX_E_FAILED, "dav1d: out of memory for a %s%d-byte packet", "", (int)len);
    memcpy(buf, bytes, (size_t)len);
    d.m.timestamp = pts;
    for (int tries = 0; d.sz > 0; tries++) {
        int rc = A.send_data(s->c, &d);
        if (rc == 0) break;
        if (rc != DAV1D_ERR(EAGAIN)) { A.data_unref(&d); return dav1d_err(rc, "dav1d_send_data"); }
        if (s->qn >= QUEUE || tries > 100000) { A.data_unref(&d); return fail(OMX_E_FAILED, "dav1d: the decoder holds too many pictures%s", "", 0); }
        int g = A.get_picture(s->c, &s->q[(s->qh + s->qn) % QUEUE]);
        if (g == 0) s->qn++;
        else if (g != DAV1D_ERR(EAGAIN)) { A.data_unref(&d); return dav1d_err(g, "dav1d_get_picture"); }
    }
    if (d.sz > 0) A.data_unref(&d);
    return OMX_OK;
}

static omx_status s_send(void *self, void *ses, const uint8_t *packet, int64_t len, int64_t pts, int32_t keyframe) {
    (void)self; (void)keyframe;
    session *s = ses;
    if (!s) return fail(OMX_E_ARG, "dav1d: NULL session%s", "", 0);
    if (len < 1 || !packet) return fail(OMX_E_ARG, "dav1d: an empty packet%s", "", 0);
    if (s->eos) {                                 /* a new run: drop dav1d's state; it starts again at a sequence header */
        A.flush(s->c);
        s->eos = 0;
        s->retried = 0;
    }
    if (s->config_len > 0 && keyframe) {
        omx_status rc = feed(s, s->config, s->config_len, pts);
        if (rc != OMX_OK) return rc;
    }
    return feed(s, packet, len, pts);
}

static omx_status s_receive(void *self, void *ses, omx_picture *out) {
    (void)self;
    session *s = ses;
    if (!s || !out) return fail(OMX_E_ARG, "dav1d: NULL session or picture%s", "", 0);
    release_cur(s);
    if (s->qn > 0) {
        s->cur = s->q[s->qh];
        s->qh = (s->qh + 1) % QUEUE;
        s->qn--;
    } else {
        int rc = A.get_picture(s->c, &s->cur);
        if (rc == DAV1D_ERR(EAGAIN) && s->eos && !s->retried) {   /* the first call after the last send does not drain */
            s->retried = 1;
            rc = A.get_picture(s->c, &s->cur);
        }
        if (rc == DAV1D_ERR(EAGAIN)) return OMX_DECODER_AGAIN;
        if (rc < 0) return dav1d_err(rc, "dav1d_get_picture");
    }
    s->have_cur = 1;
    const Dav1dPicture *p = &s->cur;
    if (p->p.bpc != 8 || p->p.layout != DAV1D_PIXEL_LAYOUT_I420) {
        int bpc = p->p.bpc;
        release_cur(s);
        return fail(OMX_E_UNSUPPORTED, "dav1d: only 8-bit 4:2:0 video is supported (%s%d-bit)", "", bpc);
    }
    memset(out, 0, sizeof *out);
    out->width = p->p.w;
    out->height = p->p.h;
    out->device_id = -1;
    out->plane[0] = p->data[0];
    out->plane[1] = p->data[1];
    out->plane[2] = p->data[2];
    out->pitch[0] = p->stride[0];
    out->pitch[1] = out->pitch[2] = p->stride[1];
    out->layout = OMX_YUV_I420;
    out->pts = p->m.timestamp;
    return OMX_OK;
}

static omx_status s_flush(void *self, void *ses) {
    (void)self;
    session *s = ses;
    if (!s) return fail(OMX_E_ARG, "dav1d: NULL session%s", "", 0);
    release_cur(s);
    s->eos = 1;
    s->retried = 0;
    return OMX_OK;
}

static void s_close(void *self, void *ses) {
    (void)self;
    session *s = ses;
    if (!s) return;
    release_cur(s);
    while (s->qn > 0) { A.picture_unref(&s->q[s->qh]); s->qh = (s->qh + 1) % QUEUE; s->qn--; }
    A.close(&s->c);
    free(s->config);
    free(s);
}

static const omx_decoder DAV1D = {
    .base = { .size = sizeof(omx_decoder), .abi = OMX_PLUGIN_ABI_VERSION, .kind = OMX_PLUGIN_DECODER, .name = "dav1d",
              .version = "1.0 (libdav1d API " STR(DAV1D_API_VERSION_MAJOR) ", CPU)", .caps = OMX_CAP_HOST_OUTPUT | OMX_CAP_THREAD_SAFE,
              .self = NULL, .last_error = last_error },
    .codecs = "av01",
    .open = s_open, .send = s_send, .receive = s_receive, .flush = s_flush, .close = s_close,
};
static const omx_plugin *const ENTRIES[] = { &DAV1D.base };

__attribute__((visibility("default"))) const omx_plugin *const *omx_plugin_entry(int32_t host_abi, int64_t *count) {
    if (!count) return NULL;
    *count = host_abi == OMX_PLUGIN_ABI_VERSION ? 1 : 0;
    return host_abi == OMX_PLUGIN_ABI_VERSION ? ENTRIES : NULL;
}
