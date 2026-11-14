/*
 * F-240: decoder plugins that break the contract, one a way (tests/test_robot_decoders.py). Each takes "av01" and answers with
 * pictures of the size `open` was given (the file's), except where its name says otherwise:
 *   bad_big        a picture twice the stream's size            -> refused (larger than the stream's pictures)
 *   bad_resize     the right size, then half of it               -> refused (the size changes inside the file)
 *   bad_null       a NULL chroma plane                           -> refused
 *   bad_pitch      a luma pitch narrower than the picture        -> refused
 *   bad_layout     layout 7                                      -> refused
 *   bad_device     on_device = 1                                 -> refused (device pictures are not read from a plugin)
 *   bad_again      OMX_DECODER_AGAIN for ever                    -> frames missing: an error, no hang
 *   bad_flood      a picture on every receive, never AGAIN       -> refused after a few more pictures than packets
 *   bad_status     send returns 5                                -> refused (not a status of the contract)
 *   bad_fail       send fails with OMX_E_FORMAT and a message    -> that code and message (OMX_MISBEHAVE_STATUS=<code> sets
 *                                                                   another: the engine's own BUDGET / MISMATCH -> OMX_E_PLUGIN)
 *   bad_open       open fails with OMX_E_UNSUPPORTED             -> that code and message
 *   garbage        right geometry, pseudo-random bytes, each pts -> frames come back (garbage in, garbage out), no crash
 *   bad_vpitch     I420 pitches (w, w, w / 2): U's wider than V's,  -> refused before a byte is read (the converters read U and V
 *                  V's plane the last bytes before an unreadable page   with one pitch: V read with U's ran into the page, F-240 review)
 * Built by the test: cc -shared -fPIC -I include tests/c/decoder_misbehave.c -o <dir>/libmisbehave.so
 */
#define _DEFAULT_SOURCE                 /* MAP_ANONYMOUS */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "omxcore_robot.h"

enum { BIG, RESIZE, NUL, PITCH, LAYOUT, DEVICE, AGAIN, FLOOD, STATUS, FAIL, OPEN, GARBAGE, VPITCH, N };
static const char *NAMES[N] = { "bad_big", "bad_resize", "bad_null", "bad_pitch", "bad_layout", "bad_device", "bad_again",
                                "bad_flood", "bad_status", "bad_fail", "bad_open", "garbage", "bad_vpitch" };
static int KINDS[N] = { BIG, RESIZE, NUL, PITCH, LAYOUT, DEVICE, AGAIN, FLOOD, STATUS, FAIL, OPEN, GARBAGE, VPITCH };

typedef struct {
    int kind;
    int64_t w, h;
    uint8_t *buf;                   /* Y, U, V of the largest picture it gives */
    uint8_t *guard;                 /* bad_vpitch: a mapping whose last page is unreadable, V's plane just before it */
    size_t guard_len;
    uint8_t *v_end;                 /* bad_vpitch: V's plane */
    int64_t pending[64];            /* pts of packets not yet answered */
    int np;
    int given;
    uint32_t seed;
} ses;

static const char *last_error(void *self) {
    int k = *(int *)self;
    return k == FAIL ? "the misbehaving decoder failed on purpose" : k == OPEN ? "this decoder opens nothing" : "misbehave";
}

static omx_status m_open(void *self, const char *codec, const uint8_t *config, int64_t config_len, int64_t width, int64_t height,
                         int64_t device_id, void **out) {
    (void)codec; (void)config; (void)config_len; (void)device_id;
    int k = *(int *)self;
    if (k == OPEN) return OMX_E_UNSUPPORTED;
    ses *s = calloc(1, sizeof *s);
    s->kind = k;
    s->w = width;
    s->h = height;
    s->buf = calloc(1, (size_t)(4 * width * height * 2));
    s->seed = 12345;
    if (k == VPITCH) {
        size_t pg = (size_t)sysconf(_SC_PAGESIZE), vbytes = (size_t)((width / 2) * (height / 2));
        size_t len = (vbytes + pg - 1) / pg * pg;
        s->guard_len = len + pg;
        s->guard = mmap(NULL, s->guard_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (s->guard == MAP_FAILED) { free(s->buf); free(s); return OMX_E_FAILED; }
        mprotect(s->guard + len, pg, PROT_NONE);
        s->v_end = s->guard + len - vbytes;
        memset(s->v_end, 128, vbytes);
    }
    *out = s;
    return OMX_OK;
}

static omx_status m_send(void *self, void *session, const uint8_t *packet, int64_t len, int64_t pts, int32_t keyframe) {
    (void)self; (void)packet; (void)len; (void)keyframe;
    ses *s = session;
    if (s->kind == STATUS) return 5;
    if (s->kind == FAIL) {                      /* OMX_MISBEHAVE_STATUS: another failing code (the engine's own ones) */
        const char *st = getenv("OMX_MISBEHAVE_STATUS");
        return st && *st ? (omx_status)atoi(st) : OMX_E_FORMAT;
    }
    if (s->np < 64) s->pending[s->np++] = pts;
    return OMX_OK;
}

static omx_status m_receive(void *self, void *session, omx_picture *out) {
    (void)self;
    ses *s = session;
    if (s->kind == AGAIN) return OMX_DECODER_AGAIN;
    if (s->np == 0 && s->kind != FLOOD) return OMX_DECODER_AGAIN;
    int64_t pts = s->np > 0 ? s->pending[0] : 0;
    if (s->np > 0) { memmove(s->pending, s->pending + 1, (size_t)(s->np - 1) * sizeof(int64_t)); s->np--; }
    int64_t w = s->w, h = s->h;
    if (s->kind == BIG) { w *= 2; h *= 2; }
    if (s->kind == RESIZE && s->given > 0) { w /= 2; h /= 2; }
    if (s->kind == GARBAGE)
        for (int64_t i = 0; i < w * h * 3 / 2; i++) { s->seed = s->seed * 1103515245u + 12345u; s->buf[i] = (uint8_t)(s->seed >> 16); }
    s->given++;
    memset(out, 0, sizeof *out);
    out->width = w;
    out->height = h;
    out->device_id = -1;
    out->plane[0] = s->buf;
    out->plane[1] = s->buf + w * h;
    out->plane[2] = s->buf + w * h + (w / 2) * (h / 2);
    out->pitch[0] = w;
    out->pitch[1] = out->pitch[2] = w / 2;
    out->layout = OMX_YUV_I420;
    out->pts = pts;
    if (s->kind == NUL) out->plane[1] = NULL;
    if (s->kind == PITCH) out->pitch[0] = 10;
    if (s->kind == LAYOUT) out->layout = 7;
    if (s->kind == DEVICE) out->on_device = 1;
    if (s->kind == VPITCH) { out->pitch[1] = w; out->plane[2] = s->v_end; }   /* U: w bytes a row (it fits in buf), V: w / 2 */
    return OMX_OK;
}

static omx_status m_flush(void *self, void *session) { (void)self; (void)session; return OMX_OK; }

static void m_close(void *self, void *session) {
    (void)self;
    ses *s = session;
    if (!s) return;
    free(s->buf);
    if (s->guard) munmap(s->guard, s->guard_len);
    free(s);
}

static omx_decoder D[N];
static const omx_plugin *E[N];

const omx_plugin *const *omx_plugin_entry(int32_t host_abi, int64_t *count) {
    (void)host_abi;
    for (int i = 0; i < N; i++) {
        D[i] = (omx_decoder){ .base = { .size = sizeof(omx_decoder), .abi = OMX_PLUGIN_ABI_VERSION, .kind = OMX_PLUGIN_DECODER,
                                        .name = NAMES[i], .version = "0", .caps = OMX_CAP_HOST_OUTPUT, .self = &KINDS[i],
                                        .last_error = last_error },
                              .codecs = "av01", .open = m_open, .send = m_send, .receive = m_receive, .flush = m_flush,
                              .close = m_close };
        E[i] = &D[i].base;
    }
    *count = N;
    return E;
}
