/*
 * plugins/videotoolbox: an omxcore decoder plugin over Apple's VideoToolbox (H.264, HEVC and AV1 on the Mac's media engine), F-253.
 *
 * Codec-level, as the contract says (include/omxcore_robot.h, omx_decoder): packets in, 8-bit NV12 pictures out in host memory. The
 * engine keeps the MP4 file, the seek plan, batching, budgets and the YUV -> RGB conversion, so this file only drives a
 * VTDecompressionSession. MP4 samples and the avcC / hvcC / av1C boxes go to VideoToolbox as they are.
 *
 * Asynchronous: send hands a packet over and returns; pictures come back on VideoToolbox's thread, in decode order, and wait in a queue
 * for receive. At most IN_FLIGHT packets are out and QUEUE pictures due, so a long run cannot pile up pictures; flush waits for all of them. The engine
 * matches pictures to frames by pts alone, so no reordering is done here.
 *
 * Opening a VTDecompressionSession takes about 3 ms, as long as decoding 40 small pictures, so up to IDLE closed sessions are kept and one of
 * them is taken over by the next stream it accepts (F-279).
 */
#include <CoreMedia/CoreMedia.h>
#include <CoreVideo/CoreVideo.h>
#include <VideoToolbox/VideoToolbox.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "omxcore_robot.h"

#define IN_FLIGHT 16                       /* packets out at once */
#define QUEUE (2 * IN_FLIGHT)              /* pictures waiting plus packets out: bounds a session's memory. A caller that receives
                                            * after every send leaves at most IN_FLIGHT, and one more send waits for the packets only */

#define IDLE 8                             /* closed sessions kept for the next open */

static __thread char message[512];

typedef struct { CVPixelBufferRef pic; int64_t pts; } shown;

typedef struct {
    VTDecompressionSessionRef vt;
    CMVideoFormatDescriptionRef format;
    CFDataRef box;                        /* the avcC / hvcC / av1C payload; NULL for AV1 until a packet brings the header */
    CMVideoCodecType type;
    int32_t width, height;
    int eos;                              /* flush was called: the next send starts a new run */
    CVPixelBufferRef cur;                 /* handed out last, its planes locked, until the next receive or flush */
    pthread_mutex_t lock;                 /* guards what follows: written by VideoToolbox's thread */
    pthread_cond_t moved;
    shown q[QUEUE];
    int qn, qh;
    int64_t first;                        /* the pts of the keyframe the run started at */
    int out;                              /* packets handed over whose callback has not run */
    OSStatus err;                         /* the first failure of a run */
} session;

static const char *last_error(void *self) { (void)self; return message; }

static omx_status fail(omx_status code, const char *what, long n) {
    snprintf(message, sizeof message, "videotoolbox: %s (%ld)", what, n);
    return code;
}

/* A VideoToolbox status as ours: the stream's fault, a stream it does not take, or the machine's. */
static omx_status vt_fail(OSStatus rc, const char *what) {
    switch (rc) {
    case kVTVideoDecoderBadDataErr: case kCMBlockBufferBadLengthParameterErr: return fail(OMX_E_FORMAT, what, rc);
    case kVTCouldNotFindVideoDecoderErr: case kVTVideoDecoderUnsupportedDataFormatErr: case kVTVideoDecoderNotAvailableNowErr:
        return fail(OMX_E_UNSUPPORTED, what, rc);
    default: return fail(OMX_E_FAILED, what, rc);
    }
}

static void on_picture(void *ses, void *frame, OSStatus rc, VTDecodeInfoFlags flags, CVImageBufferRef pic, CMTime pts, CMTime duration) {
    session *s = ses;
    (void)frame; (void)duration;
    pthread_mutex_lock(&s->lock);
    if (rc == kVTVideoDecoderReferenceMissingErr && pts.value < s->first) {
        /* a leading picture of the keyframe the run started at (HEVC, open groups): shown before it, decodable only from the group before,
         * which this run does not have. The engine never asks for one here: it starts such a frame's run a keyframe earlier. */
    } else if (rc != noErr) {
        if (!s->err) s->err = rc;
    } else if (pic && !(flags & kVTDecodeInfo_FrameDropped) && s->qn < QUEUE) {      /* (always room: send keeps packets out + queued <= QUEUE) */
        s->q[(s->qh + s->qn++) % QUEUE] = (shown){ CVPixelBufferRetain(pic), pts.value };
    }
    s->out--;
    pthread_cond_signal(&s->moved);
    pthread_mutex_unlock(&s->lock);
}

static CMVideoCodecType codec_type(const char *codec) {
    if (!strcmp(codec, "avc1") || !strcmp(codec, "avc3")) return kCMVideoCodecType_H264;
    if (!strcmp(codec, "hvc1") || !strcmp(codec, "hev1")) return kCMVideoCodecType_HEVC;
    if (!strcmp(codec, "av01")) return kCMVideoCodecType_AV1;
    return 0;
}

/* The av1C box VideoToolbox asks for, from the sequence header OBU (the engine hands over configOBUs only). The four bytes in front repeat
 * what the header says; profile 0 and 4:2:0 at 8 bits are all this engine decodes, and VideoToolbox reads the level from the header. */
static CFDataRef av1_box(const uint8_t *obus, int64_t n) {
    static const uint8_t head[4] = { 0x81, 0x08, 0x0C, 0x00 };
    CFMutableDataRef d = CFDataCreateMutable(NULL, 0);
    if (!d) return NULL;
    CFDataAppendBytes(d, head, sizeof head);
    CFDataAppendBytes(d, obus, (CFIndex)n);
    return d;
}

/* The first sequence header OBU of a packet (its length in *len), or NULL: for a file whose av1C holds none. */
static const uint8_t *av1_sequence_header(const uint8_t *p, int64_t n, int64_t *len) {
    int64_t i = 0;
    while (i < n) {
        int64_t start = i;
        int type = (p[i] >> 3) & 15, ext = (p[i] >> 2) & 1, sized = (p[i] >> 1) & 1;
        uint64_t size = 0;
        i += 1 + ext;
        if (!sized) return NULL;
        for (int shift = 0;; shift += 7) {
            if (i >= n || shift > 28) return NULL;
            uint8_t b = p[i++];
            size |= (uint64_t)(b & 127) << shift;
            if (!(b & 128)) break;
        }
        if (size > (uint64_t)(n - i)) return NULL;
        i += (int64_t)size;
        if (type == 1) { *len = i - start; return p + start; }
    }
    return NULL;
}

/* The stream's format, from its avcC / hvcC / av1C payload. */
static CMVideoFormatDescriptionRef describe(CMVideoCodecType type, int32_t width, int32_t height, CFDataRef box, OSStatus *rc) {
    CFStringRef atom = type == kCMVideoCodecType_H264 ? CFSTR("avcC") : type == kCMVideoCodecType_HEVC ? CFSTR("hvcC") : CFSTR("av1C");
    CFDictionaryRef atoms = CFDictionaryCreate(NULL, (const void *[]){ atom }, (const void *[]){ box }, 1, &kCFTypeDictionaryKeyCallBacks,
                                               &kCFTypeDictionaryValueCallBacks);
    CFDictionaryRef ext = CFDictionaryCreate(NULL, (const void *[]){ kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms },
                                             (const void *[]){ atoms }, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CMVideoFormatDescriptionRef f = NULL;
    *rc = CMVideoFormatDescriptionCreate(NULL, type, width, height, ext, &f);
    CFRelease(ext); CFRelease(atoms);
    return *rc == noErr ? f : NULL;
}

/* The stream's format and a decompression session for it. The pictures are asked for in the two 8-bit NV12 formats, video and full range:
 * VideoToolbox then gives the samples as decoded; with only one of them it would rescale a stream of the other range. */
static omx_status start(session *s, CFDataRef box) {
    omx_status st = OMX_E_FAILED;
    int32_t kinds[2] = { kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange };
    CFNumberRef num[2] = { CFNumberCreate(NULL, kCFNumberSInt32Type, &kinds[0]), CFNumberCreate(NULL, kCFNumberSInt32Type, &kinds[1]) };
    CFArrayRef formats = CFArrayCreate(NULL, (const void **)num, 2, &kCFTypeArrayCallBacks);
    CFDictionaryRef want = CFDictionaryCreate(NULL, (const void *[]){ kCVPixelBufferPixelFormatTypeKey }, (const void *[]){ formats }, 1,
                                              &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    OSStatus rc;
    s->format = describe(s->type, s->width, s->height, box, &rc);
    if (rc != noErr) {
        st = vt_fail(rc, "the stream's configuration was refused");
    } else {
        VTDecompressionOutputCallbackRecord cb = { on_picture, s };
        rc = VTDecompressionSessionCreate(NULL, s->format, NULL, want, &cb, &s->vt);
        st = rc == noErr ? OMX_OK : vt_fail(rc, "this Mac cannot decode the stream");
    }
    if (st != OMX_OK && s->format) { CFRelease(s->format); s->format = NULL; }
    CFRelease(want); CFRelease(formats); CFRelease(num[0]); CFRelease(num[1]);
    return st;
}

static void stop(session *s) {
    if (s->vt) {
        VTDecompressionSessionWaitForAsynchronousFrames(s->vt);
        VTDecompressionSessionInvalidate(s->vt);
        CFRelease(s->vt);
        s->vt = NULL;
    }
    if (s->format) { CFRelease(s->format); s->format = NULL; }
}

static void release_cur(session *s) {
    if (!s->cur) return;
    CVPixelBufferUnlockBaseAddress(s->cur, kCVPixelBufferLock_ReadOnly);
    CVPixelBufferRelease(s->cur);
    s->cur = NULL;
}

static void drop_queue(session *s) {
    for (; s->qn > 0; s->qn--, s->qh = (s->qh + 1) % QUEUE) CVPixelBufferRelease(s->q[s->qh].pic);
}

static pthread_mutex_t idle_lock = PTHREAD_MUTEX_INITIALIZER;
static session *idle[IDLE];                              /* oldest first; none has a packet out or a picture */
static int idles;

static void destroy(session *s) {
    stop(s);                                             /* no callback runs after this */
    release_cur(s);
    drop_queue(s);
    if (s->box) CFRelease(s->box);
    pthread_cond_destroy(&s->moved);
    pthread_mutex_destroy(&s->lock);
    free(s);
}

static void s_close(void *self, void *ses) {
    (void)self;
    session *s = ses;
    if (!s) return;
    release_cur(s);
    if (s->vt && VTDecompressionSessionWaitForAsynchronousFrames(s->vt) == noErr && !s->err) {       /* no callback is due any more */
        drop_queue(s);
        session *out = NULL;
        pthread_mutex_lock(&idle_lock);
        if (idles == IDLE) {
            out = idle[0];
            memmove(idle, idle + 1, --idles * sizeof *idle);
        }
        idle[idles++] = s;
        pthread_mutex_unlock(&idle_lock);
        s = out;
    }
    if (s) destroy(s);
}

/* A closed session that takes this stream, set up for it, or NULL. Owns `box` then. */
static session *take_over(CMVideoCodecType type, int32_t width, int32_t height, CFDataRef box) {
    pthread_mutex_lock(&idle_lock);
    int any = idles;
    pthread_mutex_unlock(&idle_lock);
    if (!any) return NULL;
    OSStatus rc;
    CMVideoFormatDescriptionRef format = describe(type, width, height, box, &rc);
    if (!format) return NULL;                            /* (start says why) */
    session *s = NULL;
    pthread_mutex_lock(&idle_lock);
    for (int i = idles - 1; i >= 0 && !s; i--) {
        if (idle[i]->type != type || idle[i]->width != width || idle[i]->height != height ||
            !VTDecompressionSessionCanAcceptFormatDescription(idle[i]->vt, format)) continue;
        s = idle[i];
        memmove(idle + i, idle + i + 1, (size_t)(--idles - i) * sizeof *idle);
    }
    pthread_mutex_unlock(&idle_lock);
    if (!s) { CFRelease(format); return NULL; }
    CFRelease(s->format);
    if (s->box) CFRelease(s->box);
    s->format = format;
    s->box = box;
    s->eos = 1;
    return s;
}

static omx_status s_open(void *self, const char *codec, const uint8_t *config, int64_t config_len, int64_t width, int64_t height,
                         int64_t device_id, void **out) {
    (void)self; (void)device_id;
    if (!out) return fail(OMX_E_ARG, "session is NULL", 0);
    *out = NULL;
    CMVideoCodecType type = codec ? codec_type(codec) : 0;
    if (!type) return fail(OMX_E_UNSUPPORTED, "decodes H.264, HEVC and AV1 only", 0);
    if (config_len < 0 || config_len > (1 << 20) || (config_len > 0 && !config)) return fail(OMX_E_ARG, "bad config length", (long)config_len);
    if (width < 1 || height < 1 || width > 16384 || height > 16384) return fail(OMX_E_ARG, "bad picture size", (long)width);
    CFDataRef box = NULL;
    if (type == kCMVideoCodecType_AV1) {
        /* found out here, not at the first packet, so "auto" can go on to another decoder */
        if (!VTIsHardwareDecodeSupported(type)) return fail(OMX_E_UNSUPPORTED, "this Mac's media engine has no AV1 decoder", 0);
        if (config_len > 0) box = av1_box(config, config_len);
    } else {
        box = CFDataCreate(NULL, config, (CFIndex)config_len);
    }
    if (box && (*out = take_over(type, (int32_t)width, (int32_t)height, box))) return OMX_OK;
    session *s = calloc(1, sizeof *s);
    if (!s) { if (box) CFRelease(box); return fail(OMX_E_FAILED, "out of memory", 0); }
    pthread_mutex_init(&s->lock, NULL);
    pthread_cond_init(&s->moved, NULL);
    s->type = type;
    s->width = (int32_t)width;
    s->height = (int32_t)height;
    s->box = box;
    s->eos = 1;                                          /* the first packet starts a run */
    if (s->box) {
        omx_status st = start(s, s->box);
        if (st != OMX_OK) { destroy(s); return st; }
    }
    *out = s;
    return OMX_OK;
}

static omx_status s_send(void *self, void *ses, const uint8_t *packet, int64_t len, int64_t pts, int32_t keyframe) {
    (void)self;
    session *s = ses;
    if (!s) return fail(OMX_E_ARG, "NULL session", 0);
    if (len < 1 || !packet) return fail(OMX_E_ARG, "an empty packet", 0);
    if (s->eos) {                                        /* a new run: nothing is out (flush waited), what was not taken is dropped */
        drop_queue(s);
        if (s->err == kVTInvalidSessionErr || s->err == kVTVideoDecoderMalfunctionErr) stop(s);      /* e.g. the Mac slept: a new one */
        s->err = noErr;
        s->eos = 0;
        s->first = pts;
    }
    if (!s->vt) {
        if (!s->box) {
            int64_t n = 0;
            const uint8_t *h = keyframe ? av1_sequence_header(packet, len, &n) : NULL;
            if (!h) return fail(OMX_E_FORMAT, "the stream has no AV1 sequence header", 0);
            s->box = av1_box(h, n);
            if (!s->box) return fail(OMX_E_FAILED, "out of memory", 0);
        }
        omx_status st = start(s, s->box);
        if (st != OMX_OK) return st;
    }
    pthread_mutex_lock(&s->lock);
    while (s->out >= IN_FLIGHT) pthread_cond_wait(&s->moved, &s->lock);
    int room = s->out + s->qn < QUEUE;
    OSStatus err = s->err;
    if (room && !err) s->out++;
    pthread_mutex_unlock(&s->lock);
    if (err) return vt_fail(err, "decoding failed");
    if (!room) return fail(OMX_E_FAILED, "pictures were not received", QUEUE);

    /* the bytes are copied: the picture may be decoded after this call returns */
    CMBlockBufferRef block = NULL;
    CMSampleBufferRef sample = NULL;
    const size_t size = (size_t)len;
    const CMSampleTimingInfo when = { kCMTimeInvalid, CMTimeMake(pts, 1), kCMTimeInvalid };
    OSStatus rc = CMBlockBufferCreateWithMemoryBlock(NULL, NULL, size, NULL, NULL, 0, size, kCMBlockBufferAssureMemoryNowFlag, &block);
    if (rc == noErr) rc = CMBlockBufferReplaceDataBytes(packet, block, 0, size);
    if (rc == noErr) rc = CMSampleBufferCreateReady(NULL, block, s->format, 1, 1, &when, 1, &size, &sample);
    int handed = rc == noErr;
    if (handed) rc = VTDecompressionSessionDecodeFrame(s->vt, sample, kVTDecodeFrame_EnableAsynchronousDecompression, NULL, NULL);
    if (sample) CFRelease(sample);
    if (block) CFRelease(block);
    if (rc != noErr) {
        /* a refused packet's callback may or may not have run: wait for all that are out, then none is */
        VTDecompressionSessionWaitForAsynchronousFrames(s->vt);
        pthread_mutex_lock(&s->lock);
        s->out = 0;
        if (!s->err) s->err = rc;
        pthread_mutex_unlock(&s->lock);
        return vt_fail(rc, handed ? "decoding failed" : "the packet could not be wrapped");
    }
    return OMX_OK;
}

static omx_status s_receive(void *self, void *ses, omx_picture *out) {
    (void)self;
    session *s = ses;
    if (!s || !out) return fail(OMX_E_ARG, "NULL session or picture", 0);
    release_cur(s);
    shown got = { NULL, 0 };
    pthread_mutex_lock(&s->lock);
    OSStatus err = s->err;
    if (!err && s->qn > 0) {
        got = s->q[s->qh];
        s->qh = (s->qh + 1) % QUEUE;
        s->qn--;
    }
    pthread_mutex_unlock(&s->lock);
    if (err) return vt_fail(err, "decoding failed");
    if (!got.pic) return OMX_DECODER_AGAIN;
    OSType kind = CVPixelBufferGetPixelFormatType(got.pic);
    if ((kind != kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange && kind != kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) ||
        CVPixelBufferLockBaseAddress(got.pic, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
        CVPixelBufferRelease(got.pic);
        return fail(OMX_E_FAILED, "a picture that is not 8-bit NV12, or cannot be read", (long)kind);
    }
    s->cur = got.pic;
    memset(out, 0, sizeof *out);
    out->width = (int64_t)CVPixelBufferGetWidth(got.pic);
    out->height = (int64_t)CVPixelBufferGetHeight(got.pic);
    out->device_id = -1;
    for (int i = 0; i < 2; i++) {
        out->plane[i] = CVPixelBufferGetBaseAddressOfPlane(got.pic, (size_t)i);
        out->pitch[i] = (int64_t)CVPixelBufferGetBytesPerRowOfPlane(got.pic, (size_t)i);
    }
    out->layout = OMX_YUV_NV12;
    out->pts = got.pts;
    return OMX_OK;
}

static omx_status s_flush(void *self, void *ses) {
    (void)self;
    session *s = ses;
    if (!s) return fail(OMX_E_ARG, "NULL session", 0);
    release_cur(s);
    s->eos = 1;
    OSStatus rc = s->vt ? VTDecompressionSessionWaitForAsynchronousFrames(s->vt) : noErr;      /* every callback has run: receive hands the rest out */
    if (rc != noErr) { pthread_mutex_lock(&s->lock); if (!s->err) s->err = rc; pthread_mutex_unlock(&s->lock); }      /* closed, not kept */
    return rc == noErr ? OMX_OK : vt_fail(rc, "waiting for the last pictures failed");
}

static const omx_decoder VIDEOTOOLBOX = {
    .base = { .size = sizeof(omx_decoder), .abi = OMX_PLUGIN_ABI_VERSION, .kind = OMX_PLUGIN_DECODER, .name = "videotoolbox",
              .version = "1.0 (Apple VideoToolbox)", .caps = OMX_CAP_HOST_OUTPUT | OMX_CAP_THREAD_SAFE, .self = NULL, .last_error = last_error },
    .codecs = "avc1,avc3,hvc1,hev1,av01",
    .open = s_open, .send = s_send, .receive = s_receive, .flush = s_flush, .close = s_close,
};
static const omx_plugin *const ENTRIES[] = { &VIDEOTOOLBOX.base };

__attribute__((visibility("default"))) const omx_plugin *const *omx_plugin_entry(int32_t host_abi, int64_t *count) {
    if (!count) return NULL;
    *count = host_abi == OMX_PLUGIN_ABI_VERSION ? 1 : 0;
    return host_abi == OMX_PLUGIN_ABI_VERSION ? ENTRIES : NULL;
}
