/* meancolor: an example native embedder plugin for omxcore (F-239; docs/c-api.md, "Plugins").
 *
 * No model, no GPU: each frame becomes the mean colour of a 4 x 4 grid of cells, so tests, C programs and `mx robot embed` can
 * run the engine's whole embed pipeline (sample, decode, batch, embed, check, index) anywhere NVDEC decodes.
 *
 * The vector (dim 48, unit length), for a frame of uint8 planar RGB (3, H, W):
 *     cell (gy, gx), gy, gx in 0..3, covers rows [gy*H/4, (gy+1)*H/4) and columns [gx*W/4, (gx+1)*W/4) (integer division);
 *     v[c*16 + gy*4 + gx] = mean of channel c over the cell / 255                (c: 0 red, 1 green, 2 blue)
 *     out = v / |v|  (|v| computed in double; an all-black frame, |v| < 1e-12, gives every value 1/sqrt(48))
 * Sums are exact (uint64), the rest in double, the output rounded to float32 once.
 *
 * Host frames only (OMX_CAP_HOST_INPUT), no text (embed_text NULL), stateless and so OMX_CAP_THREAD_SAFE.
 * Build: plugins/meancolor/build.sh (-> plugins/meancolor/build/libomx_meancolor.so, found by the registry in a checkout).
 */
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include "omxcore_robot.h"

#define GRID 4
#define DIM (3 * GRID * GRID)

static _Thread_local char err[256];

static const char *last_error(void *self) { (void)self; return err; }

#define REFUSE(...) do { snprintf(err, sizeof err, __VA_ARGS__); return OMX_E_ARG; } while (0)

static omx_status embed_frames(void *self, const omx_frames_view *f, float *out) {
    (void)self;
    if (f == NULL || out == NULL) REFUSE("frames or out is NULL");
    if (f->on_device) REFUSE("frames on the GPU (device %lld): meancolor reads host frames only", (long long)f->device_id);
    if (f->channels != 3) REFUSE("frames have %lld channels, not 3 (planar RGB)", (long long)f->channels);
    if (f->height < GRID || f->width < GRID)
        REFUSE("frames of %lld x %lld are smaller than the 4 x 4 grid", (long long)f->height, (long long)f->width);
    if (f->n < 0 || (f->n > 0 && f->data == NULL)) REFUSE("n is %lld and data is NULL", (long long)f->n);
    const int64_t h = f->height, w = f->width, plane = h * w;
    for (int64_t i = 0; i < f->n; i++) {
        double v[DIM], norm = 0;
        for (int c = 0; c < 3; c++) {
            const uint8_t *p = f->data + (i * 3 + c) * plane;
            for (int gy = 0; gy < GRID; gy++) {
                int64_t y0 = gy * h / GRID, y1 = (gy + 1) * h / GRID;
                for (int gx = 0; gx < GRID; gx++) {
                    int64_t x0 = gx * w / GRID, x1 = (gx + 1) * w / GRID;
                    uint64_t sum = 0;
                    for (int64_t y = y0; y < y1; y++)
                        for (int64_t x = x0; x < x1; x++) sum += p[y * w + x];
                    double mean = (double)sum / (double)((y1 - y0) * (x1 - x0));
                    double x = mean / 255.0;
                    v[c * GRID * GRID + gy * GRID + gx] = x;
                    norm += x * x;
                }
            }
        }
        norm = sqrt(norm);
        for (int j = 0; j < DIM; j++)
            out[i * DIM + j] = (float)(norm < 1e-12 ? 1.0 / sqrt((double)DIM) : v[j] / norm);
    }
    return OMX_OK;
}

static const omx_embedder meancolor = {
    .base = { .size = sizeof(omx_embedder), .abi = OMX_PLUGIN_ABI_VERSION, .kind = OMX_PLUGIN_EMBEDDER,
              .name = "meancolor", .version = "1.0.0", .caps = OMX_CAP_HOST_INPUT | OMX_CAP_THREAD_SAFE,
              .self = NULL, .last_error = last_error },
    .info = { .model_id = "omxcore/meancolor-grid4@1", .dim = DIM, .normalized = 1,
              .plugin = "meancolor", .plugin_version = "1.0.0" },
    .embed_frames = embed_frames,
    .embed_text = NULL,                       /* no OMX_CAP_TEXT: a colour grid has no text side */
};

const omx_plugin *const *omx_plugin_entry(int32_t host_abi, int64_t *count) {
    static const omx_plugin *entries[] = { &meancolor.base };
    if (count == NULL) return NULL;
    if (host_abi != OMX_PLUGIN_ABI_VERSION) { *count = 0; return NULL; }
    *count = 1;
    return entries;
}
