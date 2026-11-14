/*
 * F-230: every function of include/omxcore_robot.h, called from C the way a third party would, against a brute force
 * written here. Built and run by tests/test_robot_capi.py:
 *
 *   cc -std=c11 -O1 -Wall -Werror tests/c/test_robot_capi.c -I include -L build -lomxcore_robot -Wl,-rpath,build \
 *      -lpthread -lm -o test_robot_capi
 *   ./test_robot_capi <video.mp4 or -> <scratch dir>
 *
 * Vectors are small integers, so every dot product is exact and the CPU, the GPU and the brute force must agree on ids
 * and scores exactly (OMX_VEC_GROUP_MEAN normalises, so its scores are compared within 1e-5). The video part needs an
 * AV1 MP4 and NVDEC; with "-" or without NVDEC it checks the error paths that need neither. Prints "ok <check>" per
 * check and "PASS" at the end; exits 1 on the first failure.
 */
#define _POSIX_C_SOURCE 200809L  /* setenv */
#include <math.h>
#include <stddef.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "omxcore_robot.h"

static int checks = 0;

#define CHECK(cond, ...)                                                                                     \
    do {                                                                                                     \
        if (!(cond)) {                                                                                       \
            fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond);                                  \
            fprintf(stderr, __VA_ARGS__);                                                                    \
            fprintf(stderr, " (last error: %s)\n", omx_last_error());                                       \
            exit(1);                                                                                         \
        }                                                                                                    \
        checks++;                                                                                            \
    } while (0)

/* a call that must fail with `code` and leave a message naming `word` */
#define FAILS(call, code, word)                                                                              \
    do {                                                                                                     \
        omx_status rc_ = (call);                                                                             \
        CHECK(rc_ == (code), "%s returned %d, wanted %d", #call, rc_, (code));                               \
        CHECK(strstr(omx_last_error(), (word)) != NULL, "message '%s' lacks '%s'", omx_last_error(), (word)); \
    } while (0)

/* an OMX_E_BUDGET refusal (F-234): the status, the message, the numbers (needed > usable, fewer frames fit than were asked
 * for) and the hint naming how many fit */
#define BUDGET(call, asked, word)                                                                            \
    do {                                                                                                     \
        FAILS(call, OMX_E_BUDGET, word);                                                                     \
        int64_t b_[3] = {0, 0, 0};                                                                           \
        CHECK(omx_last_error_budget(b_) == 1, "a budget refusal carries its numbers");                       \
        CHECK(b_[0] > b_[1] && b_[1] >= 0 && b_[2] >= 0 && b_[2] < (asked), "needed %lld usable %lld fit %lld", \
              (long long)b_[0], (long long)b_[1], (long long)b_[2]);                                         \
        CHECK(strstr(omx_last_error_hint(), b_[2] > 0 ? "ask for at most" : "not even one frame") != NULL,     \
              "hint '%s'", omx_last_error_hint());                                                           \
    } while (0)

#define OK(call)                                                                                             \
    do {                                                                                                     \
        omx_status rc_ = (call);                                                                             \
        CHECK(rc_ == OMX_OK, "%s returned %d", #call, rc_);                                                  \
    } while (0)

/* ---- the brute force -------------------------------------------------------------------------------------------- */

enum { DIM = 8, ROWS = 300, GROUPS = 30, GAP = 7 }; /* group GAP has no rows */

static float vecs[ROWS * DIM];
static int64_t groups_of[ROWS];

static unsigned rnd_state = 12345;
static int rnd(int lo, int hi) { /* lo .. hi inclusive */
    rnd_state = rnd_state * 1103515245u + 12345u;
    return lo + (int)((rnd_state >> 16) % (unsigned)(hi - lo + 1));
}

static int bit(const uint8_t *m, int64_t i) { return m == NULL || ((m[i >> 3] >> (i & 7)) & 1); }

typedef struct { int64_t id; double score; } hit;

static int by_score(const void *a, const void *b) {
    const hit *x = a, *y = b;
    if (x->score != y->score) return x->score > y->score ? -1 : 1;
    return x->id < y->id ? -1 : (x->id > y->id);
}

static void group_means(double *means /* GROUPS * DIM, normalised */) {
    memset(means, 0, sizeof(double) * GROUPS * DIM);
    for (int r = 0; r < ROWS; r++)
        for (int d = 0; d < DIM; d++) means[groups_of[r] * DIM + d] += vecs[r * DIM + d];
    for (int g = 0; g < GROUPS; g++) {
        double n = 0;
        for (int d = 0; d < DIM; d++) n += means[g * DIM + d] * means[g * DIM + d];
        n = sqrt(n);
        for (int d = 0; d < DIM; d++) means[g * DIM + d] = n > 0 ? means[g * DIM + d] / n : 0;
    }
}

static int excluded(int64_t g, const int64_t *ex, int nex) {
    for (int i = 0; i < nex; i++)
        if (ex[i] == g) return 1;
    return 0;
}

/* the reference answer: `want` gets up to k hits, returns how many */
static int brute(const float *q, int k, int unit, const uint8_t *keep, const int64_t *ex, int nex, hit *want) {
    static hit all[ROWS + GROUPS];
    int m = 0;
    if (unit == OMX_VEC_ROWS) {
        for (int r = 0; r < ROWS; r++) {
            if (!bit(keep, r) || excluded(groups_of[r], ex, nex)) continue;
            double s = 0;
            for (int d = 0; d < DIM; d++) s += (double)vecs[r * DIM + d] * q[d];
            all[m++] = (hit){r, s};
        }
    } else if (unit == OMX_VEC_GROUP_MAX) {
        for (int g = 0; g < GROUPS; g++) {
            if (excluded(g, ex, nex)) continue;
            int any = 0;
            double best = 0;
            for (int r = 0; r < ROWS; r++) {
                if (groups_of[r] != g || !bit(keep, r)) continue;
                double s = 0;
                for (int d = 0; d < DIM; d++) s += (double)vecs[r * DIM + d] * q[d];
                if (!any || s > best) best = s;
                any = 1;
            }
            if (any) all[m++] = (hit){g, best};
        }
    } else {
        double means[GROUPS * DIM];
        group_means(means);
        for (int g = 0; g < GROUPS; g++) {
            if (g == GAP || !bit(keep, g) || excluded(g, ex, nex)) continue;
            double s = 0;
            for (int d = 0; d < DIM; d++) s += (double)(float)means[g * DIM + d] * q[d];
            all[m++] = (hit){g, s};
        }
    }
    qsort(all, m, sizeof(hit), by_score);
    int n = m < k ? m : k;
    memcpy(want, all, sizeof(hit) * n);
    return n;
}

static void same(omx_vec *h, const float *q, int k, int unit, const uint8_t *keep, int64_t keep_bytes,
                 const int64_t *ex, int nex, int64_t device, const char *label) {
    int64_t ids[OMX_VEC_MAX_K], count = -1;
    float scores[OMX_VEC_MAX_K];
    hit want[OMX_VEC_MAX_K];
    OK(omx_vec_search(h, q, DIM, k, unit, keep, keep_bytes, ex, nex, device, ids, scores, &count));
    int n = brute(q, k, unit, keep, ex, nex, want);
    CHECK(count == n, "%s: %lld answers, wanted %d", label, (long long)count, n);
    for (int i = 0; i < n; i++) {
        double tol = unit == OMX_VEC_GROUP_MEAN ? 1e-5 : 0;
        CHECK(fabs(scores[i] - want[i].score) <= tol, "%s: score %d is %g, wanted %g", label, i, scores[i], want[i].score);
        int tie = unit == OMX_VEC_GROUP_MEAN && ((i > 0 && fabs(want[i - 1].score - want[i].score) < 1e-5) ||
                                                 (i + 1 < n && fabs(want[i + 1].score - want[i].score) < 1e-5));
        CHECK(tie || ids[i] == want[i].id, "%s: id %d is %lld, wanted %lld", label, i, (long long)ids[i],
              (long long)want[i].id);
    }
}

/* ---- threads: two indexes searched at once ---------------------------------------------------------------------- */

typedef struct { omx_vec *h; int64_t device; int64_t first[10]; int failures; } job;

static void *search_many(void *arg) {
    job *j = arg;
    float q[DIM];
    for (int d = 0; d < DIM; d++) q[d] = (float)(d % 3) - 1;
    for (int round = 0; round < 200; round++) {
        int64_t ids[10], count = 0;
        float scores[10];
        if (omx_vec_search(j->h, q, DIM, 10, OMX_VEC_ROWS, NULL, 0, NULL, 0, j->device, ids, scores, &count) != OMX_OK ||
            count != 10 || memcmp(ids, j->first, sizeof ids) != 0)
            j->failures++;
    }
    return NULL;
}

/* copies the new thread's last error (freed when the thread ends) and fails a call of its own */
static void *fresh_thread_error(void *out) {
    snprintf((char *)out, 256, "%s", omx_last_error());
    omx_vec *h = NULL;
    (void)omx_vec_create(-1, &h);
    return NULL;
}

/* ---- the vector checks ------------------------------------------------------------------------------------------ */

static omx_vec *make_index(int use_gpu) {
    omx_vec *h = NULL;
    OK(omx_vec_create(DIM, &h));
    CHECK(h != NULL, "a handle");
    OK(omx_vec_add_rows(h, vecs, 100, groups_of));                    /* in two parts: rows append */
    OK(omx_vec_add_rows(h, vecs + 100 * DIM, ROWS - 100, groups_of + 100));
    OK(omx_vec_build(h, use_gpu));
    return h;
}

/* F-234: the error model. Every code has a name; the message carries no code prefix; a hint where the fix is obvious, ""
 * otherwise; budget numbers only after a budget refusal; reading them sets no error. */
static void test_error_model(void) {
    CHECK(OMX_ROBOT_ABI_VERSION == 2 && omx_robot_abi_version() == 2, "ABI 2");
    static const struct { omx_status s; const char *name; } names[] = {
        {OMX_OK, "OMX_OK"}, {OMX_E_ARG, "OMX_E_ARG"}, {OMX_E_HANDLE, "OMX_E_HANDLE"}, {OMX_E_STATE, "OMX_E_STATE"},
        {OMX_E_NO_GPU, "OMX_E_NO_GPU"}, {OMX_E_IO, "OMX_E_IO"}, {OMX_E_FORMAT, "OMX_E_FORMAT"},
        {OMX_E_UNSUPPORTED, "OMX_E_UNSUPPORTED"}, {OMX_E_FAILED, "OMX_E_FAILED"}, {OMX_E_BUDGET, "OMX_E_BUDGET"},
        {OMX_E_MISMATCH, "OMX_E_MISMATCH"}, {OMX_E_PLUGIN, "OMX_E_PLUGIN"}};
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++)
        CHECK(strcmp(omx_status_name(names[i].s), names[i].name) == 0, "name of %d: %s", names[i].s, omx_status_name(names[i].s));
    CHECK(OMX_E_ARG == -1 && OMX_E_FAILED == -8 && OMX_E_BUDGET == -9 && OMX_E_MISMATCH == -10 && OMX_E_PLUGIN == -11,
          "existing codes keep their values, new ones follow");
    CHECK(strcmp(omx_status_name(-12), "OMX_E_UNKNOWN") == 0 && strcmp(omx_status_name(3), "OMX_E_UNKNOWN") == 0, "unknown");
    CHECK(omx_last_error() != NULL && omx_last_error_hint() != NULL, "never NULL");
    int64_t b[3] = {7, 7, 7};
    CHECK(omx_last_error_budget(b) == 0 && b[0] == -1 && b[1] == -1 && b[2] == -1, "no budget refusal yet");
    omx_vec *v = NULL;
    FAILS(omx_vec_create(0, &v), OMX_E_ARG, "dim");
    CHECK(strncmp(omx_last_error(), "OMX_E_", 6) != 0, "the message has no code prefix: %s", omx_last_error());
    CHECK(strcmp(omx_last_error_hint(), "") == 0, "no hint for a plain bad argument: '%s'", omx_last_error_hint());
    CHECK(omx_last_error_budget(NULL) == 0, "not a budget refusal");
    FAILS(omx_vec_dim(NULL), OMX_E_HANDLE, "NULL handle");
    OK(omx_vec_create(4, &v));
    FAILS(omx_vec_set_embedder(v, "m", 8, 0), OMX_E_MISMATCH, "8-wide vectors, the index holds 4");
    CHECK(strlen(omx_last_error_hint()) > 0, "a hint for another width");
    CHECK(omx_last_error_budget(b) == 0 && strstr(omx_last_error(), "8-wide") != NULL, "reading the numbers sets no error");
    float q[4] = {1, 0, 0, 0};
    int64_t ids[1], count = 0;
    float scores[1];
    FAILS(omx_vec_search(v, q, 4, 1, OMX_VEC_ROWS, NULL, 0, NULL, 0, OMX_DEVICE_CPU, ids, scores, &count), OMX_E_STATE, "build");
    omx_vec_free(v);
    printf("ok error model: names, no prefix, hints, budget numbers\n");
}

static void test_vectors(void) {
    for (int r = 0; r < ROWS; r++) {
        int64_t g = rnd(0, GROUPS - 1);
        groups_of[r] = g == GAP ? GAP + 1 : g;
        for (int d = 0; d < DIM; d++) vecs[r * DIM + d] = (float)rnd(-4, 4);
    }
    CHECK(omx_robot_abi_version() == OMX_ROBOT_ABI_VERSION, "abi version %d", omx_robot_abi_version());
    printf("ok abi version\n");

    /* create errors */
    omx_vec *bad = (omx_vec *)1;
    FAILS(omx_vec_create(0, &bad), OMX_E_ARG, "dim");
    CHECK(bad == NULL, "out is cleared on failure");
    FAILS(omx_vec_create(-5, &bad), OMX_E_ARG, "dim");
    FAILS(omx_vec_create(8, NULL), OMX_E_ARG, "NULL");

    /* NULL handles */
    CHECK(omx_vec_rows(NULL) == OMX_E_HANDLE, "rows(NULL)");
    CHECK(omx_vec_dim(NULL) == OMX_E_HANDLE, "dim(NULL)");
    CHECK(omx_vec_groups(NULL) == OMX_E_HANDLE, "groups(NULL)");
    /* the getter rule: counts answer OMX_E_HANDLE, flags 0, pointers NULL; each sets the last error */
    CHECK(omx_last_error() != NULL, "the last error is never NULL");
    CHECK(omx_vec_on_gpu(NULL) == 0, "on_gpu(NULL) is false");
    CHECK(strstr(omx_last_error(), "omx_vec_on_gpu: NULL handle") != NULL, "on_gpu(NULL) sets the error");
    CHECK(omx_vec_normalized(NULL) == 0, "normalized(NULL) is false");
    CHECK(strstr(omx_last_error(), "omx_vec_normalized: NULL handle") != NULL, "normalized(NULL) sets the error");
    CHECK(omx_vec_model_id(NULL) == NULL, "model_id(NULL)");
    CHECK(strstr(omx_last_error(), "omx_vec_model_id: NULL handle") != NULL, "model_id(NULL) sets the error");
    FAILS(omx_vec_add_rows(NULL, vecs, 1, NULL), OMX_E_HANDLE, "NULL handle");
    FAILS(omx_vec_build(NULL, 0), OMX_E_HANDLE, "NULL handle");
    omx_vec_free(NULL);
    printf("ok create and NULL handles\n");

    /* add_rows errors and the state before build */
    omx_vec *h = NULL;
    OK(omx_vec_create(DIM, &h));
    CHECK(omx_vec_dim(h) == DIM && omx_vec_rows(h) == 0 && omx_vec_groups(h) == 0, "an empty index");
    float q[DIM] = {1, -2, 0, 3, 1, 0, -1, 2};
    int64_t ids[OMX_VEC_MAX_K], count = 0;
    float scores[OMX_VEC_MAX_K];
    FAILS(omx_vec_search(h, q, DIM, 5, OMX_VEC_ROWS, NULL, 0, NULL, 0, OMX_DEVICE_CPU, ids, scores, &count), OMX_E_STATE, "build");
    FAILS(omx_vec_add_rows(h, NULL, 3, NULL), OMX_E_ARG, "NULL");
    FAILS(omx_vec_add_rows(h, vecs, -1, NULL), OMX_E_ARG, "n must be");
    int64_t neg[2] = {0, -3};
    FAILS(omx_vec_add_rows(h, vecs, 2, neg), OMX_E_ARG, "group id -3");
    CHECK(omx_vec_rows(h) == 0, "a refused add adds nothing");
    OK(omx_vec_add_rows(h, vecs, 4, groups_of));
    FAILS(omx_vec_add_rows(h, vecs, 4, NULL), OMX_E_ARG, "every row has a group id");
    CHECK(omx_vec_rows(h) == 4, "4 rows");
    FAILS(omx_vec_group_vector(h, neg, 1, q), OMX_E_STATE, "build");
    omx_vec_free(h);
    printf("ok add_rows errors\n");

    /* the embedder metadata and the normalisation check */
    OK(omx_vec_create(2, &h));
    CHECK(strcmp(omx_vec_model_id(h), "") == 0 && omx_vec_normalized(h) == 0, "no embedder yet");
    FAILS(omx_vec_set_embedder(h, "m", 3, 1), OMX_E_MISMATCH, "3-wide");          /* another width: ABI 2's code */
    CHECK(strstr(omx_last_error_hint(), "omx_vec_create(3") != NULL, "hint '%s'", omx_last_error_hint());
    FAILS(omx_vec_set_embedder(h, NULL, 2, 1), OMX_E_ARG, "NULL");
    FAILS(omx_vec_set_embedder(h, "", 2, 1), OMX_E_ARG, "bytes");
    FAILS(omx_vec_set_embedder(h, "m", 2, 7), OMX_E_ARG, "0 or 1");
    FAILS(omx_vec_set_embedder(NULL, "m", 2, 1), OMX_E_HANDLE, "NULL handle");
    OK(omx_vec_set_embedder(h, "example/unit-model@1", 2, 1));
    CHECK(strcmp(omx_vec_model_id(h), "example/unit-model@1") == 0, "model id %s", omx_vec_model_id(h));
    CHECK(omx_vec_normalized(h) == 1, "normalised");
    float unit_rows[4] = {0.6f, 0.8f, 1.0f, 0.0f}, long_row[4] = {0.6f, 0.8f, 3.0f, 4.0f};
    OK(omx_vec_add_rows(h, unit_rows, 2, NULL));
    FAILS(omx_vec_add_rows(h, long_row, 2, NULL), OMX_E_ARG, "row 1");
    CHECK(omx_vec_rows(h) == 2, "the refused batch added nothing");
    /* the embedder is recorded on an empty index only: rows already added were never checked */
    FAILS(omx_vec_set_embedder(h, "other/model@1", 2, 1), OMX_E_STATE, "already holds 2 rows");
    CHECK(strcmp(omx_vec_model_id(h), "example/unit-model@1") == 0, "the refused call changed nothing");
    /* a query holding NaN or an infinity is the caller's bad argument (F-225 review): OMX_E_ARG, not OMX_E_FAILED */
    OK(omx_vec_build(h, 0));
    float qnan[2] = {NAN, 1.0f}, qinf[2] = {1.0f, INFINITY};
    int64_t nids[2], ncount = -1;
    float nscores[2];
    FAILS(omx_vec_search(h, qnan, 2, 2, OMX_VEC_ROWS, NULL, 0, NULL, 0, OMX_DEVICE_CPU, nids, nscores, &ncount), OMX_E_ARG, "NaN");
    FAILS(omx_vec_search(h, qinf, 2, 2, OMX_VEC_ROWS, NULL, 0, NULL, 0, OMX_DEVICE_CPU, nids, nscores, &ncount), OMX_E_ARG, "infinity");
    omx_vec_free(h);
    OK(omx_vec_create(2, &h));
    OK(omx_vec_add_rows(h, long_row, 2, NULL));                        /* not unit length: no embedder yet */
    FAILS(omx_vec_set_embedder(h, "example/unit-model@1", 2, 1), OMX_E_STATE, "before omx_vec_add_rows");
    CHECK(omx_vec_normalized(h) == 0 && strcmp(omx_vec_model_id(h), "") == 0, "still no embedder");
    omx_vec_free(h);
    printf("ok embedder metadata\n");

    /* answers equal the brute force, CPU and GPU, every unit, filters and exclusions */
    int gpu = omx_gpu_available();
    uint8_t keep_rows[(ROWS + 7) / 8], keep_groups[(GROUPS + 7) / 8];
    for (int i = 0; i < (int)sizeof keep_rows; i++) keep_rows[i] = (uint8_t)rnd(0, 255);
    for (int i = 0; i < (int)sizeof keep_groups; i++) keep_groups[i] = (uint8_t)rnd(0, 255);
    int64_t ex[3] = {2, 5, 11};
    for (int use_gpu = 0; use_gpu <= gpu; use_gpu++) {
        h = make_index(use_gpu);
        CHECK(omx_vec_rows(h) == ROWS && omx_vec_groups(h) == GROUPS, "rows %lld groups %lld",
              (long long)omx_vec_rows(h), (long long)omx_vec_groups(h));
        CHECK(omx_vec_on_gpu(h) == use_gpu, "on gpu %d", omx_vec_on_gpu(h));
        int64_t dev = use_gpu ? OMX_DEVICE_GPU : OMX_DEVICE_CPU;
        const char *where = use_gpu ? "gpu" : "cpu";
        for (int t = 0; t < 5; t++) {
            float qq[DIM];
            for (int d = 0; d < DIM; d++) qq[d] = (float)rnd(-3, 3);
            int ks[3] = {1, 7, 40};
            for (int ki = 0; ki < 3; ki++) {
                int k = ks[ki];
                same(h, qq, k, OMX_VEC_ROWS, NULL, 0, NULL, 0, dev, where);
                same(h, qq, k, OMX_VEC_ROWS, keep_rows, sizeof keep_rows, ex, 3, dev, where);
                same(h, qq, k, OMX_VEC_GROUP_MAX, NULL, 0, NULL, 0, dev, where);
                same(h, qq, k, OMX_VEC_GROUP_MAX, keep_rows, sizeof keep_rows, ex, 3, dev, where);
                same(h, qq, k, OMX_VEC_GROUP_MEAN, NULL, 0, NULL, 0, dev, where);
                same(h, qq, k, OMX_VEC_GROUP_MEAN, keep_groups, sizeof keep_groups, ex, 3, dev, where);
                same(h, qq, k, OMX_VEC_ROWS, NULL, 0, NULL, 0, OMX_DEVICE_AUTO, where);
            }
        }
        /* k larger than the answers: every group but the gap and the exclusions */
        same(h, q, OMX_VEC_MAX_K, OMX_VEC_GROUP_MEAN, NULL, 0, ex, 3, dev, where);
        OK(omx_vec_search(h, q, DIM, OMX_VEC_MAX_K, OMX_VEC_GROUP_MEAN, NULL, 0, ex, 3, dev, ids, scores, &count));
        CHECK(count == GROUPS - 1 - 3, "%lld groups answer", (long long)count);

        /* group_vector: the normalised mean of the groups' means */
        int64_t like[2] = {3, 9};
        float gv[DIM];
        OK(omx_vec_group_vector(h, like, 2, gv));
        double means[GROUPS * DIM], want[DIM], n2 = 0;
        group_means(means);
        for (int d = 0; d < DIM; d++) {
            want[d] = (double)(float)means[3 * DIM + d] + (double)(float)means[9 * DIM + d];
            n2 += want[d] * want[d];
        }
        for (int d = 0; d < DIM; d++) CHECK(fabs(gv[d] - want[d] / sqrt(n2)) < 1e-6, "group vector %d", d);
        same(h, gv, 10, OMX_VEC_GROUP_MEAN, NULL, 0, like, 2, dev, "by example");
        FAILS(omx_vec_group_vector(h, like, 0, gv), OMX_E_ARG, "at least one");
        int64_t nog[1] = {GROUPS};
        FAILS(omx_vec_group_vector(h, nog, 1, gv), OMX_E_ARG, "no group 30");

        /* search errors */
        FAILS(omx_vec_search(h, q, DIM, 0, OMX_VEC_ROWS, NULL, 0, NULL, 0, dev, ids, scores, &count), OMX_E_ARG, "k is 1 .. 512");
        CHECK(count == 0, "count cleared on failure");
        FAILS(omx_vec_search(h, q, DIM, 513, OMX_VEC_ROWS, NULL, 0, NULL, 0, dev, ids, scores, &count), OMX_E_ARG, "not 513");
        FAILS(omx_vec_search(h, q, DIM - 1, 5, OMX_VEC_ROWS, NULL, 0, NULL, 0, dev, ids, scores, &count), OMX_E_ARG, "the query has 7 values, the index 8");
        FAILS(omx_vec_search(h, q, DIM, 5, 3, NULL, 0, NULL, 0, dev, ids, scores, &count), OMX_E_ARG, "unknown unit");
        FAILS(omx_vec_search(h, q, DIM, 5, OMX_VEC_ROWS, NULL, 0, NULL, 0, 2, ids, scores, &count), OMX_E_ARG, "device");
        FAILS(omx_vec_search(h, q, DIM, 5, OMX_VEC_ROWS, keep_rows, 3, NULL, 0, dev, ids, scores, &count), OMX_E_ARG, "38 needed");
        FAILS(omx_vec_search(h, q, DIM, 5, OMX_VEC_ROWS, NULL, 0, nog, 1, dev, ids, scores, &count), OMX_E_ARG, "no group 30");
        FAILS(omx_vec_search(h, q, DIM, 5, OMX_VEC_ROWS, NULL, 0, NULL, 2, dev, ids, scores, &count), OMX_E_ARG, "exclude");
        FAILS(omx_vec_search(h, NULL, DIM, 5, OMX_VEC_ROWS, NULL, 0, NULL, 0, dev, ids, scores, &count), OMX_E_ARG, "NULL");
        FAILS(omx_vec_search(NULL, q, DIM, 5, OMX_VEC_ROWS, NULL, 0, NULL, 0, dev, ids, scores, &count), OMX_E_HANDLE, "NULL handle");
        if (!use_gpu)
            FAILS(omx_vec_search(h, q, DIM, 5, OMX_VEC_ROWS, NULL, 0, NULL, 0, OMX_DEVICE_GPU, ids, scores, &count),
                  gpu ? OMX_E_STATE : OMX_E_NO_GPU, gpu ? "not on the GPU" : "GPU");
        /* adding rows unbuilds */
        OK(omx_vec_add_rows(h, vecs, 1, groups_of));
        FAILS(omx_vec_search(h, q, DIM, 5, OMX_VEC_ROWS, NULL, 0, NULL, 0, OMX_DEVICE_CPU, ids, scores, &count), OMX_E_STATE, "build");
        omx_vec_free(h);
        printf("ok search equals the brute force on the %s, and its errors\n", where);
    }

    /* an index without groups: rows only */
    OK(omx_vec_create(DIM, &h));
    OK(omx_vec_add_rows(h, vecs, ROWS, NULL));
    OK(omx_vec_build(h, 0));
    CHECK(omx_vec_groups(h) == 0, "no groups");
    FAILS(omx_vec_search(h, q, DIM, 5, OMX_VEC_GROUP_MAX, NULL, 0, NULL, 0, OMX_DEVICE_CPU, ids, scores, &count), OMX_E_ARG, "no groups");
    FAILS(omx_vec_search(h, q, DIM, 5, OMX_VEC_ROWS, NULL, 0, ex, 1, OMX_DEVICE_CPU, ids, scores, &count), OMX_E_ARG, "has none");
    OK(omx_vec_search(h, q, DIM, 5, OMX_VEC_ROWS, NULL, 0, NULL, 0, OMX_DEVICE_CPU, ids, scores, &count));
    CHECK(count == 5, "5 rows");
    omx_vec_free(h);
    printf("ok an index without groups\n");

    /* two threads, two indexes, at once (GPU and CPU when there is a GPU) */
    job jobs[2];
    pthread_t th[2];
    for (int i = 0; i < 2; i++) {
        jobs[i].h = make_index(gpu && i == 0);
        jobs[i].device = gpu && i == 0 ? OMX_DEVICE_GPU : OMX_DEVICE_CPU;
        jobs[i].failures = 0;
        float qq[DIM];
        for (int d = 0; d < DIM; d++) qq[d] = (float)(d % 3) - 1;
        float sc[10];
        int64_t c = 0;
        OK(omx_vec_search(jobs[i].h, qq, DIM, 10, OMX_VEC_ROWS, NULL, 0, NULL, 0, jobs[i].device, jobs[i].first, sc, &c));
    }
    for (int i = 0; i < 2; i++) CHECK(pthread_create(&th[i], NULL, search_many, &jobs[i]) == 0, "thread");
    for (int i = 0; i < 2; i++) pthread_join(th[i], NULL);
    for (int i = 0; i < 2; i++) {
        CHECK(jobs[i].failures == 0, "thread %d: %d searches differed", i, jobs[i].failures);
        omx_vec_free(jobs[i].h);
    }
    printf("ok two threads search two indexes at once\n");

    /* the last error is per thread: a failure on another thread does not change this thread's */
    FAILS(omx_vec_create(0, &bad), OMX_E_ARG, "dim must be");
    pthread_t other;
    char theirs[256] = "unset";
    CHECK(pthread_create(&other, NULL, fresh_thread_error, theirs) == 0, "thread");
    pthread_join(other, NULL);
    CHECK(strcmp(theirs, "") == 0, "a fresh thread has no error: '%s'", theirs);
    CHECK(strstr(omx_last_error(), "dim must be") != NULL, "this thread's error stays");
    printf("ok last error is per thread\n");
}

/* ---- video ------------------------------------------------------------------------------------------------------ */

static void write_file(const char *path, const void *data, size_t n) {
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL, "open %s", path);
    CHECK(fwrite(data, 1, n, f) == n, "write %s", path);
    fclose(f);
}

/* A copy of the MP4 whose sample description (the av01 entry of stsd) states sw x sh: the pictures keep their size. */
static void write_resized(const uint8_t *bytes, long size, const char *path, int sw, int sh) {
    uint8_t *b = malloc((size_t)size);
    CHECK(b != NULL, "malloc");
    memcpy(b, bytes, (size_t)size);
    long i = 0, j = -1;
    while (i + 4 <= size && memcmp(b + i, "stsd", 4) != 0) i++;
    for (long k = i; k + 4 <= size; k++)
        if (memcmp(b + k, "av01", 4) == 0) { j = k; break; }
    CHECK(i + 4 <= size && j > 0 && j + 32 <= size, "an stsd box with an av01 entry");
    b[j + 28] = (uint8_t)(sw >> 8); b[j + 29] = (uint8_t)sw;
    b[j + 30] = (uint8_t)(sh >> 8); b[j + 31] = (uint8_t)sh;
    write_file(path, b, (size_t)size);
    free(b);
}

/* Files whose header states another size than their pictures (re-review A and B). `ref` holds the real file's frames
 * at times[0..1] (w x h). The device path learns the size, checks the budget at it and retries; the host path never
 * hands out frames of another shape than the caller sized for. Nothing may be printed (the pytest checks stderr). */
static void test_resized(const uint8_t *bytes, long size, const char *scratch, const double *times, const uint8_t *ref,
                         int64_t w, int64_t h) {
    char small[4096], big[4096];
    snprintf(small, sizeof small, "%s/stated-64.mp4", scratch);
    snprintf(big, sizeof big, "%s/stated-512.mp4", scratch);
    write_resized(bytes, size, small, 64, 64);
    write_resized(bytes, size, big, 512, 512);
    size_t two = (size_t)(2 * 3 * w * h);
    uint8_t *got = malloc(two);
    omx_video *v;
    omx_frames *fr;
    int64_t shape[4];

    /* A: stated smaller. The first allocation fits at the stated size, the output at the real size does not:
     * OMX_E_BUDGET from the budget check at the new size, no device allocation tried (MAX would print its OOM report) */
    int64_t many = 20000;                     /* 245 MB at 64x64, 3.9 GB at 256x256 */
    double *zeros = calloc((size_t)((int64_t)1 << 20), sizeof(double));
    CHECK(zeros != NULL, "calloc");
    OK(omx_video_open(small, &v));
    CHECK(omx_video_width(v) == 64 && omx_video_height(v) == 64, "the stated size before decoding");
    setenv("MXFRAME_GPU_MEM_BUDGET", "1G", 1);
    fr = (omx_frames *)1;
    BUDGET(omx_video_frames_device(v, zeros, many, &fr), many, "ask for fewer frames");
    CHECK(strstr(omx_last_error(), "3 x 256 x 256") != NULL, "the refusal is at the real size: %s", omx_last_error());
    CHECK(fr == NULL, "out cleared");
    unsetenv("MXFRAME_GPU_MEM_BUDGET");
    CHECK(omx_video_width(v) == w && omx_video_height(v) == h, "the real size after the call");
    omx_video_free(v);
    /* the reviewer's case: 2^20 frames, 12 GB at the stated size (fits a 24 GB GPU), 192 GB at the real one */
    int64_t huge = (int64_t)1 << 20;
    OK(omx_video_open(small, &v));
    BUDGET(omx_video_frames_device(v, zeros, huge, &fr), huge, "ask for fewer frames");
    CHECK(fr == NULL, "out cleared");
    omx_video_free(v);
    OK(omx_video_open(small, &v));
    omx_status rc_huge = omx_video_frames(v, zeros, huge, got, INT64_MAX);  /* nothing is copied into `got` */
    /* the size change (OMX_E_ARG) when 12 GB fit the GPU now, else the budget (OMX_E_BUDGET, a busy or smaller GPU) */
    CHECK((rc_huge == OMX_E_ARG && strstr(omx_last_error(), "picture size changed")) ||
          (rc_huge == OMX_E_BUDGET && strstr(omx_last_error(), "of device memory")),
          "refused for the size change or the budget: %d %s", rc_huge, omx_last_error());
    omx_video_free(v);
    free(zeros);
    /* within the budget the device path retries by itself and its shape is the real one */
    OK(omx_video_open(small, &v));
    OK(omx_video_frames_device(v, times, 2, &fr));
    OK(omx_frames_shape(fr, shape));
    CHECK(shape[0] == 2 && shape[2] == h && shape[3] == w, "device shape at the real size: %lld x %lld",
          (long long)shape[2], (long long)shape[3]);
    OK(omx_frames_copy_to_host(fr, got, (int64_t)two));
    CHECK(memcmp(got, ref, two) == 0, "stated 64x64: device frames equal the real file's");
    omx_frames_free(fr);
    omx_video_free(v);
    /* the host path: OMX_E_ARG, re-read the size, retry */
    OK(omx_video_open(small, &v));
    FAILS(omx_video_frames(v, times, 2, got, 2 * 3 * 64 * 64), OMX_E_ARG, "picture size changed: re-read width/height and retry");
    CHECK(omx_video_width(v) == w && omx_video_height(v) == h, "the real size after the call");
    OK(omx_video_frames(v, times, 2, got, (int64_t)two));
    CHECK(memcmp(got, ref, two) == 0, "stated 64x64: host frames after the retry equal the real file's");
    omx_video_free(v);
    printf("ok video: a file stating 64x64 for %lldx%lld pictures (budget checked at the real size)\n", (long long)w,
           (long long)h);

    /* B: stated larger. The caller's buffer is big enough, but its layout is the stated one: OMX_E_ARG, not frames
     * packed at another size into it */
    size_t stated = (size_t)2 * 3 * 512 * 512;
    uint8_t *wide = malloc(stated);
    OK(omx_video_open(big, &v));
    CHECK(omx_video_width(v) == 512 && omx_video_height(v) == 512, "the stated size before decoding");
    FAILS(omx_video_frames(v, times, 2, wide, (int64_t)stated), OMX_E_ARG, "picture size changed: re-read width/height and retry");
    CHECK(omx_video_width(v) == w && omx_video_height(v) == h, "the real size after the call");
    OK(omx_video_frames(v, times, 2, got, (int64_t)two));
    CHECK(memcmp(got, ref, two) == 0, "stated 512x512: host frames after the retry equal the real file's");
    omx_video_free(v);
    OK(omx_video_open(big, &v));
    OK(omx_video_frames_device(v, times, 2, &fr));
    OK(omx_frames_shape(fr, shape));
    CHECK(shape[0] == 2 && shape[2] == h && shape[3] == w, "device shape at the real size");
    OK(omx_frames_copy_to_host(fr, got, (int64_t)two));
    CHECK(memcmp(got, ref, two) == 0, "stated 512x512: device frames equal the real file's");
    omx_frames_free(fr);
    omx_video_free(v);
    free(wide);
    free(got);
    printf("ok video: a file stating 512x512 for %lldx%lld pictures (refused, then right after re-reading the size)\n",
           (long long)w, (long long)h);
}

static void test_video(const char *mp4, const char *scratch) {
    char path[4096];
    omx_video *v = (omx_video *)1;
    snprintf(path, sizeof path, "%s/no-such-file.mp4", scratch);
    FAILS(omx_video_open(path, &v), OMX_E_IO, "cannot be opened");
    CHECK(v == NULL, "out cleared");
    FAILS(omx_video_open(NULL, &v), OMX_E_ARG, "NULL");
    FAILS(omx_video_open(path, NULL), OMX_E_ARG, "NULL");
    FAILS(omx_video_open(scratch, &v), OMX_E_IO, "not a regular file");   /* a directory */
    CHECK(v == NULL, "out cleared");
    CHECK(omx_video_width(NULL) == OMX_E_HANDLE && omx_video_height(NULL) == OMX_E_HANDLE &&
          omx_video_frame_count(NULL) == OMX_E_HANDLE && omx_video_duration(NULL) == -1.0, "NULL video getters");
    double t0 = 0;
    uint8_t one;
    FAILS(omx_video_frames(NULL, &t0, 1, &one, 1), OMX_E_HANDLE, "NULL handle");
    omx_frames *fr = (omx_frames *)1;
    FAILS(omx_video_frames_device(NULL, &t0, 1, &fr), OMX_E_HANDLE, "NULL handle");
    CHECK(fr == NULL, "out cleared");
    CHECK(omx_frames_device_ptr(NULL) == 0 && omx_frames_device_id(NULL) == OMX_E_HANDLE, "NULL frames getters");
    int64_t shape[4];
    FAILS(omx_frames_shape(NULL, shape), OMX_E_HANDLE, "NULL handle");
    FAILS(omx_frames_copy_to_host(NULL, &one, 1), OMX_E_HANDLE, "NULL handle");
    omx_video_free(NULL);
    omx_frames_free(NULL);
    printf("ok video: missing file, NULL arguments\n");

    if (!omx_nvdec_available()) {
        snprintf(path, sizeof path, "%s/garbage.mp4", scratch);
        write_file(path, "not an mp4 at all, just bytes", 29);
        FAILS(omx_video_open(path, &v), OMX_E_NO_GPU, "NVDEC");
        printf("ok video: no NVDEC here, open says so (decode checks skipped)\n");
        return;
    }
    snprintf(path, sizeof path, "%s/garbage.mp4", scratch);
    write_file(path, "not an mp4 at all, just bytes", 29);
    FAILS(omx_video_open(path, &v), OMX_E_FORMAT, "");
    CHECK(strlen(omx_last_error()) > 0, "a message");
    CHECK(v == NULL, "out cleared");
    printf("ok video: a file that is not an MP4 -> OMX_E_FORMAT (%s)\n", omx_last_error());
    if (strcmp(mp4, "-") == 0) {
        printf("ok video: no MP4 given, decode checks skipped\n");
        return;
    }

    /* truncated copies of the real file: the sample table points past the end */
    FILE *f = fopen(mp4, "rb");
    CHECK(f != NULL, "open %s", mp4);
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *bytes = malloc((size_t)size);
    CHECK(fread(bytes, 1, (size_t)size, f) == (size_t)size, "read %s", mp4);
    fclose(f);
    long cuts[3] = {size / 2, size - 1, 100};
    for (int i = 0; i < 3; i++) {
        snprintf(path, sizeof path, "%s/truncated-%d.mp4", scratch, i);
        write_file(path, bytes, (size_t)cuts[i]);
        FAILS(omx_video_open(path, &v), OMX_E_FORMAT, "");
        CHECK(v == NULL, "out cleared");
        printf("ok video: truncated to %ld of %ld bytes -> OMX_E_FORMAT (%s)\n", cuts[i], size, omx_last_error());
    }

    OK(omx_video_open(mp4, &v));
    int64_t w = omx_video_width(v), h = omx_video_height(v), nf = omx_video_frame_count(v);
    double dur = omx_video_duration(v);
    CHECK(w > 0 && h > 0 && nf > 0 && dur > 0, "w %lld h %lld frames %lld duration %g", (long long)w, (long long)h,
          (long long)nf, dur);
    printf("ok video: %lld x %lld, %lld frames, %.3f s\n", (long long)w, (long long)h, (long long)nf, dur);

    double times[4] = {0.0, dur / 2, 0.0, dur - 1e-3};
    size_t one_frame = (size_t)(3 * w * h), need = 4 * one_frame;
    uint8_t *host = malloc(need), *back = malloc(need);
    OK(omx_video_frames(v, times, 4, host, (int64_t)need));
    CHECK(memcmp(host, host + 2 * one_frame, one_frame) == 0, "the same time gives the same frame");
    int varied = 0;
    for (size_t i = 1; i < one_frame && !varied; i++) varied = host[i] != host[0];
    CHECK(varied, "a frame is not one flat colour");
    CHECK(memcmp(host, host + one_frame, one_frame) != 0, "0 s and the middle differ");

    /* frame errors */
    double nan_t = NAN, late = dur + 1.0, neg = -1.0;
    FAILS(omx_video_frames(v, &nan_t, 1, host, (int64_t)need), OMX_E_ARG, "NaN");
    FAILS(omx_video_frames(v, &late, 1, host, (int64_t)need), OMX_E_ARG, "past the end");
    FAILS(omx_video_frames(v, times, 0, host, (int64_t)need), OMX_E_ARG, "times");
    FAILS(omx_video_frames(v, NULL, 1, host, (int64_t)need), OMX_E_ARG, "times");
    FAILS(omx_video_frames(v, times, 4, host, (int64_t)need - 1), OMX_E_ARG, "needed");
    FAILS(omx_video_frames(v, times, 4, NULL, (int64_t)need), OMX_E_ARG, "NULL");
    /* sizes are checked before anything is decoded or allocated: no device allocation is tried, nothing printed */
    int64_t huge = (int64_t)1 << 20;
    double *zeros = calloc((size_t)huge, sizeof(double));
    CHECK(zeros != NULL, "calloc");
    FAILS(omx_video_frames(v, zeros, huge, host, 16), OMX_E_ARG, "16 bytes");
    BUDGET(omx_video_frames(v, zeros, huge, host, INT64_MAX), huge, "of device memory");
    BUDGET(omx_video_frames_device(v, zeros, huge, &fr), huge, "ask for fewer frames");
    CHECK(fr == NULL, "out cleared");
    free(zeros);
    OK(omx_video_frames(v, &neg, 1, back, (int64_t)need));            /* before the first frame: the first */
    CHECK(memcmp(back, host, one_frame) == 0, "a negative time shows the first frame");
    printf("ok video: frames at times, and their errors\n");
    test_resized(bytes, size, scratch, times, host, w, h);
    free(bytes);

    /* the device path: same bytes, a device pointer, valid after the video is freed */
    OK(omx_video_frames_device(v, times, 4, &fr));
    CHECK(fr != NULL, "frames handle");
    OK(omx_frames_shape(fr, shape));
    CHECK(shape[0] == 4 && shape[1] == 3 && shape[2] == h && shape[3] == w, "shape");
    FAILS(omx_frames_shape(fr, NULL), OMX_E_ARG, "NULL");
    CHECK(omx_frames_device_ptr(fr) != 0, "a device pointer");
    CHECK(omx_frames_device_id(fr) == 0, "device 0");
    FAILS(omx_video_frames_device(v, &late, 1, &fr), OMX_E_ARG, "past the end");
    CHECK(fr == NULL, "out cleared on failure");
    OK(omx_video_frames_device(v, times, 4, &fr));
    omx_video_free(v);                                                 /* the frames outlive their video */
    memset(back, 0, need);
    FAILS(omx_frames_copy_to_host(fr, back, (int64_t)need - 1), OMX_E_ARG, "needed");
    OK(omx_frames_copy_to_host(fr, back, (int64_t)need));
    CHECK(memcmp(back, host, need) == 0, "device frames equal the host copy");
    omx_frames_free(fr);
    printf("ok video: device frames equal the host frames and outlive the video\n");

    /* a second session on the same file, many frames, reopened */
    OK(omx_video_open(mp4, &v));
    int n = nf < 64 ? (int)nf : 64;
    double *many = malloc(sizeof(double) * n);
    for (int i = 0; i < n; i++) many[i] = dur * (n - 1 - i) / n;      /* backwards: seeks */
    uint8_t *lots = malloc((size_t)n * one_frame);
    OK(omx_video_frames(v, many, n, lots, (int64_t)((size_t)n * one_frame)));
    CHECK(memcmp(lots + (size_t)(n - 1) * one_frame, host, one_frame) == 0, "the last asked (0 s) equals the first frame");
    omx_video_free(v);
    free(many);
    free(lots);
    free(host);
    free(back);
    printf("ok video: %d frames backwards on a new session\n", n);
}

/* ---- LeRobot datasets and SQL results (F-227) ---------------------------------------------------------------------- */

static int64_t column_of(omx_result *r, const char *name) {
    char buf[512];
    for (int64_t c = 0; c < omx_result_columns(r); c++) {
        int64_t need = omx_result_column_name(r, c, buf, sizeof buf);
        CHECK(need > 0 && need <= (int64_t)sizeof buf, "column name size %lld", (long long)need);
        if (strcmp(buf, name) == 0) return c;
    }
    return -1;
}

static void make_dir(const char *path) {
    char cmd[4200];
    snprintf(cmd, sizeof cmd, "mkdir -p '%s'", path);
    CHECK(system(cmd) == 0, "mkdir %s", path);
}

/* F-227 review: a folder built from SO-100's files, info.json written here. `video_path` NULL: the real template. Each file is a hard
   link to the cached file (a copy across filesystems), so it is inside the copy: a symbolic link to the cache would be a file outside
   the dataset folder, which open refuses (F-227 S1, tested below). */
static void place(const char *src, const char *dst) {
    char cmd[9000];
    snprintf(cmd, sizeof cmd, "rm -f '%s' && { ln \"$(realpath '%s')\" '%s' 2>/dev/null || cp -L '%s' '%s'; }", dst, src, dst, src, dst);
    CHECK(system(cmd) == 0, "place %s", dst);
}

static void link_to(const char *target, const char *at) {
    char cmd[9000];
    snprintf(cmd, sizeof cmd, "rm -f '%s' && mkdir -p \"$(dirname '%s')\" && ln -s \"$(realpath '%s')\" '%s'", at, at, target, at);
    CHECK(system(cmd) == 0, "link %s", at);
}

static void make_copy(const char *root, const char *dst, const char *video_path, const char *robot, int link_videos_dir) {
    char path[4200], cmd[9000], a[4200], b[4200];
    snprintf(cmd, sizeof cmd, "rm -rf '%s' && mkdir -p '%s/meta/episodes/chunk-000' '%s/data/chunk-000'", dst, dst, dst);
    CHECK(system(cmd) == 0, "copy %s", dst);
    const char *files[] = {"meta/tasks.parquet", "meta/episodes/chunk-000/file-000.parquet", "data/chunk-000/file-000.parquet"};
    for (int i = 0; i < 3; i++) {
        snprintf(a, sizeof a, "%s/%s", root, files[i]);
        snprintf(b, sizeof b, "%s/%s", dst, files[i]);
        place(a, b);
    }
    if (link_videos_dir) {                                   /* videos/ a link to a folder outside the copy */
        snprintf(cmd, sizeof cmd, "ln -s \"$(realpath '%s/videos')\" '%s/videos'", root, dst);
        CHECK(system(cmd) == 0, "link videos");
    }
    char json[2048];
    snprintf(json, sizeof json,
             "{\"codebase_version\": \"v3.0\", \"robot_type\": \"%s\", \"fps\": 30, \"total_episodes\": 50, \"total_frames\": 19631, "
             "\"video_path\": \"%s\", \"features\": {\"observation.images.top\": {\"dtype\": \"video\", \"shape\": [480, 640, 3]}}}",
             robot, video_path ? video_path : "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4");
    snprintf(path, sizeof path, "%s/meta/info.json", dst);
    write_file(path, json, strlen(json));
}

static void test_broken_datasets(const char *root, const char *scratch, const char *other_mp4) {
    char dst[4096], path[4200], cmd[9000], a[4200], b[4200];
    omx_dataset *d = NULL;
    snprintf(dst, sizeof dst, "%s/broken", scratch);
    make_copy(root, dst, "../../outside/{video_key}/x.mp4", "so100", 0);
    FAILS(omx_dataset_open(dst, &d), OMX_E_FORMAT, "`..` part");
    CHECK(d == NULL, "out cleared");
    make_copy(root, dst, "/etc/{video_key}.mp4", "so100", 0);
    FAILS(omx_dataset_open(dst, &d), OMX_E_FORMAT, "is absolute");
    make_copy(root, dst, NULL, "so\\u0000100", 0);
    FAILS(omx_dataset_open(dst, &d), OMX_E_FORMAT, "\\u0000");
    /* a link back up inside data/: not entered (it read the same file 41 times); videos/ a link outside: frames refused */
    make_copy(root, dst, NULL, "so100", 1);
    snprintf(cmd, sizeof cmd, "ln -s '%s/data' '%s/data/chunk-000/loop'", dst, dst);
    CHECK(system(cmd) == 0, "loop link");
    OK(omx_dataset_open(dst, &d));
    CHECK(omx_dataset_frame_count(d) == 19631, "a folder link is not followed: %lld frames", (long long)omx_dataset_frame_count(d));
    const char *robot = omx_dataset_robot(d);
    CHECK(robot == omx_dataset_robot(d) && omx_dataset_camera(d, 0) == omx_dataset_camera(d, 0), "one C string per value");
    CHECK(omx_dataset_decoders_open(d) == 0 && omx_dataset_decoders_open(NULL) == OMX_E_HANDLE, "no decoder before frames");
    int64_t ep0 = 0, hw[2];
    double t0 = 0;
    uint8_t one;
    FAILS(omx_dataset_frames(d, "observation.images.top", &ep0, &t0, 1, &one, 1), OMX_E_FORMAT, "outside the dataset folder");
    FAILS(omx_dataset_frame_size(d, "observation.images.top", 0, hw), OMX_E_FORMAT, "outside the dataset folder");
    CHECK(omx_dataset_decoders_open(d) == 0, "nothing opened outside the folder");
    FAILS(omx_dataset_sql(d, "SELEC nonsense", NULL, NULL, 0, &(omx_result *){NULL}), OMX_E_ARG, "SQL error at line 1");
    omx_dataset_free(d);

    /* F-227 S1: a file that is itself a link must resolve inside the folder: a Parquet linked to the cached original (outside the copy) is
       refused at open, a link inside the copy is read, and a video file linked to another dataset's MP4 is refused before NVDEC */
    const char *pq[] = {"meta/tasks.parquet", "meta/episodes/chunk-000/file-000.parquet", "data/chunk-000/file-000.parquet"};
    for (int i = 0; i < 3; i++) {
        make_copy(root, dst, NULL, "so100", 0);
        snprintf(a, sizeof a, "%s/%s", root, pq[i]);
        snprintf(b, sizeof b, "%s/%s", dst, pq[i]);
        link_to(a, b);
        FAILS(omx_dataset_open(dst, &d), OMX_E_FORMAT, "is outside the dataset folder");
        CHECK(d == NULL && strstr(omx_last_error(), pq[i]) != NULL, "the refusal names %s: %s", pq[i], omx_last_error());
    }
    make_copy(root, dst, NULL, "so100", 0);
    snprintf(a, sizeof a, "%s/data/chunk-000/file-000.parquet", root);
    snprintf(b, sizeof b, "%s/store.parquet", dst);
    place(a, b);
    snprintf(a, sizeof a, "%s/data/chunk-000/file-000.parquet", dst);
    link_to(b, a);
    OK(omx_dataset_open(dst, &d));
    CHECK(omx_dataset_frame_count(d) == 19631, "a link inside the folder is read");
    omx_dataset_free(d);
    if (strcmp(other_mp4, "-") != 0) {
        snprintf(b, sizeof b, "%s/videos/observation.images.top/chunk-000/file-000.mp4", dst);
        link_to(other_mp4, b);
        OK(omx_dataset_open(dst, &d));                      /* open reads no video */
        FAILS(omx_dataset_frames(d, "observation.images.top", &ep0, &t0, 1, &one, 1), OMX_E_FORMAT, "is outside the dataset folder");
        FAILS(omx_dataset_frame_size(d, "observation.images.top", 0, hw), OMX_E_FORMAT, "is outside the dataset folder");
        CHECK(omx_dataset_decoders_open(d) == 0, "no decoder opened on another dataset's MP4");
        omx_dataset_free(d);
    }
    FAILS(omx_dataset_open("/", &d), OMX_E_FORMAT, "root folder");
    CHECK(d == NULL, "out cleared");
    snprintf(path, sizeof path, "rm -rf '%s'", dst);
    CHECK(system(path) == 0, "clean up");
    printf("ok dataset: paths out of the folder, a NUL, a folder link loop, one C string per value\n");
    printf("ok dataset: files linked outside the folder, another dataset's MP4, a root of /\n");
}

static void test_dataset(const char *root, const char *scratch, const char *other_mp4) {
    char path[4096];
    omx_dataset *d = (omx_dataset *)1;
    snprintf(path, sizeof path, "%s/no-such-dataset", scratch);
    FAILS(omx_dataset_open(path, &d), OMX_E_IO, "not a folder");
    CHECK(d == NULL, "out cleared");
    FAILS(omx_dataset_open(NULL, &d), OMX_E_ARG, "NULL");
    FAILS(omx_dataset_open(path, NULL), OMX_E_ARG, "NULL");
    FAILS(omx_dataset_open(scratch, &d), OMX_E_IO, "meta/info.json");            /* a folder with no info.json: a missing file (F-234 review) */
    snprintf(path, sizeof path, "%s/old/meta", scratch);
    make_dir(path);
    snprintf(path, sizeof path, "%s/old/meta/info.json", scratch);
    { const char *j = "{\"codebase_version\": \"v2.1\", \"fps\": 30}"; write_file(path, j, strlen(j)); }
    snprintf(path, sizeof path, "%s/old", scratch);
    FAILS(omx_dataset_open(path, &d), OMX_E_UNSUPPORTED, "not v3");
    snprintf(path, sizeof path, "%s/old/meta/info.json", scratch);
    { const char *j = "{\"codebase_version\": \"v3.0\", \"fps\": "; write_file(path, j, strlen(j)); }
    snprintf(path, sizeof path, "%s/old", scratch);
    FAILS(omx_dataset_open(path, &d), OMX_E_FORMAT, "JSON");
    CHECK(d == NULL, "out cleared");
    CHECK(omx_dataset_episodes(NULL) == OMX_E_HANDLE && omx_dataset_frame_count(NULL) == OMX_E_HANDLE &&
          omx_dataset_camera_count(NULL) == OMX_E_HANDLE && omx_dataset_fps(NULL) == -1.0 && omx_dataset_robot(NULL) == NULL &&
          omx_dataset_camera(NULL, 0) == NULL, "NULL dataset getters");
    omx_result *r = (omx_result *)1;
    FAILS(omx_dataset_sql(NULL, "SELECT 1", NULL, NULL, 0, &r), OMX_E_HANDLE, "NULL handle");
    CHECK(r == NULL, "out cleared");
    FAILS(omx_dataset_table(NULL, "frames", &r), OMX_E_HANDLE, "NULL handle");
    CHECK(omx_result_rows(NULL) == OMX_E_HANDLE && omx_result_columns(NULL) == OMX_E_HANDLE &&
          omx_result_column_kind(NULL, 0) == OMX_E_HANDLE && omx_result_word(NULL, 0, 0) == NULL, "NULL result getters");
    int64_t ep0 = 0;
    double t0 = 0;
    uint8_t one;
    FAILS(omx_dataset_frames(NULL, "cam", &ep0, &t0, 1, &one, 1), OMX_E_HANDLE, "NULL handle");
    omx_dataset_free(NULL);
    omx_result_free(NULL);
    printf("ok dataset: missing folder, not a dataset, v2, broken info.json, NULL arguments\n");
    if (strcmp(root, "-") == 0) {
        printf("ok dataset: no LeRobot dataset given, the rest skipped\n");
        return;
    }

    test_broken_datasets(root, scratch, other_mp4);
    OK(omx_dataset_open(root, &d));
    CHECK(omx_dataset_episodes(d) == 50 && omx_dataset_frame_count(d) == 19631, "SO-100 pick-place: 50 episodes, 19,631 frames");
    CHECK(omx_dataset_fps(d) == 30.0 && strcmp(omx_dataset_robot(d), "so100") == 0, "fps and robot");
    CHECK(omx_dataset_camera_count(d) == 2 && strcmp(omx_dataset_camera(d, 0), "observation.images.top") == 0 &&
          strcmp(omx_dataset_camera(d, 1), "observation.images.wrist") == 0, "cameras in info.json's order");
    CHECK(omx_dataset_camera(d, 2) == NULL && strstr(omx_last_error(), "camera 2 of 2") != NULL, "a camera past the end");

    /* SQL: per task, typed columns */
    OK(omx_dataset_sql(d, "SELECT task, count(*) AS n, sum(length) AS frames, avg(seconds) AS s FROM episodes GROUP BY task", NULL, NULL, 0, &r));
    CHECK(omx_result_columns(r) == 4 && omx_result_rows(r) == 1, "one task");
    CHECK(omx_result_column_kind(r, 0) == OMX_KIND_TEXT && omx_result_column_kind(r, 1) == OMX_KIND_INT &&
          omx_result_column_kind(r, 3) == OMX_KIND_FLOAT, "kinds");
    int64_t code = -1, n = 0, frames = 0;
    OK(omx_result_int64(r, 0, &code, 1));
    OK(omx_result_int64(r, 1, &n, 1));
    OK(omx_result_int64(r, 2, &frames, 1));
    CHECK(n == 50 && frames == 19631 && omx_result_word_count(r, 0) >= 1, "counts");
    char task[512];
    const char *w0 = omx_result_word(r, 0, code);
    CHECK(w0 != NULL && strlen(w0) > 0 && strlen(w0) < sizeof task, "the task's text");
    snprintf(task, sizeof task, "%s", w0);             /* the word lives until omx_result_free */
    double secs = 0;
    OK(omx_result_float64(r, 3, &secs, 1));
    CHECK(fabs(secs - 19631.0 / 30.0 / 50.0) < 1e-9, "avg(seconds) %f", secs);
    FAILS(omx_result_int64(r, 3, &n, 1), OMX_E_ARG, "omx_result_float64");
    FAILS(omx_result_float64(r, 1, &secs, 1), OMX_E_ARG, "not FLOAT");
    FAILS(omx_result_int64(r, 7, &n, 1), OMX_E_ARG, "column 7 of 4");
    FAILS(omx_result_int64(r, 1, &n, 0), OMX_E_ARG, "holds 0 values");
    CHECK(omx_result_word(r, 0, 99) == NULL && strstr(omx_last_error(), "code 99") != NULL, "a word past the dictionary");
    CHECK(omx_result_column_name(r, 1, NULL, 0) == 2, "the name's size with its NUL");
    omx_result_free(r);
    FAILS(omx_dataset_sql(d, "SELEC nonsense", NULL, NULL, 0, &r), OMX_E_ARG, "");
    CHECK(r == NULL && strlen(omx_last_error()) > 0, "a bad query: out cleared, a message");
    FAILS(omx_dataset_sql(d, "SELECT nope FROM frames", NULL, NULL, 0, &r), OMX_E_ARG, "nope");

    /* a join and the frames table */
    OK(omx_dataset_sql(d, "SELECT count(*) AS n FROM frames f JOIN episodes e ON f.episode_index = e.episode_index WHERE e.length > 0", NULL, NULL, 0, &r));
    OK(omx_result_int64(r, 0, &n, 1));
    CHECK(n == 19631, "the join keeps every frame: %lld", (long long)n);
    omx_result_free(r);
    OK(omx_dataset_table(d, "frames", &r));
    CHECK(omx_result_rows(r) == 19631, "the frames table");
    int64_t sc = column_of(r, "observation.state");
    CHECK(sc >= 0 && omx_result_column_kind(r, sc) == OMX_KIND_VECTOR && omx_result_column_dim(r, sc) == 6, "state is VECTOR(6)");
    float *state = malloc(sizeof(float) * 19631 * 6);
    FAILS(omx_result_vectors(r, sc, state, 19631 * 6 - 1), OMX_E_ARG, "needed");
    OK(omx_result_vectors(r, sc, state, 19631 * 6));
    uint8_t *valid = malloc(19631);
    OK(omx_result_valid(r, sc, valid, 19631));
    CHECK(valid[0] == 1 && valid[19630] == 1, "no NULL states");
    int64_t fc = column_of(r, "observation.images.top.file");
    CHECK(fc >= 0 && omx_result_column_kind(r, fc) == OMX_KIND_TEXT, "the reference column");
    int64_t fcode = -1;
    int64_t *codes = malloc(sizeof(int64_t) * 19631);
    OK(omx_result_int64(r, fc, codes, 19631));
    fcode = codes[0];
    CHECK(strstr(omx_result_word(r, fc, fcode), "videos/observation.images.top/chunk-000/file-000.mp4") != NULL, "the MP4 path");
    omx_result_free(r);
    FAILS(omx_dataset_table(d, "nope", &r), OMX_E_ARG, "no table `nope`");

    /* nearest-k over the state, a parameter */
    int64_t len6 = 6;
    OK(omx_dataset_sql(d, "SELECT \"index\", dot(\"observation.state\", ?) AS s FROM frames ORDER BY s DESC LIMIT 5", state + 6 * 100, &len6, 1, &r));
    CHECK(omx_result_rows(r) == 5, "k rows");
    double best[5];
    int64_t ids[5];
    OK(omx_result_float64(r, 1, best, 5));
    OK(omx_result_int64(r, 0, ids, 5));
    double self = 0;
    for (int k = 0; k < 6; k++) self += (double)state[600 + k] * state[600 + k];
    for (int k = 1; k < 5; k++) CHECK(best[k] <= best[k - 1], "best first");
    CHECK(best[0] >= (float)self - 1e-3 * fabs(self), "the best scores at least the row's own %f %f", best[0], self);
    omx_result_free(r);
    int64_t len5 = 5;
    FAILS(omx_dataset_sql(d, "SELECT \"index\", dot(\"observation.state\", ?) AS s FROM frames ORDER BY s DESC LIMIT 5", state, &len5, 1, &r), OMX_E_ARG, "");
    FAILS(omx_dataset_sql(d, "SELECT 1", state, NULL, 1, &r), OMX_E_ARG, "parameters");
    printf("ok dataset: SQL per task, a join, the frames table, nearest-k over the state (%s)\n", task);

    /* frames */
    if (!omx_nvdec_available()) {
        /* F-240: without NVDEC the frames come from a CPU decoder plugin when one is registered (dav1d), else OMX_E_NO_GPU */
        if (omx_plugin_find(OMX_PLUGIN_DECODER, "dav1d") != NULL)
            FAILS(omx_dataset_frames(d, "observation.images.top", &ep0, &t0, 1, &one, 1), OMX_E_ARG, "needed");
        else
            FAILS(omx_dataset_frames(d, "observation.images.top", &ep0, &t0, 1, &one, 1), OMX_E_NO_GPU, "NVDEC");
        omx_dataset_free(d);
        free(state); free(valid); free(codes);
        printf("ok dataset: no NVDEC, frames say so\n");
        return;
    }
    int64_t hw[2];
    OK(omx_dataset_frame_size(d, "observation.images.top", 0, hw));
    CHECK(hw[0] == 480 && hw[1] == 640, "480 x 640");
    int64_t eps[3] = {0, 17, 49};
    double ts[3] = {0.0, 1.0, 2.0};
    size_t fb = (size_t)(3 * hw[0] * hw[1]);
    uint8_t *host = malloc(3 * fb);
    FAILS(omx_dataset_frames(d, "observation.images.top", eps, ts, 3, host, (int64_t)(3 * fb - 1)), OMX_E_ARG, "needed");
    FAILS(omx_dataset_frames(d, "nope", eps, ts, 3, host, (int64_t)(3 * fb)), OMX_E_ARG, "no camera `nope`");
    int64_t bad_ep[1] = {9999};
    FAILS(omx_dataset_frames(d, "observation.images.top", bad_ep, ts, 1, host, (int64_t)fb), OMX_E_ARG, "no episode 9999");
    double nan_t[1] = {NAN};
    FAILS(omx_dataset_frames(d, "observation.images.top", eps, nan_t, 1, host, (int64_t)fb), OMX_E_ARG, "NaN");
    FAILS(omx_dataset_frames(d, "observation.images.top", eps, ts, 0, host, (int64_t)fb), OMX_E_ARG, "1 .. 1,048,576");
    OK(omx_dataset_frames(d, "observation.images.top", eps, ts, 3, host, (int64_t)(3 * fb)));
    double mean = 0;
    for (size_t i = 0; i < 3 * fb; i++) mean += host[i];
    CHECK(mean / (3.0 * fb) > 5.0, "pictures, not black");
    omx_frames *fr = NULL;
    OK(omx_dataset_frames_device(d, "observation.images.top", eps, ts, 3, &fr));
    int64_t shape[4];
    OK(omx_frames_shape(fr, shape));
    CHECK(shape[0] == 3 && shape[1] == 3 && shape[2] == hw[0] && shape[3] == hw[1], "device frames' shape");
    uint8_t *back = malloc(3 * fb);
    OK(omx_frames_copy_to_host(fr, back, (int64_t)(3 * fb)));
    CHECK(memcmp(back, host, 3 * fb) == 0, "device frames equal the host frames");
    omx_frames_free(fr);
    setenv("MXFRAME_GPU_MEM_BUDGET", "1000000", 1);              /* a 1 MB device: 3 frames of 640x480 do not fit */
    BUDGET(omx_dataset_frames(d, "observation.images.top", eps, ts, 3, host, (int64_t)(3 * fb)), 3, "ask for fewer frames");
    unsetenv("MXFRAME_GPU_MEM_BUDGET");
    omx_dataset_free(d);                                          /* the decoders it kept go with it */
    free(state); free(valid); free(codes); free(host); free(back);
    printf("ok dataset: frames over three episodes, host and device equal, refusals\n");
}

/* ---- export (F-229) ------------------------------------------------------------------------------------------------ */

static int exists_path(const char *p) {
    FILE *f = fopen(p, "r");
    if (f) fclose(f);
    return f != NULL;
}

/* F-229 review: the whole file's bytes (malloc'd; *n its size), NULL when it cannot be read */
static unsigned char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(len > 0 ? (size_t)len : 1);
    *n = fread(b, 1, (size_t)len, f);
    fclose(f);
    return b;
}

/* F-229 review: a copy of SO-100 (make_copy, plus the top camera's MP4 hard-linked and meta/stats.json copied byte for byte, so a
   regression cannot write into the Hugging Face cache) whose info.json names these video and data templates */
static void make_probe(const char *root, const char *dst, const char *video_path, const char *data_path) {
    char cmd[9000], a[4200], b[4200], json[2048];
    make_copy(root, dst, video_path, "so100", 0);
    snprintf(a, sizeof a, "%s/videos/observation.images.top/chunk-000/file-000.mp4", root);
    snprintf(b, sizeof b, "%s/videos/observation.images.top/chunk-000", dst);
    make_dir(b);
    snprintf(b, sizeof b, "%s/videos/observation.images.top/chunk-000/file-000.mp4", dst);
    place(a, b);
    snprintf(cmd, sizeof cmd, "cp -L '%s/meta/stats.json' '%s/meta/stats.json'", root, dst);
    CHECK(system(cmd) == 0, "copy stats.json");
    snprintf(json, sizeof json,
             "{\"codebase_version\": \"v3.0\", \"robot_type\": \"so100\", \"fps\": 30, \"total_episodes\": 50, \"total_frames\": 19631, "
             "\"video_path\": \"%s\", \"data_path\": \"%s\", \"features\": {\"observation.images.top\": {\"dtype\": \"video\", \"shape\": [480, 640, 3]}}}",
             video_path, data_path);
    snprintf(a, sizeof a, "%s/meta/info.json", dst);
    write_file(a, json, strlen(json));
}

static void test_export_paths(const char *root, const char *scratch) {
    char src[4096], out[4096], path[4200];
    const char *vid = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4";
    const char *dat = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet";
    const char *videos[] = {"meta/stats.json", vid, vid};
    const char *datas[] = {dat, "videos/observation.images.top/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4", "meta/info.parquet"};
    const char *words[] = {"not a .mp4 file", "not a .parquet file", "under meta/"};
    int64_t eps[1] = {0};
    for (int i = 0; i < 3; i++) {
        snprintf(src, sizeof src, "%s/probe_%d", scratch, i);
        make_probe(root, src, videos[i], datas[i]);
        snprintf(path, sizeof path, "%s/meta/stats.json", src);
        size_t n0 = 0, n1 = 0;
        unsigned char *before = slurp(path, &n0);
        omx_dataset *d = NULL;
        OK(omx_dataset_open(src, &d));
        snprintf(out, sizeof out, "%s/probe_out_%d", scratch, i);
        FAILS(omx_dataset_export(d, eps, 1, out), OMX_E_ARG, words[i]);
        CHECK(!exists_path(out), "a refused export writes nothing");
        unsigned char *after = slurp(path, &n1);
        CHECK(before && after && n0 == n1 && memcmp(before, after, n0) == 0, "the source's meta/stats.json unchanged (probe %d)", i);
        free(before); free(after);
        omx_dataset_free(d);
    }
    /* an error mid-write (the data file's folder is the camera's MP4, written first): OMX_E_IO, and nothing of the export is left */
    snprintf(src, sizeof src, "%s/probe_mid", scratch);
    make_probe(root, src, vid, "videos/observation.images.top/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4/d.parquet");
    omx_dataset *d = NULL;
    OK(omx_dataset_open(src, &d));
    snprintf(out, sizeof out, "%s/probe_mid_out/x", scratch);
    FAILS(omx_dataset_export(d, eps, 1, out), OMX_E_IO, "export: ");
    snprintf(out, sizeof out, "%s/probe_mid_out", scratch);
    CHECK(!exists_path(out), "a failed export leaves no folder it made");
    omx_dataset_free(d);
    printf("ok export: paths that are not the export's own refused, the source unchanged; a failed export removes what it wrote\n");
}

static void test_export(const char *root, const char *scratch) {
    char out[2048], path[4096];
    int64_t eps[3] = {31, 4, 17};
    FAILS(omx_dataset_export(NULL, eps, 3, "x"), OMX_E_HANDLE, "NULL handle");
    FAILS(omx_dataset_export_moments(NULL, eps, NULL, NULL, 1, "x"), OMX_E_HANDLE, "NULL handle");
    if (strcmp(root, "-") == 0) {
        printf("ok export: no dataset given, NULL handle refused\n");
        return;
    }
    omx_dataset *d = NULL;
    OK(omx_dataset_open(root, &d));
    snprintf(out, sizeof out, "%s/export_c", scratch);
    FAILS(omx_dataset_export(d, eps, 3, NULL), OMX_E_ARG, "out_dir is NULL");
    FAILS(omx_dataset_export(d, NULL, 3, out), OMX_E_ARG, "episodes is NULL");
    FAILS(omx_dataset_export(d, eps, 0, out), OMX_E_ARG, "n is 0");
    int64_t dup[2] = {4, 4}, unknown[1] = {9999};
    FAILS(omx_dataset_export(d, dup, 2, out), OMX_E_ARG, "listed twice");
    FAILS(omx_dataset_export(d, unknown, 1, out), OMX_E_ARG, "no episode 9999");
    snprintf(path, sizeof path, "%s/meta/inside", root);
    FAILS(omx_dataset_export(d, eps, 3, path), OMX_E_ARG, "inside the dataset");
    snprintf(path, sizeof path, "%s/meta/info.json", out);
    CHECK(!exists_path(out), "a refused export writes nothing");
    OK(omx_dataset_export(d, eps, 3, out));
    CHECK(exists_path(path), "meta/info.json written");
    FAILS(omx_dataset_export(d, eps, 3, out), OMX_E_ARG, "not empty");
    omx_dataset *e = NULL;
    OK(omx_dataset_open(out, &e));
    CHECK(omx_dataset_episodes(e) == 3 && omx_dataset_camera_count(e) == 2 && omx_dataset_fps(e) == 30.0, "the export opens: 3 episodes");
    omx_dataset_free(e);
    double t0[2] = {1.0, 0.5}, t1[2] = {3.0, 2.0}, nan_t[1] = {NAN};
    int64_t mep[2] = {4, 17};
    snprintf(out, sizeof out, "%s/export_c_moments", scratch);
    FAILS(omx_dataset_export_moments(d, mep, t0, NULL, 2, out), OMX_E_ARG, "must not be NULL");
    FAILS(omx_dataset_export_moments(d, mep, t1, t0, 1, out), OMX_E_ARG, "t1 must be after t0");
    FAILS(omx_dataset_export_moments(d, mep, nan_t, t1, 1, out), OMX_E_ARG, "NaN");
    CHECK(!exists_path(out), "a refused export writes nothing");
    OK(omx_dataset_export_moments(d, mep, t0, t1, 2, out));
    OK(omx_dataset_open(out, &e));
    CHECK(omx_dataset_episodes(e) == 2 && omx_dataset_frame_count(e) == 60 + 45, "two ranges: 60 + 45 frames, got %lld",
          (long long)omx_dataset_frame_count(e));
    omx_dataset_free(e);
    omx_dataset_free(d);
    printf("ok export: episodes and moments written and opened again, refusals\n");
    test_export_paths(root, scratch);
}

/* ---- tables through the Arrow C Data Interface (F-235) ---------------------------------------------------------------
 * The structs come from the header alone (no nanoarrow, no Arrow library): their layout is the spec's. */
_Static_assert(sizeof(struct ArrowSchema) == 72 && offsetof(struct ArrowSchema, dictionary) == 48 &&
               offsetof(struct ArrowSchema, release) == 56 && offsetof(struct ArrowSchema, private_data) == 64, "ArrowSchema");
_Static_assert(sizeof(struct ArrowArray) == 80 && offsetof(struct ArrowArray, buffers) == 40 &&
               offsetof(struct ArrowArray, release) == 64 && offsetof(struct ArrowArray, private_data) == 72, "ArrowArray");
_Static_assert(sizeof(struct ArrowArrayStream) == 40 && offsetof(struct ArrowArrayStream, release) == 24, "ArrowArrayStream");

static int64_t arrow_child(const struct ArrowSchema *s, const char *name) {
    for (int64_t i = 0; i < s->n_children; i++)
        if (strcmp(s->children[i]->name, name) == 0) return i;
    return -1;
}

static int arrow_valid(const struct ArrowArray *a, int64_t i) {
    const uint8_t *m = (const uint8_t *)a->buffers[0];
    return m == NULL || ((m[(a->offset + i) >> 3] >> ((a->offset + i) & 7)) & 1);
}

static void test_arrow(const char *root) {
    struct ArrowSchema sch;
    struct ArrowArray arr;
    struct ArrowArrayStream st;
    sch.release = (void (*)(struct ArrowSchema *))1;      /* garbage in: a failed call must leave the outputs released */
    arr.release = (void (*)(struct ArrowArray *))1;
    st.release = (void (*)(struct ArrowArrayStream *))1;
    FAILS(omx_result_arrow(NULL, &sch, &arr), OMX_E_HANDLE, "NULL handle");
    CHECK(sch.release == NULL && arr.release == NULL, "outputs released after a failure");
    FAILS(omx_result_arrow(NULL, NULL, NULL), OMX_E_ARG, "both NULL");
    FAILS(omx_result_arrow_stream(NULL, 0, &st), OMX_E_HANDLE, "NULL handle");
    CHECK(st.release == NULL, "stream released after a failure");
    FAILS(omx_result_arrow_stream(NULL, 0, NULL), OMX_E_ARG, "out is NULL");
    FAILS(omx_dataset_table_arrow(NULL, "frames", &sch, NULL), OMX_E_HANDLE, "NULL handle");
    FAILS(omx_dataset_table_arrow_stream(NULL, "frames", 0, &st), OMX_E_HANDLE, "NULL handle");
    CHECK(omx_result_column_data(NULL, 0) == NULL, "column data of NULL");
    if (strcmp(root, "-") == 0) {
        printf("ok arrow: no dataset given, NULL arguments refused, struct layouts\n");
        return;
    }
    omx_dataset *d = NULL;
    omx_result *r = NULL;
    OK(omx_dataset_open(root, &d));
    FAILS(omx_dataset_table_arrow(d, "nope", &sch, &arr), OMX_E_ARG, "no table `nope`");
    FAILS(omx_dataset_table_arrow_stream(d, "frames", -1, &st), OMX_E_ARG, "chunk_rows is -1");

    /* the frames table: zero copy, alive after the result and the dataset are freed */
    OK(omx_dataset_table(d, "frames", &r));
    int64_t sc = column_of(r, "observation.state"), ic = column_of(r, "index");
    const float *engine_state = omx_result_column_data(r, sc);
    const int64_t *engine_index = omx_result_column_data(r, ic);
    float *want = malloc(sizeof(float) * 19631 * 6);
    OK(omx_result_vectors(r, sc, want, 19631 * 6));
    OK(omx_result_arrow(r, &sch, &arr));
    FAILS(omx_result_column_data(r, 99) == NULL ? OMX_E_ARG : OMX_OK, OMX_E_ARG, "column 99");
    omx_result_free(r);
    omx_dataset_free(d);
    CHECK(strcmp(sch.format, "+s") == 0 && sch.n_children == arr.n_children && arr.length == 19631 && arr.n_buffers == 1,
          "a struct array of the columns");
    int64_t s_at = arrow_child(&sch, "observation.state"), i_at = arrow_child(&sch, "index"), f_at = arrow_child(&sch, "observation.images.top.file");
    CHECK(s_at == sc && i_at == ic && f_at >= 0, "children in column order");
    const struct ArrowSchema *ss = sch.children[s_at];
    const struct ArrowArray *sa = arr.children[s_at];
    CHECK(strcmp(ss->format, "+w:6") == 0 && ss->n_children == 1 && strcmp(ss->children[0]->format, "f") == 0 &&
          (ss->flags & ARROW_FLAG_NULLABLE), "state: fixed_size_list<float32, 6>");
    CHECK(sa->n_children == 1 && sa->children[0]->length == 19631 * 6 && sa->children[0]->buffers[1] == (const void *)engine_state,
          "state's floats are the engine's buffer (zero copy)");
    CHECK(memcmp(sa->children[0]->buffers[1], want, sizeof(float) * 19631 * 6) == 0, "state readable after both frees");
    CHECK(strcmp(sch.children[i_at]->format, "l") == 0 && arr.children[i_at]->buffers[1] == (const void *)engine_index &&
          arr.children[i_at]->null_count == 0 && arr.children[i_at]->buffers[0] == NULL, "index: int64, zero copy, no bitmap");
    const struct ArrowSchema *fs = sch.children[f_at];
    const struct ArrowArray *fa = arr.children[f_at];
    CHECK(strcmp(fs->format, "l") == 0 && fs->dictionary != NULL && strcmp(fs->dictionary->format, "u") == 0 &&
          fa->dictionary != NULL && fa->dictionary->length >= 1, "a TEXT column: dictionary<int64, utf8>");
    const int32_t *offs = (const int32_t *)fa->dictionary->buffers[1];
    const char *bytes = (const char *)fa->dictionary->buffers[2];
    int64_t code0 = ((const int64_t *)fa->buffers[1])[0];
    CHECK(offs[code0 + 1] - offs[code0] > 4 && memcmp(bytes + offs[code0 + 1] - 4, ".mp4", 4) == 0, "the first row's file is an .mp4");
    /* move a child out (the spec's rule), release the parent first, the child still reads */
    struct ArrowArray moved = *arr.children[s_at];
    arr.children[s_at]->release = NULL;
    arr.release(&arr);
    CHECK(arr.release == NULL, "the parent released");
    arr.release = NULL;
    CHECK(memcmp(moved.children[0]->buffers[1], want, sizeof(float) * 19631 * 6) == 0, "a moved child outlives its parent");
    moved.release(&moved);
    CHECK(moved.release == NULL, "the moved child released");
    sch.release(&sch);
    CHECK(sch.release == NULL, "the schema released");

    /* a stream in chunks */
    OK(omx_dataset_open(root, &d));
    OK(omx_dataset_table_arrow_stream(d, "frames", 5000, &st));
    omx_dataset_free(d);
    OK(st.get_schema(&st, &sch) == 0 ? OMX_OK : OMX_E_FAILED);
    i_at = arrow_child(&sch, "index");
    int64_t total = 0, batches = 0, ok_index = 1;
    for (;;) {
        CHECK(st.get_next(&st, &arr) == 0, "get_next: %s", st.get_last_error(&st) ? st.get_last_error(&st) : "");
        if (arr.release == NULL) break;
        const struct ArrowArray *ia = arr.children[i_at];
        const int64_t *iv = (const int64_t *)ia->buffers[1];
        for (int64_t i = 0; i < ia->length; i++)
            if (iv[ia->offset + i] != total + i) ok_index = 0;
        CHECK(ia->offset == total && arr.length == (batches < 3 ? 5000 : 19631 - 15000), "batch %lld: offset %lld", (long long)batches, (long long)ia->offset);
        total += arr.length;
        batches++;
        arr.release(&arr);
    }
    CHECK(batches == 4 && total == 19631 && ok_index, "4 batches of the 19,631 frames, index 0.. in order");
    sch.release(&sch);
    st.release(&st);
    CHECK(st.release == NULL, "the stream released");

    /* converted kinds: BOOL bits, DATE int32, DECIMAL 16 bytes; NULLs; a batch that does not start on a byte */
    OK(omx_dataset_open(root, &d));
    OK(omx_dataset_sql(d, "SELECT episode_index, length > 400 AS long_one, CAST('2024-01-02' AS DATE) AS day, "
                          "CAST(length AS DECIMAL(10, 2)) AS money, CASE WHEN episode_index % 3 = 0 THEN NULL ELSE length END AS maybe "
                          "FROM episodes ORDER BY episode_index", NULL, NULL, 0, &r));
    int64_t lens[50];
    omx_result *lr = NULL;
    OK(omx_dataset_sql(d, "SELECT length FROM episodes ORDER BY episode_index", NULL, NULL, 0, &lr));
    OK(omx_result_int64(lr, 0, lens, 50));
    omx_result_free(lr);
    OK(omx_result_arrow_stream(r, 13, &st));
    omx_result_free(r);
    omx_dataset_free(d);
    OK(st.get_schema(&st, &sch) == 0 ? OMX_OK : OMX_E_FAILED);
    CHECK(strcmp(sch.children[1]->format, "b") == 0 && strcmp(sch.children[2]->format, "tdD") == 0 &&
          strcmp(sch.children[3]->format, "d:19,2") == 0 && strcmp(sch.children[4]->format, "l") == 0, "formats b, tdD, d:19,2, l");
    int64_t row = 0, good = 1;
    for (;;) {
        CHECK(st.get_next(&st, &arr) == 0, "get_next");
        if (arr.release == NULL) break;
        const struct ArrowArray *b = arr.children[1], *dd = arr.children[2], *m = arr.children[3], *mb = arr.children[4];
        for (int64_t i = 0; i < arr.length; i++, row++) {
            int bitv = (((const uint8_t *)b->buffers[1])[i >> 3] >> (i & 7)) & 1;
            if (bitv != (lens[row] > 400)) good = 0;
            if (((const int32_t *)dd->buffers[1])[i] != 19724) good = 0;              /* 2024-01-02 */
            const int64_t *dec = (const int64_t *)m->buffers[1] + 2 * i;
            if (dec[0] != lens[row] * 100 || dec[1] != 0) good = 0;
            if (arrow_valid(mb, i) != (row % 3 != 0)) good = 0;
            if (row % 3 != 0 && ((const int64_t *)mb->buffers[1])[mb->offset + i] != lens[row]) good = 0;
        }
        arr.release(&arr);
    }
    CHECK(row == 50 && good, "BOOL, DATE, DECIMAL converted, NULLs kept, across 13-row batches (%lld rows)", (long long)row);
    sch.release(&sch);
    st.release(&st);
    printf("ok arrow: zero-copy state and index, a dictionary TEXT, alive after the frees, a moved child, streams in chunks, converted kinds\n");
}

/* ---- the moments index (F-237) ---------------------------------------------------------------------------------------
 * 10 episodes x 3 moments of the SO-100 dataset with 4-wide unit vectors made here; every answer is checked against a brute
 * force (the reference's rules: best moment per episode, the examples' mean of normalised means, examples left out). */
#define IX_EP 10
#define IX_T 3
#define IX_N (IX_EP * IX_T)
#define IX_D 4

static float ix_vec[IX_N * IX_D];
static int64_t ix_ep[IX_N];
static double ix_t[IX_N];

static void ix_make(void) {
    for (int i = 0; i < IX_N; i++) {
        int e = i / IX_T, t = i % IX_T;
        double v[IX_D] = {e + 1.0, t + 1.0, (e * t) % 3 + 1.0, (e % 4) * 0.5 + 0.25}, n = 0;
        for (int d = 0; d < IX_D; d++) n += v[d] * v[d];
        for (int d = 0; d < IX_D; d++) ix_vec[i * IX_D + d] = (float)(v[d] / sqrt(n));
        ix_ep[i] = 2 * e + 1;                   /* episodes 1, 3, ..., 19 */
        ix_t[i] = 0.5 * t;
    }
}

static double ix_dot(const float *a, const double *q) {
    double s = 0;
    for (int d = 0; d < IX_D; d++) s += a[d] * q[d];
    return s;
}

/* the brute force: unit 0 episode, 1 moment; like >= 0: by the example episode group `like` (left out), else by q */
static int ix_brute(const double *q0, int like, int unit, const uint8_t *keep, int k, hit *want) {
    double q[IX_D], gm[IX_EP][IX_D];
    for (int g = 0; g < IX_EP; g++) {
        double n = 0;
        for (int d = 0; d < IX_D; d++) {
            gm[g][d] = 0;
            for (int t = 0; t < IX_T; t++) gm[g][d] += ix_vec[(g * IX_T + t) * IX_D + d];
            n += gm[g][d] * gm[g][d];
        }
        for (int d = 0; d < IX_D; d++) gm[g][d] /= sqrt(n);
    }
    if (like >= 0) {
        double n = 0;
        for (int d = 0; d < IX_D; d++) n += gm[like][d] * gm[like][d];
        for (int d = 0; d < IX_D; d++) q[d] = gm[like][d] / sqrt(n);
    } else {
        for (int d = 0; d < IX_D; d++) q[d] = q0[d];
    }
    int n = 0;
    if (unit == OMX_UNIT_MOMENT) {
        for (int i = 0; i < IX_N; i++)
            if (bit(keep, i) && i / IX_T != like) want[n++] = (hit){i, ix_dot(ix_vec + i * IX_D, q)};
    } else {
        for (int g = 0; g < IX_EP; g++) {
            if (g == like) continue;
            int any = 0;
            double best = -1e300, s;
            for (int t = 0; t < IX_T; t++) {
                int i = g * IX_T + t;
                if (!bit(keep, i)) continue;
                any = 1;
                s = ix_dot(ix_vec + i * IX_D, q);
                if (s > best) best = s;
            }
            if (!any) continue;
            if (like >= 0) {
                best = 0;
                for (int d = 0; d < IX_D; d++) best += (float)gm[g][d] * q[d];
            }
            want[n++] = (hit){g, best};
        }
    }
    qsort(want, n, sizeof(hit), by_score);
    return n < k ? n : k;
}

static void ix_same(omx_index *x, omx_search_query *q, const double *q0, int like, const uint8_t *keep, const char *label) {
    hit want[IX_N];
    int n = ix_brute(q0, like, (int)q->unit, keep, (int)q->k, want);
    omx_result *r = NULL;
    OK(omx_index_search(x, q, &r));
    int64_t rows = omx_result_rows(r);
    CHECK(rows == n, "%s: %lld answers, wanted %d", label, (long long)rows, n);
    CHECK(omx_result_columns(r) == (q->unit == OMX_UNIT_MOMENT ? 7 : 6), "%s: columns", label);
    int64_t ids[IX_N], eps[IX_N];
    double sc[IX_N], ts[IX_N];
    OK(omx_result_int64(r, 5, ids, IX_N));
    OK(omx_result_int64(r, 1, eps, IX_N));
    OK(omx_result_float64(r, 4, sc, IX_N));
    for (int i = 0; i < n; i++) {
        CHECK(fabs(sc[i] - want[i].score) <= 1e-5, "%s: score %d is %g, wanted %g", label, i, sc[i], want[i].score);
        int tie = (i > 0 && fabs(want[i - 1].score - want[i].score) < 1e-5) ||
                  (i + 1 < n && fabs(want[i + 1].score - want[i].score) < 1e-5);
        CHECK(tie || ids[i] == want[i].id, "%s: row %d is %lld, wanted %lld", label, i, (long long)ids[i], (long long)want[i].id);
        int64_t g = q->unit == OMX_UNIT_MOMENT ? ids[i] / IX_T : ids[i];
        CHECK(eps[i] == ix_ep[g * (q->unit == OMX_UNIT_MOMENT ? 1 : IX_T)] || q->unit == OMX_UNIT_MOMENT, "%s: episode", label);
    }
    if (q->unit == OMX_UNIT_MOMENT && n > 0) {
        OK(omx_result_float64(r, 6, ts, IX_N));
        for (int i = 0; i < n; i++) CHECK(ts[i] == ix_t[ids[i]] && eps[i] == ix_ep[ids[i]], "%s: t and episode of row %d", label, i);
    }
    char name[16];
    CHECK(omx_result_column_name(r, 5, name, sizeof name) == 4 && strcmp(name, "row") == 0, "column 5 is row");
    omx_result_free(r);
}

static void test_index(const char *root, const char *scratch) {
    CHECK(sizeof(omx_search_query) == 112 && offsetof(omx_search_query, where) == 56 &&
          offsetof(omx_search_query, device) == 104, "omx_search_query layout (the binding reads these offsets)");
    CHECK(sizeof(omx_embedder_info) == 40 && offsetof(omx_embedder_info, plugin) == 24 &&
          offsetof(omx_embedder_info, plugin_version) == 32, "omx_embedder_info layout");
    omx_index *x = (omx_index *)1;
    omx_embedder_info info = {"unit/model@1", IX_D, 1, "unitplug", "0.1"};
    FAILS(omx_index_create(NULL, &x), OMX_E_ARG, "info is NULL");
    CHECK(x == NULL, "out cleared on failure");
    omx_embedder_info bad = {"m", 0, 1, NULL, NULL};
    FAILS(omx_index_create(&bad, &x), OMX_E_ARG, "dim must be");
    FAILS(omx_index_create(&info, NULL), OMX_E_ARG, "out is NULL");
    CHECK(omx_index_rows(NULL) == OMX_E_HANDLE && omx_index_episodes(NULL) == OMX_E_HANDLE && omx_index_dim(NULL) == OMX_E_HANDLE,
          "NULL handles");
    CHECK(omx_index_embedder_json(NULL) == NULL, "json of NULL");
    FAILS(omx_index_save(NULL, "x"), OMX_E_HANDLE, "NULL handle");
    FAILS(omx_index_search(NULL, NULL, &(omx_result *){NULL}), OMX_E_HANDLE, "NULL handle");
    FAILS(omx_index_open(NULL, &x), OMX_E_ARG, "path is NULL");
    char path[4096];
    snprintf(path, sizeof path, "%s/no-such-index.parquet", scratch);
    FAILS(omx_index_open(path, &x), OMX_E_IO, "not a file");
    snprintf(path, sizeof path, "%s/not-parquet.parquet", scratch);
    FILE *f = fopen(path, "wb");
    fputs("this is not a parquet file at all", f);
    fclose(f);
    FAILS(omx_index_open(path, &x), OMX_E_FORMAT, "Parquet");
    omx_index_free(NULL);

    OK(omx_index_create(&info, &x));
    CHECK(omx_index_rows(x) == 0 && omx_index_dim(x) == IX_D && omx_index_episodes(x) == 0, "an empty index");
    omx_embedder_info got;
    OK(omx_index_embedder(x, &got));
    CHECK(strcmp(got.model_id, "unit/model@1") == 0 && got.dim == IX_D && got.normalized == 1 && strcmp(got.plugin, "unitplug") == 0 &&
          strcmp(got.plugin_version, "0.1") == 0, "the embedder recorded");
    CHECK(strcmp(omx_index_embedder_json(x),
                 "{\"model_id\": \"unit/model@1\", \"dim\": 4, \"normalized\": true, \"plugin\": \"unitplug\", \"plugin_version\": \"0.1\"}") == 0,
          "json %s", omx_index_embedder_json(x));
    omx_embedder_info other = {"another/model", IX_D, 1, NULL, NULL};
    FAILS(omx_index_check_embedder(x, &other), OMX_E_MISMATCH, "embedded by unit/model@1");
    omx_embedder_info wide = {"unit/model@1", 8, 1, NULL, NULL};
    FAILS(omx_index_check_embedder(x, &wide), OMX_E_MISMATCH, "(8-d, normalised)");
    OK(omx_index_check_embedder(x, &info));
    double q0[IX_D] = {0.1, 0.7, 0.2, 0.68};
    float qf[IX_D];
    for (int d = 0; d < IX_D; d++) qf[d] = (float)q0[d];
    omx_search_query q;
    memset(&q, 0, sizeof q);
    q.size = sizeof q;
    q.kind = OMX_QUERY_VECTOR;
    q.vector = qf;
    q.dim = IX_D;
    q.k = 5;
    q.unit = OMX_UNIT_EPISODE;
    q.exclude_examples = 1;
    q.device = OMX_DEVICE_CPU;
    omx_result *r = NULL;
    OK(omx_index_search(x, &q, &r));
    CHECK(omx_result_rows(r) == 0, "an empty index answers nothing");
    omx_result_free(r);
    if (strcmp(root, "-") == 0) {
        omx_index_free(x);
        printf("ok index: create, the embedder, refusals (no dataset to add moments from)\n");
        return;
    }
    omx_dataset *d = NULL;
    OK(omx_dataset_open(root, &d));
    ix_make();
    int64_t no_ep[1] = {4000};
    FAILS(omx_index_add(x, d, "so100test", no_ep, ix_t, 1, ix_vec), OMX_E_ARG, "no episode 4000");
    float off[IX_D] = {1, 1, 1, 1};
    FAILS(omx_index_add(x, d, "so100test", ix_ep, ix_t, 1, off), OMX_E_ARG, "normalised");
    double nan_t[1] = {NAN};
    FAILS(omx_index_add(x, d, "so100test", ix_ep, nan_t, 1, ix_vec), OMX_E_ARG, "not finite");
    FAILS(omx_index_add(x, NULL, "so100test", ix_ep, ix_t, 1, ix_vec), OMX_E_HANDLE, "NULL handle");
    FAILS(omx_index_add(x, d, "so100test", NULL, ix_t, 1, ix_vec), OMX_E_ARG, "must not be NULL");
    CHECK(omx_index_rows(x) == 0, "a refused add adds nothing");
    OK(omx_index_add(x, d, "so100test", ix_ep, ix_t, IX_N / 2, ix_vec));                       /* in two calls */
    OK(omx_index_add(x, d, "so100test", ix_ep + IX_N / 2, ix_t + IX_N / 2, IX_N - IX_N / 2, ix_vec + (IX_N / 2) * IX_D));
    CHECK(omx_index_rows(x) == IX_N && omx_index_episodes(x) == IX_EP, "%lld moments", (long long)omx_index_rows(x));

    for (int dev = 0; dev < 2; dev++) {
        if (dev == 1 && !omx_gpu_available()) {
            q.device = OMX_DEVICE_GPU;
            FAILS(omx_index_search(x, &q, &r), OMX_E_NO_GPU, "has none");
            break;
        }
        q.device = dev ? OMX_DEVICE_GPU : OMX_DEVICE_CPU;
        q.kind = OMX_QUERY_VECTOR;
        q.where = NULL;
        q.keep = NULL;
        q.unit = OMX_UNIT_EPISODE;
        q.k = 5;
        ix_same(x, &q, q0, -1, NULL, "vector, episodes");
        q.unit = OMX_UNIT_MOMENT;
        q.k = 12;
        ix_same(x, &q, q0, -1, NULL, "vector, moments");
        uint8_t keep[(IX_N + 7) / 8];
        memset(keep, 0, sizeof keep);
        for (int i = 0; i < IX_N; i++)
            if (ix_t[i] >= 0.5 && ix_ep[i] < 12) keep[i >> 3] |= (uint8_t)(1 << (i & 7));
        q.where = "t >= 0.5 AND episode < 12";
        ix_same(x, &q, q0, -1, keep, "vector, moments, where");
        q.unit = OMX_UNIT_EPISODE;
        ix_same(x, &q, q0, -1, keep, "vector, episodes, where on t");
        q.where = NULL;
        q.keep = keep;
        q.keep_bytes = sizeof keep;
        ix_same(x, &q, q0, -1, keep, "vector, episodes, keep");
        q.keep = NULL;
        const char *names[1] = {"so100test"};
        int64_t like[1] = {7};                     /* group 3 */
        q.kind = OMX_QUERY_LIKE;
        q.n_like = 1;
        q.like_datasets = names;
        q.like_episodes = like;
        q.k = 9;
        ix_same(x, &q, NULL, 3, NULL, "like, episodes");
        q.unit = OMX_UNIT_MOMENT;
        q.k = 30;
        ix_same(x, &q, NULL, 3, NULL, "like, moments");
        q.unit = OMX_UNIT_EPISODE;
        q.where = "seconds > 0";
        ix_same(x, &q, NULL, 3, NULL, "like, where on every moment");
        q.where = NULL;
    }
    q.device = OMX_DEVICE_AUTO;
    /* refusals */
    omx_search_query b = q;
    b.size = 64;
    FAILS(omx_index_search(x, &b, &r), OMX_E_ARG, "query->size");
    b = q;
    b.kind = 7;
    FAILS(omx_index_search(x, &b, &r), OMX_E_ARG, "kind is");
    b = q;
    b.k = 0;
    FAILS(omx_index_search(x, &b, &r), OMX_E_ARG, "k is 1 .. 512");
    b.k = 513;
    FAILS(omx_index_search(x, &b, &r), OMX_E_ARG, "k is 1 .. 512");
    b = q;
    b.unit = 5;
    FAILS(omx_index_search(x, &b, &r), OMX_E_ARG, "unit is");
    b = q;
    int64_t far[1] = {9999};
    b.like_episodes = far;
    FAILS(omx_index_search(x, &b, &r), OMX_E_ARG, "holds no moments");
    b = q;
    b.kind = OMX_QUERY_VECTOR;
    b.dim = 3;
    FAILS(omx_index_search(x, &b, &r), OMX_E_MISMATCH, "4-wide");
    b.dim = IX_D;
    b.where = "t >>= 1";
    FAILS(omx_index_search(x, &b, &r), OMX_E_ARG, "SQL error");
    b.where = "t > 1 ORDER BY t";
    FAILS(omx_index_search(x, &b, &r), OMX_E_ARG, "one boolean");
    b.where = "episode IN (SELECT episode FROM moments)";
    FAILS(omx_index_search(x, &b, &r), OMX_E_ARG, "one boolean");
    b.where = NULL;
    uint8_t small[1] = {0xFF};
    b.keep = small;
    b.keep_bytes = 1;
    FAILS(omx_index_search(x, &b, &r), OMX_E_ARG, "keep bitmap");
    CHECK(r == NULL, "out cleared on failure");

    /* the table, save / open, attach */
    OK(omx_index_table(x, &r));
    CHECK(omx_result_rows(r) == IX_N && omx_result_columns(r) == 7 && omx_result_column_kind(r, 6) == OMX_KIND_VECTOR &&
          omx_result_column_dim(r, 6) == IX_D, "the moments table");
    omx_result_free(r);
    snprintf(path, sizeof path, "%s/f237-index.parquet", scratch);
    OK(omx_index_save(x, path));
    omx_index *y = NULL;
    OK(omx_index_open(path, &y));
    CHECK(omx_index_rows(y) == IX_N && omx_index_episodes(y) == IX_EP && omx_index_dim(y) == IX_D, "the saved index");
    CHECK(strcmp(omx_index_embedder_json(y), omx_index_embedder_json(x)) == 0, "the embedder kept: %s", omx_index_embedder_json(y));
    q.kind = OMX_QUERY_VECTOR;
    q.unit = OMX_UNIT_MOMENT;
    q.k = 12;
    ix_same(y, &q, q0, -1, NULL, "the saved index, vector, moments");
    snprintf(path, sizeof path, "%s/no-such-folder/x.parquet", scratch);
    FAILS(omx_index_save(x, path), OMX_E_IO, "does not exist");
    FAILS(omx_dataset_attach_index(d, x, "another"), OMX_E_ARG, "holds no moments of `another`");
    OK(omx_dataset_attach_index(d, x, "so100test"));
    omx_index_free(x);                             /* the dataset holds a copy of its moments */
    int64_t qlen = IX_D;
    OK(omx_dataset_sql(d, "SELECT episode, max(dot(vector, ?)) AS s FROM moments GROUP BY episode ORDER BY s DESC LIMIT 4", qf, &qlen, 1, &r));
    q.unit = OMX_UNIT_EPISODE;
    q.k = 4;
    omx_result *s = NULL;
    OK(omx_index_search(y, &q, &s));
    int64_t e1[4], e2[4];
    double s1[4], s2[4];
    CHECK(omx_result_rows(r) == 4 && omx_result_rows(s) == 4, "4 and 4");
    OK(omx_result_int64(r, 0, e1, 4));
    OK(omx_result_int64(s, 1, e2, 4));
    OK(omx_result_float64(r, 1, s1, 4));
    OK(omx_result_float64(s, 4, s2, 4));
    for (int i = 0; i < 4; i++)
        CHECK(e1[i] == e2[i] && fabs(s1[i] - s2[i]) < 1e-6, "SQL over moments = search: %d: %lld %g / %lld %g", i, (long long)e1[i], s1[i],
              (long long)e2[i], s2[i]);
    omx_result_free(r);
    omx_result_free(s);
    OK(omx_dataset_attach_index(d, NULL, NULL));
    FAILS(omx_dataset_sql(d, "SELECT count(*) FROM moments", NULL, NULL, 0, &r), OMX_E_ARG, "moments");
    omx_index_free(y);
    omx_dataset_free(d);
    printf("ok index: add, search (vector / like, both units, where with t, keep) equals the brute force on the cpu%s, "
           "save / open, attach as SQL table moments, refusals\n", omx_gpu_available() ? " and the gpu" : "");
}

/* F-240: the decoder choice. omx_video_open_with / omx_video_decoder over one file, omx_dataset_set_decoder over the dataset;
 * with the dav1d plugin registered (plugins/dav1d/build.sh), its frames equal NVDEC's byte for byte. */
static void test_decoders(const char *root, const char *mp4) {
    omx_video *v = NULL;
    FAILS(omx_dataset_set_decoder(NULL, "auto"), OMX_E_HANDLE, "NULL handle");
    FAILS(omx_video_open_with(NULL, "auto", &v), OMX_E_ARG, "path is NULL");
    FAILS(omx_video_open_with("/nonexistent.mp4", "auto", NULL), OMX_E_ARG, "out is NULL");
    FAILS(omx_video_open_with("/nonexistent.mp4", "auto", &v), OMX_E_IO, "cannot be opened");
    CHECK(omx_video_decoder(NULL) == NULL, "NULL for NULL");
    if (strcmp(mp4, "-") == 0) {
        printf("ok decoders: no MP4 given, decode checks skipped\n");
        return;
    }
    FAILS(omx_video_open_with(mp4, "no_such_decoder", &v), OMX_E_PLUGIN, "no decoder `no_such_decoder`");
    CHECK(v == NULL, "out cleared");
    int dav1d = omx_plugin_find(OMX_PLUGIN_DECODER, "dav1d") != NULL;
    if (!omx_nvdec_available() || !dav1d) {
        printf("ok decoders: refusals (nvdec %d, dav1d %d: the comparison needs both)\n", omx_nvdec_available(), dav1d);
        return;
    }
    omx_video *nv = NULL, *dv = NULL;
    OK(omx_video_open_with(mp4, NULL, &nv));
    OK(omx_video_open_with(mp4, "dav1d", &dv));
    CHECK(strcmp(omx_video_decoder(nv), "nvdec") == 0 && strcmp(omx_video_decoder(dv), "dav1d") == 0, "%s %s",
          omx_video_decoder(nv), omx_video_decoder(dv));
    int64_t w = omx_video_width(dv), h = omx_video_height(dv);
    CHECK(w == omx_video_width(nv) && h == omx_video_height(nv) && omx_video_frame_count(dv) == omx_video_frame_count(nv), "sizes");
    double dur = omx_video_duration(dv), times[5] = {dur / 2, 0.0, dur - 1e-3, 0.5, dur / 2};
    size_t need = (size_t)(5 * 3 * w * h);
    uint8_t *a = malloc(need), *b = malloc(need);
    OK(omx_video_frames(nv, times, 5, a, (int64_t)need));
    OK(omx_video_frames(dv, times, 5, b, (int64_t)need));
    CHECK(memcmp(a, b, need) == 0, "dav1d's frames equal NVDEC's");
    omx_video_free(nv);
    omx_video_free(dv);
    printf("ok decoders: one file through nvdec and dav1d, the same bytes (%lld x %lld)\n", (long long)w, (long long)h);
    if (strcmp(root, "-") != 0) {
        omx_dataset *d = NULL;
        OK(omx_dataset_open(root, &d));
        FAILS(omx_dataset_set_decoder(d, NULL), OMX_E_ARG, "name is NULL");
        FAILS(omx_dataset_set_decoder(d, "no_such_decoder"), OMX_E_PLUGIN, "no decoder `no_such_decoder`");
        int64_t eps[3] = {3, 7, 3}, hw[2];
        double ts[3] = {0.5, 1.0, 2.0};
        OK(omx_dataset_frame_size(d, "observation.images.top", 3, hw));
        size_t n3 = (size_t)(3 * 3 * hw[0] * hw[1]);
        uint8_t *x = malloc(n3), *y = malloc(n3);
        OK(omx_dataset_frames(d, "observation.images.top", eps, ts, 3, x, (int64_t)n3));
        CHECK(omx_dataset_decoders_open(d) >= 1, "a decoder open");
        OK(omx_dataset_set_decoder(d, "dav1d"));
        CHECK(omx_dataset_decoders_open(d) == 0, "a new choice closes the decoders open");
        OK(omx_dataset_frames(d, "observation.images.top", eps, ts, 3, y, (int64_t)n3));
        CHECK(memcmp(x, y, n3) == 0, "the dataset's frames through dav1d equal NVDEC's");
        OK(omx_dataset_set_decoder(d, "auto"));
        free(x);
        free(y);
        omx_dataset_free(d);
        printf("ok decoders: a dataset's frames through nvdec and dav1d, the same bytes\n");
    }
    free(a);
    free(b);
}

int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) {
        fprintf(stderr, "usage: %s <video.mp4 or -> <scratch dir> [<LeRobot SO-100 pick-place folder or ->]\n", argv[0]);
        return 2;
    }
    test_error_model();
    test_vectors();
    test_video(argv[1], argv[2]);
    test_dataset(argc == 4 ? argv[3] : "-", argv[2], argv[1]);
    test_export(argc == 4 ? argv[3] : "-", argv[2]);
    test_arrow(argc == 4 ? argv[3] : "-");
    test_index(argc == 4 ? argv[3] : "-", argv[2]);
    test_decoders(argc == 4 ? argv[3] : "-", argv[1]);
    printf("PASS %d checks (gpu %d, nvdec %d)\n", checks, omx_gpu_available(), omx_nvdec_available());
    return 0;
}
