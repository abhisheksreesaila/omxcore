/* The omxcore robot quick start in C (docs/design/robot-api.md section 0), through include/omxcore_robot.h only:
 * open a LeRobot v3 dataset, SQL over its tables, decode frames, find the episodes most like episode 3, export them.
 *
 *   pixi run robot-quickstart-c [OUT]           builds the library, meancolor and this program, then runs it on
 *                                               lerobot/svla_so100_pickplace from the Hugging Face cache
 *   cc -std=c11 examples/robot/quickstart.c -I include -L build -lomxcore_robot -Wl,-rpath,$PWD/build -o quickstart
 *   ./quickstart <dataset folder> <out folder> [name]
 *
 * C opens folders (a Hugging Face snapshot folder is one); `name` is what the index calls the dataset (default its repo id
 * lerobot/svla_so100_pickplace, as omxcore.robot and mx name it). The embedder is plugins/meancolor (no model), which the
 * plugin registry finds in a checkout once built (bash plugins/meancolor/build.sh). Every call returns a status; a failure
 * prints the call, the code's name, the message and the hint, and exits 1. tests/test_robot_examples.py runs it. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "omxcore_robot.h"

#define CHECK(call) do { omx_status s_ = (call); if (s_ != OMX_OK) { \
    fprintf(stderr, "%s: %s: %s (hint: %s)\n", #call, omx_status_name(s_), omx_last_error(), omx_last_error_hint()); \
    exit(1); } } while (0)

/* Print a small result: one line a row, TEXT through its dictionary, INT and FLOAT as numbers. */
static void print_result(omx_result *r) {
    int64_t rows = omx_result_rows(r), cols = omx_result_columns(r);
    char name[128];
    for (int64_t c = 0; c < cols; c++) {
        omx_result_column_name(r, c, name, sizeof name);
        printf("%s%s", c ? "\t" : "", name);
    }
    printf("\n");
    int64_t *ints = malloc(sizeof(int64_t) * (rows ? rows : 1));
    double *floats = malloc(sizeof(double) * (rows ? rows : 1));
    for (int64_t i = 0; i < rows; i++) {
        for (int64_t c = 0; c < cols; c++) {
            int64_t kind = omx_result_column_kind(r, c);
            if (kind == OMX_KIND_FLOAT) {
                CHECK(omx_result_float64(r, c, floats, rows));
                printf("%s%.4f", c ? "\t" : "", floats[i]);
            } else {
                CHECK(omx_result_int64(r, c, ints, rows));
                if (kind == OMX_KIND_TEXT) printf("%s%s", c ? "\t" : "", omx_result_word(r, c, ints[i]));
                else printf("%s%lld", c ? "\t" : "", (long long)ints[i]);
            }
        }
        printf("\n");
    }
    free(ints);
    free(floats);
}

static int64_t column_of(omx_result *r, const char *want) {
    char name[128];
    for (int64_t c = 0; c < omx_result_columns(r); c++) {
        omx_result_column_name(r, c, name, sizeof name);
        if (strcmp(name, want) == 0) return c;
    }
    fprintf(stderr, "no column %s\n", want);
    exit(1);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <dataset folder> <out folder> [name]\n", argv[0]);
        return 2;
    }
    const char *name = argc > 3 ? argv[3] : "lerobot/svla_so100_pickplace";

    /* 1. open, and what it holds */
    omx_dataset *d = NULL;
    CHECK(omx_dataset_open(argv[1], &d));
    printf("dataset %s: %s, %g fps, %lld episodes, %lld frames, camera %s (of %lld)\n", name, omx_dataset_robot(d),
           omx_dataset_fps(d), (long long)omx_dataset_episodes(d), (long long)omx_dataset_frame_count(d),
           omx_dataset_camera(d, 0), (long long)omx_dataset_camera_count(d));

    /* 2. SQL over the tables episodes, frames and tasks (omx_result_arrow_stream hands the same result to Arrow) */
    omx_result *r = NULL;
    CHECK(omx_dataset_sql(d, "SELECT task, count(*) AS n FROM episodes GROUP BY task", NULL, NULL, 0, &r));
    print_result(r);
    omx_result_free(r);

    /* 3. decode: episode 3 at 0, 0.5 and 1 s, uint8 planar RGB (3, 3, h, w) into a buffer of ours */
    const char *camera = omx_dataset_camera(d, 0);
    int64_t hw[2];
    CHECK(omx_dataset_frame_size(d, camera, 3, hw));
    int64_t episodes[3] = {3, 3, 3};
    double times[3] = {0.0, 0.5, 1.0};
    int64_t bytes = 3 * 3 * hw[0] * hw[1];
    uint8_t *px = malloc(bytes);
    CHECK(omx_dataset_frames(d, camera, episodes, times, 3, px, bytes));
    double sum = 0;
    for (int64_t i = 0; i < bytes; i++) sum += px[i];
    printf("frames (3, 3, %lld, %lld) uint8, mean %.2f\n", (long long)hw[0], (long long)hw[1], sum / bytes);
    free(px);

    /* 4. embed every second of every episode with meancolor, then search like episode 3 (left out of the answer) */
    const omx_embedder *mc = (const omx_embedder *)omx_plugin_find(OMX_PLUGIN_EMBEDDER, "meancolor");
    if (mc == NULL) {
        fprintf(stderr, "no meancolor plugin: %s (build it: bash plugins/meancolor/build.sh)\n", omx_last_error());
        return 1;
    }
    omx_embed_options o;
    memset(&o, 0, sizeof o);
    o.size = sizeof o;
    o.fps = 1.0;
    o.dataset = name;
    omx_index *idx = NULL;
    omx_embed_stats st;
    CHECK(omx_dataset_embed(d, mc, &o, &idx, &st));
    printf("index: %lld moments of %lld episodes, %lld-d\n", (long long)omx_index_rows(idx),
           (long long)omx_index_episodes(idx), (long long)omx_index_dim(idx));
    const char *like_ds[1] = {name};
    int64_t like_ep[1] = {3};
    omx_search_query q;
    memset(&q, 0, sizeof q);
    q.size = sizeof q;
    q.kind = OMX_QUERY_LIKE;
    q.n_like = 1;
    q.like_datasets = like_ds;
    q.like_episodes = like_ep;
    q.where = "seconds > 10";
    q.k = 5;
    q.unit = OMX_UNIT_EPISODE;
    q.exclude_examples = 1;
    q.device = OMX_DEVICE_AUTO;
    omx_result *hits = NULL;
    CHECK(omx_index_search(idx, &q, &hits));
    print_result(hits);

    /* 5. export the hits as a LeRobot v3 dataset (video hard-linked, never re-encoded) */
    int64_t n = omx_result_rows(hits);
    int64_t *picked = malloc(sizeof(int64_t) * (n ? n : 1));
    CHECK(omx_result_int64(hits, column_of(hits, "episode"), picked, n));
    CHECK(omx_dataset_export(d, picked, n, argv[2]));
    printf("exported %lld episodes to %s\n", (long long)n, argv[2]);
    free(picked);
    omx_result_free(hits);
    omx_index_free(idx);
    omx_dataset_free(d);
    return 0;
}
