/*
 * tests/test_imatrix.c: quant/imatrix.h files.  A GGUF imatrix written by
 * imat_save reads back with the same entries, counts and sums; a .dat file
 * in llama.cpp's legacy layout reads with its ncall; importance weights are
 * llama-quantize's normalization (sum / count, 1 for an unseen expert);
 * truncated and non-imatrix files are refused.
 */
#include "test_harness.h"
#include "quant/imatrix.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_gguf_round_trip(void) {
    ImatSet s;
    memset(&s, 0, sizeof(s));
    ImatEntry *a = imat_get(&s, "blk.0.attn_q.weight", 4, 1);
    ImatEntry *b = imat_get(&s, "blk.0.ffn_down_exps.weight", 3, 2);
    TEST_ASSERT(a && b, "entries made");
    a = imat_find(&s, "blk.0.attn_q.weight");   /* imat_get may have moved it */
    for (int j = 0; j < 4; j++) { a->in_sum2[j] = (float)(j + 1); a->in_sum[j] = -(float)j; }
    a->counts[0] = 2;
    for (int j = 0; j < 6; j++) b->in_sum2[j] = (float)(10 * j);
    b->counts[0] = 5;
    b->counts[1] = 0;
    TEST_ASSERT(imat_get(&s, "blk.0.attn_q.weight", 5, 1) == NULL, "a shape mismatch is refused");
    char *ds = strdup("calib.txt");
    s.datasets = &ds;
    s.n_datasets = 1;
    s.chunk_count = 3;
    s.chunk_size = 512;
    const char *path = tn_test_tmp("imat_rt.gguf");
    TEST_ASSERT(imat_save(&s, path) == 0, "saved");
    s.datasets = NULL;
    s.n_datasets = 0;
    free(ds);
    imat_free(&s);

    ImatSet r;
    TEST_ASSERT(imat_load(&r, path) == 0, "loaded");
    TEST_ASSERT(r.n == 2 && r.chunk_count == 3 && r.chunk_size == 512 && r.n_datasets == 1 &&
                strcmp(r.datasets[0], "calib.txt") == 0 && !r.legacy, "metadata");
    const ImatEntry *ra = imat_find(&r, "blk.0.attn_q.weight");
    const ImatEntry *rb = imat_find(&r, "blk.0.ffn_down_exps.weight");
    TEST_ASSERT(ra && ra->ne0 == 4 && ra->n_mat == 1 && ra->counts[0] == 2 && ra->in_sum &&
                ra->in_sum2[3] == 4.0f && ra->in_sum[2] == -2.0f, "2-D entry");
    TEST_ASSERT(rb && rb->ne0 == 3 && rb->n_mat == 2 && rb->counts[0] == 5 && rb->counts[1] == 0,
                "3-D entry");
    float w[6];
    imat_weights(&r, ra, w);
    TEST_ASSERT(w[0] == 0.5f && w[3] == 2.0f, "weights are sum / count");
    imat_weights(&r, rb, w);
    TEST_ASSERT(w[1] == 2.0f && w[3] == 1.0f && w[5] == 1.0f, "an unseen expert gets 1");
    imat_free(&r);
}

static void put_i32(FILE *f, int32_t v) { (void)fwrite(&v, 4, 1, f); }

static void test_dat(void) {
    const char *path = tn_test_tmp("imat.dat");
    FILE *f = fopen(path, "wb");
    TEST_ASSERT(f != NULL, "dat written");
    if (!f) return;
    const char *name = "blk.1.ffn_up.weight";
    float v[2] = { 6.0f, 9.0f };
    put_i32(f, 1);
    put_i32(f, (int32_t)strlen(name));
    (void)fwrite(name, 1, strlen(name), f);
    put_i32(f, 3);            /* ncall */
    put_i32(f, 2);            /* nval */
    (void)fwrite(v, 4, 2, f);
    put_i32(f, 7);            /* chunk count */
    put_i32(f, 4);
    (void)fwrite("wiki", 1, 4, f);
    fclose(f);
    ImatSet r;
    TEST_ASSERT(imat_load(&r, path) == 0, "dat loaded");
    const ImatEntry *e = imat_find(&r, name);
    float w[2] = { 0, 0 };
    if (e) imat_weights(&r, e, w);
    TEST_ASSERT(r.legacy && r.chunk_count == 7 && r.n_datasets == 1 && e && w[0] == 2.0f &&
                w[1] == 3.0f, "dat values divided by ncall");
    imat_free(&r);

    /* The same file cut inside the values. */
    f = fopen(path, "wb");
    if (!f) return;
    put_i32(f, 1);
    put_i32(f, (int32_t)strlen(name));
    (void)fwrite(name, 1, strlen(name), f);
    put_i32(f, 3);
    put_i32(f, 2);
    (void)fwrite(v, 4, 1, f);
    fclose(f);
    TEST_ASSERT(imat_load(&r, path) != 0, "a truncated dat is refused");
    TEST_ASSERT(imat_load(&r, tn_test_tmp("no-such-imatrix")) != 0, "a missing file is refused");
}

/* One-entry .dat with these values and ncall. */
static void write_dat(const char *path, const float *v, int32_t nval, int32_t ncall) {
    FILE *f = fopen(path, "wb");
    if (!f) return;
    const char *name = "blk.1.ffn_up.weight";
    put_i32(f, 1);
    put_i32(f, (int32_t)strlen(name));
    (void)fwrite(name, 1, strlen(name), f);
    put_i32(f, ncall);
    put_i32(f, nval);
    (void)fwrite(v, 4, (size_t)nval, f);
    fclose(f);
}

/* Damaged values a sum of squares or a row count cannot hold are refused:
 * a negative in_sum2, a negative ncall, a NaN count in a GGUF imatrix. */
static void test_damaged_values(void) {
    const char *path = tn_test_tmp("imat_bad.dat");
    ImatSet r;
    float neg[2] = { 6.0f, -1.0f }, ok[2] = { 6.0f, 9.0f };
    write_dat(path, neg, 2, 3);
    TEST_ASSERT(imat_load(&r, path) != 0, "a negative sum of squares is refused");
    write_dat(path, ok, 2, -3);
    TEST_ASSERT(imat_load(&r, path) != 0, "a negative ncall is refused");

    ImatSet s;
    memset(&s, 0, sizeof(s));
    ImatEntry *e = imat_get(&s, "blk.0.attn_q.weight", 2, 1);
    TEST_ASSERT(e != NULL, "entry made");
    if (!e) return;
    e->in_sum2[0] = e->in_sum2[1] = 1.0f;
    e->counts[0] = 12345;
    char *ds = strdup("calib.txt");
    s.datasets = &ds;
    s.n_datasets = 1;
    s.chunk_count = 1;
    s.chunk_size = 512;
    const char *gp = tn_test_tmp("imat_nan.gguf");
    TEST_ASSERT(imat_save(&s, gp) == 0, "saved");
    s.datasets = NULL;
    s.n_datasets = 0;
    free(ds);
    imat_free(&s);
    TEST_ASSERT(imat_load(&r, gp) == 0, "the good file loads");
    imat_free(&r);
    /* Replace the count 12345.0f with a NaN in place. */
    FILE *f = fopen(gp, "r+b");
    TEST_ASSERT(f != NULL, "reopened");
    if (!f) return;
    unsigned char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf), f);
    float want = 12345.0f, nan = NAN;
    int hit = 0;
    for (size_t i = 0; i + 4 <= n && !hit; i++)
        if (memcmp(buf + i, &want, 4) == 0) {
            (void)fseek(f, (long)i, SEEK_SET);
            (void)fwrite(&nan, 4, 1, f);
            hit = 1;
        }
    fclose(f);
    TEST_ASSERT(hit, "the count is in the file");
    TEST_ASSERT(imat_load(&r, gp) != 0, "a NaN count is refused");
}

int main(void) {
    printf("=== quant/imatrix ===\n");
    RUN_TEST(test_gguf_round_trip);
    RUN_TEST(test_dat);
    RUN_TEST(test_damaged_values);
    TEST_SUMMARY();
}
