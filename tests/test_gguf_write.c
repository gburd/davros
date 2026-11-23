/*
 * tests/test_gguf_write.c: quant/gguf_write.h.  A general.alignment key sets
 * the layout the file is written with (the reader finds every tensor at the
 * declared alignment), and a tensor written in parts gives the same bytes as
 * one written whole.
 */
#include "test_harness.h"
#include "core/gguf_reader.h"
#include "core/error.h"
#include "quant/gguf_write.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Writes two F32 tensors of 3 and 5 elements, the first in parts when
 * split is set; the file's bytes into *buf (malloc'd), its size returned. */
static size_t write_file(const char *path, uint32_t align, int split, unsigned char **buf) {
    GgufWriter w;
    float a[3] = { 1, 2, 3 }, b[5] = { 4, 5, 6, 7, 8 };
    uint64_t da[1] = { 3 }, db[1] = { 5 };
    *buf = NULL;
    if (gw_init(&w, path) != 0) return 0;
    gw_kv_str(&w, "general.architecture", "llama");
    if (align) gw_kv_u32(&w, "general.alignment", align);
    gw_tensor(&w, "a", 1, da, GGUF_TYPE_F32, 0);
    gw_tensor(&w, "b", 1, db, GGUF_TYPE_F32, 0);
    gw_begin(&w);
    if (split) {
        gw_tensor_part(&w, a, 4);
        gw_tensor_part(&w, a + 1, 8);
    } else {
        gw_tensor_data(&w, a, sizeof(a));
    }
    gw_tensor_data(&w, b, sizeof(b));
    if (gw_finish(&w) != 0) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    *buf = malloc(1 << 16);
    size_t n = *buf ? fread(*buf, 1, 1 << 16, f) : 0;
    fclose(f);
    return n;
}

static void test_alignment_is_the_layout(void) {
    unsigned char *buf;
    size_t n = write_file(tn_test_tmp("gw_align.gguf"), 64, 0, &buf);
    TEST_ASSERT(n > 0, "written");
    if (!n) return;
    GGUFHeader *h = calloc(1, sizeof(*h));
    TEST_ASSERT(h && gguf_read_header(h, buf, n) == TN_OK, "the reader accepts it");
    if (h && h->n_tensors == 2) {
        TEST_ASSERT(h->alignment == 64, "declared alignment 64");
        const GGUFTensor *b = gguf_find_tensor(h, "b");
        TEST_ASSERT(b && b->data && ((const float *)b->data)[4] == 8.0f, "b at the 64-byte offset");
        size_t data_off = (size_t)((const unsigned char *)h->data_region - buf);
        TEST_ASSERT(data_off % 64 == 0, "data region on 64");
        TEST_ASSERT(b && (size_t)((const unsigned char *)b->data - buf) == data_off + 64,
                    "b one 64-byte unit after a");
        gguf_header_free(h);
    }
    free(h);
    free(buf);
}

static void test_parts_equal_whole(void) {
    unsigned char *x, *y;
    size_t nx = write_file(tn_test_tmp("gw_whole.gguf"), 0, 0, &x);
    size_t ny = write_file(tn_test_tmp("gw_parts.gguf"), 0, 1, &y);
    TEST_ASSERT(nx > 0 && nx == ny && memcmp(x, y, nx) == 0, "same bytes");
    free(x);
    free(y);
}

int main(void) {
    printf("=== quant/gguf_write ===\n");
    RUN_TEST(test_alignment_is_the_layout);
    RUN_TEST(test_parts_equal_whole);
    TEST_SUMMARY();
}
