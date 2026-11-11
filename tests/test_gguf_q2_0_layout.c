/*
 * test_gguf_q2_0_layout.c — GGUF type 42 (Q2_0) has two block layouts:
 * PrismML's 128-element blocks (34 B) and mainline ggml's 64-element blocks
 * (18 B, llama.cpp ggml-common.h block_q2_0). gguf_read_header() must tell
 * them apart from the bytes each tensor spans, and the 64 layout must
 * dequantize with its own block size.
 */
#include "core/gguf_reader.h"
#include "core/gguf_quant.h"
#include "test_harness.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const char *name; uint64_t n; size_t bytes; uint64_t n2; } TDesc;  /* n2: 0 = 1-D */

/* GGUF v3 buffer, no metadata, tensors packed back to back with 32-byte
 * alignment; tensor data is filled from `fill` (may be NULL). */
static uint8_t *build(const TDesc *td, int nt, const uint8_t *const *fill, size_t *out_size) {
    size_t hdr = 24;
    for (int i = 0; i < nt; i++) hdr += 8 + strlen(td[i].name) + 4 + 8 * (td[i].n2 ? 2 : 1) + 4 + 8;
    size_t data_start = (hdr + 31) & ~(size_t)31;
    size_t offs[8], off = 0;
    for (int i = 0; i < nt; i++) { offs[i] = off; off = (off + td[i].bytes + 31) & ~(size_t)31; }
    size_t total = data_start + off;
    uint8_t *buf = (uint8_t *)calloc(1, total), *p = buf;
    uint32_t u32; uint64_t u64;
    memcpy(p, "GGUF", 4); p += 4;   /* the magic is these bytes, read as bytes */
    u32 = 3;          memcpy(p, &u32, 4); p += 4;
    u64 = (uint64_t)nt; memcpy(p, &u64, 8); p += 8;
    u64 = 0;          memcpy(p, &u64, 8); p += 8;
    for (int i = 0; i < nt; i++) {
        u64 = strlen(td[i].name); memcpy(p, &u64, 8); p += 8;
        memcpy(p, td[i].name, u64); p += u64;
        u32 = td[i].n2 ? 2 : 1; memcpy(p, &u32, 4); p += 4;
        memcpy(p, &td[i].n, 8); p += 8;
        if (td[i].n2) { memcpy(p, &td[i].n2, 8); p += 8; }
        u32 = GGUF_TYPE_Q2_0; memcpy(p, &u32, 4); p += 4;
        u64 = offs[i]; memcpy(p, &u64, 8); p += 8;
        if (fill && fill[i]) memcpy(buf + data_start + offs[i], fill[i], td[i].bytes);
    }
    *out_size = total;
    return buf;
}

static void test_detects_both_layouts(void) {
    /* 4096 elements: 64 layout = 1152 B, 128 layout = 1088 B (64 B apart). */
    const TDesc td[3] = { { "a.g64", 4096, 1152, 0 }, { "b.g128", 4096, 1088, 0 }, { "c.g64", 4096, 1152, 0 } };
    size_t sz;
    uint8_t *buf = build(td, 3, NULL, &sz);
    GGUFHeader *h = (GGUFHeader *)malloc(sizeof(*h));
    TEST_ASSERT(gguf_read_header(h, buf, sz) == TN_OK, "header parses");
    const GGUFTensor *a = gguf_find_tensor(h, "a.g64");
    const GGUFTensor *b = gguf_find_tensor(h, "b.g128");
    const GGUFTensor *c = gguf_find_tensor(h, "c.g64");
    TEST_ASSERT(a && a->q2_0_group == 64 && a->size_bytes == 1152 && a->data, "first tensor: 64 layout");
    TEST_ASSERT(b && b->q2_0_group == 128 && b->size_bytes == 1088 && b->data, "middle tensor: 128 layout");
    TEST_ASSERT(c && c->q2_0_group == 64 && c->size_bytes == 1152 && c->data, "last tensor: 64 layout");
    gguf_header_free(h);
    free(h);
    free(buf);
}

static void test_count_not_multiple_of_128_is_g64(void) {
    const TDesc td[1] = { { "t", 192, 54, 0 } };
    size_t sz;
    uint8_t *buf = build(td, 1, NULL, &sz);
    GGUFHeader *h = (GGUFHeader *)malloc(sizeof(*h));
    TEST_ASSERT(gguf_read_header(h, buf, sz) == TN_OK, "header parses");
    const GGUFTensor *t = gguf_find_tensor(h, "t");
    TEST_ASSERT(t && t->q2_0_group == 64 && t->size_bytes == 54, "192 elements can only be 64-blocks");
    gguf_header_free(h);
    free(h);
    free(buf);
}

static void test_truncated_q2_0_is_rejected(void) {
    /* Declares 4096 elements of the 128 layout but the file holds 512 B. */
    const TDesc td[1] = { { "t", 4096, 512, 0 } };
    size_t sz;
    uint8_t *buf = build(td, 1, NULL, &sz);
    GGUFHeader *h = (GGUFHeader *)malloc(sizeof(*h));
    TEST_ASSERT(gguf_read_header(h, buf, sz) == TN_OK, "header parses");
    const GGUFTensor *t = gguf_find_tensor(h, "t");
    TEST_ASSERT(t && t->data == NULL, "Q2_0 tensor past the end of the file gets no data pointer");
    gguf_header_free(h);
    free(h);
    free(buf);
}

static void test_element_count_overflow_is_rejected(void) {
    /* 2^33 x 2^33 elements: the product wraps size_t; it used to wrap to 0
     * and the tensor "fit" in no bytes. */
    const TDesc td[1] = { { "t", (uint64_t)1 << 33, 64, (uint64_t)1 << 33 } };
    size_t sz;
    uint8_t *buf = build(td, 1, NULL, &sz);
    GGUFHeader *h = (GGUFHeader *)malloc(sizeof(*h));
    TEST_ASSERT(gguf_read_header(h, buf, sz) != TN_OK, "Q2_0 tensor whose element count overflows is refused");
    gguf_header_free(h);
    free(h);
    free(buf);
}

static uint16_t f16(float f) {   /* exact for the small powers of two used here */
    uint32_t u; memcpy(&u, &f, 4);
    return (uint16_t)(((u >> 16) & 0x8000) | ((((u >> 23) & 0xFF) - 112) << 10) | ((u >> 13) & 0x3FF));
}

static void test_g64_dequant(void) {
    /* Two 64-element blocks, d = 0.5 and 2; codes cycle 0..3 -> -1, 0, 1, 2. */
    uint8_t blk[36];
    uint16_t d0 = f16(0.5f), d1 = f16(2.0f);
    memcpy(blk, &d0, 2);
    memcpy(blk + 18, &d1, 2);
    for (int i = 0; i < 16; i++) { blk[2 + i] = 0xE4; blk[20 + i] = 0x1B; } /* 3,2,1,0 / 0,1,2,3 msb->lsb */
    float out[128];
    gguf_dequant_q2_0_g64(out, blk, 128);
    int ok = 1;
    for (int j = 0; j < 64; j++) {
        float e0 = (float)((j % 4) - 1) * 0.5f;          /* 0xE4: element j%4 has code j%4 */
        float e1 = (float)((3 - j % 4) - 1) * 2.0f;      /* 0x1B: element j%4 has code 3-j%4 */
        if (out[j] != e0 || out[64 + j] != e1) ok = 0;
    }
    TEST_ASSERT(ok, "64-element blocks decode with their own scale");
    /* The 128 decoder reads the same bytes differently: a wrong pick changes values. */
    float wrong[128];
    gguf_dequant_q2_0(wrong, blk, 128);
    TEST_ASSERT(memcmp(wrong, out, sizeof(out)) != 0, "128 decoder disagrees on 64-layout data");
}

int main(void) {
    RUN_TEST(test_detects_both_layouts);
    RUN_TEST(test_count_not_multiple_of_128_is_g64);
    RUN_TEST(test_truncated_q2_0_is_rejected);
    RUN_TEST(test_element_count_overflow_is_rejected);
    RUN_TEST(test_g64_dequant);
    TEST_SUMMARY();
}
