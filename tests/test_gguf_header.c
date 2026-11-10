/*
 * test_gguf_header.c — GGUF header parsing: little-endian field reads,
 * general.alignment, and the refusal of big-endian files and hosts
 * (portability audit 1.13/1.14, Phase 0.3).
 *
 * The writer below emits every field byte by byte in little-endian order, so
 * the expected values hold whatever the host byte order is.
 */
#include "core/gguf_reader.h"
#include "test_harness.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ── Little-endian GGUF writer ─────────────────────────────────────────── */
typedef struct {
    uint8_t *b;
    size_t   n, cap;
    int      big_endian; /* write numbers in big-endian order (BE GGUF) */
} W;

static void w_bytes(W *w, const void *src, size_t n) {
    if (w->n + n > w->cap) {
        w->cap = (w->n + n) * 2 + 256;
        w->b = (uint8_t *)realloc(w->b, w->cap);
    }
    memcpy(w->b + w->n, src, n);
    w->n += n;
}
static void w_uint(W *w, uint64_t v, int nbytes) {
    uint8_t t[8];
    for (int i = 0; i < nbytes; i++) {
        int shift = w->big_endian ? 8 * (nbytes - 1 - i) : 8 * i;
        t[i] = (uint8_t)(v >> shift);
    }
    w_bytes(w, t, (size_t)nbytes);
}
static void w_str(W *w, const char *s) { w_uint(w, strlen(s), 8); w_bytes(w, s, strlen(s)); }
static void w_key(W *w, const char *k, GGUFValType t) { w_str(w, k); w_uint(w, (uint32_t)t, 4); }
static void w_pad(W *w, size_t align) { while (w->n % align) { uint8_t z = 0; w_bytes(w, &z, 1); } }

/* One F32 tensor "t" of 4 elements, payload bytes 0xA0..0xAF at the data
 * region. Metadata: the scalar keys below, plus general.alignment = align_val
 * (stored as align_type) when has_align. The data region is padded to `pad`;
 * *hdr_end is where the tensor info ends (before padding). */
static uint8_t *build(size_t *out_n, int has_align, uint32_t align_val, GGUFValType align_type,
                      size_t pad, size_t *data_off, size_t *hdr_end) {
    W w = {0};
    w_bytes(&w, "GGUF", 4);
    w_uint(&w, 3, 4);                 /* version */
    w_uint(&w, 1, 8);                 /* n_tensors */
    w_uint(&w, has_align ? 8 : 7, 8); /* n_kv */
    w_key(&w, "general.architecture", GGUF_VAL_STRING); w_str(&w, "llama");
    w_key(&w, "t.u16", GGUF_VAL_UINT16);  w_uint(&w, 0xBEEF, 2);
    w_key(&w, "t.u32", GGUF_VAL_UINT32);  w_uint(&w, 0x12345678u, 4);
    w_key(&w, "t.i64", GGUF_VAL_INT64);   w_uint(&w, (uint64_t)-5, 8);
    w_key(&w, "t.f32", GGUF_VAL_FLOAT32); w_uint(&w, 0x40490FDBu, 4);           /* 3.14159274f */
    w_key(&w, "t.f64", GGUF_VAL_FLOAT64); w_uint(&w, 0x4005BF0A8B145769ull, 8); /* e */
    /* Filler: puts the end of the tensor info at 272 with the alignment key,
     * where 32-, 64-, 128- and 256-byte rounding all give different offsets. */
    w_key(&w, "t.fill", GGUF_VAL_STRING); w_str(&w, "");
    if (has_align) {
        w_key(&w, "general.alignment", align_type);
        w_uint(&w, align_val, align_type == GGUF_VAL_UINT64 ? 8 : 4);
    }
    w_str(&w, "t");
    w_uint(&w, 1, 4);                 /* n_dims */
    w_uint(&w, 4, 8);                 /* dims[0] */
    w_uint(&w, GGUF_TYPE_F32, 4);
    w_uint(&w, 0, 8);                 /* offset */
    *hdr_end = w.n;
    w_pad(&w, pad);
    *data_off = w.n;
    for (uint8_t i = 0; i < 16; i++) { uint8_t v = (uint8_t)(0xA0 + i); w_bytes(&w, &v, 1); }
    *out_n = w.n;
    return w.b;
}

/* Copy into an exact-size heap buffer so ASan flags any read past the end. */
static uint8_t *exact(const uint8_t *src, size_t n) {
    uint8_t *b = (uint8_t *)malloc(n);
    memcpy(b, src, n);
    return b;
}

/* Run gguf_read_header with stderr captured into msg. */
static TernaryError parse_capture(GGUFHeader *hdr, const uint8_t *buf, size_t n,
                                  char *msg, size_t msg_sz) {
    int fds[2];
    msg[0] = '\0';
    if (pipe(fds) != 0) return gguf_read_header(hdr, buf, n);
    fflush(stderr);
    int saved = dup(2);
    dup2(fds[1], 2);
    TernaryError err = gguf_read_header(hdr, buf, n);
    fflush(stderr);
    dup2(saved, 2);
    close(saved);
    close(fds[1]);
    ssize_t r = read(fds[0], msg, msg_sz - 1);
    msg[r > 0 ? r : 0] = '\0';
    close(fds[0]);
    return err;
}

static void test_little_endian_fields(void) {
    size_t n, off, he;
    uint8_t *buf = build(&n, 0, 0, GGUF_VAL_UINT32, 32, &off, &he);
    GGUFHeader *hdr = (GGUFHeader *)calloc(1, sizeof(*hdr));
    TEST_ASSERT(gguf_read_header(hdr, buf, n) == TN_OK, "LE file parses");
    TEST_ASSERT(hdr->version == 3 && hdr->n_tensors == 1 && hdr->n_meta == 7, "counts");
    TEST_ASSERT(strcmp(hdr->arch, "llama") == 0, "arch string");
    const GGUFMeta *m = gguf_meta_find(hdr, "t.u16");
    TEST_ASSERT(m && m->val.u16 == 0xBEEF, "u16 read LE");
    TEST_ASSERT(gguf_meta_u32(hdr, "t.u32", 0) == 0x12345678u, "u32 read LE");
    m = gguf_meta_find(hdr, "t.i64");
    TEST_ASSERT(m && m->val.i64 == -5, "i64 read LE");
    TEST_ASSERT(gguf_meta_f32(hdr, "t.f32", 0.0f) == 3.14159274f, "f32 read LE");
    m = gguf_meta_find(hdr, "t.f64");
    TEST_ASSERT(m && m->val.f64 == 2.718281828459045, "f64 read LE");
    const GGUFTensor *t = gguf_find_tensor(hdr, "t");
    TEST_ASSERT(t && t->dims[0] == 4 && t->type == GGUF_TYPE_F32, "tensor info");
    TEST_ASSERT(hdr->alignment == 32, "default alignment is 32");
    TEST_ASSERT(t && t->data == buf + off && ((const uint8_t *)t->data)[0] == 0xA0,
                "tensor data at the 32-aligned data region");
    gguf_header_free(hdr);
    free(hdr);
    free(buf);
}

/* general.alignment = 64/128/256: the data region moves; with the old fixed
 * 32 the tensor pointer would land on padding instead of the payload. */
static void test_non_default_alignment(void) {
    static const uint32_t aligns[] = { 64, 128, 256 };
    for (size_t i = 0; i < sizeof(aligns) / sizeof(aligns[0]); i++) {
        size_t n, off, he;
        uint8_t *buf = build(&n, 1, aligns[i], GGUF_VAL_UINT32, aligns[i], &off, &he);
        GGUFHeader *hdr = (GGUFHeader *)calloc(1, sizeof(*hdr));
        char msg[96];
        snprintf(msg, sizeof(msg), "alignment %u: fixture differs from 32-alignment", aligns[i]);
        TEST_ASSERT(((he + 31) & ~(size_t)31) != off, msg);
        snprintf(msg, sizeof(msg), "alignment %u parses", aligns[i]);
        TEST_ASSERT(gguf_read_header(hdr, buf, n) == TN_OK, msg);
        const GGUFTensor *t = gguf_find_tensor(hdr, "t");
        snprintf(msg, sizeof(msg), "alignment %u: data region at offset %zu", aligns[i], off);
        TEST_ASSERT(hdr->alignment == aligns[i] && hdr->data_region == buf + off, msg);
        TEST_ASSERT(t && t->data == buf + off && ((const uint8_t *)t->data)[15] == 0xAF,
                    "tensor data read from the aligned region");
        gguf_header_free(hdr);
        free(hdr);
        free(buf);
    }
}

static void test_bad_alignment_refused(void) {
    struct { uint32_t v; GGUFValType t; const char *what; } cases[] = {
        { 48, GGUF_VAL_UINT32, "alignment 48 (not a power of two)" },
        { 0,  GGUF_VAL_UINT32, "alignment 0" },
        { 64, GGUF_VAL_UINT64, "alignment stored as u64" },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        size_t n, off, he;
        uint8_t *buf = build(&n, 1, cases[i].v, cases[i].t, 64, &off, &he);
        GGUFHeader *hdr = (GGUFHeader *)calloc(1, sizeof(*hdr));
        char err[256];
        TernaryError e = parse_capture(hdr, buf, n, err, sizeof(err));
        TEST_ASSERT(e != TN_OK && strstr(err, "general.alignment") != NULL, cases[i].what);
        gguf_header_free(hdr);
        free(hdr);
        free(buf);
    }
}

/* A big-endian GGUF (llama.cpp gguf_convert_endian.py <f> big): magic bytes
 * "GGUF", every number big-endian. It must be refused with a clear message. */
static void test_big_endian_file_refused(void) {
    W w = {0};
    w.big_endian = 1;
    w_bytes(&w, "GGUF", 4);
    w_uint(&w, 3, 4);
    w_uint(&w, 0, 8);
    w_uint(&w, 0, 8);
    w_pad(&w, 32);
    GGUFHeader *hdr = (GGUFHeader *)calloc(1, sizeof(*hdr));
    char err[256];
    TernaryError e = parse_capture(hdr, w.b, w.n, err, sizeof(err));
    TEST_ASSERT(e == TN_ERR_UNSUPPORTED, "BE file -> TN_ERR_UNSUPPORTED");
    TEST_ASSERT(strstr(err, "big-endian") != NULL, "BE file -> message says big-endian");
    gguf_header_free(hdr);

    /* Magic written as a big-endian u32 ("FUGG"): refused, named as BE. */
    memcpy(w.b, "FUGG", 4);
    e = parse_capture(hdr, w.b, w.n, err, sizeof(err));
    TEST_ASSERT(e == TN_ERR_INVALID_MAGIC, "FUGG magic -> TN_ERR_INVALID_MAGIC");
    TEST_ASSERT(strstr(err, "big-endian") != NULL, "FUGG magic -> message says big-endian");

    /* Anything else is just a bad magic. */
    memcpy(w.b, "GGML", 4);
    e = parse_capture(hdr, w.b, w.n, err, sizeof(err));
    TEST_ASSERT(e == TN_ERR_INVALID_MAGIC && strstr(err, "bad magic") != NULL, "GGML -> bad magic");
    free(hdr);
    free(w.b);
}

static void test_magic_helpers(void) {
    TEST_ASSERT(gguf_magic_ok("GGUF"), "GGUF bytes accepted");
    TEST_ASSERT(!gguf_magic_ok("FUGG"), "FUGG bytes rejected");
    TEST_ASSERT(tn_big_endian_host_error() == NULL, "LE host is accepted");
}

/* A file cut inside a scalar metadata value fails instead of reading past
 * the buffer (ASan would report the overread). */
static void test_truncated_scalar(void) {
    W w = {0};
    w_bytes(&w, "GGUF", 4);
    w_uint(&w, 3, 4);
    w_uint(&w, 0, 8);
    w_uint(&w, 1, 8);
    w_key(&w, "t.u64", GGUF_VAL_UINT64);
    w_uint(&w, 7, 3);                 /* 3 of the 8 value bytes */
    uint8_t *buf = exact(w.b, w.n);
    GGUFHeader *hdr = (GGUFHeader *)calloc(1, sizeof(*hdr));
    char err[256];
    TEST_ASSERT(parse_capture(hdr, buf, w.n, err, sizeof(err)) != TN_OK, "truncated u64 fails");
    gguf_header_free(hdr);
    free(hdr);
    free(buf);
    free(w.b);
}

/* On a big-endian host (s390x under qemu) the reader refuses every file with
 * one clear message; nothing else is meaningful there. */
static void test_big_endian_host_refused(void) {
    const char *be = tn_big_endian_host_error();
    TEST_ASSERT(be && strcmp(be, "davros does not support big-endian hosts yet") == 0,
                "BE host: refusal message");
    size_t n, off, he;
    uint8_t *buf = build(&n, 0, 0, GGUF_VAL_UINT32, 32, &off, &he);
    GGUFHeader *hdr = (GGUFHeader *)calloc(1, sizeof(*hdr));
    char err[256];
    TEST_ASSERT(parse_capture(hdr, buf, n, err, sizeof(err)) == TN_ERR_UNSUPPORTED &&
                strstr(err, "big-endian hosts") != NULL, "BE host: gguf_read_header refuses");
    printf("  %s", err);
    gguf_header_free(hdr);
    free(hdr);
    free(buf);
}

/* A tokenizer-only GGUF (no tensors) ends right after its metadata, with no
 * padding: llama.cpp's models/ggml-vocab-*.gguf are written this way. */
static void test_no_tensors_unpadded(void) {
    W w = {0};
    w_bytes(&w, "GGUF", 4);
    w_uint(&w, 3, 4);
    w_uint(&w, 0, 8);
    w_uint(&w, 1, 8);
    w_key(&w, "general.architecture", GGUF_VAL_STRING); w_str(&w, "llama");
    TEST_ASSERT(w.n % 32 != 0, "fixture is not 32-aligned");
    uint8_t *buf = exact(w.b, w.n);
    GGUFHeader *hdr = (GGUFHeader *)calloc(1, sizeof(*hdr));
    TEST_ASSERT(gguf_read_header(hdr, buf, w.n) == TN_OK, "0-tensor unpadded file parses");
    TEST_ASSERT(strcmp(hdr->arch, "llama") == 0 && hdr->data_region_size == 0, "metadata read, empty data");
    gguf_header_free(hdr);
    free(hdr);
    free(buf);
    free(w.b);
}

int main(void) {
    printf("=== GGUF header tests ===\n");
    if (tn_big_endian_host_error()) {
        RUN_TEST(test_big_endian_host_refused);
        TEST_SUMMARY();
    }
    RUN_TEST(test_magic_helpers);
    RUN_TEST(test_little_endian_fields);
    RUN_TEST(test_non_default_alignment);
    RUN_TEST(test_bad_alignment_refused);
    RUN_TEST(test_big_endian_file_refused);
    RUN_TEST(test_truncated_scalar);
    RUN_TEST(test_no_tensors_unpadded);
    TEST_SUMMARY();
}
