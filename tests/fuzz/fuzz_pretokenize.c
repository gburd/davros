/*
 * tests/fuzz/fuzz_pretokenize.c — the tokenizer's pre-tokenizer and encoder
 * on arbitrary bytes, invalid UTF-8 included (row 1-21).
 *
 * Every prompt, message and tool result reaches tokenizer_encode(), which
 * splits it with pretokenize() by the vocabulary's tokenizer.ggml.pre.
 * The input's first byte picks one of the pre-tokenizer types, its second
 * the vocabulary; the rest is the text. It goes through:
 *   - pretokenize() as tokenizer_encode() calls it (len + 1 fragments),
 *     checked against its contract (pretokenize.h): the fragments cover
 *     the input exactly, in order, and never split a UTF-8 sequence that
 *     tn_utf8_decode() reads as one;
 *   - tokenizer_neutralize_control() and tokenizer_encode() of a small
 *     byte-level BPE and a SentencePiece vocabulary, loaded from GGUF
 *     metadata by tokenizer_load_from_gguf() as the server loads a model's,
 *     then tokenizer_decode() of every id the encode wrote.
 */
#include "core/gguf_reader.h"
#include "tokenizer/pretokenize.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_gguf.h"
#include "tokenizer/unicode.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FUZZ_NAME "pretokenize"

/* ── A GGUF tokenizer, built in memory as tests/test_tokenizer_types.c does ── */

typedef struct { uint8_t *b; size_t n, cap; uint64_t n_kv; } Buf;

static void put(Buf *g, const void *p, size_t n) {
    if (g->n + n > g->cap) {
        g->cap = (g->n + n) * 2 + 1024;
        g->b = (uint8_t *)realloc(g->b, g->cap);
        if (!g->b) abort();
    }
    memcpy(g->b + g->n, p, n);
    g->n += n;
}
static void put_u32(Buf *g, uint32_t v) { put(g, &v, 4); }
static void put_u64(Buf *g, uint64_t v) { put(g, &v, 8); }
static void put_str(Buf *g, const char *s) { put_u64(g, strlen(s)); put(g, s, strlen(s)); }
static void key(Buf *g, const char *k, uint32_t type) {
    put_str(g, k);
    put_u32(g, type);
    g->n_kv++;
}
static void kv_str(Buf *g, const char *k, const char *v) { key(g, k, 8); put_str(g, v); }
static void kv_strs(Buf *g, const char *k, const char *const *v, int n) {
    key(g, k, 9); put_u32(g, 8); put_u64(g, (uint64_t)n);
    for (int i = 0; i < n; i++) put_str(g, v[i]);
}
static void kv_i32s(Buf *g, const char *k, const int32_t *v, int n) {
    key(g, k, 9); put_u32(g, 5); put_u64(g, (uint64_t)n); put(g, v, (size_t)n * 4);
}
static void kv_f32s(Buf *g, const char *k, const float *v, int n) {
    key(g, k, 9); put_u32(g, 6); put_u64(g, (uint64_t)n); put(g, v, (size_t)n * 4);
}

/* Loads a tokenizer from the GGUF metadata in body. Aborts when it does
 * not load: the vocabularies below are known good. */
static void load(Tokenizer *t, Buf *body) {
    Buf g = { 0 };
    put_u32(&g, 0x46554747u);   /* "GGUF" */
    put_u32(&g, 3);
    put_u64(&g, 0);
    put_u64(&g, body->n_kv);
    put(&g, body->b, body->n);
    uint8_t pad[64] = { 0 };
    put(&g, pad, sizeof(pad));
    GGUFHeader h;
    memset(&h, 0, sizeof(h));
    memset(t, 0, sizeof(*t));
    if (gguf_read_header(&h, g.b, g.n) != TN_OK || tokenizer_load_from_gguf(t, &h) != TN_OK)
        abort();
    gguf_header_free(&h);
    free(g.b);
    free(body->b);
}

/* A GPT-2 byte-level vocabulary: the 256 byte pieces, a few merges, and
 * control and user-defined specials; pre is the pre-tokenizer name. */
static void load_bpe(Tokenizer *t, const char *pre) {
    static char bytes[256][3];
    const char *toks[256 + 8];
    int32_t ty[256 + 8];
    int n = 0;
    for (int b = 0, extra = 0; b < 256; b++) {
        int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        uint32_t cp = printable ? (uint32_t)b : 256u + (uint32_t)extra++;
        if (cp < 0x80) {
            bytes[b][0] = (char)cp;
            bytes[b][1] = 0;
        } else {
            bytes[b][0] = (char)(0xC0 | (cp >> 6));
            bytes[b][1] = (char)(0x80 | (cp & 0x3F));
            bytes[b][2] = 0;
        }
        toks[n] = bytes[b];
        ty[n++] = 1;
    }
    static const char *const more[] = { "he", "ll", "hell", "hello", "\xC4\xA0hello",
                                         "<|im_start|>", "<|im_end|>", "<think>" };
    static const int32_t more_ty[] = { 1, 1, 1, 1, 1, 3, 3, 4 };
    for (int i = 0; i < 8; i++) { toks[n] = more[i]; ty[n++] = more_ty[i]; }
    static const char *const merges[] = { "h e", "l l", "he ll", "hell o", "\xC4\xA0 hello" };
    Buf b = { 0 };
    kv_str(&b, "tokenizer.ggml.model", "gpt2");
    kv_str(&b, "tokenizer.ggml.pre", pre);
    kv_strs(&b, "tokenizer.ggml.tokens", toks, n);
    kv_i32s(&b, "tokenizer.ggml.token_type", ty, n);
    kv_strs(&b, "tokenizer.ggml.merges", merges, 5);
    load(t, &b);
}

/* A SentencePiece vocabulary with <0xHH> byte fallback. */
static void load_spm(Tokenizer *t) {
    static char hex[256][7];
    const char *toks[3 + 256 + 6];
    float sc[3 + 256 + 6];
    int32_t ty[3 + 256 + 6];
    int n = 0;
    toks[n] = "<unk>"; sc[n] = 0; ty[n++] = 2;
    toks[n] = "<s>"; sc[n] = 0; ty[n++] = 3;
    toks[n] = "</s>"; sc[n] = 0; ty[n++] = 3;
    for (int b = 0; b < 256; b++) {
        snprintf(hex[b], sizeof(hex[b]), "<0x%02X>", b);
        toks[n] = hex[b]; sc[n] = 0; ty[n++] = 6;
    }
    static const char *const pieces[] = { "\xE2\x96\x81", "h", "e", "\xE2\x96\x81he", "llo",
                                          "\xE2\x96\x81hello" };
    static const float scores[] = { -1, -2, -2, -3, -4, -1 };
    for (int i = 0; i < 6; i++) { toks[n] = pieces[i]; sc[n] = scores[i]; ty[n++] = 1; }
    Buf b = { 0 };
    kv_str(&b, "tokenizer.ggml.model", "llama");
    kv_strs(&b, "tokenizer.ggml.tokens", toks, n);
    kv_f32s(&b, "tokenizer.ggml.scores", sc, n);
    kv_i32s(&b, "tokenizer.ggml.token_type", ty, n);
    load(t, &b);
}

/* ── The checks ─────────────────────────────────────────────────────────── */

/* pretokenize()'s contract on text[0..len). */
static void check_fragments(PretokType type, const char *text, size_t len) {
    size_t *st = (size_t *)malloc((len + 1) * sizeof(size_t));
    size_t *ln = (size_t *)malloc((len + 1) * sizeof(size_t));
    if (!st || !ln) { free(st); free(ln); return; }
    int nf = pretokenize(type, text, len, st, ln, (int)(len + 1));
    if (nf < 0 && len > 0) abort();   /* len + 1 fragments always suffice */
    size_t at = 0;
    for (int i = 0; i < nf; i++) {
        if (st[i] != at || ln[i] == 0) abort();   /* a gap, an overlap or an empty fragment */
        at += ln[i];
        if (at > len) abort();
        /* A fragment ends where a code point does. */
        size_t p = st[i];
        while (p < at) {
            size_t k;
            (void)tn_utf8_decode(text + p, len - p, &k);
            if (k == 0) abort();
            p += k;
        }
        if (p != at) abort();
    }
    if (nf > 0 && at != len) abort();   /* the fragments do not cover the input */
    free(st);
    free(ln);
}

static void encode(Tokenizer *t, const char *text, size_t len) {
    char *safe = tokenizer_neutralize_control(t, text);
    int cap = (int)(len * 4 + 16);
    int *ids = (int *)malloc((size_t)cap * sizeof(int));
    if (safe && ids) {
        int n = tokenizer_encode(t, safe, strlen(safe), ids, cap);
        for (int i = 0; i < n; i++) {
            if (ids[i] < 0 || ids[i] >= t->vocab_size) abort();
            (void)tokenizer_decode(t, i ? ids[i - 1] : -1, ids[i]);
        }
    }
    free(ids);
    free(safe);
}

/* The names of tokenizer.ggml.pre the byte-level vocabularies are built
 * with, one per pipeline family. */
static const char *const PRE_NAMES[] = { "gpt2", "llama3", "qwen2", "deepseek-v3", "kimi-k2",
                                         "tekken", "gpt-4o", "falcon", "starcoder", "gemma4" };
#define N_PRE ((int)(sizeof(PRE_NAMES) / sizeof(PRE_NAMES[0])))

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    static Tokenizer bpe[N_PRE], spm;
    static int loaded;
    if (!loaded) {
        for (int i = 0; i < N_PRE; i++) load_bpe(&bpe[i], PRE_NAMES[i]);
        load_spm(&spm);
        loaded = 1;
    }
    if (size < 2) return 0;
    const char *text = (const char *)data + 2;
    const size_t len = size - 2;
    const PretokType type = (PretokType)(data[0] % (PRETOK_KIMI_K2 + 1));
    check_fragments(type, text, len);
    /* The encoders take NUL-terminated text (a prompt is a C string). */
    char *z = (char *)malloc(len + 1);
    if (!z) return 0;
    memcpy(z, text, len);
    z[len] = '\0';
    const int v = data[1] % (N_PRE + 1);
    encode(v == N_PRE ? &spm : &bpe[v], z, strlen(z));
    free(z);
    return 0;
}

#include "fuzz_main.h"
