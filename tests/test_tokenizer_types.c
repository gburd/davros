/*
 * tests/test_tokenizer_types.c — the GGUF vocabulary types on synthetic
 * vocabularies built in memory (no fixtures): SentencePiece ("llama"),
 * WordPiece ("bert"), SentencePiece-style BPE ("gemma4") and byte-level BPE
 * ("gpt2") and SentencePiece Unigram ("t5"). Checks merge order, the U+2581 space handling, <0xHH> byte
 * fallback, WordPiece normalization and [UNK], special tokens, and that
 * decode(encode(x)) == x for each type (llama.cpp's detokenize rules).
 * llama.cpp's own test vectors run in test_tokenizer_vocab.c.
 */
#include "test_harness.h"
#include "core/gguf_reader.h"
#include "core/text_file.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_gguf.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

/* ── In-memory GGUF writer (v3, metadata only) ─────────────────────────── */

typedef struct { uint8_t *b; size_t n, cap; int n_kv; } Buf;

static void put(Buf *g, const void *p, size_t n) {
    if (g->n + n > g->cap) {
        g->cap = (g->n + n) * 2 + 1024;
        g->b = (uint8_t *)realloc(g->b, g->cap);
    }
    memcpy(g->b + g->n, p, n);
    g->n += n;
}
static void put_u32(Buf *g, uint32_t v) { put(g, &v, 4); }
static void put_u64(Buf *g, uint64_t v) { put(g, &v, 8); }
static void put_str(Buf *g, const char *s) { put_u64(g, strlen(s)); put(g, s, strlen(s)); }
static void key(Buf *g, const char *k, uint32_t type) { put_str(g, k); put_u32(g, type); g->n_kv++; }
static void kv_str(Buf *g, const char *k, const char *v) { key(g, k, 8); put_str(g, v); }
static void kv_u32(Buf *g, const char *k, uint32_t v) { key(g, k, 4); put_u32(g, v); }
static void kv_bool(Buf *g, const char *k, int v) { uint8_t b = (uint8_t)v; key(g, k, 7); put(g, &b, 1); }
static void kv_strs(Buf *g, const char *k, const char *const *v, int n) {
    key(g, k, 9); put_u32(g, 8); put_u64(g, (uint64_t)n);
    for (int i = 0; i < n; i++) put_str(g, v[i]);
}
static void kv_f32s(Buf *g, const char *k, const float *v, int n) {
    key(g, k, 9); put_u32(g, 6); put_u64(g, (uint64_t)n); put(g, v, (size_t)n * 4);
}
static void kv_i32s(Buf *g, const char *k, const int32_t *v, int n) {
    key(g, k, 9); put_u32(g, 5); put_u64(g, (uint64_t)n); put(g, v, (size_t)n * 4);
}

static void kv_u8s(Buf *g, const char *k, const uint8_t *v, int n) {
    key(g, k, 9); put_u32(g, 0); put_u64(g, (uint64_t)n); put(g, v, (size_t)n);
}

static GGUFHeader g_hdr;

/* Builds the header bytes around the metadata in body and loads a tokenizer. */
static int load(Tokenizer *t, Buf *body) {
    Buf g = { 0 };
    put_u32(&g, 0x46554747u);   /* "GGUF" */
    put_u32(&g, 3);
    put_u64(&g, 0);
    put_u64(&g, (uint64_t)body->n_kv);
    put(&g, body->b, body->n);
    uint8_t pad[64] = { 0 };    /* data region (none): see test_tokenizer_vocab.c */
    put(&g, pad, sizeof(pad));
    memset(&g_hdr, 0, sizeof(g_hdr));
    memset(t, 0, sizeof(*t));
    int ok = gguf_read_header(&g_hdr, g.b, g.n) == TN_OK && tokenizer_load_from_gguf(t, &g_hdr) == TN_OK;
    gguf_header_free(&g_hdr);
    free(g.b);
    free(body->b);
    return ok;
}

static int encode(Tokenizer *t, const char *s, int *ids) { return tokenizer_encode(t, s, strlen(s), ids, 256); }

static int same(const int *a, int na, const int *b, int nb) {
    return na == nb && (na == 0 || memcmp(a, b, (size_t)na * sizeof(int)) == 0);
}

/* llama.cpp detokenize: concatenated pieces; the leading space an
 * add_space_prefix put in front is dropped. */
static const char *decode(Tokenizer *t, const int *ids, int n) {
    static char out[1024];
    size_t k = 0;
    for (int i = 0; i < n; i++) {
        const char *p = tokenizer_decode(t, i ? ids[i - 1] : -1, ids[i]);
        if (i == 0 && t->add_space_prefix && p[0] == ' ') p++;
        size_t l = strlen(p);
        memcpy(out + k, p, l);
        k += l;
    }
    out[k] = '\0';
    return out;
}

#define EXPECT_IDS(t, s, ...) do { \
    int _w[] = { __VA_ARGS__ }, _g[256]; \
    int _n = encode(t, s, _g); \
    int _ok = same(_g, _n, _w, (int)(sizeof(_w) / sizeof(_w[0]))); \
    TEST_ASSERT(_ok, "encode " #s); \
    if (!_ok) { printf("    got:"); for (int _i = 0; _i < _n; _i++) printf(" %d", _g[_i]); printf("\n"); } \
} while (0)

#define EXPECT_ROUNDTRIP(t, s) do { \
    int _g[256]; int _n = encode(t, s, _g); \
    const char *_d = decode(t, _g, _n); \
    TEST_ASSERT(_n > 0 && strcmp(_d, s) == 0, "round trip " #s); \
    if (strcmp(_d, s) != 0) printf("    decoded [%s]\n", _d); \
} while (0)

/* ── SentencePiece ─────────────────────────────────────────────────────── */

#define SP "\xE2\x96\x81"   /* U+2581 */

enum { S_UNK, S_BOS, S_EOS, S_B00 };   /* then 256 byte tokens, then pieces */
/* merge path: ▁h -> ▁he, ll -> llo, ▁he+llo -> ▁hello; ▁w, or -> ▁wor, ld -> ▁world */
static const char *const SPM_PIECES[] = { SP, "h", "e", "l", "o", SP "h", "he", "ll", "llo", SP "hello",
                                          "w", "r", "d", SP "w", "or", "ld", SP "world", "x",
                                          SP "he", SP "wor" };
static const float SPM_SCORES[] = { -1, -2, -2, -2, -2, -3, -4, -5, -6, -1, -2, -2, -2, -3, -4, -5, -1, -2,
                                    -3.5f, -3.6f };
enum { N_SPM_PIECES = (int)(sizeof(SPM_PIECES) / sizeof(SPM_PIECES[0])) };
#define SPM_ID(i) (S_B00 + 256 + (i))

static int load_spm(Tokenizer *t, int add_space_prefix) {
    static char hex[256][7];
    const char *toks[3 + 256 + N_SPM_PIECES];
    float sc[3 + 256 + N_SPM_PIECES];
    int32_t ty[3 + 256 + N_SPM_PIECES];
    int n = 0;
    toks[n] = "<unk>"; sc[n] = 0; ty[n++] = 2;
    toks[n] = "<s>"; sc[n] = 0; ty[n++] = 3;
    toks[n] = "</s>"; sc[n] = 0; ty[n++] = 3;
    for (int b = 0; b < 256; b++) {
        snprintf(hex[b], sizeof(hex[b]), "<0x%02X>", b);
        toks[n] = hex[b]; sc[n] = 0; ty[n++] = 6;
    }
    for (int i = 0; i < N_SPM_PIECES; i++) { toks[n] = SPM_PIECES[i]; sc[n] = SPM_SCORES[i]; ty[n++] = 1; }
    Buf b = { 0 };
    kv_str(&b, "tokenizer.ggml.model", "llama");
    kv_strs(&b, "tokenizer.ggml.tokens", toks, n);
    kv_f32s(&b, "tokenizer.ggml.scores", sc, n);
    kv_i32s(&b, "tokenizer.ggml.token_type", ty, n);
    kv_u32(&b, "tokenizer.ggml.bos_token_id", S_BOS);
    kv_u32(&b, "tokenizer.ggml.eos_token_id", S_EOS);
    if (add_space_prefix >= 0) kv_bool(&b, "tokenizer.ggml.add_space_prefix", add_space_prefix);
    return load(t, &b);
}

static void test_spm(void) {
    Tokenizer t;
    TEST_ASSERT(load_spm(&t, -1), "load SPM vocab");
    TEST_ASSERT(t.vocab_type == TN_VOCAB_SPM && t.add_space_prefix == 1 && t.add_bos_token == 1,
                "llama model: SentencePiece, space prefix and BOS by default");
    /* "▁hello" (-1) beats every other pair once its parts exist */
    EXPECT_IDS(&t, "hello world", SPM_ID(9), SPM_ID(16));
    /* the space prefix applies again after a special token */
    EXPECT_IDS(&t, "hello</s>world", SPM_ID(9), S_EOS, SPM_ID(16));
    /* characters without a piece fall back to <0xHH> bytes: "é" = C3 A9 */
    EXPECT_IDS(&t, "x\xC3\xA9", SPM_ID(0), SPM_ID(17), S_B00 + 0xC3, S_B00 + 0xA9);
    int none[4];
    TEST_ASSERT(encode(&t, "", none) == 0, "empty text: no tokens");
    /* <unk> (token type UNKNOWN) is a special, as llama.cpp's cache, and
     * control: neutralised text keeps it as characters */
    EXPECT_IDS(&t, "hello<unk>", SPM_ID(9), S_UNK);
    {
        char *safe = tokenizer_neutralize_control(&t, "<unk>");
        int ids[16], n = safe ? encode(&t, safe, ids) : -1, leak = 0;
        for (int i = 0; i < n; i++) leak |= ids[i] == S_UNK;
        TEST_ASSERT(n > 0 && !leak, "neutralised <unk> is plain text");
        free(safe);
    }
    EXPECT_ROUNDTRIP(&t, "hello world");
    EXPECT_ROUNDTRIP(&t, "hello  world\n");
    EXPECT_ROUNDTRIP(&t, "x\xC3\xA9 \xF0\x9F\x9A\x80!");   /* bytes back to UTF-8 */
    TEST_ASSERT(strcmp(tokenizer_decode(&t, S_BOS, SPM_ID(9)), "hello") == 0, "after BOS the prefix space is dropped");
    TEST_ASSERT(strcmp(tokenizer_decode(&t, SPM_ID(9), SPM_ID(16)), " world") == 0, "U+2581 decodes to a space");
    tokenizer_free(&t);

    TEST_ASSERT(load_spm(&t, 0), "load SPM vocab, add_space_prefix=false");
    EXPECT_IDS(&t, "hello world", SPM_ID(6), SPM_ID(8), SPM_ID(16));
    tokenizer_free(&t);
}

/* An old Gemma 1 GGUF: no add_space_prefix, turn markers typed NORMAL. They
 * load as today's converter writes them (no dummy prefix, markers control),
 * which gives transformers' ids; another SPM architecture keeps the file's
 * types and the SPM default prefix. */
static int load_old_gemma1(Tokenizer *t, const char *arch) {
    const char *toks[] = { "<pad>", "<eos>", "<bos>", "<unk>", "<start_of_turn>", "<end_of_turn>",
                           "\n", SP, "h", "i", "hi", SP "hi" };
    const float sc[] = { 0, 0, 0, 0, 0, 0, 0, -1, -2, -2, -1, -1 };
    const int32_t ty[] = { 3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1 };
    Buf b = { 0 };
    kv_str(&b, "general.architecture", arch);
    kv_str(&b, "tokenizer.ggml.model", "llama");
    kv_strs(&b, "tokenizer.ggml.tokens", toks, 12);
    kv_f32s(&b, "tokenizer.ggml.scores", sc, 12);
    kv_i32s(&b, "tokenizer.ggml.token_type", ty, 12);
    kv_u32(&b, "tokenizer.ggml.bos_token_id", 2);
    kv_u32(&b, "tokenizer.ggml.eos_token_id", 1);
    return load(t, &b);
}

static void test_old_gemma1_metadata(void) {
    Tokenizer t;
    TEST_ASSERT(load_old_gemma1(&t, "gemma"), "load old Gemma 1 vocab");
    TEST_ASSERT(t.add_space_prefix == 0, "gemma: no dummy prefix");
    EXPECT_IDS(&t, "<start_of_turn>hi<end_of_turn>\nhi", 4, 10, 5, 6, 10);
    int control = 0;
    for (int i = 0; i < t.n_special; i++)
        control |= t.special_token_ids[i] == 5 && t.special_is_control[i];
    TEST_ASSERT(control, "gemma: <end_of_turn> is control (user text cannot write it)");
    tokenizer_free(&t);

    TEST_ASSERT(load_old_gemma1(&t, "llama"), "load the same vocab as llama");
    TEST_ASSERT(t.add_space_prefix == 1, "llama: the SPM default prefix");
    int special = 0;
    for (int i = 0; i < t.n_special; i++) special |= t.special_token_ids[i] == 5;
    TEST_ASSERT(!special, "llama: a NORMAL <end_of_turn> is not special");
    tokenizer_free(&t);
}

/* ── WordPiece ─────────────────────────────────────────────────────────── */

enum { W_PAD, W_UNK, W_CLS, W_SEP, W_HELLO, W_WOR, W_LD, W_BANG, W_CAFE, W_X, W_CH };
static const char *const WPM_TOKS[] = { "[PAD]", "[UNK]", "[CLS]", "[SEP]", SP "hello", SP "wor", "ld",
                                        SP "!", SP "cafe", SP "x", SP "\xE4\xB8\xAD" };

static void test_wpm(void) {
    int32_t ty[] = { 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1 };
    Buf b = { 0 };
    kv_str(&b, "tokenizer.ggml.model", "bert");
    kv_strs(&b, "tokenizer.ggml.tokens", WPM_TOKS, 11);
    kv_i32s(&b, "tokenizer.ggml.token_type", ty, 11);
    kv_u32(&b, "tokenizer.ggml.unknown_token_id", W_UNK);
    Tokenizer t;
    TEST_ASSERT(load(&t, &b), "load WPM vocab");
    TEST_ASSERT(t.vocab_type == TN_VOCAB_WPM, "bert model: WordPiece");
    /* lowercase, punctuation split off, longest match first */
    EXPECT_IDS(&t, "Hello World!", W_HELLO, W_WOR, W_LD, W_BANG);
    /* accents stripped (NFD), CJK characters are words of their own */
    EXPECT_IDS(&t, "Caf\xC3\xA9 x\xE4\xB8\xAD", W_CAFE, W_X, W_CH);
    /* a word that cannot be matched completely becomes [UNK] */
    EXPECT_IDS(&t, "hello zzz x", W_HELLO, W_UNK, W_X);
    int none[4];
    TEST_ASSERT(encode(&t, " \t\n", none) == 0, "whitespace only: no tokens");
    /* WordPiece pieces carry their own space: decode gives " hello world !" */
    int ids[256];
    int n = encode(&t, "Hello World!", ids);
    TEST_ASSERT(strcmp(decode(&t, ids, n), " hello world !") == 0, "WPM decode: U+2581 -> space");
    /* "worldz" matches "▁wor" "ld" past a cap of 2, then fails at "z": the
     * word becomes [UNK] and the result fits the cap */
    TEST_ASSERT(tokenizer_encode(&t, "hello worldz", 12, ids, 2) == 2 && ids[0] == W_HELLO && ids[1] == W_UNK,
                "WPM: a discarded word's overflow is discarded with it");
    tokenizer_free(&t);
}

/* ── RWKV world (rwkv) ─────────────────────────────────────────────────── */

/* Escaped entries as RWKV GGUFs store them: "\n" is the newline byte,
 * "\x41" is 'A', "\\" a backslash, "\t\t" two tabs. "\x62" repeats "b"
 * (the later id wins), and R_LONG holds 80 bytes. */
#define RQ10 "qqqqqqqqqq"
enum { R_S, R_NL, R_A, R_B, R_AB, R_ABC, R_BS, R_TT, R_HI, R_SPACE, R_HIPPO, R_B2, R_LONG };
static const char *const RWKV_TOKS[] = { "<s>", "\\n", "\\x41", "b", "Ab", "Abc", "\\\\",
                                         "\\t\\t", "hi", " ", "hippo", "\\x62",
                                         RQ10 RQ10 RQ10 RQ10 RQ10 RQ10 RQ10 RQ10 };

static void test_rwkv(void) {
    int32_t ty[] = { 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 };
    Buf b = { 0 };
    kv_str(&b, "tokenizer.ggml.model", "rwkv");
    kv_strs(&b, "tokenizer.ggml.tokens", RWKV_TOKS, 13);
    kv_i32s(&b, "tokenizer.ggml.token_type", ty, 13);
    Tokenizer t;
    TEST_ASSERT(load(&t, &b), "load RWKV vocab");
    TEST_ASSERT(t.vocab_type == TN_VOCAB_RWKV && !t.add_bos_token, "rwkv model: no BOS added");
    /* the longest unescaped match at each position */
    EXPECT_IDS(&t, "Abc\nAb hi", R_ABC, R_NL, R_AB, R_SPACE, R_HI);
    EXPECT_IDS(&t, "A\\\t\tb", R_A, R_BS, R_TT, R_B2);
    /* a byte no entry starts with is skipped (no unknown token) */
    EXPECT_IDS(&t, "AzA", R_A, R_A);
    /* the match backs off to the last entry passed: "hi" of "hipp", whose "p"s start none */
    EXPECT_IDS(&t, "hipphippo", R_HI, R_HIPPO);
    EXPECT_IDS(&t, RQ10 RQ10 RQ10 RQ10 RQ10 RQ10 RQ10 RQ10 "qA", R_LONG, R_A);
    int ids[256];
    int n = encode(&t, "Abc\nhi\\", ids);
    TEST_ASSERT(strcmp(decode(&t, ids, n), "Abc\nhi\\") == 0, "RWKV decode: the unescaped bytes");
    tokenizer_free(&t);
}

/* ── SentencePiece Unigram (t5) ────────────────────────────────────────── */

enum { U_BOS, U_PAD, U_EOS, U_UNK, U_SP, U_HELLO, U_HE, U_LLO, U_WORLD, U_A, U_B, U_H, U_E, U_L, U_O, U_X };
static const char *const UGM_TOKS[] = { "<s>", "<pad>", "</s>", "<unk>", SP, SP "hello", SP "he", "llo",
                                        SP "world", SP "a", SP "b", "h", "e", "l", "o", "<x>" };

/* A precompiled charsmap with the one entry "X" -> "a b", in the XCDA
 * layout llama.cpp walks: the root's BASE 1, so "X" (0x58) is node 0x59
 * (LCHECK 0x58, LEAF, BASE 1), whose value node 0x58 holds replacement
 * offset 0. The replacements follow the array. */
static int ugm_charsmap(uint8_t *out) {
    uint32_t a[300] = { 0 };
    a[0] = 1u << 10;
    a[0x59] = (1u << 10) | (1u << 8) | 0x58;
    a[0x58] = 1u << 31;
    const uint32_t blob = sizeof(a);
    memcpy(out, &blob, 4);
    memcpy(out + 4, a, sizeof(a));
    memcpy(out + 4 + sizeof(a), "a b", 4);
    return (int)(4 + sizeof(a) + 4);
}

/* merge_spaces: tokenizer.ggml.remove_extra_whitespaces; bad_map: 1 = the
 * charsmap header claims more bytes than it has, 2 = no valid <unk> id. */
static int load_ugm(Tokenizer *t, const char *model, int merge_spaces, int bad_map) {
    const float sc[] = { 0, 0, 0, 0, -6, -1, -2, -2, -1, -1, -1, -5, -5, -5, -5, 0 };
    const int32_t ty[] = { 3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4 };
    uint8_t map[1300];
    int nm = ugm_charsmap(map);
    if (bad_map == 1) map[1] = 0x10;
    Buf b = { 0 };
    kv_str(&b, "tokenizer.ggml.model", model);
    kv_strs(&b, "tokenizer.ggml.tokens", UGM_TOKS, 16);
    kv_f32s(&b, "tokenizer.ggml.scores", sc, 16);
    kv_i32s(&b, "tokenizer.ggml.token_type", ty, 16);
    kv_u32(&b, "tokenizer.ggml.unknown_token_id", bad_map == 2 ? 999u : (uint32_t)U_UNK);
    kv_bool(&b, "tokenizer.ggml.add_space_prefix", 1);
    kv_bool(&b, "tokenizer.ggml.remove_extra_whitespaces", merge_spaces);
    kv_u8s(&b, "tokenizer.ggml.precompiled_charsmap", map, nm);
    return load(t, &b);
}

static void test_ugm(void) {
    Tokenizer t;
    TEST_ASSERT(load_ugm(&t, "t5", 1, 0), "load Unigram vocab");
    TEST_ASSERT(t.vocab_type == TN_VOCAB_UGM && t.add_bos_token == 0, "t5 model: Unigram, no BOS by default");
    /* the best total score: "▁hello" (-1) over "▁he" "llo" (-4) */
    EXPECT_IDS(&t, "hello world", U_HELLO, U_WORLD);
    /* remove_extra_whitespaces: runs and the ends drop, every word gets "▁" */
    EXPECT_IDS(&t, "  hello   world ", U_HELLO, U_WORLD);
    /* code points without a piece are <unk>, a run of them one <unk> */
    EXPECT_IDS(&t, "hezz", U_HE, U_UNK);
    EXPECT_IDS(&t, "hez\xC3\xA9llo", U_HE, U_UNK, U_LLO);
    /* the charsmap replaces "X" by "a b", whose space splits words */
    EXPECT_IDS(&t, "X", U_A, U_B);
    /* a user-defined piece is split off before the search, as a special */
    EXPECT_IDS(&t, "he<x>", U_HE, U_X);
    int none[4];
    TEST_ASSERT(encode(&t, "   ", none) == 0, "whitespace only: no tokens");
    TEST_ASSERT(strcmp(tokenizer_decode(&t, U_HELLO, U_WORLD), " world") == 0, "U+2581 decodes to a space");
    tokenizer_free(&t);

    /* spaces kept: each one is a "▁" of its own */
    TEST_ASSERT(load_ugm(&t, "t5", 0, 0), "load Unigram vocab, spaces kept");
    EXPECT_IDS(&t, "hello  world", U_HELLO, U_SP, U_WORLD);
    tokenizer_free(&t);

    TEST_ASSERT(!load_ugm(&t, "t5", 1, 1), "a charsmap longer than its data is refused");
    tokenizer_free(&t);
    TEST_ASSERT(!load_ugm(&t, "t5", 1, 2), "an unknown token id outside the vocab is refused");
    tokenizer_free(&t);
    TEST_ASSERT(!load_ugm(&t, "plamo2", 1, 0), "an unknown tokenizer model is refused");
    tokenizer_free(&t);
}

/* ── BPE: SentencePiece style (gemma4) and byte level (gpt2) ───────────── */

static void test_bpe_gemma4(void) {
    static char hex[256][7];
    const char *toks[2 + 256 + 8];
    int32_t ty[2 + 256 + 8];
    int n = 0;
    toks[n] = "<pad>"; ty[n++] = 3;
    toks[n] = "<bos>"; ty[n++] = 3;
    for (int c = 0; c < 256; c++) { snprintf(hex[c], sizeof(hex[c]), "<0x%02X>", c); toks[n] = hex[c]; ty[n++] = 6; }
    const int P = n;
    const char *pieces[] = { "a", "b", SP, "ab", SP "ab", "\n", "\n\n", "c" };
    for (int i = 0; i < 8; i++) { toks[n] = pieces[i]; ty[n++] = 1; }
    const char *merges[] = { "a b", SP " ab", "\n \n" };
    Buf b = { 0 };
    kv_str(&b, "tokenizer.ggml.model", "gemma4");
    kv_strs(&b, "tokenizer.ggml.tokens", toks, n);
    kv_i32s(&b, "tokenizer.ggml.token_type", ty, n);
    kv_strs(&b, "tokenizer.ggml.merges", merges, 3);
    kv_u32(&b, "tokenizer.ggml.bos_token_id", 1);
    kv_bool(&b, "tokenizer.ggml.add_bos_token", 0);
    Tokenizer t;
    TEST_ASSERT(load(&t, &b), "load gemma4 vocab");
    TEST_ASSERT(t.vocab_type == TN_VOCAB_BPE && !t.byte_encode && t.escape_whitespace,
                "gemma4 model: BPE over raw UTF-8 with U+2581 spaces");
    TEST_ASSERT(t.add_bos_token == 1, "gemma4: BOS forced on, as llama.cpp");
    EXPECT_IDS(&t, "ab ab", P + 3, P + 4);
    /* newline runs are their own pre-tokens; "\n\n\n" has no merge to 3 */
    EXPECT_IDS(&t, "ab\n\n\nc", P + 3, P + 6, P + 5, P + 7);
    /* unknown bytes: <0xHH> */
    EXPECT_IDS(&t, "c\xC3\xA9", P + 7, 2 + 0xC3, 2 + 0xA9);
    EXPECT_ROUNDTRIP(&t, "ab ab\n\nc \xC3\xA9");
    tokenizer_free(&t);
}

/* "davros-spm-bpe": a tokenizer.json with no pre-tokenizer and a Prepend +
 * Replace normalizer (Zamba2's Llama-2 BPE). The whole fragment is one
 * word, U+2581 before it and for every space; after a special token the
 * next fragment gets its own U+2581, as HF tokenizers' per-segment
 * normalizer gives it. */
static void test_bpe_prepend(void) {
    static char hex[256][7];
    const char *toks[3 + 256 + 9];
    int32_t ty[3 + 256 + 9];
    int n = 0;
    toks[n] = "<unk>"; ty[n++] = 3;
    toks[n] = "<s>"; ty[n++] = 3;
    toks[n] = "</s>"; ty[n++] = 3;
    for (int c = 0; c < 256; c++) {
        snprintf(hex[c], sizeof(hex[c]), "<0x%02X>", c);
        toks[n] = hex[c];
        ty[n++] = 6;
    }
    const int P = n;
    const char *pieces[] = { SP, "a", "b", SP "a", SP "ab", "ab", "\n", "b\n", "b\na" };
    for (int i = 0; i < 9; i++) { toks[n] = pieces[i]; ty[n++] = 1; }
    const char *merges[] = { SP " a", SP "a b", "a b", "b \n", "b\n a" };
    Buf b = { 0 };
    kv_str(&b, "tokenizer.ggml.model", "gpt2");
    kv_str(&b, "tokenizer.ggml.pre", "davros-spm-bpe");
    kv_strs(&b, "tokenizer.ggml.tokens", toks, n);
    kv_i32s(&b, "tokenizer.ggml.token_type", ty, n);
    kv_strs(&b, "tokenizer.ggml.merges", merges, 5);
    kv_u32(&b, "tokenizer.ggml.bos_token_id", 1);
    kv_u32(&b, "tokenizer.ggml.eos_token_id", 2);
    Tokenizer t;
    TEST_ASSERT(load(&t, &b), "load davros-spm-bpe vocab");
    TEST_ASSERT(t.vocab_type == TN_VOCAB_BPE && !t.byte_encode && t.escape_whitespace &&
                    t.prepend_space && t.add_space_prefix,
                "davros-spm-bpe: raw UTF-8 BPE, U+2581 spaces and a U+2581 prefix");
    /* "ab ab" -> "_ab_ab": one word, no split at the space */
    EXPECT_IDS(&t, "ab ab", P + 4, P + 4);
    /* no newline split either: "b\na" merges across it */
    EXPECT_IDS(&t, "b\na", P + 0, P + 8);
    /* a leading space: "__ab" -> "_" "_ab" */
    EXPECT_IDS(&t, " ab", P + 0, P + 4);
    /* after </s> the fragment is prefixed again */
    EXPECT_IDS(&t, "ab</s>ab", P + 4, 2, P + 4);
    /* bytes with no piece: <0xHH> */
    EXPECT_IDS(&t, "a\xC3\xA9", P + 3, 3 + 0xC3, 3 + 0xA9);
    EXPECT_ROUNDTRIP(&t, "ab ab b");
    tokenizer_free(&t);
}

static void test_bpe_byte_level(void) {
    /* GPT-2 byte-level vocabulary: "Ġ" is the space byte */
    const char *toks[] = { "<|endoftext|>", "h", "i", "\xC4\xA0", "hi", "\xC4\xA0hi", "!", "\xC3\xA2" };
    int32_t ty[] = { 3, 1, 1, 1, 1, 1, 1, 1 };
    const char *merges[] = { "h i", "\xC4\xA0 hi" };
    Buf b = { 0 };
    kv_str(&b, "tokenizer.ggml.model", "gpt2");
    kv_str(&b, "tokenizer.ggml.pre", "gpt-2");
    kv_strs(&b, "tokenizer.ggml.tokens", toks, 8);
    kv_i32s(&b, "tokenizer.ggml.token_type", ty, 8);
    kv_strs(&b, "tokenizer.ggml.merges", merges, 2);
    Tokenizer t;
    TEST_ASSERT(load(&t, &b), "load gpt2 vocab");
    TEST_ASSERT(t.vocab_type == TN_VOCAB_BPE && t.byte_encode && t.add_bos_token == 0, "gpt2 model: byte-level BPE");
    EXPECT_IDS(&t, "hi hi!", 4, 5, 6);
    EXPECT_IDS(&t, "hi<|endoftext|>hi", 4, 0, 4);
    EXPECT_ROUNDTRIP(&t, "hi hi!");
    tokenizer_free(&t);
}

/* The official BitNet GGUF's template (eos_token after the generation prompt)
 * is replaced at load by the model card's, which docs/templates keeps as a
 * file; any other template is kept as the file has it. */
static Tokenizer *load_with_template(Tokenizer *t, const char *tmpl) {
    const char *toks[] = { "<|begin_of_text|>", "<|end_of_text|>", "a" };
    int32_t ty[] = { 3, 3, 1 };
    Buf b = { 0 };
    kv_str(&b, "tokenizer.ggml.model", "gpt2");
    kv_str(&b, "tokenizer.ggml.pre", "gpt-2");
    kv_strs(&b, "tokenizer.ggml.tokens", toks, 3);
    kv_i32s(&b, "tokenizer.ggml.token_type", ty, 3);
    kv_str(&b, "tokenizer.chat_template", tmpl);
    return load(t, &b) ? t : NULL;
}

static void test_broken_bitnet_template(void) {
    static const char broken[] =
        "{% for message in messages %}{% if loop.first %}{{ bos_token }}{% endif %}"
        "{% if message['role'] == 'user' %}{{ 'Human: ' + message['content'] + "
        "'\\n\\nBITNETAssistant: ' + eos_token }}{% elif message['role'] == 'assistant' %}"
        "{{ message['content'] + eos_token }}{% endif %}{% endfor %}";
    Tokenizer t;
    TEST_ASSERT(load_with_template(&t, broken) != NULL, "load BitNet-style vocab");
    size_t len = 0;
    char *card = tn_read_text_file("docs/templates/bitnet-b1.58.jinja", 1 << 16, &len);
    TEST_ASSERT(card != NULL, "read docs/templates/bitnet-b1.58.jinja");
    TEST_ASSERT(t.chat_template && card && strcmp(t.chat_template, card) == 0,
                "the broken template is replaced by the model card's");
    free(card);
    tokenizer_free(&t);

    static const char good[] =
        "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}";
    TEST_ASSERT(load_with_template(&t, good) != NULL, "load vocab with a working template");
    TEST_ASSERT(t.chat_template && strcmp(t.chat_template, good) == 0,
                "a working template is kept");
    TEST_ASSERT(t.chat_template_tool_use == NULL, "no tool_use template");
    tokenizer_free(&t);

    /* aya-23 and Command-R GGUFs carry tool_use and rag variants; only
     * tool_use is read (for requests with tools). */
    const char *toks[] = { "<|begin_of_text|>", "<|end_of_text|>", "a" };
    int32_t ty[] = { 3, 3, 1 };
    Buf b = { 0 };
    kv_str(&b, "tokenizer.ggml.model", "gpt2");
    kv_str(&b, "tokenizer.ggml.pre", "gpt-2");
    kv_strs(&b, "tokenizer.ggml.tokens", toks, 3);
    kv_i32s(&b, "tokenizer.ggml.token_type", ty, 3);
    kv_str(&b, "tokenizer.chat_template", good);
    kv_str(&b, "tokenizer.chat_template.rag", "{{ documents }}");
    kv_str(&b, "tokenizer.chat_template.tool_use", "{{ tools }}");
    TEST_ASSERT(load(&t, &b), "load vocab with tool_use and rag templates");
    TEST_ASSERT(t.chat_template && strcmp(t.chat_template, good) == 0 &&
                t.chat_template_tool_use && strcmp(t.chat_template_tool_use, "{{ tools }}") == 0,
                "the tool_use template is read beside the default");
    tokenizer_free(&t);
}

static void test_unknown_pre_tokenizer(void) {
    const char *toks[] = { "a", "b" };
    const char *merges[] = { "a b" };
    Buf b = { 0 };
    kv_str(&b, "tokenizer.ggml.model", "gpt2");
    kv_str(&b, "tokenizer.ggml.pre", "brand-new-pre");
    kv_strs(&b, "tokenizer.ggml.tokens", toks, 2);
    kv_strs(&b, "tokenizer.ggml.merges", merges, 1);
    Tokenizer t;
    TEST_ASSERT(load(&t, &b), "unknown pre-tokenizer still loads (default pipeline, warning)");
    EXPECT_IDS(&t, "ab", 0, 1);   /* "ab" is no vocab entry: the merge has no result */
    tokenizer_free(&t);
}

/* ── Malformed UTF-8 (byte-level BPE) ──────────────────────────────────
 * llama.cpp decodes each pre-token to code points first, so every malformed
 * byte becomes U+FFFD (EF BF BD, byte-mapped "ï¿½") before the GPT-2 byte
 * map. 2026-11-10: the raw byte went through the map (0xFF -> "ÿ"). */

static void test_bpe_malformed_utf8(void) {
    enum { M_A, M_B, M_I, M_Q, M_H, M_IQ, M_FFFD, M_Y };
    const char *toks[] = { "a", "b", "\xC3\xAF", "\xC2\xBF", "\xC2\xBD", "\xC3\xAF\xC2\xBF",
                           "\xC3\xAF\xC2\xBF\xC2\xBD", "\xC3\xBF" };
    const char *merges[] = { "\xC3\xAF \xC2\xBF", "\xC3\xAF\xC2\xBF \xC2\xBD" };
    Buf b = { 0 };
    kv_str(&b, "tokenizer.ggml.model", "gpt2");
    kv_str(&b, "tokenizer.ggml.pre", "gpt-2");
    kv_strs(&b, "tokenizer.ggml.tokens", toks, 8);
    kv_strs(&b, "tokenizer.ggml.merges", merges, 2);
    Tokenizer t;
    TEST_ASSERT(load(&t, &b), "load byte-level vocab with U+FFFD");
    EXPECT_IDS(&t, "\xFF", M_FFFD);                 /* not "ÿ" */
    EXPECT_IDS(&t, "a\xFF" "b", M_A, M_FFFD, M_B);
    EXPECT_IDS(&t, "a\xC3", M_A, M_FFFD);           /* truncated sequence */
    EXPECT_IDS(&t, "\xE2\x96", M_FFFD, M_FFFD);     /* one U+FFFD per bad byte */
    EXPECT_IDS(&t, "\xC0\xAF" "a", M_FFFD, M_FFFD, M_A);   /* overlong */
    /* 4-byte characters map to 8 bytes; after an odd prefix the last one
     * ended one byte past the work buffer (ASan catches it here) */
    char s[1 + 4 * 40 + 1] = "!";
    for (int i = 0; i < 40; i++) memcpy(s + 1 + 4 * i, "\xF0\x9F\xA7\xBF", 4);
    s[sizeof s - 1] = '\0';
    int ids[256];
    TEST_ASSERT(tokenizer_encode(&t, s, strlen(s), ids, 256) >= 0, "odd prefix + 4-byte characters");
    tokenizer_free(&t);
}

/* ── max_tokens: -1 below the token count, exactly the tokens otherwise ── */

static void check_caps(Tokenizer *t, const char *s, const char *what) {
    int full[256], ids[256 + 8];
    int n = encode(t, s, full), bad = 0;
    for (int cap = 1; cap <= n + 1; cap++) {
        for (int i = 0; i < 256 + 8; i++) ids[i] = -7;
        int k = tokenizer_encode(t, s, strlen(s), ids, cap);
        int clobber = ids[cap] != -7;
        if (clobber || (cap < n ? k != -1 : (k != n || memcmp(ids, full, (size_t)n * sizeof(int)) != 0))) bad++;
    }
    TEST_ASSERT(n > 0 && bad == 0, what);
}

/* The CPU the calling thread has used, in a unit that only compares within
 * a run: seconds where clock() counts CPU time; on Windows, where the C
 * runtime's clock() is wall time since the process started (a wait for a
 * CPU beside other tests would count as encoding), the thread's cycles. */
#if defined(_WIN32)
#define CPU_UNIT "thread cycles"
#else
#define CPU_UNIT "seconds"
#endif
static double thread_cpu(void) {
#if defined(_WIN32)
    ULONG64 cycles = 0;
    (void)QueryThreadCycleTime(GetCurrentThread(), &cycles);
    return (double)cycles;
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}

/* The least CPU (thread_cpu()'s unit) of n encodes of len bytes of s with
 * room for cap tokens (a host's load only adds time); *k gets the result of
 * the last. */
static double encode_cpu_min(Tokenizer *t, const char *s, size_t len, int *ids, int cap, int n,
                             int *k) {
    double best = 0.0;
    for (int i = 0; i < n; i++) {
        double c0 = thread_cpu();
        *k = tokenizer_encode(t, s, len, ids, cap);
        double used = thread_cpu() - c0;
        if (i == 0 || used < best) best = used;
    }
    return best;
}

/* SentencePiece encodes the whole text as one fragment; running out of room
 * used to be noticed only after encoding all of it (8 MiB: seconds and
 * hundreds of MB). Text that needs more tokens than fit fails at once: in
 * less CPU time than encoding an eighth of it with room to spare (the least
 * of two runs each). The bound is relative because the build and the host's
 * load move both alike; a fixed 1.0 s failed at 1.16 s (clang ASan, arnold
 * at load 15-27). Measured on arnold (gcc ASan, load 10-16), 4 MiB: the
 * refusal 0.19-0.52 s; an eighth that fits 0.45-1.4 s (BPE) and 1.2-2.3 s
 * (SPM); the refusal made only once the text was encoded 0.9-4.1 s (BPE)
 * and 10-29 s (SPM). */
static void check_fails_early(Tokenizer *t, const char *unit, const char *what) {
    size_t len = (size_t)4 << 20, ul = strlen(unit), part = len / 8;
    char *s = (char *)malloc(len + 1);
    int ids[16];
    int *all = (int *)malloc((part + 16) * sizeof(int));
    TEST_ASSERT(s != NULL && all != NULL, "alloc 4 MiB");
    if (!s || !all) {
        free(s);
        free(all);
        return;
    }
    for (size_t i = 0; i < len; i++) s[i] = unit[i % ul];
    s[len] = '\0';
    int k = 0, kr = 0;
    double sec = encode_cpu_min(t, s, len, ids, 16, 2, &k);
    double ref = encode_cpu_min(t, s, part, all, (int)part + 16, 2, &kr);
    printf("    %s: 4 MiB, cap 16 -> %d at %.3g CPU; 512 KiB that fit: %d tokens at %.3g (%s)\n",
           what, k, sec, kr, ref, CPU_UNIT);
    TEST_ASSERT(k == -1 && kr > 0 && sec < ref, what);
    free(all);
    free(s);
}

static void test_max_tokens(void) {
    Tokenizer t;
    TEST_ASSERT(load_spm(&t, -1), "load SPM vocab");
    check_caps(&t, "hello world x\xC3\xA9 hello</s>world \xF0\x9F\x9A\x80!", "SPM: every cap");
    check_fails_early(&t, "hello world ", "SPM: a text that cannot fit fails at once");
    tokenizer_free(&t);

    const char *toks[] = { "<|endoftext|>", "h", "i", "\xC4\xA0", "hi", "\xC4\xA0hi", "!", "\xC3\xA2" };
    int32_t ty[] = { 3, 1, 1, 1, 1, 1, 1, 1 };
    const char *merges[] = { "h i", "\xC4\xA0 hi" };
    Buf b = { 0 };
    kv_str(&b, "tokenizer.ggml.model", "gpt2");
    kv_str(&b, "tokenizer.ggml.pre", "gpt-2");
    kv_strs(&b, "tokenizer.ggml.tokens", toks, 8);
    kv_i32s(&b, "tokenizer.ggml.token_type", ty, 8);
    kv_strs(&b, "tokenizer.ggml.merges", merges, 2);
    TEST_ASSERT(load(&t, &b), "load gpt2 vocab");
    check_caps(&t, "hi hi! hi<|endoftext|>hi \xFF hi", "byte-level BPE: every cap");
    check_fails_early(&t, "hi hi ", "byte-level BPE: a text that cannot fit fails at once");
    tokenizer_free(&t);
}

int main(void) {
    printf("=== GGUF tokenizer types (synthetic vocabularies) ===\n");
    RUN_TEST(test_spm);
    RUN_TEST(test_old_gemma1_metadata);
    RUN_TEST(test_wpm);
    RUN_TEST(test_ugm);
    RUN_TEST(test_rwkv);
    RUN_TEST(test_bpe_gemma4);
    RUN_TEST(test_bpe_prepend);
    RUN_TEST(test_bpe_byte_level);
    RUN_TEST(test_unknown_pre_tokenizer);
    RUN_TEST(test_bpe_malformed_utf8);
    RUN_TEST(test_max_tokens);
    RUN_TEST(test_broken_bitnet_template);
    TEST_SUMMARY();
}
