/*
 * tests/test_tokenizer_vocab.c — llama.cpp's tokenizer test vectors.
 *
 * For each llama.cpp vocab-only GGUF (models/ggml-vocab-<name>.gguf) with its
 * .inp/.out pair, encodes every input string with tokenizer_encode() and
 * compares the ids with the ones llama.cpp produced (tests/test-tokenizer-0.cpp:
 * special tokens not added, control tokens not parsed). Also decodes the
 * expected ids and compares with the input where llama.cpp itself round-trips.
 * Prints a per-vocab score table and fails if a vocab scores below its floor.
 *
 * The fixtures are ~77 MB, so they are not in this repository: point
 * DAVROS_VOCAB_DIR at a llama.cpp checkout's models/ directory. Without it the
 * test is skipped. DAVROS_VOCAB_VERBOSE=1 prints every mismatch.
 */
#include "test_harness.h"
#include "core/gguf_reader.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *name;
    int min_encode;   /* strings that must encode token-exact */
    int min_decode;   /* strings whose expected ids must decode back to the input */
    int optional;     /* not in llama.cpp's models/: skipped when absent */
} VocabCase;

/* Floors: the scores reached on this branch; raise them, never lower them.
 * bert-bge decode: WordPiece detokenization is lossy (lowercase, accents,
 * spaces around punctuation); llama.cpp itself round-trips only 4 of 46. */
static const VocabCase CASES[] = {
    { "bert-bge",       46, 3, 0 },
    { "command-r",      46, 46, 0 },
    { "deepseek-coder", 46, 46, 0 },
    { "deepseek-llm",   46, 46, 0 },
    { "falcon",         46, 46, 0 },
    { "gemma-4",        46, 46, 0 },
    { "gpt-2",          46, 46, 0 },
    { "llama-bpe",      46, 46, 0 },
    { "llama-spm",      46, 46, 0 },
    { "mpt",            46, 46, 0 },
    /* tekken (pixtral) pre-tokenizer: the vocab of NVIDIA's nemotron_h_moe 74B
     * GGUF (its header without tensors, built by vocab_only.py), ids from
     * llama-tokenize 7d7f028: llama-bpe's strings plus 12 case-heavy ones). */
    { "nemotron-h",     57, 57, 1 },
    /* gpt-4o pre-tokenizer: Phi-4-mini's vocab without tensors, ids from
     * llama-tokenize 7d7f028 (the nemotron-h strings plus contraction and
     * number cases; /scratch/davros/w1-models/mk_gpt4o.py). */
    { "gpt-4o",         61, 61, 1 },
    /* deepseek-v3 and kimi-k2 pre-tokenizers: the vocabularies of unsloth's
     * DeepSeek-V3-0324 and Kimi-K2-Instruct-0905 GGUFs without tensors or
     * split keys, ids from llama-tokenize 7d7f028: llama-bpe's strings plus
     * CJK, kana, Hangul, punctuation and symbol cases
     * (/scratch/davros/w9-big/tok/mk_fixture.py). */
    { "deepseek-v3",    66, 66, 1 },
    { "kimi-k2",        66, 66, 1 },
    { "phi-3",          46, 46, 0 },
    { "qwen2",          46, 46, 0 },
    { "qwen35",         50, 50, 0 },
    { "refact",         46, 46, 0 },
    { "starcoder",      46, 46, 0 },
};
/* Malformed UTF-8 and the ids llama.cpp@7d7f028 gives for it (llama_tokenize,
 * no BOS): each malformed byte is U+FFFD before the byte-level map. "smollm"
 * is SmolLM2-135M-Instruct (f16 and Q8_0 give the same ids). */
static const struct { const char *vocab; const char *text; int n; int ids[6]; } MALFORMED[] = {
    { "smollm", "\xFF", 1, { 24211 } },
    { "smollm", "a\xC0" "b", 3, { 81, 24211, 82 } },
    { "smollm", "\xE2\x96", 2, { 24211, 24211 } },
    { "smollm", "Hello \xF0\x9F world", 5, { 19556, 216, 24211, 24211, 905 } },
    { "smollm", "caf\xC3", 3, { 83, 1939, 24211 } },
    { "smollm", " \xFE\xFF!", 4, { 216, 24211, 24211, 17 } },
    { "smollm", "\xED\xA0\x80", 3, { 184, 250, 218 } },   /* surrogate: decoded, not replaced */
    { "llama-bpe", "\xFF", 1, { 5809 } },
    { "llama-bpe", "Hello \xF0\x9F world", 4, { 9906, 220, 10178, 1917 } },
    { "llama-bpe", "\x80\x80 x", 2, { 10178, 865 } },
    { "gemma-4", "\xFF", 1, { 238479 } },
    { "gemma-4", "a\xC0" "b", 3, { 236746, 238479, 236763 } },
    { "gemma-4", "Hello \xF0\x9F world", 4, { 9259, 236743, 38914, 1902 } },
};

static void print_ids(const char *label, const int *ids, int n);

static void run_malformed(Tokenizer *t, const char *vocab) {
    int got[16], total = 0, ok = 0;
    for (size_t i = 0; i < sizeof(MALFORMED) / sizeof(MALFORMED[0]); i++) {
        if (strcmp(MALFORMED[i].vocab, vocab) != 0) continue;
        int n = tokenizer_encode(t, MALFORMED[i].text, strlen(MALFORMED[i].text), got, 16);
        int same = n == MALFORMED[i].n && memcmp(got, MALFORMED[i].ids, (size_t)n * sizeof(int)) == 0;
        total++;
        ok += same;
        if (!same) { printf("    [%s] malformed #%zu\n", vocab, i); print_ids("want", MALFORMED[i].ids, MALFORMED[i].n); print_ids("got ", got, n); }
    }
    if (total == 0) return;
    printf("  %-15s malformed UTF-8 %d/%d\n", vocab, ok, total);
    TEST_ASSERT(ok == total, "malformed UTF-8 ids as llama.cpp");
}

/* Vocab files llama.cpp ships without .inp/.out: only loading is checked. */
static const char *const LOAD_ONLY[] = { "aquila", "baichuan", "gpt-neox", "nomic-bert-moe" };

#define MAX_IDS 4096

static char *slurp(const char *path, size_t pad, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *b = NULL;
    long l = (fseek(f, 0, SEEK_END) == 0) ? ftell(f) : -1;
    if (l >= 0 && fseek(f, 0, SEEK_SET) == 0 && (b = (char *)calloc((size_t)l + pad + 1, 1)) != NULL) {
        *n = fread(b, 1, (size_t)l, f);
        if (*n != (size_t)l) { free(b); b = NULL; }
    }
    fclose(f);
    return b;
}

static int verbose(void) {
    const char *v = getenv("DAVROS_VOCAB_VERBOSE");
    return v && v[0] && v[0] != '0';
}

/* Parses one .out line ("  1 2 3") into ids; returns the count. */
static int parse_ids(const char *line, int *ids, int cap) {
    int n = 0;
    while (*line && n < cap) {
        char *end;
        long v = strtol(line, &end, 10);
        if (end == line) break;
        ids[n++] = (int)v;
        line = end;
    }
    return n;
}

static void print_ids(const char *label, const int *ids, int n) {
    printf("      %s:", label);
    for (int i = 0; i < n; i++) printf(" %d", ids[i]);
    printf("\n");
}

static GGUFHeader g_hdr;   /* large: keep off the stack */

/* Loads a vocab GGUF into t. The 64 zero bytes of padding let
 * gguf_read_header accept tensor-less files (data region past EOF); drop the
 * padding once the gguf_reader fix for tensor-less files (branch s1-port0) merges. */
static int load_vocab(const char *dir, const char *name, Tokenizer *t) {
    char path[1024];
    size_t n = 0;
    snprintf(path, sizeof(path), "%s/ggml-vocab-%s.gguf", dir, name);
    char *buf = slurp(path, 64, &n);
    if (!buf) { printf("  %-15s missing %s\n", name, path); return -1; }
    memset(&g_hdr, 0, sizeof(g_hdr));
    memset(t, 0, sizeof(*t));
    int rc = -1;
    if (gguf_read_header(&g_hdr, buf, n + 64) == TN_OK) {
        if (tokenizer_load_from_gguf(t, &g_hdr) == TN_OK) rc = 0;
        else tokenizer_free(t);
    }
    gguf_header_free(&g_hdr);
    free(buf);   /* the tokenizer owns copies of everything it keeps */
    return rc;
}

/* Concatenates the decoded pieces of ids; with strip_space, drops the space
 * a SentencePiece add_space_prefix put in front (llama.cpp detokenize does). */
static void decode_all(Tokenizer *t, const int *ids, int n, int strip_space, char *out, size_t cap) {
    size_t k = 0;
    out[0] = '\0';
    for (int i = 0; i < n; i++) {
        const char *p = tokenizer_decode(t, i ? ids[i - 1] : -1, ids[i]);
        if (i == 0 && strip_space && p[0] == ' ') p++;
        size_t l = strlen(p);
        if (k + l >= cap) break;
        memcpy(out + k, p, l);
        k += l;
    }
    out[k] = '\0';
}

static void run_case(const char *dir, const VocabCase *vc) {
    char path[1024];
    size_t ni = 0, no = 0;
    Tokenizer t;
    if (vc->optional) {
        snprintf(path, sizeof(path), "%s/ggml-vocab-%s.gguf", dir, vc->name);
        FILE *f = fopen(path, "rb");
        if (!f) {
            printf("  %-15s fixture not in %s, skipped\n", vc->name, dir);
            return;
        }
        fclose(f);
    }
    if (load_vocab(dir, vc->name, &t) != 0) {
        TEST_ASSERT(0, vc->name);
        return;
    }
    snprintf(path, sizeof(path), "%s/ggml-vocab-%s.gguf.inp", dir, vc->name);
    char *inp = slurp(path, 0, &ni);
    snprintf(path, sizeof(path), "%s/ggml-vocab-%s.gguf.out", dir, vc->name);
    char *outp = slurp(path, 0, &no);
    if (!inp || !outp) {
        printf("  %-15s missing .inp/.out\n", vc->name);
        TEST_ASSERT(0, vc->name);
        free(inp); free(outp); tokenizer_free(&t);
        return;
    }

    static int got[MAX_IDS], want[MAX_IDS];
    static char dec[65536];
    const char *sep = "\n__ggml_vocab_test__\n";
    size_t seplen = strlen(sep);
    int total = 0, enc_ok = 0, dec_ok = 0;
    char *ip = inp, *op = outp;
    while (ip < inp + ni) {
        char *e = strstr(ip, sep);
        size_t len = e ? (size_t)(e - ip) : strlen(ip);
        char *nl = strchr(op, '\n');
        if (nl) *nl = '\0';
        int nw = parse_ids(op, want, MAX_IDS);
        op = nl ? nl + 1 : op + strlen(op);

        char save = ip[len];
        ip[len] = '\0';
        int ng = tokenizer_encode(&t, ip, len, got, MAX_IDS);
        int same = ng == nw && (nw == 0 || memcmp(got, want, (size_t)nw * sizeof(int)) == 0);
        decode_all(&t, want, nw, t.add_space_prefix, dec, sizeof(dec));
        int dsame = strcmp(dec, ip) == 0;
        total++;
        enc_ok += same;
        dec_ok += dsame;
        if (verbose() && (!same || !dsame)) {
            printf("    [%s] %s\n", vc->name, ip);
            if (!same) { print_ids("want", want, nw); print_ids("got ", got, ng); }
            if (!dsame) printf("      decoded: [%s]\n", dec);
        }
        ip[len] = save;
        if (!e) break;
        ip = e + seplen;
    }
    printf("  %-15s encode %2d/%-2d  decode %2d/%-2d\n", vc->name, enc_ok, total, dec_ok, total);
    run_malformed(&t, vc->name);
    TEST_ASSERT(enc_ok >= vc->min_encode, vc->name);
    TEST_ASSERT(dec_ok >= vc->min_decode, vc->name);
    free(inp);
    free(outp);
    tokenizer_free(&t);
}

/* SmolLM2 (byte-level BPE): DAVROS_TEST_MODEL or the repo's models/ links. */
static void run_smollm(void) {
    const char *cands[] = { getenv("DAVROS_TEST_MODEL"), "models/smollm2-q8_0.gguf", "models/smollm2.gguf" };
    for (size_t i = 0; i < sizeof(cands) / sizeof(cands[0]); i++) {
        if (!cands[i] || !cands[i][0]) continue;
        size_t n = 0;
        char *buf = slurp(cands[i], 64, &n);
        if (!buf) continue;
        Tokenizer t;
        memset(&g_hdr, 0, sizeof(g_hdr));
        memset(&t, 0, sizeof(t));
        int ok = gguf_read_header(&g_hdr, buf, n + 64) == TN_OK && tokenizer_load_from_gguf(&t, &g_hdr) == TN_OK;
        gguf_header_free(&g_hdr);
        free(buf);
        if (ok && t.vocab_size == 49152) run_malformed(&t, "smollm");
        else printf("  (%s is not SmolLM2) malformed UTF-8 check skipped\n", cands[i]);
        if (ok) tokenizer_free(&t);
        return;
    }
    printf("  (no SmolLM2 GGUF; set DAVROS_TEST_MODEL) malformed UTF-8 check skipped\n");
}

int main(void) {
    run_smollm();
    const char *dir = getenv("DAVROS_VOCAB_DIR");
    if (!dir || !dir[0]) {
        printf("  (DAVROS_VOCAB_DIR not set: point it at llama.cpp/models) skipped\n");
        TEST_SUMMARY();
    }
    printf("llama.cpp vocab tests from %s\n", dir);
    for (size_t i = 0; i < sizeof(CASES) / sizeof(CASES[0]); i++) run_case(dir, &CASES[i]);
    for (size_t i = 0; i < sizeof(LOAD_ONLY) / sizeof(LOAD_ONLY[0]); i++) {
        Tokenizer t;
        int ok = load_vocab(dir, LOAD_ONLY[i], &t) == 0;
        printf("  %-15s load %s\n", LOAD_ONLY[i], ok ? "ok" : "FAILED");
        TEST_ASSERT(ok, LOAD_ONLY[i]);
        if (ok) tokenizer_free(&t);
    }
    TEST_SUMMARY();
}
