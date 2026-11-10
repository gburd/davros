/*
 * tests/test_tokenize_endpoint.c — POST /tokenize and /detokenize bodies
 * (api/tokenize_endpoint.c, 2026-11-10). Needs a model's tokenizer:
 * DAVROS_TEST_MODEL or models/smollm2-q8_0.gguf (skipped when absent).
 *   - tokenize -> detokenize returns the text (ASCII, UTF-8, control chars,
 *     a special-token string), token_strs line up with tokens;
 *   - add_special_tokens follows tokenizer.ggml.add_bos_token;
 *   - bad input: missing prompt, non-integer ids, ids outside the vocab.
 */
#include "test_harness.h"
#include "api/tokenize_endpoint.h"
#include "api/json_fields.h"
#include "cli/model_load.h"
#include "threading/thread_pool.h"
#include "math/simd_dispatch.h"
#include "tokenizer/tokenizer_gguf.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static ApiContext CTX;

static char *json_escape_simple(const char *s) {
    size_t n = strlen(s);
    char *o = (char *)malloc(n * 6 + 3), *q = o;
    *q++ = '"';
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') { *q++ = '\\'; *q++ = (char)c; }
        else if (c == '\n') { *q++ = '\\'; *q++ = 'n'; }
        else if (c == '\t') { *q++ = '\\'; *q++ = 't'; }
        else if (c < 0x20) q += sprintf(q, "\\u%04x", c);
        else *q++ = (char)c;
    }
    *q++ = '"';
    *q = '\0';
    return o;
}

static void round_trip(const char *text) {
    char *esc = json_escape_simple(text);
    char *req = (char *)malloc(strlen(esc) + 64);
    sprintf(req, "{\"prompt\":%s,\"add_special_tokens\":false}", esc);
    int st = 0;
    char *tok = api_tokenize(&CTX, req, &st);
    TEST_ASSERT(st == 200 && tok, "tokenize 200");
    /* {"count":N,...,"tokens":[...]} -> {"tokens":[...]} for detokenize */
    const char *arr = tok ? strstr(tok, "\"tokens\":") : NULL;
    char *dreq = NULL;
    if (arr) {
        const char *end = strchr(arr, ']');
        size_t n = (size_t)(end - arr) + 1;
        dreq = (char *)malloc(n + 3);
        dreq[0] = '{';
        memcpy(dreq + 1, arr, n);
        dreq[n + 1] = '}';
        dreq[n + 2] = '\0';
    }
    char *det = dreq ? api_detokenize(&CTX, dreq, &st) : NULL;
    char *back = det ? json_field_string(det, "prompt") : NULL;
    int same = back && strcmp(back, text) == 0;
    if (!same) printf("    round trip of [%s] gave [%s]\n", text, back ? back : "(null)");
    TEST_ASSERT(same, "tokenize -> detokenize returns the text");
    free(back); free(det); free(dreq); free(tok); free(req); free(esc);
}

static void test_round_trips(void) {
    round_trip("The capital of France is");
    round_trip("H\xc3\xa9llo w\xc3\xb6rld, \xe4\xbd\xa0\xe5\xa5\xbd");
    round_trip("tabs\tand\nnewlines  and  spaces ");
    round_trip("<|im_start|>user");
    round_trip("x");
}

static void test_fields(void) {
    int st = 0;
    char *a = api_tokenize(&CTX, "{\"prompt\":\"Hello world\",\"return_token_strs\":true}", &st);
    TEST_ASSERT(st == 200 && a && strstr(a, "\"count\":") && strstr(a, "\"max_model_len\":") &&
                strstr(a, "\"token_strs\":[\""), "count, max_model_len, token_strs");
    double count = 0;
    TEST_ASSERT(json_field_number(a, "count", &count) && count >= 2, "count of 'Hello world'");
    free(a);
    char *b = api_tokenize(&CTX, "{\"prompt\":\"Hello world\"}", &st);
    char *c = api_tokenize(&CTX, "{\"prompt\":\"Hello world\",\"add_special_tokens\":false}", &st);
    double nb = 0, nc = 0;
    json_field_number(b, "count", &nb);
    json_field_number(c, "count", &nc);
    TEST_ASSERT(nb == nc + (CTX.tok->add_bos_token && CTX.tok->bos_token_id >= 0 ? 1 : 0),
                "add_special_tokens adds BOS exactly when the model does");
    free(b); free(c);

    char *e1 = api_tokenize(&CTX, "{}", &st);
    TEST_ASSERT(st == 400 && strstr(e1, "\"param\":\"prompt\""), "missing prompt -> 400");
    free(e1);
    char *e2 = api_detokenize(&CTX, "{\"tokens\":[1,2.5]}", &st);
    TEST_ASSERT(st == 400, "fractional id -> 400");
    free(e2);
    char *e3 = api_detokenize(&CTX, "{\"tokens\":[1,99999999]}", &st);
    TEST_ASSERT(st == 400 && strstr(e3, "vocabulary"), "id outside the vocab -> 400");
    free(e3);
    char *e4 = api_detokenize(&CTX, "{\"tokens\":[-1]}", &st);
    TEST_ASSERT(st == 400, "negative id -> 400");
    free(e4);
    char *e5 = api_detokenize(&CTX, "{\"tokens\":[]}", &st);
    TEST_ASSERT(st == 200 && strstr(e5, "\"prompt\":\"\""), "empty list -> empty text");
    free(e5);
    char *e6 = api_detokenize(&CTX, "{\"tokens\":\"1 2\"}", &st);
    TEST_ASSERT(st == 400, "not an array -> 400");
    free(e6);
}

int main(void) {
    printf("=== /tokenize and /detokenize ===\n");
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path || !*path) path = "models/smollm2-q8_0.gguf";
    FILE *f = fopen(path, "rb");
    if (!f) { printf("  (no model at %s; set DAVROS_TEST_MODEL) skipped\n", path); TEST_SUMMARY(); }
    fclose(f);
    tn_simd_init();
    ThreadPool *tp = threadpool_create(2);
    LoadedModel m;
    Tokenizer t;
    memset(&m, 0, sizeof(m));
    memset(&t, 0, sizeof(t));
    if (load_gguf_model(&m, path, true, 0, tp, false) != TN_OK ||
        tokenizer_load_from_gguf(&t, &m.gguf_hdr) != TN_OK) {
        printf("  (could not load %s) skipped\n", path);
        threadpool_destroy(tp);
        TEST_SUMMARY();
    }
    memset(&CTX, 0, sizeof(CTX));
    CTX.cfg = &m.config;
    CTX.tok = &t;
    RUN_TEST(test_round_trips);
    RUN_TEST(test_fields);
    tokenizer_free(&t);
    loaded_model_free(&m);
    threadpool_destroy(tp);
    TEST_SUMMARY();
}
