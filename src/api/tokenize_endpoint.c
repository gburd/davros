/*
 * api/tokenize_endpoint.c — see api/tokenize_endpoint.h.
 */
#include "api/tokenize_endpoint.h"
#include "api/json_fields.h"
#include "api/json_write.h"
#include "tokenizer/tokenizer.h"

#include <stdlib.h>
#include <string.h>

/* Upper bound on ids in one /detokenize request (a context's worth). */
#define DETOKENIZE_MAX_TOKENS (1 << 20)

static char *error_body(const char *msg, const char *param) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"error\":{\"message\":");
    jb_str(&jb, msg);
    jb_raw(&jb, ",\"type\":\"invalid_request_error\"");
    if (param) { jb_raw(&jb, ",\"param\":"); jb_str(&jb, param); }
    jb_raw(&jb, "}}");
    return jb_finish(&jb);
}

/* BOS the way a raw prompt gets it (gen_session's raw path). */
static int bos_id(const ApiContext *ctx) {
    const Tokenizer *t = ctx->tok;
    if (!t->add_bos_token) return -1;
    if (ctx->cfg && ctx->cfg->bos_token_id > 0) return ctx->cfg->bos_token_id;
    return t->bos_token_id >= 0 ? t->bos_token_id : -1;
}

char *api_tokenize(const ApiContext *ctx, const char *json_body, int *status) {
    int st_dummy;
    if (!status) status = &st_dummy;
    if (!ctx || !ctx->tok) { *status = 500; return error_body("No tokenizer loaded", NULL); }
    char *prompt = json_field_string(json_body, "prompt");
    if (!prompt) { *status = 400; return error_body("Missing 'prompt' string field", "prompt"); }
    int add_special = 1, want_strs = 0;
    (void)json_field_bool(json_body, "add_special_tokens", &add_special);
    (void)json_field_bool(json_body, "return_token_strs", &want_strs);

    /* A token is at least one byte of text, plus BOS. */
    size_t len = strlen(prompt);
    int cap = len + 2 > (size_t)DETOKENIZE_MAX_TOKENS ? DETOKENIZE_MAX_TOKENS : (int)len + 2;
    int *ids = (int *)malloc((size_t)cap * sizeof(int));
    if (!ids) { free(prompt); *status = 500; return error_body("Out of memory", NULL); }
    int n = 0, bos = add_special ? bos_id(ctx) : -1;
    if (bos >= 0) ids[n++] = bos;
    int k = tokenizer_encode((Tokenizer *)ctx->tok, prompt, len, ids + n, cap - n);
    free(prompt);
    if (k < 0) { free(ids); *status = 400; return error_body("Prompt could not be tokenized", "prompt"); }
    n += k;

    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"count\":"); jb_int(&jb, n);
    jb_raw(&jb, ",\"max_model_len\":"); jb_int(&jb, ctx->cfg ? ctx->cfg->seq_len : 0);
    jb_raw(&jb, ",\"tokens\":[");
    for (int i = 0; i < n; i++) { if (i) jb_raw(&jb, ","); jb_int(&jb, ids[i]); }
    jb_raw(&jb, "]");
    if (want_strs) {
        jb_raw(&jb, ",\"token_strs\":[");
        for (int i = 0; i < n; i++) {
            if (i) jb_raw(&jb, ",");
            const char *s = ids[i] >= 0 && ids[i] < ctx->tok->vocab_size ? ctx->tok->vocab[ids[i]] : NULL;
            jb_str(&jb, s ? s : "");
        }
        jb_raw(&jb, "]");
    }
    jb_raw(&jb, "}");
    free(ids);
    char *out = jb_finish(&jb);
    *status = out ? 200 : 500;
    return out;
}

char *api_detokenize(const ApiContext *ctx, const char *json_body, int *status) {
    int st_dummy;
    if (!status) status = &st_dummy;
    if (!ctx || !ctx->tok) { *status = 500; return error_body("No tokenizer loaded", NULL); }
    /* Count first (small requests are the norm), then read for real. */
    long long probe;
    int n = json_field_int_list(json_body, "tokens", &probe, 0);
    if (n == -1) { *status = 400; return error_body("'tokens' must be an array of token ids", "tokens"); }
    long long *ids = NULL;
    if (n == -2) {
        ids = (long long *)malloc((size_t)DETOKENIZE_MAX_TOKENS * sizeof(long long));
        if (!ids) { *status = 500; return error_body("Out of memory", NULL); }
        n = json_field_int_list(json_body, "tokens", ids, DETOKENIZE_MAX_TOKENS);
        if (n < 0) {
            free(ids);
            *status = 400;
            return error_body(n == -2 ? "Too many tokens" : "'tokens' must be an array of token ids", "tokens");
        }
    }
    for (int i = 0; i < n; i++)
        if (ids[i] < 0 || ids[i] >= ctx->tok->vocab_size) {
            free(ids);
            *status = 400;
            return error_body("Token id outside the vocabulary", "tokens");
        }
    /* Each piece decoded on its own (prev = -1): the "strip the space after
     * BOS" rule generation applies would make tokenize -> detokenize lose a
     * space after a mid-text BOS id. */
    JsonBuf text;
    jb_init(&text);
    for (int i = 0; i < n; i++) {
        const char *piece = tokenizer_decode((Tokenizer *)ctx->tok, -1, (int)ids[i]);
        if (piece) jb_raw(&text, piece);
    }
    free(ids);
    char *s = jb_finish(&text);
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"prompt\":"); jb_str(&jb, s ? s : "");
    jb_raw(&jb, "}");
    free(s);
    char *out = jb_finish(&jb);
    *status = out ? 200 : 500;
    return out;
}
