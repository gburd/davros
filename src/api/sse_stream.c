/*
 * api/sse_stream.c — see api/sse_stream.h.
 */

#include "api/sse_stream.h"
#include "api/json_write.h"
#include "tokenizer/unicode.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* vLLM's floor for a log-probability (-inf is not JSON). */
#define LP_FLOOR -9999.0

int lp_list_add_record(LogprobList *l, const char *rec) {
    if (!l || !rec || l->stride < 1) return -1;
    if (l->n == l->cap) {
        int cap = l->cap ? l->cap * 2 : 64;
        LpPair *nv = (LpPair *)realloc(l->v, (size_t)cap * (size_t)l->stride * sizeof(LpPair));
        if (!nv) return -1;
        l->v = nv;
        l->cap = cap;
    }
    LpPair *row = l->v + (size_t)l->n * (size_t)l->stride;
    for (int i = 0; i < l->stride; i++) { row[i].id = -1; row[i].lp = NAN; }
    const char *p = rec;
    for (int i = 0; i < l->stride && *p; i++) {
        char *end = NULL;
        long id = strtol(p, &end, 10);
        if (end == p) return -1;
        p = end;
        float lp = strtof(p, &end);
        if (end == p) return -1;
        p = end;
        row[i].id = (int)id;
        row[i].lp = lp;
        while (*p == ' ') p++;
    }
    if (row[0].id < 0) return -1;
    l->n++;
    return 0;
}

void lp_list_free(LogprobList *l) {
    if (!l) return;
    free(l->v);
    memset(l, 0, sizeof(*l));
}

/* A token's text for logprobs: its piece decoded on its own, with invalid
 * UTF-8 (a byte token, half a character) replaced by U+FFFD so the JSON
 * stays valid; the exact bytes go in "bytes". Writes the raw bytes to raw
 * (cap 512) and the cleaned text to text (cap 4 * 512). */
static void token_text(const Tokenizer *tok, int id, char *raw, char *text) {
    const char *piece = tokenizer_decode((Tokenizer *)tok, -1, id);
    size_t n = strlen(piece);
    if (n > 511) n = 511;
    memcpy(raw, piece, n);
    raw[n] = '\0';
    (void)tn_utf8_sanitize(raw, n, text);
}

static long utf8_codepoints(const char *s) {
    long n = 0;
    for (; *s; s++) if (((unsigned char)*s & 0xC0) != 0x80) n++;
    return n;
}

static void jb_lp(JsonBuf *jb, float lp) {
    double v = (double)lp;
    jb_num(jb, isnan(v) ? LP_FLOOR : v < LP_FLOOR ? LP_FLOOR : v);
}

static void jb_bytes(JsonBuf *jb, const char *raw) {
    jb_raw(jb, "[");
    for (const unsigned char *p = (const unsigned char *)raw; *p; p++) {
        if (p != (const unsigned char *)raw) jb_raw(jb, ",");
        jb_int(jb, *p);
    }
    jb_raw(jb, "]");
}

/* Chat: {"content":[{"token","logprob","bytes","top_logprobs":[...]}, ...]} */
static void chat_logprobs(JsonBuf *jb, const RespDesc *d, const RespChoice *c) {
    char raw[512], text[2048];
    jb_raw(jb, "{\"content\":[");
    for (int r = c->lp_from; r < c->lp_to; r++) {
        const LpPair *row = c->lp->v + (size_t)r * (size_t)c->lp->stride;
        if (r > c->lp_from) jb_raw(jb, ",");
        for (int i = 0; i < c->lp->stride; i++) {
            if (row[i].id < 0) continue;
            if (i == 1) jb_raw(jb, ",\"top_logprobs\":[");
            else if (i > 1) jb_raw(jb, ",");
            token_text(d->tok, row[i].id, raw, text);
            jb_raw(jb, "{\"token\":"); jb_str(jb, text);
            jb_raw(jb, ",\"logprob\":"); jb_lp(jb, row[i].lp);
            jb_raw(jb, ",\"bytes\":"); jb_bytes(jb, raw);
            if (i > 0) jb_raw(jb, "}");
        }
        if (c->lp->stride < 2 || row[1].id < 0) jb_raw(jb, ",\"top_logprobs\":[");
        jb_raw(jb, "]}");
    }
    jb_raw(jb, "]}");
}

/* Completions: {"tokens","token_logprobs","top_logprobs","text_offset"};
 * top_logprobs holds the token itself and the top N (OpenAI's N + 1),
 * null for a token without a log-probability. */
static void completion_logprobs(JsonBuf *jb, const RespDesc *d, const RespChoice *c) {
    char raw[512], text[2048];
    int stride = c->lp->stride;
    jb_raw(jb, "{\"tokens\":[");
    for (int r = c->lp_from; r < c->lp_to; r++) {
        if (r > c->lp_from) jb_raw(jb, ",");
        token_text(d->tok, c->lp->v[(size_t)r * (size_t)stride].id, raw, text);
        jb_str(jb, text);
    }
    jb_raw(jb, "],\"token_logprobs\":[");
    for (int r = c->lp_from; r < c->lp_to; r++) {
        const LpPair *row = c->lp->v + (size_t)r * (size_t)stride;
        if (r > c->lp_from) jb_raw(jb, ",");
        if (isnan(row[0].lp)) jb_raw(jb, "null"); else jb_lp(jb, row[0].lp);
    }
    jb_raw(jb, "],\"top_logprobs\":[");
    for (int r = c->lp_from; r < c->lp_to; r++) {
        const LpPair *row = c->lp->v + (size_t)r * (size_t)stride;
        if (r > c->lp_from) jb_raw(jb, ",");
        if (isnan(row[0].lp)) { jb_raw(jb, "null"); continue; }
        jb_raw(jb, "{");
        int first = 1;
        for (int i = 0; i < stride; i++) {
            if (row[i].id < 0 || (i > 0 && row[i].id == row[0].id)) continue;
            token_text(d->tok, row[i].id, raw, text);
            if (!first) jb_raw(jb, ",");
            first = 0;
            jb_key(jb, text);
            jb_lp(jb, row[i].lp);
        }
        jb_raw(jb, "}");
    }
    jb_raw(jb, "],\"text_offset\":[");
    long off = c->text_offset ? *c->text_offset : 0;
    for (int r = c->lp_from; r < c->lp_to; r++) {
        if (r > c->lp_from) jb_raw(jb, ",");
        jb_int(jb, off);
        token_text(d->tok, c->lp->v[(size_t)r * (size_t)stride].id, raw, text);
        off += utf8_codepoints(text);
    }
    if (c->text_offset) *c->text_offset = off;
    jb_raw(jb, "]}");
}

static void choice_json(JsonBuf *jb, const RespDesc *d, const RespChoice *c) {
    jb_raw(jb, "{\"index\":"); jb_int(jb, c->index);
    if (d->completions) {
        jb_raw(jb, ",\"text\":"); jb_str(jb, c->text ? c->text : "");
    } else if (d->chunk) {
        jb_raw(jb, ",\"delta\":{");
        int any = 0;
        if (c->reasoning) { jb_key(jb, "reasoning_content"); jb_str(jb, c->reasoning); any = 1; }
        if (c->text) { jb_raw(jb, any ? "," : ""); jb_key(jb, "content"); jb_str(jb, c->text); any = 1; }
        if (c->tool_calls) { jb_raw(jb, any ? "," : ""); jb_key(jb, "tool_calls"); jb_raw(jb, c->tool_calls); }
        jb_raw(jb, "}");
    } else {
        jb_raw(jb, ",\"message\":{\"role\":\"assistant\",\"content\":");
        if (c->tool_calls && (!c->text || !c->text[0])) jb_raw(jb, "null");
        else jb_str(jb, c->text ? c->text : "");
        if (c->tool_calls) { jb_raw(jb, ","); jb_key(jb, "tool_calls"); jb_raw(jb, c->tool_calls); }
        if (c->reasoning && c->reasoning[0]) {
            jb_raw(jb, ","); jb_key(jb, "reasoning_content"); jb_str(jb, c->reasoning);
        }
        jb_raw(jb, "}");
    }
    jb_raw(jb, ",\"logprobs\":");
    if (!c->lp) jb_raw(jb, "null");
    else if (d->completions) completion_logprobs(jb, d, c);
    else chat_logprobs(jb, d, c);
    jb_raw(jb, ",\"finish_reason\":");
    if (c->finish_reason) jb_str(jb, c->finish_reason); else jb_raw(jb, "null");
    jb_raw(jb, "}");
}

/* ,"timings":{...} with llama.cpp's field names; a rate is 0 when its
 * time is. */
static void timings_json(JsonBuf *jb, const RespTimings *t) {
    jb_raw(jb, ",\"timings\":{\"cache_n\":"); jb_int(jb, t->cache_n);
    jb_raw(jb, ",\"prompt_n\":"); jb_int(jb, t->prompt_n);
    jb_raw(jb, ",\"prompt_ms\":"); jb_num(jb, t->prompt_ms);
    jb_raw(jb, ",\"prompt_per_second\":");
    jb_num(jb, t->prompt_ms > 0 ? t->prompt_n * 1000.0 / t->prompt_ms : 0.0);
    jb_raw(jb, ",\"predicted_n\":"); jb_int(jb, t->predicted_n);
    jb_raw(jb, ",\"predicted_ms\":"); jb_num(jb, t->predicted_ms);
    jb_raw(jb, ",\"predicted_per_second\":");
    jb_num(jb, t->predicted_ms > 0 ? t->predicted_n * 1000.0 / t->predicted_ms : 0.0);
    jb_raw(jb, "}");
}

char *resp_json(const RespDesc *d) {
    JsonBuf jb;
    jb_init(&jb);
    if (d->sse) jb_raw(&jb, "data: ");
    jb_raw(&jb, "{\"id\":"); jb_str(&jb, d->id);
    jb_raw(&jb, ",\"object\":");
    jb_str(&jb, d->completions ? "text_completion" : d->chunk ? "chat.completion.chunk" : "chat.completion");
    jb_raw(&jb, ",\"created\":"); jb_int(&jb, d->created);
    jb_raw(&jb, ",\"model\":"); jb_str(&jb, d->model ? d->model : "local");
    jb_raw(&jb, ",\"choices\":[");
    for (int i = 0; i < d->n_choices; i++) {
        if (i) jb_raw(&jb, ",");
        choice_json(&jb, d, &d->choices[i]);
    }
    jb_raw(&jb, "]");
    if (d->with_usage) {
        jb_raw(&jb, ",\"usage\":{\"prompt_tokens\":"); jb_int(&jb, d->prompt_tokens);
        jb_raw(&jb, ",\"completion_tokens\":"); jb_int(&jb, d->completion_tokens);
        jb_raw(&jb, ",\"total_tokens\":"); jb_int(&jb, d->prompt_tokens + d->completion_tokens);
        jb_raw(&jb, ",\"prompt_tokens_details\":{\"cached_tokens\":"); jb_int(&jb, d->cached_tokens);
        jb_raw(&jb, "}}");
    }
    if (d->with_usage && d->timings) timings_json(&jb, d->timings);
    jb_raw(&jb, d->sse ? "}\n\n" : "}");
    return jb_finish(&jb);
}
