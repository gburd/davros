/*
 * api/rerank.c — POST /v1/rerank. See api/rerank.h; the reference is
 * llama.cpp's tools/server (handle_rerank_impl, format_prompt_rerank,
 * format_response_rerank) at 7d7f028.
 */
#include "api/rerank.h"
#include "api/api_info.h"
#include "api/embeddings.h"
#include "api/engine_child.h"
#include "api/job_wire.h"
#include "api/json_value.h"
#include "api/json_write.h"
#include "transformer/embed.h"
#include "transformer/encoder.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* job.request of a rerank job points here (run_exclusive tells the kinds
 * of exclusive jobs apart by it). */
static const char k_rerank_tag = 'R';

typedef struct {
    int   *ids;
    int    n_ids;
    char  *text;         /* the document, for TEI's return_text */
    float  score;
} RrDoc;

struct RerankJob {
    EngineJob    job;    /* first: the engine hands back &job */
    int          n;
    RrDoc       *d;
    int          tei, return_text, top_n;
    char        *model;  /* the request's "model", NULL: the server's id */
    int          step_timeout_s;   /* the server's, for engine_job_limit_run */
    TernaryError err;
    int          stopped;          /* ENGINE_STOP_* when the run was cut short */
    char         why[256];
    EngineJob   *rows;             /* [n] the per-document batched jobs, or NULL */
    float       *hidden;           /* [n][dim] their last rows' hidden states */
};

/* A causal reranker (Qwen3-Reranker): a decoder with a rank head. The
 * --isolate-engine server holds the head without its weight (a lite
 * load): the engine process runs it. */
static int rr_decoder(const ApiContext *ctx) {
    if (ctx && ctx->server_config.isolate_engine && !engine_child_is())
        return ctx->cfg && !ctx->cfg->is_encoder && ctx->weights && ctx->weights->rank;
    return ctx && embed_rank_decoder_supported(ctx->cfg, ctx->weights, ctx->moe_cfg);
}

int api_rerank_supported(const ApiContext *ctx) {
    if (rr_decoder(ctx)) return 1;
    return ctx && ctx->cfg && ctx->cfg->is_encoder && ctx->weights && ctx->weights->enc &&
           ctx->weights->enc->rank;
}

EngineJob *api_rerank_job(RerankJob *rj) { return &rj->job; }

int api_rerank_is_job(const EngineJob *job) { return job && job->request == &k_rerank_tag; }

void api_rerank_free(RerankJob *rj) {
    if (!rj) return;
    for (int i = 0; rj->d && i < rj->n; i++) { free(rj->d[i].ids); free(rj->d[i].text); }
    free(rj->d);
    free(rj->model);
    free(rj->rows);
    free(rj->hidden);
    free(rj);
}

static void rr_free_fn(EngineJob *job) { api_rerank_free((RerankJob *)job); }

/* An item's text (llama.cpp parse_item: a string, or {"text": string |
 * [strings]}), heap. NULL with *why set. */
static char *item_text(const JsonValue *v, const char **why) {
    static const char nul[] = "strings must not contain U+0000";
    if (v->type == JV_STR) {
        /* shortcut: the pair is tokenized as a C string, so a U+0000 is
         * refused; llama.cpp keeps it as a character. */
        if (strlen(v->s) != v->len) { *why = nul; return NULL; }
        char *r = (char *)malloc(v->len + 1);
        if (!r) { *why = "out of memory"; return NULL; }
        memcpy(r, v->s, v->len + 1);
        return r;
    }
    if (v->type != JV_OBJ) {
        *why = "rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}";
        return NULL;
    }
    const JsonValue *img = json_value_get(v, "image");
    if (img && img->type != JV_NULL) { *why = "multimodal rerank input requires --mmproj"; return NULL; }
    const JsonValue *t = json_value_get(v, "text");
    size_t n = 0;
    if (t && t->type == JV_ARR) {
        for (int i = 0; i < t->n; i++) {
            if (t->v[i].type != JV_STR) { *why = "\"text\" array elements must be strings"; return NULL; }
            if (strlen(t->v[i].s) != t->v[i].len) { *why = nul; return NULL; }
            n += t->v[i].len;
        }
    } else if (t && t->type == JV_STR) {
        if (strlen(t->s) != t->len) { *why = nul; return NULL; }
        n = t->len;
    } else if (t && t->type != JV_NULL) {
        *why = "\"text\" must be a string or an array of strings";
        return NULL;
    }
    char *r = (char *)malloc(n + 1);
    if (!r) { *why = "out of memory"; return NULL; }
    size_t o = 0;
    for (int i = 0; t && t->type == JV_ARR && i < t->n; i++) {
        memcpy(r + o, t->v[i].s, t->v[i].len);
        o += t->v[i].len;
    }
    if (t && t->type == JV_STR) { memcpy(r, t->s, t->len); o = t->len; }
    r[o] = '\0';
    return r;
}

/* Appends text's tokens (no specials added; control tokens in the text
 * stay text: llama.cpp tokenizes with parse_special false) to ids. */
static int encode_plain(const ApiContext *ctx, const char *text, int *ids, int cap) {
    char *safe = tokenizer_neutralize_control(ctx->tok, text);
    if (!safe) return -1;
    const int k = safe[0] ? tokenizer_encode(ctx->tok, safe, strlen(safe), ids, cap) : 0;
    free(safe);
    return k;
}

/* The buffer holds 4 x the context: text that overflows it is too long. */
static const char too_long[] = "a query and document are longer than the model's context";

/* Appends s[0..n) to the heap string *buf (length *len), NUL-terminated.
 * Returns 0, or -1 when out of memory. */
static int rr_append(char **buf, size_t *len, const char *s, size_t n) {
    char *b = (char *)realloc(*buf, *len + n + 1);
    if (!b) return -1;
    memcpy(b + *len, s, n);
    *len += n;
    b[*len] = '\0';
    *buf = b;
    return 0;
}

/* The pair's tokens through the model's rerank template (llama.cpp
 * format_rerank_template, then a tokenize without added specials and with
 * the template's control tokens parsed): each {query} and {document} is
 * the text. Unlike llama.cpp, the query and document are neutralized
 * first, so a control-token string in them stays text (davros's rule for
 * every request text). Returns NULL or why. */
static const char *pair_tokens_tmpl(const ApiContext *ctx, const char *tmpl, const char *query,
                                    RrDoc *d) {
    char *q = tokenizer_neutralize_control(ctx->tok, query);
    char *doc = q ? tokenizer_neutralize_control(ctx->tok, d->text) : NULL;
    char *prompt = NULL;
    size_t len = 0;
    int bad = !q || !doc || rr_append(&prompt, &len, "", 0) != 0;
    for (const char *t = tmpl; !bad && *t;) {
        if (strncmp(t, "{query}", 7) == 0) {
            bad = rr_append(&prompt, &len, q, strlen(q)) != 0;
            t += 7;
        } else if (strncmp(t, "{document}", 10) == 0) {
            bad = rr_append(&prompt, &len, doc, strlen(doc)) != 0;
            t += 10;
        } else {
            bad = rr_append(&prompt, &len, t, 1) != 0;
            t++;
        }
    }
    free(q);
    free(doc);
    const int cap4 = ctx->cfg->seq_len * 4;
    const int cap = len + 8 < (size_t)cap4 ? (int)len + 8 : cap4;
    d->ids = bad ? NULL : (int *)malloc((size_t)cap * sizeof(int));
    const int n = d->ids ? tokenizer_encode(ctx->tok, prompt, len, d->ids, cap) : -1;
    free(prompt);
    if (!d->ids) return "out of memory";
    if (n < 0)
        return len + 8 > (size_t)cap ? too_long : "a query and document could not be tokenized";
    d->n_ids = n;
    return n > ctx->cfg->seq_len ? too_long : NULL;
}

/* The pair's tokens (llama.cpp format_prompt_rerank without a rerank
 * template): [BOS] query [EOS] [SEP] doc [EOS], each special where the
 * vocab adds it (EOS falls back to SEP). Returns NULL or why. */
static const char *pair_tokens(const ApiContext *ctx, const char *query, RrDoc *d) {
    const Config *cfg = ctx->cfg;
    if (rr_decoder(ctx)) return pair_tokens_tmpl(ctx, ctx->weights->rank->tmpl, query, d);
    const int bos = ctx->tok->add_bos_token ? cfg->bos_token_id : -1;
    const int eos = cfg->add_eos_token ? (cfg->eos_token_id >= 0 ? cfg->eos_token_id : cfg->sep_token_id) : -1;
    const int sep = cfg->add_sep_token ? cfg->sep_token_id : -1;
    const size_t want = strlen(query) + strlen(d->text) + 8;
    const int cap = want < (size_t)cfg->seq_len * 4 ? (int)want : cfg->seq_len * 4;
    d->ids = (int *)malloc((size_t)cap * sizeof(int));
    if (!d->ids) return "out of memory";
    int n = 0, k;
    if (bos >= 0) d->ids[n++] = bos;
    if ((k = encode_plain(ctx, query, d->ids + n, cap - n - 3)) < 0)
        return want > (size_t)cap ? too_long : "the query could not be tokenized";
    n += k;
    if (eos >= 0) d->ids[n++] = eos;
    if (sep >= 0) d->ids[n++] = sep;
    if ((k = encode_plain(ctx, d->text, d->ids + n, cap - n - 1)) < 0)
        return want > (size_t)cap ? too_long : "a document could not be tokenized";
    n += k;
    if (eos >= 0) d->ids[n++] = eos;
    d->n_ids = n;
    if (n > cfg->seq_len) return too_long;
    return NULL;
}

/* The request's fields into rj. Returns NULL or why. */
static const char *rr_fields(const ApiContext *ctx, RerankJob *rj, const JsonValue *root) {
    const JsonValue *q = json_value_get(root, "query");
    if (!q) return "\"query\" must be provided";
    const char *why = NULL;
    char *query = item_text(q, &why);
    if (!query) return why;
    const JsonValue *docs = json_value_get(root, "documents");
    if (!docs) docs = json_value_get(root, "texts");
    rj->tei = json_value_get(root, "texts") != NULL;
    const JsonValue *rt = json_value_get(root, "return_text");
    rj->return_text = rj->tei && rt && rt->type == JV_BOOL && rt->b;
    if (!docs || docs->type != JV_ARR || docs->n == 0)
        why = "\"documents\" must be a non-empty array of strings or objects";
    else if (docs->n > RERANK_MAX_DOCUMENTS) why = "too many documents (at most 1024)";
    const JsonValue *tn = json_value_get(root, "top_n");
    rj->top_n = docs && docs->type == JV_ARR ? docs->n : 0;
    if (!why && tn && tn->type != JV_NULL) {
        char *end = NULL;
        const long v = tn->type == JV_NUM ? strtol(tn->s, &end, 10) : -1;
        if (tn->type != JV_NUM || (end && *end) || v < 0) why = "\"top_n\" must be >= 0";
        else rj->top_n = v < rj->top_n ? (int)v : rj->top_n;
    }
    const JsonValue *m = json_value_get(root, "model");
    if (!why && m && m->type == JV_STR) {
        rj->model = (char *)malloc(m->len + 1);
        if (rj->model) memcpy(rj->model, m->s, m->len + 1);
        else why = "out of memory";
    }
    if (!why) {
        rj->d = (RrDoc *)calloc((size_t)docs->n, sizeof(RrDoc));
        if (!rj->d) why = "out of memory";
        rj->n = rj->d ? docs->n : 0;
    }
    long long tokens = 0;
    for (int i = 0; !why && i < rj->n; i++) {
        rj->d[i].text = item_text(&docs->v[i], &why);
        if (rj->d[i].text) why = pair_tokens(ctx, query, &rj->d[i]);
        tokens += rj->d[i].n_ids;
    }
    free(query);
    /* The tokens every pair runs, against --encoder-max-tokens. */
    const int cap = ctx->server_config.encoder_max_tokens;
    if (!why && cap > 0 && tokens > cap) {
        snprintf(rj->why, sizeof(rj->why),
                 "\"documents\": the query and documents hold %lld tokens, more than one request "
                 "may run (--encoder-max-tokens %d); send fewer or shorter documents",
                 tokens, cap);
        why = rj->why;
    }
    return why;
}

RerankJob *api_rerank_parse(const ApiContext *ctx, const char *body, size_t len, int *status,
                            const char **why) {
    *status = 501;
    if (!api_rerank_supported(ctx)) {
        *why = "This server does not support reranking (the model has no classifier head)";
        return NULL;
    }
    *status = 400;
    char err[96];
    JsonValue *root = json_value_parse(body, len, NULL, err, sizeof(err));
    if (!root || root->type != JV_OBJ) { json_value_free(root); *why = "body must be a JSON object"; return NULL; }
    json_value_keep_last(root);   /* a repeated key: the last one counts, as in llama.cpp */
    RerankJob *rj = (RerankJob *)calloc(1, sizeof(*rj));
    const char *bad = rj ? rr_fields(ctx, rj, root) : "out of memory";
    json_value_free(root);
    if (bad) {
        if (strcmp(bad, "out of memory") == 0) *status = 500;
        /* why outlives the job: it may be the job's own message. */
        static TN_THREAD_LOCAL char msg[256];
        snprintf(msg, sizeof(msg), "%s", bad);
        *why = msg;
        api_rerank_free(rj);
        return NULL;
    }
    rj->step_timeout_s = ctx->server_config.step_timeout_s;
    for (int i = 0; i < rj->n; i++) rj->job.stats.prompt_tokens += rj->d[i].n_ids;   /* the span */
    /* An encoder reranker's jobs share passes with those queued beside them. */
    rj->job.kind = rr_decoder(ctx) ? ENGINE_JOB_EXCLUSIVE : ENGINE_JOB_ENCODER;
    rj->job.request = (void *)&k_rerank_tag;
    rj->job.free_fn = rr_free_fn;
    rj->err = TN_ERR_UNSUPPORTED;
    *status = 200;
    return rj;
}

/* Rows of one encoder batch, at most: the pairs share one pass up to
 * this many rows (llama.cpp batches its rerank sequences the same way). */
#define RR_BATCH_ROWS 4096
#define RR_BATCH_SEQS 64

int api_rerank_batched(const ApiContext *ctx) {
    return rr_decoder(ctx) && api_engine_pools_rows(ctx) && ctx->parallel_slots > 1;
}

EngineJob **api_rerank_rows(const ApiContext *ctx, RerankJob *rj, int *n) {
    const int dim = ctx->cfg->dim;
    *n = 0;
    rj->rows = (EngineJob *)calloc((size_t)rj->n, sizeof(EngineJob));
    rj->hidden = (float *)calloc((size_t)rj->n * (size_t)dim, sizeof(float));
    EngineJob **list = (EngineJob **)malloc((size_t)rj->n * sizeof(EngineJob *));
    if (!rj->rows || !rj->hidden || !list) { free(list); return NULL; }
    for (int i = 0; i < rj->n; i++) {
        EngineJob *j = &rj->rows[i];
        j->kind = ENGINE_JOB_BATCHED;
        gen_params_default(&j->gp);
        j->gp.prompt_ids = rj->d[i].ids;
        j->gp.n_prompt_ids = rj->d[i].n_ids;
        j->gp.max_tokens = 0;
        j->gp.pool_out = rj->hidden + (size_t)i * dim;
        j->gp.pool_mode = ENC_POOL_RANK;   /* the last row; its rank head follows */
        j->prompt_tokens = rj->d[i].n_ids;
        j->stats.prompt_tokens = rj->d[i].n_ids;
        list[i] = j;
    }
    *n = rj->n;
    return list;
}

void api_rerank_rows_done(const ApiContext *ctx, RerankJob *rj) {
    const int n_out = ctx->weights->rank->n_out;
    /* --isolate-engine: the engine process applied the rank head, and each
     * row's buffer holds its scores (api_job_output()). */
    const int scored = ctx->server_config.isolate_engine && !engine_child_is();
    float *o = (float *)malloc((size_t)n_out * sizeof(float));
    rj->err = o ? TN_OK : TN_ERR_OOM;
    for (int i = 0; i < rj->n && rj->err == TN_OK; i++) {
        if (rj->rows[i].stats.finish_reason != GEN_FINISH_STOP) {
            rj->err = TN_ERR_INVALID_ARGS;
            break;
        }
        const float *x = rj->hidden + (size_t)i * ctx->cfg->dim;
        if (scored) memcpy(o, x, (size_t)n_out * sizeof(float));
        else embed_rank_finish(ctx->weights, x, o, ctx->tp);
        rj->d[i].score = o[0];
    }
    free(o);
}

/* What the run reads: each pair's token ids. */
void api_rerank_wire_in(const RerankJob *rj, JobWire *w) {
    job_wire_int(w, rj->n);
    job_wire_int(w, rj->step_timeout_s);
    for (int i = 0; i < rj->n; i++) job_wire_ints(w, rj->d[i].ids, rj->d[i].n_ids);
}

EngineJob *api_rerank_from_wire(const ApiContext *ctx, JobWireRd *r) {
    (void)ctx;
    const int n = job_wire_get_int(r);
    if (r->bad || n <= 0 || n > RERANK_MAX_DOCUMENTS) return NULL;
    RerankJob *rj = (RerankJob *)calloc(1, sizeof(*rj));
    if (!rj) return NULL;
    rj->step_timeout_s = job_wire_get_int(r);
    rj->d = (RrDoc *)calloc((size_t)n, sizeof(RrDoc));
    int bad = !rj->d;
    if (!bad) rj->n = n;
    for (int i = 0; !bad && i < n; i++) {
        rj->d[i].ids = job_wire_get_ints(r, INT32_MAX, &rj->d[i].n_ids);
        bad = r->bad || !rj->d[i].ids;
    }
    if (bad) { api_rerank_free(rj); return NULL; }
    rj->job.request = (void *)&k_rerank_tag;
    rj->job.free_fn = rr_free_fn;
    rj->err = TN_ERR_UNSUPPORTED;
    return &rj->job;
}

/* The run's result: its error, why it stopped, and each pair's score. */
void api_rerank_wire_out(const EngineJob *job, JobWire *w) {
    const RerankJob *rj = (const RerankJob *)(const void *)job;
    job_wire_int(w, (int)rj->err);
    job_wire_int(w, rj->stopped);
    job_wire_int(w, rj->n);
    for (int i = 0; i < rj->n; i++) job_wire_floats(w, &rj->d[i].score, 1);
}

int api_rerank_take_out(EngineJob *job, JobWireRd *r) {
    RerankJob *rj = (RerankJob *)job;
    rj->err = (TernaryError)job_wire_get_int(r);
    rj->stopped = job_wire_get_int(r);
    if (job_wire_get_int(r) != rj->n) r->bad = 1;
    for (int i = 0; !r->bad && i < rj->n; i++) job_wire_get_floats(r, &rj->d[i].score, 1);
    if (r->bad) rj->err = TN_ERR_INVALID_ARGS;
    return r->bad ? -1 : 0;
}

static int rr_aborted(void *job) { return engine_job_should_stop((EngineJob *)job) != 0; }

/* A causal reranker's pairs, one causal pass each (each one's KV starts
 * from position 0 in the server's RunState). */
static void rr_run_decoder(RerankJob *rj, EngineJob *job, ApiContext *ctx) {
    const int n_out = ctx->weights->rank->n_out;
    float *o = (float *)malloc((size_t)n_out * sizeof(float));
    rj->err = o ? TN_OK : TN_ERR_OOM;
    for (int i = 0; i < rj->n && rj->err == TN_OK; i++) {
        rj->err = embed_rank_decoder(ctx->cfg, ctx->weights, ctx->moe_cfg, ctx->run_state,
                                     rj->d[i].ids, rj->d[i].n_ids, o, ctx->tp, rr_aborted, job);
        if (rj->err == TN_OK) rj->d[i].score = o[0];
    }
    free(o);
    /* The pass overwrote the KV the prefix cache describes. */
    prefix_cache_reset(&ctx->prefix_cache);
}

void api_rerank_run(EngineJob *job, ApiContext *ctx) {
    RerankJob *rj = (RerankJob *)job;
    if (rr_decoder(ctx)) {
        engine_job_limit_run(job, rj->step_timeout_s);
        rr_run_decoder(rj, job, ctx);
        if (rj->err != TN_OK) rj->stopped = engine_job_should_stop(job);
        job->stats.finish_reason = rj->err == TN_OK ? GEN_FINISH_STOP : GEN_FINISH_ERROR;
        return;
    }
    const EncoderWeights *ew = ctx->weights->enc;
    const int n_out = ew->rank->n_out;
    const EncRun run = { ctx->tp, rr_aborted, job, &ctx->enc_dev, NULL };
    EncSeq seqs[RR_BATCH_SEQS];
    float *o = (float *)malloc((size_t)RR_BATCH_SEQS * (size_t)n_out * sizeof(float));
    engine_job_limit_run(job, rj->step_timeout_s);
    rj->err = o ? TN_OK : TN_ERR_OOM;
    for (int i = 0; i < rj->n && rj->err == TN_OK;) {
        if (engine_job_should_stop(job)) { rj->err = TN_ERR_INVALID_ARGS; break; }
        /* The pairs from i whose rows fit one batch (always one). */
        int k = 0, rows = 0;
        while (i + k < rj->n && k < RR_BATCH_SEQS && (k == 0 || rows + rj->d[i + k].n_ids <= RR_BATCH_ROWS)) {
            seqs[k] = (EncSeq){ rj->d[i + k].ids, rj->d[i + k].n_ids };
            rows += rj->d[i + k].n_ids;
            k++;
        }
        rj->err = encoder_rank(ew, seqs, k, o, &run);
        for (int j = 0; rj->err == TN_OK && j < k; j++) rj->d[i + j].score = o[(size_t)j * n_out];
        i += k;
    }
    free(o);
    /* A pass the poll cut short says why; one that finished keeps its result. */
    if (rj->err != TN_OK) rj->stopped = engine_job_should_stop(job);
    job->stats.finish_reason = rj->err == TN_OK ? GEN_FINISH_STOP : GEN_FINISH_ERROR;
}

/* Stops a group's passes once every job in it asked to stop. */
typedef struct { EngineJob *const *jobs; int n; } RrGroup;

static int rr_group_aborted(void *arg) {
    const RrGroup *g = (const RrGroup *)arg;
    for (int i = 0; i < g->n; i++)
        if (!engine_job_should_stop(g->jobs[i])) return 0;
    return 1;
}

void api_rerank_run_group(EngineJob *const *jobs, int n, ApiContext *ctx) {
    /* Every pair of every job in order: passes take pairs across jobs. */
    int total = 0;
    for (int i = 0; i < n; i++) total += ((RerankJob *)jobs[i])->n;
    RrDoc **all = (RrDoc **)malloc((size_t)total * sizeof(RrDoc *));
    const EncoderWeights *ew = ctx->weights->enc;
    const int n_out = ew->rank->n_out;
    float *o = (float *)malloc((size_t)RR_BATCH_SEQS * (size_t)n_out * sizeof(float));
    TernaryError err = all && o ? TN_OK : TN_ERR_OOM;
    for (int i = 0, k = 0; err == TN_OK && i < n; i++) {
        RerankJob *rj = (RerankJob *)jobs[i];
        engine_job_limit_run(jobs[i], rj->step_timeout_s);
        for (int j = 0; j < rj->n; j++) all[k++] = &rj->d[j];
    }
    RrGroup g = { jobs, n };
    const EncRun run = { ctx->tp, rr_group_aborted, &g, &ctx->enc_dev, NULL };
    EncSeq seqs[RR_BATCH_SEQS];
    for (int i = 0; i < total && err == TN_OK;) {
        if (rr_group_aborted(&g)) { err = TN_ERR_INVALID_ARGS; break; }
        int k = 0, rows = 0;
        while (i + k < total && k < RR_BATCH_SEQS &&
               (k == 0 || rows + all[i + k]->n_ids <= RR_BATCH_ROWS)) {
            seqs[k] = (EncSeq){ all[i + k]->ids, all[i + k]->n_ids };
            rows += all[i + k]->n_ids;
            k++;
        }
        err = encoder_rank(ew, seqs, k, o, &run);
        for (int j = 0; err == TN_OK && j < k; j++) all[i + j]->score = o[(size_t)j * n_out];
        i += k;
    }
    free(o);
    free(all);
    for (int i = 0; i < n; i++) {
        RerankJob *rj = (RerankJob *)jobs[i];
        rj->stopped = engine_job_should_stop(jobs[i]);
        rj->err = err != TN_OK ? err : rj->stopped ? TN_ERR_INVALID_ARGS : TN_OK;
        jobs[i]->stats.finish_reason = rj->err == TN_OK ? GEN_FINISH_STOP : GEN_FINISH_ERROR;
    }
}

static int by_score(const void *a, const void *b) {
    const RrDoc *x = *(const RrDoc *const *)a, *y = *(const RrDoc *const *)b;
    return x->score < y->score ? 1 : x->score > y->score ? -1 : 0;
}

char *api_rerank_reply(const ApiContext *ctx, RerankJob *rj, int *status) {
    *status = 500;
    JsonBuf jb;
    jb_init(&jb);
    if (rj->err != TN_OK) {
        if (rj->stopped == ENGINE_STOP_DEADLINE) *status = 503;
        jb_raw(&jb, rj->stopped == ENGINE_STOP_DEADLINE
                    ? "{\"error\":{\"message\":\"the request ran past half of --step-timeout and was "
                      "stopped; send fewer or shorter documents\",\"type\":\"server_error\"}}"
                    : "{\"error\":{\"message\":\"reranking failed\",\"type\":\"server_error\"}}");
        return jb_finish(&jb);
    }
    RrDoc **order = (RrDoc **)malloc((size_t)rj->n * sizeof(RrDoc *));
    if (!order) return NULL;
    long long tokens = 0;
    for (int i = 0; i < rj->n; i++) { order[i] = &rj->d[i]; tokens += rj->d[i].n_ids; }
    /* llama.cpp std::sort, highest first; ties keep no particular order. */
    qsort(order, (size_t)rj->n, sizeof(*order), by_score);
    if (!rj->tei) {
        jb_raw(&jb, "{\"model\":"); jb_str(&jb, rj->model ? rj->model : api_model_id(ctx));
        jb_raw(&jb, ",\"object\":\"list\",\"usage\":{\"prompt_tokens\":"); jb_int(&jb, tokens);
        jb_raw(&jb, ",\"total_tokens\":"); jb_int(&jb, tokens);
        jb_raw(&jb, "},\"results\":");
    }
    jb_raw(&jb, "[");
    char num[40];
    for (int i = 0; i < rj->top_n; i++) {
        jb_raw(&jb, i ? ",{\"index\":" : "{\"index\":");
        jb_int(&jb, order[i] - rj->d);
        snprintf(num, sizeof(num), rj->tei ? ",\"score\":%.9g" : ",\"relevance_score\":%.9g", (double)order[i]->score);
        jb_raw(&jb, num);
        if (rj->return_text) { jb_raw(&jb, ",\"text\":"); jb_str(&jb, order[i]->text); }
        jb_raw(&jb, "}");
    }
    jb_raw(&jb, rj->tei ? "]" : "]}");
    free(order);
    char *out = jb_finish(&jb);
    *status = out ? 200 : 500;
    return out;
}
