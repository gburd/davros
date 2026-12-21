/*
 * api/embeddings.c — POST /v1/embeddings. See api/embeddings.h.
 */
#include "api/embeddings.h"
#include "api/job_wire.h"
#include "api/json_value.h"
#include "api/json_write.h"
#include "transformer/embed.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* job.request of an embeddings job points here (run_exclusive tells the
 * kinds of exclusive jobs apart by it). */
static const char k_embed_tag = 'E';

struct EmbedJob {
    EngineJob    job;        /* first: the engine hands back &job */
    EngineJob   *rows;       /* [n] the per-input batched jobs (api_embeddings_rows), or NULL */
    int          n;          /* inputs */
    int        **ids;        /* [n] token ids of each input */
    int         *lens;       /* [n] */
    float       *vecs;       /* [n][dim], filled on the device thread */
    int          dim, out_dim, base64, total_tokens;
    int          pooling;          /* the model's (cfg->pooling) */
    int          step_timeout_s;   /* the server's, for engine_job_limit_run */
    TernaryError err;
    int          stopped;          /* ENGINE_STOP_* when the run was cut short */
};

EngineJob *api_embeddings_job(EmbedJob *ej) { return &ej->job; }

int api_embeddings_is_job(const EngineJob *job) { return job && job->request == &k_embed_tag; }

void api_embeddings_free(EmbedJob *ej) {
    if (!ej) return;
    for (int i = 0; ej->ids && i < ej->n; i++) free(ej->ids[i]);
    free(ej->ids);
    free(ej->lens);
    free(ej->vecs);
    free(ej->rows);
    free(ej);
}

static void embed_free_fn(EngineJob *job) { api_embeddings_free((EmbedJob *)job); }

/* One input (a string or an array of ids) into ej->ids[i]. Returns NULL or why. */
static const char *take_input(const ApiContext *ctx, EmbedJob *ej, int i, const JsonValue *v) {
    const int max = ctx->cfg->seq_len;
    if (v->type == JV_STR) {
        if (v->len == 0) return "'input' strings must not be empty";
        const int cap = (int)v->len + 4;
        ej->ids[i] = (int *)malloc((size_t)cap * sizeof(int));
        if (!ej->ids[i]) return "out of memory";
        ej->lens[i] = embed_tokenize(ctx->cfg, ctx->tok, v->s, v->len, ej->ids[i], cap);
        if (ej->lens[i] <= 0) return "an input could not be tokenized";
    } else if (v->type == JV_ARR && v->n > 0) {
        ej->ids[i] = (int *)malloc((size_t)v->n * sizeof(int));
        if (!ej->ids[i]) return "out of memory";
        for (int k = 0; k < v->n; k++) {
            char *end = NULL;
            long t = v->v[k].type == JV_NUM ? strtol(v->v[k].s, &end, 10) : -1;
            if (v->v[k].type != JV_NUM || (end && *end) || t < 0 || t >= ctx->cfg->vocab_size)
                return "token ids must be integers inside the vocabulary";
            ej->ids[i][k] = (int)t;
        }
        ej->lens[i] = v->n;
    } else {
        return "'input' must be a string, an array of strings, or token ids";
    }
    if (ej->lens[i] > max) return "an input is longer than the model's context";
    ej->total_tokens += ej->lens[i];
    if (ej->total_tokens > (max > EMBED_MAX_TOKENS ? max : EMBED_MAX_TOKENS))
        return "the inputs hold more tokens than one request may (65536, or the context if longer)";
    return NULL;
}

/* The fields other than input: encoding_format and dimensions. */
static const char *take_options(const JsonValue *root, EmbedJob *ej, const char **param) {
    const JsonValue *fmt = json_value_get(root, "encoding_format");
    if (fmt && !json_value_is_str(fmt, "float") && !json_value_is_str(fmt, "base64")) {
        *param = "encoding_format";
        return "encoding_format must be \"float\" or \"base64\"";
    }
    ej->base64 = fmt && json_value_is_str(fmt, "base64");
    const JsonValue *dm = json_value_get(root, "dimensions");
    ej->out_dim = ej->dim;
    if (dm && dm->type != JV_NULL) {
        char *end = NULL;
        long d = dm->type == JV_NUM ? strtol(dm->s, &end, 10) : 0;
        if (dm->type != JV_NUM || (end && *end) || d < 1 || d > ej->dim) {
            *param = "dimensions";
            return "dimensions must be an integer from 1 to the model's embedding width";
        }
        ej->out_dim = (int)d;
    }
    return NULL;
}

EmbedJob *api_embeddings_parse(const ApiContext *ctx, const char *body, size_t len,
                               int *status, const char **why, const char **param) {
    *status = 400;
    *param = "input";
    if (!embed_supported(ctx->cfg, ctx->weights)) {
        *status = 501;
        *why = "This model has no embedding output (it is neither an encoder nor has a pooling_type)";
        return NULL;
    }
    char err[96];
    JsonValue *root = json_value_parse(body, len, NULL, err, sizeof(err));
    if (!root || root->type != JV_OBJ) { json_value_free(root); *why = "body must be a JSON object"; return NULL; }
    const JsonValue *in = json_value_get(root, "input");
    /* One input: a string, or one array of ids. Several: an array of those. */
    int single = in && (in->type == JV_STR || (in->type == JV_ARR && in->n > 0 && in->v[0].type == JV_NUM));
    int n = !in ? 0 : single ? 1 : in->type == JV_ARR ? in->n : 0;
    if (n <= 0 || n > EMBED_MAX_INPUTS) {
        json_value_free(root);
        *why = n > EMBED_MAX_INPUTS ? "too many inputs" : "'input' must be a non-empty string or array";
        return NULL;
    }
    EmbedJob *ej = (EmbedJob *)calloc(1, sizeof(*ej));
    if (ej) {
        ej->n = n;
        ej->dim = ctx->cfg->dim;
        ej->ids = (int **)calloc((size_t)n, sizeof(int *));
        ej->lens = (int *)calloc((size_t)n, sizeof(int));
        ej->vecs = (float *)malloc((size_t)n * (size_t)ej->dim * sizeof(float));
    }
    const char *bad = !ej || !ej->ids || !ej->lens || !ej->vecs ? "out of memory" : NULL;
    for (int i = 0; !bad && i < n; i++) bad = take_input(ctx, ej, i, single ? in : &in->v[i]);
    if (!bad) bad = take_options(root, ej, param);
    json_value_free(root);
    /* An encoder's inputs, all together, against --encoder-max-tokens (as
     * /v1/rerank's pairs): its attention grows with the square of a length. */
    static TN_THREAD_LOCAL char msg[256];
    const int cap = ctx->server_config.encoder_max_tokens;
    if (!bad && ctx->cfg->is_encoder && cap > 0 && ej->total_tokens > cap) {
        snprintf(msg, sizeof(msg),
                 "the inputs hold %d tokens, more than one request may run "
                 "(--encoder-max-tokens %d); send fewer inputs per request or raise "
                 "--encoder-max-tokens",
                 ej->total_tokens, cap);
        bad = msg;
    }
    if (bad) {
        *status = strcmp(bad, "out of memory") == 0 ? 500 : 400;
        *why = bad;
        api_embeddings_free(ej);
        return NULL;
    }
    ej->step_timeout_s = ctx->server_config.step_timeout_s;
    ej->pooling = ctx->cfg->pooling;
    ej->job.stats.prompt_tokens = ej->total_tokens;   /* the request's span */
    /* An encoder model's jobs share passes with those queued beside them. */
    ej->job.kind = ctx->cfg->is_encoder ? ENGINE_JOB_ENCODER : ENGINE_JOB_EXCLUSIVE;
    ej->job.request = (void *)&k_embed_tag;
    ej->job.free_fn = embed_free_fn;
    ej->err = TN_ERR_UNSUPPORTED;
    *status = 200;
    return ej;
}

int api_embeddings_batched(const ApiContext *ctx) {
    return ctx && !ctx->cfg->is_encoder && api_engine_pools_rows(ctx) && ctx->parallel_slots > 1;
}

int api_engine_pools_rows(const ApiContext *ctx) {
    if (ctx->engine.core) return !ctx->n_parts;
    /* --isolate-engine: the engine process's hello says what its core does. */
    const EngineLink *l = &ctx->elink;
    return ctx->server_config.isolate_engine && atomic_load(&l->have_hello) && l->hello.pool_rows;
}

EngineJob **api_embeddings_rows(EmbedJob *ej, int *n) {
    *n = 0;
    ej->rows = (EngineJob *)calloc((size_t)ej->n, sizeof(EngineJob));
    EngineJob **list = (EngineJob **)malloc((size_t)ej->n * sizeof(EngineJob *));
    if (!ej->rows || !list) { free(list); return NULL; }
    for (int i = 0; i < ej->n; i++) {
        EngineJob *j = &ej->rows[i];
        j->kind = ENGINE_JOB_BATCHED;
        gen_params_default(&j->gp);
        j->gp.prompt_ids = ej->ids[i];
        j->gp.n_prompt_ids = ej->lens[i];
        j->gp.max_tokens = 0;
        j->gp.pool_out = ej->vecs + (size_t)i * ej->dim;
        j->gp.pool_mode = ej->pooling;
        memset(j->gp.pool_out, 0, (size_t)ej->dim * sizeof(float));
        j->prompt_tokens = ej->lens[i];
        j->stats.prompt_tokens = ej->lens[i];
        list[i] = j;
    }
    *n = ej->n;
    return list;
}

void api_embeddings_rows_done(const ApiContext *ctx, EmbedJob *ej, int ok) {
    ej->err = ok ? TN_OK : TN_ERR_INVALID_ARGS;
    for (int i = 0; ok && i < ej->n; i++) {
        if (ej->rows[i].stats.finish_reason != GEN_FINISH_STOP) {
            ej->err = TN_ERR_INVALID_ARGS;
            break;
        }
        embed_pool_finish(ctx->cfg, ej->vecs + (size_t)i * ej->dim, ej->lens[i]);
    }
}

/* What the run reads: the token ids of each input and the pooling. */
void api_embeddings_wire_in(const EmbedJob *ej, JobWire *w) {
    job_wire_int(w, ej->n);
    job_wire_int(w, ej->pooling);
    job_wire_int(w, ej->step_timeout_s);
    for (int i = 0; i < ej->n; i++) job_wire_ints(w, ej->ids[i], ej->lens[i]);
}

EngineJob *api_embeddings_from_wire(const ApiContext *ctx, JobWireRd *r) {
    const int n = job_wire_get_int(r);
    if (r->bad || n <= 0 || n > EMBED_MAX_INPUTS) return NULL;
    EmbedJob *ej = (EmbedJob *)calloc(1, sizeof(*ej));
    if (!ej) return NULL;
    ej->n = n;
    ej->dim = ej->out_dim = ctx->cfg->dim;
    ej->pooling = job_wire_get_int(r);
    ej->step_timeout_s = job_wire_get_int(r);
    ej->ids = (int **)calloc((size_t)n, sizeof(int *));
    ej->lens = (int *)calloc((size_t)n, sizeof(int));
    ej->vecs = (float *)malloc((size_t)n * (size_t)ej->dim * sizeof(float));
    int bad = !ej->ids || !ej->lens || !ej->vecs;
    for (int i = 0; !bad && i < n; i++) {
        ej->ids[i] = job_wire_get_ints(r, EMBED_MAX_TOKENS, &ej->lens[i]);
        bad = r->bad || !ej->ids[i];
    }
    if (bad) { api_embeddings_free(ej); return NULL; }
    ej->job.request = (void *)&k_embed_tag;
    ej->job.free_fn = embed_free_fn;
    ej->err = TN_ERR_UNSUPPORTED;
    return &ej->job;
}

/* The run's result: its error, why it stopped, and on success the vectors
 * (before the reply's pooling, which the server does). */
void api_embeddings_wire_out(const EngineJob *job, JobWire *w) {
    const EmbedJob *ej = (const EmbedJob *)(const void *)job;
    job_wire_int(w, (int)ej->err);
    job_wire_int(w, ej->stopped);
    if (ej->err == TN_OK) job_wire_floats(w, ej->vecs, ej->n * ej->dim);
}

int api_embeddings_take_out(EngineJob *job, JobWireRd *r) {
    EmbedJob *ej = (EmbedJob *)job;
    ej->err = (TernaryError)job_wire_get_int(r);
    ej->stopped = job_wire_get_int(r);
    if (!r->bad && ej->err == TN_OK) job_wire_get_floats(r, ej->vecs, ej->n * ej->dim);
    if (r->bad) ej->err = TN_ERR_INVALID_ARGS;
    return r->bad ? -1 : 0;
}

static int job_aborted(void *job) { return engine_job_should_stop((EngineJob *)job) != 0; }

/* A group of embeddings jobs (ENGINE_JOB_ENCODER riders): every input of
 * every job in one embed_ids_batch call, so the encoder passes take inputs
 * from several requests (64 sequences, 4096 rows a pass). The passes stop
 * only once every job in the group asked to stop; a job that asked earlier
 * gets its stop reason, and its vectors are not sent (the reply is an
 * error). Each job's deadline is its own (engine_job_limit_run). */
typedef struct { EngineJob *const *jobs; int n; } EmbedGroup;

static int group_aborted(void *arg) {
    const EmbedGroup *g = (const EmbedGroup *)arg;
    for (int i = 0; i < g->n; i++)
        if (!engine_job_should_stop(g->jobs[i])) return 0;
    return 1;
}

void api_embeddings_run_group(EngineJob *const *jobs, int n, ApiContext *ctx) {
    int total = 0;
    for (int i = 0; i < n; i++) total += ((EmbedJob *)jobs[i])->n;
    const int **ids = (const int **)calloc((size_t)total, sizeof(int *));
    int *lens = (int *)calloc((size_t)total, sizeof(int));
    const int dim = ctx->cfg->dim;
    float *vecs = (float *)malloc((size_t)total * (size_t)dim * sizeof(float));
    TernaryError err = ids && lens && vecs ? TN_OK : TN_ERR_OOM;
    for (int i = 0, k = 0; err == TN_OK && i < n; i++) {
        EmbedJob *ej = (EmbedJob *)jobs[i];
        engine_job_limit_run(jobs[i], ej->step_timeout_s);
        for (int j = 0; j < ej->n; j++, k++) { ids[k] = ej->ids[j]; lens[k] = ej->lens[j]; }
    }
    EmbedGroup g = { jobs, n };
    if (err == TN_OK)
        err = embed_ids_batch(ctx->cfg, ctx->weights, ctx->moe_cfg, ctx->run_state, ids, lens,
                              total, vecs, ctx->tp, group_aborted, &g, &ctx->enc_dev);
    for (int i = 0, k = 0; i < n; i++) {
        EmbedJob *ej = (EmbedJob *)jobs[i];
        ej->stopped = engine_job_should_stop(jobs[i]);
        ej->err = err != TN_OK ? err : ej->stopped ? TN_ERR_INVALID_ARGS : TN_OK;
        if (ej->err == TN_OK)
            memcpy(ej->vecs, vecs + (size_t)k * dim, (size_t)ej->n * (size_t)dim * sizeof(float));
        k += ej->n;
        jobs[i]->stats.finish_reason = ej->err == TN_OK ? GEN_FINISH_STOP : GEN_FINISH_ERROR;
    }
    free(ids); free(lens); free(vecs);
}

void api_embeddings_run(EngineJob *job, ApiContext *ctx) {
    EmbedJob *ej = (EmbedJob *)job;
    engine_job_limit_run(job, ej->step_timeout_s);
    ej->err = embed_ids_batch(ctx->cfg, ctx->weights, ctx->moe_cfg, ctx->run_state,
                              (const int *const *)ej->ids, ej->lens, ej->n, ej->vecs, ctx->tp,
                              job_aborted, job, &ctx->enc_dev);
    /* A pass the poll cut short says why; one that finished keeps its result. */
    if (ej->err != TN_OK) ej->stopped = engine_job_should_stop(job);
    /* The decoder path overwrote the KV the prefix cache describes. */
    prefix_cache_reset(&ctx->prefix_cache);
    job->stats.finish_reason = ej->err == TN_OK ? GEN_FINISH_STOP : GEN_FINISH_ERROR;
}

static void b64(JsonBuf *jb, const unsigned char *p, size_t n) {
    static const char T[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    char q[5] = { 0 };
    for (size_t i = 0; i < n; i += 3) {
        uint32_t v = (uint32_t)p[i] << 16 | (i + 1 < n ? (uint32_t)p[i + 1] << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
        q[0] = T[v >> 18 & 63]; q[1] = T[v >> 12 & 63];
        q[2] = i + 1 < n ? T[v >> 6 & 63] : '=';
        q[3] = i + 2 < n ? T[v & 63] : '=';
        jb_raw(jb, q);
    }
}

char *api_embeddings_reply(const ApiContext *ctx, EmbedJob *ej, int *status) {
    if (ej->err != TN_OK) {
        *status = ej->stopped == ENGINE_STOP_DEADLINE ? 503 : 500;
        JsonBuf eb;
        jb_init(&eb);
        jb_raw(&eb, ej->stopped == ENGINE_STOP_DEADLINE
                    ? "{\"error\":{\"message\":\"the request ran past half of --step-timeout and was "
                      "stopped; send fewer or shorter inputs\",\"type\":\"server_error\"}}"
                    : "{\"error\":{\"message\":\"embedding failed\",\"type\":\"server_error\"}}");
        return jb_finish(&eb);
    }
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"object\":\"list\",\"data\":[");
    float *v = (float *)malloc((size_t)ej->out_dim * sizeof(float));
    for (int i = 0; v && i < ej->n; i++) {
        /* A shortened vector is renormalized (OpenAI's dimensions). */
        memcpy(v, ej->vecs + (size_t)i * ej->dim, (size_t)ej->out_dim * sizeof(float));
        if (ej->out_dim < ej->dim) {
            double ss = 0.0;
            for (int k = 0; k < ej->out_dim; k++) ss += (double)v[k] * v[k];
            const float inv = ss > 0.0 ? (float)(1.0 / sqrt(ss)) : 0.0f;
            for (int k = 0; k < ej->out_dim; k++) v[k] *= inv;
        }
        jb_raw(&jb, i ? ",{\"object\":\"embedding\",\"index\":" : "{\"object\":\"embedding\",\"index\":");
        jb_int(&jb, i);
        jb_raw(&jb, ",\"embedding\":");
        if (ej->base64) {
            jb_raw(&jb, "\"");
            b64(&jb, (const unsigned char *)v, (size_t)ej->out_dim * sizeof(float));   /* little-endian hosts */
            jb_raw(&jb, "\"");
        } else {
            jb_raw(&jb, "[");
            char num[24];
            for (int k = 0; k < ej->out_dim; k++) {
                snprintf(num, sizeof(num), "%s%.8g", k ? "," : "", (double)v[k]);
                jb_raw(&jb, num);
            }
            jb_raw(&jb, "]");
        }
        jb_raw(&jb, "}");
    }
    free(v);
    jb_raw(&jb, "],\"model\":");
    jb_str(&jb, ctx->server_config.model_id ? ctx->server_config.model_id : "local");
    jb_raw(&jb, ",\"usage\":{\"prompt_tokens\":");
    jb_int(&jb, ej->total_tokens);
    jb_raw(&jb, ",\"total_tokens\":");
    jb_int(&jb, ej->total_tokens);
    jb_raw(&jb, "}}");
    char *out = jb_finish(&jb);
    *status = out ? 200 : 500;
    return out;
}
