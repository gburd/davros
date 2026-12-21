/*
 * api/systemone.c — POST /v1/systemone on a laya decision model. See
 * api/systemone.h; the reference is llama.cpp's
 * tools/server/server-decision.cpp (parse_questions, render,
 * fill_task_laya, get_temperature, format_answer) at 7d7f028.
 */
#include "api/systemone.h"
#include "api/api_info.h"
#include "api/job_wire.h"
#include "api/json_value.h"
#include "api/json_write.h"
#include "tokenizer/chat_template.h"
#include "transformer/encoder.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* job.request of a systemone job points here (run_exclusive tells the
 * kinds of exclusive jobs apart by it). */
static const char k_systemone_tag = 'S';

/* llama.cpp server_decision_context::max_option_tokens: the tokens of one
 * option ([MASK] and its text) kept, before the budget shrinks them. */
#define SO_MAX_OPTION_TOKENS 48

enum { SO_CHOICE = 0, SO_SCORE = 1, SO_NOUL = 2 };   /* = the token_types rows */

typedef struct {
    char  *id;
    int    type;
    int    n_opt;
    char **keys;         /* [n_opt] option keys ("false", "true" for noul) */
    char **legend;       /* score: [n_opt] the level descriptions as JSON text */
    int   *ids;          /* the prompt's tokens */
    int    n_ids;
    int   *markers;      /* [n_opt] rows of the [MASK] markers */
    float *scores;       /* [n_opt] filled on the device thread */
} SoQuestion;

struct SystemOneJob {
    EngineJob    job;    /* first: the engine hands back &job */
    int          n;      /* questions in q: n_states x nq, state by state */
    int          nq;     /* questions of one state */
    int          n_states;   /* states of /v1/systemone/batch, 0 for /v1/systemone */
    SoQuestion  *q;
    int          step_timeout_s;   /* the server's, for engine_job_limit_run */
    TernaryError err;
    int          stopped;          /* ENGINE_STOP_* when the run was cut short */
    char         why[256];
};

int api_systemone_supported(const ApiContext *ctx) {
    return ctx && ctx->cfg && ctx->cfg->is_encoder && ctx->weights && ctx->weights->enc &&
           ctx->weights->enc->decision;
}

EngineJob *api_systemone_job(SystemOneJob *sj) { return &sj->job; }

int api_systemone_is_job(const EngineJob *job) { return job && job->request == &k_systemone_tag; }

static void q_free(SoQuestion *q) {
    free(q->id);
    for (int i = 0; q->keys && i < q->n_opt; i++) free(q->keys[i]);
    for (int i = 0; q->legend && i < q->n_opt; i++) free(q->legend[i]);
    free(q->keys);
    free(q->legend);
    free(q->ids);
    free(q->markers);
    free(q->scores);
}

void api_systemone_free(SystemOneJob *sj) {
    if (!sj) return;
    for (int i = 0; sj->q && i < sj->n; i++) q_free(&sj->q[i]);
    free(sj->q);
    free(sj);
}

static void so_free_fn(EngineJob *job) { api_systemone_free((SystemOneJob *)job); }

static char *dup_n(const char *s, size_t n) {
    char *r = (char *)malloc(n + 1);
    if (r) { memcpy(r, s, n); r[n] = '\0'; }
    return r;
}

/* Copy of v with every occurrence of `from` in its strings (keys too)
 * replaced by a space, as compact JSON text: llama.cpp
 * decision_replace_text(inp, text_marker, " "), so the input cannot hold
 * the option marker. */
static void jb_value_unmarked(JsonBuf *jb, const JsonValue *v, const char *from);

static void jb_str_unmarked(JsonBuf *jb, const char *s, size_t n, const char *from) {
    const size_t fl = strlen(from);
    char *t = (char *)malloc(n + 1);
    if (!t) { jb->err = 1; return; }
    size_t o = 0;
    for (size_t i = 0; i < n;) {
        if (fl && i + fl <= n && memcmp(s + i, from, fl) == 0) { t[o++] = ' '; i += fl; }
        else t[o++] = s[i++];
    }
    t[o] = '\0';
    jb_str(jb, t);
    free(t);
}

static void jb_value_unmarked(JsonBuf *jb, const JsonValue *v, const char *from) {
    switch (v->type) {
    case JV_NULL: jb_raw(jb, "null"); break;
    case JV_BOOL: jb_raw(jb, v->b ? "true" : "false"); break;
    case JV_NUM:  jb_raw(jb, v->s); break;
    case JV_STR:  jb_str_unmarked(jb, v->s, v->len, from); break;
    case JV_ARR:
    case JV_OBJ:
        jb_raw(jb, v->type == JV_ARR ? "[" : "{");
        for (int i = 0; i < v->n; i++) {
            if (i) jb_raw(jb, ",");
            if (v->type == JV_OBJ) { jb_str_unmarked(jb, v->keys[i], strlen(v->keys[i]), from); jb_raw(jb, ":"); }
            jb_value_unmarked(jb, &v->v[i], from);
        }
        jb_raw(jb, v->type == JV_ARR ? "]" : "}");
        break;
    }
}

static const char *const k_type_name[3] = { "choice", "score", "noul" };

/* The template's variables for one question (llama.cpp render: id, type,
 * instructions, state, options [{key, description}], images []), as a
 * JSON object with the marker text taken out of every string. */
static char *render_vars(const SoQuestion *q, const JsonValue *instr, const JsonValue *state,
                         const JsonValue *const *descs, const char *marker) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"id\":"); jb_str_unmarked(&jb, q->id, strlen(q->id), marker);
    jb_raw(&jb, ",\"type\":"); jb_str(&jb, k_type_name[q->type]);
    jb_raw(&jb, ",\"instructions\":"); jb_value_unmarked(&jb, instr, marker);
    jb_raw(&jb, ",\"state\":"); jb_value_unmarked(&jb, state, marker);
    jb_raw(&jb, ",\"options\":[");
    for (int i = 0; i < q->n_opt; i++) {
        jb_raw(&jb, i ? ",{\"key\":" : "{\"key\":");
        jb_str_unmarked(&jb, q->keys[i], strlen(q->keys[i]), marker);
        jb_raw(&jb, ",\"description\":");
        if (descs[i]) jb_value_unmarked(&jb, descs[i], marker);
        else jb_raw(&jb, "null");
        jb_raw(&jb, "}");
    }
    jb_raw(&jb, "],\"images\":[]}");
    return jb_finish(&jb);
}

/* llama.cpp fill_task_laya: the prompt is [cls] question [sep] ([marker]
 * option)* [sep] state [sep]; each option is kept to
 * SO_MAX_OPTION_TOKENS + 1 tokens, all of them shrunk evenly when they
 * and 16 more exceed the head's budget, and the question cut to what is
 * left (at least 8). With the file's decision.max_len, the state is then
 * cut to what the sequence has left, as laya build_sequence does: its
 * first tokens kept, or its last ones for a list state (left), and the
 * whole sequence to max_len. Writes the markers' rows. Returns 0, 1 when
 * an option marker falls past max_len, or -1 when the prompt does not
 * have that layout. */
static int laya_cut(SoQuestion *q, const EncDecisionHead *d, int left) {
    int *t = q->ids, n = q->n_ids, m = 0;
    int *mk = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    if (!mk) return -1;
    for (int i = 0; i < n; i++) if (t[i] == d->mask_token_id) mk[m++] = i;
    if (m != q->n_opt || m == 0 || mk[0] < 2 || t[mk[0] - 1] != d->sep_token_id || t[n - 1] != d->sep_token_id) {
        free(mk);
        return -1;
    }
    const int head_end = mk[0] - 1;
    int opts_end = mk[m - 1];
    while (opts_end < n && t[opts_end] != d->sep_token_id) opts_end++;
    if (opts_end + 1 >= n) { free(mk); return -1; }

    /* Step 1: the option lengths under the budget. */
    const size_t budget = (size_t)d->max_head_tokens;
    int *len = (int *)malloc((size_t)m * sizeof(int));
    int *out = (int *)malloc((size_t)n * sizeof(int));
    if (!len || !out) { free(mk); free(len); free(out); return -1; }
    size_t total = 0;
    for (int i = 0; i < m; i++) {
        const int full = (i + 1 < m ? mk[i + 1] : opts_end) - mk[i];
        len[i] = full < SO_MAX_OPTION_TOKENS + 1 ? full : SO_MAX_OPTION_TOKENS + 1;
        total += (size_t)len[i];
    }
    if (total + 16 > budget) {
        size_t cap = (budget - (budget < 16 ? budget : 16)) / (size_t)m;
        if (cap < 4) cap = 4;
        total = 0;
        for (int i = 0; i < m; i++) {
            if ((size_t)len[i] > cap) len[i] = (int)cap;
            total += (size_t)len[i];
        }
    }
    size_t qmax = budget - (budget < total ? budget : total);
    if (qmax < 8) qmax = 8;

    /* Step 2: [cls], the question cut to qmax, [sep], the options, the rest. */
    int o = 0;
    out[o++] = t[0];
    const int qend = (size_t)head_end < 1 + qmax ? head_end : (int)(1 + qmax);
    for (int i = 1; i < qend; i++) out[o++] = t[i];
    out[o++] = d->sep_token_id;
    for (int i = 0; i < m; i++) {
        q->markers[i] = o;
        for (int k = 0; k < len[i]; k++) out[o++] = t[mk[i] + k];
    }
    /* Step 3: [sep], the state within max_len's room, [sep]. */
    out[o++] = t[opts_end];
    int s0 = opts_end + 1, s1 = n - 1;
    const int room = d->max_len > 0 ? d->max_len - o - 1 : s1 - s0;
    if (s1 - s0 > room) {
        const int keep = room > 0 ? room : 0;
        if (left) s0 = s1 - keep;
        else s1 = s0 + keep;
    }
    for (int i = s0; i < s1; i++) out[o++] = t[i];
    out[o++] = t[n - 1];
    const int over = d->max_len > 0 && q->markers[m - 1] >= d->max_len;
    if (d->max_len > 0 && o > d->max_len) o = d->max_len;
    free(mk);
    free(len);
    free(q->ids);
    /* A long question was cut: give back what the full prompt took. */
    int *fit = (int *)realloc(out, (size_t)o * sizeof(int));
    q->ids = fit ? fit : out;
    q->n_ids = o;
    return over;
}

int api_systemone_laya_cut(int **ids, int *n, int n_opt, int *markers,
                           const EncDecisionHead *d, int left) {
    SoQuestion q;
    memset(&q, 0, sizeof(q));
    q.ids = *ids;
    q.n_ids = *n;
    q.n_opt = n_opt;
    q.markers = markers;
    const int rc = laya_cut(&q, d, left);
    *ids = q.ids;
    *n = q.n_ids;
    return rc;
}

/* Renders, tokenizes and cuts question q. Returns NULL or why. */
static const char *so_prompt(const ApiContext *ctx, SoQuestion *q, const JsonValue *instr,
                             const JsonValue *state, const JsonValue *const *descs) {
    const EncDecisionHead *d = ctx->weights->enc->decision;
    const char *marker = ctx->tok->vocab[d->mask_token_id];
    char *vars = render_vars(q, instr, state, descs, marker);
    if (!vars) return "out of memory";
    ChatTemplateInput in;
    memset(&in, 0, sizeof(in));
    in.messages_json = "[]";
    in.extra_json = vars;
    char err[256];
    char *prompt = chat_template_render(d->tmpl, &in, err, sizeof(err));
    free(vars);
    if (!prompt) {
        fprintf(stderr, "[systemone] the template failed: %s\n", err);
        return "the systemone template failed to render";
    }
    /* The whole prompt is tokenized (a token covers at least one byte):
     * laya_cut cuts a long question to the head's budget afterwards, as
     * llama.cpp does, and only a state longer than the context is refused. */
    const size_t pl = strlen(prompt);
    const int cap = (int)(pl + 8);
    q->ids = (int *)malloc((size_t)cap * sizeof(int));
    q->markers = (int *)malloc((size_t)q->n_opt * sizeof(int));
    q->scores = (float *)calloc((size_t)q->n_opt, sizeof(float));
    if (!q->ids || !q->markers || !q->scores) { free(prompt); return "out of memory"; }
    q->n_ids = tokenizer_encode(ctx->tok, prompt, pl, q->ids, cap);
    free(prompt);
    if (q->n_ids <= 0) return "the prompt could not be tokenized";
    const int cut = laya_cut(q, d, state->type == JV_ARR);
    if (cut < 0) return "unexpected layout of the decision prompt";
    if (cut > 0) {
        /* laya's message (agent.py _encode_state), with the file's limit. */
        static TN_THREAD_LOCAL char msg[160];
        snprintf(msg, sizeof(msg), "only some of the %d option markers fit in the model's max_len "
                 "%d; use fewer or shorter options", q->n_opt, d->max_len);
        return msg;
    }
    if (q->n_ids > ctx->cfg->seq_len) return "the prompt is longer than the model's context";
    return NULL;
}

/* "1"-style key for score level i. */
static char *level_key(int i) {
    char b[16];
    snprintf(b, sizeof(b), "%d", i);
    return dup_n(b, strlen(b));
}

/* "questions.<id>: <msg>" into sj->why; returns sj->why. */
static const char *q_err(SystemOneJob *sj, const char *id, const char *msg) {
    snprintf(sj->why, sizeof(sj->why), "questions.%s: %s", id, msg);
    return sj->why;
}

/* The options of q from its criteria (llama.cpp parse_questions, laya:
 * noul is [false, true]). descs[i] points into the request. Returns NULL
 * or why. */
static const char *so_options(SystemOneJob *sj, const char *id, SoQuestion *q, const JsonValue *cr,
                              const JsonValue **descs) {
    int n = 2;
    if (q->type == SO_CHOICE) {
        if (!cr || cr->type != JV_OBJ || cr->n == 0) return q_err(sj, id, "\"criteria\" must be a non-empty object");
        n = cr->n;
    } else if (q->type == SO_SCORE) {
        if (!cr || cr->type != JV_ARR || cr->n < 2 || cr->n > 10)
            return q_err(sj, id, "\"criteria\" must be an array of 2 to 10 levels");
        n = cr->n;
    } else if (cr && cr->type != JV_NULL && cr->type != JV_OBJ) {
        return q_err(sj, id, "\"criteria\" must be an object");
    }
    if (n > SYSTEMONE_MAX_OPTIONS) {
        char m[96];
        snprintf(m, sizeof(m), "too many options (%d), this model supports at most %d", n, SYSTEMONE_MAX_OPTIONS);
        return q_err(sj, id, m);
    }
    q->n_opt = n;
    q->keys = (char **)calloc((size_t)n, sizeof(char *));
    q->legend = q->type == SO_SCORE ? (char **)calloc((size_t)n, sizeof(char *)) : NULL;
    if (!q->keys || (q->type == SO_SCORE && !q->legend)) return "out of memory";
    for (int i = 0; i < n; i++) {
        if (q->type == SO_CHOICE) {
            q->keys[i] = dup_n(cr->keys[i], strlen(cr->keys[i]));
            descs[i] = cr->v[i].type == JV_NULL ? NULL : &cr->v[i];
        } else if (q->type == SO_SCORE) {
            q->keys[i] = level_key(i);
            descs[i] = &cr->v[i];
            q->legend[i] = json_value_dump(&cr->v[i]);
            if (!q->legend[i]) return "out of memory";
        } else {
            const char *k = i == 0 ? "false" : "true";
            q->keys[i] = dup_n(k, strlen(k));
            const JsonValue *dv = cr && cr->type == JV_OBJ ? json_value_get(cr, k) : NULL;
            descs[i] = dv && dv->type != JV_NULL ? dv : NULL;
        }
        if (!q->keys[i]) return "out of memory";
    }
    return NULL;
}

/* 1 when a string anywhere in v (keys too) holds a NUL byte. */
static int has_nul(const JsonValue *v) {
    if (v->type == JV_STR) return strlen(v->s) != v->len;
    for (int i = 0; (v->type == JV_ARR || v->type == JV_OBJ) && i < v->n; i++)
        if (has_nul(&v->v[i])) return 1;
    return 0;
}

/* One question: its type, options, and prompt. Returns NULL or why. */
static const char *so_question(const ApiContext *ctx, SystemOneJob *sj, SoQuestion *q, const char *id,
                               const JsonValue *qv, const JsonValue *state) {
    q->id = dup_n(id, strlen(id));
    if (!q->id) return "out of memory";
    if (qv->type != JV_OBJ) return q_err(sj, id, "must be an object");
    const JsonValue *instr = json_value_get(qv, "instructions");
    if (!instr || instr->type == JV_NULL) return q_err(sj, id, "\"instructions\" must be provided");
    const JsonValue *tv = json_value_get(qv, "type");
    q->type = -1;
    for (int t = 0; tv && tv->type == JV_STR && t < 3; t++) if (strcmp(tv->s, k_type_name[t]) == 0) q->type = t;
    if (q->type < 0) return q_err(sj, id, "\"type\" must be one of: choice, score, noul");
    const JsonValue *descs[SYSTEMONE_MAX_OPTIONS];
    const JsonValue *cr = json_value_get(qv, "criteria");
    const char *bad = so_options(sj, id, q, cr, descs);
    return bad ? bad : so_prompt(ctx, q, instr, state, descs);
}

/* The tokens of the prompts rendered so far, against
 * --encoder-max-tokens. Returns NULL or why (in sj->why). The parse calls
 * it after each prompt, so tokens is a lower bound of the request's total
 * and the rest is never rendered. A batch counts all its states'
 * questions. */
static const char *so_budget(const ApiContext *ctx, SystemOneJob *sj, long long tokens) {
    const int cap = ctx->server_config.encoder_max_tokens;
    if (cap <= 0 || tokens <= cap) return NULL;
    if (sj->n_states)
        snprintf(sj->why, sizeof(sj->why),
                 "\"states\": the states and their questions hold at least %lld tokens, more than "
                 "one request may run (--encoder-max-tokens %d); send fewer states per request",
                 tokens, cap);
    else
        snprintf(sj->why, sizeof(sj->why),
                 "\"questions\": the questions hold at least %lld tokens, more than one request "
                 "may run (--encoder-max-tokens %d); send fewer or shorter questions",
                 tokens, cap);
    return sj->why;
}

/* Code points of v as compact JSON (a string: its own, unquoted), as
 * laya-serve measures a state; -1 out of memory. */
static long long so_chars(const JsonValue *v) {
    char *dump = v->type == JV_STR ? NULL : json_value_dump(v);
    const char *s = v->type == JV_STR ? v->s : dump;
    if (!s) return -1;
    const size_t n = v->type == JV_STR ? v->len : strlen(dump);
    long long chars = 0;
    for (size_t i = 0; i < n; i++) chars += ((unsigned char)s[i] & 0xC0) != 0x80;
    free(dump);
    return chars;
}

/* A batch's size caps, before any prompt is rendered: every state and
 * every question within their characters. Each state renders every
 * question in full (the head's budget cuts it only after tokenizing), so
 * without them one 8 MiB body costs 64 bodies' worth of tokenizing.
 * Returns NULL, or why (in sj->why) with *status 413, or "out of memory". */
static const char *so_batch_caps(SystemOneJob *sj, const JsonValue *states, const JsonValue *qs,
                                 int *status) {
    for (int k = 0; k < qs->n; k++) {
        const long long chars = so_chars(&qs->v[k]);
        if (chars < 0) return "out of memory";
        if (chars > SYSTEMONE_MAX_QUESTION_CHARS) {
            char m[96];
            snprintf(m, sizeof(m), "the question holds %lld characters (as compact JSON), "
                     "more than %d", chars, SYSTEMONE_MAX_QUESTION_CHARS);
            *status = 413;
            return q_err(sj, qs->keys[k], m);
        }
    }
    for (int s = 0; s < states->n; s++) {
        const long long chars = so_chars(&states->v[s]);
        if (chars < 0) return "out of memory";
        if (chars > SYSTEMONE_MAX_STATE_CHARS) {
            snprintf(sj->why, sizeof(sj->why),
                     "states[%d]: the state holds %lld characters, more than %d", s, chars,
                     SYSTEMONE_MAX_STATE_CHARS);
            *status = 413;
            return sj->why;
        }
    }
    return NULL;
}

static const char k_too_many_states[] = "too many states (at most 64)";
static const char k_too_many_questions[] = "too many questions (at most 64)";

/* The states of the request: one ("state") or, for a batch, the array
 * "states". Returns NULL with *n set, or why. */
static const char *so_states(const JsonValue *root, int batch, const JsonValue **one,
                             const JsonValue **arr, int *n) {
    *one = NULL;
    *arr = NULL;
    *n = 1;
    if (!batch) {
        *one = json_value_get(root, "state");
        return !*one || (*one)->type == JV_NULL ? "\"state\" must be provided" : NULL;
    }
    *arr = json_value_get(root, "states");
    if (!*arr || (*arr)->type != JV_ARR || (*arr)->n == 0)
        return "\"states\" must be a non-empty array";
    if ((*arr)->n > SYSTEMONE_MAX_STATES) return k_too_many_states;
    for (int i = 0; i < (*arr)->n; i++)
        if ((*arr)->v[i].type == JV_NULL) return "\"states\" must not hold null";
    *n = (*arr)->n;
    return NULL;
}

/* A batch's error from state s's prompt ("the prompt is longer than the
 * model's context") as "states[<s>]: <msg>". A question's own error
 * (q_err, in sj->why) is the same for every state and stays as it is. */
static const char *so_state_err(SystemOneJob *sj, int s, const char *msg) {
    if (!msg || !sj->n_states || msg == sj->why || strcmp(msg, "out of memory") == 0) return msg;
    snprintf(sj->why, sizeof(sj->why), "states[%d]: %s", s, msg);
    return sj->why;
}

/* Renders every question of every state into sj->q, state s's at
 * q[s * nq ...]. Before each prompt it polls o->stop (503 when it says
 * stop: a shutdown or a client gone), and after each it adds the prompt
 * to the token total, stopping at the first one past
 * --encoder-max-tokens. Returns NULL or why. */
static const char *so_render(const ApiContext *ctx, SystemOneJob *sj, const JsonValue *qs,
                             const JsonValue *state, const JsonValue *states,
                             const SystemOneParseOpts *o, int *status) {
    long long tokens = 0;
    for (int i = 0; i < sj->n; i++) {
        if (o->stop && o->stop(o->stop_arg)) {
            *status = 503;
            return "Server is shutting down";
        }
        const int s = i / sj->nq, k = i % sj->nq;
        const char *bad = so_question(ctx, sj, &sj->q[i], qs->keys[k], &qs->v[k],
                                      states ? &states->v[s] : state);
        if (bad) return so_state_err(sj, s, bad);
        tokens += sj->q[i].n_ids;
        bad = so_budget(ctx, sj, tokens);
        if (bad) return bad;
    }
    return NULL;
}

SystemOneJob *api_systemone_parse(const ApiContext *ctx, const char *body, size_t len,
                                  const SystemOneParseOpts *o, int *status, const char **why) {
    const int batch = o->batch;
    *status = 501;
    if (!api_systemone_supported(ctx)) { *why = "This model is not a decision model"; return NULL; }
    *status = 400;
    char err[96];
    JsonValue *root = json_value_parse(body, len, NULL, err, sizeof(err));
    if (!root || root->type != JV_OBJ) { json_value_free(root); *why = "body must be a JSON object"; return NULL; }
    /* A repeated key (an option, a question id, a field): the last one
     * sent counts, as in llama.cpp's JSON. */
    json_value_keep_last(root);
    SystemOneJob *sj = (SystemOneJob *)calloc(1, sizeof(*sj));
    const char *bad = !sj ? "out of memory" : NULL;
    const JsonValue *state = NULL, *states = NULL;
    int n_states = 1;
    const JsonValue *qs = json_value_get(root, "questions");
    const JsonValue *files[2] = { json_value_get(root, "files"), json_value_get(root, "images") };
    static const char *const files_key[2] = { "\"files\" must be an array", "\"images\" must be an array" };
    if (!bad) bad = so_states(root, batch, &state, &states, &n_states);
    /* shortcut: the rendered prompt is a C string, so a U+0000 in the
     * request is refused; llama.cpp keeps it as a character. */
    if (!bad && (has_nul(state ? state : states) || (qs && has_nul(qs))))
        bad = "strings must not contain U+0000";
    if (!bad && (!qs || qs->type != JV_OBJ || qs->n == 0)) bad = "\"questions\" must be a non-empty object";
    if (!bad && qs->n > SYSTEMONE_MAX_QUESTIONS) bad = k_too_many_questions;
    /* laya-serve answers a batch over its counts 413; the single route
     * keeps llama.cpp's 400. */
    if (batch && (bad == k_too_many_states || bad == k_too_many_questions)) *status = 413;
    for (int i = 0; !bad && i < 2; i++)
        if (files[i] && files[i]->type != JV_NULL && files[i]->type != JV_ARR) bad = files_key[i];
    for (int i = 0; !bad && i < 2; i++)
        if (files[i] && files[i]->type == JV_ARR && files[i]->n > 0) {
            *status = 501;
            bad = "This server does not support image input for decisions";
        }
    if (!bad && batch) bad = so_batch_caps(sj, states, qs, status);
    if (!bad) {
        sj->n_states = batch ? n_states : 0;
        sj->nq = qs->n;
        sj->q = (SoQuestion *)calloc((size_t)n_states * (size_t)qs->n, sizeof(SoQuestion));
        if (!sj->q) bad = "out of memory";
        sj->n = sj->q ? n_states * qs->n : 0;
    }
    if (!bad) bad = so_render(ctx, sj, qs, state, states, o, status);
    json_value_free(root);
    if (bad) {
        if (strcmp(bad, "out of memory") == 0) *status = 500;
        /* why outlives the job: it may be the job's own message. */
        static TN_THREAD_LOCAL char msg[256];
        snprintf(msg, sizeof(msg), "%s", bad);
        *why = msg;
        api_systemone_free(sj);
        return NULL;
    }
    sj->step_timeout_s = ctx->server_config.step_timeout_s;
    for (int i = 0; i < sj->n; i++) sj->job.stats.prompt_tokens += sj->q[i].n_ids;   /* the span */
    sj->job.kind = ENGINE_JOB_ENCODER;   /* shares passes with the jobs queued beside it */
    sj->job.request = (void *)&k_systemone_tag;
    sj->job.free_fn = so_free_fn;
    sj->err = TN_ERR_UNSUPPORTED;
    *status = 200;
    return sj;
}

/* Rows of one encoder batch, at most: llama.cpp evaluates a laya prompt
 * in one ubatch; several questions share one pass up to this many rows. */
#define SO_BATCH_ROWS 4096

/* What the run reads: each question's type, prompt and marker rows. */
void api_systemone_wire_in(const SystemOneJob *sj, JobWire *w) {
    job_wire_int(w, sj->n);
    job_wire_int(w, sj->step_timeout_s);
    for (int i = 0; i < sj->n; i++) {
        const SoQuestion *q = &sj->q[i];
        job_wire_int(w, q->type);
        job_wire_ints(w, q->ids, q->n_ids);
        job_wire_ints(w, q->markers, q->n_opt);
    }
}

EngineJob *api_systemone_from_wire(const ApiContext *ctx, JobWireRd *r) {
    (void)ctx;
    const int n = job_wire_get_int(r);
    if (r->bad || n <= 0 || n > SYSTEMONE_MAX_STATES * SYSTEMONE_MAX_QUESTIONS) return NULL;
    SystemOneJob *sj = (SystemOneJob *)calloc(1, sizeof(*sj));
    if (!sj) return NULL;
    sj->step_timeout_s = job_wire_get_int(r);
    sj->q = (SoQuestion *)calloc((size_t)n, sizeof(SoQuestion));
    int bad = !sj->q;
    if (!bad) sj->n = sj->nq = n;
    for (int i = 0; !bad && i < n; i++) {
        SoQuestion *q = &sj->q[i];
        q->type = job_wire_get_int(r);
        q->ids = job_wire_get_ints(r, INT32_MAX, &q->n_ids);
        q->markers = job_wire_get_ints(r, SYSTEMONE_MAX_OPTIONS, &q->n_opt);
        q->scores = q->n_opt > 0 ? (float *)calloc((size_t)q->n_opt, sizeof(float)) : NULL;
        bad = r->bad || !q->ids || !q->markers || !q->scores;
    }
    if (bad) { api_systemone_free(sj); return NULL; }
    sj->job.request = (void *)&k_systemone_tag;
    sj->job.free_fn = so_free_fn;
    sj->err = TN_ERR_UNSUPPORTED;
    return &sj->job;
}

/* The run's result: its error, why it stopped, and each question's scores. */
void api_systemone_wire_out(const EngineJob *job, JobWire *w) {
    const SystemOneJob *sj = (const SystemOneJob *)(const void *)job;
    job_wire_int(w, (int)sj->err);
    job_wire_int(w, sj->stopped);
    job_wire_int(w, sj->n);
    for (int i = 0; i < sj->n; i++) job_wire_floats(w, sj->q[i].scores, sj->q[i].n_opt);
}

int api_systemone_take_out(EngineJob *job, JobWireRd *r) {
    SystemOneJob *sj = (SystemOneJob *)job;
    sj->err = (TernaryError)job_wire_get_int(r);
    sj->stopped = job_wire_get_int(r);
    if (job_wire_get_int(r) != sj->n) r->bad = 1;
    for (int i = 0; !r->bad && i < sj->n; i++)
        job_wire_get_floats(r, sj->q[i].scores, sj->q[i].n_opt);
    if (r->bad) sj->err = TN_ERR_INVALID_ARGS;
    return r->bad ? -1 : 0;
}

static int so_aborted(void *job) { return engine_job_should_stop((EngineJob *)job) != 0; }

void api_systemone_run(EngineJob *job, ApiContext *ctx) {
    SystemOneJob *sj = (SystemOneJob *)job;
    EncDecideSeq seqs[ENC_MAX_SEQS];
    const EncRun run = { ctx->tp, so_aborted, job, &ctx->enc_dev, NULL };
    engine_job_limit_run(job, sj->step_timeout_s);
    sj->err = TN_OK;
    for (int i = 0; i < sj->n && sj->err == TN_OK;) {
        if (engine_job_should_stop(job)) { sj->err = TN_ERR_INVALID_ARGS; break; }
        /* The questions from i whose rows fit one batch (always one). */
        int k = 0, rows = 0;
        while (i + k < sj->n && k < ENC_MAX_SEQS &&
               (k == 0 || rows + sj->q[i + k].n_ids <= SO_BATCH_ROWS)) {
            const SoQuestion *q = &sj->q[i + k];
            seqs[k] = (EncDecideSeq){ { q->ids, q->n_ids }, q->type, q->markers, q->n_opt, q->scores };
            rows += q->n_ids;
            k++;
        }
        sj->err = encoder_decide(ctx->weights->enc, seqs, k, &run);
        i += k;
    }
    /* A pass the poll cut short says why; one that finished keeps its result. */
    if (sj->err != TN_OK) sj->stopped = engine_job_should_stop(job);
    job->stats.finish_reason = sj->err == TN_OK ? GEN_FINISH_STOP : GEN_FINISH_ERROR;
}

/* Stops a group's passes once every job in it asked to stop. */
typedef struct { EngineJob *const *jobs; int n; } SoGroup;

static int so_group_aborted(void *arg) {
    const SoGroup *g = (const SoGroup *)arg;
    for (int i = 0; i < g->n; i++)
        if (!engine_job_should_stop(g->jobs[i])) return 0;
    return 1;
}

void api_systemone_run_group(EngineJob *const *jobs, int n, ApiContext *ctx) {
    /* Every question of every job in order: passes take questions across jobs. */
    int total = 0;
    for (int i = 0; i < n; i++) total += ((SystemOneJob *)jobs[i])->n;
    SoQuestion **all = (SoQuestion **)malloc((size_t)total * sizeof(SoQuestion *));
    TernaryError err = all ? TN_OK : TN_ERR_OOM;
    for (int i = 0, k = 0; err == TN_OK && i < n; i++) {
        SystemOneJob *sj = (SystemOneJob *)jobs[i];
        engine_job_limit_run(jobs[i], sj->step_timeout_s);
        for (int j = 0; j < sj->n; j++) all[k++] = &sj->q[j];
    }
    SoGroup g = { jobs, n };
    const EncRun run = { ctx->tp, so_group_aborted, &g, &ctx->enc_dev, NULL };
    EncDecideSeq seqs[ENC_MAX_SEQS];
    for (int i = 0; i < total && err == TN_OK;) {
        if (so_group_aborted(&g)) { err = TN_ERR_INVALID_ARGS; break; }
        int k = 0, rows = 0;
        while (i + k < total && k < ENC_MAX_SEQS &&
               (k == 0 || rows + all[i + k]->n_ids <= SO_BATCH_ROWS)) {
            const SoQuestion *q = all[i + k];
            seqs[k] = (EncDecideSeq){ { q->ids, q->n_ids }, q->type, q->markers, q->n_opt,
                                      q->scores };
            rows += q->n_ids;
            k++;
        }
        err = encoder_decide(ctx->weights->enc, seqs, k, &run);
        i += k;
    }
    free(all);
    for (int i = 0; i < n; i++) {
        SystemOneJob *sj = (SystemOneJob *)jobs[i];
        sj->stopped = engine_job_should_stop(jobs[i]);
        sj->err = err != TN_OK ? err : sj->stopped ? TN_ERR_INVALID_ARGS : TN_OK;
        jobs[i]->stats.finish_reason = sj->err == TN_OK ? GEN_FINISH_STOP : GEN_FINISH_ERROR;
    }
}

/* llama.cpp get_temperature: "<type>.<bucket>", then "<type>", then 1. */
static float so_temperature(const EncDecisionHead *d, const SoQuestion *q) {
    const int n = q->n_opt;
    const char *bucket = n <= 2 ? "2" : n <= 5 ? "3_5" : n <= 10 ? "6_10" : "11";
    char name[2][32];
    snprintf(name[0], sizeof(name[0]), "%s.%s", k_type_name[q->type], bucket);
    snprintf(name[1], sizeof(name[1]), "%s", k_type_name[q->type]);
    for (int k = 0; k < 2; k++)
        for (int i = 0; i < d->n_temps; i++)
            if (strcmp(d->temp_name[i], name[k]) == 0) return d->temp[i];
    return 1.0f;
}

/* Probabilities, then the answer object of question q (llama.cpp
 * format_answer; the TypeSafe confidence formulas). */
static void so_answer(JsonBuf *jb, const EncDecisionHead *d, const SoQuestion *q) {
    const int n = q->n_opt;
    double p[SYSTEMONE_MAX_OPTIONS], mx = -INFINITY, sum = 0.0;
    const double temp = so_temperature(d, q);
    for (int i = 0; i < n; i++) if (q->scores[i] > mx) mx = q->scores[i];
    for (int i = 0; i < n; i++) { p[i] = exp(((double)q->scores[i] - mx) / temp); sum += p[i]; }
    int best = 0;
    for (int i = 0; i < n; i++) { p[i] /= sum; if (p[i] > p[best]) best = i; }
    jb_raw(jb, "{\"type\":"); jb_str(jb, k_type_name[q->type]);
    char num[40];
    if (q->type == SO_NOUL) {
        snprintf(num, sizeof(num), ",\"noul\":%.17g}", p[1]);
        jb_raw(jb, num);
        return;
    }
    double conf;
    if (q->type == SO_CHOICE) {
        const double u = 1.0 / n;
        conf = n < 2 ? 1.0 : (p[best] - u) / (1.0 - u);
        jb_raw(jb, ",\"choice\":"); jb_str(jb, q->keys[best]);
    } else {
        double score = 0.0, dist = 0.0, dist_u = 0.0;
        for (int i = 0; i < n; i++) {
            score += i * p[i];
            dist += p[i] * fabs((double)i - best);
            dist_u += fabs((double)i - (n - 1) / 2.0) / n;
        }
        conf = 1.0 - dist / dist_u;
        snprintf(num, sizeof(num), ",\"score\":%.17g", score);
        jb_raw(jb, num);
        jb_raw(jb, ",\"legend\":{");
        for (int i = 0; i < n; i++) {
            if (i) jb_raw(jb, ",");
            jb_key(jb, q->keys[i]);
            jb_raw(jb, q->legend[i]);
        }
        jb_raw(jb, "}");
    }
    jb_raw(jb, ",\"probabilities\":{");
    for (int i = 0; i < n; i++) {
        if (i) jb_raw(jb, ",");
        jb_key(jb, q->keys[i]);
        snprintf(num, sizeof(num), "%.17g", p[i]);
        jb_raw(jb, num);
    }
    snprintf(num, sizeof(num), "},\"confidence\":%.17g}", conf > 0.0 ? conf : 0.0);
    jb_raw(jb, num);
}

/* One state's {model, answers, usage} object from its nq questions q.
 * Returns the tokens they ran. */
static long long so_result(JsonBuf *jb, const ApiContext *ctx, const SoQuestion *q, int nq) {
    const EncDecisionHead *d = ctx->weights->enc->decision;
    jb_raw(jb, "{\"model\":"); jb_str(jb, api_model_id(ctx));
    jb_raw(jb, ",\"answers\":{");
    long long tokens = 0;
    for (int i = 0; i < nq; i++) {
        if (i) jb_raw(jb, ",");
        jb_key(jb, q[i].id);
        so_answer(jb, d, &q[i]);
        tokens += q[i].n_ids;
    }
    jb_raw(jb, "},\"usage\":{\"input_tokens\":");
    jb_int(jb, tokens);
    jb_raw(jb, ",\"output_tokens\":0}}");
    return tokens;
}

char *api_systemone_reply(const ApiContext *ctx, SystemOneJob *sj, int *status) {
    if (sj->err != TN_OK) {
        *status = sj->stopped == ENGINE_STOP_DEADLINE ? 503 : 500;
        JsonBuf eb;
        jb_init(&eb);
        jb_raw(&eb, sj->stopped == ENGINE_STOP_DEADLINE
                    ? "{\"error\":{\"message\":\"the request ran past half of --step-timeout and was "
                      "stopped; send fewer or shorter questions\",\"type\":\"server_error\"}}"
                    : "{\"error\":{\"message\":\"the model could not evaluate the decision\","
                      "\"type\":\"server_error\"}}");
        return jb_finish(&eb);
    }
    JsonBuf jb;
    jb_init(&jb);
    if (!sj->n_states) {
        so_result(&jb, ctx, sj->q, sj->nq);
    } else {
        /* laya-serve's /v1/systemone/batch: one result per state, in order. */
        long long total = 0;
        jb_raw(&jb, "{\"results\":[");
        for (int s = 0; s < sj->n_states; s++) {
            if (s) jb_raw(&jb, ",");
            total += so_result(&jb, ctx, sj->q + (size_t)s * sj->nq, sj->nq);
        }
        jb_raw(&jb, "],\"total_usage\":{\"input_tokens\":");
        jb_int(&jb, total);
        jb_raw(&jb, ",\"output_tokens\":0}}");
    }
    char *out = jb_finish(&jb);
    *status = out ? 200 : 500;
    return out;
}
