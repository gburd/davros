/*
 * eval/logprob_vectors.c — see eval/logprob_vectors.h.
 */
#include "eval/logprob_vectors.h"
#include "api/json_value.h"
#include "core/log.h"
#include "core/text_file.h"
#include "distributed/dist_plan.h"
#include "kv_cache/sliding_window.h"
#include "sampling/logprob.h"
#include "speculative/spec_scratch.h"
#include "transformer/forward.h"
#include "transformer/nemotron_h.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EVAL_FIXTURE_MAX_BYTES ((size_t)16 << 20)
#define EVAL_FORMAT "davros-logprob-vectors/1"
/* Rows per batched pass of the prefill path: a pass keeps every row's
 * logits (32 x 256k vocabulary = 32 MB), as echo with logprobs does. */
#define EVAL_PREFILL_ROWS 32

/* ── Fixture loading ──────────────────────────────────────────────────── */

/* Days from 1970-01-01 to y-m-d in the proleptic Gregorian calendar (Howard
 * Hinnant's days_from_civil), so no timegm() is needed: it is not in C99
 * and Windows spells it _mkgmtime. */
static long long days_from_civil(int y, int m, int d) {
    y -= m <= 2;
    const int era = y / 400;            /* y >= 1969 here, so no negative era */
    const int yoe = y - era * 400;
    const int doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const int doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return (long long)era * 146097 + doe - 719468;
}

/* The n decimal digits at s, or -1 when one is not a digit. */
static int digits_of(const char *s, int n) {
    int v = 0;
    for (int i = 0; i < n; i++) {
        if (s[i] < '0' || s[i] > '9') return -1;
        v = v * 10 + (s[i] - '0');
    }
    return v;
}

int eval_parse_day(const char *s, long long *out) {
    if (!s || !out || strlen(s) != 10 || s[4] != '-' || s[7] != '-') return -1;
    const int y = digits_of(s, 4), m = digits_of(s + 5, 2), d = digits_of(s + 8, 2);
    static const int mdays[12] = { 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31 };
    const int leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    if (y < 1970 || m < 1 || m > 12 || d < 1 || d > mdays[m - 1] || (m == 2 && d == 29 && !leap))
        return -1;
    const long long t = days_from_civil(y, m, d) * 86400LL;
    if (t <= 0) return -1;              /* 0 means "not recorded" */
    *out = t;
    return 0;
}

static int num_of(const JsonValue *v, double *out) {
    if (!v || v->type != JV_NUM) return -1;
    *out = atof(v->s);
    return 0;
}

static int int_of(const JsonValue *v, int *out) {
    double d;
    if (num_of(v, &d) != 0 || d != floor(d) || d < -2147483648.0 || d > 2147483647.0) return -1;
    *out = (int)d;
    return 0;
}

/* A SHA-256 digest in lower-case hex, as sha256sum writes it. */
static int is_sha_hex(const JsonValue *v) {
    if (v->type != JV_STR || strlen(v->s) != 64) return 0;
    for (int i = 0; i < 64; i++)
        if (!strchr("0123456789abcdef", v->s[i])) return 0;
    return 1;
}

static char *str_dup_of(const JsonValue *v) {
    return v && v->type == JV_STR ? strdup(v->s) : NULL;
}

/* The case's messages ([{role, content}, ...]) into c. */
static int load_messages(const JsonValue *msgs, EvalCase *c) {
    if (msgs->type != JV_ARR || msgs->n < 1) return -1;
    c->roles = (char **)calloc((size_t)msgs->n, sizeof(char *));
    c->contents = (char **)calloc((size_t)msgs->n, sizeof(char *));
    if (!c->roles || !c->contents) return -1;
    c->n_messages = msgs->n;
    for (int i = 0; i < msgs->n; i++) {
        c->roles[i] = str_dup_of(json_value_get(&msgs->v[i], "role"));
        c->contents[i] = str_dup_of(json_value_get(&msgs->v[i], "content"));
        if (!c->roles[i] || !c->contents[i]) return -1;
    }
    return 0;
}

/* One stored row, [pos, id0, lp0, id1, lp1, ...] with at most top_k pairs. */
static int load_row(const JsonValue *r, int top_k, int vocab, int n_tokens, int *pos,
                    EvalTop *top) {
    if (r->type != JV_ARR || r->n < 3 || (r->n - 1) % 2 != 0 || (r->n - 1) / 2 > top_k) return -1;
    if (int_of(&r->v[0], pos) != 0 || *pos < 0 || *pos >= n_tokens) return -1;
    for (int j = 0; j < top_k; j++) { top[j].id = -1; top[j].lp = 0.0f; }
    for (int j = 0; j < (r->n - 1) / 2; j++) {
        double lp;
        if (int_of(&r->v[1 + 2 * j], &top[j].id) != 0 || top[j].id < 0 || top[j].id >= vocab)
            return -1;
        if (num_of(&r->v[2 + 2 * j], &lp) != 0 || !(lp <= 0.0)) return -1;
        top[j].lp = (float)lp;
    }
    return 0;
}

static int load_case(const JsonValue *jc, const EvalVectors *ev, EvalCase *c, char *err,
                     size_t es) {
    c->name = str_dup_of(json_value_get(jc, "name"));
    const JsonValue *text = json_value_get(jc, "text"), *msgs = json_value_get(jc, "messages");
    const JsonValue *toks = json_value_get(jc, "tokens"), *rows = json_value_get(jc, "rows");
    if (!c->name) { snprintf(err, es, "a case has no name"); return -1; }
    if ((text != NULL) == (msgs != NULL)) {
        snprintf(err, es, "case %s: exactly one of text and messages", c->name);
        return -1;
    }
    if (text && !(c->text = str_dup_of(text))) {
        snprintf(err, es, "case %s: text", c->name);
        return -1;
    }
    if (msgs && load_messages(msgs, c) != 0) {
        snprintf(err, es, "case %s: messages", c->name);
        return -1;
    }
    if (!toks || toks->type != JV_ARR || toks->n < 2 ||
        int_of(json_value_get(jc, "prompt_tokens"), &c->n_prompt) != 0 ||
        c->n_prompt < 1 || c->n_prompt > toks->n) {
        snprintf(err, es, "case %s: tokens and prompt_tokens", c->name);
        return -1;
    }
    const JsonValue *cm = json_value_get(jc, "mean_kl");
    if (cm && (num_of(cm, &c->lim_mean_kl) != 0 || !(c->lim_mean_kl > 0.0))) {
        snprintf(err, es, "case %s: mean_kl must be a positive number", c->name);
        return -1;
    }
    const JsonValue *rb = json_value_get(jc, "reference_bos");
    if (rb && (int_of(rb, &c->reference_bos) != 0 || c->reference_bos < 0 || c->reference_bos > 1 ||
               (c->reference_bos && (!msgs || c->n_prompt < 2)))) {
        snprintf(err, es, "case %s: reference_bos is 1 only on a chat case", c->name);
        return -1;
    }
    c->n_tokens = toks->n;
    c->tokens = (int *)malloc((size_t)toks->n * sizeof(int));
    if (!c->tokens) return -1;
    for (int i = 0; i < toks->n; i++)
        if (int_of(&toks->v[i], &c->tokens[i]) != 0 || c->tokens[i] < 0 ||
            c->tokens[i] >= ev->vocab) {
            snprintf(err, es, "case %s: token %d is not an id below the vocabulary", c->name, i);
            return -1;
        }
    if (!rows || rows->type != JV_ARR || rows->n < 1) {
        snprintf(err, es, "case %s: rows", c->name);
        return -1;
    }
    c->n_rows = rows->n;
    c->row_pos = (int *)malloc((size_t)rows->n * sizeof(int));
    c->top = (EvalTop *)malloc((size_t)rows->n * (size_t)ev->top_k * sizeof(EvalTop));
    if (!c->row_pos || !c->top) return -1;
    for (int r = 0; r < rows->n; r++) {
        if (load_row(&rows->v[r], ev->top_k, ev->vocab, c->n_tokens, &c->row_pos[r],
                     c->top + (size_t)r * ev->top_k) != 0 ||
            (r > 0 && c->row_pos[r] <= c->row_pos[r - 1])) {
            snprintf(err, es, "case %s: row %d is malformed or out of order", c->name, r);
            return -1;
        }
    }
    return 0;
}

static int load_header(const JsonValue *root, EvalVectors *ev, char *err, size_t es) {
    const JsonValue *lim = json_value_get(root, "limits");
    if (!json_value_is_str(json_value_get(root, "format"), EVAL_FORMAT)) {
        snprintf(err, es, "not a %s file", EVAL_FORMAT);
        return -1;
    }
    ev->family = str_dup_of(json_value_get(root, "family"));
    ev->model = str_dup_of(json_value_get(root, "model"));
    ev->reference = str_dup_of(json_value_get(root, "reference"));
    if (!ev->family || !ev->model || !ev->reference ||
        int_of(json_value_get(root, "vocab"), &ev->vocab) != 0 || ev->vocab < 2 ||
        int_of(json_value_get(root, "top_k"), &ev->top_k) != 0 || ev->top_k < 1 ||
        ev->top_k > LOGPROB_TOP_MAX || !lim ||
        num_of(json_value_get(lim, "mean_kl"), &ev->lim_mean_kl) != 0 ||
        num_of(json_value_get(lim, "max_kl"), &ev->lim_max_kl) != 0 ||
        num_of(json_value_get(lim, "top1"), &ev->lim_top1) != 0) {
        snprintf(err, es, "family, model, reference, vocab, top_k (1..%d) and limits "
                 "{mean_kl, max_kl, top1} are required", LOGPROB_TOP_MAX);
        return -1;
    }
    const JsonValue *ctx = json_value_get(root, "ctx");
    if (ctx && (int_of(ctx, &ev->ctx) != 0 || ev->ctx < 1)) {
        snprintf(err, es, "ctx must be a positive integer");
        return -1;
    }
    const JsonValue *sha = json_value_get(root, "model_sha256_16MiB");
    if (sha && !is_sha_hex(sha)) {
        snprintf(err, es, "model_sha256_16MiB must be 64 lower-case hex digits");
        return -1;
    }
    if (sha) memcpy(ev->model_sha, sha->s, 65);
    const JsonValue *out = json_value_get(lim, "outliers");
    if (out && (int_of(out, &ev->lim_outliers) != 0 || ev->lim_outliers < 0 ||
                ev->lim_outliers > EVAL_MAX_OUTLIERS)) {
        snprintf(err, es, "limits.outliers must be an integer 0..%d", EVAL_MAX_OUTLIERS);
        return -1;
    }
    const JsonValue *now = json_value_get(root, "now");
    if (now && (now->type != JV_STR || eval_parse_day(now->s, &ev->now) != 0)) {
        snprintf(err, es, "now must be a date YYYY-MM-DD");
        return -1;
    }
    return 0;
}

int eval_vectors_load(const char *path, EvalVectors *ev, char *err, size_t err_size) {
    memset(ev, 0, sizeof(*ev));
    size_t len = 0;
    char *buf = tn_read_text_file(path, EVAL_FIXTURE_MAX_BYTES, &len);
    if (!buf) { snprintf(err, err_size, "cannot read %s (must be 1 B..16 MiB)", path); return -1; }
    char perr[128];
    JsonValue *root = json_value_parse(buf, len, NULL, perr, sizeof(perr));
    free(buf);
    if (!root) { snprintf(err, err_size, "%s: not JSON (%s)", path, perr); return -1; }
    int rc = load_header(root, ev, err, err_size);
    const JsonValue *cases = json_value_get(root, "cases");
    if (rc == 0 && (!cases || cases->type != JV_ARR || cases->n < 1)) {
        snprintf(err, err_size, "no cases");
        rc = -1;
    }
    if (rc == 0) {
        ev->cases = (EvalCase *)calloc((size_t)cases->n, sizeof(EvalCase));
        rc = ev->cases ? 0 : -1;
        if (rc != 0) snprintf(err, err_size, "out of memory");
    }
    for (int i = 0; rc == 0 && i < cases->n; i++) {
        ev->n_cases = i + 1;
        rc = load_case(&cases->v[i], ev, &ev->cases[i], err, err_size);
    }
    json_value_free(root);
    if (rc != 0) eval_vectors_free(ev);
    return rc;
}

void eval_vectors_free(EvalVectors *ev) {
    for (int i = 0; ev->cases && i < ev->n_cases; i++) {
        EvalCase *c = &ev->cases[i];
        for (int m = 0; m < c->n_messages; m++) {
            if (c->roles) free(c->roles[m]);
            if (c->contents) free(c->contents[m]);
        }
        free(c->roles);
        free(c->contents);
        free(c->name);
        free(c->text);
        free(c->tokens);
        free(c->row_pos);
        free(c->top);
    }
    free(ev->cases);
    free(ev->family);
    free(ev->model);
    free(ev->reference);
    memset(ev, 0, sizeof(*ev));
}

/* ── Scoring ──────────────────────────────────────────────────────────── */

/* p log(p / q), with the convention 0 log 0 = 0; q is floored so a token
 * the reference gives mass and davros none costs a large finite amount. */
static double kl_term(double p, double q) {
    if (p <= 0.0) return 0.0;
    if (q < 1e-30) q = 1e-30;
    return p * (log(p) - log(q));
}

int eval_row_score(const float *logits, int vocab, const EvalTop *ref, int k, EvalRowScore *out) {
    if (!logits || !ref || !out || vocab < 1 || k < 1 || ref[0].id < 0) return -1;
    double lse = logprob_logsumexp(logits, vocab);
    if (!isfinite(lse)) return -1;
    int top1 = 0;
    (void)logprob_top_k(logits, vocab, 1, &top1);
    double p_sum = 0.0, q_sum = 0.0, kl = 0.0;
    double gap = INFINITY;
    for (int j = 0; j < k && ref[j].id >= 0; j++) {
        if (ref[j].id >= vocab || !isfinite(ref[j].lp)) return -1;
        double p = exp((double)ref[j].lp), q = exp((double)logits[ref[j].id] - lse);
        p_sum += p;
        q_sum += q;
        kl += kl_term(p, q);
        if (ref[j].id == top1) gap = (double)ref[0].lp - (double)ref[j].lp;
    }
    /* The rest of the vocabulary as one outcome; rounding in the stored
     * log-probabilities can push the reference's sum a hair over 1. */
    double p_rest = 1.0 - p_sum, q_rest = 1.0 - q_sum;
    if (p_rest < 0.0) p_rest = 0.0;
    if (q_rest < 0.0) q_rest = 0.0;
    kl += kl_term(p_rest, q_rest);
    out->kl = kl > 0.0 ? kl : 0.0;
    out->top1 = top1;
    out->gap = top1 == ref[0].id ? 0.0 : gap;
    return 0;
}

/* Keeps st->top_kl the largest KLs seen, largest first. */
static void top_kl_insert(EvalStats *st, double kl) {
    const int cap = EVAL_MAX_OUTLIERS + 1;
    if (st->n_top == cap && kl <= st->top_kl[cap - 1]) return;
    int i = st->n_top < cap ? st->n_top++ : cap - 1;
    for (; i > 0 && st->top_kl[i - 1] < kl; i--) st->top_kl[i] = st->top_kl[i - 1];
    st->top_kl[i] = kl;
}

void eval_stats_add(EvalStats *st, const EvalRowScore *r, int pos) {
    st->rows++;
    st->sum_kl += r->kl;
    top_kl_insert(st, r->kl);
    if (r->kl > st->max_kl || st->rows == 1) { st->max_kl = r->kl; st->max_kl_pos = pos; }
    if (r->gap == 0.0) { st->agree++; return; }
    if (st->n_diff < EVAL_MAX_DIFFS) {
        st->diff_pos[st->n_diff] = pos;
        st->diff_gap[st->n_diff] = r->gap;
    }
    st->n_diff++;
}

void eval_stats_merge(EvalStats *into, const EvalStats *from) {
    if (from->rows == 0) return;
    if (into->rows == 0 || from->max_kl > into->max_kl) {
        into->max_kl = from->max_kl;
        into->max_kl_pos = from->max_kl_pos;
    }
    into->rows += from->rows;
    into->agree += from->agree;
    into->sum_kl += from->sum_kl;
    into->n_diff += from->n_diff;
    for (int i = 0; i < from->n_top; i++) top_kl_insert(into, from->top_kl[i]);
}

void eval_stats_trimmed(const EvalStats *st, int k, double *mean, double *max) {
    if (k > st->n_top) k = st->n_top;
    double sum = st->sum_kl;
    for (int i = 0; i < k; i++) sum -= st->top_kl[i];
    const int left = st->rows - k;
    *mean = left > 0 ? (sum > 0.0 ? sum : 0.0) / left : 0.0;
    *max = left > 0 && k < st->n_top ? st->top_kl[k] : 0.0;
}

int eval_stats_pass(const EvalStats *st, const EvalVectors *ev, int whole) {
    if (st->rows == 0) return 0;
    double mean, max;
    eval_stats_trimmed(st, ev->lim_outliers, &mean, &max);
    if (max > ev->lim_max_kl) return 0;
    return !whole || (mean <= ev->lim_mean_kl && (double)st->agree / st->rows >= ev->lim_top1);
}

int eval_case_pass(const EvalStats *st, const EvalVectors *ev, const EvalCase *c) {
    if (!eval_stats_pass(st, ev, 0)) return 0;
    double mean, max;
    eval_stats_trimmed(st, ev->lim_outliers, &mean, &max);
    return c->lim_mean_kl <= 0.0 || mean <= c->lim_mean_kl;
}

/* ── Running a case ───────────────────────────────────────────────────── */

static int aborted(const atomic_int *abort) {
    return abort && atomic_load(abort) != 0;
}

/* Scores the logits of position pos when it is the case's next stored row
 * (*next indexes row_pos). Returns 0, or -1 on a score failure. */
static int score_if_row(const EvalCase *c, int top_k, const float *logits, int vocab, int pos,
                        int *next, EvalStats *st) {
    if (*next >= c->n_rows || c->row_pos[*next] != pos) return 0;
    EvalRowScore r;
    const EvalTop *ref = c->top + (size_t)*next * top_k;
    if (eval_row_score(logits, vocab, ref, top_k, &r) != 0) return -1;
    DLOG_DEBUG("[eval] {} pos {}: KL {:.5} top-1 {} (reference {})", c->name, pos, r.kl, r.top1,
               ref[0].id);
    eval_stats_add(st, &r, pos);
    (*next)++;
    return 0;
}

/* The decode path: one token a forward, as a generation's steps run. */
static TernaryError run_decode(const EvalCase *c, int top_k, const Config *cfg,
                               const TransformerWeights *w, RunState *s, const MoEConfig *mc,
                               ThreadPool *tp, const atomic_int *abort, EvalStats *st) {
    const int last = c->row_pos[c->n_rows - 1];
    int next = 0;
    for (int p = 0; p <= last && !aborted(abort); p++) {
        const float *logits = transformer_forward(c->tokens[p], p, cfg, w, s, mc, tp);
        if (!logits) return TN_ERR_INVALID_ARGS;
        if (dist_plan_failed()) return TN_ERR_SOCKET_CREATE;
        if (score_if_row(c, top_k, logits, cfg->vocab_size, p, &next, st) != 0)
            return TN_ERR_INVALID_ARGS;
    }
    return TN_OK;
}

/* One pass of the prefill path over positions [p0, p0 + m): every row's
 * logits into `logits` ([m][vocab]). */
static TernaryError prefill_pass(const int *tok, int p0, int m, const Config *cfg,
                                 const TransformerWeights *w, RunState *s, const MoEConfig *mc,
                                 ThreadPool *tp, SpecBatchScratch *sb, float *logits) {
    if (w->nemo) return transformer_forward_nemotron_rows_ex(tok, p0, m, 1, cfg, w, s, tp, logits);
    int pos[EVAL_PREFILL_ROWS];
    RunState *st[EVAL_PREFILL_ROWS];
    for (int k = 0; k < m; k++) { pos[k] = p0 + k; st[k] = s; }
    return transformer_forward_multi_ex(tok, pos, st, m, NULL, cfg, w, sb, mc, tp, logits);
}

/* The prefill path: the case's rows in batched passes, as a prompt's
 * prefill runs (the Nemotron-H stack through its own rows path). */
static TernaryError run_prefill(const EvalCase *c, int top_k, const Config *cfg,
                                const TransformerWeights *w, RunState *s, const MoEConfig *mc,
                                ThreadPool *tp, const atomic_int *abort, EvalStats *st) {
    int R = EVAL_PREFILL_ROWS;
    if (w->nemo) {
        if (!s->nemo) return TN_ERR_UNSUPPORTED;
        if (s->nemo->max_rows < R) R = s->nemo->max_rows;
    } else if (!transformer_forward_multi_supported(w, mc)) {
        return TN_ERR_UNSUPPORTED;
    }
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    float *logits = (float *)malloc((size_t)R * (size_t)cfg->vocab_size * sizeof(float));
    TernaryError e = logits ? TN_OK : TN_ERR_OOM;
    if (e == TN_OK && !w->nemo) e = spec_batch_scratch_alloc(&sb, cfg, R);
    const int n = c->row_pos[c->n_rows - 1] + 1;
    int next = 0;
    for (int p0 = 0; e == TN_OK && p0 < n && !aborted(abort); p0 += R) {
        const int m = n - p0 < R ? n - p0 : R;
        e = prefill_pass(c->tokens + p0, p0, m, cfg, w, s, mc, tp, &sb, logits);
        for (int k = 0; e == TN_OK && k < m; k++)
            if (score_if_row(c, top_k, logits + (size_t)k * cfg->vocab_size, cfg->vocab_size,
                             p0 + k, &next, st) != 0)
                e = TN_ERR_INVALID_ARGS;
    }
    spec_batch_scratch_free(&sb);
    free(logits);
    return e;
}

TernaryError eval_vectors_run_case(const EvalCase *c, int top_k, EvalPath path, const Config *cfg,
                                   const TransformerWeights *w, RunState *s, const MoEConfig *mc,
                                   ThreadPool *tp, const atomic_int *abort, EvalStats *st) {
    if (!c || !cfg || !w || !s || !st || c->n_rows < 1) return TN_ERR_INVALID_ARGS;
    if (c->row_pos[c->n_rows - 1] >= s->max_seq_len) return TN_ERR_INVALID_ARGS;
    memset(st, 0, sizeof(*st));
    /* A fresh sequence from position 0 (recurrent layers reset there). */
    s->current_pos = 0;
    sw_init(&s->sw, s->max_seq_len, 0);
    run_state_kv_reserve(s, cfg, c->row_pos[c->n_rows - 1] + 1);
    if (path == EVAL_PATH_DECODE) return run_decode(c, top_k, cfg, w, s, mc, tp, abort, st);
    return run_prefill(c, top_k, cfg, w, s, mc, tp, abort, st);
}
