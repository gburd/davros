/*
 * cli/eval_cmd.c — see cli/eval_cmd.h.
 */
#include "cli/eval_cmd.h"
#include "api/chat_compile.h"
#include "core/sha256.h"
#include "eval/logprob_vectors.h"
#include "transformer/gen_session.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* One line of output, through the job to the mode's proc. */
static void emitf(EngineJob *job, const char *fmt, ...) {
    char line[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    (void)cli_job_emit(line, job);
}

/* The case's messages in the server's built-in format, for a model without a
 * chat template: the format --chat-format names, else the one the vocabulary
 * picks, and the message text neutralised as the server does. NULL on OOM or
 * a conversation the server would refuse (more messages or a longer prompt
 * than it takes). The caller frees the result. */
static char *compile_builtin(const EvalVectorsRun *r, const EvalCase *c) {
    if (c->n_messages > CHAT_MAX_MESSAGES) return NULL;
    ChatRequest req;
    chat_request_init(&req);
    int ok = 1;
    for (int i = 0; ok && i < c->n_messages; i++) {
        snprintf(req.messages[i].role, sizeof(req.messages[i].role), "%s", c->roles[i]);
        req.messages[i].content = tokenizer_neutralize_control(r->t, c->contents[i]);
        req.num_messages = i + 1;
        ok = req.messages[i].content != NULL;
    }
    const ChatTemplateType fmt = r->args->chat_format >= 0
                               ? (ChatTemplateType)r->args->chat_format
                               : chat_template_detect_vocab(r->t);
    enum { CAP = 65536 };   /* the server's HTTP_MAX_PROMPT_BYTES */
    char *out = ok ? (char *)malloc(CAP) : NULL;
    if (out && chat_compile_prompt(&req, fmt, out, CAP) != TN_OK) {
        free(out);
        out = NULL;
    }
    chat_request_free(&req);
    return out;
}

/* The case's prompt as davros renders and tokenizes it for its server:
 * a text case as /v1/completions feeds a string prompt (BOS by the GGUF's
 * add_bos_token, no template), a chat case through the model's chat
 * template as /v1/chat/completions does, or, for a model without one, in the
 * server's built-in format (--chat-format, else chosen by the vocabulary).
 * strftime_now() in the template reads `now` (0: today).
 * Returns 1 when the ids equal the reference's prompt ids, 0 when they
 * differ (*at = first differing index, *n_out = davros's count), -1 when
 * nothing could be rendered. */
static int tokens_match(const EvalVectorsRun *r, const EvalCase *c, long long now, int *at,
                        int *mine, int *n_out) {
    GenerationParams gp;
    gen_params_default(&gp);
    gp.max_tokens = 1;
    gp.template_now = now;
    const char *prompt = c->text;
    char *compiled = NULL;
    if (c->text) {
        gp.raw_prompt = true;
    } else if (!r->t->chat_template) {
        compiled = compile_builtin(r, c);
        if (!compiled) return -1;
        prompt = compiled;
    } else {
        gp.roles = (const char *const *)c->roles;
        gp.contents = (const char *const *)c->contents;
        gp.n_messages = c->n_messages;
        prompt = c->contents[c->n_messages - 1];
    }
    GenSession g;
    int rc = -1;
    if (gen_session_prepare(&g, r->cfg, r->w, r->mc, r->t, r->tp, prompt, &gp, NULL, NULL) == 0) {
        const int skip = c->reference_bos;   /* the reference's extra BOS */
        const int *ref = c->tokens + skip, n_ref = c->n_prompt - skip;
        int n = g.n_prompt, k = 0;
        while (k < n && k < n_ref && g.prompt_tokens[k] == ref[k]) k++;
        rc = k == n && n == n_ref;
        *at = k + skip;
        *mine = k < n ? g.prompt_tokens[k] : -1;
        *n_out = n;
    }
    gen_session_end(&g);
    free(compiled);
    return rc;
}

/* A warning when the model file is not the one the reference ran: another
 * quant or conversion of the same model has the same vocabulary and passes
 * the vocabulary check, but its vectors are not the fixture's. */
static void check_model_sha(EngineJob *job, const EvalVectorsRun *r, const EvalVectors *ev) {
    char hex[65];
    if (!ev->model_sha[0]) return;
    if (sha256_file_head_hex(r->args->model_path, EVAL_MODEL_SHA_BYTES, hex) != 0) {
        emitf(job, "warning: cannot read %s to compare it with the fixture's model\n",
              r->args->model_path);
    } else if (strcmp(hex, ev->model_sha) != 0) {
        emitf(job, "warning: this model file is not the fixture's %s (SHA-256 of the first 16 MiB "
              "%.16s, the fixture's %.16s): the vectors may not apply to it\n", ev->model, hex,
              ev->model_sha);
    }
}

/* The day the chat cases render: the fixture's "now", or today with a
 * warning when the model's chat template reads the clock and the fixture
 * did not record the reference's day (a prompt that names another day
 * then fails the token check). */
static void check_now(EngineJob *job, const EvalVectorsRun *r, const EvalVectors *ev) {
    const char *tmpl = r->t->chat_template;
    if (ev->now > 0) {
        char day[16];
        const time_t t = (time_t)ev->now;
        struct tm tmv;
#ifdef _MSC_VER
        gmtime_s(&tmv, &t);
#else
        gmtime_r(&t, &tmv);
#endif
        strftime(day, sizeof(day), "%Y-%m-%d", &tmv);
        emitf(job, "chat template date: %s (the fixture's now)\n", day);
    } else if (tmpl && strstr(tmpl, "strftime_now")) {
        emitf(job, "warning: the chat template calls strftime_now and the fixture records no "
              "\"now\": the chat cases render today's date, which may not be the reference's\n");
    }
}

/* "mean max agree/rows" of one path, or a dash when it did not run. */
static void stats_cell(char *out, size_t cap, const EvalStats *st, int ran) {
    if (!ran || st->rows == 0) { snprintf(out, cap, "%-27s", "-"); return; }
    snprintf(out, cap, "%.5f %.5f %3d/%-3d", st->sum_kl / st->rows, st->max_kl, st->agree,
             st->rows);
}

static void emit_row(EngineJob *job, const char *name, const char *tok, const EvalStats *dec,
                     const EvalStats *pre, int pre_ran, int pass) {
    char a[64], b[64];
    stats_cell(a, sizeof(a), dec, 1);
    stats_cell(b, sizeof(b), pre, pre_ran);
    emitf(job, "%-12s %-8s %s   %s %s\n", name, tok, a, b, pass ? "" : " OUT OF LIMITS");
}

/* The first disagreements of a case's decode path, one line. */
static void emit_diffs(EngineJob *job, const char *name, const EvalStats *st) {
    if (st->n_diff == 0) return;
    char line[256];
    size_t at = (size_t)snprintf(line, sizeof(line), "  %s: top-1 differs at", name);
    for (int i = 0; i < st->n_diff && i < EVAL_MAX_DIFFS && at < sizeof(line); i++)
        at += (size_t)snprintf(line + at, sizeof(line) - at, "%s pos %d (reference margin %.3f)",
                               i ? "," : "", st->diff_pos[i], st->diff_gap[i]);
    if (st->n_diff > EVAL_MAX_DIFFS && at < sizeof(line))
        snprintf(line + at, sizeof(line) - at, " and %d more", st->n_diff - EVAL_MAX_DIFFS);
    emitf(job, "%s\n", line);
}

/* The case's prompt ids against the reference's: "ok", or "DIFF@i" with a
 * line naming both ids at i. The rows are scored on the reference's ids,
 * so a prompt davros renders otherwise (a template's strftime_now day, a
 * tokenizer bug) would pass unseen: the case fails on the prompt, and its
 * logits are not compared. */
static int check_tokens(EngineJob *job, const EvalVectorsRun *r, const EvalCase *c,
                        long long now, char *cell, size_t cap) {
    int at = 0, mine = -1, n = 0;
    int m = tokens_match(r, c, now, &at, &mine, &n);
    if (m == 1) { snprintf(cell, cap, c->reference_bos ? "ok-bos" : "ok"); return 0; }
    if (m < 0) {
        snprintf(cell, cap, "ERROR");
        emitf(job, "  %s: the prompt could not be rendered: logits not compared\n", c->name);
        return 1;
    }
    snprintf(cell, cap, "DIFF@%d", at);
    emitf(job, "  %s: prompt tokens differ at %d (davros %d of %d, reference %d of %d): "
          "logits not compared\n", c->name, at, mine, n + c->reference_bos,
          at < c->n_prompt ? c->tokens[at] : -1, c->n_prompt);
    return 1;
}

/* Both paths over case c. Returns 0, 1 when a path failed or fell outside
 * the limits, 130 when cancelled; *pre_ran is 0 when the model has no
 * batched prompt path. */
static int run_case(EngineJob *job, const EvalVectorsRun *r, const EvalVectors *ev,
                    const EvalCase *c, EvalStats *dec, EvalStats *pre, int *pre_ran) {
    TernaryError e = eval_vectors_run_case(c, ev->top_k, EVAL_PATH_DECODE, r->cfg, r->w, r->s,
                                           r->mc, r->tp, &job->cancel, dec);
    TernaryError ep = e != TN_OK ? e
                    : eval_vectors_run_case(c, ev->top_k, EVAL_PATH_PREFILL, r->cfg, r->w, r->s,
                                            r->mc, r->tp, &job->cancel, pre);
    if (engine_job_cancelled(job)) return 130;
    *pre_ran = ep != TN_ERR_UNSUPPORTED;
    if (e != TN_OK || (ep != TN_OK && *pre_ran)) {
        emitf(job, "  %s: %s\n", c->name, tn_error_str(e != TN_OK ? e : ep));
        return 1;
    }
    return !eval_case_pass(dec, ev, c) || (*pre_ran && !eval_case_pass(pre, ev, c));
}

static void eval_job(EngineJob *job, void *arg) {
    EvalVectorsRun *r = (EvalVectorsRun *)arg;
    EvalVectors ev;
    char err[256];
    r->rc = 1;
    job->stats.finish_reason = GEN_FINISH_ERROR;
    if (eval_vectors_load(r->args->eval_vectors, &ev, err, sizeof(err)) != 0) {
        emitf(job, "Error: %s: %s\n", r->args->eval_vectors, err);
        return;
    }
    if (ev.vocab != r->cfg->vocab_size) {
        emitf(job, "Error: the fixture is for %s (vocabulary %d); this model's vocabulary is %d\n",
              ev.model, ev.vocab, r->cfg->vocab_size);
        eval_vectors_free(&ev);
        return;
    }
    emitf(job, "eval-vectors: %s (%s), top %d, %d case(s)\nreference: %s\n", ev.model, ev.family,
          ev.top_k, ev.n_cases, ev.reference);
    check_model_sha(job, r, &ev);
    check_now(job, r, &ev);
    if (ev.ctx > 0 && ev.ctx != r->s->max_seq_len)
        emitf(job, "warning: the reference ran with a context of %d, this run %d (pass --ctx-size "
              "%d: LongRoPE models pick their factors by it)\n", ev.ctx, r->s->max_seq_len, ev.ctx);
    emitf(job, "limits: mean KL <= %g, max KL <= %g (each case), top-1 >= %.0f%% "
          "(over all cases)\n", ev.lim_mean_kl, ev.lim_max_kl, ev.lim_top1 * 100.0);
    if (ev.lim_outliers > 0)
        emitf(job, "limits: the mean and max KL leave out the %d row(s) of largest KL, in each "
              "case and over all\n", ev.lim_outliers);
    for (int i = 0; i < ev.n_cases; i++)
        if (ev.cases[i].lim_mean_kl > 0.0)
            emitf(job, "limits: case %s mean KL <= %g\n", ev.cases[i].name,
                  ev.cases[i].lim_mean_kl);
    emitf(job, "%-12s %-8s %-27s   %-27s\n%-12s %-8s %-27s   %-27s\n", "case", "tokens", "decode",
          "prefill", "", "", "KL mean KL max  top-1", "KL mean KL max  top-1");
    EvalStats dec_all, pre_all;
    memset(&dec_all, 0, sizeof(dec_all));
    memset(&pre_all, 0, sizeof(pre_all));
    int bad = 0, pre_any = 0;
    for (int i = 0; i < ev.n_cases && r->rc != 130; i++) {
        const EvalCase *c = &ev.cases[i];
        char tok[16];
        int tbad = check_tokens(job, r, c, ev.now, tok, sizeof(tok));
        EvalStats dec, pre;
        memset(&dec, 0, sizeof(dec));
        memset(&pre, 0, sizeof(pre));
        int pre_ran = 0, rc = tbad ? 1 : run_case(job, r, &ev, c, &dec, &pre, &pre_ran);
        if (rc == 130) { r->rc = 130; break; }
        emit_row(job, c->name, tok, &dec, &pre, pre_ran, rc == 0 && !tbad);
        emit_diffs(job, c->name, &dec);
        bad |= rc | tbad;
        pre_any |= pre_ran;
        eval_stats_merge(&dec_all, &dec);
        eval_stats_merge(&pre_all, &pre);
    }
    if (r->rc != 130) {
        int all_ok = eval_stats_pass(&dec_all, &ev, 1) &&
                     (!pre_any || eval_stats_pass(&pre_all, &ev, 1));
        bad |= !all_ok;
        emit_row(job, "all", "", &dec_all, &pre_all, pre_any, all_ok);
        if (ev.lim_outliers > 0) {
            double dm, dx, pm = 0.0, px = 0.0;
            eval_stats_trimmed(&dec_all, ev.lim_outliers, &dm, &dx);
            if (pre_any) eval_stats_trimmed(&pre_all, ev.lim_outliers, &pm, &px);
            emitf(job, "without the %d largest: decode mean %.5f max %.5f, prefill mean %.5f max "
                  "%.5f\n", ev.lim_outliers, dm, dx, pm, px);
        }
        if (!pre_any) emitf(job, "prefill: not run (this model has no batched prompt path)\n");
        emitf(job, "RESULT: %s\n", bad ? "FAIL" : "PASS");
        r->rc = bad ? 1 : 0;
        job->stats.finish_reason = GEN_FINISH_STOP;
    }
    eval_vectors_free(&ev);
}

static int print_piece(const char *piece, void *ud) {
    (void)ud;
    fputs(piece, stdout);
    fflush(stdout);
    return 0;
}

int eval_vectors_mode(CliApp *app, void *arg) {
    EvalVectorsRun *r = (EvalVectorsRun *)arg;
    if (cli_job_run(app, eval_job, r, NULL, print_piece, NULL, NULL) != 0) {
        fprintf(stderr, "Error: the engine did not run the eval job\n");
        return 1;
    }
    return r->rc;
}
