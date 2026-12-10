#include "transformer/generate.h"
#include "transformer/gen_session.h"
#include "transformer/forward.h"
#include "transformer/nemotron_h.h"
#include "distributed/dist_plan.h"
#include "core/run_state.h"
#include "speculative/spec_scratch.h"
#include "math/q8_0_amx.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xtc.h>

/* ── Core implementation: all output goes through callback ──────────────── */
/* 2026-10-22: the per-request state and logic live in transformer/gen_session
 * so the API server's parallel scheduler runs the same code; this is the
 * single-sequence driver. */
/* Rows per prefill pass: the batch core's default chunk (--parallel-batch),
 * or PREFILL_CHUNK_AMX where the AMX tiles run. On a Xeon 8488C (16
 * threads) 512-row passes took SmolLM2-1.7B's pp512 from 760 to 865 tok/s
 * on Q8_0 and from 700 to 805 on Q4_K_M (2026-11-29); on aarch64 (wixa) and
 * AVX2 the size made no difference. generate_ex serves the CLI, the REPL,
 * --agent, and the server's sequential path (no --parallel) and exclusive
 * jobs (best_of, mcts, images, echo with logprobs): one sequence, so no
 * decode rows wait for a larger pass.
 * The pass's scratch (spec_batch_scratch_alloc: x, xb, xb2 and q of dim
 * floats, hb and hb2 of hidden_dim floats) takes 4 * (4 * dim + 2 *
 * hidden_dim) bytes a row: at 512 rows 48 MiB on SmolLM2-1.7B (12 at 128),
 * 102 MiB on a 7B shape (dim 3584, hidden 18944), 176 MiB on a 70B shape
 * (8192, 28672). The GEMMs' per-thread activation buffers grow with the
 * rows too (Q8_0 40 B and Q8K 292 B per row and block; the 70B FFN down
 * projection's Q8K buffer is 16 MiB at 512 rows). The KV and fit planners
 * count none of it; a failed scratch allocation falls back to token by
 * token. */
#define PREFILL_CHUNK 128
#define PREFILL_CHUNK_AMX 512
/* Rows per pass when every row's logits are kept (echo with logprobs): a
 * pass holds rows x vocabulary floats (32 x 152k = 19 MB). */
#define PREFILL_CHUNK_ALL_ROWS 32

/* 1 when the caller asked the generation to stop (gp->abort); the session
 * then ends as cancelled. Polled before each forward pass: a long prompt's
 * prefill delivers no token for the callback to refuse. */
static int aborted(GenSession *g) {
    if (!g->gp || !g->gp->abort || !atomic_load(g->gp->abort)) return 0;
    g->finish = GEN_FINISH_CANCELLED;
    g->done = 1;
    return 1;
}

/* A forward pass ended: tell the caller's watchdog (gp->progress). */
static void note_progress(const GenSession *g) {
    if (g->gp && g->gp->progress) atomic_store(g->gp->progress, (long long)xtc_clock_mono());
}

/* Feeds the prompt rows still to compute, a chunk at a time, through
 * the batched forward (one weight read per chunk instead of per token).
 * Only the last prompt row's logits are computed, unless the session wants
 * every row's (echo with logprobs): then all of them, in smaller chunks. Returns 0, or -1 when the
 * model or the allocation does not allow it (the caller then goes token by
 * token, which gives the same result). (2026-11-10: generate_ex prefilled
 * one token per forward pass, so a 512-token prompt took 18 s on a 1.7B
 * model where the batch core needed 3 s; ROADMAP 3.2.) */
int generate_prefill_rows(void) {
    return tn_q8_0_amx_ok() ? PREFILL_CHUNK_AMX : PREFILL_CHUNK;
}

static int prefill_chunked(GenSession *g, const Config *cfg, const TransformerWeights *w,
                           RunState *s, const MoEConfig *mc, ThreadPool *tp) {
    if (g->n_prompt - g->step < 2 || !transformer_forward_multi_supported(w, mc)) return -1;
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    int all = gen_session_needs_logits(g);   /* every prompt row's logits */
    const int rows = generate_prefill_rows();
    int chunk = all ? PREFILL_CHUNK_ALL_ROWS : rows;
    int *tok = (int *)malloc((size_t)rows * sizeof(int));
    int *pos = (int *)malloc((size_t)rows * sizeof(int));
    RunState **st = (RunState **)malloc((size_t)rows * sizeof(RunState *));
    unsigned char *want = (unsigned char *)malloc((size_t)rows);
    float *logits = (float *)malloc((size_t)(all ? chunk : 1) * (size_t)cfg->vocab_size * sizeof(float));
    int rc = -1;
    if (!tok || !pos || !st || !want || !logits ||
        spec_batch_scratch_alloc(&sb, cfg, chunk) != TN_OK)
        goto out;
    for (int k = 0; k < rows; k++) st[k] = s;
    sb.abort = g->gp ? g->gp->abort : NULL;   /* a Ctrl-C stops the chunk at its next layer */
    rc = 0;
    while (!g->done && g->step < g->n_prompt && !aborted(g)) {
        int n = gen_session_input_rows(g, tok, pos, chunk);
        if (n <= 1 && g->step >= g->n_prompt - 1) break;   /* only the last row: the normal loop does it */
        int has_last = 0;
        for (int k = 0; k < n; k++) {
            want[k] = all || (g->step + k == g->n_prompt - 1);
            has_last |= g->step + k == g->n_prompt - 1;
        }
        if (transformer_forward_multi_ex(tok, pos, st, n, want, cfg, w, &sb, mc, tp, logits) != TN_OK) {
            if (aborted(g)) break;   /* stopped inside the chunk: the session ends cancelled */
            rc = -1;   /* nothing consumed for this chunk: the caller resumes token by token */
            break;
        }
        note_progress(g);
        for (int k = 0; k < n; k++)
            gen_session_consume(g, !want[k] ? NULL : all ? logits + (size_t)k * cfg->vocab_size : logits);
        if (has_last) break;
    }
    /* transformer_forward() leaves its logits in s->logits; the batched path
     * does not, and the first generated token is sampled by consume() from
     * the buffer above. */
out:
    spec_batch_scratch_free(&sb);
    free(tok); free(pos); free(st); free(want); free(logits);
    return rc;
}

/* dist_prefill's report: the chunk's rows go to the session in order, the
 * last prompt row with its logits. */
static int dist_rows_done(void *ud, int first, int n, float *logits) {
    GenSession *g = (GenSession *)ud;
    (void)first;
    note_progress(g);
    for (int k = 0; k < n; k++) gen_session_consume(g, k == n - 1 ? logits : NULL);
    return g->done || aborted(g);
}

/* The rows still to run through dist_prefill from the session's position,
 * the head on the last prompt row. Returns dist_prefill's result, or
 * TN_ERR_UNSUPPORTED when the session cannot take a batch (fewer than two
 * rows, echo with logprobs, the KV not at the session's step). */
static TernaryError prefill_remote_rows(GenSession *g, RunState *s, DistPlan *dp) {
    /* Echo with logprobs wants every prompt row's logits: token by token. */
    if (g->n_prompt - g->step < 2 || g->kv_pos != g->step || gen_session_needs_logits(g))
        return TN_ERR_UNSUPPORTED;
    int n = g->n_prompt - g->step;
    int *tok = (int *)malloc((size_t)n * sizeof(int));
    int *pos = (int *)malloc((size_t)n * sizeof(int));
    /* gen_session_input_rows gives the rows still to run (clamped to the
     * context) with their positions, which are consecutive. */
    int m = tok && pos ? gen_session_input_rows(g, tok, pos, n) : 0;
    TernaryError e = m < 2 ? TN_ERR_UNSUPPORTED
                   : dist_prefill(dp, s, tok, pos[0], m, g->step + m == g->n_prompt,
                                  dist_rows_done, g);
    free(tok);
    free(pos);
    return e;
}

/* --remote-layers: the prompt rows through dist_prefill, every stage
 * batched per chunk instead of one round trip per row (ROADMAP 3.13). A
 * transport failure (a worker that dropped an idle connection, or a lost
 * link) closes the node's connection: one row then goes as a FORWARD,
 * which reconnects and replays, and the rest goes by frames again.
 * Returns 0, or -1 when the plan or the session does not allow it (the
 * caller then goes token by token from wherever it stopped). */
static int prefill_remote(GenSession *g, const Config *cfg, const TransformerWeights *w,
                          RunState *s, const MoEConfig *mc, ThreadPool *tp) {
    DistPlan *dp = dist_plan_active();
    if (!dp) return -1;
    for (;;) {
        TernaryError e = prefill_remote_rows(g, s, dp);
        if (e == TN_OK) return 0;
        /* Only a transport failure, which closed a node's connection, is
         * retried by frames; anything else (an ERROR answer turns that
         * node's rows off, a local layer failed, the plan failed) leaves
         * the rest to the token loop. */
        int closed = 0;
        for (int i = 0; i < dp->n; i++) closed |= dp->nodes[i].fd < 0;
        if (!closed || dp->failed || g->done) return -1;
        int token, pos;
        if (aborted(g) || !gen_session_input(g, &token, &pos)) return -1;
        float *logits = transformer_forward(token, pos, cfg, w, s, mc, tp);
        note_progress(g);
        if (!logits || dp->failed) return -1;   /* the reconnect failed: the loop reports it */
        gen_session_consume(g, logits);
    }
}

/* Nemotron-H: the prompt rows in chunks through the hybrid stack (one
 * sequence, positions in order). Echo with logprobs wants every row's
 * logits; it goes token by token. Returns 0, or -1 to fall back. */
static int prefill_nemotron(GenSession *g, const Config *cfg, const TransformerWeights *w,
                            RunState *s, ThreadPool *tp) {
    if (!w->nemo || !s->nemo || g->n_prompt - g->step < 2 || gen_session_needs_logits(g)) return -1;
    int tok[NEMOTRON_PREFILL_ROWS], pos[NEMOTRON_PREFILL_ROWS];
    int max_rows = s->nemo->max_rows < NEMOTRON_PREFILL_ROWS ? s->nemo->max_rows : NEMOTRON_PREFILL_ROWS;
    while (!g->done && g->step < g->n_prompt && !aborted(g)) {
        int n = gen_session_input_rows(g, tok, pos, max_rows);
        if (n <= 1 && g->step >= g->n_prompt - 1) break;   /* the last row: the normal loop */
        int has_last = g->step + n - 1 == g->n_prompt - 1;
        if (has_last) n--;                                  /* keep it for the normal loop */
        if (n <= 0) break;
        if (transformer_forward_nemotron_rows(tok, pos[0], n, cfg, w, s, tp, NULL) != TN_OK) return -1;
        note_progress(g);
        for (int k = 0; k < n; k++) gen_session_consume(g, NULL);
    }
    return 0;
}

void generate_ex(const Config *cfg, const TransformerWeights *w,
                 RunState *s, const MoEConfig *mc,
                 Tokenizer *tok, ThreadPool *tp, const char *prompt,
                 const GenerationParams *gp,
                 TokenCallback callback, void *userdata) {
    GenSession g;
    if (gen_session_begin(&g, cfg, w, s, mc, tok, tp, prompt, gp, callback, userdata) == 0) {
        if (w->nemo)                 (void)prefill_nemotron(&g, cfg, w, s, tp);
        else if (dist_plan_active()) (void)prefill_remote(&g, cfg, w, s, mc, tp);
        else                         (void)prefill_chunked(&g, cfg, w, s, mc, tp);
        int token, pos;
        while (!aborted(&g) && gen_session_input(&g, &token, &pos)) {
            float *logits = transformer_forward(token, pos, cfg, w, s, mc, tp);
            note_progress(&g);
            /* NULL is a layer that could not run (logged). consume() takes a
             * NULL on a prompt row before the last for "no logits wanted". */
            if (!logits) {
                g.finish = GEN_FINISH_ERROR;
                g.done = 1;
                break;
            }
            gen_session_consume(&g, logits);
        }
    }
    gen_session_end(&g);
}
