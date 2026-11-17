#include "transformer/generate.h"
#include "transformer/gen_session.h"
#include "transformer/forward.h"
#include "transformer/nemotron_h.h"
#include "core/run_state.h"
#include "speculative/spec_scratch.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ── stdout callback used by the public generate() wrapper ─────────────── */
static int stdout_token_callback(const char *piece, void *userdata) {
    (void)userdata;
    printf("%s", piece);
    fflush(stdout);
    return 0;
}

/* ── Core implementation: all output goes through callback ──────────────── */
/* 2026-10-22: the per-request state and logic live in transformer/gen_session
 * so the API server's parallel scheduler runs the same code; this is the
 * single-sequence driver. */
/* Rows per prefill pass: the batch core's default chunk (--parallel-batch). */
#define PREFILL_CHUNK 128
/* Rows per pass when every row's logits are kept (echo with logprobs): a
 * pass holds rows x vocabulary floats (32 x 152k = 19 MB). */
#define PREFILL_CHUNK_ALL_ROWS 32

/* Feeds the prompt rows still to compute, PREFILL_CHUNK at a time, through
 * the batched forward (one weight read per chunk instead of per token).
 * Only the last prompt row's logits are computed, unless the session wants
 * every row's (echo with logprobs): then all of them, in smaller chunks. Returns 0, or -1 when the
 * model or the allocation does not allow it (the caller then goes token by
 * token, which gives the same result). (2026-11-10: generate_ex prefilled
 * one token per forward pass, so a 512-token prompt took 18 s on a 1.7B
 * model where the batch core needed 3 s; ROADMAP 3.2.) */
static int prefill_chunked(GenSession *g, const Config *cfg, const TransformerWeights *w,
                           RunState *s, const MoEConfig *mc, ThreadPool *tp) {
    if (g->n_prompt - g->step < 2 || !transformer_forward_multi_supported(w, mc)) return -1;
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    int all = gen_session_needs_logits(g);   /* every prompt row's logits */
    int chunk = all ? PREFILL_CHUNK_ALL_ROWS : PREFILL_CHUNK;
    int *tok = (int *)malloc(PREFILL_CHUNK * sizeof(int));
    int *pos = (int *)malloc(PREFILL_CHUNK * sizeof(int));
    RunState **st = (RunState **)malloc(PREFILL_CHUNK * sizeof(RunState *));
    unsigned char *want = (unsigned char *)malloc(PREFILL_CHUNK);
    float *logits = (float *)malloc((size_t)(all ? chunk : 1) * (size_t)cfg->vocab_size * sizeof(float));
    int rc = -1;
    if (!tok || !pos || !st || !want || !logits || spec_batch_scratch_alloc(&sb, cfg, PREFILL_CHUNK) != TN_OK)
        goto out;
    for (int k = 0; k < PREFILL_CHUNK; k++) st[k] = s;
    rc = 0;
    while (!g->done && g->step < g->n_prompt) {
        int n = gen_session_input_rows(g, tok, pos, chunk);
        if (n <= 1 && g->step >= g->n_prompt - 1) break;   /* only the last row: the normal loop does it */
        int has_last = 0;
        for (int k = 0; k < n; k++) {
            want[k] = all || (g->step + k == g->n_prompt - 1);
            has_last |= g->step + k == g->n_prompt - 1;
        }
        if (transformer_forward_multi_ex(tok, pos, st, n, want, cfg, w, &sb, mc, tp, logits) != TN_OK) {
            rc = -1;   /* nothing consumed for this chunk: the caller resumes token by token */
            break;
        }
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

/* Nemotron-H: the prompt rows in chunks through the hybrid stack (one
 * sequence, positions in order). Echo with logprobs wants every row's
 * logits; it goes token by token. Returns 0, or -1 to fall back. */
static int prefill_nemotron(GenSession *g, const Config *cfg, const TransformerWeights *w,
                            RunState *s, ThreadPool *tp) {
    if (!w->nemo || !s->nemo || g->n_prompt - g->step < 2 || gen_session_needs_logits(g)) return -1;
    int tok[NEMOTRON_PREFILL_ROWS], pos[NEMOTRON_PREFILL_ROWS];
    int max_rows = s->nemo->max_rows < NEMOTRON_PREFILL_ROWS ? s->nemo->max_rows : NEMOTRON_PREFILL_ROWS;
    while (!g->done && g->step < g->n_prompt) {
        int n = gen_session_input_rows(g, tok, pos, max_rows);
        if (n <= 1 && g->step >= g->n_prompt - 1) break;   /* the last row: the normal loop */
        int has_last = g->step + n - 1 == g->n_prompt - 1;
        if (has_last) n--;                                  /* keep it for the normal loop */
        if (n <= 0) break;
        if (transformer_forward_nemotron_rows(tok, pos[0], n, cfg, w, s, tp, NULL) != TN_OK) return -1;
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
        if (w->nemo) (void)prefill_nemotron(&g, cfg, w, s, tp);
        else         (void)prefill_chunked(&g, cfg, w, s, mc, tp);
        int token, pos;
        while (gen_session_input(&g, &token, &pos))
            gen_session_consume(&g, transformer_forward(token, pos, cfg, w, s, mc, tp));
    }
    gen_session_end(&g);
}

/* ── Legacy positional wrappers ─────────────────────────────────────────── */
static void legacy_params(GenerationParams *gp, int max_tokens, float temperature,
                          float top_p, bool json_mode) {
    gen_params_default(gp);
    gp->max_tokens = max_tokens;
    gp->sampler.temperature = temperature;
    gp->sampler.top_p = top_p;
    gp->json_mode = json_mode;
}

void generate_with_callback(const Config *cfg, const TransformerWeights *w,
                             RunState *s, const MoEConfig *mc,
                             Tokenizer *tok, ThreadPool *tp, const char *prompt,
                             int max_tokens, float temperature, float top_p,
                             bool json_mode,
                             TokenCallback callback, void *userdata) {
    GenerationParams gp;
    legacy_params(&gp, max_tokens, temperature, top_p, json_mode);
    generate_ex(cfg, w, s, mc, tok, tp, prompt, &gp, callback, userdata);
}

void generate_params(const Config *cfg, const TransformerWeights *w, RunState *s,
                     const MoEConfig *mc, Tokenizer *tok, ThreadPool *tp,
                     const char *prompt, const GenerationParams *gp) {
    generate_ex(cfg, w, s, mc, tok, tp, prompt, gp, stdout_token_callback, NULL);
    printf("\n");
}

/* ── Public wrapper: generate() prints to stdout ────────────────────────── */
void generate(const Config *cfg, const TransformerWeights *w, RunState *s,
              const MoEConfig *mc,
              Tokenizer *tok, ThreadPool *tp, const char *prompt,
              int max_tokens, float temperature, float top_p, bool json_mode) {
    GenerationParams gp;
    legacy_params(&gp, max_tokens, temperature, top_p, json_mode);
    generate_params(cfg, w, s, mc, tok, tp, prompt, &gp);
}
