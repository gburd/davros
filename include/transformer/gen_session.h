#ifndef TN_GEN_SESSION_H
#define TN_GEN_SESSION_H

/*
 * transformer/gen_session — one generation as a step-wise state machine
 * (Phase 23 stage 2b, 2026-10-22).
 *
 * generate_ex() is a thin loop over this API, and the API server's parallel
 * scheduler drives several sessions at once, so single and parallel serving
 * run exactly the same prompt handling, sampling, stop and stats code:
 *
 *     GenSession g;
 *     if (gen_session_begin(&g, ...) == 0) {
 *         int token, pos;
 *         while (gen_session_input(&g, &token, &pos))
 *             gen_session_consume(&g, transformer_forward(token, pos, ...));
 *     }
 *     gen_session_end(&g);
 *
 * Everything a generation owns lives in the session (its RunState is the
 * caller's); nothing is stored in shared objects such as the Tokenizer.
 */

#include "transformer/generate.h"
#include "transformer/stop_seq.h"
#include "tokenizer/unicode.h"
#include "sampling/fsm.h"
#include "kv_cache/prefix_cache.h"
#include "kv_cache/prompt_store.h"
#include <stdint.h>

typedef struct {
    const Config *cfg;
    const TransformerWeights *w;
    RunState *s;
    const MoEConfig *mc;
    Tokenizer *tok;
    ThreadPool *tp;
    const GenerationParams *gp;
    GenerationParams gp_default;
    TokenCallback callback;
    void *userdata;

    const SamplerSettings *ss;
    const WatermarkConfig *wm;
    int max_tokens;
    int json_mode;
    TnUtf8Hold utf8;               /* an incomplete character held for the next token */
    StopMatcher stop;
    FSMState json_fsm;
    struct GbnfState *gbnf;        /* gp->grammar's state for this generation, or NULL */
    /* gp->grammar_trigger set: the lazy grammar's watcher, and gbnf only
     * while a call is open (NULL in free text). */
    GbnfLazy lazy;
    int lazy_on;
    unsigned char *chat_stops;     /* this generation's chat-mode turn ends */
    /* The ids the EOS masks write -inf to (sample_logits): mask_ids[0..mask_eog)
     * under ignore_eos, [0..mask_min) below min_tokens (stop_token_ids
     * too); NULL when neither applies (gen_session_greedy_mask). */
    int *mask_ids;
    int mask_eog, mask_min;

    int *prompt_tokens;
    int n_prompt;
    int pos_offset;
    unsigned long long rng_state;
    int *gen_history;
    int n_history;
    float *raw_logits;
    double sum_logprob, step_lse;
    PrefixCache *pcache;
    PromptStore *pstore;
    struct KvStore *kvs;           /* gp->kv_store where it applies (gen_session_start) */
    int kv_loaded;                 /* positions loaded from the disk store */
    int kv_held;                   /* the store's longest prefix of the prompt, -1 unknown */
    int kv_saved;                  /* the prompt's checkpoint was offered */
    /* A device session (the batch core with --device parts; set before
     * gen_session_kv_wants): the KV is in the parts, not in s. The core
     * moves a disk load into them (gen_session_kv_place records it here
     * without copying), and the prompt's checkpoint is left to the core,
     * which reads the parts once the job ends (kv_ckpt_n: the positions to
     * write, 0 for none). */
    int kv_dev;
    int kv_ckpt_n;
    /* The batch core runs this session's prompt on the CPU on a server
     * whose prefill device is off (row 5-48; set before
     * gen_session_start): its KV is the CPU's, keyed so
     * (gen_session_kv_key: KvKey.dev 0) and reused as on a server
     * without the device. */
    int kv_cpu;
    /* The fewest prompt rows a cache hit leaves to compute (set before
     * gen_session_start; 0 means 1, the last row, whose logits seed the
     * first sample). The batch core sets 2 on device parts: a lone last
     * prompt row runs there as a decode row, on other kernels than the
     * cold run's prompt step gave it (row 5-290). */
    int min_tail;
    int cache_eligible;

    const char *prompt_text;       /* the prompt as given (borrowed) */
    int echoed;                    /* the prompt's echo went out (gp->echo) */
    int step, total_steps;
    int kv_pos;                    /* positions [0, kv_pos) have KV; < step while replaying */
    int prev_token, next;
    int tokens_generated;
    /* think: 0 before the reply shows a <think> block (or never), 1 inside
     * it (from the start when the prompt opened it; think_sent once the
     * reader was told), 2 after it. gp->reasoning_budget: think_tokens spent
     * inside it;
     * force/n_force/i_force the "</think>" tokens being written in place
     * of samples once the budget is spent. */
    int think, think_tokens, think_sent;
    int *force, n_force, i_force;
    /* The request's own constraint (a grammar that is not a tool call's,
     * or json_mode) held back while the reply is inside a reasoning block
     * the prompt opened: held_gbnf / held_json until the reply writes
     * held_close, the block's end tag (NULL when nothing is held), looked
     * for in held_tail, the reply's last bytes (a tag split over tokens). */
    struct GbnfState *held_gbnf;
    int held_json;
    const char *held_close;
    char held_tail[24];
    GenFinishReason finish;
    int64_t gen_start_us;
    int started;                   /* begin succeeded (end must flush/save) */
    int done;
} GenSession;

/* Prepares a generation on RunState s: renders the prompt, tokenizes,
 * seeds sampling, reuses cached prefix K/V. Returns 0 when there is work to
 * do, -1 when nothing can be generated (stats say why); call
 * gen_session_end() either way. All pointers must stay valid until then. */
int gen_session_begin(GenSession *g, const Config *cfg, const TransformerWeights *w,
                      RunState *s, const MoEConfig *mc, Tokenizer *tok, ThreadPool *tp,
                      const char *prompt, const GenerationParams *gp,
                      TokenCallback callback, void *userdata);

/* The two halves of begin, for schedulers that pick the RunState after
 * seeing the prompt: prepare renders and tokenizes (no RunState touched;
 * returns -1 when nothing can be generated), start binds the session to s
 * and reuses cached prefix K/V from pcache/pstore (either may be NULL).
 * begin(s) == prepare + start(s, gp->prefix_cache, gp->prompt_store). */
int gen_session_prepare(GenSession *g, const Config *cfg, const TransformerWeights *w,
                        const MoEConfig *mc, Tokenizer *tok, ThreadPool *tp,
                        const char *prompt, const GenerationParams *gp,
                        TokenCallback callback, void *userdata);
int gen_session_start(GenSession *g, RunState *s, PrefixCache *pcache, PromptStore *pstore);

/* ROADMAP 3.15, between prepare and start: the most positions the disk KV
 * store (gp->kv_store) may give this session on states like s with pcache,
 * or 0 when it does not apply (the batch core asks before it has a slot: s
 * and pcache are any of its slots'). The batch core then fetches the
 * checkpoint off its device thread (kvstore_fetch) and, once a slot holds
 * blocks for it, gen_session_kv_place copies positions [have, m) of the
 * fetched buffer kv (at most max positions) into s and pcache and returns
 * how many s now holds, have when it gave nothing. held is the read's
 * longest prefix the store holds (-1 unknown): the prompt's checkpoint is
 * not offered when it would add too little to it (kvstore_worth), which
 * spares the device thread the copy. gen_session_start loads a contiguous
 * state itself, waiting for the read. A device session (kv_dev) copies
 * nothing: kv_place only records positions [0, m) as the prompt's (the
 * core writes them into its parts). */
int gen_session_kv_wants(const GenSession *g, const RunState *s, const PrefixCache *pcache);
int gen_session_kv_place(GenSession *g, RunState *s, PrefixCache *pcache, const float *kv, int m,
                         int have, int max, int held);

/* 1 and the token/position to forward next, or 0 when the session is done. */
int gen_session_input(const GenSession *g, int *token, int *pos);

/* Batched form: up to max_rows consecutive rows to forward in one pass (a
 * run of prompt tokens during prefill, else one row). Returns the count;
 * feed each row's result to gen_session_consume() in order. */
int gen_session_input_rows(const GenSession *g, int *tokens, int *pos, int max_rows);

/* 1 when the next row consumed needs its logits (the last prompt row and
 * every generated row); prompt rows before it only fill the KV cache. */
int gen_session_needs_logits(const GenSession *g);

/* Consumes the logits of the forward pass for gen_session_input()'s token:
 * samples, checks end of generation and stop sequences, delivers text to the
 * callback. logits may be NULL while !gen_session_needs_logits(). Returns 1
 * to continue, 0 when finished. */
int gen_session_consume(GenSession *g, float *logits);
/* 1 when the session's next sample is the argmax of this step's raw
 * logits once its EOS masks (ignore_eos, min_tokens) set their ids to -inf:
 * greedy, and nothing else that writes or reads the row (logprobs,
 * logit_bias, penalties, a grammar or schema, a watermark), so
 * gen_session_consume_id with a device's argmax over the row without
 * gen_session_greedy_mask's ids gives what gen_session_consume would
 * (row 5-193). */
int gen_session_greedy_ok(const GenSession *g);
/* The ids this step's sample may not take (*ids, the count returned; 0:
 * none), for a gen_session_greedy_ok row: the ids its EOS masks set to
 * -inf. Valid while the session runs. */
int gen_session_greedy_mask(const GenSession *g, const int **ids);
/* gen_session_consume for a gen_session_greedy_ok row whose argmax the
 * device took: id the sampled token (out of range: the row failed). */
int gen_session_consume_id(GenSession *g, int id);

/* 1 when row k of the next gen_session_input_rows run needs logits. */
int gen_session_row_wants(const GenSession *g, int k);
/* Prompt only (gp->pool_out): 1 when row k of the session's next rows is one
 * whose final-norm hidden state its pooling takes (gp->pool_mode). */
int gen_session_row_pools(const GenSession *g, int k);

/* Preemption by recompute (ROADMAP 3.3c, 2026-11-17). The session's KV is
 * gone: bind it to RunState s (prefix record pcache, may be NULL), whose
 * positions [0, kv_valid) hold its KV. Its next rows recompute positions
 * [kv_valid, step) (gen_session_known_tokens names their tokens, prompt
 * and generated) without sampling, then it goes on where it stopped: the
 * same tokens as a run never interrupted, given the same KV bits. */
void gen_session_rebind(GenSession *g, RunState *s, PrefixCache *pcache, int kv_valid);

/* The tokens whose KV the session needs before it next samples: the
 * prompt before it started, else every token up to and including the one
 * it forwards next. Their count in *n. */
const int *gen_session_known_tokens(const GenSession *g, int *n);

/* The KvKey of the session's KV: gen_params_kv_key's, with the prefill
 * device's part (KvKey.dev) 0 when the CPU computes it (kv_cpu). */
KvKey gen_session_kv_key(const GenSession *g);

/* Flushes, saves the prompt snapshot, fills stats and frees the session. */
void gen_session_end(GenSession *g);

#endif /* TN_GEN_SESSION_H */
