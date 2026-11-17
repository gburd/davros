#include "sampling/constrained_sample.h"
#include "sampling/sampler_chain.h"
#include "sampling/gbnf.h"
#include "memory/thread_buf.h"
#include "tokenizer/vocab_trie.h"
#include <math.h>
#include <string.h>

int sample_constrained_chain(float *logits, int vocab_size, FSMState *fsm,
                             Tokenizer *t, int prev_token,
                             const SamplerSettings *ss,
                             const int *history, int n_history,
                             const WatermarkConfig *wm,
                             unsigned long long *rng_state) {
    /* Penalties and watermark bias first, then the grammar mask, then the
     * truncation/temperature/sampling tail. Top-k/min-p run AFTER the grammar
     * mask so they can never cut away every grammatically legal token. */
    sampler_apply_penalties(logits, vocab_size, ss, history, n_history);
    watermark_bias_logits(wm, logits, vocab_size, prev_token);
    fsm_compute_token_mask(fsm, t, prev_token, logits, vocab_size);
    int next = sampler_chain_finish(logits, vocab_size, ss, rng_state);
    fsm_advance(fsm, t, prev_token, next);
    return next;
}

int sample_constrained(float *logits, int vocab_size, FSMState *fsm,
                        Tokenizer *t, int prev_token,
                        float temperature, float top_p,
                        unsigned long long *rng_state) {
    SamplerSettings ss;
    sampler_settings_default(&ss);
    ss.temperature = temperature;
    ss.top_p = top_p;
    return sample_constrained_chain(logits, vocab_size, fsm, t, prev_token, &ss,
                                    NULL, 0, NULL, rng_state);
}

int sample_grammar_chain(float *logits, int vocab_size, GbnfState *gs,
                         Tokenizer *t, const unsigned char *chat_stops,
                         const SamplerSettings *ss,
                         const int *history, int n_history,
                         const WatermarkConfig *wm, int prev_token,
                         unsigned long long *rng_state) {
    static TN_THREAD_LOCAL TnThreadBuf s_allowed;
    sampler_apply_penalties(logits, vocab_size, ss, history, n_history);
    watermark_bias_logits(wm, logits, vocab_size, prev_token);
    const TnVocabTrie *vt = tokenizer_vocab_trie(t);
    int n = vocab_size > t->vocab_size ? vocab_size : t->vocab_size;
    unsigned char *allowed = (unsigned char *)tn_thread_buf(&s_allowed, (size_t)n);
    if (!vt || !allowed) return -1;
    memset(allowed, 0, (size_t)n);
    if (gbnf_state_allowed(gs, vt, allowed) != 0) return -1;
    /* End-of-generation tokens: allowed exactly where the grammar may end,
     * whatever their text (set by id, not by a test per token: the
     * vocabulary is up to 256k entries and this runs every step). */
    unsigned char can_end = (unsigned char)gbnf_state_can_end(gs);
    if (t->eos_token_id >= 0 && t->eos_token_id < n) allowed[t->eos_token_id] = can_end;
    for (int i = 0; i < t->n_eos; i++)
        if (t->eos_list[i] >= 0 && t->eos_list[i] < n) allowed[t->eos_list[i]] = can_end;
    if (chat_stops)
        for (int i = 0; i < t->vocab_size; i++)
            if (chat_stops[i]) allowed[i] = can_end;
    int any = 0;
    for (int i = 0; i < vocab_size; i++) {
        if (!allowed[i]) logits[i] = -INFINITY;
        else any |= logits[i] > -INFINITY;
    }
    if (!any) return -1;
    int next = sampler_chain_finish(logits, vocab_size, ss, rng_state);
    if (tokenizer_is_eog(t, next, chat_stops)) return next;
    const char *piece = tokenizer_decode(t, -1, next);
    if (gbnf_state_accept(gs, piece, strlen(piece)) != 0) return -1;
    /* The next position's mask is walked on the blocking pool while the
     * next forward step runs; a failed submit leaves it to the next call. */
    (void)gbnf_state_prefetch(gs, vt);
    return next;
}
