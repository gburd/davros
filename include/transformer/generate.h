#ifndef TN_GENERATE_H
#define TN_GENERATE_H

#include <stdbool.h>
#include "core/config.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer.h"
#include "transformer/gen_params.h"

/*
 * Phase 21 — Token callback type.
 * Phase 22: now returns int so a caller (e.g. the HTTP API's cancel
 * endpoint) can request early termination.
 *
 * Called once for every decoded non-EOS token during generation.
 * @param piece    Decoded token text (may be a UTF-8 fragment, multi-byte).
 *                 The pointer is valid only for the duration of the call.
 * @param userdata Opaque pointer passed through from generate_ex().
 * @return         0 to continue generating, nonzero to stop early (as if
 *                 EOS had been reached).
 */
typedef int (*TokenCallback)(const char *piece, void *userdata);

/**
 * Full-control generation: every knob (sampler chain, seed, JSON mode,
 * watermark, chat history, system prompt, stop strings) comes from @p gp
 * (NULL = gen_params_default()).
 */
void generate_ex(const Config *cfg, const TransformerWeights *w,
                 RunState *s, const MoEConfig *mc,
                 Tokenizer *tok, ThreadPool *tp, const char *prompt,
                 const GenerationParams *gp,
                 TokenCallback callback, void *userdata);

/* Rows of generate_ex()'s prompt pass on this host (the KV sizer leaves its
 * scratch out of the room the cache may take). */
int generate_prefill_rows(void);

#endif /* TN_GENERATE_H */
