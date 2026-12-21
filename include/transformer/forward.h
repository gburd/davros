#ifndef TN_FORWARD_H
#define TN_FORWARD_H

#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"

/* Row `token` of the token embedding into out (cfg->dim floats), from
 * whichever table the loader kept (F32, BF16, raw Q8_0 or Q2_0), times
 * cfg->embd_scale when set (Gemma). Every path that embeds a token for
 * the layers goes through this. */
void transformer_embed_token(float *out, int token, const Config *cfg,
                             const TransformerWeights *w);

/* The layers' pre-norm and the final norm of n values of x into out (in
 * place allowed): RMSNorm times w, or with Config.layer_norm (Phi-2) a
 * LayerNorm times w; then plus b when it is not NULL (PhiMoE has RMSNorm
 * biases), as llama.cpp's build_norm adds a norm's bias. */
void transformer_norm(float *out, const float *x, const float *w, const float *b, int n,
                      const Config *cfg);

/* transformer_norm on each of n_rows rows of n values (row k at x + k * n
 * into out + k * n), the rows split over tp when there are enough of them:
 * each row's floats are those of a lone transformer_norm call on it. */
void transformer_norm_rows(float *out, const float *x, const float *w, const float *b, int n,
                           int n_rows, const Config *cfg, ThreadPool *tp);

/**
 * Full transformer forward pass for a single token.
 *
 * For dense models (mc == NULL or mc->is_moe == false):
 *   Runs standard attention + dense FFN for every layer. Zero overhead.
 *
 * For MoE models (mc->is_moe == true):
 *   Runs attention for every layer; routes each MoE layer to moe_ffn_forward().
 *   Dense layers (< mc->first_k_dense_replace) use the dense FFN.
 *
 * @param token  Token ID to process (-1 = skip embed, caller injected s->x)
 * @param pos    Sequence position
 * @param cfg    Model configuration
 * @param w      Transformer weights (const — not modified)
 * @param s      Run state (modified in-place)
 * @param mc     MoE configuration (NULL for dense models — BitNet, Llama)
 * @param tp     Thread pool (NULL for single-threaded)
 * @return       Pointer to s->logits (vocab_size floats), or NULL when a
 *               layer could not run (ffn_forward()'s error, logged)
 */
float *transformer_forward(int token, int pos, const Config *cfg,
                           const TransformerWeights *w, RunState *s,
                           const MoEConfig *mc, ThreadPool *tp);

/**
 * Phase 18 (speculative decoding): batched multi-token forward pass.
 * Semantically equivalent to calling transformer_forward(tokens[i], pos+i,
 * ...) for i in [0, n_tokens) sequentially (the teacher-forcing property of
 * causal transformers), but streams each weight matrix from RAM once and
 * reuses it across all n_tokens candidate activations instead of reading it
 * n_tokens times — see src/transformer/attention.c's attention_forward_batch()
 * for the write-phase/read-phase design and its correctness argument.
 *
 * Returns TN_ERR_UNSUPPORTED (not a crash, not a silent slow fallback) when
 * mc->has_linear_attn is set — Qwen3.5/3.6 hybrid's Gated-DeltaNet layers
 * hold a genuinely recurrent state this batching design cannot satisfy.
 * speculative_generate() checks this once at startup so callers should not
 * normally hit this mid-round.  Gemma 4 and Gemma 3n rows run through
 * transformer_forward_layers (their per-layer embeddings, layer tail and
 * AltUp streams).
 *
 * @param tokens     n_tokens token IDs to embed and process
 * @param pos        Sequence position of tokens[0] (tokens[i] is at pos+i)
 * @param sb         N-token-wide scratch, sized for exactly n_tokens
 *                   (spec_batch_scratch_alloc())
 * @param logits_out Caller-provided buffer, n_tokens * cfg->vocab_size
 *                   floats — row i is the distribution predicting the
 *                   token after tokens[0..i].
 */
TernaryError transformer_forward_batch(const int *tokens, int pos, int n_tokens,
                                        const Config *cfg, const TransformerWeights *w,
                                        RunState *s, SpecBatchScratch *sb,
                                        const MoEConfig *mc, ThreadPool *tp,
                                        float *logits_out);

/*
 * Phase 23 continuous batching (2026-10-19): one forward step over n_tokens
 * rows from different sequences — row k is tokens[k] at position pos_arr[k]
 * of the sequence whose KV lives in states[k] (several rows may share a
 * state for chunked prefill, in increasing position order). Logits for every
 * row go to logits_out ([n_tokens][vocab]). sb must hold n_tokens rows.
 * Generic dense/GQA models only; TN_ERR_UNSUPPORTED otherwise.
 */
TernaryError transformer_forward_multi(const int *tokens, const int *pos_arr,
                                       RunState *const *states, int n_tokens,
                                       const Config *cfg, const TransformerWeights *w,
                                       SpecBatchScratch *sb, const MoEConfig *mc,
                                       ThreadPool *tp, float *logits_out);

/* Same, but only rows with want_logits[k] != 0 get logits: they are written
 * to logits_out in row order, one [vocab] row each (want_logits NULL = all
 * rows). Prefill rows that only fill the KV cache skip the classifier. */
TernaryError transformer_forward_multi_ex(const int *tokens, const int *pos_arr,
                                          RunState *const *states, int n_tokens,
                                          const unsigned char *want_logits,
                                          const Config *cfg, const TransformerWeights *w,
                                          SpecBatchScratch *sb, const MoEConfig *mc,
                                          ThreadPool *tp, float *logits_out);

/* The same step for a model's layer range (backend/cpu_backend, 2026-11-15).
 * Rows enter as tokens (embedded here) or as hidden states x_in
 * ([n_tokens][dim], from the part before); exactly one of the two is set.
 * Every layer of cfg runs: a range is a Config with n_layers = l1 - l0 and
 * weights_layer_view() weights starting at l0. head 1: the final norm and
 * classifier, as transformer_forward_multi_ex. head 0: the hidden states are
 * left in sb->x ([n_tokens][dim]) and want_logits and logits_out are unused. */
TernaryError transformer_forward_multi_rows(const int *tokens, const float *x_in,
                                            const int *pos_arr, RunState *const *states,
                                            int n_tokens, int head,
                                            const unsigned char *want_logits,
                                            const Config *cfg, const TransformerWeights *w,
                                            SpecBatchScratch *sb, const MoEConfig *mc,
                                            ThreadPool *tp, float *logits_out);

/* transformer_forward_multi_rows for layers [l0, l1) of the whole model's
 * weights, with the layers' own indices (so MoE layers, which
 * weights_layer_view does not shift, run too), from tokens (l0 == 0) or
 * from x_in, the hidden states entering layer l0.  head 1: then the final
 * norm and classifier (l0 == l1 runs the head alone on x_in).  With the same
 * rows a step, layer by layer from captured inputs gives the bits one call
 * over every layer gives.  The fit mode's measurement (quant/fit_measure.h)
 * uses it to rerun a model from the layer a quantized tensor sits in. */
TernaryError transformer_forward_layers(const int *tokens, const float *x_in,
                                        const int *pos_arr, RunState *const *states,
                                        int n_tokens, int l0, int l1, int head,
                                        const unsigned char *want_logits,
                                        const Config *cfg, const TransformerWeights *w,
                                        SpecBatchScratch *sb, const MoEConfig *mc,
                                        ThreadPool *tp, float *logits_out);

/* 1 when transformer_forward_multi() can run this model (generic dense/GQA,
 * Qwen3 QK-norm, MLA and Qwen3.5 attention, Mamba, dense or routed-expert
 * FFN, local), 0 when callers must stay sequential (Nemotron-H, Q2_0
 * Qwen3.5, --remote-layers). The states come from run_state_alloc_model(). */
int transformer_forward_multi_supported(const TransformerWeights *w, const MoEConfig *mc);

/* 1 when a speculated step's rejected draft rows can be undone: a model
 * without recurrent state (their KV is written over), or Qwen3.5/3.6 and
 * Qwen4 linear attention through the state's rollback record
 * (q35_rollback_arm, qwen35_rollback_settle). 0 for Mamba, Nemotron-H and
 * RWKV-7. */
int transformer_spec_rollback(const MoEConfig *mc);
/* transformer_forward_multi_supported's model check alone: under
 * --remote-layers, dist_prefill runs the local layer ranges batched. */
int transformer_rows_supported(const TransformerWeights *w, const MoEConfig *mc);

/* Nemotron-H prompt chunk: tokens at positions pos..pos+n_tokens-1 of the
 * single sequence in s (pos must be the next position s holds), the last
 * row's logits into logits_out when not NULL. n_tokens <= the rows its
 * state was allocated for (NEMOTRON_PREFILL_ROWS). */
TernaryError transformer_forward_nemotron_rows(const int *tokens, int pos, int n_tokens,
                                               const Config *cfg, const TransformerWeights *w,
                                               RunState *s, ThreadPool *tp, float *logits_out);
/* As above; all_rows != 0 writes every row's logits ([n_tokens][vocab]). */
TernaryError transformer_forward_nemotron_rows_ex(const int *tokens, int pos, int n_tokens, int all_rows,
                                                  const Config *cfg, const TransformerWeights *w,
                                                  RunState *s, ThreadPool *tp, float *logits_out);

/* One decoder layer in place on s->x (attention + FFN, or Mamba block).
 * Returns TN_OK, or ffn_forward()'s error. */
TernaryError transformer_layer_forward(RunState *s, const TransformerWeights *w,
                                       const Config *cfg, const MoEConfig *mc, int layer,
                                       int pos, ThreadPool *tp);

/* SpecBatchScratch.tap_out's columns of layer l from the rows' x
 * [n_tokens][dim] as layer l is about to read it; a no-op without tap_out.
 * The batched forward passes call it; Qwen4's passes the hc streams' mean
 * in x. */
void forward_taps(SpecBatchScratch *sb, int l, int n_tokens, int dim);

#endif /* TN_FORWARD_H */

