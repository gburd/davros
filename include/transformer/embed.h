#ifndef TN_EMBED_H
#define TN_EMBED_H

/*
 * embed — one text's embedding vector from a loaded model (2026-11-20).
 *
 * An encoder (bert, nomic-bert: Config.is_encoder) runs encoder_embed() on
 * the text's tokens (WordPiece adds [CLS] and [SEP], as llama.cpp's
 * tokenizer with add_special does). A decoder with a pooling type
 * (Qwen3-Embedding: "last") runs the causal forward pass over the tokens
 * and pools its final-norm hidden states. The vector is L2-normalized, as
 * llama.cpp's server returns /v1/embeddings (embd_normalize 2).
 */

#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer.h"
#include "transformer/encoder.h"

/* 1 when the model can produce embeddings (an encoder, or a pooling type). */
int embed_supported(const Config *cfg, const TransformerWeights *w);

/* Token ids of text as the embedding forward pass takes them, into ids
 * (cap entries). Returns the count, or -1. */
int embed_tokenize(const Config *cfg, Tokenizer *tok, const char *text, size_t len, int *ids, int cap);

/* Polled between a decoder's passes and inside an encoder's (from the
 * thread pool's threads too: it must be thread-safe); nonzero stops the
 * embedding. */
typedef int (*EmbedAbortFn)(void *arg);

/* The embedding of ids[0..n) into out (cfg->dim floats), L2-normalized.
 * s is the decoder's RunState (unused for encoders); its KV is overwritten.
 * aborted (may be NULL) is polled between the decoder's 128-row passes and
 * between an encoder's layers and attention blocks.
 * Returns TN_OK, TN_ERR_INVALID_ARGS (empty, too long for the context, or
 * aborted) or TN_ERR_OOM / TN_ERR_UNSUPPORTED. */
TernaryError embed_ids(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                       RunState *s, const int *ids, int n, float *out, ThreadPool *tp,
                       EmbedAbortFn aborted, void *abort_arg);

/* A decoder embedding pooled from n rows by the batch core (gp->pool_out:
 * the sum of the rows' final-norm hidden states for a mean, else the one
 * row), finished as embed_ids finishes it: divided by n for a mean, then
 * L2-normalized. */
void embed_pool_finish(const Config *cfg, float *v, int n);

/* embed_ids of n inputs (ids[i][0..lens[i])) into out + i * cfg->dim. An
 * encoder runs up to 64 inputs of up to 4096 rows in total through one
 * pass, each attending only to itself; a decoder runs them one by one.
 * dev (NULL: the CPU) runs an encoder's layers (EncRun.dev). */
TernaryError embed_ids_batch(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                             RunState *s, const int *const *ids, const int *lens, int n, float *out,
                             ThreadPool *tp, EmbedAbortFn aborted, void *abort_arg, const EncDevice *dev);

/* 1 when the model is a causal reranker this build runs (Qwen3-Reranker:
 * a decoder with a rank head, TransformerWeights.rank, on the rows path). */
int embed_rank_decoder_supported(const Config *cfg, const TransformerWeights *w,
                                 const MoEConfig *mc);

/* A causal reranker's scores of one sequence ids[0..n) into out
 * (w->rank->n_out floats; out[0] is the rerank score): the causal pass,
 * the last row's final-norm hidden state, then the rank head
 * (rank_head_out). s's KV is overwritten; aborted as in embed_ids.
 * Returns TN_OK, TN_ERR_INVALID_ARGS (not a causal reranker, empty, or
 * aborted), TN_ERR_UNSUPPORTED (longer than s holds) or TN_ERR_OOM. */
TernaryError embed_rank_decoder(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                                RunState *s, const int *ids, int n, float *out, ThreadPool *tp,
                                EmbedAbortFn aborted, void *abort_arg);

/* A causal reranker's scores (as embed_rank_decoder) from x, the last row's
 * final-norm hidden state (cfg->dim floats) the batch core pooled. */
void embed_rank_finish(const TransformerWeights *w, const float *x, float *out, ThreadPool *tp);

#endif /* TN_EMBED_H */
