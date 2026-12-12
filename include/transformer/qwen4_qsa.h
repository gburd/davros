#ifndef TN_QWEN4_QSA_H
#define TN_QWEN4_QSA_H
/*
 * qwen4_qsa.h: Qwen4's sparse attention (QSA), as llama.cpp 279ba5e94
 * builds it (src/models/qwen4exp.cpp build_qsa_sel and
 * llama-memory-hybrid-idx.cpp set_input_kpool).
 *
 * Each full-attention layer has an indexer: a key projection to one raw key
 * of qsa_dim per cell, and a query projection to qsa_heads heads of
 * qsa_dim, RMS-normed with q_norm and rotated at the query's position. The
 * cells form blocks of qsa_ratio in sequence order. A complete block b
 * (cells ratio * b .. ratio * b + ratio - 1) is scored by one pooled key:
 * the mean of its raw keys, RMS-normed with k_norm and rotated at the
 * block's first cell. A query at pos sees the (pos + 1) / ratio complete
 * blocks before it and scores each as
 *
 *     sum over heads h of max(q_h . pooled_b, 0) / sqrt(qsa_dim)
 *
 * It attends to the qsa_top_k / ratio best blocks plus the incomplete
 * tail, the (pos + 1) % ratio newest cells. While every complete block
 * fits that budget, all are picked and the attention is the dense causal
 * one, which then runs unchanged.
 *
 * The raw keys stay per position and the pooled keys per block, in the
 * state (RunState.q4_qsa, qwen4_qsa_floats per state): a row rewrites only
 * its own position, and the row that completes a block pools it, so draft
 * rows a verifier rejects leave nothing to undo. Ties between equal block
 * scores go to the earlier block.
 */

#include "core/config.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "threading/thread_pool.h"

#include <stddef.h>

/* One layer's indexer tensors (Qwen4Weights.qsa): the projections
 * [qsa_heads * qsa_dim][dim] and [qsa_dim][dim], and the norm gammas
 * [qsa_dim] (F32). k_proj NULL: the layer has no indexer. */
typedef struct Qwen4Indexer {
    tn_i8 *q_proj, *k_proj;
    int q_type, k_type;
    const float *q_norm, *k_norm;
} Qwen4Indexer;

/* Floats of one state's indexer keys at max_seq positions (0 without an
 * indexer, mc->qsa_ratio 0). */
size_t qwen4_qsa_floats(const Config *cfg, const MoEConfig *mc, int max_seq);

/* Bytes one position adds to a state's indexer keys, rounded up (the KV
 * sizers' share; 0 without an indexer). */
size_t qwen4_qsa_bytes_per_pos(const Config *cfg, const MoEConfig *mc);

/* Stores k_raw [qsa_dim], the indexer's raw key of the row at pos, in s's
 * layer `layer`, and pools the block it completes, if any (k_norm,
 * eps, the state's rotary table). */
void qwen4_qsa_store(RunState *s, const MoEConfig *mc, const Qwen4Indexer *ix, int layer,
                     const float *k_raw, int pos, float eps);

/* The cells a query at pos attends to in s's layer `layer`, ascending, in
 * sel (room for qsa_top_k + qsa_ratio - 1); q is its normed and rotated
 * query [qsa_heads][qsa_dim] and scratch holds 2 * (pos + 1) / ratio
 * floats. Returns the count, or 0 when every complete block fits the
 * budget: the query then sees all of [0, pos]. */
int qwen4_qsa_pick(const RunState *s, const MoEConfig *mc, int layer, const float *q, int pos,
                   float *scratch, int *sel);

/* The indexer of layer `layer` over n rows (row k of states[k] at
 * pos_arr[k], rows of one state in position order; xb [n][dim] their block
 * inputs): every row's raw key is stored, then each row's cells picked.
 * sel[k] gets row k's cells and n_sel[k] their count (0: dense), the lists
 * in a buffer of this thread's that the next call reuses. Returns
 * TN_ERR_OOM when its scratch cannot be had. */
TernaryError qwen4_qsa_rows(RunState *const *states, const int *pos_arr, int n, const float *xb,
                            const Qwen4Indexer *ix, const Config *cfg, const MoEConfig *mc,
                            int layer, const int **sel, int *n_sel, ThreadPool *tp);

#endif /* TN_QWEN4_QSA_H */
