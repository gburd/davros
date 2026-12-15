#ifndef TN_QWEN4_H
#define TN_QWEN4_H
/*
 * qwen4.h: Qwen4 and Qwen3.8-Flash-Next (GGUF arch qwen4exp, 2026-12-09), as
 * llama.cpp's src/models/qwen4exp.cpp (279ba5e94) builds the text model.
 *
 * The layers are Qwen3.5-MoE's: Gated DeltaNet with every fourth layer full
 * gated attention, each followed by routed experts and a sigmoid-gated
 * shared expert (qwen35_attention.c, moe_ffn.c). Three parts are new.
 *
 * Hyper-connections replace every layer norm. Each token keeps hc residual
 * streams of dim floats (hc_count, 4), all equal to the embedding before
 * layer 0. A mixer in front of the token mixer and another in front of the
 * MoE read the streams: each stream is RMS-normed with its own gamma, the
 * hc * dim vector goes through a low-rank pair (down to hc_low_rank, SiLU,
 * up to hc * dim) whose sigmoid gates it element-wise, and the block input
 * is the mean of the gated streams. The down projection carries hc more
 * rows, the injection weights; after the block, stream s gains
 * 2 sigmoid(inject_s) times the block's output. A last mixer, without an
 * injection, takes the streams to the head's input: there is no output
 * norm.
 *
 * The n-gram embedding (PLE, one layer) adds, before that layer's mixer,
 * a value computed from 16 rows of a 10M x 16 row table, picked by hashing
 * the token and its two predecessors (2- and 3-grams; an EOS or the start
 * of the sequence cuts the window). The rows go through a key and a value
 * projection; a per-stream gate from the key and the normed streams scales
 * the value, and a depthwise causal conv (dilation ngram_size) of the
 * normed gated value adds on top. The conv keeps a short per-sequence
 * history, as the Gated DeltaNet's conv does.
 *
 * The attention indexer (QSA, transformer/qwen4_qsa.h) picks, per query,
 * the indexer.top_k / compress_ratio best blocks of compress_ratio cells
 * plus the incomplete tail. While the visible cells fit that budget every
 * complete block is picked, and the attention is the dense causal one,
 * which then runs unchanged. The MTP block ships in a separate file and is
 * not read.
 *
 * Speculative decoding undoes rejected draft rows through the state's
 * rollback record: qwen35_rollback_settle for the layers, and
 * qwen4_rollback_settle for the n-gram embedding.
 */

#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/platform.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"

#include <stdint.h>

#define Q4_MAX_PLE_HEADS 32   /* (ngram_size - 1) * heads_per_ngram */
#define Q4_MAX_NGRAM      8

/* One hyper-connection mixer: the per-stream norm gammas [hc * dim] (F32,
 * the converter's 1 + w), the down projection with the injection rows after
 * it ([low_rank + hc][hc * dim]; the head mixer has low_rank rows only) and
 * the up projection [hc * dim][low_rank]. */
typedef struct {
    const float *norm;
    tn_i8 *down;
    int down_type;
    tn_i8 *up;
    int up_type;
} Qwen4Mixer;

/* The model's hyper-connection and n-gram embedding tensors and constants
 * (owned by TransformerWeights.q4; data belongs to the mmap or the loader's
 * store). */
typedef struct Qwen4Weights {
    int hc, low_rank;              /* hyper_connection.count, .low_rank */
    Qwen4Mixer *attn, *ffn;        /* [n_layers] */
    Qwen4Mixer head;
    /* The n-gram embedding: its layer (-1 when the file has none), the hash
     * constants and the shared table (row_dim values a row, IQ4_NL or any
     * type gguf_dequant decodes). */
    int ple_layer;
    int ngram, per_gram, n_heads, row_dim, conv_k, eos;
    uint64_t mult[Q4_MAX_NGRAM];
    uint64_t head_off[Q4_MAX_PLE_HEADS], head_vocab[Q4_MAX_PLE_HEADS];
    const uint8_t *table;
    int table_type;
    size_t table_row_bytes;
    uint64_t table_rows;
    tn_i8 *key, *value;            /* [hc * dim][n_heads * row_dim], [dim][n_heads * row_dim] */
    int key_type, value_type;
    const float *norm_key, *norm_query, *norm_conv;   /* [hc * dim] */
    float *conv;                   /* [hc * dim][conv_k], F32 */
    /* An MTP block's model (gguf_qwen4_mtp_view): the input projection of
     * [enorm(embedding) | hnorm(trunk stream)] per stream, [dim][2 * dim],
     * and the two norms (hnorm one RMS over all hc * dim values). NULL for
     * a trunk. */
    tn_i8 *mtp_eh;
    int mtp_eh_type;
    const float *mtp_enorm, *mtp_hnorm;   /* [dim], [hc * dim] */
    /* The sparse attention's indexer per layer (qwen4_qsa.h); a layer
     * without one (k_proj NULL) attends densely. NULL: no layer has one. */
    struct Qwen4Indexer *qsa;      /* [n_layers] */
} Qwen4Weights;

void qwen4_weights_free(Qwen4Weights *q);

/* The n-gram embedding's table rows of token tok (n_heads of them) after
 * the tokens prev[0] (the one before), prev[1], ...; -1 for none. ctx[0]
 * is the token, ctx[j] the token j back, cut to EOS at the first EOS or
 * missing predecessor (llama.cpp set_input). Inline: the GPU modules hash
 * the rows on the host side of a step too. */
static inline void qwen4_ngram_rows(uint64_t *rows, int tok, const int *prev,
                                    const Qwen4Weights *q) {
    int64_t ctx[Q4_MAX_NGRAM];
    ctx[0] = tok;
    int cut = 0;
    for (int j = 1; j < q->ngram; j++) {
        const int t = cut ? -1 : prev[j - 1];
        cut = cut || t < 0 || t == q->eos;
        ctx[j] = cut ? q->eos : t;
    }
    for (int n = 2; n <= q->ngram; n++) {
        uint64_t mixed = (uint64_t)ctx[0] * q->mult[0];
        for (int j = 1; j < n; j++) mixed ^= (uint64_t)ctx[j] * q->mult[j];
        const int base = (n - 2) * q->per_gram;
        for (int g = 0; g < q->per_gram; g++) {
            const int h = base + g;
            rows[h] = mixed % q->head_vocab[h] + q->head_off[h];
        }
    }
}

/* The rows' hidden states through layers [0, n_layers) and the head's
 * mixer: sb->x [n][dim] holds the rows' embeddings on entry and the head's
 * input on return (sb->xb and sb->xb2 are scratch). Row k is token
 * tokens[k] of states[k] at pos_arr[k]; rows of one state come in position
 * order. Each state keeps the n-gram embedding's predecessor tokens
 * (RunState.q4_prev) and conv history (q4_hist, (conv_k - 1) * ngram rows
 * of hc * dim), made on first use and cleared at position 0. An injected
 * embedding (no token) is refused: the n-gram rows need the token. */
TernaryError qwen4_forward_rows(const int *tokens, RunState *const *states, const int *pos_arr,
                                int n, SpecBatchScratch *sb, const Config *cfg,
                                const TransformerWeights *w, const MoEConfig *mc,
                                ThreadPool *tp);

/* qwen4_forward_rows for one token of s, its embedding in s->x on entry
 * and the head's input there on return. */
TernaryError qwen4_forward_one(RunState *s, int token, int pos, const Config *cfg,
                               const TransformerWeights *w, const MoEConfig *mc, ThreadPool *tp);

/* Qwen4's MTP block (a one-layer model from gguf_qwen4_mtp_view) over n
 * rows: row k is token tokens[k] at pos_arr[k] of states[k] (the block's
 * own KV), paired with h_in's row k, [n][hc * dim], the hc streams the
 * trunk (sb->hc_res_out) or the block's previous draft step left for the
 * row before. h_out gets the block's streams of each row (the next draft
 * step's h_in), and sb->x [n][dim] the head's input. The block's input is
 * eh_proj of [enorm(embedding) | hnorm(h)_s] per stream, hnorm one RMS
 * over all hc * dim values (llama.cpp qwen4exp.cpp graph_mtp). */
TernaryError qwen4_mtp_rows(const int *tokens, const float *h_in, float *h_out,
                            RunState *const *states, const int *pos_arr, int n,
                            SpecBatchScratch *sb, const Config *cfg, const TransformerWeights *w,
                            const MoEConfig *mc, ThreadPool *tp);

/* Gives s's rollback record (q35_rollback_reserve) the n-gram embedding's
 * part: its history and predecessors before the draft rows, and each draft
 * row's token and conv sample, recorded as ple_apply runs them. A no-op
 * when the record has it or the model has no n-gram embedding. */
TernaryError qwen4_rollback_reserve(RunState *s, const Qwen4Weights *q, const Config *cfg);

/* The n-gram embedding's history and predecessors after the first `keep`
 * of s's armed draft rows, as running only those rows leaves them; a no-op
 * without that part. qwen35_rollback_settle calls it. */
void qwen4_rollback_settle(RunState *s, int keep);

#endif /* TN_QWEN4_H */
