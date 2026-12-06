#ifndef TN_GEMMA3N_H
#define TN_GEMMA3N_H
/*
 * gemma3n.h: Gemma 3n's layer (2026-12-06), as llama.cpp's gemma3n.cpp
 * and transformers' Gemma3nTextDecoderLayer build it for the E2B and E4B
 * text models.
 *
 * Gemma 3n keeps n_altup residual streams per token (Config.altup_n, 4 in
 * every published file). Stream 0 is the "active" one: it is the x the
 * attention and the FFN read; the others are predicted and corrected
 * around it. Before layer 0, stream j >= 1 is altup_proj[j-1] times the
 * scaled embedding, rescaled to the embedding's RMS. Each layer then
 *
 *   1. predicts every stream from all of them, with coefficients from a
 *      router on stream 0 (AltUp's predict step);
 *   2. runs the predicted stream 0 through the attention and, beside it,
 *      LAuReL (a rank-r low-rank branch on the attention's normed input),
 *      averaged with the attention's residual over sqrt(2);
 *   3. runs the FFN, whose gate on the first layers keeps only values
 *      above mean + k * std (the gaussian top-k activation sparsity);
 *   4. corrects every stream by the FFN output's distance from the
 *      predicted stream 0 (AltUp's correct step), and adds the layer's
 *      per-layer embedding (gemma4.h's) to streams 1 and up.
 *
 * After the last layer the streams are merged back: stream j >= 1 through
 * altup_unembd_proj[j-1], rescaled to stream 0's RMS, then all n averaged.
 *
 * The attention, its post-norm, the FFN and its post-norm are the Gemma 4
 * paths (qwen3moe_attention.c, ffn.c); the layers that share an earlier
 * layer's KV are Config.kv_layers'.
 */
#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/platform.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"

/* The AltUp and LAuReL tensors. Each projection is a pointer and a
 * WEIGHT_TYPE_* (tensor_typed's zero-copy forms, or F32 decoded once).
 * The model-wide ones (proj, unembd) have altup_n - 1 entries, one per
 * stream past the first; the rest have one per layer. */
typedef struct Gemma3nWeights {
    int laurel_rank;              /* LAuReL's low rank (laurel_l's rows) */
    tn_i8 **proj, **unembd;       /* [altup_n - 1] altup_proj / altup_unembd_proj [dim][dim] */
    int *proj_type, *unembd_type;
    tn_i8 **router;               /* [n_layers] altup_router [altup_n][dim] */
    int *router_type;
    float **router_norm;          /* [n_layers] altup_router_norm [dim] */
    const float **predict_coef;   /* [n_layers] altup_predict_coef [altup_n^2][altup_n], F32 */
    const float **correct_coef;   /* [n_layers] altup_correct_coef [altup_n][altup_n], F32 */
    float **correct_scale;        /* [n_layers] altup_correct_scale [dim] */
    tn_i8 **laurel_l, **laurel_r; /* [n_layers] [rank][dim] and [dim][rank] */
    int *laurel_l_type, *laurel_r_type;
    float **laurel_norm;          /* [n_layers] laurel_post_norm [dim] */
} Gemma3nWeights;

/* Frees the tables (tensor data belongs to the mmap or the loader's store). */
void gemma3n_weights_free(Gemma3nWeights *g);

/*
 * The streams past the first of n rows, from their scaled embeddings x
 * ([n][dim]) into alt ([n][altup_n - 1][dim]): stream j is altup_proj[j-1]
 * times the row, rescaled to the row's RMS. Returns TN_OK or TN_ERR_OOM.
 */
TernaryError gemma3n_streams_begin(float *alt, const float *x, int n, const Config *cfg,
                                   const TransformerWeights *w, ThreadPool *tp);

/*
 * The merge after the last layer, in place on x ([n][dim], stream 0): x
 * becomes the mean of stream 0 and every other stream through its
 * altup_unembd_proj, each rescaled to stream 0's RMS. alt is used up (its
 * streams are overwritten). Returns TN_OK or TN_ERR_OOM.
 */
TernaryError gemma3n_streams_end(float *x, float *alt, int n, const Config *cfg,
                                 const TransformerWeights *w, ThreadPool *tp);

/*
 * Layer l for the one row of s (s->x is stream 0, alt its other streams,
 * ple as gemma4_ple_rows wrote it), at position pos. Returns TN_OK,
 * TN_ERR_OOM, or the FFN's error.
 */
TernaryError gemma3n_layer(RunState *s, float *alt, const float *ple, int l, int pos,
                           const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                           ThreadPool *tp);

/*
 * Layer l for the n rows of sb (sb->x is stream 0 of each, alt their other
 * streams), each row at its states[k] and pos_arr[k], as
 * attention_forward_multi takes them. Returns TN_OK, TN_ERR_OOM, or the
 * attention's or FFN's error.
 */
TernaryError gemma3n_layer_rows(RunState *const *states, const int *pos_arr,
                                SpecBatchScratch *sb, float *alt, const float *ple, int n, int l,
                                const Config *cfg, const TransformerWeights *w,
                                const MoEConfig *mc, ThreadPool *tp);

#endif /* TN_GEMMA3N_H */
