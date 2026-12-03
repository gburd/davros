#ifndef TN_MAMBA_H
#define TN_MAMBA_H

/*
 * mamba.h — Phase 22-SSM: Mamba (selective state-space) blocks.
 *
 * GGUF arch "mamba" (llama.cpp naming: ssm_in / ssm_conv1d / ssm_x / ssm_dt /
 * ssm_a / ssm_d / ssm_out, attn_norm, output_norm; tied embeddings when no
 * output.weight). Each block:
 *   h = RMSNorm(x);  [u | z] = W_in h
 *   u = SiLU(causal_conv1d(u))          (per-channel, kernel d_conv, rolling state)
 *   [dt_r | B | C] = W_x u;  dt = softplus(W_dt dt_r + b_dt)
 *   s = s * exp(dt * A) + dt * B * u;   y = s·C + D * u     (per channel, d_state)
 *   x += W_out (y * SiLU(z))
 * Shapes and hyper-parameters come from GGUF metadata (mamba.ssm.*), never
 * literals. Projections reuse tn_dense_matmul_dispatch, so every weight
 * format the dense path supports works here too.
 *
 * Recurrent: state lives in RunState.mamba and is reset when position 0 is
 * processed. Features that rewind positions (prefix cache, prompt store,
 * speculative decoding) are disabled via moe_is_recurrent().
 */

#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/platform.h"
#include "core/run_state.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"

typedef struct MambaWeights {
    int     n_layers;
    float **norm;      /* [L] dim, F32 */
    tn_i8 **in_proj;   int *in_type;   /* dim -> 2*d_inner */
    float **conv_w;    /* [L] d_inner * d_conv, F32 (taps contiguous per channel) */
    float **conv_b;    /* [L] d_inner, F32 */
    tn_i8 **x_proj;    int *x_type;    /* d_inner -> dt_rank + 2*d_state */
    tn_i8 **dt_proj;   int *dt_type;   /* dt_rank -> d_inner */
    float **dt_b;      /* [L] d_inner, F32 */
    float **A;         /* [L] d_inner * d_state, F32 (already -exp(A_log)) */
    float **D;         /* [L] d_inner, F32 */
    tn_i8 **out_proj;  int *out_type;  /* d_inner -> dim */
} MambaWeights;

typedef struct MambaState {
    int    n_layers, d_inner, d_state, d_conv, dt_rank;
    float *conv_state; /* [L][d_inner][d_conv-1] */
    float *ssm_state;  /* [L][d_inner][d_state]  */
    float *xz, *xc, *xdb, *dt, *y;  /* per-token scratch */
} MambaState;

/* Allocates zeroed per-layer pointer arrays (tensors are filled by the GGUF loader). */
TernaryError mamba_weights_alloc(MambaWeights **out, int n_layers);
void         mamba_weights_free(MambaWeights *mw);

TernaryError mamba_state_alloc(MambaState **out, int n_layers, const MoEConfig *mc);
void         mamba_state_free(MambaState *ms);
void         mamba_state_reset(MambaState *ms);

/*
 * One Mamba block, in place on x[dim] (residual included). `xb`/`xb2` are
 * dim-sized scratch. Resets this layer's recurrent state when pos == 0.
 */
void mamba_block_forward(float *x, float *xb, float *xb2, MambaState *ms,
                         const MambaWeights *mw, const Config *cfg, const MoEConfig *mc,
                         int layer, int pos, ThreadPool *tp);

/*
 * One Mamba block for n_rows rows of sb->x in place (2026-11-17): row k
 * belongs to states[k] (its ->mamba) at position pos_arr[k]. Rows of one
 * state must be consecutive positions in order (a prefill chunk); rows of
 * different states are separate sequences decoding together. The in, x, dt
 * and out projections run once over all rows; the conv and the scan run per
 * channel with the rows in order, so each state's recurrence sees its
 * positions in order. A row at position 0 clears its state's layer first.
 * Uses sb->xb and sb->xb2. With Q8_0 or F32 projections a row gets
 * mamba_block_forward()'s bits; F16 projections take the batched F16
 * kernel, whose sums round differently from the one-row kernel's.
 */
TernaryError mamba_block_forward_rows(SpecBatchScratch *sb, RunState *const *states,
                                      const int *pos_arr, int n_rows, const MambaWeights *mw,
                                      const Config *cfg, int layer, ThreadPool *tp);

/*
 * The Mamba-1 mixer of a hybrid stack's layer (Jamba, transformer/
 * nemotron_h.h), 2026-12-03: mamba_block_forward's block without the norm
 * and the residual add, over runs of rows, each run consecutive positions
 * of one sequence on its own state, as mamba2_forward_runs. Jamba's
 * optional RMSNorms on dt, B and C (ssm_dt_norm, ssm_b_norm, ssm_c_norm,
 * llama.cpp build_mamba_layer) run when the layer has them.
 */
typedef struct {
    int d_inner, d_state, d_conv, dt_rank;
    float norm_eps;            /* the dt/B/C norms' epsilon */
} Mamba1Shape;

typedef struct {
    const tn_i8 *in_proj, *x_proj, *dt_proj, *out_proj;
    int in_type, x_type, dt_type, out_type;            /* WEIGHT_TYPE_* */
    const float *conv_w, *conv_b;   /* [d_inner][d_conv], [d_inner] or NULL */
    const float *dt_b, *A, *D;      /* [d_inner], [d_inner][d_state], [d_inner] */
    const float *dt_norm, *b_norm, *c_norm;   /* [dt_rank], [d_state], [d_state], or NULL */
} Mamba1Layer;

/* Rows [r0, r0 + n) and the state they advance: conv [d_inner][d_conv - 1],
 * ssm [d_inner][d_state]. */
typedef struct {
    int    r0, n;
    float *conv_state, *ssm_state;
} Mamba1Run;

/* Floats of one layer's state. */
static inline long long mamba1_conv_state_len(const Mamba1Shape *sh) {
    return (long long)sh->d_inner * (sh->d_conv > 1 ? sh->d_conv - 1 : 1);
}
static inline long long mamba1_ssm_state_len(const Mamba1Shape *sh) {
    return (long long)sh->d_inner * sh->d_state;
}

/* out[r] = the mixer's output for row r of xn ([n_rows][dim], already
 * normed). A run starting at position 0 is the caller's to reset. Returns
 * TN_OK or TN_ERR_OOM. */
TernaryError mamba1_forward_runs(float *out, const float *xn, int n_rows, int dim,
                                 const Mamba1Layer *L, const Mamba1Shape *sh,
                                 const Mamba1Run *runs, int n_runs, ThreadPool *tp);

#endif /* TN_MAMBA_H */
