#ifndef TN_MOE_EXPERTS_H
#define TN_MOE_EXPERTS_H

/*
 * moe_experts — fused routed + shared expert FFN for one token (2026-10-21).
 *
 * Replaces the per-layer sequence "gate batch → up batch → SiLU×up →
 * down batch → saxpy per expert → shared gate/up → shared down → saxpy"
 * (6 thread-pool dispatches and 8 F32 scratch round-trips) with exactly two
 * dispatches, modelled on llama.cpp's ggml_compute_forward_mul_mat_id:
 *
 *   phase 1  rows of every selected expert's gate AND up matrix (plus the
 *            shared expert's) in one dispatch; each thread computes its rows'
 *            gate and up dots against the activation quantized ONCE, then
 *            applies act(gate) * up in place.
 *   (main)   each expert's hidden vector is quantized once for its down type
 *            (Q8K for K-quants, Q8_0 for Q5_0/Q5_1/Q8_0 — the integer dots
 *            of q8_0_act.c instead of the old F32-activation kernels).
 *   phase 2  one dispatch over the dim output rows; each thread owns a
 *            contiguous row range, computes dot(down_e[r], h_e) for every
 *            expert in use, then adds weight_e * dot into out[r] in pick
 *            order (no separate weighted-accumulate pass).
 *
 * Inactive experts cost nothing (only selected jobs are passed in). With
 * several rows (moe_experts_forward_rows, 2026-11-16) each expert in use
 * runs once for all the rows that picked it, so its weights are read once
 * per step instead of once per row.
 */

#include "math/matmul_q4k.h"
#include "threading/thread_pool.h"
#include <stdint.h>

/* A gate, up or down matrix of Q4_K experts the loader repacked into the x8
 * form (math/matmul_q4k_x8.h): rows / 8 groups of n_inner / 256
 * TnQ4KX8Block, expert after expert as the GGUF slab had them. Not a GGUF
 * type: the loader writes it into expert_w13/w2_quant_per_layer, so a
 * reader that knows only GGUF types refuses it. Every use of such an expert,
 * one row or many, runs the x8 kernels (tn_q4k_x8_unit), so a row's result
 * does not depend on what else is in the step. The x8 kernels and the GGUF
 * rows' row dots give the same bits (matmul_q4k.c's q4k_block_acc), so
 * whether a load repacks (the host's ISA, its room for the copies,
 * --expert-stream) changes speed and never a result. */
#define TN_MOE_TYPE_Q4K_X8 1001

typedef struct {
    const uint8_t *w_gate;   /* hdim rows x dim cols, type gate_type; NULL: not gated,
                                h = act(up x) (Nemotron-H's ReLU² experts) */
    const uint8_t *w_up;     /* hdim rows x dim cols, type up_type   */
    const uint8_t *w_down;   /* dim rows x hdim cols, type down_type */
    int   gate_type, up_type, down_type;   /* GGUFType values */
    int   hdim;
    float weight;            /* routing weight (1.0 for a shared expert) */
    /* GPT-OSS biases (2026-11-20), F32, NULL for every other model: added to
     * the gate and up dots (hdim each) and to the down output (dim), the
     * last before the routing weight. */
    const float *b_gate, *b_up, *b_down;
} TnMoEExpertJob;

/* 1 if a weight of GGUF type `type` with `n_inner` columns has a row-dot
 * kernel in this executor (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS:
 * n_inner % 256; Q5_0, Q5_1, Q8_0, MXFP4: n_inner % 32; F32, F16, BF16,
 * against unquantized activations: any n_inner). */
int moe_experts_type_ok(int type, int n_inner);

/* 1 if every matrix of `job` is supported for model width `dim`. */
int moe_experts_job_ok(const TnMoEExpertJob *job, int dim);

/*
 * Several rows at once (2026-11-16, ROADMAP 3.1). Row k picks n_pick
 * experts: pick[k * n_pick + p] indexes experts[] (a negative or
 * out-of-range pick is skipped) at weight weight[k * n_pick + p]. Then
 *
 *   out[k][0..dim) += sum_p weight[k][p] * down_e( act(gate_e x_k) * (up_e x_k) )
 *
 * with the sum taken pick by pick in pick order, so a row's result is the
 * same bits whatever other rows share the call. Each expert any row picked
 * runs once: its gate/up and down rows are read once and dotted against
 * every row that picked it. A shared expert is an experts[] entry every row
 * picks. Rows of x and out are x_stride and out_stride floats apart.
 */
typedef struct {
    float *out;
    const float *x;
    size_t out_stride, x_stride;
    int n_rows;
    const TnMoEExpertJob *experts;   /* weight fields unused */
    int n_experts;
    const int *pick;                 /* [n_rows][n_pick] */
    const float *weight;             /* [n_rows][n_pick] */
    int n_pick;
} TnMoERows;

/* The calls of moe_experts_forward_rows (and its variants) since start-up
 * whose down pass ran some Q6_K down matrix on the AMX tile unit (16 or more
 * uses of one expert on an AMX CPU; the same bits as the multi-vector row
 * dot it replaces), for tests to see that the tile unit ran. */
long long moe_experts_q6k_tile_passes(void);

/* All experts any row picks must satisfy moe_experts_job_ok(). Returns 0,
 * or -1 on bad arguments or allocation failure (out is then unchanged). Any
 * thread may call it: the scratch is per calling thread. */
int moe_experts_forward_rows(const TnMoERows *rows, int dim, int act_type, ThreadPool *tp);

/* moe_experts_forward_rows with Inkling 2's SITU activation on gated jobs:
 * h = beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb) (u bare when lb is
 * 0). Returns -1 also for beta <= 0 or lb < 0. */
int moe_experts_forward_rows_situ(const TnMoERows *rows, int dim, float beta, float linear_beta,
                                  ThreadPool *tp);

/*
 * One row: out[0..dim) += sum_j jobs[j].weight * down_j( act(gate_j x) * (up_j x) ).
 * act_type: 0 = SiLU, 1 = ReLU², 2 = GELU (tanh), 3 = GPT-OSS's clamped SwiGLU (Config.act_type).
 * All jobs must satisfy
 * moe_experts_job_ok(). Returns 0, or -1 on allocation failure (out is then
 * unchanged and the caller should fall back to the legacy path).
 * Any thread may call it: the scratch is per calling thread.
 */
int moe_experts_forward(float *out, const float *x,
                        const TnMoEExpertJob *jobs, int n_jobs,
                        int dim, int act_type, ThreadPool *tp);

/*
 * moe_experts_forward_rows with some picks' outputs computed elsewhere (the
 * MoE split's GPU cache, row 5-245). A pick whose expert e has ext_of[e]
 * set is not run here. Once the rows' Q8_K activations are in xq (each row
 * dim / 256 TnQ8KActBlock, written by this call), the call lists those
 * picks (expert ascending, then row) and calls launch(arg, &acts, n_ext,
 * expert, row), which starts the other side on them; it runs the other
 * picks on the pool, then calls wait(arg), which returns their down
 * outputs ([n_ext][dim] in the list's order, before the weight and
 * b_down). Every row's sum is then taken pick by pick in pick order with
 * the external outputs in their places: out gets the bits
 * moe_experts_forward_rows gives when the external outputs equal the
 * executor's own. dim must be a multiple of 256. Returns 0, or -1 (out
 * unchanged) on bad arguments, allocation failure, an external expert
 * whose gate or up type does not read Q8_K activations, a launch that
 * returns non-zero, or a NULL from wait; wait is called whenever launch
 * returned 0. NB: launch and wait run inside the call and must not call
 * the executor on the same thread (moe_experts_forward_rows and its kin,
 * moe_expert_reference): its scratch is per thread.
 *
 * An external job with Q8_0 gate, up and down (the MoE split's shared
 * expert, row 5-305: the last job of the table, after the routed experts)
 * reads the rows' Q8_0 activations instead (acts.x0: dim / 32
 * TnQ8_0ActBlock a row); acts.x0 is NULL when no external job reads them.
 */
typedef struct {
    const void *xq;   /* [n_rows] rows of xq_row bytes: the Q8_K activations */
    size_t      xq_row;
    const void *x0;   /* [n_rows] rows of x0_row bytes: the Q8_0 activations, or NULL */
    size_t      x0_row;
} TnMoEExtActs;
typedef struct {
    /* [n_experts] 1: the expert's picks are external. moe_ffn_forward_rows_ext
     * reads one entry past the routed experts, the shared expert's, only
     * when `shared` is set. */
    const unsigned char *ext_of;
    int  (*launch)(void *arg, const TnMoEExtActs *acts, int n_ext, const int *expert,
                   const int *row);
    const float *(*wait)(void *arg);
    void        *arg;
    int          shared;   /* ext_of has the shared expert's entry (moe_ffn_forward_rows_ext) */
} TnMoEExternal;
int moe_experts_forward_rows_ext(const TnMoERows *rows, int dim, int act_type, ThreadPool *tp,
                                 const TnMoEExternal *ext);

/*
 * One expert's down output for n rows of x (normed, [n][dim]) with the
 * kernels moe_experts_forward_rows runs a single pick on: y [n][dim]
 * (before the weight and b_down), and the rows' Q8_K activations in xq
 * ([n][dim / 256] TnQ8KActBlock), or for an all-Q8_0 job their Q8_0 ones
 * ([n][dim / 32] TnQ8_0ActBlock, as TnMoEExtActs.x0). The reference for a
 * device that reproduces this arithmetic. Returns 0, or -1 on bad
 * arguments or an expert whose gate/up type does not read Q8_K
 * activations and is not all Q8_0.
 */
int moe_expert_reference(const TnMoEExpertJob *job, const float *x, int n, int dim, int act_type,
                         void *xq, float *y);

#endif /* TN_MOE_EXPERTS_H */
