#ifndef TN_MOE_ROUTER_H
#define TN_MOE_ROUTER_H

#include "core/platform.h"
#include "threading/thread_pool.h"

/**
 * moe_router_forward — The MoE "gate": selects top-k experts for a token.
 *
 * Steps:
 *  1. gate_logits[e] = dot(x, gate_w[e])  for each expert e
 *     (a tiny dim × num_experts matmul — 2048×64 F32 gate weights)
 *  2. Softmax over gate_logits (standard competition between experts).
 *     DeepSeek-V2-Lite uses softmax (NOT sigmoid). Sigmoid only applies
 *     to GLM-4.7 Lite. Ref: llama-model.cpp LLM_ARCH_DEEPSEEK2 default.
 *  3. Top-k selection: find the k largest sigmoid scores.
 *
 * @param expert_scores     Output buffer [num_experts] — softmax probs (full).
 * @param selected_experts  Output buffer [top_k]        — chosen expert indices.
 * @param selected_scores   Output buffer [top_k]        — softmax scores for chosen experts.
 * @param x                 Current hidden state [dim].
 * @param gate_w            Gate weight matrix, F32 [num_experts × dim].
 * @param dim               Hidden dimension.
 * @param num_experts       Total number of experts.
 * @param top_k             How many experts to activate.
 * @param tp                Thread pool (may be NULL for sequential).
 */
/* Router weighting options (see MoEConfig). NULL = DeepSeek-V2-Lite
 * defaults: softmax gating, no renormalization, no scale. */
typedef struct {
    int   gating_func;    /* MOE_GATING_SOFTMAX / MOE_GATING_SIGMOID */
    int   norm_weights;   /* renormalize the selected weights to sum to 1 */
    float weights_scale;  /* 0 or 1 = no-op */
    /* Expert selection bias (DeepSeek-V3, Nemotron-H exp_probs_b), added to
     * the gating probabilities for the top-k choice only; the weights stay
     * the unbiased probabilities. NULL = none. */
    const float *sel_bias;
    /* Router bias added to the logits before gating (GPT-OSS
     * ffn_gate_inp.bias). NULL = none. */
    const float *logit_bias;
    /* Group-limited routing (DeepSeek-V3 n_group / topk_group): the experts
     * form n_groups equal groups, each scored by the sum of its two best
     * (biased) probabilities; only the n_group_used best groups take part
     * in the top-k. n_groups <= 1 = no groups. */
    int n_groups, n_group_used;
} MoERouterOpts;

void moe_router_forward_opts(float       *expert_scores,
                             int         *selected_experts,
                             float       *selected_scores,
                             const float *x,
                             const float *gate_w,
                             int          dim,
                             int          num_experts,
                             int          top_k,
                             const MoERouterOpts *opts,
                             ThreadPool  *tp);

/* Steps 2-5 of moe_router_forward_opts on router logits already in
 * expert_scores (replaced by the gating probabilities): top-k, then the
 * optional renormalization and scale. For callers that run the router
 * matmul for several rows at once. */
void moe_router_select(float *expert_scores, int *selected_experts, float *selected_scores,
                       int num_experts, int top_k, const MoERouterOpts *opts);

void moe_router_forward(float       *expert_scores,
                        int         *selected_experts,
                        float       *selected_scores,
                        const float *x,
                        const float *gate_w,
                        int          dim,
                        int          num_experts,
                        int          top_k,
                        ThreadPool  *tp);

#endif /* TN_MOE_ROUTER_H */
