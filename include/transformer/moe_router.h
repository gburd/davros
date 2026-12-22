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

/*
 * Fixed routing (2026-12-04, ROADMAP 5.17's routing-fixed measurement, as
 * LookAtMyQuant's FixedRouting): a measurement records each row's top-k
 * expert ids in a reference pass, then, in a pass with one tensor
 * quantized, makes every row choose those experts again. Only the choice
 * is fixed: the weights still come from that pass's own router logits,
 * gathered at the kept ids and normalized as the model does, so a
 * tensor's effect on the mix among the chosen experts stays in its cost.
 * REPLAY also counts, per row, the experts this pass's own router would
 * have chosen that the kept set lacks (LookAtMyQuant's same_choices, from
 * the same pass instead of a separate free one). The context is per
 * thread, set by --fit-measure around its own passes and by tests that
 * read the CPU's choice; every other path sees none.
 */
enum { MOE_ROUTE_FREE = 0, MOE_ROUTE_RECORD, MOE_ROUTE_REPLAY };
typedef struct {
    int mode;            /* MOE_ROUTE_* */
    int top_k;
    int *ids;            /* [n_slots][top_k]: kept ids, slot = layer * rows_total + row */
    long long rows_total;
    long long n_slots;
    long long row0;      /* the measurement's row of the current batch's first row */
    int layer;           /* the current layer (moe_route_fix_layer) */
    long long row;       /* the next row's index within the layer */
    long long differ, chosen;   /* REPLAY: would-be picks not in the kept set, and all picks */
    float *margin;       /* RECORD, when not NULL: [n_slots], route_margin() of each slot */
} MoERouteFix;

/* The calling thread's context (NULL: free routing). A pass calls
 * moe_route_fix_layer() once per layer before that layer's per-row
 * moe_router_select() calls (the rows path, or ffn.c's per-row fallback),
 * which then take rows row0, row0 + 1, ... of that layer. */
void moe_route_fix_set(MoERouteFix *f);
MoERouteFix *moe_route_fix_get(void);
void moe_route_fix_layer(int layer);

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
