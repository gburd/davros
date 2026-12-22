#include "transformer/moe_router.h"
#include "core/moe_config.h"
#include "math/parallel_matmul.h"

#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <float.h>

/* --------------------------------------------------------------------------
 * Internal helpers
 * -------------------------------------------------------------------------- */

/**
 * Softmax in-place over a float array of length n.
 * Numerically stable: subtracts max before exp.
 *
 * DeepSeek-V2-Lite uses softmax gating (NOT sigmoid).
 * llama-model.cpp LLM_ARCH_DEEPSEEK2, n_layer==27: expert_gating_func defaults
 * to LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX when not set in GGUF metadata.
 * The SIGMOID case only applies to GLM-4.7 Lite (n_layer==47/48, vocab==154880).
 */
static void softmax_inplace(float *x, int n) {
    float max_val = -FLT_MAX;
    for (int i = 0; i < n; i++)
        if (x[i] > max_val) max_val = x[i];

    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    if (sum > 0.0f) {
        float inv = 1.0f / sum;
        for (int i = 0; i < n; i++) x[i] *= inv;
    }
}

/**
 * Partial selection sort to find the top-k indices by descending value.
 * O(n*k) — acceptable because k is small (e.g. 6) and n ≤ 256.
 * Returns indices in descending score order.
 */
static void top_k_select(const float *scores, int n, int k,
                          int *out_indices) {
    /* Track which indices have been selected already (on the stack: the
     * router runs on every device thread). n <= MOE_MAX_EXPERTS: checked by
     * moe_config_read and moe_config_from_gguf. */
    unsigned char visited[MOE_MAX_EXPERTS];
    if (n <= 0 || n > MOE_MAX_EXPERTS) n = 0;   /* also tells gcc the memset's bound */
    memset(visited, 0, (size_t)n);

    for (int pick = 0; pick < k; pick++) {
        int   best_idx = -1;
        float best_val = -FLT_MAX;
        for (int i = 0; i < n; i++) {
            if (!visited[i] && scores[i] > best_val) {
                best_val = scores[i];
                best_idx = i;
            }
        }
        out_indices[pick] = best_idx;
        if (best_idx >= 0) visited[best_idx] = 1;
    }
}

/* Group-limited routing (llama.cpp build_moe_ffn, after DeepSeek-V3's
 * modeling_deepseek.py): the n_expert experts form n_groups groups of
 * consecutive experts; a group scores the sum of its two best entries of
 * sel; every expert outside the n_used best groups gets -inf, so the top-k
 * that follows picks only from those groups. A group of one expert scores
 * that expert alone. Ties keep the lower group, as the top-k does. */
static void mask_expert_groups(float *sel, int n_expert, int n_groups, int n_used) {
    if (n_groups <= 1 || n_used <= 0 || n_used >= n_groups || n_expert % n_groups != 0) return;
    const int per = n_expert / n_groups;
    float score[MOE_MAX_EXPERTS];
    int keep[MOE_MAX_EXPERTS];
    for (int g = 0; g < n_groups; g++) {
        float a = -FLT_MAX, b = -FLT_MAX;
        for (int i = 0; i < per; i++) {
            float v = sel[g * per + i];
            if (v > a) { b = a; a = v; }
            else if (v > b) b = v;
        }
        score[g] = per > 1 ? a + b : a;
    }
    top_k_select(score, n_groups, n_used, keep);
    unsigned char on[MOE_MAX_EXPERTS] = { 0 };
    for (int i = 0; i < n_used; i++) if (keep[i] >= 0) on[keep[i]] = 1;
    for (int g = 0; g < n_groups; g++)
        if (!on[g])
            for (int i = 0; i < per; i++) sel[g * per + i] = -INFINITY;
}

/* --------------------------------------------------------------------------
 * Public API
 * -------------------------------------------------------------------------- */

void moe_router_forward(float       *expert_scores,
                        int         *selected_experts,
                        float       *selected_scores,
                        const float *x,
                        const float *gate_w,
                        int          dim,
                        int          num_experts,
                        int          top_k,
                        ThreadPool  *tp) {
    moe_router_forward_opts(expert_scores, selected_experts, selected_scores,
                            x, gate_w, dim, num_experts, top_k, NULL, tp);
}

/* 2026-10-21: gating / renormalization / scale from MoEConfig, matching
 * llama.cpp build_moe_ffn() (probs -> top-k -> get_rows -> norm -> scale). */
void moe_router_forward_opts(float       *expert_scores,
                             int         *selected_experts,
                             float       *selected_scores,
                             const float *x,
                             const float *gate_w,
                             int          dim,
                             int          num_experts,
                             int          top_k,
                             const MoERouterOpts *opts,
                             ThreadPool  *tp) {
    /* Step 1: gate_logits[e] = dot(x, gate_w_row[e])
     *
     * gate_w is F32 [num_experts × dim] — the tensor ffn_gate_inp.weight.
     * Gate is tiny: 2048×64 — parallel_matmul handles threading internally.
     */
    parallel_matmul_float32(expert_scores, x, gate_w, dim, num_experts, tp);
    moe_router_select(expert_scores, selected_experts, selected_scores, num_experts, top_k, opts);
}

/* One sparsemixer pick (PhiMoE): the largest logit not yet taken, and its
 * weight, the softmax over the logits l not taken with
 * (best - l) / max(|l|, best) <= 2 * eps (transformers' mask: |l| clamped
 * below at best). The second pick's mask divides by the original logits, as
 * there. */
static void sparsemixer_pick(const float *logits, const int *taken, int n, float eps,
                             int *pick, float *weight) {
    int best = -1;
    for (int e = 0; e < n; e++)
        if (!taken[e] && (best < 0 || logits[e] > logits[best])) best = e;
    *pick = best;
    *weight = 0.0f;
    if (best < 0) return;
    const float top = logits[best];
    double sum = 0.0;
    for (int e = 0; e < n; e++) {
        if (taken[e]) continue;
        const float factor = fabsf(logits[e]) > top ? fabsf(logits[e]) : top;
        if ((top - logits[e]) / factor > 2.0f * eps) continue;
        sum += exp((double)(logits[e] - top));
    }
    *weight = (float)(1.0 / sum);
}

/* PhiMoE's routing (MOE_GATING_SPARSEMIXER) over raw logits: top-2, each
 * pick weighted on its own (moe_config.h). */
static void sparsemixer_select(const float *logits, int n, int *sel, float *w) {
    int taken[MOE_MAX_EXPERTS] = { 0 };
    for (int i = 0; i < 2; i++) {
        sparsemixer_pick(logits, taken, n, MOE_SPARSEMIXER_JITTER_EPS, &sel[i], &w[i]);
        if (sel[i] >= 0) taken[sel[i]] = 1;
    }
}

static TN_THREAD_LOCAL MoERouteFix *s_fix;

void moe_route_fix_set(MoERouteFix *f) { s_fix = f; }
MoERouteFix *moe_route_fix_get(void) { return s_fix; }
void moe_route_fix_layer(int layer) {
    if (!s_fix) return;
    s_fix->layer = layer;
    s_fix->row = s_fix->row0;
}

/* How far a top-k choice is from a tie: the k-th pick's score less the best
 * score not picked, over the range of the finite scores (1 when every
 * expert is picked or the scores are flat). Experts a group mask set to
 * -inf take no part. */
static float route_margin(const float *scores, int n, int k, const int *sel) {
    unsigned char in[MOE_MAX_EXPERTS] = { 0 };
    float lo = FLT_MAX, hi = -FLT_MAX, rest = -FLT_MAX;
    if (k <= 0 || k >= n || n > MOE_MAX_EXPERTS || sel[k - 1] < 0) return 1.0f;
    for (int i = 0; i < k; i++)
        if (sel[i] >= 0) in[sel[i]] = 1;
    for (int e = 0; e < n; e++) {
        if (!isfinite(scores[e])) continue;
        if (scores[e] < lo) lo = scores[e];
        if (scores[e] > hi) hi = scores[e];
        if (!in[e] && scores[e] > rest) rest = scores[e];
    }
    if (rest == -FLT_MAX || hi <= lo) return 1.0f;
    return (scores[sel[k - 1]] - rest) / (hi - lo);
}

/* The top-k choice under the thread's fixed-routing context: free,
 * recorded (RECORD), or the kept ids with the free choice counted against
 * them (REPLAY). The slot is the context's (layer, row); each call takes
 * the next row. */
static void route_choose(const float *scores, int num_experts, int top_k, int *selected) {
    MoERouteFix *f = s_fix;
    const long long slot = f ? (long long)f->layer * f->rows_total + f->row : -1;
    const int fixed = f && f->mode != MOE_ROUTE_FREE && f->top_k == top_k && f->row >= 0 &&
                      f->row < f->rows_total && slot >= 0 && slot < f->n_slots;
    if (f) f->row++;
    int *kept = fixed ? f->ids + slot * top_k : NULL;
    top_k_select(scores, num_experts, top_k, selected);
    if (!fixed) return;
    if (f->mode == MOE_ROUTE_RECORD) {
        memcpy(kept, selected, (size_t)top_k * sizeof(int));
        if (f->margin) f->margin[slot] = route_margin(scores, num_experts, top_k, selected);
        return;
    }
    for (int i = 0; i < top_k; i++) {
        int in = 0;
        for (int j = 0; j < top_k; j++) in |= selected[i] == kept[j];
        f->differ += !in;
    }
    f->chosen += top_k;
    memcpy(selected, kept, (size_t)top_k * sizeof(int));
}

void moe_router_select(float *expert_scores, int *selected_experts, float *selected_scores,
                       int num_experts, int top_k, const MoERouterOpts *opts) {
    const int gating = (opts && opts->gating_func) ? opts->gating_func : MOE_GATING_SOFTMAX;
    if (gating == MOE_GATING_SPARSEMIXER && top_k == 2) {
        sparsemixer_select(expert_scores, num_experts, selected_experts, selected_scores);
        return;
    }
    if (opts && opts->logit_bias)
        for (int e = 0; e < num_experts; e++) expert_scores[e] += opts->logit_bias[e];
    /* Step 2: Softmax — convert raw logits to probabilities.
     * DeepSeek-V2-Lite (n_layer=27) defaults to softmax gating.
     * Ref: llama-model.cpp LLM_ARCH_DEEPSEEK2 → SOFTMAX when GGUF has no gating key.
     */
    if (gating == MOE_GATING_SIGMOID) {
        for (int e = 0; e < num_experts; e++)
            expert_scores[e] = 1.0f / (1.0f + expf(-expert_scores[e]));
    } else if (gating == MOE_GATING_SOFTMAX_WEIGHT || gating == MOE_GATING_LLAMA4) {
        /* raw logits: the softmax (sigmoid for Llama 4) is over the selected ones, below */
    } else {
        softmax_inplace(expert_scores, num_experts);
    }

    /* Step 3: Top-k selection, on the biased probabilities when there is a
     * selection bias (llama.cpp build_moe_ffn's selection_probs), within
     * the best expert groups when the model has groups. */
    const int grouped = opts && opts->n_groups > 1;
    if (((opts && opts->sel_bias) || grouped) && num_experts > 0) {
        float biased[MOE_MAX_EXPERTS];
        for (int e = 0; e < num_experts; e++)
            biased[e] = expert_scores[e] + (opts->sel_bias ? opts->sel_bias[e] : 0.0f);
        if (grouped) mask_expert_groups(biased, num_experts, opts->n_groups, opts->n_group_used);
        route_choose(biased, num_experts, top_k, selected_experts);
    } else {
        route_choose(expert_scores, num_experts, top_k, selected_experts);
    }

    /* Step 4: Copy softmax scores for selected experts (no renormalisation —
     * DeepSeek norm_topk_prob=false uses raw softmax probabilities). */
    for (int i = 0; i < top_k; i++) {
        int e = selected_experts[i];
        selected_scores[i] = (e >= 0) ? expert_scores[e] : 0.0f;
    }

    if (gating == MOE_GATING_SOFTMAX_WEIGHT) softmax_inplace(selected_scores, top_k);
    if (gating == MOE_GATING_LLAMA4)
        for (int i = 0; i < top_k; i++)
            selected_scores[i] = 1.0f / (1.0f + expf(-selected_scores[i]));

    /* Step 5: optional renormalization (Qwen3-MoE norm_topk_prob) — the
     * sum is clamped like llama.cpp (smallest normal fp16) — then scale. */
    if (opts && opts->norm_weights) {
        float sum = 0.0f;
        for (int i = 0; i < top_k; i++) sum += selected_scores[i];
        if (sum < 6.103515625e-5f) sum = 6.103515625e-5f;
        for (int i = 0; i < top_k; i++) selected_scores[i] /= sum;
    }
    if (opts && opts->weights_scale != 0.0f && opts->weights_scale != 1.0f) {
        for (int i = 0; i < top_k; i++) selected_scores[i] *= opts->weights_scale;
    }
}
