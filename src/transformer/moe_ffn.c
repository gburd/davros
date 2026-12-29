#include "transformer/moe_ffn.h"
#include "core/log.h"
#include "transformer/moe_router.h"
#include "transformer/moe_experts.h"
#include "transformer/moe_stream.h"
#include "math/parallel_matmul.h"
#include "math/matmul_q4k.h"
#include "math/matmul_q2k.h"
#include "math/matmul_q5_1.h"
#include "math/matmul_q5_0.h"
#include "math/matmul_q8_0.h"
#include "math/simd_dispatch.h"
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "core/debug.h"
#include "core/step_timing.h"
#include "memory/aligned_alloc.h"   /* tn_size_mul* */
#include "memory/thread_buf.h"
#include "memory/mapped_file.h"
#include "transformer/forward.h"
#include "math/batched_matmul.h"

#include <xtc_sync.h>
#include <stdatomic.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>

/* Maximum experts supported without heap allocation (stack-allocated buffers) */
#define MOE_MAX_EXPERTS_STACK MOE_MAX_EXPERTS

/* Maximum expert hidden dim supported on stack (for score & index buffers only,
 * not for the FFN output — that uses RunState's hb/hb2 which are heap-allocated) */
#define MOE_SCORE_BUF_SIZE    MOE_MAX_EXPERTS_STACK

/* The scratch of one call (decoded expert weights, the batched path's
 * per-expert outputs, xb as Q8K) lives in the RunState (s->moe_*), so
 * forward passes on two RunStates can run at once. */

/* One expert weight matrix decoded to F32 into s->moe_dequant. */
static float *dequant_expert_weight(RunState *s,
        const tn_i8 *raw, int quant_type, size_t n_elems) {
    size_t bytes;
    if (tn_size_mul_overflow(n_elems, sizeof(float), &bytes)) return NULL;
    float *buf = (float *)run_state_scratch(&s->moe_dequant, bytes);
    if (!buf) return NULL;
    /* 2026-11-10: every expert type the loader accepts (quant_bytes_for_elems
     * in gguf_loader.c) has a decoder; F16, BF16, Q4_0, Q4_1, Q8_1, Q8_K and
     * IQ* except IQ4_NL used to be read as if they were F32. */
    if (gguf_dequant(buf, raw, quant_type, n_elems) != 0) return NULL;
    return buf;
}

/* P4: Compute raw byte size of a quantized weight tensor.
 * Used to pass the correct length to mapped_file_willneed(). */
static size_t quant_tensor_bytes(int quant_type, size_t n_elems) {
    if (quant_type == TN_MOE_TYPE_Q4K_X8) quant_type = GGUF_TYPE_Q4_K;   /* the same bytes */
    float bpe = gguf_type_bpe((GGUFType)quant_type);   /* block bytes / block elems */
    return (size_t)((double)n_elems * (bpe > 0.0f ? bpe : 4.0f));
}

/* P4: Ask for all selected expert weight pages right after
 * routing (before the FFN loop) so the OS can page-in experts 1..top_k-1
 * while we compute expert 0. This amortises mmap cold-page-fault latency. */
static void prefetch_expert_weights(
        const TransformerWeights *w,
        int layer, const int *selected, int top_k,
        size_t w13_bytes, size_t w2_bytes) {
    for (int i = 0; i < top_k; i++) {
        int e = selected[i];
        if (e < 0) continue;
        if (w->moe_w1 && w->moe_w1[layer] && w->moe_w1[layer][e])
            mapped_file_willneed(w->moe_w1[layer][e], w13_bytes);
        if (w->moe_w3 && w->moe_w3[layer] && w->moe_w3[layer][e])
            mapped_file_willneed(w->moe_w3[layer][e], w13_bytes);
        if (w->moe_w2 && w->moe_w2[layer] && w->moe_w2[layer][e])
            mapped_file_willneed(w->moe_w2[layer][e], w2_bytes);
    }
}


/* Expert hit counts, [n_layers][n_experts], shared by every thread that
 * runs a MoE forward pass: relaxed atomic increments, so the summary sums
 * them all. The table is published through an atomic pointer (-std=c99: no
 * _Atomic(T *)); reset allocates it under track_mu(). */
typedef struct {
    int n_layers, n_experts;
    atomic_uint hits[];
} ExpertHits;

static atomic_uintptr_t g_track;   /* ExpertHits *, or 0 */
/* Serializes reset and free (rare, at generation start and exit) on any
 * thread: a libxtc amutex parks a fiber caller and blocks a plain thread. */
#define TRACK_MUTEX_SLOT 0u
static xtc_amutex_t *track_mu(void) { return xtc_amutex_static(TRACK_MUTEX_SLOT); }

static ExpertHits *expert_hits(void) {
    return (ExpertHits *)atomic_load_explicit(&g_track, memory_order_acquire);
}

void moe_expert_count_hit(int layer, int e) {
    ExpertHits *h = expert_hits();
    if (h && layer < h->n_layers && e >= 0 && e < h->n_experts)
        atomic_fetch_add_explicit(&h->hits[(size_t)layer * h->n_experts + e], 1u,
                                  memory_order_relaxed);
}

void moe_expert_tracking_reset(int n_layers, int num_experts) {
    if (n_layers <= 0 || num_experts <= 0) return;
    size_t n = (size_t)n_layers * (size_t)num_experts;
    (void)xtc_amutex_lock(track_mu(), -1);
    ExpertHits *h = expert_hits();
    if (!h || h->n_layers != n_layers || h->n_experts != num_experts) {
        /* NB: a table of another shape is freed here, which is safe while one
         * MoE model per process counts into it (a second model's reset would
         * race that model's forward passes). */
        ExpertHits *nh = (ExpertHits *)malloc(sizeof(ExpertHits) + n * sizeof(atomic_uint));
        if (nh) {
            nh->n_layers = n_layers;
            nh->n_experts = num_experts;
            for (size_t i = 0; i < n; i++) atomic_init(&nh->hits[i], 0u);
        }
        atomic_store_explicit(&g_track, (uintptr_t)nh, memory_order_release);
        free(h);
    } else {
        for (size_t i = 0; i < n; i++) atomic_store_explicit(&h->hits[i], 0u, memory_order_relaxed);
    }
    (void)xtc_amutex_unlock(track_mu());
}

void moe_expert_tracking_print(int n_layers, int num_experts) {
    ExpertHits *h = expert_hits();
    if (!h || n_layers <= 0 || num_experts <= 0) return;
    if (n_layers > h->n_layers) n_layers = h->n_layers;
    if (num_experts > h->n_experts) num_experts = h->n_experts;

    fprintf(stderr, "\n--- Expert Utilisation Summary (%d MoE layers × %d experts) ---\n",
           n_layers, num_experts);

    int total_unique_global = 0;
    uint32_t global_hits[MOE_MAX_EXPERTS_STACK] = {0};

    for (int l = 0; l < n_layers; l++) {
        atomic_uint *row = h->hits + (size_t)l * h->n_experts;
        int unique = 0;
        uint32_t total = 0;
        int top5[5] = {-1,-1,-1,-1,-1};
        uint32_t top5v[5] = {0};

        for (int e = 0; e < num_experts; e++) {
            uint32_t c = atomic_load_explicit(&row[e], memory_order_relaxed);
            if (c > 0) { unique++; global_hits[e] += c; }
            total += c;
            /* maintain top-5 */
            for (int k = 0; k < 5; k++) {
                if (c > top5v[k]) {
                    /* shift down */
                    for (int j = 4; j > k; j--) { top5[j]=top5[j-1]; top5v[j]=top5v[j-1]; }
                    top5[k] = e; top5v[k] = c; break;
                }
            }
        }

        fprintf(stderr, "  L%02d: %3d unique / %2d total  (invocations: %4u)  top:", l, unique,
                num_experts, total);
        for (int k = 0; k < 5 && top5[k] >= 0; k++) fprintf(stderr, " E%d(%u)", top5[k], top5v[k]);
        fprintf(stderr, "\n");
    }

    /* Global expert utilisation across all layers */
    int global_unique = 0;
    for (int e = 0; e < num_experts; e++) if (global_hits[e] > 0) global_unique++;
    fprintf(stderr, "  Global: %d / %d experts activated (%.1f%%)\n",
           global_unique, num_experts, 100.0f * global_unique / num_experts);
    (void)total_unique_global;
    fprintf(stderr, "---\n");
}

void moe_expert_tracking_free(void) {
    (void)xtc_amutex_lock(track_mu(), -1);
    free(expert_hits());
    atomic_store_explicit(&g_track, (uintptr_t)0, memory_order_release);
    (void)xtc_amutex_unlock(track_mu());
}

/* 2026-10-21: fused two-dispatch expert path (moe_experts.c). Builds one job
 * per selected routed expert (+ the shared expert) whose weight types have
 * integer row-dot kernels, and runs them all in two thread-pool dispatches.
 * Sets *routed_done / *shared_done for the parts it handled; anything it
 * cannot handle (ternary .bin experts, Q4_0/Q4_1 and IQ* but IQ2_XXS) stays on
 * the legacy path below. DAVROS_MOE_FUSED=0 forces the legacy path (A/B and
 * bisecting aid). */
/* Expert e's slice of a stacked [n_experts][n] bias of layer l (GPT-OSS),
 * or NULL when the model has none. */
static const float *expert_bias(float *const *b, int l, int e, int n) {
    return b && b[l] ? b[l] + (size_t)e * (size_t)n : NULL;
}

/* The router options of one layer: the model's gating, norm and scale,
 * the layer's selection bias (DeepSeek-V3 exp_probs_b) and router bias
 * (GPT-OSS), and the expert groups. */
/* The shared expert's weight for the normed row x: 1, or Qwen2-MoE's
 * sigmoid(moe_shared_gate . x) (llama.cpp qwen2moe.cpp). */
static float shared_expert_weight(const TransformerWeights *w, int layer, const float *x,
                                  int dim) {
    const float *g = w->moe_shared_gate ? w->moe_shared_gate[layer] : NULL;
    if (!g) return 1.0f;
    double d = 0.0;
    for (int i = 0; i < dim; i++) d += (double)g[i] * x[i];
    return (float)(1.0 / (1.0 + exp(-d)));
}

/* Rows from which a prompt step's routing (top-k and the shared expert's
 * gate, per row) is spread over the pool: a row costs a few microseconds
 * (Qwen4's 256 experts: 5 ms a layer for 512 rows on one thread). */
#define MOE_ROUTE_DISPATCH_ROWS 16

/* route_rows_task's arguments: forward_rows_impl's router logits, picks
 * and weights ([rows][n_pick]), and the normed rows the shared gate reads. */
typedef struct {
    float *logits;
    int *pick;
    float *wgt;
    const float *xb;
    const TransformerWeights *w;
    const MoERouterOpts *ropts;
    int layer, ne, top_k, n_pick, dim, shared;
} RouteRowsArgs;

/* Rows [start, end)'s top-k and weights, then the shared expert last with
 * its gate's weight (as in moe_fused_try). Each row reads and writes only
 * its own slots, so the rows may run on any threads. */
static void route_rows_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const RouteRowsArgs *a = (const RouteRowsArgs *)arg;
    for (int k = start; k < end; k++) {
        int *pk = a->pick + (size_t)k * a->n_pick;
        float *wk = a->wgt + (size_t)k * a->n_pick;
        moe_router_select(a->logits + (size_t)k * a->ne, pk, wk, a->ne, a->top_k, a->ropts);
        pk[a->top_k] = a->shared ? a->ne : -1;
        wk[a->top_k] = a->shared ? shared_expert_weight(a->w, a->layer,
                                                        a->xb + (size_t)k * a->dim, a->dim)
                                 : 1.0f;
    }
}

static MoERouterOpts layer_router_opts(const TransformerWeights *w, const MoEConfig *mc,
                                       int layer) {
    MoERouterOpts o = { mc->expert_gating_func, mc->expert_weights_norm,
                        mc->expert_weights_scale,
                        w->moe_probs_b ? w->moe_probs_b[layer] : NULL,
                        w->moe_gate_b ? w->moe_gate_b[layer] : NULL,
                        mc->n_expert_groups, mc->n_group_used };
    return o;
}

/* --expert-stream: the layer's picks pinned in the expert cache. Starts the
 * misses' reads, then (while they run) reads ahead the experts the next
 * layer's router would pick from this layer's input, when that is on, and
 * waits. refs[i] gets pick i's matrices; the caller releases them after the
 * experts ran. */
static void stream_acquire(const TransformerWeights *w, const Config *cfg, const MoEConfig *mc,
                           int layer, const int *picks, int n, const float *xb, ThreadPool *tp,
                           ExpertRef *refs) {
    ExpertCache *c = moe_stream_cache(w);
    (void)expert_cache_acquire(c, layer, picks, n, refs);
    if (moe_stream_prefetch_on(w) && layer + 1 < cfg->n_layers && moe_layer_is_moe(mc, layer + 1) &&
        w->moe_gate_w[layer + 1]) {
        /* The residual stream changes little from one layer to the next, so
         * the next router on this layer's normalized input names most of the
         * experts it will pick (Pre-gated MoE, AdapMoE). Only the first row:
         * a guess, not a promise. */
        const int ne = mc->num_experts, k = mc->num_experts_per_tok;
        float logits[MOE_MAX_EXPERTS], wsel[MOE_MAX_EXPERTS];
        int guess[MOE_MAX_EXPERTS];
        tn_matmul_f32_batch(logits, xb, (const float *)w->moe_gate_w[layer + 1], cfg->dim, ne, 1,
                            tp);
        const MoERouterOpts ro = layer_router_opts(w, mc, layer + 1);
        /* A guess, not a row: it must not take a fixed-routing row. */
        MoERouteFix *fix = moe_route_fix_get();
        moe_route_fix_set(NULL);
        moe_router_select(logits, guess, wsel, ne, k, &ro);
        moe_route_fix_set(fix);
        expert_cache_prefetch(c, layer + 1, guess, k);
    }
    expert_cache_wait(c, layer, picks, n, refs);
}

int moe_fused_enabled(void) {
    static atomic_int cached = -1;
    int v = atomic_load(&cached);
    if (v < 0) {
        const char *e = getenv("DAVROS_MOE_FUSED");
        v = (e && e[0] == '0') ? 0 : 1;
        atomic_store(&cached, v);
    }
    return v;
}

static void moe_fused_try(RunState *s, const TransformerWeights *w,
                          const Config *cfg, const MoEConfig *mc, int layer,
                          const int *selected, const float *scores, int top_k,
                          ThreadPool *tp, int *routed_done, int *shared_done) {
    *routed_done = 0;
    *shared_done = 0;
    if (!moe_fused_enabled()) return;
    const int dim = cfg->dim;
    TnMoEExpertJob jobs[MOE_SCORE_BUF_SIZE + 1];
    int nj = 0, routed = 0, shared = 0;
    /* --expert-stream: the picks come from the cache, pinned until the
     * experts have run. */
    const int streamed = moe_stream_cache(w) != NULL;
    ExpertRef refs[MOE_SCORE_BUF_SIZE];

    if (w->has_expert_quant) {
        int w13 = (w->expert_w13_quant_per_layer && w->expert_w13_quant_per_layer[layer])
                  ? w->expert_w13_quant_per_layer[layer] : w->expert_w13_quant_type;
        int w2  = (w->expert_w2_quant_per_layer && w->expert_w2_quant_per_layer[layer])
                  ? w->expert_w2_quant_per_layer[layer] : w->expert_w2_quant_type;
        TnMoEExpertJob probe = { (const uint8_t *)1, (const uint8_t *)1, (const uint8_t *)1,
                                 w13, w13, w2, mc->expert_hidden_dim, 0.0f, NULL, NULL, NULL };
        if (moe_experts_job_ok(&probe, dim)) {
            if (streamed) stream_acquire(w, cfg, mc, layer, selected, top_k, s->xb, tp, refs);
            for (int i = 0; i < top_k; i++) {
                int e = selected[i];
                if (e < 0 || e >= mc->num_experts) continue;
                const uint8_t *pg = streamed ? refs[i].p[0] : (const uint8_t *)w->moe_w1[layer][e];
                const uint8_t *pu = streamed ? refs[i].p[1] : (const uint8_t *)w->moe_w3[layer][e];
                const uint8_t *pd = streamed ? refs[i].p[2] : (const uint8_t *)w->moe_w2[layer][e];
                TnMoEExpertJob j = { pg, pu, pd,
                                     w13, w13, w2, mc->expert_hidden_dim, scores[i],
                                     expert_bias(w->moe_b1, layer, e, mc->expert_hidden_dim),
                                     expert_bias(w->moe_b3, layer, e, mc->expert_hidden_dim),
                                     expert_bias(w->moe_b2, layer, e, dim) };
                jobs[nj++] = j;
            }
            routed = 1;
        }
    }
    if (mc->n_shared_experts > 0 && w->moe_shared_w1 && w->moe_shared_w1[layer] &&
        w->shared_w1_type_per_layer && w->shared_w2_type_per_layer &&
        w->shared_w3_type_per_layer) {
        TnMoEExpertJob j = { (const uint8_t *)w->moe_shared_w1[layer],
                             (const uint8_t *)w->moe_shared_w3[layer],
                             (const uint8_t *)w->moe_shared_w2[layer],
                             w->shared_w1_type_per_layer[layer],
                             w->shared_w3_type_per_layer[layer],
                             w->shared_w2_type_per_layer[layer],
                             mc->shared_expert_hidden_dim,
                             shared_expert_weight(w, layer, s->xb, dim), NULL, NULL, NULL };
        if (moe_experts_job_ok(&j, dim)) { jobs[nj++] = j; shared = 1; }
    }
    if (nj == 0) return;
    const int frc = moe_experts_forward(s->xb2, s->xb, jobs, nj, dim, cfg->act_type, tp);
    if (routed && streamed) expert_cache_release(moe_stream_cache(w), refs, top_k);
    if (frc != 0) return;
    if (routed) {
        for (int i = 0; i < top_k; i++)
            if (selected[i] < mc->num_experts) moe_expert_count_hit(layer, selected[i]);
    }
    *routed_done = routed;
    *shared_done = shared;
}
/* ── Several rows at once (2026-11-16, ROADMAP 3.1) ─────────────────────── */

/* Router logits, picks, weights, the expert table and the prefetch marks of
 * one moe_ffn_forward_rows call, per dispatching thread. */
static TN_THREAD_LOCAL TnThreadBuf s_rows_buf;

/* The layer's routed experts as fused jobs in experts[0, num_experts), and
 * the shared expert, if any, at experts[num_experts]. Returns the number of
 * entries, or 0 when a matrix has no fused kernel (the caller then runs the
 * rows one at a time through moe_ffn_forward). */
static int rows_expert_table(TnMoEExpertJob *experts, const TransformerWeights *w,
                             const Config *cfg, const MoEConfig *mc, int layer) {
    const int dim = cfg->dim, ne = mc->num_experts;
    /* Llama 4 has no other path (weight_before_ffn): DAVROS_MOE_FUSED=0 does not apply. */
    if ((!moe_fused_enabled() && !mc->weight_before_ffn) || !w->has_expert_quant) return 0;
    int w13 = (w->expert_w13_quant_per_layer && w->expert_w13_quant_per_layer[layer])
              ? w->expert_w13_quant_per_layer[layer] : w->expert_w13_quant_type;
    int w2  = (w->expert_w2_quant_per_layer && w->expert_w2_quant_per_layer[layer])
              ? w->expert_w2_quant_per_layer[layer] : w->expert_w2_quant_type;
    for (int e = 0; e < ne; e++) {
        TnMoEExpertJob j = { (const uint8_t *)w->moe_w1[layer][e],
                             (const uint8_t *)w->moe_w3[layer][e],
                             (const uint8_t *)w->moe_w2[layer][e],
                             w13, w13, w2, mc->expert_hidden_dim, 1.0f,
                             expert_bias(w->moe_b1, layer, e, mc->expert_hidden_dim),
                             expert_bias(w->moe_b3, layer, e, mc->expert_hidden_dim),
                             expert_bias(w->moe_b2, layer, e, dim) };
        if (!moe_experts_job_ok(&j, dim)) return 0;
        experts[e] = j;
    }
    if (mc->n_shared_experts <= 0 || !w->moe_shared_w1 || !w->moe_shared_w1[layer]) return ne;
    /* shortcut: a shared expert without fused types (no per-layer type
     * arrays, or a type moe_experts has no dot for, e.g. Q4_0) sends the
     * whole layer row by row; add the dot to moe_experts if such a layer
     * shows up in a profile. */
    if (!w->shared_w1_type_per_layer || !w->shared_w2_type_per_layer ||
        !w->shared_w3_type_per_layer)
        return 0;
    TnMoEExpertJob sj = { (const uint8_t *)w->moe_shared_w1[layer],
                          (const uint8_t *)w->moe_shared_w3[layer],
                          (const uint8_t *)w->moe_shared_w2[layer],
                          w->shared_w1_type_per_layer[layer], w->shared_w3_type_per_layer[layer],
                          w->shared_w2_type_per_layer[layer], mc->shared_expert_hidden_dim, 1.0f,
                          NULL, NULL, NULL };
    if (!moe_experts_job_ok(&sj, dim)) return 0;
    experts[ne] = sj;
    return ne + 1;
}

/* Llama 4's experts (MoEConfig.weight_before_ffn; llama.cpp build_moe_ffn):
 * a routed pick runs its expert on weight * x and its output is added at
 * weight 1; the shared expert (the last pick) runs on x. Each (row, pick)
 * becomes a row of its own scaled input with that one pick, so the
 * executor still runs each expert once over all its uses; the outputs are
 * then summed per row in pick order. Into out ([n_rows][dim], zeroed by
 * the caller). */
static TN_THREAD_LOCAL TnThreadBuf s_wbf_buf;

static int rows_weight_before_ffn(float *out, const float *x, int n_rows,
                                  const TnMoEExpertJob *experts, int n_experts, const int *pick,
                                  const float *wgt, int n_pick, int dim, int act_type,
                                  ThreadPool *tp) {
    const size_t n_uses = (size_t)n_rows * (size_t)n_pick, d = (size_t)dim;
    float *xs = (float *)tn_thread_buf(&s_wbf_buf, n_uses * (2 * d + 1) * sizeof(float));
    if (!xs) return -1;
    float *ys = xs + n_uses * d;
    float *one = ys + n_uses * d;
    for (size_t u = 0; u < n_uses; u++) {
        const int routed = (int)(u % (size_t)n_pick) < n_pick - 1;
        const float sc = routed ? wgt[u] : 1.0f;
        const float *xr = x + (u / (size_t)n_pick) * d;
        for (size_t i = 0; i < d; i++) xs[u * d + i] = sc * xr[i];
        one[u] = 1.0f;
    }
    memset(ys, 0, n_uses * d * sizeof(float));
    TnMoERows r = { ys, xs, d, d, (int)n_uses, experts, n_experts, pick, one, 1 };
    if (moe_experts_forward_rows(&r, dim, act_type, tp) != 0) return -1;
    for (size_t u = 0; u < n_uses; u++) {
        float *o = out + (u / (size_t)n_pick) * d;
        tn_vec_add(o, o, ys + u * d, dim);
    }
    return 0;
}

int moe_ffn_rows_partial_ok(const TransformerWeights *w, const Config *cfg, const MoEConfig *mc,
                            int layer) {
    TnMoEExpertJob *experts = (TnMoEExpertJob *)malloc((size_t)(mc->num_experts + 1) *
                                                       sizeof(TnMoEExpertJob));
    int ok = experts && rows_expert_table(experts, w, cfg, mc, layer) > 0;
    free(experts);
    return ok;
}

/* moe_ffn_forward_rows_partial and _ext: skip's picks left out of the
 * sum, or ext's run by another side and summed here (at most one of the
 * two; both NULL: every pick here). */
static int forward_rows_impl(SpecBatchScratch *sb, int n_rows, const TransformerWeights *w,
                             const Config *cfg, const MoEConfig *mc, int layer, ThreadPool *tp,
                             const unsigned char *skip, int *picks, float *weights,
                             const TnMoEExternal *ext) {
    const int dim = cfg->dim, ne = mc->num_experts, top_k = mc->num_experts_per_tok;
    if (n_rows <= 0 || ne <= 0 || ne > MOE_MAX_EXPERTS || top_k <= 0 || top_k > ne) return -1;
    /* Llama 4 scales each pick's input by its weight: no external picks. */
    if (ext && mc->weight_before_ffn) return -1;

    if (layer == mc->first_k_dense_replace) mapped_file_fault_check();   /* once a pass */

    /* Step 1: scratch, carved from one per-thread buffer. */
    const int n_pick = top_k + 1;   /* + the shared expert, when there is one */
    const size_t nr = (size_t)n_rows;
    /* pick holds the picks, then the list of experts any row picked; the
     * cache's refs of those follow the used marks (8-byte aligned). */
    size_t f_logits = nr * (size_t)ne, f_wgt = nr * (size_t)n_pick,
           i_pick = nr * (size_t)n_pick + (size_t)ne;
    size_t bytes = (f_logits + f_wgt) * sizeof(float) + i_pick * sizeof(int) +
                   (size_t)(ne + 1) * sizeof(TnMoEExpertJob) + (size_t)ne + 8 +
                   (size_t)ne * sizeof(ExpertRef);
    unsigned char *buf = (unsigned char *)tn_thread_buf(&s_rows_buf, bytes);
    if (!buf) return -1;
    TnMoEExpertJob *experts = (TnMoEExpertJob *)buf;
    float *logits = (float *)(experts + ne + 1);
    float *wgt = logits + f_logits;
    int *pick = (int *)(wgt + f_wgt);
    unsigned char *used = (unsigned char *)(pick + i_pick);
    const int n_experts = rows_expert_table(experts, w, cfg, mc, layer);
    if (n_experts == 0) return -1;
    const int shared = n_experts > ne;

    /* Step 2: RMSNorm per row, then the router for all rows in one matmul
     * (the same dot per (row, expert) as the one-row router), top-k per row. */
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    /* Qwen4's hyper-connection mixer is the norm (qwen4.h). */
    if (w->q4) memcpy(sb->xb, sb->x, nr * (size_t)dim * sizeof(float));
    for (int k = 0; !w->q4 && k < n_rows; k++)
        transformer_norm(sb->xb + (size_t)k * dim, sb->x + (size_t)k * dim,
                         w->rms_ffn_weight[layer], w->ffn_norm_b ? w->ffn_norm_b[layer] : NULL,
                         dim, cfg);
    if (t_step) tn_step_timing_add(TN_STEP_13_PRE_FFN_RMSNORM, tn_step_timing_now_ns() - t_step);
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    tn_matmul_f32_batch(logits, sb->xb, (const float *)w->moe_gate_w[layer], dim, ne, n_rows, tp);
    const MoERouterOpts ropts = layer_router_opts(w, mc, layer);
    moe_route_fix_layer(layer);   /* --fit-measure's fixed routing; no-op otherwise */
    RouteRowsArgs ra = { logits, pick, wgt, sb->xb, w, &ropts, layer, ne, top_k, n_pick, dim,
                         shared };
    /* A fixed-routing context counts rows on this thread: route in order here. */
    if (tp && n_rows >= MOE_ROUTE_DISPATCH_ROWS && !moe_route_fix_get())
        threadpool_dispatch(tp, route_rows_task, &ra, n_rows);
    else
        route_rows_task(&ra, 0, 0, n_rows);
    memset(used, 0, (size_t)ne);
    for (int k = 0; k < n_rows; k++) {
        int *pk = pick + (size_t)k * n_pick;
        float *wk = wgt + (size_t)k * n_pick;
        for (int i = 0; i < top_k; i++) {
            if (picks) {
                picks[(size_t)k * top_k + i] = pk[i];
                weights[(size_t)k * top_k + i] = wk[i];
            }
            /* An expert the caller runs elsewhere: out of range here, so
             * the experts below skip it (moe_experts_forward_rows). */
            if (skip && pk[i] >= 0 && pk[i] < ne && skip[pk[i]]) pk[i] = -1 - pk[i];
            /* An external pick's weights are never read here. */
            if (pk[i] >= 0 && pk[i] < ne && !(ext && ext->ext_of[pk[i]])) used[pk[i]] = 1;
        }
    }
    if (t_step) tn_step_timing_add(TN_STEP_15_MOE_ROUTING, tn_step_timing_now_ns() - t_step);

    /* Step 3: page in every expert some row picked (or, with
     * --expert-stream, pin them in the cache and point their jobs at the
     * slots), then run each once over the rows that picked it, into xb2. */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    int n_used = 0;
    for (int e = 0; e < ne; e++)
        if (used[e]) pick[nr * (size_t)n_pick + (size_t)n_used++] = e;
    const int *used_list = pick + nr * (size_t)n_pick;
    ExpertRef *refs = (ExpertRef *)(used + ne + (size_t)(-(intptr_t)(used + ne) & 7));
    if (moe_stream_cache(w)) {
        stream_acquire(w, cfg, mc, layer, used_list, n_used, sb->xb, tp, refs);
        for (int i = 0; i < n_used; i++) {
            TnMoEExpertJob *j = &experts[used_list[i]];
            j->w_gate = refs[i].p[0];
            j->w_up = refs[i].p[1];
            j->w_down = refs[i].p[2];
        }
    } else {
        size_t w13_bytes = quant_tensor_bytes(experts[0].gate_type, (size_t)dim * mc->expert_hidden_dim);
        size_t w2_bytes  = quant_tensor_bytes(experts[0].down_type, (size_t)mc->expert_hidden_dim * dim);
        prefetch_expert_weights(w, layer, used_list, n_used, w13_bytes, w2_bytes);
    }
    memset(sb->xb2, 0, nr * (size_t)dim * sizeof(float));
    int frc;
    if (mc->weight_before_ffn) {
        frc = rows_weight_before_ffn(sb->xb2, sb->xb, n_rows, experts, n_experts, pick, wgt,
                                     n_pick, dim, cfg->act_type, tp);
    } else {
        TnMoERows r = { sb->xb2, sb->xb, (size_t)dim, (size_t)dim, n_rows, experts, n_experts,
                        pick, wgt, n_pick };
        if (ext) {
            /* The executor's table has the shared expert after the routed
             * ones: it runs here unless the caller hands it out too. */
            unsigned char ext_of[MOE_MAX_EXPERTS + 1];
            memcpy(ext_of, ext->ext_of, (size_t)ne);
            ext_of[ne] = shared && ext->shared ? ext->ext_of[ne] : 0;
            TnMoEExternal e2 = *ext;
            e2.ext_of = ext_of;
            frc = moe_experts_forward_rows_ext(&r, dim, cfg->act_type, tp, &e2);
        } else {
            frc = moe_experts_forward_rows(&r, dim, cfg->act_type, tp);
        }
    }
    if (moe_stream_cache(w)) expert_cache_release(moe_stream_cache(w), refs, n_used);
    if (frc != 0) return -1;
    for (int k = 0; k < n_rows; k++)
        for (int i = 0; i < top_k; i++) {
            int e = pick[(size_t)k * n_pick + i];
            if (e < 0) e = -1 - e;   /* a skipped pick still counts as a hit */
            if (e >= 0 && e < ne) moe_expert_count_hit(layer, e);
        }
    if (t_step) tn_step_timing_add(TN_STEP_16_MOE_ROUTED, tn_step_timing_now_ns() - t_step);

    /* Step 4: residual (Granite-MoE scales the block's output first). */
    if (cfg->residual_scale > 0.0f) tn_vec_scale(sb->xb2, cfg->residual_scale, n_rows * dim);
    if (w->q4) memcpy(sb->x, sb->xb2, nr * (size_t)dim * sizeof(float));
    else tn_vec_add(sb->x, sb->x, sb->xb2, n_rows * dim);
    return 0;
}

int moe_ffn_forward_rows(SpecBatchScratch *sb, int n_rows, const TransformerWeights *w,
                         const Config *cfg, const MoEConfig *mc, int layer, ThreadPool *tp) {
    return forward_rows_impl(sb, n_rows, w, cfg, mc, layer, tp, NULL, NULL, NULL, NULL);
}

int moe_ffn_forward_rows_partial(SpecBatchScratch *sb, int n_rows, const TransformerWeights *w,
                                 const Config *cfg, const MoEConfig *mc, int layer, ThreadPool *tp,
                                 const unsigned char *skip, int *picks, float *weights) {
    return forward_rows_impl(sb, n_rows, w, cfg, mc, layer, tp, skip, picks, weights, NULL);
}

int moe_ffn_forward_rows_ext(SpecBatchScratch *sb, int n_rows, const TransformerWeights *w,
                             const Config *cfg, const MoEConfig *mc, int layer, ThreadPool *tp,
                             const TnMoEExternal *ext, int *picks, float *weights) {
    if (!ext || !ext->ext_of) return -1;
    return forward_rows_impl(sb, n_rows, w, cfg, mc, layer, tp, NULL, picks, weights, ext);
}

int moe_ffn_expert_reference(const TransformerWeights *w, const Config *cfg, const MoEConfig *mc,
                             int layer, int expert, const float *x, int n, void *xq, float *y) {
    if (expert < 0 || expert > mc->num_experts || mc->weight_before_ffn) return -1;
    TnMoEExpertJob *experts = (TnMoEExpertJob *)malloc((size_t)(mc->num_experts + 1) *
                                                       sizeof(TnMoEExpertJob));
    int rc = -1;
    /* expert num_experts is the shared expert, the table's last job when the layer has one. */
    if (experts && rows_expert_table(experts, w, cfg, mc, layer) > expert) {
        TnMoEExpertJob job = experts[expert];
        job.b_down = NULL;   /* the output before the down bias, as the device gives it */
        rc = moe_expert_reference(&job, x, n, cfg->dim, cfg->act_type, xq, y);
    }
    free(experts);
    return rc;
}

/* Gate/up expert type of one layer. 2026-11-10: the batched Q4_K branch,
 * the Q8K pre-quantize and the prefetch used the model-wide type (first MoE
 * layer's), so a layer of another type was decoded as Q4_K. */
static int expert_w13_type(const TransformerWeights *w, int layer) {
    return (w->expert_w13_quant_per_layer && w->expert_w13_quant_per_layer[layer])
           ? w->expert_w13_quant_per_layer[layer] : w->expert_w13_quant_type;
}
/* -------------------------------------------------------------------------- */

TernaryError moe_ffn_forward(RunState              *s,
                             const TransformerWeights *w,
                             const Config          *cfg,
                             const MoEConfig       *mc,
                             int                    layer,
                             ThreadPool            *tp) {
    /* Llama 4 runs only on the fused executor's rows path: this token is a
     * one-row step over the state's own buffers. */
    if (mc->weight_before_ffn) {
        SpecBatchScratch one;
        memset(&one, 0, sizeof(one));
        one.n_tokens = 1;
        one.dim = cfg->dim;
        one.x = s->x;
        one.xb = s->xb;
        one.xb2 = s->xb2;
        if (moe_ffn_forward_rows(&one, 1, w, cfg, mc, layer, tp) == 0) return TN_OK;
        DLOG_ERROR("[moe] layer {}: the expert kernels refused this layer", layer);
        return TN_ERR_UNSUPPORTED;
    }
    int dim            = cfg->dim;
    int expert_hdim    = mc->expert_hidden_dim;
    int num_experts    = mc->num_experts;
    int top_k          = mc->num_experts_per_tok;

    /* Stack buffers for router outputs — tiny (≤512 floats / ints) */
    float expert_scores[MOE_SCORE_BUF_SIZE];
    int   selected_experts[MOE_SCORE_BUF_SIZE];
    float selected_scores[MOE_SCORE_BUF_SIZE];

    if (layer == mc->first_k_dense_replace) mapped_file_fault_check();   /* once a pass */

    /* ----------------------------------------------------------------
     * Step 1: RMSNorm  →  s->xb
     * Identical to the dense path; normalise s->x into s->xb.
     * ---------------------------------------------------------------- */
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    transformer_norm(s->xb, s->x, w->rms_ffn_weight[layer],
                     w->ffn_norm_b ? w->ffn_norm_b[layer] : NULL, dim, cfg);
    if (t_step) {
        tn_step_timing_add(TN_STEP_13_PRE_FFN_RMSNORM,
                           tn_step_timing_now_ns() - t_step);
    }
    DBG_DUMP(layer, "ffn_norm", s->xb, dim);

    /* ----------------------------------------------------------------
     * Step 2: Router — select top_k experts
     * Gate weight is w->moe_gate_w[layer] — F32 [num_experts × dim].
     * ---------------------------------------------------------------- */
    /* Dump raw router logits (pre-softmax) — only when tensor dump is active */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    if (g_dump_fp) {
        float raw_logits[MOE_SCORE_BUF_SIZE];
        parallel_matmul_float32(raw_logits, s->xb,
                                (const float *)w->moe_gate_w[layer], dim, num_experts, tp);
        DBG_DUMP(layer, "router_logits", raw_logits, num_experts);
    }

    /* Router computes gate matmul, gating, top-k (+ norm/scale) in one call */
    const MoERouterOpts ropts = layer_router_opts(w, mc, layer);
    moe_router_forward_opts(expert_scores,
                            selected_experts,
                            selected_scores,
                            s->xb,
                            (const float *)w->moe_gate_w[layer],
                            dim, num_experts, top_k, &ropts, tp);
    if (t_step) {
        tn_step_timing_add(TN_STEP_15_MOE_ROUTING,
                           tn_step_timing_now_ns() - t_step);
    }
    DBG_DUMP(layer, "ffn_moe_probs", expert_scores, num_experts);

    if (g_tn_verbose) {
        float xb_max = 0.0f;
        for (int ii = 0; ii < dim; ii++) { float a = s->xb[ii] < 0 ? -s->xb[ii] : s->xb[ii]; if (a > xb_max) xb_max = a; }
        char sel[512] = "";
        size_t at = 0;
        for (int ii = 0; ii < top_k && at < sizeof(sel); ii++)
            at += (size_t)snprintf(sel + at, sizeof(sel) - at, "%d(%.3f)%s", selected_experts[ii],
                                   selected_scores[ii], ii < top_k - 1 ? ", " : "");
        DLOG_DEBUG("[DBG] L{:02} router: xb_max_abs={:.4}  selected=[{}]", layer, xb_max, sel);
    }

    /* P4: Prefetch selected expert weight pages from mmap into OS page cache
     * immediately after routing. By the time expert 0's FFN finishes,
     * the OS will have page-faulted in experts 1..top_k-1's pages. */
    if (w->has_expert_quant && !moe_stream_cache(w)) {
        int w2_qtype = (w->expert_w2_quant_per_layer &&
                        w->expert_w2_quant_per_layer[layer])
                       ? w->expert_w2_quant_per_layer[layer]
                       : w->expert_w2_quant_type;
        size_t w13_bytes = quant_tensor_bytes(expert_w13_type(w, layer),
                                              (size_t)dim * expert_hdim);
        size_t w2_bytes  = quant_tensor_bytes(w2_qtype,
                                              (size_t)expert_hdim * dim);
        prefetch_expert_weights(w, layer, selected_experts, top_k,
                                w13_bytes, w2_bytes);
    }

    /* ----------------------------------------------------------------
     * Step 3: Accumulate expert outputs into s->xb2 (zeroed first)
     * For each selected expert: run SwiGLU FFN, scale, accumulate.
     * Reuses s->hb (gate after activation) and s->hb2 (up proj).
     * ---------------------------------------------------------------- */
    memset(s->xb2, 0, dim * sizeof(float));

    int routed_done = 0, shared_done = 0;
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    moe_fused_try(s, w, cfg, mc, layer, selected_experts, selected_scores, top_k,
                  tp, &routed_done, &shared_done);
    if (t_step && (routed_done || shared_done)) {
        tn_step_timing_add(TN_STEP_16_MOE_ROUTED, tn_step_timing_now_ns() - t_step);
    }

    /* P1: Pre-quantize s->xb to Q8K once — reused by all Q4K dispatches
     * (batched gate+up for routed experts, shared expert w1+w3). */
    int xb_n_blocks = dim / TN_Q8K_BLOCK;
    TnQ8KActBlock *xb_q8k = (TnQ8KActBlock *)run_state_scratch(
        &s->moe_xb_q8k, (size_t)xb_n_blocks * sizeof(TnQ8KActBlock));
    if (xb_q8k && !(routed_done && shared_done) && w->has_expert_quant &&
        (expert_w13_type(w, layer) == GGUF_TYPE_Q4_K ||
         (w->shared_w1_type_per_layer &&
          w->shared_w1_type_per_layer[layer] == GGUF_TYPE_Q4_K)))
        tn_quantize_q8k(xb_q8k, s->xb, xb_n_blocks);

    /* ----------------------------------------------------------------
     * Expert FFN — batched path for Q4K gate/up + Q5_1 down:
     *   3 threadpool dispatches per MoE layer (was top_k×3 = 18).
     *   Workers stay active across all expert rows in a single dispatch,
     *   eliminating spin-wait gaps between sequential per-expert calls.
     *
     * Fallback: sequential per-expert loop for ternary / non-Q4K types.
     * ---------------------------------------------------------------- */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    /* The batched Q4_K path's per-expert outputs; without them (OOM) the
     * sequential path below runs instead. */
    float *gate_buf = NULL, *up_buf = NULL, *down_buf = NULL;
    if (!routed_done && w->has_expert_quant && expert_w13_type(w, layer) == GGUF_TYPE_Q4_K) {
        size_t hbytes, dbytes;
        if (!tn_size_mul3((size_t)top_k, (size_t)expert_hdim, sizeof(float), &hbytes) &&
            !tn_size_mul3((size_t)top_k, (size_t)dim, sizeof(float), &dbytes)) {
            gate_buf = (float *)run_state_scratch(&s->moe_gate, hbytes);
            up_buf   = (float *)run_state_scratch(&s->moe_up, hbytes);
            down_buf = (float *)run_state_scratch(&s->moe_down, dbytes);
        }
    }
    if (routed_done) {
        /* handled by moe_fused_try() above */
    } else if (gate_buf && up_buf && down_buf) {

        int w2_qtype = (w->expert_w2_quant_per_layer &&
                        w->expert_w2_quant_per_layer[layer])
                       ? w->expert_w2_quant_per_layer[layer]
                       : w->expert_w2_quant_type;

        /* Build pointer arrays — one entry per valid selected expert */
        float         *gate_ptrs[MOE_SCORE_BUF_SIZE];
        float         *up_ptrs  [MOE_SCORE_BUF_SIZE];
        float         *down_ptrs[MOE_SCORE_BUF_SIZE];
        const uint8_t *w1_ptrs  [MOE_SCORE_BUF_SIZE];
        const uint8_t *w3_ptrs  [MOE_SCORE_BUF_SIZE];
        const uint8_t *w2_ptrs  [MOE_SCORE_BUF_SIZE];
        float          sel_sc   [MOE_SCORE_BUF_SIZE];
        int            valid_k  = 0;

        for (int i = 0; i < top_k; i++) {
            int e = selected_experts[i];
            if (e < 0 || e >= num_experts) continue;
            moe_expert_count_hit(layer, e);
            gate_ptrs[valid_k] = gate_buf + (size_t)valid_k * expert_hdim;
            up_ptrs  [valid_k] = up_buf   + (size_t)valid_k * expert_hdim;
            down_ptrs[valid_k] = down_buf + (size_t)valid_k * dim;
            w1_ptrs  [valid_k] = (const uint8_t *)w->moe_w1[layer][e];
            w3_ptrs  [valid_k] = (const uint8_t *)w->moe_w3[layer][e];
            w2_ptrs  [valid_k] = (const uint8_t *)w->moe_w2[layer][e];
            sel_sc   [valid_k] = selected_scores[i];
            valid_k++;
        }

        if (valid_k > 0) {
            int64_t ts_gate = 0, ts_up = 0, ts_silu = 0, ts_down = 0, ts_acc = 0;
            if (tn_step_timing_enabled()) ts_gate = tn_step_timing_now_ns();

            /* Dispatch 1: all gate projections (Q4K, pre-quantized xb) */
            if (xb_q8k)
                parallel_matmul_q4k_batch_preq((float * const *)gate_ptrs,
                                                xb_q8k,
                                                (const uint8_t * const *)w1_ptrs,
                                                dim, expert_hdim, valid_k, tp);
            else
                parallel_matmul_q4k_batch((float * const *)gate_ptrs, s->xb,
                                           (const uint8_t * const *)w1_ptrs,
                                           dim, expert_hdim, valid_k, tp);
            if (tn_step_timing_enabled()) { ts_up = tn_step_timing_now_ns(); }

            /* Dispatch 2: all up projections (Q4K, pre-quantized xb — no re-quantise) */
            if (xb_q8k)
                parallel_matmul_q4k_batch_preq((float * const *)up_ptrs,
                                                xb_q8k,
                                                (const uint8_t * const *)w3_ptrs,
                                                dim, expert_hdim, valid_k, tp);
            else
                parallel_matmul_q4k_batch((float * const *)up_ptrs, s->xb,
                                           (const uint8_t * const *)w3_ptrs,
                                           dim, expert_hdim, valid_k, tp);
            if (tn_step_timing_enabled()) { ts_silu = tn_step_timing_now_ns(); }

            /* SiLU + gate×up fusion (sequential, ~8K ops per expert) */
            for (int i = 0; i < valid_k; i++) {
                if (cfg->act_type == 1) tn_relu2(gate_ptrs[i], expert_hdim);
                else                    tn_silu(gate_ptrs[i], expert_hdim);
                tn_vec_mul(gate_ptrs[i], gate_ptrs[i], up_ptrs[i], expert_hdim);
            }
            if (tn_step_timing_enabled()) { ts_down = tn_step_timing_now_ns(); }

            /* Dispatch 3: all down projections (per-expert inputs) */
            if (w2_qtype == GGUF_TYPE_Q5_1) {
                parallel_matmul_q5_1_batch(down_ptrs, gate_ptrs,
                                            (const uint8_t * const *)w2_ptrs,
                                            expert_hdim, dim, valid_k, tp);
            } else if (w2_qtype == GGUF_TYPE_Q5_0) {
                parallel_matmul_q5_0_batch(down_ptrs, gate_ptrs,
                                            (const uint8_t * const *)w2_ptrs,
                                            expert_hdim, dim, valid_k, tp);
            } else if (w2_qtype == GGUF_TYPE_Q8_0) {
                parallel_matmul_q8_0_batch(down_ptrs, gate_ptrs,
                                            (const uint8_t * const *)w2_ptrs,
                                            expert_hdim, dim, valid_k, tp);
            } else if (w2_qtype == GGUF_TYPE_Q4_K) {
                /* Q4K down: sequential (input is per-expert, not shared) */
                for (int i = 0; i < valid_k; i++)
                    parallel_matmul_q4k(down_ptrs[i], gate_ptrs[i],
                                        w2_ptrs[i], expert_hdim, dim, tp);
            } else {
                /* Other types: dequant + F32 sequential */
                for (int i = 0; i < valid_k; i++) {
                    size_t n_el = (size_t)expert_hdim * dim;
                    float *fw = dequant_expert_weight(s,
                        w->moe_w2[layer][selected_experts[i]], w2_qtype, n_el);
                    if (fw) parallel_matmul_float32(down_ptrs[i], gate_ptrs[i],
                                                    fw, expert_hdim, dim, tp);
                }
            }

            if (tn_step_timing_enabled()) { ts_acc = tn_step_timing_now_ns(); }

            /* Weighted accumulate: xb2 += sel_sc[i] * down_ptrs[i] */
            for (int i = 0; i < valid_k; i++)
                tn_vec_saxpy(s->xb2, sel_sc[i], down_ptrs[i], dim);

            /* Print sub-timing for first 3 MoE calls (diagnostic only) */
            static atomic_int sub_timing_count;
            int sub_n = tn_step_timing_enabled() ? atomic_fetch_add(&sub_timing_count, 1) + 1 : 4;
            if (sub_n <= 3) {
                int64_t t_end = tn_step_timing_now_ns();
                DLOG_INFO(
                    "[sub-step16 #{}] gate={:.3}ms up={:.3}ms silu={:.3}ms down={:.3}ms acc={:.3}ms",
                    sub_n,
                    (ts_up   - ts_gate) * 1e-6,
                    (ts_silu - ts_up  ) * 1e-6,
                    (ts_down - ts_silu) * 1e-6,
                    (ts_acc  - ts_down) * 1e-6,
                    (t_end   - ts_acc ) * 1e-6);
            }
        }

    } else {
        /* Sequential fallback for ternary or non-Q4K expert weights */
        for (int i = 0; i < top_k; i++) {
            int   e   = selected_experts[i];
            float sc  = selected_scores[i];
            if (e < 0 || e >= num_experts) continue;

            moe_expert_count_hit(layer, e);

            if (w->has_expert_quant) {
                size_t w13_elems = (size_t)dim * (size_t)expert_hdim;
                size_t w2_elems  = (size_t)expert_hdim * (size_t)dim;

                /* Resolve per-layer w13 quant type (fixes mixed-type models like DASH variant) */
                int w13_qtype = (w->expert_w13_quant_per_layer &&
                                 w->expert_w13_quant_per_layer[layer])
                                ? w->expert_w13_quant_per_layer[layer]
                                : w->expert_w13_quant_type;

                /* P7: Fused Q2K matvec — dequant + dot in one pass, no intermediate
                 * float32 buffer.  Saves ~11.5 MB write + ~11.5 MB re-read vs old path. */
                if (w13_qtype == GGUF_TYPE_Q2_K) {
                    parallel_matvec_q2k(s->hb, s->xb,
                                        (const uint8_t *)w->moe_w1[layer][e],
                                        dim, expert_hdim, tp);
                    parallel_matvec_q2k(s->hb2, s->xb,
                                        (const uint8_t *)w->moe_w3[layer][e],
                                        dim, expert_hdim, tp);
                } else {
                    float *fw1 = dequant_expert_weight(s, w->moe_w1[layer][e],
                                                       w13_qtype, w13_elems);
                    if (fw1)
                        parallel_matmul_float32(s->hb, s->xb, fw1, dim, expert_hdim, tp);

                    float *fw3 = dequant_expert_weight(s, w->moe_w3[layer][e],
                                                       w13_qtype, w13_elems);
                    if (fw3)
                        parallel_matmul_float32(s->hb2, s->xb, fw3, dim, expert_hdim, tp);
                }

                if (cfg->act_type == 1) tn_relu2(s->hb, expert_hdim);
                else                    tn_silu(s->hb, expert_hdim);
                tn_vec_mul(s->hb, s->hb, s->hb2, expert_hdim);

                int w2_qtype = (w->expert_w2_quant_per_layer &&
                                w->expert_w2_quant_per_layer[layer])
                               ? w->expert_w2_quant_per_layer[layer]
                               : w->expert_w2_quant_type;
                if (w2_qtype == GGUF_TYPE_Q2_K) {
                    /* P7: fused Q2K down projection */
                    parallel_matvec_q2k(s->q, s->hb,
                                        (const uint8_t *)w->moe_w2[layer][e],
                                        expert_hdim, dim, tp);
                } else if (w2_qtype == GGUF_TYPE_Q4_K) {
                    parallel_matmul_q4k(s->q, s->hb,
                                        (const uint8_t *)w->moe_w2[layer][e],
                                        expert_hdim, dim, tp);
                } else if (w2_qtype == GGUF_TYPE_Q5_1) {
                    parallel_matmul_q5_1(s->q, s->hb,
                                         (const uint8_t *)w->moe_w2[layer][e],
                                         expert_hdim, dim, tp);
                } else {
                    float *fw2 = dequant_expert_weight(s, w->moe_w2[layer][e],
                                                       w2_qtype, w2_elems);
                    if (fw2)
                        parallel_matmul_float32(s->q, s->hb, fw2,
                                                expert_hdim, dim, tp);
                }
            } else {
                /* Ternary-packed weights (native .bin format) */
                parallel_ternary_matmul_packed(
                    s->hb, s->xb,
                    (const tn_u8 *)w->moe_w1[layer][e],
                    dim, expert_hdim, w->moe_s1[layer][e], tp);

                parallel_ternary_matmul_packed(
                    s->hb2, s->xb,
                    (const tn_u8 *)w->moe_w3[layer][e],
                    dim, expert_hdim, w->moe_s3[layer][e], tp);

                if (cfg->act_type == 1) tn_relu2(s->hb, expert_hdim);
                else                    tn_silu(s->hb, expert_hdim);
                tn_vec_mul(s->hb, s->hb, s->hb2, expert_hdim);

                parallel_ternary_matmul_packed(
                    s->q, s->hb,
                    (const tn_u8 *)w->moe_w2[layer][e],
                    expert_hdim, dim, w->moe_s2[layer][e], tp);
            }

            tn_vec_saxpy(s->xb2, sc, s->q, dim);
        }
    }
    if (t_step && !routed_done) {
        tn_step_timing_add(TN_STEP_16_MOE_ROUTED,
                           tn_step_timing_now_ns() - t_step);
    }
    DBG_DUMP(layer, "ffn_moe_out", s->xb2, dim);

    /* ----------------------------------------------------------------
     * Step 3b: Shared expert FFN (DeepSeek-V2 style)
     * Always-active: runs in addition to top-k routed experts.
     * Accumulates directly into xb2 with weight 1.0 (no routing scale).
     * Each projection dispatches on shared_w{1,2,3}_type_per_layer[layer]:
     *   GGUF_TYPE_Q4_K (12) → fused Q4K kernel (raw bytes, on-the-fly dequant)
     *   any other type      → F32 dequant path (tensor was dequantized at load)
     * This handles the mixed-type case: e.g. ffn_down_shexp is Q5_K on layer 1
     * but Q4_K on all other MoE layers.
     * ---------------------------------------------------------------- */
    if (!shared_done && mc->n_shared_experts > 0 && w->moe_shared_w1 && w->moe_shared_w1[layer]) {
        t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
        int shdim = mc->shared_expert_hidden_dim;
        int w1t = w->shared_w1_type_per_layer ? w->shared_w1_type_per_layer[layer] : 0;
        int w2t = w->shared_w2_type_per_layer ? w->shared_w2_type_per_layer[layer] : 0;
        int w3t = w->shared_w3_type_per_layer ? w->shared_w3_type_per_layer[layer] : 0;

        /* P2: fuse shared expert gate (w1) + up (w3) into one batch dispatch
         * when both are Q4K and pre-quantized acts are available.
         * Saves 1 thread-pool dispatch per MoE layer (26 total per token). */
        if (w1t == GGUF_TYPE_Q4_K && w3t == GGUF_TYPE_Q4_K && xb_q8k) {
            float         *sh_outs[2] = { s->hb,  s->hb2 };
            const uint8_t *sh_ws[2]   = {
                (const uint8_t *)w->moe_shared_w1[layer],
                (const uint8_t *)w->moe_shared_w3[layer]
            };
            parallel_matmul_q4k_batch_preq(sh_outs, xb_q8k,
                                            sh_ws, dim, shdim, 2, tp);
        } else {
            /* Gate projection (w1) */
            if (w1t == GGUF_TYPE_Q4_K && xb_q8k)
                parallel_matmul_q4k_preq(s->hb, xb_q8k,
                                         (const uint8_t *)w->moe_shared_w1[layer],
                                         dim, shdim, tp);
            else if (w1t == GGUF_TYPE_Q4_K)
                parallel_matmul_q4k(s->hb, s->xb,
                                    (const uint8_t *)w->moe_shared_w1[layer],
                                    dim, shdim, tp);
            else
                parallel_matmul_float32(s->hb, s->xb,
                                        (const float *)w->moe_shared_w1[layer],
                                        dim, shdim, tp);

            /* Up projection (w3) */
            if (w3t == GGUF_TYPE_Q4_K && xb_q8k)
                parallel_matmul_q4k_preq(s->hb2, xb_q8k,
                                         (const uint8_t *)w->moe_shared_w3[layer],
                                         dim, shdim, tp);
            else if (w3t == GGUF_TYPE_Q4_K)
                parallel_matmul_q4k(s->hb2, s->xb,
                                    (const uint8_t *)w->moe_shared_w3[layer],
                                    dim, shdim, tp);
            else
                parallel_matmul_float32(s->hb2, s->xb,
                                        (const float *)w->moe_shared_w3[layer],
                                        dim, shdim, tp);
        }

        if (cfg->act_type == 1) tn_relu2(s->hb, shdim);
        else                    tn_silu(s->hb, shdim);
        tn_vec_mul(s->hb, s->hb, s->hb2, shdim);

        /* Down projection (w2) */
        if (w2t == GGUF_TYPE_Q4_K)
            parallel_matmul_q4k(s->q, s->hb,
                                (const uint8_t *)w->moe_shared_w2[layer],
                                shdim, dim, tp);
        else
            parallel_matmul_float32(s->q, s->hb,
                                    (const float *)w->moe_shared_w2[layer],
                                    shdim, dim, tp);

        tn_vec_saxpy(s->xb2, shared_expert_weight(w, layer, s->xb, dim), s->q, dim);
        if (t_step) {
            tn_step_timing_add(TN_STEP_17_SHARED_EXPERT,
                               tn_step_timing_now_ns() - t_step);
        }
        DBG_DUMP(layer, "ffn_shexp", s->q, dim);
    }

    /* ----------------------------------------------------------------
     * Step 4: Residual connection  →  s->x += s->xb2
     * Same as the dense FFN residual (with Granite-MoE's residual scale).
     * ---------------------------------------------------------------- */
    if (cfg->residual_scale > 0.0f) tn_vec_scale(s->xb2, cfg->residual_scale, dim);
    tn_vec_add(s->x, s->x, s->xb2, dim);
    DBG_DUMP(layer, "ffn_out", s->x, dim);
    return TN_OK;
}
