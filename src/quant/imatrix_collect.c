/*
 * quant/imatrix_collect.c: see quant/imatrix_collect.h.  The statistics are
 * llama-imatrix's (tools/imatrix/imatrix.cpp at 7d7f028, collect_imatrix):
 * for each input row x of a projection, in_sum2[j] += x[j]^2, in_sum[j] +=
 * x[j], counts += 1, accumulated in float in row order; output.weight and
 * token_embd.weight are not measured (llama-imatrix's default).  A routed
 * expert's rows go to its own slice of the stacked tensor's entry, as
 * llama-imatrix does for MUL_MAT_ID (one in_sum2 row and one count per
 * expert): moe_experts.c hands the hook each (row, expert) pair it runs.
 */
#include "quant/imatrix_collect.h"
#include "kv_cache/sliding_window.h"
#include "speculative/spec_scratch.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/forward.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Projections per layer the hook can see: q, k, v, o, gate, up, down, and
 * a shared expert's gate, up and down. */
#define IC_PER_LAYER 10

/* The weight pointer of a projection, the index of the imatrix entry its
 * inputs go to (-1: a row view of a fused tensor already counted under
 * another), and which of the entry's matrices (an expert of a stacked
 * tensor; 0 otherwise).  An index, not a pointer: imat_get grows the entry
 * array. */
typedef struct {
    const tn_i8 *w;
    int e, mat;
} IcSlot;

/* The run's state for the hook (one collection at a time, on the device
 * thread that runs the forward pass). */
static IcSlot *g_slots;
static int g_n_slots;
static ImatSet *g_set;

static void ic_hook(const tn_i8 *w, const float *x, int n, int n_tokens) {
    for (int i = 0; i < g_n_slots; i++) {
        if (g_slots[i].w != w) continue;
        if (g_slots[i].e < 0) return;
        ImatEntry *e = &g_set->e[g_slots[i].e];
        if (e->ne0 != n) return;
        float *s2 = e->in_sum2 + (size_t)g_slots[i].mat * (size_t)n;
        float *s1 = e->in_sum + (size_t)g_slots[i].mat * (size_t)n;
        for (int r = 0; r < n_tokens; r++) {
            const float *xr = x + (size_t)r * (size_t)n;
            for (int j = 0; j < n; j++) s2[j] += xr[j] * xr[j];
            for (int j = 0; j < n; j++) s1[j] += xr[j];
        }
        e->counts[g_slots[i].mat] += n_tokens;
        return;
    }
}

/* Adds slot (w, matrix mat of the entry for blk.<l>.<tname>, which has
 * ne0 columns and n_mat matrices). */
static int add_slot_mat(ImatSet *s, int *k, const tn_i8 *w, int l, const char *tname, int ne0,
                        int mat, int n_mat) {
    char name[GGUF_MAX_KEY_LEN];
    snprintf(name, sizeof(name), "blk.%d.%s", l, tname);
    ImatEntry *e = tname[0] ? imat_get(s, name, ne0, n_mat) : NULL;
    if (tname[0] && !e) return -1;
    g_slots[*k].w = w;
    g_slots[*k].e = e ? (int)(e - s->e) : -1;
    g_slots[*k].mat = mat;
    (*k)++;
    return 0;
}

static int add_slot(ImatSet *s, int *k, const tn_i8 *w, int l, const char *tname, int ne0) {
    return add_slot_mat(s, k, w, l, tname, ne0, 0, 1);
}

/* A MoE layer's routed experts (one slot each for gate, up and down, into
 * the stacked tensors' entries) and its shared expert. */
static int add_moe_slots(ImatSet *s, int *k, const TransformerWeights *w, const MoEConfig *mc,
                         int l, int dim) {
    const int ne = mc->num_experts, eh = mc->expert_hidden_dim;
    int rc = 0;
    for (int e = 0; e < ne && rc == 0; e++)
        rc = add_slot_mat(s, k, w->moe_w1[l][e], l, "ffn_gate_exps.weight", dim, e, ne) |
             add_slot_mat(s, k, w->moe_w3[l][e], l, "ffn_up_exps.weight", dim, e, ne) |
             add_slot_mat(s, k, w->moe_w2[l][e], l, "ffn_down_exps.weight", eh, e, ne);
    if (rc || mc->n_shared_experts <= 0 || !w->moe_shared_w1 || !w->moe_shared_w1[l]) return rc;
    const int sh = mc->shared_expert_hidden_dim;
    return add_slot(s, k, w->moe_shared_w1[l], l, "ffn_gate_shexp.weight", dim) |
           add_slot(s, k, w->moe_shared_w3[l], l, "ffn_up_shexp.weight", dim) |
           add_slot(s, k, w->moe_shared_w2[l], l, "ffn_down_shexp.weight", sh);
}

static int has_tensor(const GGUFHeader *h, int l, const char *tname) {
    char name[GGUF_MAX_KEY_LEN];
    snprintf(name, sizeof(name), "blk.%d.%s", l, tname);
    return gguf_find_tensor(h, name) != NULL;
}

/* One slot per projection of every layer, named as the GGUF names them:
 * a fused attn_qkv (Phi-3) is counted once under attn_qkv, a fused ffn_up
 * (gate rows then up rows) once under ffn_up. */
static int build_slots(ImatSet *s, const GGUFHeader *h, const Config *cfg,
                       const TransformerWeights *w, const MoEConfig *mc) {
    const int per_layer = IC_PER_LAYER + (mc && mc->is_moe ? 3 * mc->num_experts : 0);
    g_slots = calloc((size_t)cfg->n_layers * (size_t)per_layer, sizeof(IcSlot));
    if (!g_slots) return -1;
    /* attn_output's input: the heads' outputs, n_heads x the model's own
     * head width (Qwen3: key_length 128, not dim / n_heads = 64). */
    const int head = mc && mc->attn_head_dim > 0 ? mc->attn_head_dim : config_head_dim(cfg);
    int k = 0, dim = cfg->dim, q_cols = cfg->n_heads * head;
    for (int l = 0; l < cfg->n_layers; l++) {
        int qkv = has_tensor(h, l, "attn_qkv.weight");
        int rc = add_slot(s, &k, w->wq[l], l, qkv ? "attn_qkv.weight" : "attn_q.weight", dim) |
                 add_slot(s, &k, w->wk[l], l, qkv ? "" : "attn_k.weight", dim) |
                 add_slot(s, &k, w->wv[l], l, qkv || !w->wv[l] ? "" : "attn_v.weight", dim) |
                 add_slot(s, &k, w->wo[l], l, "attn_output.weight", q_cols);
        if (moe_layer_is_moe(mc, l)) rc |= add_moe_slots(s, &k, w, mc, l, dim);
        if (!moe_layer_is_moe(mc, l)) {
            int fused_up = !has_tensor(h, l, "ffn_gate.weight");
            rc |= add_slot(s, &k, w->w1[l], l, fused_up ? "ffn_up.weight" : "ffn_gate.weight", dim) |
                  add_slot(s, &k, w->w3[l], l, fused_up ? "" : "ffn_up.weight", dim) |
                  add_slot(s, &k, w->w2[l], l, "ffn_down.weight", cfg->hidden_dim);
        }
        if (rc) return -1;
    }
    g_n_slots = k;
    return 0;
}

/* Rows per forward pass (as perplexity's batched path). */
#define IC_ROWS 64

static TernaryError run_chunk(const int *chunk, int n_ctx, const ImatCollectOptions *opt,
                              const Config *cfg, const TransformerWeights *w, RunState *s,
                              const MoEConfig *mc, ThreadPool *tp, SpecBatchScratch *sb) {
    int tok[IC_ROWS], pos[IC_ROWS];
    RunState *st[IC_ROWS];
    unsigned char want[IC_ROWS];
    float dummy;
    memset(want, 0, sizeof(want));
    sw_init(&s->sw, s->max_seq_len, 0);
    for (int j0 = 0; j0 < n_ctx; j0 += IC_ROWS) {
        if (opt->abort && atomic_load(opt->abort)) return TN_OK;
        int m = n_ctx - j0 < IC_ROWS ? n_ctx - j0 : IC_ROWS;
        for (int k = 0; k < m; k++) {
            tok[k] = (j0 + k == 0 && opt->bos_token >= 0) ? opt->bos_token : chunk[j0 + k];
            pos[k] = j0 + k;
            st[k] = s;
        }
        /* No row wants logits: the classifier, which llama-imatrix does
         * not measure by default, does not run. */
        TernaryError e = transformer_forward_multi_ex(tok, pos, st, m, want, cfg, w, sb, mc, tp, &dummy);
        if (e != TN_OK) return e;
    }
    return TN_OK;
}

TernaryError imatrix_collect(const int *tokens, int n_tokens, const ImatCollectOptions *opt,
                             const GGUFHeader *hdr, const Config *cfg,
                             const TransformerWeights *w, RunState *s, const MoEConfig *mc,
                             ThreadPool *tp, void (*progress)(int chunk, void *user), void *user,
                             ImatSet *out) {
    memset(out, 0, sizeof(*out));
    if (!transformer_forward_multi_supported(w, mc) || w->layers_are_ternary || !w->wq ||
        (mc && (mc->has_linear_attn || mc->is_nemotron_h)) ||
        (mc && mc->is_moe && (mc->has_mla || !w->has_expert_quant))) {
        fprintf(stderr, "Error: --imatrix-collect runs on the batched CPU forward of dense and "
                        "GQA MoE models only\n");
        return TN_ERR_UNSUPPORTED;
    }
    /* Gemma 4 26B-A4B's fused ffn_gate_up_exps and its dense branch beside
     * the experts have no slots here (add_moe_slots names separate gate and
     * up tensors). */
    if (mc && mc->is_moe && w->g4) {
        fprintf(stderr, "Error: --imatrix-collect does not measure Gemma 4's MoE layers yet\n");
        return TN_ERR_UNSUPPORTED;
    }
    int n_ctx = opt->n_ctx > 0 ? opt->n_ctx : 512;
    if (n_ctx > s->max_seq_len) n_ctx = s->max_seq_len;
    int n_chunks = n_tokens / n_ctx;
    if (opt->max_chunks > 0 && n_chunks > opt->max_chunks) n_chunks = opt->max_chunks;
    if (n_ctx < 16 || n_chunks < 1) {
        fprintf(stderr, "Error: --imatrix-collect needs at least one chunk of %d tokens (have %d)\n",
                n_ctx, n_tokens);
        return TN_ERR_INVALID_ARGS;
    }
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    TernaryError e = TN_ERR_OOM;
    if (build_slots(out, hdr, cfg, w, mc) != 0 || spec_batch_scratch_alloc(&sb, cfg, IC_ROWS) != TN_OK)
        goto done;
    run_state_kv_reserve(s, cfg, n_ctx);
    g_set = out;
    tn_imatrix_hook = ic_hook;
    e = TN_OK;
    for (int c = 0; c < n_chunks && e == TN_OK; c++) {
        e = run_chunk(tokens + (size_t)c * (size_t)n_ctx, n_ctx, opt, cfg, w, s, mc, tp, &sb);
        if (opt->abort && atomic_load(opt->abort)) break;
        out->chunk_count = c + 1;
        if (progress && e == TN_OK) progress(c, user);
    }
    tn_imatrix_hook = NULL;
    g_set = NULL;
    out->chunk_size = n_ctx;
    if (opt->dataset) {
        out->datasets = malloc(sizeof(char *));
        if (out->datasets && (out->datasets[0] = strdup(opt->dataset)) != NULL) out->n_datasets = 1;
    }
done:
    spec_batch_scratch_free(&sb);
    free(g_slots);
    g_slots = NULL;
    g_n_slots = 0;
    if (e != TN_OK) imat_free(out);
    return e;
}
