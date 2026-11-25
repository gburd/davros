/*
 * tools/ov_prefill.c: a dense model's prefill on the Intel NPU through
 * OpenVINO, against davros's CPU forward pass (docs/design/npu-openvino.md
 * steps 2 and 3, ROADMAP 5.7).
 *
 * The tool builds layers [0, L) of a Llama-style GGUF model (RMSNorm, RoPE,
 * GQA attention, SiLU MLP) as one static OpenVINO graph for a chunk of C rows
 * starting at position 0, and runs a prompt through it. The prompt is the
 * whole context, so attention needs no KV input: a causal mask over the chunk
 * is enough, and padding rows after the prompt touch no real row. Tokens are
 * embedded on the host (transformer_embed_token); the graph takes the
 * [C][dim] embeddings. Q8_0 projections enter the graph as their GGUF codes
 * (i8 and f16 scales, the NPU plugin's compressed-weight pattern); other
 * types are dequantized to f16.
 *
 * Checked against davros's transformer_forward_multi_rows over the same rows
 * and layers: the relative L2 error and cosine of the hidden states, and with
 * L = every layer, the last row's logits (argmax and the decoded token).
 *
 *   ov_prefill <model.gguf> [layers|0=all] [chunk] [threads] [device] [prompt]
 *     defaults: all 256 8 NPU "The capital of France is"
 *   DAVROS_OV_FILL=1 repeats the prompt to fill the chunk (a full-chunk timing).
 *   DAVROS_OV_PROFILE=1 compiles with PERF_COUNT and prints the device time
 *   per op type of the last run (where a chunk's time goes).
 *   DAVROS_OV_PRECISION=f16|f32 sets INFERENCE_PRECISION_HINT.
 *   DAVROS_OV_CONFIG="KEY=VALUE,KEY=VALUE" passes more compile properties
 *   (e.g. NPU_USE_NPUW=YES,NPUW_FOLD=YES).
 *
 * Exits 0 when the device's hidden states match (cosine > 0.999 per row, and
 * the same argmax with every layer), 1 otherwise, 77 when OpenVINO does not
 * list the device.
 */
#include "backend/to_q8_0.h"
#include "cli/model_load.h"
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "math/rope.h"
#include "math/simd_dispatch.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_gguf.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/forward.h"

#include "ov/ov_ir.h"

#include <xtc.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Last: on Windows it defines BOOLEAN as its own enumerator, which breaks
 * <windows.h> included after it. */
#include <openvino/c/openvino.h>

#define RUNS 5

/* The model and the graph's shape. */
typedef struct {
    const GGUFHeader *hdr;
    const Config     *cfg;
    int C, D, H, KV, HD, F, L;
    const float *freq;     /* [HD / 2] RoPE base frequencies */
} Shape;

static double now_s(void) { return (double)xtc_clock_mono() / 1e9; }

/* Nonzero with a message when the tool cannot build this model. */
static const char *unsupported(const LoadedModel *M) {
    const Config *c = &M->config;
    const MoEConfig *mc = &M->moe_config;
    const TransformerWeights *w = &M->weights;
    if (w->layers_are_ternary) return "ternary layers";
    if (mc->num_experts > 0 || mc->has_mla || mc->has_linear_attn || mc->is_ssm)
        return "not a dense attention model";
    if (mc->has_qk_norm) return "QK-norm attention";
    if (w->bq && w->bq[0]) return "attention biases";
    if (c->act_type != 0) return "not a SiLU MLP";
    if (c->rope_yarn_ext_factor != 0.0f || c->rope_freq_factors) return "YaRN or RoPE factors";
    if (c->rope_dim && c->rope_dim != c->dim / c->n_heads) return "partial rotary";
    if (c->swa_window || c->attn_softcap != 0.0f || c->embd_scale != 0.0f) return "Gemma features";
    if (mc->attn_head_dim && mc->attn_head_dim != c->dim / c->n_heads) return "head dim != dim / heads";
    return NULL;
}

/* A [rows][cols] GGUF weight as a [rows][cols] f32 graph node (y = x W^T
 * takes it with transpose_b). Q8_0 keeps its codes. */
static int weight_node(OvIr *ir, const Shape *sh, const char *name) {
    const GGUFTensor *t = gguf_find_tensor(sh->hdr, name);
    if (!t) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
    const int64_t K = (int64_t)t->dims[0], N = t->n_dims > 1 ? (int64_t)t->dims[1] : 1;
    int64_t d2[2] = { N, K };
    if (t->type == GGUF_TYPE_Q8_0) {
        const int64_t nb = K / 32;
        int8_t *q = (int8_t *)malloc((size_t)(N * K));
        uint16_t *s = (uint16_t *)malloc((size_t)(N * nb) * 2);
        if (!q || !s) { fprintf(stderr, "out of memory\n"); exit(1); }
        const uint8_t *src = (const uint8_t *)t->data;
        for (int64_t b = 0; b < N * nb; b++) {
            memcpy(&s[b], src + b * 34, 2);
            memcpy(q + b * 32, src + b * 34 + 2, 32);
        }
        int64_t d3[3] = { N, nb, 32 }, s3[3] = { N, nb, 1 };
        int cq = ovir_const(ir, OVE_I8, 3, d3, q, (size_t)(N * K));
        int cs = ovir_const(ir, OVE_F16, 3, s3, s, (size_t)(N * nb) * 2);
        free(q);
        free(s);
        int h = ovir_op(ir, "Convert", "opset1", "destination_type=\"f16\"", 1, &cq, OVE_F16, 3, d3);
        int in[2] = { h, cs };
        h = ovir_op(ir, "Multiply", "opset1", "auto_broadcast=\"numpy\"", 2, in, OVE_F16, 3, d3);
        in[0] = h;
        in[1] = ovir_const_i64(ir, 2, d2);
        h = ovir_op(ir, "Reshape", "opset1", "special_zero=\"false\"", 2, in, OVE_F16, 2, d2);
        return ovir_op(ir, "Convert", "opset1", "destination_type=\"f32\"", 1, &h, OVE_F32, 2, d2);
    }
    float *f = (float *)malloc((size_t)(N * K) * sizeof(float));
    uint16_t *h16 = (uint16_t *)malloc((size_t)(N * K) * 2);
    if (!f || !h16 || gguf_dequant(f, t->data, (int)t->type, (size_t)(N * K)) != 0) {
        fprintf(stderr, "cannot read %s (type %s)\n", name, gguf_type_name(t->type));
        exit(1);
    }
    for (int64_t i = 0; i < N * K; i++) h16[i] = dv_float_to_half(f[i]);
    int c = ovir_const(ir, OVE_F16, 2, d2, h16, (size_t)(N * K) * 2);
    free(f);
    free(h16);
    return ovir_op(ir, "Convert", "opset1", "destination_type=\"f32\"", 1, &c, OVE_F32, 2, d2);
}

/* A [dim] f32 vector (norm gains). */
static int vec_node(OvIr *ir, const Shape *sh, const char *name, int64_t n) {
    const GGUFTensor *t = gguf_find_tensor(sh->hdr, name);
    float *f = (float *)malloc((size_t)n * sizeof(float));
    if (!t || !f || gguf_dequant(f, t->data, (int)t->type, (size_t)n) != 0) {
        fprintf(stderr, "cannot read %s\n", name);
        exit(1);
    }
    int c = ovir_const(ir, OVE_F32, 1, &n, f, (size_t)n * sizeof(float));
    free(f);
    return c;
}

/* Binary elementwise op with numpy broadcast; the output takes a's shape
 * unless out_dims is given. */
static int bin(OvIr *ir, const char *type, int a, int b) {
    int in[2] = { a, b };
    const OvIrNode *n = &ir->nodes[a];
    int64_t d[OVIR_MAX_RANK];
    memcpy(d, n->dims, sizeof(d));
    return ovir_op(ir, type, "opset1", "auto_broadcast=\"numpy\"", 2, in, OVE_F32, n->rank, d);
}

static int matmul_t(OvIr *ir, int x, int w, int64_t rows, int64_t cols) {
    int in[2] = { x, w };
    int64_t d[2] = { rows, cols };
    return ovir_op(ir, "MatMul", "opset1", "transpose_a=\"false\" transpose_b=\"true\"", 2, in,
                   OVE_F32, 2, d);
}

static int reshape(OvIr *ir, int x, int rank, const int64_t *dims) {
    int in[2] = { x, ovir_const_i64(ir, rank, dims) };
    return ovir_op(ir, "Reshape", "opset1", "special_zero=\"false\"", 2, in, OVE_F32, rank, dims);
}

static int transpose(OvIr *ir, int x, int rank, const int64_t *order) {
    const OvIrNode *n = &ir->nodes[x];
    int64_t d[OVIR_MAX_RANK];
    for (int i = 0; i < rank; i++) d[i] = n->dims[order[i]];
    int in[2] = { x, ovir_const_i64(ir, rank, order) };
    return ovir_op(ir, "Transpose", "opset1", "", 2, in, OVE_F32, rank, d);
}

/* RMSNorm over the last axis of [C][n]: x / sqrt(mean(x^2) + eps) * g. */
static int rmsnorm(OvIr *ir, const Shape *sh, int x, int64_t n, const char *gain) {
    int sq = bin(ir, "Multiply", x, x);
    int64_t one = 1, d[2] = { sh->C, 1 };
    int in[2] = { sq, ovir_const_i64(ir, 1, &one) };
    int ms = ovir_op(ir, "ReduceMean", "opset1", "keep_dims=\"true\"", 2, in, OVE_F32, 2, d);
    ms = bin(ir, "Add", ms, ovir_const_f32(ir, sh->cfg->rms_norm_eps));
    int r = ovir_op(ir, "Sqrt", "opset1", "", 1, &ms, OVE_F32, 2, d);
    int xn = bin(ir, "Divide", x, r);
    return bin(ir, "Multiply", xn, vec_node(ir, sh, gain, n));
}

/* RoPE on [C][heads * HD] in davros's layouts: NORM rotates adjacent pairs
 * (2i, 2i+1), NEOX pairs (i, i + HD/2). y = x * cos + rot(x) * sin, where
 * rot(x) is x per head times a fixed [HD][HD] matrix of 0 and +-1 (rot) and
 * cos, sin are [C][heads * HD] tables (each pair's angle in both of its
 * places). The matmul runs on the NPU's DPU; the earlier gather, broadcast
 * and concat form ran its eight multiplies on the DSP at 2 ms each, 96% of
 * a layer's time (wini, 2026-11-25). */
static int rope(OvIr *ir, const Shape *sh, int x, int heads, int rot, int cs, int sn) {
    const int64_t C = sh->C, HD = sh->HD;
    int64_t rows[2] = { C * heads, HD }, flat[2] = { C, (int64_t)heads * HD };
    int in[2] = { reshape(ir, x, 2, rows), rot };
    int r = ovir_op(ir, "MatMul", "opset1", "transpose_a=\"false\" transpose_b=\"false\"", 2, in,
                    OVE_F32, 2, rows);
    r = reshape(ir, r, 2, flat);
    return bin(ir, "Add", bin(ir, "Multiply", x, cs), bin(ir, "Multiply", r, sn));
}

/* The [HD][HD] rotation rot(x) = x R of rope(): NORM y[2i] = -x[2i+1],
 * y[2i+1] = x[2i]; NEOX y[i] = -x[i + HD/2], y[i + HD/2] = x[i]. */
static int rope_rot(OvIr *ir, const Shape *sh) {
    const int64_t HD = sh->HD, half = HD / 2;
    float *R = (float *)calloc((size_t)(HD * HD), sizeof(float));
    if (!R) { fprintf(stderr, "out of memory\n"); exit(1); }
    for (int64_t i = 0; i < half; i++) {
        int64_t a = sh->cfg->rope_layout == ROPE_LAYOUT_NEOX ? i : 2 * i;
        int64_t b = sh->cfg->rope_layout == ROPE_LAYOUT_NEOX ? i + half : 2 * i + 1;
        R[b * HD + a] = -1.0f;
        R[a * HD + b] = 1.0f;
    }
    int64_t d[2] = { HD, HD };
    int c = ovir_const(ir, OVE_F32, 2, d, R, (size_t)(HD * HD) * sizeof(float));
    free(R);
    return c;
}

/* cos (want_sin 0) or sin of each row's angles, [C][heads * HD], in the
 * layout rope() reads: pair i's angle at both of its places in each head. */
static int rope_table(OvIr *ir, const Shape *sh, int heads, int want_sin) {
    const int64_t C = sh->C, HD = sh->HD, half = HD / 2, W = (int64_t)heads * HD;
    float *t = (float *)malloc((size_t)(C * W) * sizeof(float));
    if (!t) { fprintf(stderr, "out of memory\n"); exit(1); }
    const float fs = sh->cfg->rope_freq_scale, af = sh->cfg->rope_yarn_attn_factor;
    int neox = sh->cfg->rope_layout == ROPE_LAYOUT_NEOX;
    for (int64_t p = 0; p < C; p++)
        for (int64_t i = 0; i < half; i++) {
            float th = fs * (float)p * sh->freq[i], v = (want_sin ? sinf(th) : cosf(th)) * af;
            for (int64_t h = 0; h < heads; h++) {
                float *row = t + p * W + h * HD;
                row[neox ? i : 2 * i] = v;
                row[neox ? i + half : 2 * i + 1] = v;
            }
        }
    int64_t d[2] = { C, W };
    int c = ovir_const(ir, OVE_F32, 2, d, t, (size_t)(C * W) * sizeof(float));
    free(t);
    return c;
}

/* Causal attention over the chunk: q [C][H*HD], k and v [C][KV*HD] ->
 * [C][H*HD]. KV heads repeat for the query heads that share them (head h
 * reads KV head h / (H / KV), davros's GQA order). */
static int attention(OvIr *ir, const Shape *sh, int q, int k, int v, int mask) {
    const int64_t C = sh->C, H = sh->H, KV = sh->KV, HD = sh->HD, mul = H / KV;
    int64_t q3[3] = { C, H, HD }, kv3[3] = { C, KV, HD }, ord[3] = { 1, 0, 2 };
    int qh = transpose(ir, reshape(ir, q, 3, q3), 3, ord);        /* [H][C][HD] */
    int kh = transpose(ir, reshape(ir, k, 3, kv3), 3, ord);       /* [KV][C][HD] */
    int vh = transpose(ir, reshape(ir, v, 3, kv3), 3, ord);
    if (mul > 1) {
        int64_t k4[4] = { KV, 1, C, HD }, rep[4] = { 1, mul, 1, 1 }, t4[4] = { KV, mul, C, HD };
        int64_t h3[3] = { H, C, HD };
        int in[2] = { reshape(ir, kh, 4, k4), ovir_const_i64(ir, 4, rep) };
        kh = reshape(ir, ovir_op(ir, "Tile", "opset1", "", 2, in, OVE_F32, 4, t4), 3, h3);
        in[0] = reshape(ir, vh, 4, k4);
        in[1] = ovir_const_i64(ir, 4, rep);
        vh = reshape(ir, ovir_op(ir, "Tile", "opset1", "", 2, in, OVE_F32, 4, t4), 3, h3);
    }
    /* opset13 ScaledDotProductAttention (q, k, v, the additive mask, the
     * scale): one NPU kernel per layer; the 135M chunk ran in 27.7 ms
     * against 31.2 with MatMul, Softmax and MatMul (wini, 2026-11-25). */
    int64_t od[3] = { H, C, HD }, one = 1;
    float scale = sh->cfg->attn_scale > 0.0f ? sh->cfg->attn_scale : 1.0f / sqrtf((float)HD);
    int sc = ovir_const(ir, OVE_F32, 1, &one, &scale, sizeof(scale));
    int a5[5] = { qh, kh, vh, mask, sc };
    int o = ovir_op(ir, "ScaledDotProductAttention", "opset13", "causal=\"false\"", 5, a5, OVE_F32, 3, od);
    int64_t flat[2] = { C, H * HD };
    return reshape(ir, transpose(ir, o, 3, ord), 2, flat);
}

/* Layers [0, L) of the model; the final norm too when L is every layer. */
static void build(OvIr *ir, const Shape *sh) {
    const int64_t C = sh->C, D = sh->D;
    int64_t xd[2] = { C, D };
    int x = ovir_param(ir, "x", OVE_F32, 2, xd);

    /* Positions 0..C-1: RoPE tables and the causal mask, as constants. */
    float *mask = (float *)malloc((size_t)(C * C) * sizeof(float));
    if (!mask) { fprintf(stderr, "out of memory\n"); exit(1); }
    for (int64_t i = 0; i < C; i++)
        for (int64_t j = 0; j < C; j++) mask[i * C + j] = j <= i ? 0.0f : -30000.0f;
    int64_t md[2] = { C, C };
    int rot = rope_rot(ir, sh);
    int cq = rope_table(ir, sh, sh->H, 0), sq = rope_table(ir, sh, sh->H, 1);
    int ck = rope_table(ir, sh, sh->KV, 0), sk = rope_table(ir, sh, sh->KV, 1);
    int cmask = ovir_const(ir, OVE_F32, 2, md, mask, (size_t)(C * C) * sizeof(float));
    free(mask);

    char n[96];
    for (int l = 0; l < sh->L; l++) {
        snprintf(n, sizeof(n), "blk.%d.attn_norm.weight", l);
        int h = rmsnorm(ir, sh, x, D, n);
        snprintf(n, sizeof(n), "blk.%d.attn_q.weight", l);
        int q = matmul_t(ir, h, weight_node(ir, sh, n), C, (int64_t)sh->H * sh->HD);
        snprintf(n, sizeof(n), "blk.%d.attn_k.weight", l);
        int k = matmul_t(ir, h, weight_node(ir, sh, n), C, (int64_t)sh->KV * sh->HD);
        snprintf(n, sizeof(n), "blk.%d.attn_v.weight", l);
        int v = matmul_t(ir, h, weight_node(ir, sh, n), C, (int64_t)sh->KV * sh->HD);
        q = rope(ir, sh, q, sh->H, rot, cq, sq);
        k = rope(ir, sh, k, sh->KV, rot, ck, sk);
        int a = attention(ir, sh, q, k, v, cmask);
        snprintf(n, sizeof(n), "blk.%d.attn_output.weight", l);
        x = bin(ir, "Add", x, matmul_t(ir, a, weight_node(ir, sh, n), C, D));

        snprintf(n, sizeof(n), "blk.%d.ffn_norm.weight", l);
        h = rmsnorm(ir, sh, x, D, n);
        snprintf(n, sizeof(n), "blk.%d.ffn_gate.weight", l);
        int g = matmul_t(ir, h, weight_node(ir, sh, n), C, sh->F);
        int64_t gd[2] = { C, sh->F };
        g = ovir_op(ir, "Swish", "opset4", "", 1, &g, OVE_F32, 2, gd);
        snprintf(n, sizeof(n), "blk.%d.ffn_up.weight", l);
        int u = matmul_t(ir, h, weight_node(ir, sh, n), C, sh->F);
        snprintf(n, sizeof(n), "blk.%d.ffn_down.weight", l);
        x = bin(ir, "Add", x, matmul_t(ir, bin(ir, "Multiply", g, u), weight_node(ir, sh, n), C, D));
    }
    if (sh->L == sh->cfg->n_layers) x = rmsnorm(ir, sh, x, D, "output_norm.weight");
    ovir_result(ir, x);
}

/* Per row: cosine and relative L2 of a against b. Returns the worst cosine. */
static double compare(const float *a, const float *b, int rows, int D, double *worst_l2) {
    double worst = 1.0;
    *worst_l2 = 0;
    for (int r = 0; r < rows; r++) {
        double ab = 0, aa = 0, bb = 0, dd = 0;
        for (int i = 0; i < D; i++) {
            double x = a[(size_t)r * D + i], y = b[(size_t)r * D + i];
            ab += x * y; aa += x * x; bb += y * y; dd += (x - y) * (x - y);
        }
        double c = ab / (sqrt(aa * bb) + 1e-30), e = sqrt(dd / (bb + 1e-30));
        if (c < worst) worst = c;
        if (e > *worst_l2) *worst_l2 = e;
    }
    return worst;
}

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

/* The last row's logits from a final-normed hidden state, with the head
 * dequantized to f32 (the output weight, or the tied embedding). */
static void head_logits(const GGUFHeader *hdr, const float *h, int D, int V, float *out) {
    const GGUFTensor *t = gguf_find_tensor(hdr, "output.weight");
    if (!t) t = gguf_find_tensor(hdr, "token_embd.weight");
    float *row = (float *)malloc((size_t)D * sizeof(float));
    size_t rb = t->size_bytes / (size_t)V;   /* bytes per row; padding sits at the end */
    for (int v = 0; v < V; v++) {
        (void)gguf_dequant(row, (const uint8_t *)t->data + (size_t)v * rb, (int)t->type, (size_t)D);
        double acc = 0;
        for (int i = 0; i < D; i++) acc += (double)row[i] * h[i];
        out[v] = (float)acc;
    }
    free(row);
}

/* davros on the CPU: the same rows through layers [0, L) (head 0, hidden
 * states into sb->x) or, with every layer, the head for the last row. */
static double cpu_run(LoadedModel *M, const Shape *sh, const int *tok, int n, ThreadPool *tp,
                      float *hidden, float *logits) {
    Config cfg = M->config;
    cfg.n_layers = sh->L;
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    if (spec_batch_scratch_alloc(&sb, &cfg, n) != TN_OK) { fprintf(stderr, "scratch\n"); exit(1); }
    RunState **st = (RunState **)malloc((size_t)n * sizeof(RunState *));
    int *pos = (int *)malloc((size_t)n * sizeof(int));
    unsigned char *want = (unsigned char *)calloc((size_t)n, 1);
    for (int i = 0; i < n; i++) { st[i] = M->state; pos[i] = i; }
    want[n - 1] = 1;
    double t0 = now_s();
    TernaryError e = transformer_forward_multi_rows(tok, NULL, pos, st, n, 0, NULL, &cfg,
                                                    &M->weights, &sb, &M->moe_config, tp, NULL);
    double t = now_s() - t0;
    if (e != TN_OK) { fprintf(stderr, "cpu forward: %s\n", tn_error_str(e)); exit(1); }
    memcpy(hidden, sb.x, (size_t)n * sh->D * sizeof(float));
    if (logits) {
        /* Every layer: the head on the last row, as the engine runs it. */
        e = transformer_forward_multi_rows(tok, NULL, pos, st, n, 1, want, &M->config,
                                           &M->weights, &sb, &M->moe_config, tp, logits);
        if (e != TN_OK) { fprintf(stderr, "cpu head: %s\n", tn_error_str(e)); exit(1); }
    }
    spec_batch_scratch_free(&sb);
    free(st); free(pos); free(want);
    return t;
}

/* DAVROS_OV_PROFILE: the last run's device time summed per (op type,
 * kernel), the 16 largest first. */
typedef struct { char key[96]; long long us; int n; } ProfRow;

static int prof_cmp(const void *a, const void *b) {
    long long x = ((const ProfRow *)a)->us, y = ((const ProfRow *)b)->us;
    return x < y ? 1 : x > y ? -1 : 0;
}

/* One executed node of the profile, for the slowest-nodes list. */
typedef struct { long long us; const char *name, *type, *exec; } ProfNode;

static int node_cmp(const void *a, const void *b) {
    long long x = ((const ProfNode *)a)->us, y = ((const ProfNode *)b)->us;
    return x < y ? 1 : x > y ? -1 : 0;
}

/* The slowest executed nodes, with the IR shape of the op a node name
 * "l<id>" came from (ovir_op names its layers so). */
static void print_slowest(const ov_profiling_info_list_t *pl, const OvIr *ir) {
    ProfNode *v = (ProfNode *)calloc(pl->size + 1, sizeof(ProfNode));
    int n = 0;
    for (size_t i = 0; v && i < pl->size; i++) {
        const ov_profiling_info_t *p = &pl->profiling_infos[i];
        if (p->status != EXECUTED) continue;
        ProfNode e = { p->real_time, p->node_name, p->node_type, p->exec_type };
        v[n++] = e;
    }
    if (v) qsort(v, (size_t)n, sizeof(ProfNode), node_cmp);
    for (int k = 0; k < n && k < 12; k++) {
        char shape[96] = "";
        int id = -1;
        if (v[k].name && sscanf(v[k].name, "l%d", &id) == 1 && id >= 0 && id < ir->n_nodes) {
            const OvIrNode *nd = &ir->nodes[id];
            int len = 0;
            for (int d = 0; d < nd->rank && len < (int)sizeof(shape) - 24; d++)
                len += snprintf(shape + len, sizeof(shape) - (size_t)len, d ? "x%lld" : "[%lld",
                                (long long)nd->dims[d]);
            if (len) snprintf(shape + len, sizeof(shape) - (size_t)len, "]");
        }
        printf("  %8.3f ms  %-28.28s %s / %s %s\n", v[k].us / 1e3, v[k].name ? v[k].name : "?",
               v[k].type ? v[k].type : "?", v[k].exec ? v[k].exec : "?", shape);
    }
    free(v);
}

static void print_profile(ov_infer_request_t *rq, const OvIr *ir) {
    ov_profiling_info_list_t pl = { 0 };
    if (ov_infer_request_get_profiling_info(rq, &pl) != OK) {
        printf("profile: %s\n", ov_get_last_err_msg());
        return;
    }
    ProfRow *r = (ProfRow *)calloc(pl.size + 1, sizeof(ProfRow));
    int nr = 0;
    long long total = 0;
    for (size_t i = 0; r && i < pl.size; i++) {
        const ov_profiling_info_t *p = &pl.profiling_infos[i];
        if (p->status != EXECUTED) continue;
        char key[96];
        snprintf(key, sizeof(key), "%s / %s", p->node_type ? p->node_type : "?",
                 p->exec_type ? p->exec_type : "?");
        int k = 0;
        while (k < nr && strcmp(r[k].key, key) != 0) k++;
        if (k == nr) { snprintf(r[nr].key, sizeof(r[nr].key), "%s", key); nr++; }
        r[k].us += p->real_time;
        r[k].n++;
        total += p->real_time;
    }
    if (r) qsort(r, (size_t)nr, sizeof(ProfRow), prof_cmp);
    printf("profile: %zu nodes, %.2f ms device time in executed nodes\n", pl.size, total / 1e3);
    for (int k = 0; k < nr && k < 16; k++)
        printf("  %8.2f ms %5.1f%% %5d x  %s\n", r[k].us / 1e3, total ? 100.0 * r[k].us / total : 0.0,
               r[k].n, r[k].key);
    free(r);
    printf("profile: the slowest nodes\n");
    print_slowest(&pl, ir);
    ov_profiling_info_list_free(&pl);
}

#define OV_OK(call)                                                                   \
    do {                                                                              \
        if ((call) != OK) {                                                           \
            fprintf(stderr, "%s failed: %s\n", #call, ov_get_last_err_msg());         \
            return 1;                                                                 \
        }                                                                             \
    } while (0)

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: ov_prefill <model.gguf> [layers] [chunk] [threads] [device] [prompt]\n");
        return 1;
    }
    int L = argc > 2 ? atoi(argv[2]) : 0, C = argc > 3 ? atoi(argv[3]) : 256;
    int threads = argc > 4 ? atoi(argv[4]) : 8;
    const char *dev = argc > 5 ? argv[5] : "NPU";
    const char *prompt = argc > 6 ? argv[6] : "The capital of France is";
    tn_simd_init();
    tn_q8_0_f32_activations = 1;   /* the device runs f32 activations; compare like for like */

    /* The model and the prompt's tokens. */
    ThreadPool *tp = threadpool_create(threads);
    static LoadedModel M;
    memset(&M, 0, sizeof(M));
    if (load_gguf_model(&M, argv[1], false, C + 8, tp, false) != TN_OK) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }
    const char *why = unsupported(&M);
    if (why) { printf("model not supported by ov_prefill: %s\n", why); return 1; }
    if (L <= 0 || L > M.config.n_layers) L = M.config.n_layers;
    static Tokenizer tk;
    if (tokenizer_load_from_gguf(&tk, &M.gguf_hdr) != TN_OK) { fprintf(stderr, "tokenizer\n"); return 1; }
    int *tok = (int *)malloc((size_t)C * sizeof(int));
    int n = tokenizer_encode(&tk, prompt, strlen(prompt), tok, C);
    if (n <= 0 || n > C) { fprintf(stderr, "prompt: %d tokens for a chunk of %d\n", n, C); return 1; }
    /* DAVROS_OV_FILL=1: repeat the prompt's tokens to fill the chunk, so the
     * CPU times the same C rows the device runs. */
    if (getenv("DAVROS_OV_FILL")) {
        for (int i = n; i < C; i++) tok[i] = tok[i % n];
        n = C;
    }
    Shape sh = { &M.gguf_hdr, &M.config, C, M.config.dim, M.config.n_heads, M.config.n_kv_heads,
                 M.config.dim / M.config.n_heads, M.config.hidden_dim, L, M.state->rope_freq };
    printf("model %s: %d layers (running %d), dim %d, heads %d/%d, ffn %d; prompt %d tokens, "
           "chunk %d\n", argv[1], M.config.n_layers, L, sh.D, sh.H, sh.KV, sh.F, n, C);

    /* The graph. */
    OvIr ir;
    memset(&ir, 0, sizeof(ir));
    double t0 = now_s();
    build(&ir, &sh);
    size_t xml_len = 0;
    char *xml = ovir_finish(&ir, &xml_len);
    printf("IR: %d nodes, %.1f KB of XML, %.1f MB of weights, built in %.2f s\n", ir.n_nodes,
           xml_len / 1024.0, ir.w_n / 1e6, now_s() - t0);

    /* OpenVINO: read, compile, run. */
    ov_core_t *core = NULL;
    OV_OK(ov_core_create(&core));
    ov_available_devices_t devs = { 0 };
    OV_OK(ov_core_get_available_devices(core, &devs));
    int listed = 0;
    for (size_t i = 0; i < devs.size; i++)
        if (strncmp(devs.devices[i], dev, strlen(dev)) == 0) listed = 1;
    if (!listed) { printf("%s not listed by OpenVINO\n", dev); return 77; }
    int64_t wd = (int64_t)ir.w_n;
    ov_shape_t ws, xs;
    ov_tensor_t *wt = NULL, *xt = NULL, *yt = NULL;
    OV_OK(ov_shape_create(1, &wd, &ws));
    OV_OK(ov_tensor_create_from_host_ptr(U8, ws, ir.w, &wt));
    ov_model_t *model = NULL;
    OV_OK(ov_core_read_model_from_memory_buffer(core, xml, xml_len, wt, &model));
    const char *cache = getenv("DAVROS_OV_CACHE") ? getenv("DAVROS_OV_CACHE") : "ov_cache";
    ov_compiled_model_t *cm = NULL;
    t0 = now_s();
    /* The compile properties: the cache, then the optional ones. */
    ov_property_t props[16];
    size_t np = 0;
    props[np].key = ov_property_key_cache_dir; props[np++].value = cache;
    const char *prec = getenv("DAVROS_OV_PRECISION");
    int prof = getenv("DAVROS_OV_PROFILE") != NULL;
    if (prof) { props[np].key = ov_property_key_enable_profiling; props[np++].value = "YES"; }
    if (prec) { props[np].key = ov_property_key_hint_inference_precision; props[np++].value = prec; }
    static char extra[1024];
    snprintf(extra, sizeof(extra), "%s", getenv("DAVROS_OV_CONFIG") ? getenv("DAVROS_OV_CONFIG") : "");
    for (char *kv = strtok(extra, ","); kv && np < 16; kv = strtok(NULL, ",")) {
        char *eq = strchr(kv, '=');
        if (!eq) continue;
        *eq = '\0';
        props[np].key = kv;
        props[np++].value = eq + 1;
    }
    OV_OK(ov_core_compile_model_props(core, model, dev, np, props, &cm));
    printf("%s: compiled in %.2f s\n", dev, now_s() - t0);
    ov_infer_request_t *rq = NULL;
    OV_OK(ov_compiled_model_create_infer_request(cm, &rq));
    float *x = (float *)calloc((size_t)C * sh.D, sizeof(float));
    for (int i = 0; i < n; i++) transformer_embed_token(x + (size_t)i * sh.D, tok[i], &M.config, &M.weights);
    int64_t xd[2] = { C, sh.D };
    OV_OK(ov_shape_create(2, xd, &xs));
    OV_OK(ov_tensor_create_from_host_ptr(F32, xs, x, &xt));
    OV_OK(ov_infer_request_set_input_tensor_by_index(rq, 0, xt));
    double t[RUNS];
    for (int r = 0; r < RUNS; r++) {
        double a = now_s();
        OV_OK(ov_infer_request_infer(rq));
        t[r] = now_s() - a;
    }
    double tmin = t[0], tmed;
    for (int i = 1; i < RUNS; i++) if (t[i] < tmin) tmin = t[i];
    for (int i = 0; i < RUNS; i++)
        for (int j = i + 1; j < RUNS; j++) if (t[j] < t[i]) { double s = t[i]; t[i] = t[j]; t[j] = s; }
    tmed = t[RUNS / 2];
    OV_OK(ov_infer_request_get_output_tensor_by_index(rq, 0, &yt));
    void *yp = NULL;
    OV_OK(ov_tensor_data(yt, &yp));
    const float *dev_h = (const float *)yp;
    printf("%s: %d-row chunk in %.2f ms median (min %.2f): %.0f chunk rows/s, %.0f prompt tok/s\n",
           dev, C, tmed * 1e3, tmin * 1e3, C / tmed, n / tmed);
    if (prof) print_profile(rq, &ir);

    /* davros's CPU forward over the same rows. */
    float *cpu_h = (float *)malloc((size_t)n * sh.D * sizeof(float));
    int full = L == M.config.n_layers;
    int V = M.config.vocab_size;
    float *cpu_l = full ? (float *)malloc((size_t)V * sizeof(float)) : NULL;
    double tc = cpu_run(&M, &sh, tok, n, tp, cpu_h, cpu_l);
    printf("cpu (davros, %d threads): %d rows through %d layers in %.2f ms: %.0f tok/s\n",
           threads, n, L, tc * 1e3, n / tc);
    int ok = 1;
    if (full) {
        /* The CPU's sb.x is before the final norm; compare logits instead. */
        float *dev_l = (float *)malloc((size_t)V * sizeof(float));
        head_logits(&M.gguf_hdr, dev_h + (size_t)(n - 1) * sh.D, sh.D, V, dev_l);
        double e2;
        double c = compare(dev_l, cpu_l, 1, V, &e2);
        int a = argmax(dev_l, V), b = argmax(cpu_l, V);
        char ta[64], tb[64];
        snprintf(ta, sizeof(ta), "%s", tokenizer_decode(&tk, tok[n - 1], a));
        snprintf(tb, sizeof(tb), "%s", tokenizer_decode(&tk, tok[n - 1], b));
        printf("last-row logits: cosine %.6f, relative L2 %.2e; argmax %s %d '%s', cpu %d '%s'\n",
               c, e2, dev, a, ta, b, tb);
        ok = a == b && c > 0.999;
        free(dev_l);
    } else {
        double e2;
        double c = compare(dev_h, cpu_h, n, sh.D, &e2);
        printf("hidden states after %d layer(s), %d rows: worst cosine %.6f, worst relative L2 "
               "%.2e\n", L, n, c, e2);
        ok = c > 0.999;
    }
    printf("%s\n", ok ? "MATCH" : "MISMATCH");

    ov_tensor_free(yt); ov_tensor_free(xt); ov_tensor_free(wt);
    ov_shape_free(&xs); ov_shape_free(&ws);
    ov_infer_request_free(rq); ov_compiled_model_free(cm); ov_model_free(model);
    ov_available_devices_free(&devs); ov_core_free(core);
    ovir_free(&ir);
    free(xml); free(x); free(cpu_h); free(cpu_l); free(tok);
    threadpool_destroy(tp);
    return ok ? 0 : 1;
}
