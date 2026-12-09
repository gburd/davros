/*
 * ov/ov_graph.c: a dense decoder's prompt chunk as one OpenVINO graph. See
 * ov/ov_graph.h.
 *
 * Shapes are static: C rows, P past positions. The forms below are the
 * ones the Lunar Lake NPU runs on its matrix engine (measured with
 * tools/ov_prefill, 2026-11-25): RoPE as x * cos + (x R) * sin with R a
 * fixed [hd][hd] matrix of 0 and +-1, so the rotation is a matmul, and
 * attention as one opset13 ScaledDotProductAttention.
 */
#include "ov/ov_graph.h"

#include "backend/q4k_x8.h"
#include "backend/q8_0_r16.h"
#include "backend/to_q8_0.h"
#include "core/gguf_reader.h"
#include "math/rope.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* What every builder function below needs. */
typedef struct {
    OvIr                     *ir;
    const Config             *cfg;
    const TransformerWeights *w;
    OvDequantFn               dequant;
    int64_t                   C, P, D, H, KV, HD, F;
    int                       failed;   /* a weight could not be read */
} G;

/* ── Ops ─────────────────────────────────────────────────────────────── */

/* Binary elementwise op with numpy broadcast; the output takes a's shape. */
static int bin(G *g, const char *type, int a, int b) {
    int in[2] = { a, b };
    const OvIrNode *n = &g->ir->nodes[a];
    int64_t d[OVIR_MAX_RANK];
    memcpy(d, n->dims, sizeof(d));
    return ovir_op(g->ir, type, "opset1", "auto_broadcast=\"numpy\"", 2, in, n->elem, n->rank, d);
}

static int reshape(G *g, int x, int rank, const int64_t *dims) {
    int in[2] = { x, ovir_const_i64(g->ir, rank, dims) };
    return ovir_op(g->ir, "Reshape", "opset1", "special_zero=\"false\"", 2, in, OVE_F32, rank, dims);
}

static int transpose(G *g, int x, int rank, const int64_t *order) {
    const OvIrNode *n = &g->ir->nodes[x];
    int64_t d[OVIR_MAX_RANK];
    for (int i = 0; i < rank; i++) d[i] = n->dims[order[i]];
    int in[2] = { x, ovir_const_i64(g->ir, rank, order) };
    return ovir_op(g->ir, "Transpose", "opset1", "", 2, in, OVE_F32, rank, d);
}

/* y [rows][cols] = x [rows][k] W^T, W a [cols][k] node. */
static int matmul_t(G *g, int x, int w, int64_t rows, int64_t cols) {
    int in[2] = { x, w };
    int64_t d[2] = { rows, cols };
    return ovir_op(g->ir, "MatMul", "opset1", "transpose_a=\"false\" transpose_b=\"true\"", 2, in,
                   OVE_F32, 2, d);
}

/* ── Weights ─────────────────────────────────────────────────────────── */

/* q [N][nb][32] codes and s [N][nb][1] f16 scales as the decompression
 * subgraph the NPU plugin folds into its compressed matmul: Convert to
 * f16, (Subtract the zero point), Multiply by the scale, Reshape to
 * [N][K], Convert to f32. zp < 0: none (signed codes). */
static int compressed(G *g, OvElem code, const void *q, size_t q_bytes, const uint16_t *s,
                      int64_t N, int64_t K, int zp) {
    const int64_t nb = K / 32;
    int64_t d3[3] = { N, nb, 32 }, s3[3] = { N, nb, 1 }, d2[2] = { N, K }, z3[3] = { 1, 1, 1 };
    int cq = ovir_const(g->ir, code, 3, d3, q, q_bytes);
    int cs = ovir_const(g->ir, OVE_F16, 3, s3, s, (size_t)(N * nb) * 2);
    int h = ovir_op(g->ir, "Convert", "opset1", "destination_type=\"f16\"", 1, &cq, OVE_F16, 3, d3);
    if (zp >= 0) {
        uint8_t z = (uint8_t)zp;
        int cz = ovir_const(g->ir, code, 3, z3, &z, 1);
        cz = ovir_op(g->ir, "Convert", "opset1", "destination_type=\"f16\"", 1, &cz, OVE_F16, 3, z3);
        h = bin(g, "Subtract", h, cz);
    }
    h = bin(g, "Multiply", h, cs);
    int in[2] = { h, ovir_const_i64(g->ir, 2, d2) };
    h = ovir_op(g->ir, "Reshape", "opset1", "special_zero=\"false\"", 2, in, OVE_F16, 2, d2);
    return ovir_op(g->ir, "Convert", "opset1", "destination_type=\"f32\"", 1, &h, OVE_F32, 2, d2);
}

/* GGUF Q8_0 blocks (34 bytes: f16 scale, 32 i8) of N rows of K. */
static int q8_0_node(G *g, const uint8_t *src, int64_t N, int64_t K) {
    const int64_t nb = K / 32;
    int8_t *q = (int8_t *)malloc((size_t)(N * K));
    uint16_t *s = (uint16_t *)malloc((size_t)(N * nb) * 2);
    int id = 0;
    if (q && s) {
        for (int64_t b = 0; b < N * nb; b++) {
            memcpy(&s[b], src + b * 34, 2);
            memcpy(q + b * 32, src + b * 34 + 2, 32);
        }
        id = compressed(g, OVE_I8, q, (size_t)(N * K), s, N, K, -1);
    } else {
        g->failed = 1;
    }
    free(q);
    free(s);
    return id;
}

/* GGUF Q4_0 blocks (18 bytes: f16 scale, 16 bytes of nibbles; element j in
 * the low nibble of byte j, element j + 16 in its high nibble) as u4 codes
 * in element order (two per byte, the even element low) with zero point 8:
 * the same codes the CPU's Q4_0 kernel reads. */
static int q4_0_node(G *g, const uint8_t *src, int64_t N, int64_t K) {
    const int64_t nb = K / 32;
    uint8_t *q = (uint8_t *)malloc((size_t)(N * K / 2));
    uint16_t *s = (uint16_t *)malloc((size_t)(N * nb) * 2);
    int id = 0;
    if (q && s) {
        for (int64_t b = 0; b < N * nb; b++) {
            const uint8_t *blk = src + b * 18;
            uint8_t c[32];
            memcpy(&s[b], blk, 2);
            for (int j = 0; j < 16; j++) {
                c[j] = blk[2 + j] & 0x0F;
                c[j + 16] = blk[2 + j] >> 4;
            }
            for (int k = 0; k < 16; k++) q[b * 16 + k] = (uint8_t)(c[2 * k] | (c[2 * k + 1] << 4));
        }
        id = compressed(g, OVE_U4, q, (size_t)(N * K / 2), s, N, K, 8);
    } else {
        g->failed = 1;
    }
    free(q);
    free(s);
    return id;
}

/* The GGUF type a projection of loader type t is read as (dequant), or -1
 * when it is not one the graph converts. */
static int gguf_of(int t) {
    int q = dv_q8_0_source_type(t);
    if (q >= 0) return q;
    switch (t) {
    case WEIGHT_TYPE_F32:  return GGUF_TYPE_F32;
    case WEIGHT_TYPE_F16:  return GGUF_TYPE_F16;
    case WEIGHT_TYPE_BF16: return GGUF_TYPE_BF16;
    case WEIGHT_TYPE_Q4K:
    case WEIGHT_TYPE_Q4K_X8: return GGUF_TYPE_Q4_K;   /* x8: read back to rows first */
    case WEIGHT_TYPE_Q6K:  return GGUF_TYPE_Q6_K;
    default: return -1;
    }
}

/* Bytes of one row of K elements of GGUF type q, as the file's block table
 * sizes it; 0 for a type gguf_dequant() does not decode. */
static size_t row_bytes(int q, int64_t K) {
    return q < 0 ? 0 : gguf_row_bytes((GGUFType)q, (size_t)K);
}

/* Any other type: dequantized row by row, then i8 blocks of 32 with an f16
 * scale (amax / 127), as llama.cpp's quantize_row_q8_0. */
static int requant_node(G *g, const void *data, int q, int64_t N, int64_t K) {
    const int64_t nb = K / 32;
    const size_t rb = row_bytes(q, K);
    float *row = (float *)malloc((size_t)K * sizeof(float));
    int8_t *c = (int8_t *)malloc((size_t)(N * K));
    uint16_t *s = (uint16_t *)malloc((size_t)(N * nb) * 2);
    int id = 0;
    if (!row || !c || !s || !rb) goto out;
    for (int64_t r = 0; r < N; r++) {
        if (g->dequant(row, (const uint8_t *)data + (size_t)r * rb, q, (size_t)K) != 0) goto out;
        for (int64_t b = 0; b < nb; b++) {
            const float *x = row + b * 32;
            float amax = 0.0f;
            for (int k = 0; k < 32; k++) amax = fmaxf(amax, fabsf(x[k]));
            const float sc = amax / 127.0f, inv = sc != 0.0f ? 1.0f / sc : 0.0f;
            s[r * nb + b] = dv_float_to_half(sc);
            for (int k = 0; k < 32; k++) c[(r * nb + b) * 32 + k] = (int8_t)roundf(x[k] * inv);
        }
    }
    id = compressed(g, OVE_I8, c, (size_t)(N * K), s, N, K, -1);
    free(row);
    free(c);
    free(s);
    return id;
out:
    g->failed = 1;
    free(row);
    free(c);
    free(s);
    return 0;
}

/* A projection of N outputs over K inputs ([N][K] as the loader keeps it).
 * Q4_K the loader repacked for its x8 kernel (every AVX2 host) is read back
 * into GGUF rows first, so it converts as plain Q4_K does. */
static int weight_node(G *g, const void *data, int type, int64_t N, int64_t K) {
    if (type == WEIGHT_TYPE_Q8_0) return q8_0_node(g, (const uint8_t *)data, N, K);
    if (type == WEIGHT_TYPE_Q8_0_R16) {   /* back to GGUF Q8_0 rows first */
        unsigned char *q = (unsigned char *)malloc((size_t)(N * K / 32) * 34);
        if (!q) {
            g->failed = 1;
            return 0;
        }
        dv_q8_0_unpack_r16(q, (const unsigned char *)data, (int)K, (int)N);
        int id = q8_0_node(g, q, N, K);
        free(q);
        return id;
    }
    if (type == WEIGHT_TYPE_Q4_0) return q4_0_node(g, (const uint8_t *)data, N, K);
    if (type != WEIGHT_TYPE_Q4K_X8) return requant_node(g, data, gguf_of(type), N, K);
    unsigned char *rows = (unsigned char *)malloc((size_t)(N * K / 256) * 144);
    if (!rows) {
        g->failed = 1;
        return 0;
    }
    dv_q4k_unpack_x8(rows, (const unsigned char *)data, (int)K, (int)N);
    int id = requant_node(g, rows, GGUF_TYPE_Q4_K, N, K);
    free(rows);
    return id;
}

/* A [n] f32 vector (norm gains). */
static int vec_node(G *g, const float *v, int64_t n) {
    return ovir_const(g->ir, OVE_F32, 1, &n, v, (size_t)n * sizeof(float));
}

/* ── Blocks ──────────────────────────────────────────────────────────── */

/* RMSNorm over the last axis of [C][n]: x / sqrt(mean(x^2) + eps) * gain. */
/* RMSNorm of each of the rows rows of x [rows][n], times gain [n]. */
static int rmsnorm_rows(G *g, int x, const float *gain, int64_t rows, int64_t n) {
    int sq = bin(g, "Multiply", x, x);
    int64_t one = 1, d[2] = { rows, 1 };
    int in[2] = { sq, ovir_const_i64(g->ir, 1, &one) };
    int ms = ovir_op(g->ir, "ReduceMean", "opset1", "keep_dims=\"true\"", 2, in, OVE_F32, 2, d);
    ms = bin(g, "Add", ms, ovir_const_f32(g->ir, g->cfg->rms_norm_eps));
    int r = ovir_op(g->ir, "Sqrt", "opset1", "", 1, &ms, OVE_F32, 2, d);
    return bin(g, "Multiply", bin(g, "Divide", x, r), vec_node(g, gain, n));
}

static int rmsnorm(G *g, int x, const float *gain, int64_t n) {
    return rmsnorm_rows(g, x, gain, g->C, n);
}

/* Qwen3's QK-norm on x [C][heads * hd]: each head's hd values RMS-normed
 * and times gain [hd], as attention.c's Step 2b. */
static int head_norm(G *g, int x, int64_t heads, const float *gain) {
    int64_t rows[2] = { g->C * heads, g->HD }, flat[2] = { g->C, heads * g->HD };
    return reshape(g, rmsnorm_rows(g, reshape(g, x, 2, rows), gain, g->C * heads, g->HD), 2, flat);
}

/* x [C][n] plus bias [n], or x when there is none. */
static int add_bias(G *g, int x, const float *bias, int64_t n) {
    return bias ? bin(g, "Add", x, vec_node(g, bias, n)) : x;
}

/* RoPE on x [C][heads * hd]: x * cos + (x R) * sin, R the [hd][hd] rotation
 * (rot), cs and sn the tables of these heads. */
static int rope(G *g, int x, int64_t heads, int rot, int cs, int sn) {
    int64_t rows[2] = { g->C * heads, g->HD }, flat[2] = { g->C, heads * g->HD };
    int in[2] = { reshape(g, x, 2, rows), rot };
    int r = ovir_op(g->ir, "MatMul", "opset1", "transpose_a=\"false\" transpose_b=\"false\"", 2, in,
                    OVE_F32, 2, rows);
    r = reshape(g, r, 2, flat);
    return bin(g, "Add", bin(g, "Multiply", x, cs), bin(g, "Multiply", r, sn));
}

/* The [hd][hd] R of rope(): NORM y[2i] = -x[2i+1], y[2i+1] = x[2i]; NEOX
 * y[i] = -x[i + hd/2], y[i + hd/2] = x[i]. */
static int rope_rot(G *g) {
    const int64_t HD = g->HD, half = HD / 2;
    float *R = (float *)calloc((size_t)(HD * HD), sizeof(float));
    if (!R) { g->failed = 1; return 0; }
    int neox = g->cfg->rope_layout == ROPE_LAYOUT_NEOX;
    for (int64_t i = 0; i < half; i++) {
        int64_t a = neox ? i : 2 * i, b = neox ? i + half : 2 * i + 1;
        R[b * HD + a] = -1.0f;
        R[a * HD + b] = 1.0f;
    }
    int64_t d[2] = { HD, HD };
    int c = ovir_const(g->ir, OVE_F32, 2, d, R, (size_t)(HD * HD) * sizeof(float));
    free(R);
    return c;
}

/* [C][heads * hd] -> [heads][C][hd]. */
static int heads_first(G *g, int x, int64_t heads) {
    int64_t d3[3] = { g->C, heads, g->HD }, ord[3] = { 1, 0, 2 };
    return transpose(g, reshape(g, x, 3, d3), 3, ord);
}

/* kv [KV][T][hd] repeated for the query heads that share it -> [H][T][hd]
 * (head h reads KV head h / (H / KV), davros's GQA order). */
static int repeat_kv(G *g, int kv, int64_t T) {
    const int64_t mul = g->H / g->KV;
    if (mul == 1) return kv;
    int64_t k4[4] = { g->KV, 1, T, g->HD }, rep[4] = { 1, mul, 1, 1 }, t4[4] = { g->KV, mul, T, g->HD };
    int64_t h3[3] = { g->H, T, g->HD };
    int in[2] = { reshape(g, kv, 4, k4), ovir_const_i64(g->ir, 4, rep) };
    return reshape(g, ovir_op(g->ir, "Tile", "opset1", "", 2, in, OVE_F32, 4, t4), 3, h3);
}

/* [a][T1][hd] and [a][T2][hd] -> [a][T1 + T2][hd]. */
static int concat_pos(G *g, int a, int b) {
    const OvIrNode *na = &g->ir->nodes[a], *nb = &g->ir->nodes[b];
    int64_t d[3] = { na->dims[0], na->dims[1] + nb->dims[1], na->dims[2] };
    int in[2] = { a, b };
    return ovir_op(g->ir, "Concat", "opset1", "axis=\"1\"", 2, in, OVE_F32, 3, d);
}

/* One layer's attention: the rows' q [C][H*hd], their K and V (after RoPE,
 * [KV][C][hd], also the layer's outputs) and the past (P > 0: kp and vp
 * [KV][P][hd]) under the mask -> [C][H*hd]. */
static int attention(G *g, int q, int kc, int vc, int kp, int vp, int mask) {
    int64_t T = g->P + g->C, od[3] = { g->H, g->C, g->HD }, one = 1, flat[2] = { g->C, g->H * g->HD };
    int k = g->P ? concat_pos(g, kp, kc) : kc, v = g->P ? concat_pos(g, vp, vc) : vc;
    float scale = g->cfg->attn_scale > 0.0f ? g->cfg->attn_scale : 1.0f / sqrtf((float)g->HD);
    int sc = ovir_const(g->ir, OVE_F32, 1, &one, &scale, sizeof(scale));
    int a5[5] = { heads_first(g, q, g->H), repeat_kv(g, k, T), repeat_kv(g, v, T), mask, sc };
    int o = ovir_op(g->ir, "ScaledDotProductAttention", "opset13", "causal=\"false\"", 5, a5,
                    OVE_F32, 3, od);
    int64_t ord[3] = { 1, 0, 2 };
    return reshape(g, transpose(g, o, 3, ord), 2, flat);
}

/* ── The graph ───────────────────────────────────────────────────────── */

const char *ov_graph_supported(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc) {
    if (!cfg || !w) return "no model";
    if (w->layers_are_ternary || w->wcls_is_ternary) return "ternary weights";
    if (mc && (mc->is_moe || mc->has_mla || mc->has_linear_attn || mc->is_ssm ||
               mc->is_nemotron_h || mc->is_rwkv7))
        return "only dense attention models";
    if (mc && mc->has_qk_norm)
        return "Qwen3 with a head width other than dim / heads (Qwen3-0.6B) is not in the graph";
    if (mc && mc->attn_head_dim && mc->attn_head_dim != cfg->dim / cfg->n_heads)
        return "head width differs from dim/heads";
    if (cfg->act_type != 0) return "only SiLU MLPs";
    if (cfg->qk_norm_full || cfg->v_norm) return "a QK-norm over all heads (OLMo2) or a V norm";
    if (cfg->rope_dim && cfg->rope_dim != cfg->dim / cfg->n_heads) return "partial rotary";
    if (cfg->rope_factors_long) return "LongRoPE";
    if (cfg->swa_window || cfg->attn_softcap != 0.0f) return "sliding-window or soft-capped attention";
    if (cfg->n_heads % cfg->n_kv_heads) return "heads not a multiple of KV heads";
    if (cfg->dim % 32 || cfg->hidden_dim % 32) return "model width not a multiple of 32";
    if ((cfg->dim / cfg->n_heads) % 2) return "odd head width";
    for (int l = 0; l < cfg->n_layers; l++) {
        if ((w->rms_attn_sub_norm && w->rms_attn_sub_norm[l]) ||
            (w->rms_ffn_sub_norm && w->rms_ffn_sub_norm[l]) ||
            (w->rms_post_att_weight && w->rms_post_att_weight[l]) ||
            (w->rms_post_ffn_weight && w->rms_post_ffn_weight[l]))
            return "sub-norms or post-norms";
        const int t[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l],
                           w->w1_type[l], w->w2_type[l], w->w3_type[l] };
        /* Each projection's row width, as layer() builds it: the down
         * projection's rows are hidden_dim wide, the rest dim. */
        for (int i = 0; i < 7; i++) {
            const int64_t K = i == 5 ? cfg->hidden_dim : cfg->dim;
            if (t[i] != WEIGHT_TYPE_Q8_0 && t[i] != WEIGHT_TYPE_Q8_0_R16 &&
                t[i] != WEIGHT_TYPE_Q4_0 && row_bytes(gguf_of(t[i]), K) == 0)
                return "a projection type the graph does not read (trellis, Q2_0)";
        }
    }
    return NULL;
}

/* Layer l's QK-norm gains (Qwen3, head width dim / heads: the loader's
 * q35_attn_{q,k}_norm), k 0 for Q and 1 for K; NULL when the layer has none. */
static const float *qk_norm(const TransformerWeights *w, int l, int k) {
    float **n = k ? w->q35_attn_k_norm : w->q35_attn_q_norm;
    return n ? n[l] : NULL;
}

/* Layer l's blocks on the residual x; its K and V (the layer's outputs)
 * into kv[0] and kv[1]. */
static int layer(G *g, int l, int x, const int *tabs, int rot, int mask, int kp, int vp, int *kv) {
    const TransformerWeights *w = g->w;
    const int64_t C = g->C, D = g->D, qd = g->H * g->HD, kvd = g->KV * g->HD;
    int h = rmsnorm(g, x, w->rms_att_weight[l], D);
    int q = matmul_t(g, h, weight_node(g, w->wq[l], w->wq_type[l], qd, D), C, qd);
    int k = matmul_t(g, h, weight_node(g, w->wk[l], w->wk_type[l], kvd, D), C, kvd);
    int v = matmul_t(g, h, weight_node(g, w->wv[l], w->wv_type[l], kvd, D), C, kvd);
    /* The biases (Qwen2), then Qwen3's QK-norm, before RoPE, as attention.c. */
    q = add_bias(g, q, w->bq ? w->bq[l] : NULL, qd);
    k = add_bias(g, k, w->bk ? w->bk[l] : NULL, kvd);
    v = add_bias(g, v, w->bv ? w->bv[l] : NULL, kvd);
    const float *qn = qk_norm(w, l, 0), *kn = qk_norm(w, l, 1);
    if (qn) q = head_norm(g, q, g->H, qn);
    if (kn) k = head_norm(g, k, g->KV, kn);
    q = rope(g, q, g->H, rot, tabs[0], tabs[1]);
    k = heads_first(g, rope(g, k, g->KV, rot, tabs[2], tabs[3]), g->KV);
    v = heads_first(g, v, g->KV);
    kv[0] = k;
    kv[1] = v;
    int a = attention(g, q, k, v, kp, vp, mask);
    int o = matmul_t(g, a, weight_node(g, w->wo[l], w->wo_type[l], D, qd), C, D);
    x = bin(g, "Add", x, add_bias(g, o, w->bo ? w->bo[l] : NULL, D));
    h = rmsnorm(g, x, w->rms_ffn_weight[l], D);
    int64_t gd[2] = { C, g->F };
    int gt = matmul_t(g, h, weight_node(g, w->w1[l], w->w1_type[l], g->F, D), C, g->F);
    gt = ovir_op(g->ir, "Swish", "opset4", "", 1, &gt, OVE_F32, 2, gd);
    int up = matmul_t(g, h, weight_node(g, w->w3[l], w->w3_type[l], g->F, D), C, g->F);
    int dn = matmul_t(g, bin(g, "Multiply", gt, up), weight_node(g, w->w2[l], w->w2_type[l], D, g->F), C, D);
    return bin(g, "Add", x, dn);
}

int ov_graph_build(OvIr *ir, const Config *cfg, const TransformerWeights *w, int C, int P,
                   OvDequantFn dequant, char *err, size_t err_cap) {
    const char *why = ov_graph_supported(cfg, w, NULL);
    if (why || C < 1 || P < 0 || !dequant) {
        snprintf(err, err_cap, "%s", why ? why : "bad graph shape");
        return -1;
    }
    G g = { ir, cfg, w, dequant, C, P, cfg->dim, cfg->n_heads, cfg->n_kv_heads,
            cfg->dim / cfg->n_heads, cfg->hidden_dim, 0 };
    /* Step 1: the inputs, in ov_graph.h's order. */
    int64_t xd[2] = { C, g.D }, qd[2] = { C, g.H * g.HD }, kd[2] = { C, g.KV * g.HD };
    int64_t md[2] = { C, (int64_t)P + C }, pd[3] = { g.KV, P, g.HD };
    int x = ovir_param(ir, "x", OVE_F32, 2, xd);
    int tabs[4] = { ovir_param(ir, "cq", OVE_F32, 2, qd), ovir_param(ir, "sq", OVE_F32, 2, qd),
                    ovir_param(ir, "ck", OVE_F32, 2, kd), ovir_param(ir, "sk", OVE_F32, 2, kd) };
    int mask = ovir_param(ir, "mask", OVE_F32, 2, md);
    int *past = (int *)calloc((size_t)cfg->n_layers * 2, sizeof(int));
    int *kv = (int *)calloc((size_t)cfg->n_layers * 2, sizeof(int));
    if (!past || !kv) {
        free(past);
        free(kv);
        snprintf(err, err_cap, "out of memory");
        return -1;
    }
    char name[32];
    for (int l = 0; P && l < cfg->n_layers; l++) {
        snprintf(name, sizeof(name), "kp%d", l);
        past[2 * l] = ovir_param(ir, name, OVE_F32, 3, pd);
        snprintf(name, sizeof(name), "vp%d", l);
        past[2 * l + 1] = ovir_param(ir, name, OVE_F32, 3, pd);
    }
    /* Step 2: the layers. */
    int rot = rope_rot(&g);
    int x_out = x;
    for (int l = 0; l < cfg->n_layers; l++)
        x_out = layer(&g, l, x_out, tabs, rot, mask, past[2 * l], past[2 * l + 1], kv + 2 * l);
    /* Step 3: the outputs, in ov_graph.h's order. OpenVINO numbers a
     * model's outputs in the order of their Result layers in the IR; the
     * module checks the compiled outputs' shapes. */
    ovir_result(ir, x_out);
    for (int i = 0; i < 2 * cfg->n_layers; i++) ovir_result(ir, kv[i]);
    free(past);
    free(kv);
    if (g.failed || ir->oom) {
        snprintf(err, err_cap, "%s", ir->oom ? "out of memory building the graph"
                                             : "a weight could not be read (dequant)");
        return -1;
    }
    return 0;
}

void ov_graph_rope(const Config *cfg, const float *freq, int C, int pos0, int n, float *cq,
                   float *sq, float *ck, float *sk) {
    const int hd = cfg->dim / cfg->n_heads, half = hd / 2, H = cfg->n_heads, KV = cfg->n_kv_heads;
    const int neox = cfg->rope_layout == ROPE_LAYOUT_NEOX;
    const float fs = cfg->rope_freq_scale, ef = cfg->rope_yarn_ext_factor;
    const float af = cfg->rope_yarn_attn_factor;
    float corr[2] = { 0.0f, 0.0f };
    if (ef != 0.0f)
        rope_yarn_corr(corr, hd, cfg->rope_theta, cfg->rope_orig_ctx_len, cfg->rope_yarn_beta_fast,
                       cfg->rope_yarn_beta_slow);
    for (int r = 0; r < C; r++) {
        int p = pos0 + (r < n ? r : n - 1);
        for (int i = 0; i < half; i++) {
            /* math/rope.c's angles, YaRN included. */
            float ms, th = rope_yarn_angle(freq, i, p, fs, ef, af, corr, &ms);
            float c = cosf(th) * ms, s = sinf(th) * ms;
            int a = neox ? i : 2 * i, b = neox ? i + half : 2 * i + 1;
            for (int h = 0; h < H; h++) {
                float *rc = cq + ((size_t)r * H + h) * hd, *rs = sq + ((size_t)r * H + h) * hd;
                rc[a] = rc[b] = c;
                rs[a] = rs[b] = s;
            }
            for (int h = 0; h < KV; h++) {
                float *rc = ck + ((size_t)r * KV + h) * hd, *rs = sk + ((size_t)r * KV + h) * hd;
                rc[a] = rc[b] = c;
                rs[a] = rs[b] = s;
            }
        }
    }
}

void ov_graph_mask(int C, int P, int pos0, int n, float *mask) {
    const int T = P + C;
    for (int r = 0; r < C; r++) {
        float *m = mask + (size_t)r * T;
        for (int j = 0; j < T; j++) m[j] = -30000.0f;
        if (r >= n) {   /* padding: itself only, so its softmax has a term */
            m[P + r] = 0.0f;
            continue;
        }
        for (int j = 0; j < pos0 && j < P; j++) m[j] = 0.0f;
        for (int j = 0; j <= r; j++) m[P + j] = 0.0f;
    }
}
