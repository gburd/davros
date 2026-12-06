/*
 * quant/quant_mix.c: see quant/quant_mix.h.
 *
 * Ported from llama.cpp's src/llama-quant.cpp (commit 7d7f028), MIT License,
 * Copyright (c) 2023-2026 The ggml authors (full notice in
 * src/quant/kquant.c).  The branches for file types davros cannot write
 * (IQ*, TQ*, MXFP4, Q1_0, Q2_0) and for architectures davros does not run
 * (glm5-next, muse-spark, limite, metis16, kimi-k31, xing4_0,
 * vllm-decision2) are left out; the rest keep llama.cpp's order and
 * conditions so the same model gets the same types.
 */
#include "quant/quant_mix.h"
#include "core/gguf_reader.h"
#include "quant/kquant.h"
#include "quant/rht.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>
#include "core/compat.h"   /* strcasecmp on MSVC */

typedef enum {
    CAT_TOKEN_EMBD, CAT_OUTPUT, CAT_ATTN_Q, CAT_ATTN_K, CAT_ATTN_V, CAT_ATTN_QKV,
    CAT_ATTN_KV_B, CAT_ATTN_OUTPUT, CAT_ATTN_GATE, CAT_FFN_UP, CAT_FFN_GATE,
    CAT_FFN_DOWN, CAT_FFN_LATENT, CAT_OTHER
} Category;

static int has(const char *name, const char *s) { return strstr(name, s) != NULL; }
static int starts(const char *name, const char *s) { return strncmp(name, s, strlen(s)) == 0; }

static int is_token_embd(const char *n) {
    return strcmp(n, "token_embd.weight") == 0 || strcmp(n, "per_layer_token_embd.weight") == 0;
}

/* tensor_get_category, in llama.cpp's order of tests. */
static Category category(const char *n) {
    if (strcmp(n, "output.weight") == 0) return CAT_OUTPUT;
    if (is_token_embd(n)) return CAT_TOKEN_EMBD;
    if (has(n, "attn_qkv.weight") || has(n, "attn_qkv_gate.weight")) return CAT_ATTN_QKV;
    if (has(n, "attn_kv_b.weight")) return CAT_ATTN_KV_B;
    if (has(n, "attn_v.weight")) return CAT_ATTN_V;
    if (has(n, "attn_k.weight")) return CAT_ATTN_K;
    if (has(n, "attn_q.weight")) return CAT_ATTN_Q;
    if (has(n, "attn_output.weight")) return CAT_ATTN_OUTPUT;
    if (has(n, "ffn_up")) return CAT_FFN_UP;
    if (has(n, "ffn_gate")) return CAT_FFN_GATE;
    if (has(n, "ffn_latent")) return CAT_FFN_LATENT;
    if (has(n, "attn_gate.weight")) return CAT_ATTN_GATE;
    if (has(n, "ffn_down")) return CAT_FFN_DOWN;
    return CAT_OTHER;
}

static int is_attn_v(Category c) {
    return c == CAT_ATTN_V || c == CAT_ATTN_QKV || c == CAT_ATTN_KV_B;
}

static const struct { const char *name; int ftype; } g_ftypes[] = {
    { "Q4_0", QMIX_FTYPE_Q4_0 },     { "Q4_1", QMIX_FTYPE_Q4_1 },     { "Q5_0", QMIX_FTYPE_Q5_0 },
    { "Q5_1", QMIX_FTYPE_Q5_1 },     { "Q2_K", QMIX_FTYPE_Q2_K },     { "Q2_K_S", QMIX_FTYPE_Q2_K_S },
    { "Q3_K", QMIX_FTYPE_Q3_K_M },   { "Q3_K_S", QMIX_FTYPE_Q3_K_S }, { "Q3_K_M", QMIX_FTYPE_Q3_K_M },
    { "Q3_K_L", QMIX_FTYPE_Q3_K_L }, { "Q4_K", QMIX_FTYPE_Q4_K_M },   { "Q4_K_S", QMIX_FTYPE_Q4_K_S },
    { "Q4_K_M", QMIX_FTYPE_Q4_K_M }, { "Q5_K", QMIX_FTYPE_Q5_K_M },   { "Q5_K_S", QMIX_FTYPE_Q5_K_S },
    { "Q5_K_M", QMIX_FTYPE_Q5_K_M }, { "Q6_K", QMIX_FTYPE_Q6_K },     { "Q8_0", QMIX_FTYPE_Q8_0 },
    { "F16", QMIX_FTYPE_F16 },       { "BF16", QMIX_FTYPE_BF16 },     { "F32", QMIX_FTYPE_ALL_F32 },
    { "TR1", QMIX_FTYPE_TR1 },       { "TR2", QMIX_FTYPE_TR2 },       { "TR3", QMIX_FTYPE_TR3 },
    { "TR4", QMIX_FTYPE_TR4 },
};

int qmix_trellis_k(int type) {
    return type >= QMIX_TYPE_TR(1) && type <= QMIX_TYPE_TR(4) ? type - QMIX_TYPE_TR(0) : 0;
}

int qmix_ftype_parse(const char *s, int *ftype, const char **canon) {
    for (size_t i = 0; i < sizeof(g_ftypes) / sizeof(g_ftypes[0]); i++)
        if (strcasecmp(s, g_ftypes[i].name) == 0) {
            *ftype = g_ftypes[i].ftype;
            if (canon) *canon = g_ftypes[i].name;
            return 0;
        }
    return -1;
}

int qmix_type_parse(const char *s) {
    if ((s[0] == 't' || s[0] == 'T') && (s[1] == 'r' || s[1] == 'R') && s[2] >= '1' && s[2] <= '4' &&
        !s[3])
        return QMIX_TYPE_TR(s[2] - '0');
    for (int t = 0; t < GGUF_TYPE_COUNT; t++) {
        const char *n = gguf_type_name((GGUFType)t);
        if (strcmp(n, "UNKNOWN") != 0 && strcasecmp(n, s) == 0)
            return kq_type_block(t) ? t : -1;
    }
    return -1;
}

int qmix_default_type(int ftype) {
    switch (ftype) {
    case QMIX_FTYPE_Q4_0: return GGUF_TYPE_Q4_0;
    case QMIX_FTYPE_Q4_1: return GGUF_TYPE_Q4_1;
    case QMIX_FTYPE_Q5_0: return GGUF_TYPE_Q5_0;
    case QMIX_FTYPE_Q5_1: return GGUF_TYPE_Q5_1;
    case QMIX_FTYPE_Q8_0: return GGUF_TYPE_Q8_0;
    case QMIX_FTYPE_F16: return GGUF_TYPE_F16;
    case QMIX_FTYPE_BF16: return GGUF_TYPE_BF16;
    case QMIX_FTYPE_ALL_F32: return GGUF_TYPE_F32;
    case QMIX_FTYPE_Q2_K_S: case QMIX_FTYPE_Q2_K: return GGUF_TYPE_Q2_K;
    case QMIX_FTYPE_Q3_K_S: case QMIX_FTYPE_Q3_K_M: case QMIX_FTYPE_Q3_K_L: return GGUF_TYPE_Q3_K;
    case QMIX_FTYPE_Q4_K_S: case QMIX_FTYPE_Q4_K_M: return GGUF_TYPE_Q4_K;
    case QMIX_FTYPE_Q5_K_S: case QMIX_FTYPE_Q5_K_M: return GGUF_TYPE_Q5_K;
    case QMIX_FTYPE_Q6_K: return GGUF_TYPE_Q6_K;
    case QMIX_FTYPE_TR1: case QMIX_FTYPE_TR2: case QMIX_FTYPE_TR3: case QMIX_FTYPE_TR4:
        return QMIX_TYPE_TR(ftype - QMIX_FTYPE_TR1 + 1);
    default: return -1;
    }
}

static int is_quantized(int type) {
    return type != GGUF_TYPE_F32 && type != GGUF_TYPE_F16 && type != GGUF_TYPE_BF16;
}

/* tensor_allows_quantization without the per-architecture lists. */
int qmix_allows(const char *n, int n_dims) {
    static const char *const never[] = {
        "_norm.weight", "ffn_gate_inp.weight", "ffn_gate_tid2eid.weight", "engram_gate.weight",
        "altup", "laurel", "per_layer_model_proj", "ssm_conv1d", "shortconv.conv.weight",
        "conv2d_spatial.weight", "conv_dw", "indexer.k_proj.weight", "indexer.q_proj.weight",
        "time_mix_first.weight", "time_mix_w0.weight", "time_mix_w1.weight", "time_mix_w2.weight",
        "time_mix_v0.weight", "time_mix_v1.weight", "time_mix_v2.weight", "time_mix_a0.weight",
        "time_mix_a1.weight", "time_mix_a2.weight", "time_mix_g1.weight", "time_mix_g2.weight",
        "time_mix_decay_w1.weight", "time_mix_decay_w2.weight", "time_mix_lerp_fused.weight",
        "attn_rel_b.weight", ".position_embd", "sam.pos_embd", "sam.neck.", "sam.net_",
        ".rel_pos", ".patch_embd", ".patch_merger", "a.rvq.codebook", "mm.a.code_embd",
    };
    if (n_dims < 2) return 0;
    size_t len = strlen(n);
    if (len < 6 || strcmp(n + len - 6, "weight") != 0) return 0;
    for (size_t i = 0; i < sizeof(never) / sizeof(never[0]); i++)
        if (has(n, never[i])) return 0;
    if (strcmp(n, "position_embd.weight") == 0 || strcmp(n, "token_types.weight") == 0) return 0;
    if (starts(n, "a.conv1d.") || starts(n, "a.gen.wav.quant.")) return 0;
    return 1;
}

static int layer_of(const char *n) {
    int l = -1;
    if (sscanf(n, "blk.%d.", &l) != 1) return -1;
    return l;
}

int qmix_name_cmp(const char *a, const char *b) {
    int la = layer_of(a), lb = layer_of(b);
    if (la != lb) return la < lb ? -1 : 1;
    return strcmp(a, b);
}

void qmix_prepare(QmixState *qs, const char *const *names, int n) {
    qs->has_tied_embeddings = 1;
    qs->n_attention_wv = 0;
    for (int i = 0; i < n; i++) {
        Category c = category(names[i]);
        if (is_attn_v(c)) qs->n_attention_wv++;
        if (c == CAT_OUTPUT) qs->has_tied_embeddings = 0;
    }
}

static int use_more_bits(int i_layer, int n_layers) {
    return i_layer < n_layers / 8 || i_layer >= 7 * n_layers / 8 || (i_layer - n_layers / 8) % 3 == 2;
}

/* layer_info: with experts the layer comes from the name, else the counter. */
static int layer_index(const QmixState *qs, int counter, const char *name) {
    if (qs->n_expert > 1) {
        int l = layer_of(name);
        return l >= 0 ? l : counter;
    }
    return counter;
}

static int type_output(const QmixState *qs, int t, int64_t nx) {
    if (qs->falcon || nx % kq_type_block(t) != 0) return GGUF_TYPE_Q8_0;
    if (t != GGUF_TYPE_Q8_0) return GGUF_TYPE_Q6_K;
    return t;
}

static int type_attn_v(QmixState *qs, int t) {
    int f = qs->ftype;
    if (f == QMIX_FTYPE_Q2_K) t = qs->n_gqa >= 4 ? GGUF_TYPE_Q4_K : GGUF_TYPE_Q3_K;
    else if (f == QMIX_FTYPE_Q2_K_S && qs->n_gqa >= 4) t = GGUF_TYPE_Q4_K;
    else if (f == QMIX_FTYPE_Q3_K_M) t = qs->i_attention_wv < 2 ? GGUF_TYPE_Q5_K : GGUF_TYPE_Q4_K;
    else if (f == QMIX_FTYPE_Q3_K_L) t = GGUF_TYPE_Q5_K;
    else if ((f == QMIX_FTYPE_Q4_K_M || f == QMIX_FTYPE_Q5_K_M) &&
             use_more_bits(qs->i_attention_wv, qs->n_attention_wv)) t = GGUF_TYPE_Q6_K;
    else if (f == QMIX_FTYPE_Q4_K_S && qs->i_attention_wv < 4) t = GGUF_TYPE_Q5_K;
    if (qs->is_70b && (t == GGUF_TYPE_Q3_K || t == GGUF_TYPE_Q4_K)) t = GGUF_TYPE_Q5_K;
    if (qs->n_expert == 8) t = GGUF_TYPE_Q8_0;
    qs->i_attention_wv++;
    return t;
}

static int type_ffn_down(QmixState *qs, int t, const char *name) {
    int f = qs->ftype, i = layer_index(qs, qs->i_ffn_down, name), n = qs->n_layer;
    if (f == QMIX_FTYPE_Q2_K) t = GGUF_TYPE_Q3_K;
    else if (f == QMIX_FTYPE_Q2_K_S) {
        if (i < n / 8) t = GGUF_TYPE_Q4_K;
    } else if (f == QMIX_FTYPE_Q3_K_M) {
        t = i < n / 16 ? GGUF_TYPE_Q5_K
          : !qs->falcon || use_more_bits(i, n) ? GGUF_TYPE_Q4_K : GGUF_TYPE_Q3_K;
    } else if (f == QMIX_FTYPE_Q3_K_L) {
        t = qs->falcon ? GGUF_TYPE_Q4_K : GGUF_TYPE_Q5_K;
    } else if (f == QMIX_FTYPE_Q4_K_M) {
        if (qs->falcon)
            t = i < n / 16 ? GGUF_TYPE_Q6_K : use_more_bits(i, n) ? GGUF_TYPE_Q5_K : GGUF_TYPE_Q4_K;
        else if (use_more_bits(i, n)) t = GGUF_TYPE_Q6_K;
    } else if (f == QMIX_FTYPE_Q5_K_M && use_more_bits(i, n)) {
        t = GGUF_TYPE_Q6_K;
    } else if (f == QMIX_FTYPE_Q4_K_S && !qs->falcon && i < n / 8) {
        t = GGUF_TYPE_Q5_K;
    } else if ((f == QMIX_FTYPE_Q4_0 || f == QMIX_FTYPE_Q5_0) && qs->has_imatrix && i < n / 8) {
        t = f == QMIX_FTYPE_Q4_0 ? GGUF_TYPE_Q4_1 : GGUF_TYPE_Q5_1;
    }
    qs->i_ffn_down++;
    return t;
}

static int type_attn_output(const QmixState *qs, int t) {
    int f = qs->ftype;
    if (qs->falcon) return f == QMIX_FTYPE_Q3_K_L ? GGUF_TYPE_Q4_K : t;
    if (qs->n_expert == 8) {
        if (f == QMIX_FTYPE_Q2_K || f == QMIX_FTYPE_Q3_K_S || f == QMIX_FTYPE_Q3_K_M ||
            f == QMIX_FTYPE_Q4_K_S || f == QMIX_FTYPE_Q4_K_M) t = GGUF_TYPE_Q5_K;
        return t;
    }
    if (f == QMIX_FTYPE_Q2_K) t = GGUF_TYPE_Q3_K;
    else if (f == QMIX_FTYPE_Q3_K_M) t = GGUF_TYPE_Q4_K;
    else if (f == QMIX_FTYPE_Q3_K_L) t = GGUF_TYPE_Q5_K;
    return t;
}

/* llama_tensor_get_type_impl for the file types davros writes. */
static int mix_type(QmixState *qs, int t, const char *name, int64_t nx, Category c) {
    int f = qs->ftype;
    if (c == CAT_OUTPUT || (qs->has_tied_embeddings && c == CAT_TOKEN_EMBD)) return type_output(qs, t, nx);
    if (c == CAT_TOKEN_EMBD) return t;
    if (is_attn_v(c)) return type_attn_v(qs, t);
    if (c == CAT_ATTN_K) return qs->n_expert == 8 ? GGUF_TYPE_Q8_0 : t;
    if (c == CAT_FFN_DOWN) return type_ffn_down(qs, t, name);
    if (c == CAT_ATTN_OUTPUT) return type_attn_output(qs, t);
    if (c == CAT_ATTN_QKV) {
        if (f == QMIX_FTYPE_Q3_K_M || f == QMIX_FTYPE_Q3_K_L) return GGUF_TYPE_Q4_K;
        if (f == QMIX_FTYPE_Q4_K_M) return GGUF_TYPE_Q5_K;
        if (f == QMIX_FTYPE_Q5_K_M) return GGUF_TYPE_Q6_K;
        return t;
    }
    /* ffn_gate/ffn_up change only for IQ3_XS, which davros does not write;
     * the counters still advance as llama.cpp's do. */
    if (c == CAT_FFN_GATE) qs->i_ffn_gate++;
    if (c == CAT_FFN_UP) qs->i_ffn_up++;
    return t;
}

/* tensor_type_fallback: a row that is not a whole number of blocks. */
static int fallback(QmixState *qs, const char *name, int64_t ncols, int t) {
    int blk = kq_type_block(t);
    if (ncols % blk == 0) return t;
    int r = t;
    switch (t) {
    case GGUF_TYPE_Q2_K: case GGUF_TYPE_Q3_K: r = GGUF_TYPE_Q4_0; break;
    case GGUF_TYPE_Q4_K: r = GGUF_TYPE_Q5_0; break;
    case GGUF_TYPE_Q5_K: r = GGUF_TYPE_Q5_1; break;
    case GGUF_TYPE_Q6_K: r = GGUF_TYPE_Q8_0; break;
    default: break;
    }
    if (ncols % kq_type_block(r) != 0) r = GGUF_TYPE_F16;
    fprintf(stderr, "[quantize] %s: %lld columns are not a whole number of %s blocks: %s\n",
            name, (long long)ncols, gguf_type_name((GGUFType)t), gguf_type_name((GGUFType)r));
    qs->n_fallback++;
    return r;
}

/* Whether pattern is a run of whole dot-separated components of name:
 * "output" matches output.weight but not blk.0.attn_output.weight, "attn_q"
 * and "blk.0.attn_q" match blk.0.attn_q.weight, "blk.1" does not match
 * blk.10.ffn_down.weight.  A pattern's own leading or trailing dot is a part
 * boundary, so "blk.1." (the substring idiom for one layer) means "blk.1". */
int qmix_pattern_matches(const char *name, const char *pattern) {
    const size_t n = strlen(pattern);
    if (strspn(pattern, ".") == n) return 0;   /* empty, or dots alone */
    for (const char *p = strstr(name, pattern); p; p = strstr(p + 1, pattern)) {
        const int starts_part = p == name || p[-1] == '.' || pattern[0] == '.';
        const int ends_part = p[n] == '\0' || p[n] == '.' || pattern[n - 1] == '.';
        if (starts_part && ends_part) return 1;
    }
    return 0;
}

int qmix_override_index(const QmixState *qs, const char *name) {
    for (int i = 0; i < qs->n_ov; i++)
        if (qmix_pattern_matches(name, qs->ov[i].pattern)) return i;
    return -1;
}

/* The first --tensor-type pattern that matches the name. */
static const QmixOverride *override_for(const QmixState *qs, const char *name) {
    const int i = qmix_override_index(qs, name);
    return i < 0 ? NULL : &qs->ov[i];
}

/* Whether a trellis code can hold this tensor: a 2-D projection the
 * loader runs as WEIGHT_TYPE_TRELLIS, of a width the RHT covers. */
int qmix_trellis_fits(const char *name, int n_dims, int64_t ne0) {
    const Category c = category(name);
    int a, p;
    if (n_dims != 2 || ne0 > (1 << 24) || tr_rht_factor((int)ne0, &a, &p) != 0) return 0;
    return c == CAT_ATTN_Q || c == CAT_ATTN_K || c == CAT_ATTN_V || c == CAT_ATTN_QKV ||
           c == CAT_ATTN_OUTPUT || c == CAT_FFN_UP || c == CAT_FFN_GATE || c == CAT_FFN_DOWN;
}

/* A trellis type asked of a tensor (from the file type when `asked` is 0,
 * an override when 1): kept, or the Q8_0 floor. */
static int trellis_or_floor(QmixState *qs, const char *name, int n_dims, int64_t ne0, int t,
                            int asked) {
    if (qmix_trellis_fits(name, n_dims, ne0)) return t;
    const int r = ne0 % 32 == 0 ? GGUF_TYPE_Q8_0 : GGUF_TYPE_F16;
    const Category c = category(name);
    /* The embedding and head take the floor by design (the file type's rule). */
    if (!asked && (c == CAT_TOKEN_EMBD || c == CAT_OUTPUT)) return r;
    fprintf(stderr, "[quantize] %s: a trellis code does not fit (%lld columns, or not a "
                    "projection): %s\n", name, (long long)ne0, gguf_type_name((GGUFType)r));
    qs->n_fallback++;
    return r;
}

int qmix_tensor_type(QmixState *qs, const char *name, int n_dims, int64_t ne0, int cur_type) {
    if (!qmix_allows(name, n_dims)) return cur_type;
    int t = qmix_default_type(qs->ftype);
    if (!is_quantized(t)) return t;
    const QmixOverride *o = override_for(qs, name);
    if (o) t = o->type;
    else if (!qs->pure && !qmix_trellis_k(t)) t = mix_type(qs, t, name, ne0, category(name));
    if (qmix_trellis_k(t)) return trellis_or_floor(qs, name, n_dims, ne0, t, o != NULL);
    return fallback(qs, name, ne0, t);
}

int qmix_requires_imatrix(const char *name, int type, int ftype) {
    if (is_token_embd(name) || strcmp(name, "output.weight") == 0) return 0;
    return type == GGUF_TYPE_Q2_K && ftype == QMIX_FTYPE_Q2_K_S;
}
