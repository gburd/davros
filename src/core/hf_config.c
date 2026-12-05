/*
 * core/hf_config.c: a Hugging Face checkpoint's config.json and safetensors
 * shards as GGUF metadata and GGUF-named tensors (core/src_model_build.h).
 *
 * What is written follows llama.cpp's convert_hf_to_gguf.py (conversion/
 * base.py TextModel.set_gguf_parameters, conversion/llama.py, qwen.py) and
 * gguf-py's tensor_mapping.py, at llama.cpp 7d7f028:
 *   - the <arch>.* keys from config.json;
 *   - HF tensor names mapped to GGUF names, shapes reversed (dims[0]
 *     innermost);
 *   - 1-D tensors and norms as F32 (the converter stores them so);
 *   - llama-family attn_q / attn_k rows permuted (LlamaModel.permute), since
 *     the GGUF path runs llama with the NORM RoPE pair layout;
 *   - Llama 3 "rope_type: llama3" scaling as an F32 rope_freqs.weight
 *     (LlamaModel.generate_extra_tensors).
 * Architectures: llama (SmolLM2, Llama 3.x), mistral and mixtral (converted
 * as llama), qwen2, qwen3, qwen3_moe (per-expert tensors stacked into
 * ffn_*_exps), gemma2, gemma3 (text), phi3, gpt_oss (MXFP4 expert
 * blocks repacked to GGUF's MXFP4), and the bert and nomic_bert embedding
 * encoders (conversion/bert.py). Others are refused by name.
 */
#include "core/src_model_build.h"
#include "core/f16.h"
#include "core/hf_quant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ── config.json values ──────────────────────────────────────────────────── */

static const JsonValue *cfg_get(const JsonValue *cfg, const char *key) {
    const JsonValue *v = json_value_get(cfg, key);
    return v && v->type != JV_NULL ? v : NULL;
}

/* An integer member, or def when absent or not a number. */
static long cfg_int(const JsonValue *cfg, const char *key, long def) {
    const JsonValue *v = cfg_get(cfg, key);
    return v && v->type == JV_NUM ? strtol(v->s, NULL, 10) : def;
}

static double cfg_num(const JsonValue *cfg, const char *key, double def) {
    const JsonValue *v = cfg_get(cfg, key);
    return v && v->type == JV_NUM ? strtod(v->s, NULL) : def;
}

/* 1 when member key is the JSON value true. */
static int cfg_bool_true(const JsonValue *cfg, const char *key) {
    const JsonValue *v = cfg_get(cfg, key);
    return v && v->type == JV_BOOL && v->b;
}

/* ── Architectures ───────────────────────────────────────────────────────── */

enum { FAM_DENSE = 0, FAM_GEMMA2, FAM_GEMMA3, FAM_PHI3, FAM_GPT_OSS, FAM_BERT, FAM_NOMIC,
       FAM_STARCODER2, FAM_ZAMBA2 };

typedef struct {
    const char *model_type; /* config.json "model_type" */
    const char *arch; /* GGUF general.architecture */
    int permute_qk; /* llama family: undo HF's RoPE row order */
    int family; /* FAM_*: per-family names and metadata */
} HfArch;

static const HfArch k_archs[] = { { "llama", "llama", 1, FAM_DENSE },
                                  { "mistral", "llama", 1, FAM_DENSE },
                                  { "mixtral", "llama", 1, FAM_DENSE },
                                  { "qwen2", "qwen2", 0, FAM_DENSE },
                                  { "qwen3", "qwen3", 0, FAM_DENSE },
                                  { "qwen3_moe", "qwen3moe", 0, FAM_DENSE },
                                  { "gemma2", "gemma2", 0, FAM_GEMMA2 },
                                  { "gemma3_text", "gemma3", 0, FAM_GEMMA3 },
                                  { "phi3", "phi3", 0, FAM_PHI3 },
                                  { "starcoder2", "starcoder2", 0, FAM_STARCODER2 },
                                  { "zamba2", "zamba2", 0, FAM_ZAMBA2 },
                                  { "gpt_oss", "gpt-oss", 0, FAM_GPT_OSS },
                                  { "bert", "bert", 0, FAM_BERT },
                                  { "nomic_bert", "nomic-bert", 0, FAM_NOMIC },
                                  { NULL, NULL, 0, 0 } };

static const HfArch *hf_arch_find(const char *model_type) {
    for (int i = 0; k_archs[i].model_type; i++)
        if (strcmp(k_archs[i].model_type, model_type) == 0) return &k_archs[i];
    return NULL;
}

/* ── Tensor names ────────────────────────────────────────────────────────── */

/* A per-expert tensor "model.layers.L.mlp.experts.E.<gate|up|down>_proj.weight"
 * (qwen3_moe) or "...block_sparse_moe.experts.E.<w1|w3|w2>.weight" (mixtral):
 * 1 with *layer, *expert and *which (0 gate, 1 up, 2 down). */
static int hf_expert_name(const char *hf, long *layer, long *expert, int *which) {
    const char *pre = "model.layers.";
    if (strncmp(hf, pre, strlen(pre)) != 0) return 0;
    char *end = NULL;
    *layer = strtol(hf + strlen(pre), &end, 10);
    if (end == hf + strlen(pre) || *end != '.' || *layer < 0 || *layer > 100000) return 0;
    const char *rest = end + 1;
    static const char *const prefixes[] = { "mlp.experts.", "block_sparse_moe.experts." };
    static const char *const names[2][3] = { { "gate_proj.weight", "up_proj.weight",
                                               "down_proj.weight" },
                                             { "w1.weight", "w3.weight", "w2.weight" } };
    for (int p = 0; p < 2; p++) {
        size_t n = strlen(prefixes[p]);
        if (strncmp(rest, prefixes[p], n) != 0) continue;
        *expert = strtol(rest + n, &end, 10);
        if (end == rest + n || *end != '.' || *expert < 0 || *expert > 65535) return 0;
        for (int w = 0; w < 3; w++)
            if (strcmp(end + 1, names[p][w]) == 0) {
                *which = w;
                return 1;
            }
    }
    return 0;
}

/* BertModel's names (conversion/bert.py filter_tensors, tensor_mapping.py):
 * a "bert." prefix and gamma/beta suffixes are normalized first; the pooler
 * and the pretraining heads are dropped (0). */
static int bert_tensor_name(const char *hf, char *out, size_t cap) {
    static const struct {
        const char *hf, *gguf;
    } top[] = {
        { "embeddings.word_embeddings", "token_embd" },
        { "embeddings.token_type_embeddings", "token_types" },
        { "embeddings.position_embeddings", "position_embd" },
        { "embeddings.LayerNorm", "token_embd_norm" },
        { "emb_ln", "token_embd_norm" },
    };
    static const struct {
        const char *hf, *gguf;
    } layer[] = {
        /* nomic-bert (encoder.layers.L.*) */
        { "attn.Wqkv", "attn_qkv" },
        { "attn.out_proj", "attn_output" },
        { "mlp.fc11", "ffn_up" },
        { "mlp.fc12", "ffn_gate" },
        { "mlp.fc2", "ffn_down" },
        { "norm1", "attn_output_norm" },
        { "norm2", "layer_output_norm" },
        /* bert (encoder.layer.L.*) */
        { "attention.self.query", "attn_q" },
        { "attention.self.key", "attn_k" },
        { "attention.self.value", "attn_v" },
        { "attention.output.dense", "attn_output" },
        { "attention.output.LayerNorm", "attn_output_norm" },
        { "intermediate.dense", "ffn_up" },
        { "output.dense", "ffn_down" },
        { "output.LayerNorm", "layer_output_norm" },
    };
    char n[GGUF_MAX_KEY_LEN];
    snprintf(n, sizeof(n), "%s", strncmp(hf, "bert.", 5) == 0 ? hf + 5 : hf);
    size_t len = strlen(n);
    const char *suffix = NULL;
    if (len > 6 && !strcmp(n + len - 6, ".gamma")) {
        n[len - 6] = '\0';
        suffix = "weight";
    } else if (len > 5 && !strcmp(n + len - 5, ".beta")) {
        n[len - 5] = '\0';
        suffix = "bias";
    } else if (len > 7 && !strcmp(n + len - 7, ".weight")) {
        n[len - 7] = '\0';
        suffix = "weight";
    } else if (len > 5 && !strcmp(n + len - 5, ".bias")) {
        n[len - 5] = '\0';
        suffix = "bias";
    }
    if (!strcmp(n, "embeddings.position_ids") || !strncmp(n, "pooler.", 7) ||
        !strncmp(n, "cls.", 4))
        return 0;
    if (!suffix) return -1;
    for (size_t i = 0; i < sizeof(top) / sizeof(top[0]); i++)
        if (!strcmp(n, top[i].hf)) {
            snprintf(out, cap, "%s.%s", top[i].gguf, suffix);
            return 1;
        }
    const char *pre = strncmp(n, "encoder.layers.", 15) == 0 ? "encoder.layers." : "encoder.layer.";
    if (strncmp(n, pre, strlen(pre)) != 0) return -1;
    char *end = NULL;
    long l = strtol(n + strlen(pre), &end, 10);
    if (end == n + strlen(pre) || *end != '.' || l < 0 || l > 100000) return -1;
    for (size_t i = 0; i < sizeof(layer) / sizeof(layer[0]); i++)
        if (!strcmp(end + 1, layer[i].hf)) {
            snprintf(out, cap, "blk.%ld.%s.%s", l, layer[i].gguf, suffix);
            return 1;
        }
    return -1;
}

/* HF name -> GGUF name into out (cap bytes). 1 when mapped, 0 when the name
 * is one the converter drops (rotary_emb.inv_freq; Gemma 2's lm_head), -1
 * when unknown. Gemma's four norms per layer and Phi-3's fused projections
 * have names of their own (tensor_mapping.py). */
/* Zamba2 (transformers modeling_zamba2.py): davros's own GGUF names, since
 * llama.cpp has no zamba2 arch. Every layer has a Mamba-2 mixer
 * ("model.layers.L.mamba." or, in a hybrid layer, ".mamba_decoder.mamba.")
 * named as llama.cpp's mamba2; a hybrid layer adds zamba_linear and its
 * adapters, list entry k of the shared block's adapter lists belonging to
 * the k-th hybrid layer (hybrid[k]). The shared block itself is
 * "shared.*" (num_mem_blocks 1: every hybrid layer's shared_transformer is
 * one tensor set). 1 with out set, 0 to drop the tensor, -1 unknown. */
static int zamba2_tensor_name(const char *hf, const int *hybrid, int n_hybrid, char *out,
                              size_t cap) {
    static const struct {
        const char *hf, *gguf;
    } mamba[] = {
        { "input_layernorm.weight", "attn_norm.weight" },
        { "mamba.in_proj.weight", "ssm_in.weight" },
        { "mamba.out_proj.weight", "ssm_out.weight" },
        { "mamba.conv1d.weight", "ssm_conv1d.weight" },
        { "mamba.conv1d.bias", "ssm_conv1d.bias" },
        { "mamba.dt_bias", "ssm_dt.bias" },
        { "mamba.A_log", "ssm_a" },
        { "mamba.D", "ssm_d" },
        { "mamba.norm.weight", "ssm_norm.weight" },
    };
    static const struct {
        const char *hf, *gguf;
    } shared[] = {
        { "input_layernorm.weight", "attn_norm.weight" },
        { "pre_ff_layernorm.weight", "ffn_norm.weight" },
        { "self_attn.q_proj.weight", "attn_q.weight" },
        { "self_attn.k_proj.weight", "attn_k.weight" },
        { "self_attn.v_proj.weight", "attn_v.weight" },
        { "self_attn.o_proj.weight", "attn_output.weight" },
        { "feed_forward.gate_up_proj.weight", "ffn_gate_up.weight" },
        { "feed_forward.down_proj.weight", "ffn_down.weight" },
    };
    static const struct {
        const char *hf, *gguf;
    } adapter[] = {
        { "self_attn.linear_q_adapter_list.", "zamba_q_lora" },
        { "self_attn.linear_k_adapter_list.", "zamba_k_lora" },
        { "self_attn.linear_v_adapter_list.", "zamba_v_lora" },
        { "feed_forward.gate_up_proj_adapter_list.", "zamba_gate_up_lora" },
    };
    if (strcmp(hf, "model.embed_tokens.weight") == 0)
        return snprintf(out, cap, "token_embd.weight"), 1;
    if (strcmp(hf, "model.final_layernorm.weight") == 0)
        return snprintf(out, cap, "output_norm.weight"), 1;
    if (strcmp(hf, "lm_head.weight") == 0) return snprintf(out, cap, "output.weight"), 1;
    const char *pre = "model.layers.";
    if (strncmp(hf, pre, strlen(pre)) != 0) return -1;
    char *end = NULL;
    const long l = strtol(hf + strlen(pre), &end, 10);
    if (end == hf + strlen(pre) || *end != '.' || l < 0 || l > 100000) return -1;
    const char *rest = end + 1;
    if (strncmp(rest, "mamba_decoder.", 14) == 0) rest += 14;
    for (size_t i = 0; i < sizeof(mamba) / sizeof(mamba[0]); i++)
        if (strcmp(rest, mamba[i].hf) == 0)
            return snprintf(out, cap, "blk.%ld.%s", l, mamba[i].gguf), 1;
    if (strcmp(rest, "linear.weight") == 0)
        return snprintf(out, cap, "blk.%ld.zamba_linear.weight", l), 1;
    if (strncmp(rest, "shared_transformer.", 19) != 0) return -1;
    rest += 19;
    /* Only the first hybrid layer's copy names the shared block; a file
     * that stores the tied copies under later layers too drops them. */
    const int first = n_hybrid > 0 && l == hybrid[0];
    for (size_t i = 0; i < sizeof(shared) / sizeof(shared[0]); i++)
        if (strcmp(rest, shared[i].hf) == 0)
            return first ? (snprintf(out, cap, "shared.%s", shared[i].gguf), 1) : 0;
    for (size_t i = 0; i < sizeof(adapter) / sizeof(adapter[0]); i++) {
        const size_t n = strlen(adapter[i].hf);
        if (strncmp(rest, adapter[i].hf, n) != 0) continue;
        const long k = strtol(rest + n, &end, 10);
        if (end == rest + n || k < 0 || k >= n_hybrid) return -1;
        if (!first) return 0;
        const char *ab = strcmp(end, ".0.weight") == 0   ? "a"
                         : strcmp(end, ".1.weight") == 0 ? "b"
                                                         : NULL;
        if (!ab) return -1;
        return snprintf(out, cap, "blk.%d.%s_%s.weight", hybrid[k], adapter[i].gguf, ab), 1;
    }
    return -1;
}

static int hf_tensor_name(const char *hf, int family, char *out, size_t cap) {
    static const struct {
        const char *hf, *gguf;
    } gemma[] = {
        { "post_attention_layernorm.weight", "post_attention_norm.weight" },
        { "pre_feedforward_layernorm.weight", "ffn_norm.weight" },
        { "post_feedforward_layernorm.weight", "post_ffw_norm.weight" },
    };
    static const struct {
        const char *hf, *gguf;
    } phi3[] = {
        { "self_attn.qkv_proj.weight", "attn_qkv.weight" },
        { "mlp.gate_up_proj.weight", "ffn_up.weight" },
    };
    static const struct {
        const char *hf, *gguf;
    } gpt_oss[] = {
        { "post_attention_layernorm.weight", "post_attention_norm.weight" },
        { "self_attn.o_proj.bias", "attn_output.bias" },
        { "self_attn.sinks", "attn_sinks.weight" },
        { "mlp.router.weight", "ffn_gate_inp.weight" },
        { "mlp.router.bias", "ffn_gate_inp.bias" },
        { "mlp.experts.down_proj_bias", "ffn_down_exps.bias" },
    };
    static const struct {
        const char *hf, *gguf;
    } starcoder2[] = {
        { "input_layernorm.bias", "attn_norm.bias" },
        { "post_attention_layernorm.bias", "ffn_norm.bias" },
        { "mlp.c_fc.weight", "ffn_up.weight" },
        { "mlp.c_fc.bias", "ffn_up.bias" },
        { "mlp.c_proj.weight", "ffn_down.weight" },
        { "mlp.c_proj.bias", "ffn_down.bias" },
    };
    if (family == FAM_BERT || family == FAM_NOMIC) return bert_tensor_name(hf, out, cap);
    if (family == FAM_GEMMA2 && strcmp(hf, "lm_head.weight") == 0) return 0;
    const char *dot = strncmp(hf, "model.layers.", 13) == 0 ? strchr(hf + 13, '.') : NULL;
    for (size_t i = 0; dot && (family == FAM_GEMMA2 || family == FAM_GEMMA3) &&
                       i < sizeof(gemma) / sizeof(gemma[0]);
         i++)
        if (strcmp(dot + 1, gemma[i].hf) == 0) {
            snprintf(out, cap, "blk.%ld.%s", strtol(hf + 13, NULL, 10), gemma[i].gguf);
            return 1;
        }
    for (size_t i = 0; dot && family == FAM_GPT_OSS && i < sizeof(gpt_oss) / sizeof(gpt_oss[0]);
         i++)
        if (strcmp(dot + 1, gpt_oss[i].hf) == 0) {
            snprintf(out, cap, "blk.%ld.%s", strtol(hf + 13, NULL, 10), gpt_oss[i].gguf);
            return 1;
        }
    for (size_t i = 0; dot && family == FAM_PHI3 && i < sizeof(phi3) / sizeof(phi3[0]); i++)
        if (strcmp(dot + 1, phi3[i].hf) == 0) {
            snprintf(out, cap, "blk.%ld.%s", strtol(hf + 13, NULL, 10), phi3[i].gguf);
            return 1;
        }
    for (size_t i = 0; dot && family == FAM_STARCODER2 &&
                       i < sizeof(starcoder2) / sizeof(starcoder2[0]);
         i++)
        if (strcmp(dot + 1, starcoder2[i].hf) == 0) {
            snprintf(out, cap, "blk.%ld.%s", strtol(hf + 13, NULL, 10), starcoder2[i].gguf);
            return 1;
        }
    if (family == FAM_STARCODER2 && strcmp(hf, "model.norm.bias") == 0) {
        snprintf(out, cap, "output_norm.bias");
        return 1;
    }
    static const struct {
        const char *hf, *gguf;
    } top[] = {
        { "model.embed_tokens.weight", "token_embd.weight" },
        { "model.norm.weight", "output_norm.weight" },
        { "lm_head.weight", "output.weight" },
    };
    static const struct {
        const char *hf, *gguf;
    } layer[] = {
        { "input_layernorm.weight", "attn_norm.weight" },
        { "post_attention_layernorm.weight", "ffn_norm.weight" },
        { "self_attn.q_proj.weight", "attn_q.weight" },
        { "self_attn.k_proj.weight", "attn_k.weight" },
        { "self_attn.v_proj.weight", "attn_v.weight" },
        { "self_attn.q_proj.bias", "attn_q.bias" },
        { "self_attn.k_proj.bias", "attn_k.bias" },
        { "self_attn.v_proj.bias", "attn_v.bias" },
        { "self_attn.o_proj.bias", "attn_output.bias" },
        { "self_attn.o_proj.weight", "attn_output.weight" },
        { "self_attn.q_norm.weight", "attn_q_norm.weight" },
        { "self_attn.k_norm.weight", "attn_k_norm.weight" },
        { "mlp.gate_proj.weight", "ffn_gate.weight" },
        { "mlp.up_proj.weight", "ffn_up.weight" },
        { "mlp.down_proj.weight", "ffn_down.weight" },
        { "mlp.gate.weight", "ffn_gate_inp.weight" }, /* qwen3_moe router */
        { "block_sparse_moe.gate.weight", "ffn_gate_inp.weight" }, /* mixtral router */
    };
    for (size_t i = 0; i < sizeof(top) / sizeof(top[0]); i++)
        if (strcmp(hf, top[i].hf) == 0) {
            snprintf(out, cap, "%s", top[i].gguf);
            return 1;
        }
    const char *pre = "model.layers.";
    if (strncmp(hf, pre, strlen(pre)) != 0) return -1;
    char *end = NULL;
    long l = strtol(hf + strlen(pre), &end, 10);
    if (end == hf + strlen(pre) || *end != '.' || l < 0 || l > 100000) return -1;
    const char *rest = end + 1;
    if (strstr(rest, "rotary_emb.inv_freq")) return 0;
    for (size_t i = 0; i < sizeof(layer) / sizeof(layer[0]); i++)
        if (strcmp(rest, layer[i].hf) == 0) {
            snprintf(out, cap, "blk.%ld.%s", l, layer[i].gguf);
            return 1;
        }
    return -1;
}

/* ── Element conversion ──────────────────────────────────────────────────── */

/* 1 for the dtypes elem_f32 reads: F32, F16 and BF16. Any other (U8, I32,
 * I64, F8_E4M3) has another element size, so elem_f32 would misread it. */
static int is_float_dtype(int dtype) {
    return dtype == GGUF_TYPE_F32 || dtype == GGUF_TYPE_F16 || dtype == GGUF_TYPE_BF16;
}

static float elem_f32(const void *data, int dtype, size_t i) {
    const uint8_t *b = (const uint8_t *)data;
    if (dtype == GGUF_TYPE_F32) {
        float f;
        memcpy(&f, b + 4 * i, 4);
        return f;
    }
    uint16_t h;
    memcpy(&h, b + 2 * i, 2);
    if (dtype == GGUF_TYPE_F16) return tn_f16_to_f32(h);
    uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

/* IEEE half of f, round to nearest even (normal and subnormal results;
 * the shifted norms never overflow). */
static uint16_t f32_to_f16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xff) - 127 + 15;
    uint32_t man = u & 0x7fffffu;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        man |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t h = man >> shift, rem = man & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) h++;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)e << 10) | (man >> 13), rem = man & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) h++;
    return (uint16_t)(sign | h);
}

/* An F32 copy of n elements (owned by m), or NULL. */
static float *to_f32(SrcModel *m, const void *data, int dtype, size_t n) {
    float *f = (float *)src_own(m, malloc(n ? n * sizeof(float) : 1));
    if (!f) return NULL;
    for (size_t i = 0; i < n; i++) f[i] = elem_f32(data, dtype, i);
    return f;
}

/* x + 1 rounded to the element's own type (torch adds in bf16/f16/f32),
 * as F32. */
static float plus1(float x, int dtype) {
    float y = x + 1.0f;
    uint32_t u;
    memcpy(&u, &y, 4);
    if (dtype == GGUF_TYPE_BF16) {
        u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u; /* round to nearest even */
        memcpy(&y, &u, 4);
    } else if (dtype == GGUF_TYPE_F16) {
        y = tn_f16_to_f32(f32_to_f16(y));
    }
    return y;
}

static float *to_f32_plus1(SrcModel *m, const void *data, int dtype, size_t n) {
    float *f = (float *)src_own(m, malloc(n ? n * sizeof(float) : 1));
    if (!f) return NULL;
    for (size_t i = 0; i < n; i++) f[i] = plus1(elem_f32(data, dtype, i), dtype);
    return f;
}

/* convert_hf_to_gguf.py LlamaModel.permute: the rows of each head (hd of
 * them) go from [half 0 | half 1] to interleaved pairs, i.e. GGUF row
 * h*hd + 2i + j is HF row h*hd + j*hd/2 + i. rows x row_bytes, owned by m. */
static void *permute_rows(SrcModel *m, const void *data, uint64_t rows, size_t row_bytes,
                          int n_head) {
    if (n_head <= 0 || rows % (uint64_t)(2 * n_head) != 0) return NULL;
    const uint64_t hd = rows / (uint64_t)n_head, half = hd / 2;
    uint8_t *out = (uint8_t *)src_own(m, malloc((size_t)rows * row_bytes));
    if (!out) return NULL;
    const uint8_t *in = (const uint8_t *)data;
    for (uint64_t h = 0; h < (uint64_t)n_head; h++)
        for (uint64_t i = 0; i < half; i++)
            for (uint64_t j = 0; j < 2; j++)
                memcpy(out + (size_t)(h * hd + 2 * i + j) * row_bytes,
                       in + (size_t)(h * hd + j * half + i) * row_bytes, row_bytes);
    return out;
}

static size_t dtype_size(int dtype) { return dtype == GGUF_TYPE_F32 ? 4 : 2; }

/* ── Shards ──────────────────────────────────────────────────────────────── */

/* src_hf_shards callback: maps and parses one shard into m->shards. */
static TernaryError open_one_shard(void *ud, const char *path) {
    SrcModel *m = (SrcModel *)ud;
    if (!src_regular_file(path)) {
        fprintf(stderr, "[hf] cannot read shard %s\n", path);
        return TN_ERR_FILE_OPEN;
    }
    TernaryError e = st_open(&m->shards[m->n_shards], path);
    if (e == TN_OK) m->bytes += m->shards[m->n_shards++].mf.size;
    return e;
}

/* Opens the shard files src_hf_shards names. */
static TernaryError open_shards(SrcModel *m, const char *dir) {
    int n = src_hf_shards(dir, NULL, NULL);
    if (n < 0) return TN_ERR_INVALID_WEIGHTS;
    m->shards = (StFile *)calloc((size_t)(n > 0 ? n : 1), sizeof(StFile));
    if (!m->shards) return TN_ERR_OOM;
    return src_hf_shards(dir, open_one_shard, m) < 0 ? TN_ERR_INVALID_WEIGHTS : TN_OK;
}

/* ── Metadata ────────────────────────────────────────────────────────────── */

typedef struct {
    const HfArch *arch;
    int n_head, n_head_kv, n_embd, n_layer, head_dim;
    int n_expert, n_expert_used; /* 0 for a dense model */
    long vocab; /* GGUF vocab rows: config.json vocab_size, or Gemma 3's
                                      tokenizer.json count when that is smaller */
    HfQuant quant; /* quantization_config: AWQ or GPTQ linears (core/hf_quant.h) */
    int *hybrid; /* Zamba2: the hybrid layers, in order (layers_block_type); owned */
    int n_hybrid;
} HfShape;

/* rope_scaling (or rope_parameters): linear and yarn as rope.scaling.*,
 * llama3 as the rope_freqs tensor (added by add_rope_freqs). */
static int meta_rope_scaling(SrcModel *m, const JsonValue *rs, const char *arch) {
    char k[160];
    const JsonValue *t = rs ? json_value_get(rs, "rope_type") : NULL;
    if (!t) t = rs ? json_value_get(rs, "type") : NULL;
    if (!t || t->type != JV_STR) return 0;
    double factor = cfg_num(rs, "factor", 0.0);
    if ((strcmp(t->s, "linear") == 0 || strcmp(t->s, "yarn") == 0) &&
        (!(factor > 0.0) || !isfinite(factor))) {
        fprintf(stderr, "[hf] rope_scaling %s needs a positive finite factor\n", t->s);
        return -1;
    }
    if (strcmp(t->s, "linear") == 0 || strcmp(t->s, "yarn") == 0) {
        snprintf(k, sizeof(k), "%s.rope.scaling.type", arch);
        if (src_meta_str(m, k, t->s)) return -1;
        snprintf(k, sizeof(k), "%s.rope.scaling.factor", arch);
        if (src_meta_f32(m, k, (float)factor)) return -1;
        if (strcmp(t->s, "yarn") != 0) return 0;
        long orig = cfg_int(rs, "original_max_position_embeddings", 0);
        snprintf(k, sizeof(k), "%s.rope.scaling.original_context_length", arch);
        if (orig > 0 && src_meta_u32(m, k, (uint32_t)orig)) return -1;
        const JsonValue *tr = json_value_get(rs, "truncate");
        snprintf(k, sizeof(k), "%s.rope.scaling.yarn_truncate", arch);
        if (tr && tr->type == JV_BOOL && src_meta_bool(m, k, tr->b)) return -1;
        static const char *const fl[][2] = {
            { "extrapolation_factor", "yarn_ext_factor" },
            { "attention_factor", "yarn_attn_factor" },
            { "beta_fast", "yarn_beta_fast" },
            { "beta_slow", "yarn_beta_slow" },
        };
        for (size_t i = 0; i < sizeof(fl) / sizeof(fl[0]); i++) {
            if (!cfg_get(rs, fl[i][0])) continue;
            snprintf(k, sizeof(k), "%s.rope.scaling.%s", arch, fl[i][1]);
            if (src_meta_f32(m, k, (float)cfg_num(rs, fl[i][0], 0.0))) return -1;
        }
        return 0;
    }
    if (strcmp(t->s, "llama3") == 0 || strcmp(t->s, "default") == 0) return 0;

    fprintf(stderr, "[hf] rope scaling type '%s' is not supported\n", t->s);
    return -1;
}

/* The rope parameters object: rope_parameters, else rope_scaling, NULL when
 * neither is an object (TextModel.__init__). */
static const JsonValue *rope_params(const JsonValue *cfg) {
    const JsonValue *rp = cfg_get(cfg, "rope_parameters");
    if (!rp) rp = cfg_get(cfg, "rope_scaling");
    return rp && rp->type == JV_OBJ ? rp : NULL;
}

/* rope_theta: rope_parameters.full_attention, rope_parameters, config.json. */
static double rope_theta(const JsonValue *cfg, double def) {
    const JsonValue *rp = rope_params(cfg);
    const JsonValue *full = rp ? json_value_get(rp, "full_attention") : NULL;
    if (full && full->type == JV_OBJ && cfg_get(full, "rope_theta"))
        return cfg_num(full, "rope_theta", def);
    if (rp && cfg_get(rp, "rope_theta")) return cfg_num(rp, "rope_theta", def);
    return cfg_num(cfg, "rope_theta", def);
}

/* The keys every family writes (TextModel.set_gguf_parameters). */
static int meta_common(SrcModel *m, const JsonValue *cfg, const HfShape *s, int with_vocab) {
    const char *a = s->arch->arch;
    char k[160];
    int bad = 0;
#define KEY(suffix) (snprintf(k, sizeof(k), "%s." suffix, a), k)
    bad |= src_meta_u32(m, KEY("block_count"), (uint32_t)s->n_layer);
    long ctx = cfg_int(cfg, "max_position_embeddings", 0);
    if (ctx > 0) bad |= src_meta_u32(m, KEY("context_length"), (uint32_t)ctx);
    bad |= src_meta_u32(m, KEY("embedding_length"), (uint32_t)s->n_embd);
    bad |=
        src_meta_u32(m, KEY("feed_forward_length"), (uint32_t)cfg_int(cfg, "intermediate_size", 0));
    bad |= src_meta_u32(m, KEY("attention.head_count"), (uint32_t)s->n_head);
    if (s->arch->family != FAM_ZAMBA2)
        bad |= src_meta_u32(m, KEY("attention.head_count_kv"), (uint32_t)s->n_head_kv);
    /* Gemma2Model writes no RoPE base (the loader's default, 10000, is
     * Gemma 2's) and Phi3MiniModel no head width (dim / heads); a
     * LayerNorm model (StarCoder2) no RMS epsilon. */
    const int fam = s->arch->family;
    if (fam != FAM_GEMMA2)
        bad |= src_meta_f32(m, KEY("rope.freq_base"), (float)rope_theta(cfg, 10000.0));
    if (fam != FAM_STARCODER2)
        bad |= src_meta_f32(m, KEY("attention.layer_norm_rms_epsilon"),
                            (float)cfg_num(cfg, "rms_norm_eps", 1e-5));
    /* TextModel writes the head width when the hparams have head_dim:
     * transformers' LlamaConfig/MistralConfig default it, Qwen2Config does
     * not (so qwen2 files get it only from config.json), Gemma always has
     * it, Phi-3 and StarCoder2 never write it. */
    if (fam != FAM_PHI3 && fam != FAM_STARCODER2 &&
        (fam != FAM_DENSE || s->arch->permute_qk || cfg_get(cfg, "head_dim"))) {
        bad |= src_meta_u32(m, KEY("attention.key_length"), (uint32_t)s->head_dim);
        bad |= src_meta_u32(m, KEY("attention.value_length"), (uint32_t)s->head_dim);
    }
    if (with_vocab) bad |= src_meta_u32(m, KEY("vocab_size"), (uint32_t)s->vocab);
    if (s->arch->permute_qk)
        bad |= src_meta_u32(m, KEY("rope.dimension_count"), (uint32_t)s->head_dim);
    if (s->n_expert > 0) {
        bad |= src_meta_u32(m, KEY("expert_count"), (uint32_t)s->n_expert);
        bad |= src_meta_u32(m, KEY("expert_used_count"), (uint32_t)s->n_expert_used);
        long eff = cfg_int(cfg, "moe_intermediate_size", 0);
        if (eff > 0) bad |= src_meta_u32(m, KEY("expert_feed_forward_length"), (uint32_t)eff);
    }
#undef KEY
    const JsonValue *rs = rope_params(cfg);
    if (rs && fam != FAM_PHI3 && meta_rope_scaling(m, rs, a)) bad = 1;
    return bad;
}

/* Gemma2Model / Gemma3Model.set_gguf_parameters: soft-caps and the sliding
 * window (Gemma 3: the SWA layers' RoPE base too). */
static int meta_gemma(SrcModel *m, const JsonValue *cfg, const HfShape *s) {
    const char *a = s->arch->arch;
    char k[160];
    int bad = 0;
#define KEY(suffix) (snprintf(k, sizeof(k), "%s." suffix, a), k)
    double asc = cfg_num(cfg, "attn_logit_softcapping", 0.0);
    double fsc = cfg_num(cfg, "final_logit_softcapping", 0.0);
    if (s->arch->family == FAM_GEMMA2) {
        bad |= src_meta_f32(m, KEY("attn_logit_softcapping"), (float)asc);
        bad |= src_meta_f32(m, KEY("final_logit_softcapping"), (float)fsc);
        bad |= src_meta_u32(m, KEY("attention.sliding_window"),
                            (uint32_t)cfg_int(cfg, "sliding_window", 0));
    } else {
        if (asc != 0.0) {
            fprintf(stderr, "[hf] gemma3: attn_logit_softcapping is not expected\n");
            return 1;
        }
        if (fsc != 0.0) bad |= src_meta_f32(m, KEY("final_logit_softcapping"), (float)fsc);
        if (cfg_int(cfg, "sliding_window_pattern", 0) != 1)
            bad |= src_meta_u32(m, KEY("attention.sliding_window"),
                                (uint32_t)cfg_int(cfg, "sliding_window", 0));
        const JsonValue *rp = rope_params(cfg);
        const JsonValue *sw = rp ? json_value_get(rp, "sliding_attention") : NULL;
        double local = sw && sw->type == JV_OBJ ? cfg_num(sw, "rope_theta", 0.0)
                                                : cfg_num(cfg, "rope_local_base_freq", 0.0);
        if (local > 0.0) bad |= src_meta_f32(m, KEY("rope.freq_base_swa"), (float)local);
    }
#undef KEY
    return bad;
}

/* Phi3MiniModel.set_gguf_parameters and generate_extra_tensors: partial
 * rotary, LongRoPE factor tables and their amplitude. */
static int meta_phi3(SrcModel *m, const JsonValue *cfg, const HfShape *s) {
    char k[160];
    int bad = 0;
    const JsonValue *rp = rope_params(cfg);
    double rot = rp && cfg_get(rp, "partial_rotary_factor")
                     ? cfg_num(rp, "partial_rotary_factor", 1.0)
                     : cfg_num(cfg, "partial_rotary_factor", 1.0);
    long rope_dims = (long)(rot * s->n_embd) / s->n_head;
    long orig = rp && cfg_get(rp, "original_max_position_embeddings")
                    ? cfg_int(rp, "original_max_position_embeddings", 0)
                    : cfg_int(cfg, "original_max_position_embeddings", 0);
    long ctx = cfg_int(cfg, "max_position_embeddings", 0);
#define KEY(suffix) (snprintf(k, sizeof(k), "phi3." suffix), k)
    if (orig > 0)
        bad |= src_meta_u32(m, KEY("rope.scaling.original_context_length"), (uint32_t)orig);
    bad |= src_meta_u32(m, KEY("rope.dimension_count"), (uint32_t)rope_dims);
    bad |= src_meta_u32(m, KEY("attention.sliding_window"),
                        (uint32_t)cfg_int(cfg, "sliding_window", 0));
    const JsonValue *lf = rp ? json_value_get(rp, "long_factor") : NULL;
    const JsonValue *sf = rp ? json_value_get(rp, "short_factor") : NULL;
    if (lf && lf->type == JV_ARR && lf->n > 0) {
        const JsonValue *t = json_value_get(rp, "rope_type");
        if (!t) t = json_value_get(rp, "type");
        double scale = orig > 0 ? (double)ctx / (double)orig : 1.0;
        double af = 1.0;
        if (json_value_is_str(t, "su") || json_value_is_str(t, "longrope"))
            af = scale > 1.0 ? sqrt(1.0 + log(scale) / log((double)orig)) : 1.0;
        else if (json_value_is_str(t, "yarn"))
            af = scale > 1.0 ? 0.1 * log(scale) + 1.0 : 1.0;
        else {
            fprintf(stderr, "[hf] phi3: rope scaling type is not su, longrope or yarn\n");
            return 1;
        }
        bad |= src_meta_f32(m, KEY("rope.scaling.attn_factor"), (float)af);
        if (!sf || sf->type != JV_ARR || sf->n != lf->n || lf->n * 2 != rope_dims) {
            fprintf(stderr, "[hf] phi3: long_factor/short_factor must each hold %ld values\n",
                    rope_dims / 2);
            return 1;
        }
        const JsonValue *tabs[2] = { lf, sf };
        static const char *const names[2] = { "rope_factors_long.weight",
                                              "rope_factors_short.weight" };
        for (int t2 = 0; t2 < 2; t2++) {
            float *f = (float *)src_own(m, malloc((size_t)lf->n * sizeof(float)));
            if (!f) return 1;
            for (int i = 0; i < lf->n; i++)
                f[i] = (float)strtod(tabs[t2]->v[i].s ? tabs[t2]->v[i].s : "0", NULL);
            uint64_t dims[1] = { (uint64_t)lf->n };
            bad |= src_tensor_add(m, names[t2], GGUF_TYPE_F32, 1, dims, f,
                                  (size_t)lf->n * sizeof(float));
        }
    }
#undef KEY
    return bad;
}

/* BertModel.set_gguf_parameters: TextModel's keys a BERT config has
 * (no KV head count, RoPE or RMS epsilon), non-causal attention, the
 * sentence-transformers pooling type (_try_set_pooling_type), and the
 * classifier labels when id2label is not transformers' default pair. */
static int meta_bert(SrcModel *m, const JsonValue *cfg, const HfShape *s, const char *dir) {
    const char *a = s->arch->arch;
    const int nomic = s->arch->family == FAM_NOMIC;
    char k[160];
    int bad = 0;
#define KEY(suffix) (snprintf(k, sizeof(k), "%s." suffix, a), k)
    bad |= src_meta_u32(m, KEY("block_count"), (uint32_t)s->n_layer);
    /* NomicBertModel: v1/v1.5 (n_positions 8192, trained 2048) get 2048. */
    long ctx = cfg_int(cfg, "max_position_embeddings", 0);
    if (nomic) {
        long np = cfg_int(cfg, "n_positions", 0), mtp = cfg_int(cfg, "max_trained_positions", 2048);
        if (np == 8192 && mtp == 2048)
            ctx = 2048;
        else if (np == 2048 && mtp == 2048)
            ctx = 512;
        else {
            fprintf(stderr,
                    "[hf] nomic_bert: n_positions %ld / max_trained_positions %ld not "
                    "recognized\n",
                    np, mtp);
            return 1;
        }
        if (cfg_int(cfg, "moe_every_n_layers", 0) ||
            cfg_num(cfg, "rotary_emb_fraction", 1.0) != 1.0 ||
            cfg_bool_true(cfg, "rotary_emb_interleaved") || cfg_bool_true(cfg, "prenorm")) {
            fprintf(stderr,
                    "[hf] nomic_bert: only the dense, post-norm, full-RoPE layout is read\n");
            return 1;
        }
    }
    if (ctx > 0) bad |= src_meta_u32(m, KEY("context_length"), (uint32_t)ctx);
    bad |= src_meta_u32(m, KEY("embedding_length"), (uint32_t)s->n_embd);
    bad |=
        src_meta_u32(m, KEY("feed_forward_length"), (uint32_t)cfg_int(cfg, "intermediate_size", 0));
    bad |= src_meta_u32(m, KEY("attention.head_count"), (uint32_t)s->n_head);
    if (nomic)
        bad |= src_meta_f32(m, KEY("rope.freq_base"),
                            (float)rope_theta(cfg, cfg_num(cfg, "rotary_emb_base", 10000.0)));
    bad |= src_meta_f32(m, KEY("attention.layer_norm_epsilon"),
                        (float)cfg_num(cfg, "layer_norm_eps", 1e-12));
    if (cfg_get(cfg, "head_dim")) {
        bad |= src_meta_u32(m, KEY("attention.key_length"), (uint32_t)s->head_dim);
        bad |= src_meta_u32(m, KEY("attention.value_length"), (uint32_t)s->head_dim);
    }
    bad |= src_meta_bool(m, KEY("attention.causal"), 0);
    bad |= src_meta_u32(m, "tokenizer.ggml.token_type_count",
                        (uint32_t)cfg_int(cfg, "type_vocab_size", 1));
    /* modules.json names the Pooling module's directory. */
    char p[4096];
    snprintf(p, sizeof(p), "%s/modules.json", dir);
    JsonValue *mods = src_read_json(p, 1);
    const char *pool_dir = NULL;
    for (int i = 0; mods && mods->type == JV_ARR && i < mods->n && !pool_dir; i++) {
        const JsonValue *t = json_value_get(&mods->v[i], "type"),
                        *pp = json_value_get(&mods->v[i], "path");
        size_t tl = t && t->type == JV_STR ? t->len : 0;
        if (tl >= 7 && !strcmp(t->s + tl - 7, "Pooling") && pp && pp->type == JV_STR &&
            !strchr(pp->s, '/') && pp->s[0] != '.')
            pool_dir = pp->s;
    }
    if (pool_dir) {
        snprintf(p, sizeof(p), "%s/%s/config.json", dir, pool_dir);
        JsonValue *pc = src_read_json(p, 0);
        const JsonValue *mode = pc ? json_value_get(pc, "pooling_mode") : NULL;
        uint32_t type = 0;
        if (pc && cfg_get(pc, "pooling_mode_mean_tokens") &&
            json_value_get(pc, "pooling_mode_mean_tokens")->b)
            type = 1;
        else if (pc && cfg_get(pc, "pooling_mode_cls_token") &&
                 json_value_get(pc, "pooling_mode_cls_token")->b)
            type = 2;
        else if (pc && cfg_get(pc, "pooling_mode_lasttoken") &&
                 json_value_get(pc, "pooling_mode_lasttoken")->b)
            type = 3;
        else if (json_value_is_str(mode, "mean"))
            type = 1;
        else if (json_value_is_str(mode, "cls"))
            type = 2;
        else if (json_value_is_str(mode, "lasttoken"))
            type = 3;
        json_value_free(pc);
        if (!type) {
            fprintf(stderr, "[hf] %s: only MEAN, CLS and LAST pooling are supported\n", p);
            bad = 1;
        } else {
            bad |= src_meta_u32(m, KEY("pooling_type"), type);
        }
    }
    json_value_free(mods);
    if (nomic) return bad; /* NomicBertModel: no classifier labels */
    /* id2label {"0": "LABEL_0"}: BertModel keeps a single default label
     * (only transformers' two-label default is dropped). */
    const JsonValue *labels = cfg_get(cfg, "id2label");
    if (labels && labels->type == JV_OBJ && labels->n > 0 &&
        !(labels->n == 2 && json_value_is_str(json_value_get(labels, "0"), "LABEL_0"))) {
        SrcStrArray la;
        memset(&la, 0, sizeof(la));
        for (int i = 0; i < labels->n && !bad; i++) {
            char key[16];
            snprintf(key, sizeof(key), "%d", i);
            const JsonValue *v = json_value_get(labels, key);
            if (!v || v->type != JV_STR || src_strarr_push(&la, v->s, v->len)) bad = 1;
        }
        if (bad || !src_own(m, la.b) ||
            src_meta_array(m, KEY("classifier.output_labels"), GGUF_VAL_STRING, la.b, la.count))
            bad = 1;
    }
#undef KEY
    return bad;
}

/* GptOssModel.set_gguf_parameters: sliding window and the expert width;
 * yarn's truncate and beta keys (TextModel). */
static int meta_gpt_oss(SrcModel *m, const JsonValue *cfg) {
    int bad = src_meta_u32(m, "gpt-oss.attention.sliding_window",
                           (uint32_t)cfg_int(cfg, "sliding_window", 0));
    bad |= src_meta_u32(m, "gpt-oss.expert_feed_forward_length",
                        (uint32_t)cfg_int(cfg, "intermediate_size", 0));
    return bad;
}

/* Mistral and Mixtral: config.json's sliding_window, which transformers
 * applies to every layer (MistralConfig defaults it to 4096 when the key is
 * absent, MixtralConfig to none; null is none for both). llama.cpp's
 * converter writes no such key, so a Mistral 7B v0.1 directory's header has
 * one key more than the GGUF llama.cpp makes of it. */
static int meta_mistral_window(SrcModel *m, const JsonValue *cfg, const HfShape *s) {
    const int mistral = strcmp(s->arch->model_type, "mistral") == 0;
    if (!mistral && strcmp(s->arch->model_type, "mixtral") != 0) return 0;
    const JsonValue *v = json_value_get(cfg, "sliding_window");
    long win = v ? cfg_int(cfg, "sliding_window", 0) : (mistral ? 4096 : 0);
    if (v && v->type != JV_NULL && v->type != JV_NUM) {
        fprintf(stderr, "[hf] config.json: sliding_window must be a number or null\n");
        return 1;
    }
    if (win < 0 || win > (1L << 30)) {
        fprintf(stderr, "[hf] config.json: sliding_window %ld is out of range\n", win);
        return 1;
    }
    return win > 0 ? src_meta_u32(m, "llama.attention.sliding_window", (uint32_t)win) : 0;
}

/* StarCoder2: LayerNorm (norm_epsilon) with biases everywhere, as
 * Starcoder2Config's use_bias default; and config.json's sliding_window
 * (4096 in every bigcode checkpoint, none when absent or null), which
 * transformers applies to every layer. llama.cpp's converter writes
 * attention.layer_norm_epsilon but no window, so a StarCoder2 directory's
 * header has one key more than the GGUF llama.cpp makes of it. */
static int meta_starcoder2(SrcModel *m, const JsonValue *cfg) {
    const JsonValue *ub = json_value_get(cfg, "use_bias");
    if (ub && ub->type != JV_NULL && !cfg_bool_true(cfg, "use_bias")) {
        fprintf(stderr, "[hf] starcoder2: use_bias false (no projection biases) is not "
                        "supported\n");
        return 1;
    }
    int bad = src_meta_f32(m, "starcoder2.attention.layer_norm_epsilon",
                           (float)cfg_num(cfg, "norm_epsilon", 1e-5));
    const JsonValue *v = json_value_get(cfg, "sliding_window");
    if (v && v->type != JV_NULL && v->type != JV_NUM) {
        fprintf(stderr, "[hf] config.json: sliding_window must be a number or null\n");
        return 1;
    }
    long win = v ? cfg_int(cfg, "sliding_window", 0) : 0;
    if (win < 0 || win > (1L << 30)) {
        fprintf(stderr, "[hf] config.json: sliding_window %ld is out of range\n", win);
        return 1;
    }
    if (win > 0) bad |= src_meta_u32(m, "starcoder2.attention.sliding_window", (uint32_t)win);
    return bad;
}

/* Zamba2's Mamba-2 shape as llama.cpp's mamba2 keys (Zamba2Config:
 * d_inner = mamba_expand * hidden, n_mamba_heads heads), and the dt floor
 * transformers' CPU path applies (time_step_min). */
static int meta_zamba2(SrcModel *m, const JsonValue *cfg, const HfShape *s) {
    const long expand = cfg_int(cfg, "mamba_expand", 2);
    const long di = expand * s->n_embd;
    if (expand <= 0 || di > (1L << 20)) {
        fprintf(stderr, "[hf] zamba2: mamba_expand %ld is out of range\n", expand);
        return 1;
    }
    int bad = src_meta_u32(m, "zamba2.ssm.conv_kernel", (uint32_t)cfg_int(cfg, "mamba_d_conv", 4));
    bad |= src_meta_u32(m, "zamba2.ssm.inner_size", (uint32_t)di);
    bad |= src_meta_u32(m, "zamba2.ssm.state_size", (uint32_t)cfg_int(cfg, "mamba_d_state", 64));
    bad |= src_meta_u32(m, "zamba2.ssm.time_step_rank",
                        (uint32_t)cfg_int(cfg, "n_mamba_heads", 8));
    bad |= src_meta_u32(m, "zamba2.ssm.group_count", (uint32_t)cfg_int(cfg, "mamba_ngroups", 1));
    bad |= src_meta_f32(m, "zamba2.ssm.dt_min", (float)cfg_num(cfg, "time_step_min", 0.001));
    /* head_count_kv per layer, 0 on the Mamba layers (the Nemotron-H
     * stack's convention): it sizes the KV cache by the hybrid layers. */
    int32_t *kv = (int32_t *)src_own(m, calloc((size_t)s->n_layer, sizeof(int32_t)));
    if (!kv) return 1;
    for (int k = 0; k < s->n_hybrid; k++) kv[s->hybrid[k]] = s->n_head_kv;
    bad |= src_meta_array(m, "zamba2.attention.head_count_kv", GGUF_VAL_INT32, kv,
                          (uint64_t)s->n_layer);
    bad |= src_meta_u32(m, "zamba2.adapter_rank", (uint32_t)cfg_int(cfg, "adapter_rank", 128));
    return bad;
}

static TernaryError write_meta(SrcModel *m, const JsonValue *cfg, const HfShape *s,
                               const char *dir) {
    int bad = src_meta_str(m, "general.architecture", s->arch->arch);
    const char *base = strrchr(dir, '/');
    bad |= src_meta_str(m, "general.name", base && base[1] ? base + 1 : dir);
    const int fam = s->arch->family;
    if (fam == FAM_BERT || fam == FAM_NOMIC)
        bad |= meta_bert(m, cfg, s, dir);
    else
        bad |= meta_common(m, cfg, s, s->arch->permute_qk); /* LlamaModel writes vocab_size */
    if (fam == FAM_GEMMA2 || fam == FAM_GEMMA3) bad |= meta_gemma(m, cfg, s);
    if (fam == FAM_PHI3) bad |= meta_phi3(m, cfg, s);
    if (fam == FAM_GPT_OSS) bad |= meta_gpt_oss(m, cfg);
    if (fam == FAM_DENSE) bad |= meta_mistral_window(m, cfg, s);
    if (fam == FAM_STARCODER2) bad |= meta_starcoder2(m, cfg);
    if (fam == FAM_ZAMBA2) bad |= meta_zamba2(m, cfg, s);
    return bad ? TN_ERR_INVALID_CONFIG : TN_OK;
}

/* LlamaModel.generate_extra_tensors for rope_type llama3: one F32 factor per
 * rotary pair, in float32 as torch computes it. */
static TernaryError add_rope_freqs(SrcModel *m, const JsonValue *cfg, const HfShape *s) {
    const JsonValue *rs = rope_params(cfg);
    const JsonValue *t = rs ? json_value_get(rs, "rope_type") : NULL;
    if (!t || !json_value_is_str(t, "llama3")) return TN_OK;
    const float base = (float)rope_theta(cfg, 10000.0);
    const float factor = (float)cfg_num(rs, "factor", 8.0);
    const float lo = (float)cfg_num(rs, "low_freq_factor", 1.0);
    const float hi = (float)cfg_num(rs, "high_freq_factor", 4.0);
    const float old = (float)cfg_num(rs, "original_max_position_embeddings", 8192.0);
    /* Llama3's formula divides by lo, hi, (hi - lo) and factor. */
    if (!(factor > 0.0f) || !(lo > 0.0f) || !(hi > lo) || !(old > 0.0f) || !isfinite(factor) ||
        !isfinite(hi) || !isfinite(old) || !isfinite(base) || !(base > 0.0f)) {
        fprintf(stderr, "[hf] rope_scaling llama3 needs factor > 0, 0 < low_freq_factor < "
                        "high_freq_factor and original_max_position_embeddings > 0 (finite)\n");
        return TN_ERR_INVALID_CONFIG;
    }
    const int n = s->head_dim / 2;
    float *f = (float *)src_own(m, malloc((size_t)(n > 0 ? n : 1) * sizeof(float)));
    if (!f) return TN_ERR_OOM;
    const float lo_wl = old / lo, hi_wl = old / hi;
    for (int i = 0; i < n; i++) {
        float freq = 1.0f / powf(base, (float)(2 * i) / (float)s->head_dim);
        float wl = 6.283185307179586f / freq;
        if (wl < hi_wl)
            f[i] = 1.0f;
        else if (wl > lo_wl)
            f[i] = factor;
        else {
            float smooth = (old / wl - lo) / (hi - lo);
            f[i] = 1.0f / ((1.0f - smooth) / factor + smooth);
        }
    }
    uint64_t dims[1] = { (uint64_t)n };
    return src_tensor_add(m, "rope_freqs.weight", GGUF_TYPE_F32, 1, dims, f,
                          (size_t)n * sizeof(float))
               ? TN_ERR_INVALID_WEIGHTS
               : TN_OK;
}

/* ── Tensors ─────────────────────────────────────────────────────────────── */

static int ends_with(const char *s, const char *suf) {
    size_t a = strlen(s), b = strlen(suf);
    return a >= b && strcmp(s + a - b, suf) == 0;
}

/* ── Experts ─────────────────────────────────────────────────────────────── */

/* The per-expert tensors of a model, gathered by (layer, which, expert),
 * then stacked into blk.L.ffn_{gate,up,down}_exps.weight as the converter's
 * torch.stack does: expert e's matrix is slice e of the outermost dim. An
 * AWQ/GPTQ expert is repacked first (q, same index; e stays NULL for it). */
typedef struct {
    const StEntry **e; /* [n_layer][3][n_expert] */
    HfQuantOut *q;     /* [n_layer][3][n_expert]: repacked experts (data ours until stacked) */
    int n_layer, n_expert;
} Experts;

static const StEntry **expert_slot(Experts *x, long l, int w, long e) {
    return &x->e[((size_t)l * 3 + (size_t)w) * (size_t)x->n_expert + (size_t)e];
}

static HfQuantOut *expert_q(Experts *x, long l, int w, long e) {
    return &x->q[((size_t)l * 3 + (size_t)w) * (size_t)x->n_expert + (size_t)e];
}

/* Bytes of a 32-weight block of a repacked type. */
static size_t q_block_bytes(int type) {
    return type == GGUF_TYPE_Q4_0 ? 18 : type == GGUF_TYPE_Q5_0 ? 22 : 34;
}

/* The codes of a Q4_0 or Q5_0 block, signed (code - 8, code - 16), and its
 * scale bits. */
static void q_block_codes(int type, const uint8_t *b, int8_t *c, uint16_t *d) {
    memcpy(d, b, 2);
    uint32_t qh = 0;
    const uint8_t *qs = b + (type == GGUF_TYPE_Q5_0 ? 6 : 2);
    if (type == GGUF_TYPE_Q5_0) memcpy(&qh, b + 2, 4);
    for (int i = 0; i < 32; i++) {
        const int lo = i < 16 ? qs[i] & 15 : qs[i - 16] >> 4;
        c[i] = type == GGUF_TYPE_Q5_0 ? (int8_t)((lo | (int)((qh >> i) & 1) << 4) - 16)
                                      : (int8_t)(lo - 8);
    }
}

/* Block b (Q4_0 or Q5_0) as one of the wider type to (Q5_0 or Q8_0): the
 * same scale and the same signed codes, so the weights are unchanged. */
static void q_block_widen(int from, int to, const uint8_t *b, uint8_t *o) {
    int8_t c[32];
    uint16_t d;
    q_block_codes(from, b, c, &d);
    memcpy(o, &d, 2);
    if (to == GGUF_TYPE_Q8_0) {
        memcpy(o + 2, c, 32);
        return;
    }
    uint32_t qh = 0;
    uint8_t *qs = o + 6;
    memset(qs, 0, 16);
    for (int i = 0; i < 32; i++) {
        const int v = c[i] + 16;
        qs[i % 16] = (uint8_t)(qs[i % 16] | ((v & 15) << (i < 16 ? 0 : 4)));
        qh |= (uint32_t)((v >> 4) & 1) << i;
    }
    memcpy(o + 2, &qh, 4);
}

/* Counts d experts' worth of AWQ/GPTQ buffers in or out (SrcModel
 * experts_live). */
static void experts_count(SrcModel *m, int d) {
    m->experts_live += d;
    if (m->experts_live > m->experts_peak) m->experts_peak = m->experts_live;
}

/* A layer's repacked experts of one kind (w) stacked into one tensor. The
 * experts may have come out as different types (an AWQ expert whose zeros
 * are all 8 is Q4_0, another Q5_0; an act-order one Q8_0): all take the
 * widest, which holds the others' codes exactly. */
static TernaryError stack_quant_experts(SrcModel *m, Experts *x, int l, int w, const char *name) {
    const HfQuantOut *q0 = expert_q(x, l, w, 0);
    int type = GGUF_TYPE_Q4_0;
    for (int e = 0; e < x->n_expert; e++) {
        const HfQuantOut *q = expert_q(x, l, w, e);
        if (!q->data || q->rows != q0->rows || q->cols != q0->cols) {
            fprintf(stderr, "[hf] layer %d: quantized expert %d of %s is missing or differs in "
                            "shape\n", l, e, name);
            return TN_ERR_INVALID_WEIGHTS;
        }
        if (q->type == GGUF_TYPE_Q8_0 || (q->type == GGUF_TYPE_Q5_0 && type == GGUF_TYPE_Q4_0))
            type = q->type;
    }
    const size_t one = (size_t)(q0->rows * (q0->cols / 32)) * q_block_bytes(type);
    uint8_t *buf = (uint8_t *)src_own(m, malloc(one * (size_t)x->n_expert));
    if (!buf) return TN_ERR_OOM;
    experts_count(m, x->n_expert);
    for (int e = 0; e < x->n_expert; e++) {
        HfQuantOut *q = expert_q(x, l, w, e);
        uint8_t *dst = buf + (size_t)e * one;
        if (q->type == type) {
            memcpy(dst, q->data, one);
        } else {
            const size_t nb = (size_t)(q->rows * (q->cols / 32));
            for (size_t b = 0; b < nb; b++)
                q_block_widen(q->type, type,
                              (const uint8_t *)q->data + b * q_block_bytes(q->type),
                              dst + b * q_block_bytes(type));
        }
        /* The stack holds the expert now: its repacked copy goes, so the
         * experts are not resident twice. */
        free(q->data);
        q->data = NULL;
        experts_count(m, -1);
    }
    uint64_t dims[3] = { q0->cols, q0->rows, (uint64_t)x->n_expert };
    return src_tensor_add(m, name, type, 3, dims, buf, one * (size_t)x->n_expert)
               ? TN_ERR_INVALID_WEIGHTS
               : TN_OK;
}

static TernaryError stack_experts(SrcModel *m, Experts *x) {
    static const char *const gguf[3] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
    for (int l = 0; l < x->n_layer; l++)
        for (int w = 0; w < 3; w++) {
            const StEntry *e0 = *expert_slot(x, l, w, 0);
            char qname[64];
            snprintf(qname, sizeof(qname), "blk.%d.%s.weight", l, gguf[w]);
            int nq = 0;
            for (int e = 0; e < x->n_expert; e++) nq += expert_q(x, l, w, e)->data != NULL;
            if (nq > 0 && (nq < x->n_expert || e0)) {
                fprintf(stderr, "[hf] layer %d: %s mixes quantized and float experts\n", l,
                        gguf[w]);
                return TN_ERR_UNSUPPORTED;
            }
            if (nq > 0) {
                TernaryError qe = stack_quant_experts(m, x, l, w, qname);
                if (qe != TN_OK) return qe;
                continue;
            }
            if (!e0) continue;
            /* Every expert of the layer: same dtype and shape, all present. */
            for (int e = 1; e < x->n_expert; e++) {
                const StEntry *ee = *expert_slot(x, l, w, e);
                if (!ee || ee->dtype != e0->dtype || ee->n_dims != 2 ||
                    ee->shape[0] != e0->shape[0] || ee->shape[1] != e0->shape[1]) {
                    fprintf(stderr,
                            "[hf] layer %d: expert %d of %s is missing or differs in "
                            "shape or dtype\n",
                            l, e, gguf[w]);
                    return TN_ERR_INVALID_WEIGHTS;
                }
            }
            if (e0->n_dims != 2) return TN_ERR_INVALID_WEIGHTS;
            size_t one = e0->size_bytes;
            uint8_t *buf = (uint8_t *)src_own(m, malloc(one * (size_t)x->n_expert));
            if (!buf) return TN_ERR_OOM;
            for (int e = 0; e < x->n_expert; e++)
                memcpy(buf + (size_t)e * one, (*expert_slot(x, l, w, e))->data, one);
            uint64_t dims[3] = { e0->shape[1], e0->shape[0], (uint64_t)x->n_expert };
            char name[64];
            snprintf(name, sizeof(name), "blk.%d.%s.weight", l, gguf[w]);
            if (src_tensor_add(m, name, e0->dtype, 3, dims, buf, one * (size_t)x->n_expert))
                return TN_ERR_INVALID_WEIGHTS;
        }
    return TN_OK;
}

/* ── GPT-OSS MXFP4 experts ───────────────────────────────────────────────── */

/* GptOssModel.transform_nibble_layout, per 16-byte block: GGUF's MXFP4 puts
 * weights j and j+16 in byte j's low and high nibble; the checkpoint has
 * weights 2j and 2j+1 in byte j. Byte 2j takes the low nibbles of bytes j
 * and j+8, byte 2j+1 their high nibbles. */
static void mxfp4_repack(uint8_t *dst, const uint8_t *src) {
    for (int j = 0; j < 8; j++) {
        uint8_t a = src[j], b = src[8 + j];
        dst[2 * j] = (uint8_t)((a & 0x0F) | ((b & 0x0F) << 4));
        dst[2 * j + 1] = (uint8_t)((a >> 4) | (b & 0xF0));
    }
}

/* The *_blocks [E, rows, nb, 16] and *_scales [E, rows, nb] of one
 * projection as GGUF MXFP4 [nb*32, rows', E], keeping rows r with
 * (r - first) % step == 0 (gate_up_proj interleaves gate and up rows:
 * step 2, first 0 for gate, 1 for up; down_proj: step 1). Each 17-byte
 * block is the E8M0 scale, then the repacked codes (GptOssModel.repack_mxfp4). */
static TernaryError mxfp4_add(SrcModel *m, const char *name, const StEntry *bl, const StEntry *sc,
                              int first, int step) {
    if (bl->n_dims != 4 || sc->n_dims != 3 || bl->shape[3] != 16 || bl->dtype != GGUF_TYPE_I8 ||
        sc->dtype != GGUF_TYPE_I8 || bl->shape[0] != sc->shape[0] || bl->shape[1] != sc->shape[1] ||
        bl->shape[2] != sc->shape[2] || bl->shape[1] % (uint64_t)step != 0) {
        fprintf(stderr, "[hf] %s: MXFP4 blocks/scales shapes do not match\n", bl->name);
        return TN_ERR_INVALID_WEIGHTS;
    }
    const uint64_t ne = bl->shape[0], rows = bl->shape[1], nb = bl->shape[2];
    const uint64_t out_rows = rows / (uint64_t)step;
    size_t bytes = (size_t)(ne * out_rows * nb * 17);
    uint8_t *o = (uint8_t *)src_own(m, malloc(bytes ? bytes : 1));
    if (!o) return TN_ERR_OOM;
    const uint8_t *b = (const uint8_t *)bl->data, *s = (const uint8_t *)sc->data;
    uint8_t *w = o;
    for (uint64_t e = 0; e < ne; e++)
        for (uint64_t r = (uint64_t)first; r < rows; r += (uint64_t)step)
            for (uint64_t k = 0; k < nb; k++) {
                size_t i = (size_t)((e * rows + r) * nb + k);
                *w++ = s[i];
                mxfp4_repack(w, b + i * 16);
                w += 16;
            }
    uint64_t dims[3] = { nb * 32, out_rows, ne };
    return src_tensor_add(m, name, GGUF_TYPE_MXFP4, 3, dims, o, bytes) ? TN_ERR_INVALID_WEIGHTS
                                                                       : TN_OK;
}

/* gate_up_proj_bias [E, 2*ff] -> gate (even columns) and up (odd), F32. */
static TernaryError gate_up_bias_add(SrcModel *m, int l, const StEntry *e) {
    if (!is_float_dtype(e->dtype)) {
        fprintf(stderr, "[hf] %s: an expert bias must be F32, F16 or BF16\n", e->name);
        return TN_ERR_INVALID_WEIGHTS;
    }
    if (e->n_dims != 2 || e->shape[1] % 2 != 0) return TN_ERR_INVALID_WEIGHTS;
    const uint64_t ne = e->shape[0], ff = e->shape[1] / 2;
    static const char *const names[2] = { "ffn_gate_exps.bias", "ffn_up_exps.bias" };
    for (int p = 0; p < 2; p++) {
        float *f = (float *)src_own(m, malloc((size_t)(ne * ff) * sizeof(float) + 1));
        if (!f) return TN_ERR_OOM;
        for (uint64_t x = 0; x < ne; x++)
            for (uint64_t c = 0; c < ff; c++)
                f[x * ff + c] =
                    elem_f32(e->data, e->dtype, (size_t)(x * 2 * ff + 2 * c + (uint64_t)p));
        char name[64];
        snprintf(name, sizeof(name), "blk.%d.%s", l, names[p]);
        uint64_t dims[2] = { ff, ne };
        if (src_tensor_add(m, name, GGUF_TYPE_F32, 2, dims, f, (size_t)(ne * ff) * sizeof(float)))
            return TN_ERR_INVALID_WEIGHTS;
    }
    return TN_OK;
}

/* The shard entry of name, or NULL. */
static const StEntry *shard_find(const SrcModel *m, const char *name) {
    for (int i = 0; i < m->n_shards; i++)
        for (int j = 0; j < m->shards[i].n; j++)
            if (strcmp(m->shards[i].e[j].name, name) == 0) return &m->shards[i].e[j];
    return NULL;
}

/* A GPT-OSS expert tensor (gate_up_proj_*, down_proj_blocks/scales): 1 and
 * the tensors it makes when it is one (scales are consumed with their
 * blocks), 0 otherwise. *err is set on failure. */
static int gpt_oss_expert(SrcModel *m, const StEntry *e, TernaryError *err) {
    *err = TN_OK;
    const char *pre = "model.layers.";
    if (strncmp(e->name, pre, strlen(pre)) != 0) return 0;
    char *end = NULL;
    long l = strtol(e->name + strlen(pre), &end, 10);
    if (!end || *end != '.') return 0;
    const char *rest = end + 1;
    char name[96], other[GGUF_MAX_KEY_LEN];
    if (!strcmp(rest, "mlp.experts.gate_up_proj_bias")) {
        *err = gate_up_bias_add(m, (int)l, e);
        return 1;
    }
    if (!strcmp(rest, "mlp.experts.gate_up_proj_scales") ||
        !strcmp(rest, "mlp.experts.down_proj_scales"))
        return 1;
    int gate_up = !strcmp(rest, "mlp.experts.gate_up_proj_blocks");
    if (!gate_up && strcmp(rest, "mlp.experts.down_proj_blocks")) {
        if (strstr(rest, "mlp.experts.") && strcmp(rest, "mlp.experts.down_proj_bias")) {
            fprintf(stderr, "[hf] %s: only MXFP4 (_blocks/_scales) GPT-OSS experts are read\n",
                    e->name);
            *err = TN_ERR_UNSUPPORTED;
            return 1;
        }
        return 0;
    }
    snprintf(other, sizeof(other), "%.*s_scales", (int)(strlen(e->name) - strlen("_blocks")),
             e->name);
    const StEntry *sc = shard_find(m, other);
    if (!sc) {
        fprintf(stderr, "[hf] %s has no %s\n", e->name, other);
        *err = TN_ERR_INVALID_WEIGHTS;
        return 1;
    }
    if (gate_up) {
        snprintf(name, sizeof(name), "blk.%ld.ffn_gate_exps.weight", l);
        *err = mxfp4_add(m, name, e, sc, 0, 2);
        snprintf(name, sizeof(name), "blk.%ld.ffn_up_exps.weight", l);
        if (*err == TN_OK) *err = mxfp4_add(m, name, e, sc, 1, 2);
    } else {
        snprintf(name, sizeof(name), "blk.%ld.ffn_down_exps.weight", l);
        *err = mxfp4_add(m, name, e, sc, 0, 1);
    }
    return 1;
}

/* ── AWQ and GPTQ linears ────────────────────────────────────────────────── */

/* The part of e->name before suffix into base (cap bytes); 0 when e->name
 * does not end in suffix. */
static int quant_base(const StEntry *e, const char *suffix, char *base, size_t cap) {
    if (!ends_with(e->name, suffix)) return 0;
    snprintf(base, cap, "%.*s", (int)(strlen(e->name) - strlen(suffix)), e->name);
    return 1;
}

/* The shard entry base + suffix, or NULL (also when the name is longer
 * than any entry's). */
static const StEntry *quant_part(const SrcModel *m, const char *base, const char *suffix) {
    char n[ST_MAX_NAME];
    if (strlen(base) + strlen(suffix) >= sizeof(n)) return NULL;
    memcpy(n, base, strlen(base));
    memcpy(n + strlen(base), suffix, strlen(suffix) + 1);
    return shard_find(m, n);
}

/* 1 when e is an F16/BF16/F32 tensor whose every element is zero. */
static int all_zero(const StEntry *e) {
    if (!is_float_dtype(e->dtype)) return 0;
    const size_t n = e->size_bytes / dtype_size(e->dtype);
    for (size_t i = 0; i < n; i++)
        if (elem_f32(e->data, e->dtype, i) != 0.0f) return 0;
    return 1;
}

/* The packed parts are read only by the repack: drop their pages (the
 * shards are mapped with MAP_POPULATE), or the checkpoint stays resident
 * beside the repacked copy. */
static void quant_release(const HfQuantParts *p) {
    const StEntry *parts[4] = { p->qweight, p->qzeros, p->scales, p->g_idx };
    for (int i = 0; i < 4; i++)
        if (parts[i]) mapped_file_release(parts[i]->data, parts[i]->size_bytes);
}

/* A tensor of a quantized linear (AWQ, GPTQ): 1 when e is one, with the
 * repacked "<base>.weight" added at its qweight (an expert's kept in x
 * for stack_experts) and the other parts consumed; 0 otherwise. AutoGPTQ
 * writes a zero bias for every linear that had none, which is dropped
 * (davros has no slot for an FFN bias). *err is set on failure. */
static int quant_tensor(SrcModel *m, const StEntry *e, const HfShape *s, Experts *x,
                        TernaryError *err) {
    char base[ST_MAX_NAME], gname[GGUF_MAX_KEY_LEN], hname[ST_MAX_NAME + 8];
    *err = TN_OK;
    if (s->quant.method != HF_QUANT_AWQ && s->quant.method != HF_QUANT_GPTQ) return 0;
    if (quant_base(e, ".qzeros", base, sizeof(base)) || quant_base(e, ".scales", base, sizeof(base)) ||
        quant_base(e, ".g_idx", base, sizeof(base)))
        return quant_part(m, base, ".qweight") != NULL;
    if (quant_base(e, ".bias", base, sizeof(base)))
        return quant_part(m, base, ".qweight") && all_zero(e);
    if (!quant_base(e, ".qweight", base, sizeof(base))) return 0;
    snprintf(hname, sizeof(hname), "%s.weight", base);
    long el, ee;
    int ew;
    const int expert = hf_expert_name(hname, &el, &ee, &ew);
    if (expert && (!x->q || el >= x->n_layer || ee >= x->n_expert ||
                   expert_q(x, el, ew, ee)->data)) {
        fprintf(stderr, "[hf] quantized expert '%s' is outside num_hidden_layers / num_experts, "
                        "or appears twice\n", base);
        *err = TN_ERR_INVALID_WEIGHTS;
        return 1;
    }
    if (!expert && hf_tensor_name(hname, s->arch->family, gname, sizeof(gname)) != 1) {
        fprintf(stderr, "[hf] quantized linear '%s' has no GGUF mapping for %s\n", base,
                s->arch->model_type);
        *err = TN_ERR_UNSUPPORTED;
        return 1;
    }
    HfQuantParts p = { e, quant_part(m, base, ".qzeros"), quant_part(m, base, ".scales"),
                       quant_part(m, base, ".g_idx") };
    HfQuantOut q;
    *err = hf_quant_repack(&s->quant, &p, base, &q);
    if (*err != TN_OK) return 1;
    if (expert) {
        /* Stacked with the layer's other experts at the end (stack_experts),
         * which frees this buffer once it is copied into the stack. */
        *expert_q(x, el, ew, ee) = q;
        experts_count(m, 1);
        quant_release(&p);
        return 1;
    }
    void *data = q.data;
    const size_t row_bytes = q.bytes / (size_t)q.rows;
    if (s->arch->permute_qk &&
        (ends_with(gname, ".attn_q.weight") || ends_with(gname, ".attn_k.weight"))) {
        int heads = ends_with(gname, ".attn_q.weight") ? s->n_head : s->n_head_kv;
        data = permute_rows(m, q.data, q.rows, row_bytes, heads);
        free(q.data);
    } else {
        data = src_own(m, q.data);
    }
    uint64_t dims[2] = { q.cols, q.rows };
    if (!data || gguf_find_tensor(m->hdr, gname) ||
        src_tensor_add(m, gname, q.type, 2, dims, data, q.bytes)) {
        fprintf(stderr, "[hf] quantized linear '%s': out of memory, rows not split into heads, "
                        "or a second copy\n", base);
        *err = TN_ERR_INVALID_WEIGHTS;
        return 1;
    }
    quant_release(&p);
    return 1;
}

/* An FP8 checkpoint's per-linear scales: 1 when e is one (consumed with its
 * weight, or unused: davros quantizes activations itself, so input_scale
 * is dropped). */
static int fp8_scale_tensor(const SrcModel *m, const StEntry *e, const HfShape *s) {
    char base[ST_MAX_NAME];
    if (s->quant.method != HF_QUANT_FP8) return 0;
    if (!quant_base(e, ".weight_scale_inv", base, sizeof(base)) &&
        !quant_base(e, ".weight_scale", base, sizeof(base)) &&
        !quant_base(e, ".input_scale", base, sizeof(base)))
        return 0;
    const StEntry *w = quant_part(m, base, ".weight");
    return w && w->dtype == ST_DTYPE_F8_E4M3;
}

/* An F8_E4M3 weight as an F16 copy (owned by m) in *e2, which then stands
 * for e in add_tensor. */
static TernaryError fp8_weight(SrcModel *m, const StEntry *e, const HfShape *s, StEntry *e2) {
    char base[ST_MAX_NAME];
    if (s->quant.method != HF_QUANT_FP8 || !quant_base(e, ".weight", base, sizeof(base))) {
        fprintf(stderr, "[hf] tensor '%s' is F8_E4M3 outside an fp8 or compressed-tensors "
                        "checkpoint's linear\n", e->name);
        return TN_ERR_UNSUPPORTED;
    }
    const StEntry *sc = quant_part(m, base, ".weight_scale_inv");
    if (!sc) sc = quant_part(m, base, ".weight_scale");
    uint16_t *f16 = NULL;
    TernaryError err = hf_fp8_to_f16(&s->quant, e, sc, e->name, &f16);
    if (err != TN_OK) return err;
    if (!src_own(m, f16)) return TN_ERR_OOM;
    /* Only the F16 copy is read from here on (see quant_tensor). */
    mapped_file_release(e->data, e->size_bytes);
    *e2 = *e;
    e2->dtype = GGUF_TYPE_F16;
    e2->data = f16;
    e2->size_bytes = e->size_bytes * 2;
    return TN_OK;
}

/* An NVFP4 checkpoint's linear parts: 1 when e is one, with the
 * "<base>.weight_packed" as an F16 copy (owned by m) in *e2, which then
 * stands for a "<base>.weight" in add_tensor (*use set); the scales are
 * consumed (*use 0). 0 otherwise, *err set on failure. */
static int nvfp4_tensor(SrcModel *m, const StEntry *e, const HfShape *s, StEntry *e2, int *use,
                        TernaryError *err) {
    char base[ST_MAX_NAME];
    *err = TN_OK;
    *use = 0;
    if (s->quant.method != HF_QUANT_NVFP4) return 0;
    if (quant_base(e, ".weight_scale", base, sizeof(base)) ||
        quant_base(e, ".weight_global_scale", base, sizeof(base)) ||
        quant_base(e, ".input_global_scale", base, sizeof(base)))
        return quant_part(m, base, ".weight_packed") != NULL;
    if (!quant_base(e, ".weight_packed", base, sizeof(base))) return 0;
    uint16_t *f16 = NULL;
    *err = hf_nvfp4_to_f16(e, quant_part(m, base, ".weight_scale"),
                           quant_part(m, base, ".weight_global_scale"), base, &f16);
    if (*err != TN_OK) return 1;
    if (!src_own(m, f16)) {
        *err = TN_ERR_OOM;
        return 1;
    }
    mapped_file_release(e->data, e->size_bytes);
    *e2 = *e;
    /* "<base>.weight_packed" -> "<base>.weight": the name only gets shorter. */
    e2->name[strlen(e->name) - strlen("_packed")] = '\0';
    e2->dtype = GGUF_TYPE_F16;
    e2->shape[1] = e->shape[1] * 2;
    e2->data = f16;
    e2->size_bytes = e->size_bytes * 4;
    *use = 1;
    return 1;
}

/* One shard entry as a GGUF tensor (experts go to x). */
static TernaryError add_tensor(SrcModel *m, const StEntry *e, const HfShape *s, Experts *x) {
    char name[GGUF_MAX_KEY_LEN];
    long el, ee;
    int ew;
    TernaryError ge;
    if (s->arch->family == FAM_GPT_OSS && gpt_oss_expert(m, e, &ge)) return ge;
    if (quant_tensor(m, e, s, x, &ge)) return ge;
    if (fp8_scale_tensor(m, e, s)) return TN_OK;
    StEntry nv;
    int use;
    if (nvfp4_tensor(m, e, s, &nv, &use, &ge)) {
        if (ge != TN_OK || !use) return ge;
        /* expert_slot keeps the entry's address, which nv is not. */
        if (hf_expert_name(nv.name, &el, &ee, &ew)) {
            fprintf(stderr, "[hf] %s: NVFP4 MoE experts are not read yet\n", e->name);
            return TN_ERR_UNSUPPORTED;
        }
        e = &nv;
    }
    StEntry fp8;
    if (e->dtype == ST_DTYPE_F8_E4M3) {
        /* expert_slot keeps the entry's address, which fp8 is not. */
        if (hf_expert_name(e->name, &el, &ee, &ew)) {
            fprintf(stderr, "[hf] %s: FP8 MoE experts are not read yet\n", e->name);
            return TN_ERR_UNSUPPORTED;
        }
        if ((ge = fp8_weight(m, e, s, &fp8)) != TN_OK) return ge;
        e = &fp8;
    }
    if (e->dtype == GGUF_TYPE_I8 || e->dtype == GGUF_TYPE_I32 || e->dtype == GGUF_TYPE_I64) {
        /* Integer tensors: only names the converter drops pass. */
        if (hf_tensor_name(e->name, s->arch->family, name, sizeof(name)) == 0) return TN_OK;
        fprintf(stderr,
                "[hf] tensor '%s' is an integer tensor, which davros reads only as GPT-OSS "
                "MXFP4 expert blocks and AWQ/GPTQ linears (with a quantization_config)\n",
                e->name);
        return TN_ERR_UNSUPPORTED;
    }
    if (hf_expert_name(e->name, &el, &ee, &ew)) {
        if (!x->e || el >= x->n_layer || ee >= x->n_expert) {
            fprintf(stderr, "[hf] expert tensor '%s' outside num_hidden_layers / num_experts\n",
                    e->name);
            return TN_ERR_INVALID_WEIGHTS;
        }
        if (*expert_slot(x, el, ew, ee)) {
            fprintf(stderr, "[hf] tensor '%s' appears twice\n", e->name);
            return TN_ERR_INVALID_WEIGHTS;
        }
        *expert_slot(x, el, ew, ee) = e;
        return TN_OK;
    }
    int r = s->arch->family == FAM_ZAMBA2
                ? zamba2_tensor_name(e->name, s->hybrid, s->n_hybrid, name, sizeof(name))
                : hf_tensor_name(e->name, s->arch->family, name, sizeof(name));
    if (r == 0) return TN_OK;
    if (r < 0) {
        fprintf(stderr, "[hf] tensor '%s' has no GGUF mapping for %s\n", e->name,
                s->arch->model_type);
        return TN_ERR_UNSUPPORTED;
    }
    if (e->n_dims < 1) {
        fprintf(stderr, "[hf] tensor '%s' is a scalar\n", e->name);
        return TN_ERR_INVALID_WEIGHTS;
    }
    uint64_t dims[4] = { 1, 1, 1, 1 };
    size_t n = 1;
    for (int i = 0; i < e->n_dims; i++) {
        dims[i] = e->shape[e->n_dims - 1 - i];
        n *= (size_t)dims[i];
    }
    const void *data = e->data;
    int dtype = e->dtype;
    const size_t esz = dtype_size(dtype);
    /* Gemma 3: the embedding loses the rows past the tokenizer's vocabulary
     * (Gemma3Model.modify_tensors); a row prefix of the shard's bytes. */
    if (s->arch->family == FAM_GEMMA3 &&
        (!strcmp(name, "token_embd.weight") || !strcmp(name, "output.weight")) && e->n_dims == 2 &&
        (uint64_t)s->vocab < dims[1]) {
        dims[1] = (uint64_t)s->vocab;
        n = (size_t)dims[0] * (size_t)dims[1];
    }
    /* The converter stores 1-D tensors, norms, routers and GPT-OSS's expert
     * biases as F32; Gemma's
     * norms hold w where the model multiplies by 1 + w, so it adds 1 (in the
     * source dtype, as torch does, then to F32). */
    /* Zamba2's A_log becomes the A the Mamba-2 mixer reads, -exp(A_log) in
     * F32 (llama.cpp's mamba2 converter does the same). */
    if (s->arch->family == FAM_ZAMBA2 && ends_with(name, ".ssm_a")) {
        float *a = to_f32(m, e->data, e->dtype, n);
        if (!a) return TN_ERR_OOM;
        for (size_t i = 0; i < n; i++) a[i] = -expf(a[i]);
        return src_tensor_add(m, name, GGUF_TYPE_F32, e->n_dims, dims, a, n * sizeof(float))
                   ? TN_ERR_INVALID_WEIGHTS
                   : TN_OK;
    }
    if (e->n_dims == 1 || ends_with(name, "_norm.weight") ||
        ends_with(name, ".ffn_gate_inp.weight") || !strcmp(name, "position_embd.weight") ||
        !strcmp(name, "token_types.weight") || ends_with(name, "_exps.bias")) {
        int shift = (s->arch->family == FAM_GEMMA2 || s->arch->family == FAM_GEMMA3) &&
                    ends_with(name, "norm.weight");
        data = shift ? to_f32_plus1(m, e->data, e->dtype, n) : to_f32(m, e->data, e->dtype, n);
        dtype = GGUF_TYPE_F32;
        if (!data) return TN_ERR_OOM;
    } else if (s->arch->permute_qk &&
               (ends_with(name, ".attn_q.weight") || ends_with(name, ".attn_k.weight"))) {
        int heads = ends_with(name, ".attn_q.weight") ? s->n_head : s->n_head_kv;
        data = permute_rows(m, e->data, dims[1], (size_t)dims[0] * esz, heads);
        if (!data) {
            fprintf(stderr, "[hf] tensor '%s' rows do not split into %d heads\n", e->name, heads);
            return TN_ERR_INVALID_WEIGHTS;
        }
    } else if ((uintptr_t)data % esz != 0) {
        void *c = src_own(m, malloc(e->size_bytes));
        if (!c) return TN_ERR_OOM;
        memcpy(c, e->data, e->size_bytes);
        data = c;
    }
    if (gguf_find_tensor(m->hdr, name)) {
        fprintf(stderr, "[hf] tensor '%s' appears twice\n", e->name);
        return TN_ERR_INVALID_WEIGHTS;
    }
    return src_tensor_add(m, name, dtype, e->n_dims, dims, data, n * dtype_size(dtype))
               ? TN_ERR_INVALID_WEIGHTS
               : TN_OK;
}

/* general.file_type of the matrices: 38 MXFP4 experts, 2 Q4_0, 8 Q5_0 and
 * 7 Q8_0 (AWQ/GPTQ linears), 32 BF16, 1 F16, 0 F32 (llama_ftype; GPT-OSS's
 * converter writes MOSTLY_MXFP4). */
static uint32_t file_type(const SrcModel *m) {
    for (uint64_t i = 0; i < m->hdr->n_tensors; i++)
        if (m->hdr->tensors[i].type == GGUF_TYPE_MXFP4) return 38;
    for (uint64_t i = 0; i < m->hdr->n_tensors; i++) {
        const int t = m->hdr->tensors[i].type;
        if (t == GGUF_TYPE_Q4_0) return 2;
        if (t == GGUF_TYPE_Q5_0) return 8;
        if (t == GGUF_TYPE_Q8_0) return 7;
    }
    for (uint64_t i = 0; i < m->hdr->n_tensors; i++) {
        const GGUFTensor *t = &m->hdr->tensors[i];
        if (t->n_dims < 2) continue;
        if (t->type == GGUF_TYPE_BF16) return 32;
        if (t->type == GGUF_TYPE_F16) return 1;
    }
    return 0;
}

/* ── Entry ───────────────────────────────────────────────────────────────── */

/* Zamba2's shape (Zamba2Config.__post_init__): the attention head is
 * 2 hidden / heads wide (it reads concat(x, embedding)), and the hybrid
 * layers are the "hybrid" entries of layers_block_type. Refuses what the
 * stack does not run: several shared blocks (Zamba2-7B's num_mem_blocks 2),
 * no RoPE or the long-context RoPE, a dt limit (the CUDA kernels' clamp),
 * biases, an activation other than GELU, or no attention adapters. */
static TernaryError zamba2_shape(HfShape *s, const JsonValue *cfg) {
    const JsonValue *bt = cfg_get(cfg, "layers_block_type");
    const JsonValue *lim = cfg_get(cfg, "time_step_limit");
    const JsonValue *act = cfg_get(cfg, "hidden_act");
    const char *why = NULL;
    if (cfg_int(cfg, "num_mem_blocks", 1) != 1)
        why = "num_mem_blocks other than 1 (several alternating shared blocks)";
    else if (!cfg_bool_true(cfg, "use_mem_rope") || cfg_bool_true(cfg, "use_long_context"))
        why = "the shared block without RoPE, or with use_long_context";
    else if (lim && lim->type != JV_NULL)
        why = "time_step_limit";
    else if (cfg_bool_true(cfg, "add_bias_linear"))
        why = "add_bias_linear (projection biases)";
    else if (!act || act->type != JV_STR || strcmp(act->s, "gelu") != 0)
        why = "a hidden_act other than gelu";
    else if (!cfg_bool_true(cfg, "use_shared_attention_adapter"))
        why = "use_shared_attention_adapter false";
    if (why) {
        fprintf(stderr, "[hf] zamba2: %s is not supported\n", why);
        return TN_ERR_UNSUPPORTED;
    }
    if (!bt || bt->type != JV_ARR || bt->n != s->n_layer) {
        fprintf(stderr, "[hf] zamba2: layers_block_type needs one entry per layer\n");
        return TN_ERR_INVALID_CONFIG;
    }
    s->head_dim = (int)cfg_int(cfg, "attention_head_dim", 2L * s->n_embd / s->n_head);
    s->hybrid = (int *)calloc((size_t)s->n_layer, sizeof(int));
    if (!s->hybrid) return TN_ERR_OOM;
    for (int l = 0; l < s->n_layer; l++) {
        const JsonValue *t = &bt->v[l];
        if (t->type != JV_STR || (strcmp(t->s, "mamba") != 0 && strcmp(t->s, "hybrid") != 0)) {
            fprintf(stderr, "[hf] zamba2: layers_block_type[%d] is not mamba or hybrid\n", l);
            return TN_ERR_INVALID_CONFIG;
        }
        if (strcmp(t->s, "hybrid") == 0) s->hybrid[s->n_hybrid++] = l;
    }
    if (s->n_hybrid == 0 || s->head_dim * s->n_head != 2 * s->n_embd) {
        fprintf(stderr, "[hf] zamba2: no hybrid layer, or attention_head_dim * heads is not "
                        "2 hidden_size\n");
        return TN_ERR_INVALID_CONFIG;
    }
    return TN_OK;
}

static TernaryError read_shape(HfShape *s, const JsonValue *cfg) {
    const JsonValue *mt = cfg_get(cfg, "model_type");
    if (!mt || mt->type != JV_STR) {
        fprintf(stderr, "[hf] config.json has no model_type\n");
        return TN_ERR_INVALID_CONFIG;
    }
    s->arch = hf_arch_find(mt->s);
    if (!s->arch) {
        fprintf(stderr,
                "[hf] model_type '%s' is not supported from safetensors yet (supported: "
                "llama, mistral, mixtral, qwen2, qwen3, qwen3_moe, gemma2, gemma3_text, phi3, "
                "starcoder2, gpt_oss, bert, nomic_bert); convert it to GGUF "
                "with llama.cpp's convert_hf_to_gguf.py\n",
                mt->s);
        return TN_ERR_UNSUPPORTED;
    }
    s->n_embd = (int)cfg_int(cfg, "hidden_size", 0);
    s->n_layer = (int)cfg_int(cfg, "num_hidden_layers", 0);
    s->n_head = (int)cfg_int(cfg, "num_attention_heads", 0);
    s->n_head_kv = (int)cfg_int(cfg, "num_key_value_heads", s->n_head);
    s->head_dim = (int)cfg_int(cfg, "head_dim", s->n_head > 0 ? s->n_embd / s->n_head : 0);
    s->vocab = cfg_int(cfg, "vocab_size", 0);
    s->n_expert = (int)cfg_int(cfg, "num_local_experts", cfg_int(cfg, "num_experts", 0));
    s->n_expert_used = (int)cfg_int(cfg, "num_experts_per_tok", 0);
    if (s->n_expert < 0 || s->n_expert > 4096 ||
        (s->n_expert > 0 && (s->n_expert_used <= 0 || s->n_expert_used > s->n_expert))) {
        fprintf(stderr, "[hf] config.json: num_experts / num_experts_per_tok out of range\n");
        return TN_ERR_INVALID_CONFIG;
    }
    if (s->n_expert > 0 && s->arch->family != FAM_GPT_OSS &&
        (cfg_int(cfg, "decoder_sparse_step", 1) != 1 ||
         (cfg_get(cfg, "mlp_only_layers") && cfg_get(cfg, "mlp_only_layers")->type == JV_ARR &&
          cfg_get(cfg, "mlp_only_layers")->n > 0))) {
        fprintf(stderr, "[hf] config.json: dense layers between expert layers are not supported\n");
        return TN_ERR_UNSUPPORTED;
    }
    if (s->n_embd <= 0 || s->n_layer <= 0 || s->n_head <= 0 || s->n_head_kv <= 0 ||
        s->head_dim <= 0 || s->n_layer > 100000 || cfg_int(cfg, "vocab_size", 0) <= 0) {
        fprintf(stderr, "[hf] config.json needs positive hidden_size, num_hidden_layers, "
                        "num_attention_heads, num_key_value_heads and vocab_size\n");
        return TN_ERR_INVALID_CONFIG;
    }
    if (s->arch->family == FAM_ZAMBA2) {
        TernaryError ze = zamba2_shape(s, cfg);
        if (ze != TN_OK) return ze;
    }
    if (s->vocab > HF_MAX_VOCAB) {
        fprintf(stderr, "[hf] config.json: vocab_size %ld is larger than davros reads (%ld)\n",
                s->vocab, HF_MAX_VOCAB);
        return TN_ERR_INVALID_CONFIG;
    }
    return TN_OK;
}

/* vocab_size against the embedding: the tokenizer gets a token per id up
 * to vocab_size, and ids past the embedding's rows have no vector. */
static TernaryError check_vocab_rows(const SrcModel *m, const HfShape *s) {
    const GGUFTensor *t = gguf_find_tensor(m->hdr, "token_embd.weight");
    if (!t || t->n_dims != 2 || (uint64_t)s->vocab <= t->dims[1]) return TN_OK;
    fprintf(stderr, "[hf] config.json: vocab_size %ld is larger than the embedding's %llu rows\n",
            s->vocab, (unsigned long long)t->dims[1]);
    return TN_ERR_INVALID_CONFIG;
}

TernaryError hf_config_build(SrcModel *m, const char *dir, const JsonValue *cfg) {
    HfShape s;
    memset(&s, 0, sizeof(s));
    Experts x;
    memset(&x, 0, sizeof(x));
    TernaryError e = read_shape(&s, cfg);
    if (e == TN_OK) e = hf_quant_config(&s.quant, cfg);
    if (e == TN_OK && s.n_expert > 0) {
        x.n_layer = s.n_layer;
        x.n_expert = s.n_expert;
        x.e = (const StEntry **)calloc((size_t)s.n_layer * 3 * (size_t)s.n_expert, sizeof(*x.e));
        x.q = (HfQuantOut *)calloc((size_t)s.n_layer * 3 * (size_t)s.n_expert, sizeof(*x.q));
        if (!x.e || !x.q) e = TN_ERR_OOM;
    }
    if (e == TN_OK) e = open_shards(m, dir);
    for (int i = 0; e == TN_OK && i < m->n_shards; i++)
        for (int j = 0; e == TN_OK && j < m->shards[i].n; j++)
            e = add_tensor(m, &m->shards[i].e[j], &s, &x);
    if (e == TN_OK && x.e) e = stack_experts(m, &x);
    /* On an error some repacked experts were never stacked (and freed). */
    for (size_t i = 0; x.q && i < (size_t)x.n_layer * 3 * (size_t)x.n_expert; i++)
        free(x.q[i].data);
    free(x.e);
    free(x.q);
    if (e == TN_OK) e = check_vocab_rows(m, &s);
    if (e == TN_OK) e = add_rope_freqs(m, cfg, &s);
    if (e == TN_OK) e = write_meta(m, cfg, &s, dir);
    if (e == TN_OK && src_meta_u32(m, "general.file_type", file_type(m))) e = TN_ERR_INVALID_CONFIG;
    free(s.hybrid);
    return e;
}
