#ifndef TN_MOE_CONFIG_H
#define TN_MOE_CONFIG_H

#include "core/error.h"
#include <stdbool.h>
#include <stddef.h>   /* size_t */
#include <stdint.h>   /* int32_t */

/* Routed experts per layer the forward pass supports: moe_ffn.c and
 * moe_router.c keep per-expert scores and picks in arrays of this size.
 * Both model readers refuse more. */
#define MOE_MAX_EXPERTS 512

/**
 * MoEConfig — Mixture of Experts routing configuration.
 *
 * For dense models (BitNet, Llama), all fields are zero/false.
 * For MoE models (DeepSeek-V2, Mixtral), these fields describe the
 * routing topology that replaces the standard dense FFN.
 *
 * The MoE FFN structure per layer:
 *   - A gate weight matrix: [dim × num_experts]
 *   - num_experts independent FFNs (each with w1, w2, w3)
 *   - At runtime: only top num_experts_per_tok experts execute per token
 */
typedef struct {
    int  num_experts;             /* total routed experts per layer, e.g. 64 (DeepSeek-V2-Lite) */
    int  num_experts_per_tok;     /* top-k active per token, e.g. 6                               */
    int  expert_hidden_dim;       /* each routed expert's FFN hidden dim                          */
    bool is_moe;                  /* false → dense model, all MoE code is a no-op                */
    int  first_k_dense_replace;   /* DeepSeek: first N layers use dense FFN, rest use MoE         */
                                  /* set to 0 if all layers are MoE (e.g. Mixtral)                */
    int  n_shared_experts;        /* DeepSeek: always-active shared experts per MoE layer (0=none)*/
    int  shared_expert_hidden_dim;/* hidden dim of the shared-expert FFN (n_shared × moe_intermediate_size) */

    /* MLA (Multi-head Latent Attention) fields — Phase 17.5 extension.
     * Bytes 28–47 of the MoE header (were padding, always zero in old files).
     * has_mla == 0 for ALL non-MLA models → MLA code is never reached.           */
    int  has_mla;             /* 1 for DeepSeek-V2-style MLA, 0 otherwise          */
    int  kv_lora_rank;        /* latent KV dim, e.g. 512                           */
    int  qk_nope_head_dim;    /* per-head non-positional Q/K dim, e.g. 128         */
    int  qk_rope_head_dim;    /* per-head RoPE positional dim, e.g. 64             */
    int  v_head_dim;          /* per-head value dim, e.g. 128                      */
    /* MLA in the split layout of current llama.cpp conversions (2026-11-29,
     * B14b): "<arch>.attention.key_length_mla" / "value_length_mla" present,
     * attn_kv_b split per head into attn_k_b / attn_v_b, attention absorbed
     * over a latent cache (mla_attention.c). 0 = the legacy attn_kv_b layout. */
    int  mla_absorbed;
    int  q_lora_rank;         /* query LoRA width (attn_q_a / attn_q_b), 0 = attn_q */

    /* Qwen3.5/3.6 hybrid Gated-DeltaNet + Gated-Attention fields.
     * has_linear_attn == 0 for ALL non-hybrid models → this code path is never
     * reached, same convention as has_mla above. Populated by
     * moe_config_from_gguf() for arch=="qwen35" (see gguf_loader.c). */
    int  has_linear_attn;        /* 1 for Qwen3.5/3.6-style hybrid attention, 0 otherwise */
    int  q35_block_heads;        /* Qwen3-Next: a q/k-head serves a block of v-heads, not a
                                     cycle (qwen35_attention.c q35_head_repeat_index) */
    int  full_attention_interval;/* every Nth layer (1-indexed) is full-attention, rest linear */
    int  attn_head_dim;          /* full-attention per-head dim (key_length/value_length),
                                     NOT dim/n_heads — this arch's Q/K/V shapes don't factor evenly */
    int  attn_rope_dim;          /* partial-rotary dim for full-attention layers (<= attn_head_dim) */
    int  ssm_conv_kernel;        /* depthwise causal conv1d kernel size (e.g. 4) */
    int  ssm_group_count;        /* linear-attention K/Q head count (repeats to ssm_time_step_rank) */
    int  ssm_inner_size;         /* linear-attention total value width (num_v_heads * head_v_dim) */
    int  ssm_state_size;         /* linear-attention per-head K/V dim (e.g. 128) */
    int  ssm_time_step_rank;     /* linear-attention V head count (== num decay/gate heads) */
    /* Qwen4's sparse attention (QSA, transformer/qwen4.h): every
     * full-attention layer's indexer has qsa_heads query heads of qsa_dim,
     * pools blocks of qsa_ratio cells and attends to qsa_top_k cells.
     * qsa_ratio 0: no indexer (dense attention). */
    int  qsa_heads, qsa_dim, qsa_top_k, qsa_ratio;

    /* Qwen3-MoE fields. has_qk_norm == 0 for ALL other models → this code
     * path is never reached, same convention as has_mla/has_linear_attn
     * above. Populated by moe_config_from_gguf() for arch=="qwen3moe" (see
     * gguf_loader.c). Reuses attn_head_dim (already defined above for
     * qwen35) rather than a new field — same "independent head_dim"
     * problem qwen35 already solves, populated from attention.key_length. */
    int  has_qk_norm;            /* 1 for Qwen3-MoE-style per-head QK RMSNorm before RoPE */
    int  attn_head_dim_swa;      /* Gemma 4: the head width of the sliding-window layers
                                    (attention.key_length_swa); 0 = attn_head_dim everywhere.
                                    The wide-head cache rows stay attn_head_dim wide. */

    /* Phase 22-SSM: pure state-space model (GGUF arch "mamba"). Reuses the
     * ssm_* fields above with Mamba-1 meaning: ssm_inner_size = d_inner,
     * ssm_state_size = d_state, ssm_conv_kernel = d_conv,
     * ssm_time_step_rank = dt_rank. 0 for every other model. */
    int  is_ssm;

    /* Nemotron-H hybrid (GGUF arch "nemotron_h_moe", 2026-11-17): Mamba-2,
     * attention and latent-MoE blocks chosen per layer
     * (transformer/nemotron_h.h). Reuses the ssm_* fields with Mamba-2
     * meaning: ssm_inner_size = d_inner, ssm_state_size = d_state,
     * ssm_conv_kernel = d_conv, ssm_time_step_rank = heads,
     * ssm_group_count = groups. 0 for every other model. */
    int  is_nemotron_h;
    /* RWKV-7 (GGUF arch rwkv7, 2026-12-03): its own stack and recurrent
     * state (transformer/rwkv7.h); no KV cache. 0 for every other model. */
    int  is_rwkv7;
    int  n_attn_layers;          /* Nemotron-H: layers with a KV cache (the rest have none) */
    /* Dense LFM2 (arch lfm2) of at most 64 layers: bit l set when layer l is
     * a short convolution (NEMO_SHORTCONV), clear for an attention layer;
     * 0 for every other model. The GPU modules run LFM2 by it, and size a
     * part's KV before they see the weights. */
    uint64_t sconv_layers;

    /* Router weighting (2026-10-21), GGUF keys "<arch>.expert_weights_scale",
     * "<arch>.expert_weights_norm", "<arch>.expert_gating_func" — same
     * semantics and defaults as llama.cpp's build_moe_ffn():
     *   gating:  MOE_GATING_SOFTMAX (1) or MOE_GATING_SIGMOID (2) over the
     *            router logits; top-k selects on those probabilities.
     *   norm:    renormalize the k selected weights to sum to 1
     *            (Qwen3-MoE always; DeepSeek per metadata, V2 = false).
     *   scale:   multiply the k weights (0 or 1 = no-op; DeepSeek-V2 = 16).
     * Previously the router always used softmax, never renormalized and
     * never scaled — wrong for Qwen3-MoE and for DeepSeek-V2 (non-Lite). */
    int   expert_gating_func;
    int   expert_weights_norm;
    float expert_weights_scale;
    /* Group-limited routing (2026-11-29), "<arch>.expert_group_count" and
     * "<arch>.expert_group_used_count" (DeepSeek-V3 n_group / topk_group;
     * see MoERouterOpts). 0 or 1 = no groups. */
    int   n_expert_groups;
    int   n_group_used;
    /* Llama 4 (2026-11-29): only every moe_layer_step-th layer routes
     * ((l + 1) % step == 0, "<arch>.interleave_moe_layer_step"; 0 = every
     * layer from first_k_dense_replace on), and the routing weight scales
     * the expert's input instead of its output (llama.cpp
     * weight_before_ffn). */
    int   moe_layer_step;
    int   weight_before_ffn;
} MoEConfig;

#define MOE_GATING_SOFTMAX 1
#define MOE_GATING_SIGMOID 2
/* GPT-OSS (llama.cpp SOFTMAX_WEIGHT): top-k on the raw logits, then the k
 * weights are the softmax of the k selected logits. */
#define MOE_GATING_SOFTMAX_WEIGHT 3
/* Llama 4 (llama.cpp LLM_ARCH_LLAMA4): top-k on the raw logits, each pick
 * weighted by the sigmoid of its logit. */
#define MOE_GATING_LLAMA4 4
/* PhiMoE (transformers modeling_phimoe.py sparsemixer, inference): top-2
 * only. The first pick is the largest logit, weighted by the softmax over
 * the logits within 2 * jitter_eps (relative) of it; the second is the
 * largest of the rest, weighted the same way over the rest. The two
 * weights do not sum to 1. */
#define MOE_GATING_SPARSEMIXER 5
#define MOE_SPARSEMIXER_JITTER_EPS 0.01f   /* Phi-3.5-MoE's router_jitter_noise */

/* True for models whose per-token state is recurrent (cannot be rewound to
 * an arbitrary earlier position or batched across positions): Qwen3.5/3.6
 * linear attention and pure SSMs. Gates prefix caching, prompt snapshots,
 * batched forward and speculative decoding. */
static inline int moe_is_recurrent(const MoEConfig *mc) {
    return mc && (mc->has_linear_attn || mc->is_ssm || mc->is_nemotron_h || mc->is_rwkv7);
}

/**
 * Initialise MoEConfig for a dense (non-MoE) model.
 * Sets is_moe=false and all other fields to 0.
 * Call this before weights_map() for BitNet/Llama models.
 */
void moe_config_init_dense(MoEConfig *mc);

/**
 * Read MoEConfig from a memory-mapped file at a given byte offset.
 * Advances *offset past the MoE header block.
 * Called from the model loader when the file header signals is_moe=true.
 *
 * MoE header binary layout (48 bytes, little-endian):
 *   int32  num_experts
 *   int32  num_experts_per_tok
 *   int32  expert_hidden_dim
 *   int32  first_k_dense_replace
 *   int32  is_moe  (1 = true)
 *   int32  n_shared_experts       (0 for Mixtral, 2 for DeepSeek-V2-Lite)
 *   int32  shared_expert_hidden_dim (0 if n_shared_experts == 0)
 *   int32  has_mla                (bytes 28-31; 0 in old files)
 *   int32  kv_lora_rank           (bytes 32-35)
 *   int32  qk_nope_head_dim       (bytes 36-39)
 *   int32  qk_rope_head_dim       (bytes 40-43)
 *   int32  v_head_dim             (bytes 44-47)
 *
 * Old model files have bytes 28-47 == 0 → has_mla = 0 → MLA path never taken.
 * No format break for any existing model.
 */
TernaryError moe_config_read(MoEConfig *mc, const void *data,
                              size_t data_size, size_t *offset);

/**
 * Print MoEConfig to stdout for boot diagnostics.
 */
void moe_config_print(const MoEConfig *mc);

/**
 * Returns true if layer `l` should use MoE FFN instead of dense FFN.
 * Dense layers (first_k_dense_replace > 0) always run the dense path.
 */
static inline bool moe_layer_is_moe(const MoEConfig *mc, int layer) {
    if (!mc || !mc->is_moe) return false;
    if (mc->moe_layer_step > 1) return (layer + 1) % mc->moe_layer_step == 0;
    return layer >= mc->first_k_dense_replace;
}

/* True for an LFM2 short-convolution layer (MoEConfig.sconv_layers). */
static inline int moe_layer_is_sconv(const MoEConfig *mc, int layer) {
    return mc && layer >= 0 && layer < 64 && ((mc->sconv_layers >> layer) & 1u);
}

/**
 * Returns true if layer `l` is a full-attention (GQA + partial-rotary + gate)
 * layer in a Qwen3.5/3.6-style hybrid model; false means it's a linear-attention
 * (Gated DeltaNet) layer. Formula matches llama.cpp's qwen35.cpp default:
 *   is_full_attention(l) == ((l + 1) % full_attention_interval == 0)
 * Always false when has_linear_attn is unset (dense/MLA models never reach this).
 */
static inline bool q35_layer_is_full_attn(const MoEConfig *mc, int layer) {
    if (!mc || !mc->has_linear_attn) return false;
    int interval = mc->full_attention_interval > 0 ? mc->full_attention_interval : 4;
    return ((layer + 1) % interval) == 0;
}

/* Full-attention layer `layer`'s index among the full-attention layers
 * (0, 1, ...): the batch core's KV pool keeps rows for those only. */
static inline int q35_full_index(const MoEConfig *mc, int layer) {
    int interval = mc->full_attention_interval > 0 ? mc->full_attention_interval : 4;
    return layer / interval;
}

/* Linear-attention layer `layer`'s index among the linear-attention layers
 * (the rollback record's rows, Q35Rollback). */
static inline int q35_linear_index(const MoEConfig *mc, int layer) {
    int interval = mc->full_attention_interval > 0 ? mc->full_attention_interval : 4;
    return layer - (layer + 1) / interval;
}

/* How many layers of n_layers are full-attention. */
static inline int q35_full_layers(const MoEConfig *mc, int n_layers) {
    int n = 0;
    for (int l = 0; l < n_layers; l++) n += q35_layer_is_full_attn(mc, l);
    return n;
}

#endif /* TN_MOE_CONFIG_H */
