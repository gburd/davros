#ifndef TN_WEIGHTS_H
#define TN_WEIGHTS_H

#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/platform.h"
#include <stdbool.h>

/* The most target layers a DFlash draft reads (DflashWeights.tap_layer). */
#define DFLASH_MAX_TAPS 16

/* Per-projection weight storage type constants (wq_type / wk_type / ... below).
 * Dispatch is purely data-driven — no model-name checks anywhere. */
#define WEIGHT_TYPE_F32  0   /* F32 heap or mmap — existing fallback path */
#define WEIGHT_TYPE_F16  1   /* F16 mmap zero-copy — 2× bandwidth vs F32  */
#define WEIGHT_TYPE_Q4K  3   /* Q4_K mmap zero-copy — fused matmul kernel  */
#define WEIGHT_TYPE_Q2_0 4   /* Q2_0 mmap zero-copy — fused matmul kernel (Qwen3.5/3.6 ternary) */
#define WEIGHT_TYPE_Q4K_X8 5 /* Q4_K repacked into llama.cpp's block_q4_Kx8 interleaved layout at
                              * load time — real multi-row SIMD-lane GEMV kernel (matmul_q4k_x8.c),
                              * not just independent-accumulator ILP (see docs/ai/mistakes.md,
                              * 2026-07-31 "attempt 6"). Only used when a projection's output
                              * dimension is a multiple of 8; falls back to WEIGHT_TYPE_Q4K
                              * otherwise (set per-projection at load time, gguf_loader.c). */
#define WEIGHT_TYPE_Q6K  6   /* Q6_K mmap zero-copy — fused matmul kernel (matmul_q6k.c); Q4_K_M
                              * files use it for attn_v/ffn_down. Was dequantised to F32 before
                              * 2026-10-18 (~4.9x the bytes per weight). */
#define WEIGHT_TYPE_TERNARY 7 /* packed ternary rows (core/unpack.h) repacked at load time from a
                              * BitNet I2_S GGUF tensor; selects layers_are_ternary. */
/* 2026-10-21: legacy 32-element GGUF quants kept zero-copy and run by the
 * Q8_0-activation integer kernels (math/q8_0_act.c) instead of being
 * dequantized to an F32 heap copy (4-6x the bytes per weight). */
#define WEIGHT_TYPE_Q5_0 8
#define WEIGHT_TYPE_Q5_1 9
#define WEIGHT_TYPE_Q8_0 10
/* 2026-11-20: Q5_K kept zero-copy (Phi-3.5 Q4_K_M's attn_qkv); it was
 * dequantized to F32 (4.6x the bytes). Q5_K, Q3_K and Q2_K run the integer
 * row dots of math/matmul_kq.c. */
#define WEIGHT_TYPE_Q5K  11
#define WEIGHT_TYPE_Q4_0 12   /* 2026-11-20: Q4_0/Q4_1 also on the q8_0_act kernels */
#define WEIGHT_TYPE_Q4_1 13
#define WEIGHT_TYPE_Q3K  14
#define WEIGHT_TYPE_Q2K  15
/* 2026-11-22: a GGUF_TYPE_DV_TRELLIS projection; the weight pointer is a
 * const TrMatrix * (quant/trellis.h) into the mapped file, run by
 * math/matmul_trellis.c. */
#define WEIGHT_TYPE_TRELLIS 16
/* 2026-11-29: BF16 mmap zero-copy (Hugging Face checkpoints are BF16); it
 * was dequantized to an F32 heap copy (2x the bytes). Rows widen to F32 in
 * the kernels; the GPU modules upload it as F16. */
#define WEIGHT_TYPE_BF16 17
/* 2026-12-01: Q8_0 in the 16-row interleaved form (backend/q8_0_r16.h) the
 * loader builds on AVX-512 VNNI hosts for the generic dense path's
 * projections with a row count that is a multiple of 16; run by
 * math/q8_0_r16.c with the bits of the Q8_0 kernels. Device modules turn
 * it back into GGUF rows (dv_q8_0_unpack_r16). */
#define WEIGHT_TYPE_Q8_0_R16 18
/* 2026-12-02: IQ4_XS mmap zero-copy, integer row dots on Q8K activations
 * (math/matmul_kq.c); it was an F32 heap copy (7.5x the bytes). Device
 * modules convert it to Q8_0 at upload (backend/to_q8_0.h). */
#define WEIGHT_TYPE_IQ4XS 19
/* 2026-12-02: IQ4_NL mmap zero-copy on the Q8_0-activation dots
 * (math/q8_0_act.c); likewise an F32 copy before, Q8_0 on devices. */
#define WEIGHT_TYPE_IQ4NL 20
/* 2026-12-03 (row 5-95 part 2): IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ1_M mmap zero-copy,
 * integer row dots on Q8K activations (math/matmul_iq23.c); F32 copies before. Q8_0 on
 * devices, as IQ4_XS. */
#define WEIGHT_TYPE_IQ2XS 21
#define WEIGHT_TYPE_IQ2S 22
#define WEIGHT_TYPE_IQ3XXS 23
#define WEIGHT_TYPE_IQ3S 24
#define WEIGHT_TYPE_IQ1M 25
/* 2026-12-05 (row 5-136): dense IQ2_XXS and IQ1_S the same way; F32 copies before (an
 * IQ1_M file's IQ2_XXS attention outputs among them). */
#define WEIGHT_TYPE_IQ2XXS 26
#define WEIGHT_TYPE_IQ1S 27

/* Block size for the classifier INT8/INT4 quantization scale granularity
 * (weights_build_classifier_quant in weights.c, consumed by
 * parallel_matmul_i8/i4 in parallel_matmul.c). 32 matches the sub-block
 * granularity already used by GGUF's own k-quant formats (Q4_K etc. — see
 * gguf_quant.c) — a reasonable, well-precedented default, not a per-model
 * hardcode. */
#define TN_CLS_QUANT_BLOCK 32

typedef struct {
    /* Token embedding table: vocab_size * dim stored as bfloat16 (tn_u16).
     * Used by the classifier (lm_head) and as BF16 lookup fallback.
     * When embd_f32 is non-NULL (GGUF quantized models), embed_token uses
     * the F32 table directly — matching llama.cpp's single-conversion path. */
    tn_u16 *token_embedding_table;

    /* F32 embedding table (optional): populated for GGUF models where
     * token_embd.weight is quantized (Q4_K etc.). Matches llama.cpp's
     * ggml_get_rows() path: Q4_K → F32 directly, no BF16 intermediate.
     * NULL for .bin format models and BF16/F16/F32 GGUF embeddings. */
    float  *embd_f32;

    /* Per-layer attention weights (arrays of n_layers pointers) */
    tn_i8 **wq;          /* Query:  dim * dim */
    tn_i8 **wk;          /* Key:    dim * kv_dim */
    tn_i8 **wv;          /* Value:  dim * kv_dim */
    tn_i8 **wo;          /* Output: dim * dim */
    float  *sq, *sk, *sv, *so;  /* per-layer scales */

    /* Per-layer FFN weights */
    tn_i8 **w1;          /* Gate:   dim * hidden_dim */
    tn_i8 **w2;          /* Down:   hidden_dim * dim */
    tn_i8 **w3;          /* Up:     dim * hidden_dim */
    float  *s1, *s2, *s3;       /* per-layer scales */

    /* Per-layer normalization (kept as float for stability) */
    float **rms_att_weight;      /* dim per layer (input_layernorm) */
    float **rms_ffn_weight;      /* dim per layer (post_attention_layernorm) */
    float **rms_attn_sub_norm;   /* dim per layer (BitNet attn_sub_norm, may be NULL) */
    float **rms_ffn_sub_norm;    /* hidden_dim per layer (BitNet ffn_sub_norm, may be NULL) */
    float  *rms_final_weight;    /* dim */
    /* Gemma 2/3 post-norms (2026-11-20): RMSNorm of the attention output
     * before its residual add, and of the FFN output before its add. NULL
     * entries for every other model. */
    float **rms_post_att_weight; /* dim per layer (post_attention_norm) */
    float **rms_post_ffn_weight; /* dim per layer (post_ffw_norm) */
    /* RoPE frequencies of the sliding-window layers ([head_dim / 2], base
     * Config.rope_theta_swa), NULL when the model has none. In the store. */
    float  *rope_freq_swa;
    /* GPT-OSS (2026-11-20), [n_layers] arrays with NULL entries for every
     * other model: the attention output bias [dim], the per-head attention
     * sink logits [n_heads] (an extra softmax term with no value), the
     * router bias [n_experts], and the stacked expert biases (gate and up
     * [n_experts][expert hidden], down [n_experts][dim]). Into the mmap. */
    float **bo;
    float **attn_sinks;
    float **moe_gate_b;
    float **moe_b1, **moe_b3, **moe_b2;
    /* DeepSeek-V3 expert selection bias (blk.N.exp_probs_b.bias,
     * [n_experts] F32 in the mmap): steers the top-k only. NULL entries
     * for the layers and models without one. */
    float **moe_probs_b;

    /* Output classifier: dim * vocab_size.
     * Weight-tied to token_embedding_table when wcls_is_ternary is false. */
    tn_u16 *wcls;
    float   wcls_scale;
    bool    wcls_is_ternary; /* true = separate packed ternary lm_head */
    bool    layers_are_ternary;

    /* Per-layer, per-projection weight storage type for non-ternary GGUF
     * models: arrays of n_layers ints, set at load time by gguf_loader from
     * each individual tensor's own on-disk format. Dispatch in attention.c /
     * ffn.c indexes these by [layer] to select the right kernel per
     * projection. The ternary path (layers_are_ternary=true) ignores these
     * fields entirely.
     *
     * Two dimensions of "not actually uniform" here, both found bringing up
     * Qwen3-8B-Q4_K_M (2026-07-30):
     *  1. Per-projection: mixed-precision GGUF schemes (e.g. Q4_K_M) assign
     *     different quant types to different tensor roles in the same
     *     model — attn_v/ffn_down are often Q6_K (dequanted to F32 here)
     *     while attn_q/k/o and ffn_gate/up are Q4_K (zero-copy). A single
     *     shared flag fed wv/w2's F32-heap data to the Q4_K kernel as if it
     *     were raw Q4_K bytes whenever any *other* projection was Q4_K.
     *  2. Per-layer: even for one fixed role (e.g. attn_v), the type is NOT
     *     constant across layers — this file's attn_v/ffn_down are Q6_K on
     *     layers 0-3 but Q4_K on layers 4-5, back to Q6_K on layer 6, etc.
     *     A single scalar per role (last-layer-wins) misdispatched every
     *     layer whose type didn't match the last one loaded — silent
     *     numerical garbage that happened to stay finite for a few layers
     *     before producing an actual NaN/Inf that then poisoned the rest of
     *     the forward pass. Confirmed via --dump-tensors: l_out absmax grew
     *     14 -> 53 -> 71 -> 75 over layers 0-3, then NaN from layer 4 on. */
    int     *wq_type, *wk_type, *wv_type, *wo_type;  /* [n_layers], attention */
    int     *w1_type, *w2_type, *w3_type;            /* [n_layers], FFN gate/down/up */

    /*
     * INT8 quantized classifier (computed at load time from BF16 wcls).
     * Halves LM head bandwidth (656 MB BF16 → 328 MB INT8) for ~2x speedup
     * on the classifier matmul, which is 35% of total inference time.
     * Set to NULL when wcls_is_ternary (ternary path is already fast).
     *
     * Weights are stored as unsigned uint8 (original + 128 bias).
     *
     * 2026-07-31: switched from one scale per ROW to one scale per
     * TN_CLS_QUANT_BLOCK-element BLOCK, with each block's scale chosen to
     * minimize squared reconstruction error rather than pure max-abs — a
     * real user-reported gap (GitHub issue #27: single-row-scale rounding
     * "completely ignores the whole issue of perplexity"). See
     * docs/ai/mistakes.md for the before/after and the honest throughput
     * tradeoff (the VNNI dpbusds fast path, which relied on one row-wide
     * bias correction that doesn't hold per-block, was dropped in favor of
     * the portable FMA path applied per block).
     */
    tn_u8  *wcls_i8;        /* vocab_size * dim unsigned (biased +128), or NULL */
    float  *wcls_i8_scales;  /* vocab_size * ceil(dim/TN_CLS_QUANT_BLOCK) block scales, or NULL */

    /*
     * INT4 quantized classifier (computed at load time from BF16 wcls).
     * Packs 2 weights per byte: low nibble = w[2k], high nibble = w[2k+1].
     * Unsigned storage: w_signed + 8 → [1, 15] (symmetric around 8).
     * Halves LM head bandwidth again (328 MB INT8 → 164 MB INT4).
     * Same 2026-07-31 block-wise-scale change as wcls_i8_scales above —
     * this was the specific path GitHub issue #27 called out ("maximum
     * reduction to INT4 as a mere casting").
     */
    tn_u8  *wcls_i4;        /* vocab_size * ceil(dim/2) packed, or NULL */
    float  *wcls_i4_scales;  /* vocab_size * ceil(dim/TN_CLS_QUANT_BLOCK) block scales, or NULL */

    /*
     * Phase 17: Mixture of Experts (MoE) weights.
     * All pointers are NULL for dense models (BitNet, Llama).
     * Populated by moe_weights_alloc() + moe_weights_map() for MoE models.
     *
     * Dimensions:
     *   moe_gate_w[layer]       → packed ternary [dim × num_experts]
     *   moe_w{1,2,3}[layer][e] → packed ternary expert FFN weights
     *   moe_s{1,2,3}[layer][e] → per-expert ternary scales
     *
     * Shared experts (DeepSeek-V2 style — always active per MoE layer):
     *   moe_shared_w{1,2,3}[layer] → packed ternary shared FFN weights
     *   moe_shared_s{1,2,3}[layer] → shared expert scales
     *   NULL when MoEConfig.n_shared_experts == 0
     */
    tn_i8  **moe_gate_w;         /* [n_layers] gate matrix pointers           */
    float   *moe_gate_s;         /* [n_layers] gate scale factors             */
    tn_i8 ***moe_w1;             /* [n_layers][num_experts] gate/up proj      */
    tn_i8 ***moe_w2;             /* [n_layers][num_experts] down proj         */
    tn_i8 ***moe_w3;             /* [n_layers][num_experts] up proj           */
    float  **moe_s1;             /* [n_layers][num_experts] w1 scales         */
    float  **moe_s2;             /* [n_layers][num_experts] w2 scales         */
    float  **moe_s3;             /* [n_layers][num_experts] w3 scales         */
    /* Shared experts (DeepSeek-V2): always-active FFN per MoE layer */
    tn_i8  **moe_shared_w1;      /* [n_layers] shared gate_proj              */
    tn_i8  **moe_shared_w2;      /* [n_layers] shared down_proj              */
    tn_i8  **moe_shared_w3;      /* [n_layers] shared up_proj                */
    float   *moe_shared_s1;      /* [n_layers] shared w1 scale               */
    float   *moe_shared_s2;      /* [n_layers] shared w2 scale               */
    float   *moe_shared_s3;      /* [n_layers] shared w3 scale               */
    /* Qwen2-MoE (2026-12-02): the shared expert's output scaled by
     * sigmoid(moe_shared_gate[l] . x), x the FFN's normed input; [n_layers]
     * pointers to dim F32 values into the mmap, NULL entries (or the array
     * NULL) for an ungated shared expert. */
    float  **moe_shared_gate;

    /* Phase 17.6: MLA (Multi-head Latent Attention) weight pointers.
     * All NULL for non-MLA models — zero memory overhead.
     * Populated by moe_weights_alloc() + moe_weights_map() when has_mla=1.
     *
     * Dimensions (DeepSeek-V2-Lite example):
     *   mla_wq[layer]    → packed ternary [n_heads*(qk_nope+qk_rope) × dim]
     *                       e.g. [3072 × 2048]
     *   mla_wkv_a[layer] → packed ternary [(kv_lora_rank+qk_rope) × dim]
     *                       e.g. [576 × 2048]
     *   mla_wkv_b[layer] → packed ternary [n_kv_heads*(qk_nope+v_head) × kv_lora_rank]
     *                       e.g. [4096 × 512]
     */
    tn_i8  **mla_wq;             /* [n_layers] full Q projection              */
    tn_i8  **mla_wkv_a;          /* [n_layers] KV compress projection         */
    tn_i8  **mla_wkv_b;          /* [n_layers] KV expand projection           */
    float   *mla_sq;             /* [n_layers] Q projection scale             */
    float   *mla_skv_a;          /* [n_layers] KV compress scale              */
    float   *mla_skv_b;          /* [n_layers] KV expand scale                */
    /* Absorbed MLA (MoEConfig.mla_absorbed, 2026-11-29): mla_wq (or the
     * query LoRA mla_wq_a, its norm and mla_wq_b), mla_wkv_a and wo zero-copy
     * in the file's type, and per head the absorbed key k_b ([n_heads]
     * [kv_lora_rank rows][qk_nope inner]) and value v_b ([n_heads][v_head
     * rows][kv_lora_rank inner]). Types are WEIGHT_TYPE_* per layer; the
     * output projection's is wo_type. NULL for every other model. */
    tn_i8  **mla_wq_a, **mla_wq_b, **mla_wk_b, **mla_wv_b;
    float  **mla_q_a_norm;
    int     *mla_wq_type, *mla_wkv_a_type, *mla_wq_a_type, *mla_wq_b_type;
    int     *mla_wk_b_type, *mla_wv_b_type;
    /* The fused layout's KV expansion (mla_wkv_b), WEIGHT_TYPE_* per layer;
     * mla_wq_type, mla_wkv_a_type and wo_type hold the others' (2026-12-02:
     * MLA_MATMUL dispatches on them, so BF16 and every typed format stay as
     * in the file). */
    int     *mla_wkv_b_type;

    /* GGUF DeepSeek: routed expert weights kept in quantized form to avoid
     * dequantizing ~50 GB of expert data upfront. When has_expert_quant=true:
     *   moe_w{1,3}[l][e] → raw quantized bytes (mmap pointer, NOT heap)
     *   moe_w2[l][e]     → raw quantized bytes (mmap pointer, NOT heap)
     *   moe_s{1,2,3}[l][e] unused (set to 0.0f)
     * Dequantization happens per-expert at inference time in moe_ffn.c. */
    bool    has_expert_quant;           /* true = routed expert weights are quantized */
    int     expert_w13_quant_type;      /* GGUFType for w1/w3 — fallback when per_layer is NULL */
    int     expert_w2_quant_type;       /* GGUFType for w2 (down experts) — layer 0 fallback   */
    int    *expert_w13_quant_per_layer; /* per-layer GGUFType for w1/w3; NULL=use above */
    int    *expert_w2_quant_per_layer;  /* per-layer GGUFType for w2;    NULL=use above */
    /* Per-layer quant type for shared expert projections.
     * GGUF type code stored per layer: 12=Q4_K (use parallel_matmul_q4k),
     * 13=Q5_K→F32 (use parallel_matmul_float32), 0=F32.
     * NULL when all layers use the same type (use scalar has_shared_w*_quant).
     * Follows the expert_w2_quant_per_layer pattern for consistency. */
    int    *shared_w1_type_per_layer;  /* per-layer GGUF type for gate proj */
    int    *shared_w2_type_per_layer;  /* per-layer GGUF type for down proj */
    int    *shared_w3_type_per_layer;  /* per-layer GGUF type for up   proj */

    int      moe_alloc_layers;         /* number of layers allocated for MoE arrays */

    /*
     * Qwen3.5/3.6 hybrid Gated-DeltaNet + Gated-Attention weights (see
     * MoEConfig.has_linear_attn). All NULL/false for every other model.
     *
     * Full-attention layers (q35_layer_is_full_attn() true) reuse the
     * existing wq/wk/wv/wo fields above (same semantic role: Q/K/V/output
     * projections — wq holds the combined Q+gate projection, width
     * 2*n_head*attn_head_dim) plus the two per-head RMSNorm weights below.
     * Dense FFN (w1/w2/w3) and both RMSNorms (rms_att_weight/rms_ffn_weight)
     * are shared by both layer types — Qwen3.5's FFN is plain SwiGLU.
     *
     * Linear-attention (Gated DeltaNet) layers use q35_ssm_* instead;
     * wq/wk/wv/wo stay NULL for those layers (same NULL-for-inapplicable-
     * layer-type convention already used by MLA's wq/wk/wv vs mla_wq).
     */
    float **q35_attn_q_norm;   /* [n_layers] full-attn: RMSNorm weight, len=attn_head_dim */
    float **q35_attn_k_norm;   /* [n_layers] full-attn: RMSNorm weight, len=attn_head_dim */

    tn_i8 **q35_ssm_qkv;       /* [n_layers] linear-attn: combined q+k+v proj (pre-conv) */
    tn_i8 **q35_ssm_gate;      /* [n_layers] linear-attn: z output-gate proj */
    float **q35_ssm_conv1d;    /* [n_layers] linear-attn: depthwise causal conv kernel, F32,
                                   [conv_kernel][key_dim*2+value_dim] */
    float **q35_ssm_dt_bias;   /* [n_layers] linear-attn: dt bias, F32, [ssm_time_step_rank] */
    float **q35_ssm_a;         /* [n_layers] linear-attn: per-head decay param, F32,
                                   [ssm_time_step_rank] */
    tn_i8 **q35_ssm_alpha;     /* [n_layers] linear-attn: alpha (dt) proj, dim -> ssm_time_step_rank */
    tn_i8 **q35_ssm_beta;      /* [n_layers] linear-attn: beta (write-strength) proj, same shape */
    float **q35_ssm_norm;      /* [n_layers] linear-attn: gated RMSNorm weight, F32,
                                   [ssm_state_size] (== head_v_dim) */
    tn_i8 **q35_ssm_out;       /* [n_layers] linear-attn: output proj, ssm_inner_size -> dim */
    /* WEIGHT_TYPE_* of the linear-attention projections above, [n_layers]
     * each, in this order: qkv, gate, alpha, beta, out (2026-11-29, B19:
     * any type a dense kernel runs, not only PrismML Q2_0). The
     * full-attention layers' are wq_type..wo_type. */
    int   *q35_ssm_type[5];

    /*
     * Qwen3-MoE per-head QK-norm weights (see MoEConfig.has_qk_norm). All
     * NULL for every other model. Consumed only by qwen3moe_attention.c's
     * dedicated forward function (not the generic GQA path in
     * attention.c) — arch-prefixed like q35_attn_q_norm/k_norm above,
     * since both are per-arch-specific-function state, not shared code.
     */
    float **qwen3moe_attn_q_norm;  /* [n_layers] RMSNorm weight, len=attn_head_dim */
    float **qwen3moe_attn_k_norm;  /* [n_layers] RMSNorm weight, len=attn_head_dim */

    /* Optional Q/K/V projection biases (Qwen2/2.5 "attn_{q,k,v}.bias"),
     * [n_layers] pointers, NULL entries when the model has none. Added after
     * the projection, before QK-norm/RoPE (llama.cpp build_qkv order). */
    float **bq, **bk, **bv;
    /* Phi-2 and StarCoder2 (2026-12-02), NULL entries for every other
     * model: the biases of the FFN's input projection w1 [hidden_dim] and
     * of w2 [dim], of the attention and FFN norms [dim] (Config.layer_norm),
     * and of the final norm [dim] and the classifier [vocab_size]. A layer
     * with no w3 has no gate: w1 is its up projection. Into the mmap. */
    float **b1, **b2;
    float **att_norm_b, **ffn_norm_b;
    const float *final_norm_b;
    const float *wcls_b;

    /* Zero-copy Q2_0 embedding / LM-head tables (used instead of embd_f32 /
     * token_embedding_table / wcls when q35_is_q2_0_model is set — Q2_0 is
     * too large to dequantize upfront: ~5 GB each for a 27B-class model). */
    bool        q35_is_q2_0_model;

    /* Phase 22-SSM: Mamba block weights (MoEConfig.is_ssm). NULL for every
     * other model; owned here and released by weights_free_pointers(). */
    struct MambaWeights *mamba;
    /* Nemotron-H hybrid stack (MoEConfig.is_nemotron_h), NULL otherwise;
     * owned here, freed by weights_free_pointers(). */
    struct NemotronHWeights *nemo;
    struct Rwkv7Weights *rwkv7;      /* RWKV-7 (transformer/rwkv7.h), NULL otherwise */
    /* Gemma 4 (Config.ple_dim, layer_output_scale): per-layer embeddings
     * and output scales, NULL otherwise; owned here, freed by
     * weights_free_pointers(). */
    struct Gemma4Weights *g4;
    /* Per-layer FFN widths ([n_layers]; Gemma 4's feed_forward_length
     * array), NULL when every layer is Config.hidden_dim wide (which is
     * then their maximum). */
    int *ffn_dim;
    /* Gemma 3n (Config.altup_n): AltUp and LAuReL, NULL otherwise; owned
     * here, freed by weights_free_pointers(). Its per-layer embeddings are
     * g4's. */
    struct Gemma3nWeights *g3n;
    /* Qwen4 (qwen4exp): hyper-connections and the n-gram embedding
     * (transformer/qwen4.h), NULL otherwise; freed by weights_free_pointers().
     * When set, the Qwen3.5 attention and MoE blocks take their input as
     * given (no pre-norm) and return their output in x (no residual). */
    struct Qwen4Weights *q4;
    /* A DeepSeek-V3 / GLM nextn (MTP) layer's model (gguf_nextn_view): the
     * input projection of [enorm(embedding) | hnorm(h)], [dim][2 * dim],
     * and the two norms [dim], h being the trunk's final-normed hidden of
     * the row before. NULL otherwise; freed by weights_free_pointers(). */
    struct NextnWeights {
        tn_i8 *eh;
        int eh_type;
        float *enorm, *hnorm;
    } *nextn;
    /* A DFlash draft's model (arch "dflash", transformer/dflash.h): the
     * projection of the target's tapped hidden states, [dim][n_taps *
     * target dim], its norm [dim], the taps (target layer-input indices),
     * the trained block and the mask token. The draft has no embedding or
     * head of its own: dflash_bind() lends it the target's. NULL
     * otherwise; freed by weights_free_pointers(). */
    struct DflashWeights {
        tn_i8 *fc;
        int fc_type;
        float *fc_norm;
        int n_taps, tap_layer[DFLASH_MAX_TAPS], target_dim;
        int block_size, mask_token, causal;
    } *dflash;
    /* The gaussian top-k activation sparsity's multiplier per layer
     * ([n_layers]; Gemma 3n's activation_sparsity_scale): the FFN gate
     * keeps max(0, g - (mean + k * std)) before its activation where k is
     * finite. NULL when no layer has one. */
    float *ffn_sparsity;
    /* Bidirectional encoder (bert, nomic-bert; Config.is_encoder), NULL
     * otherwise; owned here, freed by weights_free_pointers(). */
    struct EncoderWeights *enc;
    /* A causal reranker's head (Config.pooling ENC_POOL_RANK: Qwen3-Reranker,
     * transformer/encoder.h EncRankHead), NULL otherwise; owned here, freed by
     * weights_free_pointers(). */
    struct EncRankHead *rank;
    /* Token embedding kept in the file's own format and decoded one row
     * per token (embed_token_raw), when not NULL: Nemotron-H's Q8_0 table
     * is 0.5 GiB, 2 GiB as F32. embd_raw_type is a GGUFType. */
    const void *embd_raw;
    int         embd_raw_type;
    const void *q35_token_embd_raw;
    const void *q35_output_raw;

    /* 2026-10-21: zero-copy quantized LM head — GGUF output.weight kept in
     * its own Q4_K/Q6_K format (as llama.cpp runs it) instead of being
     * widened to a BF16 wcls copy (DeepSeek-V2-Lite: 172 MB streamed per
     * token instead of 420 MB, and 420 MB less RSS). forward.c uses it
     * whenever non-NULL and the user did not pass --classifier. Points into
     * the mmap; never freed. */
    const void *wcls_raw;
    int         wcls_raw_type;   /* GGUF_TYPE_Q4_K, GGUF_TYPE_Q6_K or GGUF_TYPE_Q8_0 */

    /* --expert-stream (ROADMAP 5.8): the routed experts' cache
     * (transformer/moe_stream.h), NULL when they are read from the mapping.
     * Owned here: moe_stream_detach before the mapping closes. */
    struct MoeStream *expert_stream;
} TransformerWeights;

/**
 * Allocate the pointer arrays (not the weight data itself — that's mmap'd).
 */
TernaryError weights_alloc_pointers(TransformerWeights *w, const Config *cfg);

/**
 * Free the pointer arrays.
 */
void weights_free_pointers(TransformerWeights *w);

/**
 * A view of w for layers [l0, n_layers): *out is a copy of w whose per-layer
 * arrays of the dense path (projections, their scales and types, norms,
 * biases, QK-norms) start at layer l0, so layer l of the view is layer
 * l0 + l of w. Nothing is allocated: never pass the view to
 * weights_free_pointers. Used with a Config whose n_layers is the range's
 * (backend/cpu_backend, 2026-11-15); MoE, MLA, SSM and hybrid arrays are
 * not shifted: a CPU part runs a QK-norm or MoE model's range on the
 * whole weights at the layers' own indices instead, and refuses the rest.
 */
void weights_layer_view(TransformerWeights *out, const TransformerWeights *w, int l0);

/**
 * Map weight pointers from mmap'd binary data.
 *
 * @param mc  MoE config — pass NULL or a zero-init struct for dense models.
 *            When mc->is_moe, per-layer dense FFN is skipped for MoE layers
 *            and moe_weights_map() is called automatically at the end.
 *
 * File layout for scale_mode=2 (ternary MoE):
 *   [0..127]   Header + MoE config (weight_data pointer starts at byte 128)
 *   [128+]     Per-layer weights (attention only for MoE layers)
 *   [after]    MoE block (gate + per-expert FFNs + optional shared expert)
 */
TernaryError weights_map(TransformerWeights *w, const Config *cfg,
                         const MoEConfig *mc,
                         tn_i8 *data, size_t data_size);

/**
 * Build INT8 and INT4 quantized classifier variants from the BF16 wcls table.
 * Called from weights_map() (native format) and weights_from_gguf() (GGUF).
 * No-op when wcls_is_ternary is true or hardware does not benefit.
 */
void weights_build_classifier_quant(TransformerWeights *w, const Config *cfg);

#endif /* TN_WEIGHTS_H */
