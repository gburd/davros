#ifndef TN_ROPE_H
#define TN_ROPE_H

#include <math.h>

/**
 * Precompute the RoPE frequency table: freq[i] = 1.0 / pow(theta, 2*i/head_dim).
 *
 * @param out       Output array (must hold head_dim/2 floats)
 * @param head_dim  Dimension per head (must be even)
 * @param theta     RoPE base frequency (e.g. 10000.0)
 */
void rope_precompute_freqs(float *out, int head_dim, float theta);

/* rope_precompute_freqs, then out[i] /= factors[i] for i < n_factors: the
 * per-dimension frequency factors of Llama 3.1+ (llama.cpp ggml_rope_ext's
 * freq_factors divide each pair's base angle). factors NULL: no change. */
void rope_precompute_freqs_ff(float *out, int head_dim, float theta,
                              const float *factors, int n_factors);

/**
 * Apply Rotary Positional Embedding (RoPE) with full YaRN frequency interpolation.
 *
 * Uses NORMAL layout: interleaved pairs (v[2i], v[2i+1]) rotated by freq[i].
 * Supports YaRN per-dimension blending:
 *   - freq_scale = 1/factor (e.g. 0.025 for factor=40)
 *   - ext_factor = 1.0 for yarn, 0.0 for no extension
 *   - attn_factor = 1/(1 + log_mul * ln(1/freq_scale))
 *   - corr[0..1] = dimension blend boundary [low, high]
 *
 * @param q             Query vector (dim floats, modified in-place)
 * @param k             Key vector (kv_dim floats, modified in-place)
 * @param freq          Precomputed frequency table (head_dim/2 floats)
 * @param head_dim      Dimension per head
 * @param pos           Token position in the sequence
 * @param n_heads       Number of query heads
 * @param n_kv_heads    Number of KV heads
 * @param freq_scale    YaRN frequency scale (1/rope_factor). 1.0 = no scaling.
 * @param ext_factor    YaRN extension factor (0=linear, 1=full YaRN)
 * @param attn_factor   YaRN amplitude correction factor
 * @param corr          YaRN correction dimension bounds [low, high]
 */
void apply_rope(float *q, float *k, const float *freq,
                int head_dim, int pos, int n_heads, int n_kv_heads,
                float freq_scale, float ext_factor, float attn_factor,
                const float corr[2]);

/* Pair layout of the rotary embedding — which two dimensions rotate together.
 * NORM: (v[2i], v[2i+1]) — llama-family GGUFs (the converter permutes Q/K).
 * NEOX: (v[i], v[i+d/2]) — "rotate half": Qwen2/3, Phi, Gemma, StableLM,
 * BitNet b1.58 GGUFs, ... (llama.cpp's LLAMA_ROPE_TYPE_NEOX group). */
typedef enum { ROPE_LAYOUT_NORM = 0, ROPE_LAYOUT_NEOX = 1 } RopeLayout;

/* apply_rope with an explicit layout (apply_rope == ROPE_LAYOUT_NORM). */
void apply_rope_ex(float *q, float *k, const float *freq,
                   int head_dim, int pos, int n_heads, int n_kv_heads,
                   float freq_scale, float ext_factor, float attn_factor,
                   const float corr[2], int layout);

/* Layout a GGUF general.architecture string uses (mirrors llama.cpp's
 * llama_model_rope_type for the architectures this engine can load). */
int rope_layout_for_arch(const char *arch);
const char *rope_layout_name(int layout);
int rope_layout_parse(const char *s); /* "norm" | "neox" -> layout, -1 otherwise */

/* YaRN's blend bounds corr [low, high] for a head of width head_dim, as
 * the CPU's attention computes them (attention.c's Step 3), from the
 * Config's rope_theta, rope_orig_ctx_len and rope_yarn_beta_{fast,slow}.
 * Header-only: the OpenVINO module links nothing of davros. */
static inline void rope_yarn_corr(float corr[2], int head_dim, float theta, int orig_ctx,
                                  float beta_fast, float beta_slow) {
    const float pi = 3.14159265358979323846f, log_base = logf(theta), hd = (float)head_dim;
    float start = floorf(hd * logf((float)orig_ctx / (beta_fast * 2.0f * pi)) / (2.0f * log_base));
    float end = ceilf(hd * logf((float)orig_ctx / (beta_slow * 2.0f * pi)) / (2.0f * log_base));
    corr[0] = start < 0.0f ? 0.0f : start > hd - 1.0f ? hd - 1.0f : start;
    corr[1] = end < 0.0f ? 0.0f : end > hd - 1.0f ? hd - 1.0f : end;
}

/* Rotation angle i at pos and its amplitude *mscale, as rope.c's
 * rope_angles (the same float operations in the same order, so the cos
 * and sin of the result are rope.c's bits). */
static inline float rope_yarn_angle(const float *freq, int i, int pos, float freq_scale,
                                    float ext_factor, float attn_factor, const float corr[2],
                                    float *mscale) {
    float theta_extrap = (float)pos * freq[i];
    float theta_interp = freq_scale * theta_extrap;
    *mscale = attn_factor;
    if (ext_factor == 0.0f) return theta_interp;
    float span = corr[1] - corr[0] > 0.001f ? corr[1] - corr[0] : 0.001f;
    float y = ((float)i - corr[0]) / span;
    y = y < 0.0f ? 0.0f : y > 1.0f ? 1.0f : y;
    float ramp = (1.0f - y) * ext_factor;
    *mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    return theta_interp * (1.0f - ramp) + theta_extrap * ramp;
}

#endif /* TN_ROPE_H */
