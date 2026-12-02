#include "math/rope.h"
#include <math.h>
#include <string.h>

void rope_precompute_freqs(float *out, int head_dim, float theta) {
    int half = head_dim / 2;
    for (int i = 0; i < half; i++) {
        out[i] = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
    }
}

void rope_precompute_freqs_ff(float *out, int head_dim, float theta,
                              const float *factors, int n_factors) {
    rope_precompute_freqs(out, head_dim, theta);
    int half = head_dim / 2;
    for (int i = 0; factors && i < half && i < n_factors; i++) out[i] /= factors[i];
}

/* YaRN ramp: 1 = extrapolate (use unscaled theta), 0 = interpolate (use scaled theta).
 * i0 is the raw dimension index; we use i0/2 as the half-index for comparison. */
static float rope_yarn_ramp_r(float low, float high, int i0) {
    float y = ((float)(i0 / 2) - low) / (high - low > 0.001f ? high - low : 0.001f);
    if (y < 0.0f) y = 0.0f;
    if (y > 1.0f) y = 1.0f;
    return 1.0f - y;
}

/* cos and sin (amplitude-scaled) of rotation angles i0..i0+n-1 at pos,
 * into cs[2*j], cs[2*j+1] for angle i0+j. Every head of a token rotates by
 * the same angles, so they are computed once per token: the per-head
 * cosf/sinf calls were 8% of a batched decode step (2026-11-11). Same float
 * operations in the same order as the per-head code, so results are
 * bit-identical. */
static void rope_angles(float *cs, const float *freq, int i0, int n, int pos,
                        float freq_scale, float ext_factor, float attn_factor,
                        const float corr[2]) {
    for (int j = 0; j < n; j++) {
        int i = i0 + j;
        float theta_extrap = (float)pos * freq[i];
        float theta_interp = freq_scale * theta_extrap;

        float theta;
        float mscale = attn_factor;
        if (ext_factor != 0.0f) {
            float ramp = rope_yarn_ramp_r(corr[0], corr[1], 2 * i) * ext_factor;
            theta  = theta_interp * (1.0f - ramp) + theta_extrap * ramp;
            mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
        } else {
            theta = theta_interp;
        }
        cs[2 * j]     = cosf(theta) * mscale;
        cs[2 * j + 1] = sinf(theta) * mscale;
    }
}

/* Rotate pairs i0..i0+n-1 of one head of width d. NORM pairs (v[2i], v[2i+1]);
 * NEOX ("rotate half") pairs (v[i], v[i+d/2]). */
static void rope_rotate(float *v, const float *cs, int i0, int n, int d, int layout) {
    int neox = layout == ROPE_LAYOUT_NEOX, half = d / 2;
    for (int j = 0; j < n; j++) {
        int i = i0 + j;
        float c = cs[2 * j], s = cs[2 * j + 1];
        float *p0 = neox ? v + i : v + 2 * i;
        float *p1 = neox ? v + i + half : v + 2 * i + 1;
        float v0 = *p0, v1 = *p1;
        *p0 = v0 * c - v1 * s;
        *p1 = v0 * s + v1 * c;
    }
}

/* Angles per pass; heads wider than 2 * ROPE_CHUNK take more than one pass. */
#define ROPE_CHUNK 256

void apply_rope_ex(float *q, float *k, const float *freq,
                   int head_dim, int pos, int n_heads, int n_kv_heads,
                   float freq_scale, float ext_factor, float attn_factor,
                   const float corr[2], int layout) {
    float cs[2 * ROPE_CHUNK];
    int half = head_dim / 2;
    for (int i0 = 0; i0 < half; i0 += ROPE_CHUNK) {
        int n = half - i0 < ROPE_CHUNK ? half - i0 : ROPE_CHUNK;
        rope_angles(cs, freq, i0, n, pos, freq_scale, ext_factor, attn_factor, corr);
        for (int h = 0; h < n_heads; h++)
            rope_rotate(q + (size_t)h * head_dim, cs, i0, n, head_dim, layout);
        for (int h = 0; h < n_kv_heads; h++)
            rope_rotate(k + (size_t)h * head_dim, cs, i0, n, head_dim, layout);
    }
}

int rope_layout_for_arch(const char *arch) {
    /* llama.cpp src/llama-model.cpp, llama_model_rope_type(): NEOX group. */
    static const char *const neox[] = {
        "bitnet", "bitnet-b1.58", "qwen", "qwen2", "qwen2moe", "qwen3", "qwen3moe",
        "stablelm", "phi2", "phi3", "phimoe", "gemma", "gemma2", "gemma3", "gemma3n", "gemma4",
        "starcoder2", "gptneox", "falcon", "olmo2", "olmoe", "openelm", "codeshell",
        "orion", "nemotron", "exaone", "exaone4", "minicpm3", "dbrx", "grok",
        "plamo", "plamo2", "dots1", "hunyuan-moe", "hunyuan-dense", "smallthinker",
        "seed_oss", "lfm2", "minimax-m2", NULL
    };
    if (!arch) return ROPE_LAYOUT_NORM;
    for (int i = 0; neox[i]; i++)
        if (strcmp(arch, neox[i]) == 0) return ROPE_LAYOUT_NEOX;
    return ROPE_LAYOUT_NORM;
}

const char *rope_layout_name(int layout) { return layout == ROPE_LAYOUT_NEOX ? "neox" : "norm"; }

int rope_layout_parse(const char *s) {
    if (!s) return -1;
    if (strcmp(s, "norm") == 0) return ROPE_LAYOUT_NORM;
    if (strcmp(s, "neox") == 0) return ROPE_LAYOUT_NEOX;
    return -1;
}

void apply_rope(float *q, float *k, const float *freq,
                int head_dim, int pos, int n_heads, int n_kv_heads,
                float freq_scale, float ext_factor, float attn_factor,
                const float corr[2]) {
    apply_rope_ex(q, k, freq, head_dim, pos, n_heads, n_kv_heads,
                  freq_scale, ext_factor, attn_factor, corr, ROPE_LAYOUT_NORM);
}
