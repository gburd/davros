/**
 * gguf_quant.h — Phase 34.2b
 *
 * Dequantization for GGUF k-quant and legacy quant formats.
 * Each function expands `n_elems` quantised values from `data` into float32 `out`.
 *
 * Supported formats:
 *   Q8_0  — 8-bit signed int, block size 32, one FP16 scale per block.
 *   Q4_K  — 4-bit k-quant, super-block 256, 8 sub-blocks each with 6-bit scale + min.
 *   Q4_0  — legacy 4-bit, block size 32, one FP16 scale per block (no min offset).
 *
 * For standard float models (DeepSeek, Llama, etc.) the architecture doc mandates
 * proper PTQ (Q4_K / Q8_0) rather than ternary packing.
 * See CPU_LLM_TERNARY_ENGINE.md §"Category 3: Standard Models".
 */
#pragma once
#include <stddef.h>
#include <stdint.h>

void gguf_dequant_q8_0(float *out, const void *data, size_t n_elems);
void gguf_dequant_q4_k(float *out, const void *data, size_t n_elems);
void gguf_dequant_q4_0(float *out, const void *data, size_t n_elems);
void gguf_dequant_q5_0(float *out, const void *data, size_t n_elems);
void gguf_dequant_q5_1(float *out, const void *data, size_t n_elems);
void gguf_dequant_q5_k(float *out, const void *data, size_t n_elems);
void gguf_dequant_q6_k(float *out, const void *data, size_t n_elems);
void gguf_dequant_q2_k(float *out, const void *data, size_t n_elems);
void gguf_dequant_q3_k(float *out, const void *data, size_t n_elems);
void gguf_dequant_iq4_nl(float *out, const void *data, size_t n_elems);
void gguf_dequant_q2_0(float *out, const void *data, size_t n_elems);
/* Mainline ggml Q2_0 (64-element blocks); gguf_dequant_q2_0 is PrismML's 128. */
void gguf_dequant_q2_0_g64(float *out, const void *data, size_t n_elems);
void gguf_dequant_q4_1(float *out, const void *data, size_t n_elems);
void gguf_dequant_q8_1(float *out, const void *data, size_t n_elems);
void gguf_dequant_q8_k(float *out, const void *data, size_t n_elems);
void gguf_dequant_iq4_xs(float *out, const void *data, size_t n_elems);
void gguf_dequant_iq2_xxs(float *out, const void *data, size_t n_elems);
/* IQ2_XXS codebook (llama.cpp iq2xxs_grid): 8 unsigned magnitudes per entry. */
extern const uint64_t tn_iq2xxs_grid[256];
/* IQ1_S / IQ1_M codebook (llama.cpp iq1s_grid): 8 signed bytes (-1, 0, 1)
 * per entry. */
extern const uint64_t tn_iq1s_grid[2048];
/* IQ2_XS, IQ2_S (8 unsigned magnitudes an entry) and IQ3_XXS, IQ3_S (4) codebooks
 * (llama.cpp iq2xs_grid, iq2s_grid, iq3xxs_grid, iq3s_grid). */
extern const uint64_t tn_iq2xs_grid[512];
extern const uint64_t tn_iq2s_grid[1024];
extern const uint32_t tn_iq3xxs_grid[256];
extern const uint32_t tn_iq3s_grid[512];
/* TQ1_0 (ternary, 54 bytes a 256-weight block): digit n (0..4) of base-3
 * byte q as -1, 0 or 1, llama.cpp's ((uint8_t)(q * 3^n) * 3 >> 8) - 1. */
int tn_tq1_0_digit(uint8_t q, int n);
void gguf_dequant_tq1_0(float *out, const void *data, size_t n_elems);
void gguf_dequant_iq2_xs(float *out, const void *data, size_t n_elems);
void gguf_dequant_iq2_s(float *out, const void *data, size_t n_elems);
void gguf_dequant_iq3_xxs(float *out, const void *data, size_t n_elems);
void gguf_dequant_iq3_s(float *out, const void *data, size_t n_elems);
void gguf_dequant_iq1_s(float *out, const void *data, size_t n_elems);
void gguf_dequant_iq1_m(float *out, const void *data, size_t n_elems);
void gguf_dequant_bf16(float *out, const void *data, size_t n_elems);
/* NVFP4 (GGML type 40): 64 weights / 36 bytes, see math/matmul_nvfp4.h. */
void gguf_dequant_nvfp4(float *out, const void *data, size_t n_elems);

/* Dequantize n_elems of GGUF type `type` (a GGUFType) to F32. Returns 0, or -1
 * for a type with no decoder here (Q2_0 needs its layout: use the
 * gguf_dequant_q2_0* functions; I2_S is repacked, not dequantized). */
int gguf_dequant(float *out, const void *data, int type, size_t n_elems);
