#ifndef TN_MATMUL_Q4K_X8_H
#define TN_MATMUL_Q4K_X8_H

/*
 * Q4_K x8-interleaved repack + multi-row GEMV — a direct, byte-exact port of
 * llama.cpp's block_q4_Kx8 / ggml_gemv_q4_K_8x8_q8_K (ggml/src/ggml-cpu/
 * repack.cpp + arch/x86/repack.cpp), added 2026-07-31 after two lighter-touch
 * attempts (a "grouped8" memory-only repack, and a macro-duplicated
 * independent-accumulator kernel with no repack) each failed in isolation —
 * see docs/ai/mistakes.md for the full attempt history.
 *
 * Unlike either prior attempt, this combines BOTH of llama.cpp's techniques
 * at once: weight rows are physically repacked at load time into an
 * interleaved layout where 8 rows' nibbles for the same column live next to
 * each other, and the GEMV kernel uses that layout to compute 8 output rows
 * per SIMD lane (via _mm256_blend_epi32 + one shared broadcast activation
 * value), not just via 8 independent register chains — genuine SIMD-width
 * parallelism across output rows, matching llama.cpp's actual mechanism.
 *
 * Only used when a projection's output dimension is a multiple of 8 (true
 * for all of Qwen3-8B's dense projections); other shapes stay on the
 * existing single-row WEIGHT_TYPE_Q4K path.
 */

#include "core/platform.h"
#include "math/matmul_q4k.h"
#include "threading/thread_pool.h"
#include <stdint.h>

/* One repacked super-block covering 8 rows' worth of 256 columns each.
 * Byte-exact port of llama.cpp's block_q4_Kx8 (ggml-cpu/repack.h):
 *   d[8] + dmin[8] (fp16 scale/min per row) + scales[96] (repacked 6-bit
 *   scale/min pairs) + qs[1024] (interleaved 4-bit quants, 8 rows x 128B).
 * sizeof == 16 + 16 + 96 + 1024 == 1152 bytes (144 bytes/row average,
 * matching Q4_K's per-row-per-superblock size). */
typedef struct {
    uint16_t d[8];
    uint16_t dmin[8];
    uint8_t  scales[96];
    uint8_t  qs[1024];
} TnQ4KX8Block;

/*
 * tn_q4k_repack_x8 — repack 8 weight rows' Q4_K bytes into n_blocks
 * TnQ4KX8Block structures (one per 256-column super-block).
 *
 *   rows:    8 pointers, each to a row's raw Q4_K bytes (n_blocks * 144B)
 *   out:     n_blocks TnQ4KX8Block structures (caller-allocated)
 *   n_blocks: number of 256-column super-blocks per row (row_bytes / 144)
 *
 * Call once per group of 8 rows at model-load time — not per token.
 */
void tn_q4k_repack_x8(TnQ4KX8Block *out, const uint8_t *rows[8], int n_blocks);

/*
 * tn_q4k_x8_has_simd — 1 when this binary's x8 kernels have their SIMD form
 * and the running CPU can execute it, else 0. The loader repacks Q4_K into
 * the x8 layout only then: the portable form is slower than the row kernel.
 * It asks here, not with its own TN_HAS_AVX2, because `make dist` builds
 * this file with -mavx2 but the loader at the x86-64-v2 baseline.
 */
int tn_q4k_x8_has_simd(void);

/*
 * tn_q4k_x8_vnni_ok — 1 when the multi-token GEMM below runs its AVX-VNNI
 * form (vpdpbusd, VEX encoding) on this CPU, else 0. That form gives the
 * AVX2 form's bits. DAVROS_Q4K_AVXVNNI=0 keeps the AVX2 form.
 */
int tn_q4k_x8_vnni_ok(void);

/*
 * parallel_matmul_q4k_x8_preq — GEMV against x8-repacked Q4_K weights.
 *
 *   out:      float[d]              — output vector (d must be a multiple of 8)
 *   acts:     pre-quantized Q8K activation blocks (see matmul_q4k.h)
 *   repacked: d/8 groups of n_blocks TnQ4KX8Block each, contiguous
 *             (group g's blocks start at repacked + g * n_blocks)
 *   n_blocks: number of 256-column super-blocks (n / 256)
 *   d:        output dimension, must be a multiple of 8
 *   tp:       thread pool (NULL = single-threaded)
 */
void parallel_matmul_q4k_x8_preq(float *out, const TnQ8KActBlock *acts,
                                  const TnQ4KX8Block *repacked,
                                  int n_blocks, int d, ThreadPool *tp);

/*
 * Phase 18-B: same as parallel_matmul_q4k_x8_preq for n_tokens activation
 * vectors at once (acts: [n_tokens][n_blocks], out: [n_tokens][d]); each
 * repacked group streams from RAM once. Bit-identical to per-token calls.
 */
void parallel_matmul_q4k_x8_tokens_preq(float *out, const TnQ8KActBlock *acts,
                                        const TnQ4KX8Block *repacked,
                                        int n_blocks, int d, int n_tokens, ThreadPool *tp);

/*
 * tn_q4k_x8_unit: n_rows (16, or 8 for a matrix's last group) x8-repacked
 * rows from g0 (n_rows / 8 groups of nb blocks, contiguous) against
 * n_tokens activation vectors (acts: [n_tokens][nb]); out[t * out_stride + r]
 * gets row r against token t. The kernel is the one
 * parallel_matmul_q4k_x8_tokens_preq picks for n_tokens tokens (AMX tiles,
 * the AVX-512 VNNI unit, or the AVX2/AVX-VNNI GEMM), so every result has the
 * bits of tn_q4k_x8 GEMV per token, at any n_tokens (q4k_amx.h). For a
 * caller that runs units of several matrices in one pool dispatch (the MoE
 * experts). NB: where tn_q4k_x8_unit_amx(), each thread calls it between
 * tn_q8_0_amx_begin() and tn_q8_0_amx_end(); scratch is
 * tn_q4k_x8_unit_scratch_bytes(nb), 64-byte aligned, one per thread.
 */
int tn_q4k_x8_unit_amx(void);
size_t tn_q4k_x8_unit_scratch_bytes(int nb);
void tn_q4k_x8_unit(const TnQ4KX8Block *g0, int n_rows, int nb, const TnQ8KActBlock *acts,
                    int n_tokens, float *out, size_t out_stride, void *scratch);

#endif /* TN_MATMUL_Q4K_X8_H */
