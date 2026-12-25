/*
 * math/kernel_dispatch.c: the public names of the portable build's kernel
 * copies (math/kernel_copies.h).  Only `make dist` (and cmake -DDAVROS_DIST)
 * define TN_KERNEL_DISPATCH; other builds have one copy of each kernel and
 * get tn_kernel_copy_level() alone from here.
 *
 * Each wrapper calls the copy for the CPU: on x86-64 AVX-512 (F, BW, VL, DQ
 * with AVX2, FMA and F16C), else AVX2 (with FMA and F16C), else the
 * baseline; on AArch64 dotprod (the HWCAP bit, as cpu_features.c reads it),
 * else the baseline.  The
 * choice is made once, by a constructor, and never changes, so a kernel's
 * results do not change during a run; the branch on it costs one predicted
 * compare per call, and every wrapped function does a row or more of work.
 * The copy follows the CPU, as a -march=native build's direct-call kernels
 * do: --simd and TN_FORCE_BACKEND select only simd_dispatch's ops.
 * TN_CPU_DISABLE does count (it changes what the CPU looks like), so a test
 * can run the baseline copy on any host.
 */
#include "math/kernel_copies.h"

const char *tn_kernel_copy_name(void) {
#if defined(__aarch64__)
    static const char *const names[] = { "native", "baseline", "dotprod" };
#else
    static const char *const names[] = { "native", "baseline", "AVX2", "AVX-512" };
#endif
    return names[tn_kernel_copy_level()];
}

#if !defined(TN_KERNEL_DISPATCH)

int tn_kernel_copy_level(void) { return 0; }

#else /* TN_KERNEL_DISPATCH */

#include "core/isa_check.h"
#include "math/batched_matmul.h"
#include "math/cpu_features.h"
#include "math/matmul_f16.h"
#include "math/matmul_iq2xxs.h"
#include "math/matmul_iq23.h"
#include "math/matmul_kq.h"
#include "math/matmul_nvfp4.h"
#include "math/matmul_q2_0.h"
#include "math/matmul_q2k.h"
#include "math/matmul_q4k.h"
#include "math/matmul_q4k_x8.h"
#include "math/matmul_q5_0.h"
#include "math/matmul_q5_1.h"
#include "math/matmul_q6k.h"
#include "math/matmul_q8_0.h"
#include "math/matmul_trellis.h"
#include "math/parallel_matmul.h"
#include "math/q8_0_act.h"
#include "math/quantize_i8.h"
#include "quant/rht.h"
#include "transformer/mxfp4_dot.h"
#include "quant/trellis.h"
#include "sampling/sampling.h"

/* Until the constructor runs, the baseline copy, which runs anywhere. */
static int g_kcopy = TN_KCOPY_BASE;

int tn_kernel_copy_level(void) { return g_kcopy; }

/* After isa_check's constructor (101), before main. */
#if defined(__ELF__)
__attribute__((constructor(102)))
#else
__attribute__((constructor))
#endif
#if defined(__aarch64__)
static void kernel_copy_pick(void) {
    g_kcopy = tn_cpu_features_detect()->arm_dotprod ? TN_KCOPY_DOTPROD : TN_KCOPY_BASE;
}

/* Declares name's two copies, with name's own type. */
#define KCOPY_DECL(name) extern __typeof__(name) name##__base, name##__dotprod
#define KCOPY_PICK(name) (g_kcopy == TN_KCOPY_DOTPROD ? name##__dotprod : name##__base)
#else
static void kernel_copy_pick(void) {
    const uint32_t isa = tn_isa_cpu();
    const uint32_t avx2 = TN_ISA_AVX2 | TN_ISA_FMA | TN_ISA_F16C;
    const uint32_t avx512 = avx2 | TN_ISA_AVX512F | TN_ISA_AVX512BW | TN_ISA_AVX512VL |
                            TN_ISA_AVX512DQ;
    if ((isa & avx512) == avx512) g_kcopy = TN_KCOPY_AVX512;
    else if ((isa & avx2) == avx2) g_kcopy = TN_KCOPY_AVX2;
    else g_kcopy = TN_KCOPY_BASE;
}

/* Declares name's three copies, with name's own type. */
#define KCOPY_DECL(name) \
    extern __typeof__(name) name##__base, name##__avx2, name##__avx512
#define KCOPY_PICK(name)                                          \
    (g_kcopy == TN_KCOPY_AVX512 ? name##__avx512                  \
     : g_kcopy == TN_KCOPY_AVX2 ? name##__avx2 : name##__base)
#endif

/* ── batched_matmul, batched_matmul_f16 ── */
KCOPY_DECL(tn_ternary_matmul_packed_batch);
void tn_ternary_matmul_packed_batch(float *out, const float *x, const tn_u8 *packed_w, int n, int d,
                                    float scale, int n_tokens, ThreadPool *tp) {
    KCOPY_PICK(tn_ternary_matmul_packed_batch)(out, x, packed_w, n, d, scale, n_tokens, tp);
}

KCOPY_DECL(tn_matmul_f32_batch);
void tn_matmul_f32_batch(float *out, const float *x, const float *w, int n, int d, int n_tokens,
                         ThreadPool *tp) {
    KCOPY_PICK(tn_matmul_f32_batch)(out, x, w, n, d, n_tokens, tp);
}

KCOPY_DECL(tn_matmul_f16_batch);
void tn_matmul_f16_batch(float *out, const float *x, const tn_u16 *w, int n, int d, int n_tokens,
                         ThreadPool *tp) {
    KCOPY_PICK(tn_matmul_f16_batch)(out, x, w, n, d, n_tokens, tp);
}

KCOPY_DECL(tn_matmul_bf16w_batch);
void tn_matmul_bf16w_batch(float *out, const float *x, const tn_u16 *w, int n, int d,
                           int n_tokens, ThreadPool *tp) {
    KCOPY_PICK(tn_matmul_bf16w_batch)(out, x, w, n, d, n_tokens, tp);
}

/* ── matmul_f16 ── */
KCOPY_DECL(parallel_matmul_f16);
void parallel_matmul_f16(float *out, const float *x, const tn_u16 *w, int n, int d,
                         ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_f16)(out, x, w, n, d, tp);
}
KCOPY_DECL(tn_f16_row_dot);
TnF16RowDot tn_f16_row_dot(void) { return KCOPY_PICK(tn_f16_row_dot)(); }

/* ── matmul_iq2xxs ── */
KCOPY_DECL(tn_dot_iq2xxs_q8k);
float tn_dot_iq2xxs_q8k(const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    return KCOPY_PICK(tn_dot_iq2xxs_q8k)(row, a, nb);
}

KCOPY_DECL(tn_dot_iq1s_q8k);
float tn_dot_iq1s_q8k(const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    return KCOPY_PICK(tn_dot_iq1s_q8k)(row, a, nb);
}

KCOPY_DECL(tn_dot_tq1_0_q8k);
float tn_dot_tq1_0_q8k(const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    return KCOPY_PICK(tn_dot_tq1_0_q8k)(row, a, nb);
}

KCOPY_DECL(tn_dot_iq2xxs_q8k_multi);
void tn_dot_iq2xxs_q8k_multi(const uint8_t *row, const TnQ8KActBlock *const *acts, int n_acts,
                             int n_blocks, float *out) {
    KCOPY_PICK(tn_dot_iq2xxs_q8k_multi)(row, acts, n_acts, n_blocks, out);
}

/* ── matmul_iq23 ── */
KCOPY_DECL(tn_dot_iq2xs_q8k);
float tn_dot_iq2xs_q8k(const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    return KCOPY_PICK(tn_dot_iq2xs_q8k)(row, a, nb);
}

KCOPY_DECL(tn_dot_iq2s_q8k);
float tn_dot_iq2s_q8k(const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    return KCOPY_PICK(tn_dot_iq2s_q8k)(row, a, nb);
}

KCOPY_DECL(tn_dot_iq3xxs_q8k);
float tn_dot_iq3xxs_q8k(const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    return KCOPY_PICK(tn_dot_iq3xxs_q8k)(row, a, nb);
}

KCOPY_DECL(tn_dot_iq3s_q8k);
float tn_dot_iq3s_q8k(const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    return KCOPY_PICK(tn_dot_iq3s_q8k)(row, a, nb);
}

KCOPY_DECL(tn_dot_iq1m_q8k);
float tn_dot_iq1m_q8k(const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    return KCOPY_PICK(tn_dot_iq1m_q8k)(row, a, nb);
}

KCOPY_DECL(tn_iq23_unit_scratch_bytes);
size_t tn_iq23_unit_scratch_bytes(int nb) {
    return KCOPY_PICK(tn_iq23_unit_scratch_bytes)(nb);
}

KCOPY_DECL(tn_iq23_unit);
void tn_iq23_unit(int type, const uint8_t *w, size_t row_bytes, int nr, const TnQ8KActBlock *acts,
                  int nb, int nt, float *out, size_t out_stride, void *scratch) {
    KCOPY_PICK(tn_iq23_unit)(type, w, row_bytes, nr, acts, nb, nt, out, out_stride, scratch);
}

KCOPY_DECL(tn_dot_iq23_q8k);
float tn_dot_iq23_q8k(int type, const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    return KCOPY_PICK(tn_dot_iq23_q8k)(type, row, a, nb);
}

KCOPY_DECL(tn_dot_iq23_q8k_scalar);
float tn_dot_iq23_q8k_scalar(int type, const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    return KCOPY_PICK(tn_dot_iq23_q8k_scalar)(type, row, a, nb);
}

KCOPY_DECL(tn_dot_iq2xxs_q8k_scalar);
float tn_dot_iq2xxs_q8k_scalar(const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    return KCOPY_PICK(tn_dot_iq2xxs_q8k_scalar)(row, a, nb);
}

/* ── matmul_kq ── */
KCOPY_DECL(parallel_matmul_kq_tokens);
int parallel_matmul_kq_tokens(float *out, const float *x, const uint8_t *w, int gguf_type, int n,
                              int d, int n_tokens, ThreadPool *tp) {
    return KCOPY_PICK(parallel_matmul_kq_tokens)(out, x, w, gguf_type, n, d, n_tokens, tp);
}

KCOPY_DECL(tn_dot_q2k_row_q8k);
float tn_dot_q2k_row_q8k(const uint8_t *row, const TnQ8KActBlock *acts, int n_blocks) {
    return KCOPY_PICK(tn_dot_q2k_row_q8k)(row, acts, n_blocks);
}

KCOPY_DECL(tn_dot_q3k_row_q8k);
float tn_dot_q3k_row_q8k(const uint8_t *row, const TnQ8KActBlock *acts, int n_blocks) {
    return KCOPY_PICK(tn_dot_q3k_row_q8k)(row, acts, n_blocks);
}

KCOPY_DECL(tn_dot_q5k_row_q8k);
float tn_dot_q5k_row_q8k(const uint8_t *row, const TnQ8KActBlock *acts, int n_blocks) {
    return KCOPY_PICK(tn_dot_q5k_row_q8k)(row, acts, n_blocks);
}

KCOPY_DECL(tn_dot_iq4xs_row_q8k);
float tn_dot_iq4xs_row_q8k(const uint8_t *row, const TnQ8KActBlock *acts, int n_blocks) {
    return KCOPY_PICK(tn_dot_iq4xs_row_q8k)(row, acts, n_blocks);
}

/* ── matmul_nvfp4 ── */
KCOPY_DECL(parallel_matmul_nvfp4);
int parallel_matmul_nvfp4(float *out, const float *x, const uint8_t *w, float scale, int n, int d,
                          int n_tokens, ThreadPool *tp) {
    return KCOPY_PICK(parallel_matmul_nvfp4)(out, x, w, scale, n, d, n_tokens, tp);
}

KCOPY_DECL(tn_dot_nvfp4_q8_0);
float tn_dot_nvfp4_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int nb) {
    return KCOPY_PICK(tn_dot_nvfp4_q8_0)(row, a, nb);
}

KCOPY_DECL(tn_dot_nvfp4_q8_0_scalar);
float tn_dot_nvfp4_q8_0_scalar(const uint8_t *row, const TnQ8_0ActBlock *a, int nb) {
    return KCOPY_PICK(tn_dot_nvfp4_q8_0_scalar)(row, a, nb);
}

/* ── mxfp4_dot ── */
KCOPY_DECL(tn_e8m0_half_to_f32);
float tn_e8m0_half_to_f32(uint8_t e) {
    return KCOPY_PICK(tn_e8m0_half_to_f32)(e);
}

KCOPY_DECL(tn_dequant_mxfp4);
void tn_dequant_mxfp4(float *out, const void *data, size_t n_elems) {
    KCOPY_PICK(tn_dequant_mxfp4)(out, data, n_elems);
}

KCOPY_DECL(tn_dot_mxfp4_q8_0);
float tn_dot_mxfp4_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int n_blocks, int vnni) {
    return KCOPY_PICK(tn_dot_mxfp4_q8_0)(row, a, n_blocks, vnni);
}

KCOPY_DECL(tn_dot_mxfp4_q8_0_multi);
void tn_dot_mxfp4_q8_0_multi(const uint8_t *row, const TnQ8_0ActBlock *const *acts, int n_acts,
                             int n_blocks, int vnni, float *out) {
    KCOPY_PICK(tn_dot_mxfp4_q8_0_multi)(row, acts, n_acts, n_blocks, vnni, out);
}

/* ── matmul_q2_0 ── */
KCOPY_DECL(matmul_q2_0_uses_vnni);
int matmul_q2_0_uses_vnni(void) {
    return KCOPY_PICK(matmul_q2_0_uses_vnni)();
}

KCOPY_DECL(parallel_matmul_q2_0);
void parallel_matmul_q2_0(float *out, const float *x, const uint8_t *w_q2_0, int n, int d,
                          ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_q2_0)(out, x, w_q2_0, n, d, tp);
}

KCOPY_DECL(parallel_matmul_q2_0_batch);
void parallel_matmul_q2_0_batch(float **outs, float **xs, const uint8_t * const *ws, int n, int d,
                                int k, ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_q2_0_batch)(outs, xs, ws, n, d, k, tp);
}

/* ── matmul_q2k ── */
KCOPY_DECL(parallel_matvec_q2k);
void parallel_matvec_q2k(float *out, const float *inp, const uint8_t *w, int in_dim, int out_dim,
                         ThreadPool *tp) {
    KCOPY_PICK(parallel_matvec_q2k)(out, inp, w, in_dim, out_dim, tp);
}

/* ── matmul_q4k ── */
KCOPY_DECL(parallel_matmul_q4k);
void parallel_matmul_q4k(float *out, const float *x, const uint8_t *w_q4k, int n, int d,
                         ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_q4k)(out, x, w_q4k, n, d, tp);
}

KCOPY_DECL(parallel_matmul_q4k_batch);
void parallel_matmul_q4k_batch(float * const *outs, const float *x, const uint8_t * const *ws,
                               int n, int d, int k, ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_q4k_batch)(outs, x, ws, n, d, k, tp);
}

KCOPY_DECL(parallel_matmul_q4k_batch_preq);
void parallel_matmul_q4k_batch_preq(float * const *outs, const TnQ8KActBlock *acts,
                                    const uint8_t * const *ws, int n, int d, int k,
                                    ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_q4k_batch_preq)(outs, acts, ws, n, d, k, tp);
}

KCOPY_DECL(parallel_matmul_q4k_preq);
void parallel_matmul_q4k_preq(float *out, const TnQ8KActBlock *acts, const uint8_t *w_q4k, int n,
                              int d, ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_q4k_preq)(out, acts, w_q4k, n, d, tp);
}

KCOPY_DECL(parallel_matmul_q4k_tokens);
void parallel_matmul_q4k_tokens(float *out, const float *x, const uint8_t *w_q4k, int n, int d,
                                int n_tokens, ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_q4k_tokens)(out, x, w_q4k, n, d, n_tokens, tp);
}

KCOPY_DECL(tn_dot_q4k_row_q8k);
float tn_dot_q4k_row_q8k(const uint8_t *row_q4k, const TnQ8KActBlock *acts, int n_blocks,
                         int vnni) {
    return KCOPY_PICK(tn_dot_q4k_row_q8k)(row_q4k, acts, n_blocks, vnni);
}

KCOPY_DECL(tn_dot_q4k_row_q8k_multi);
void tn_dot_q4k_row_q8k_multi(const uint8_t *row_q4k, const TnQ8KActBlock *const *acts, int n_acts,
                              int n_blocks, int vnni, float *out) {
    KCOPY_PICK(tn_dot_q4k_row_q8k_multi)(row_q4k, acts, n_acts, n_blocks, vnni, out);
}

KCOPY_DECL(tn_q4k_vnni_ok);
int tn_q4k_vnni_ok(void) {
    return KCOPY_PICK(tn_q4k_vnni_ok)();
}

KCOPY_DECL(tn_quantize_q8k);
void tn_quantize_q8k(TnQ8KActBlock *out, const float *x, int n_blocks) {
    KCOPY_PICK(tn_quantize_q8k)(out, x, n_blocks);
}

/* ── matmul_q4k_x8 ── */
KCOPY_DECL(parallel_matmul_q4k_x8_preq);
void parallel_matmul_q4k_x8_preq(float *out, const TnQ8KActBlock *acts,
                                 const TnQ4KX8Block *repacked, int n_blocks, int d,
                                 ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_q4k_x8_preq)(out, acts, repacked, n_blocks, d, tp);
}

KCOPY_DECL(parallel_matmul_q4k_x8_tokens_preq);
void parallel_matmul_q4k_x8_tokens_preq(float *out, const TnQ8KActBlock *acts,
                                        const TnQ4KX8Block *repacked, int n_blocks, int d,
                                        int n_tokens, ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_q4k_x8_tokens_preq)(out, acts, repacked, n_blocks, d, n_tokens, tp);
}

KCOPY_DECL(tn_q4k_repack_x8);
void tn_q4k_repack_x8(TnQ4KX8Block *out, const uint8_t *rows[8], int n_blocks) {
    KCOPY_PICK(tn_q4k_repack_x8)(out, rows, n_blocks);
}

KCOPY_DECL(tn_q4k_x8_has_simd);
int tn_q4k_x8_has_simd(void) {
    return KCOPY_PICK(tn_q4k_x8_has_simd)();
}

KCOPY_DECL(tn_q4k_x8_vnni_ok);
int tn_q4k_x8_vnni_ok(void) {
    return KCOPY_PICK(tn_q4k_x8_vnni_ok)();
}

KCOPY_DECL(tn_q4k_x8_unit_amx);
int tn_q4k_x8_unit_amx(void) {
    return KCOPY_PICK(tn_q4k_x8_unit_amx)();
}

KCOPY_DECL(tn_q4k_x8_unit_scratch_bytes);
size_t tn_q4k_x8_unit_scratch_bytes(int nb) {
    return KCOPY_PICK(tn_q4k_x8_unit_scratch_bytes)(nb);
}

KCOPY_DECL(tn_q4k_x8_unit);
void tn_q4k_x8_unit(const TnQ4KX8Block *g0, int n_rows, int nb, const TnQ8KActBlock *acts,
                    int n_tokens, float *out, size_t out_stride, void *scratch) {
    KCOPY_PICK(tn_q4k_x8_unit)(g0, n_rows, nb, acts, n_tokens, out, out_stride, scratch);
}

/* ── matmul_q5_0 ── */
KCOPY_DECL(parallel_matmul_q5_0);
void parallel_matmul_q5_0(float *out, const float *x, const uint8_t *w_q5_0, int n, int d,
                          ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_q5_0)(out, x, w_q5_0, n, d, tp);
}

KCOPY_DECL(parallel_matmul_q5_0_batch);
void parallel_matmul_q5_0_batch(float **outs, float **xs, const uint8_t * const *ws, int n, int d,
                                int k, ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_q5_0_batch)(outs, xs, ws, n, d, k, tp);
}

/* ── matmul_q5_1 ── */
KCOPY_DECL(parallel_matmul_q5_1);
void parallel_matmul_q5_1(float *out, const float *x, const uint8_t *w_q5_1, int n, int d,
                          ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_q5_1)(out, x, w_q5_1, n, d, tp);
}

KCOPY_DECL(parallel_matmul_q5_1_batch);
void parallel_matmul_q5_1_batch(float **outs, float **xs, const uint8_t * const *ws, int n, int d,
                                int k, ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_q5_1_batch)(outs, xs, ws, n, d, k, tp);
}

/* ── matmul_q6k ── */
KCOPY_DECL(parallel_matmul_q6k);
void parallel_matmul_q6k(float *out, const float *x, const uint8_t *w_q6k, int n, int d,
                         ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_q6k)(out, x, w_q6k, n, d, tp);
}

KCOPY_DECL(parallel_matmul_q6k_tokens);
void parallel_matmul_q6k_tokens(float *out, const float *x, const uint8_t *w_q6k, int n, int d,
                                int n_tokens, ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_q6k_tokens)(out, x, w_q6k, n, d, n_tokens, tp);
}

KCOPY_DECL(tn_dot_q6k_row_q8k);
float tn_dot_q6k_row_q8k(const uint8_t *row, const TnQ8KActBlock *acts, int n_blocks) {
    return KCOPY_PICK(tn_dot_q6k_row_q8k)(row, acts, n_blocks);
}

KCOPY_DECL(tn_dot_q6k_row_q8k_multi);
void tn_dot_q6k_row_q8k_multi(const uint8_t *row, const TnQ8KActBlock *const *acts, int n_acts,
                              int n_blocks, float *out) {
    KCOPY_PICK(tn_dot_q6k_row_q8k_multi)(row, acts, n_acts, n_blocks, out);
}

KCOPY_DECL(tn_dot_q6k_row_q8k_scalar);
float tn_dot_q6k_row_q8k_scalar(const uint8_t *row, const TnQ8KActBlock *acts, int n_blocks) {
    return KCOPY_PICK(tn_dot_q6k_row_q8k_scalar)(row, acts, n_blocks);
}

/* ── matmul_q8_0 ── */
KCOPY_DECL(parallel_matmul_q8_0);
void parallel_matmul_q8_0(float *out, const float *x, const uint8_t *w_q8_0, int n, int d,
                          ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_q8_0)(out, x, w_q8_0, n, d, tp);
}

KCOPY_DECL(parallel_matmul_q8_0_batch);
void parallel_matmul_q8_0_batch(float **outs, float **xs, const uint8_t * const *ws, int n, int d,
                                int k, ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_q8_0_batch)(outs, xs, ws, n, d, k, tp);
}

/* ── matmul_trellis ── */
KCOPY_DECL(tr_matmul);
int tr_matmul(float *out, const float *x, const TrMatrix *m, int n_tokens, ThreadPool *tp) {
    return KCOPY_PICK(tr_matmul)(out, x, m, n_tokens, tp);
}

KCOPY_DECL(tr_matmul_scalar);
int tr_matmul_scalar(float *out, const float *x, const TrMatrix *m, int n_tokens, ThreadPool *tp) {
    return KCOPY_PICK(tr_matmul_scalar)(out, x, m, n_tokens, tp);
}

/* ── parallel_matmul ── */
KCOPY_DECL(parallel_matmul_bf16);
void parallel_matmul_bf16(float *out, const float *x, const tn_u16 *w, int n, int d,
                          ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_bf16)(out, x, w, n, d, tp);
}

KCOPY_DECL(parallel_matmul_bf16_tokens);
void parallel_matmul_bf16_tokens(float *out, const float *x, const tn_u16 *w, int n, int d,
                                 int n_tokens, ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_bf16_tokens)(out, x, w, n, d, n_tokens, tp);
}

KCOPY_DECL(parallel_matmul_float32);
void parallel_matmul_float32(float *out, const float *x, const float *w, int n, int d,
                             ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_float32)(out, x, w, n, d, tp);
}

KCOPY_DECL(parallel_matmul_i4);
void parallel_matmul_i4(float *out, const float *x, const tn_u8 *w, const float *scales, int n,
                        int d, ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_i4)(out, x, w, scales, n, d, tp);
}

KCOPY_DECL(parallel_matmul_i8);
void parallel_matmul_i8(float *out, const float *x, const tn_u8 *w, const float *scales, int n,
                        int d, ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_i8)(out, x, w, scales, n, d, tp);
}

KCOPY_DECL(parallel_matmul_i4_tokens);
void parallel_matmul_i4_tokens(float *out, const float *x, const tn_u8 *w, const float *scales,
                               int n, int d, int n_tokens, ThreadPool *tp) {
    KCOPY_PICK(parallel_matmul_i4_tokens)(out, x, w, scales, n, d, n_tokens, tp);
}

KCOPY_DECL(parallel_matmul_i8_tokens);
int parallel_matmul_i8_tokens(float *out, const float *x, const tn_u8 *w, const float *scales,
                              int n, int d, int n_tokens, ThreadPool *tp) {
    return KCOPY_PICK(parallel_matmul_i8_tokens)(out, x, w, scales, n, d, n_tokens, tp);
}

KCOPY_DECL(parallel_ternary_matmul);
void parallel_ternary_matmul(float *out, const float *x, const tn_i8 *w, int n, int d, float scale,
                             ThreadPool *tp) {
    KCOPY_PICK(parallel_ternary_matmul)(out, x, w, n, d, scale, tp);
}

KCOPY_DECL(parallel_ternary_matmul_packed);
void parallel_ternary_matmul_packed(float *out, const float *x, const tn_u8 *w, int n, int d,
                                    float scale, ThreadPool *tp) {
    KCOPY_PICK(parallel_ternary_matmul_packed)(out, x, w, n, d, scale, tp);
}

KCOPY_DECL(parallel_ternary_matmul_packed_preq);
void parallel_ternary_matmul_packed_preq(float *out, const float *x, const tn_u8 *w, int n, int d,
                                         float scale, const TnPreqActivation *preq,
                                         ThreadPool *tp) {
    KCOPY_PICK(parallel_ternary_matmul_packed_preq)(out, x, w, n, d, scale, preq, tp);
}

KCOPY_DECL(tn_preq_prepare);
int tn_preq_prepare(TnPreqActivation *preq, int8_t *buf, const float *x, int n) {
    return KCOPY_PICK(tn_preq_prepare)(preq, buf, x, n);
}

/* ── q8_0_act ── */
KCOPY_DECL(parallel_matmul_q8a);
int parallel_matmul_q8a(float *out, const float *x, const uint8_t *w, int gguf_type, int n, int d,
                        ThreadPool *tp) {
    return KCOPY_PICK(parallel_matmul_q8a)(out, x, w, gguf_type, n, d, tp);
}

KCOPY_DECL(parallel_matmul_q8a_multi);
int parallel_matmul_q8a_multi(float *const *outs, const float *x, const uint8_t *const *ws,
                              const int *ds, int m, int n, ThreadPool *tp) {
    return KCOPY_PICK(parallel_matmul_q8a_multi)(outs, x, ws, ds, m, n, tp);
}

KCOPY_DECL(parallel_matmul_q8a_tokens);
int parallel_matmul_q8a_tokens(float *out, const float *x, const uint8_t *w, int gguf_type, int n,
                               int d, int n_tokens, ThreadPool *tp) {
    return KCOPY_PICK(parallel_matmul_q8a_tokens)(out, x, w, gguf_type, n, d, n_tokens, tp);
}

KCOPY_DECL(tn_dot_q4_0_q8_0);
float tn_dot_q4_0_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int nb, int vnni) {
    return KCOPY_PICK(tn_dot_q4_0_q8_0)(row, a, nb, vnni);
}

KCOPY_DECL(tn_dot_q4_1_q8_0);
float tn_dot_q4_1_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int nb, int vnni) {
    return KCOPY_PICK(tn_dot_q4_1_q8_0)(row, a, nb, vnni);
}

KCOPY_DECL(tn_dot_iq4nl_q8_0);
float tn_dot_iq4nl_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int nb) {
    return KCOPY_PICK(tn_dot_iq4nl_q8_0)(row, a, nb);
}

KCOPY_DECL(tn_dot_q5_0_q8_0);
float tn_dot_q5_0_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int nb, int vnni) {
    return KCOPY_PICK(tn_dot_q5_0_q8_0)(row, a, nb, vnni);
}

KCOPY_DECL(tn_dot_q5_1_q8_0);
float tn_dot_q5_1_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int nb, int vnni) {
    return KCOPY_PICK(tn_dot_q5_1_q8_0)(row, a, nb, vnni);
}

KCOPY_DECL(tn_dot_q8_0_q8_0);
float tn_dot_q8_0_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int nb, int vnni) {
    return KCOPY_PICK(tn_dot_q8_0_q8_0)(row, a, nb, vnni);
}

KCOPY_DECL(tn_q8_0_act_vnni_ok);
int tn_q8_0_act_vnni_ok(void) {
    return KCOPY_PICK(tn_q8_0_act_vnni_ok)();
}

KCOPY_DECL(tn_q8_0_i8mm_ok);
int tn_q8_0_i8mm_ok(void) {
    return KCOPY_PICK(tn_q8_0_i8mm_ok)();
}

KCOPY_DECL(tn_quantize_q8_0_act);
void tn_quantize_q8_0_act(TnQ8_0ActBlock *out, const float *x, int n_blocks) {
    KCOPY_PICK(tn_quantize_q8_0_act)(out, x, n_blocks);
}

/* ── quantize_i8 ── */
KCOPY_DECL(quantize_row_to_i8);
float quantize_row_to_i8(const float *x, int8_t *q, int n) {
    return KCOPY_PICK(quantize_row_to_i8)(x, q, n);
}

KCOPY_DECL(quantize_row_to_i8_avx2);
float quantize_row_to_i8_avx2(const float *x, int8_t *q, int n) {
    return KCOPY_PICK(quantize_row_to_i8_avx2)(x, q, n);
}

KCOPY_DECL(quantize_row_to_i8_avx512);
float quantize_row_to_i8_avx512(const float *x, int8_t *q, int n) {
    return KCOPY_PICK(quantize_row_to_i8_avx512)(x, q, n);
}

KCOPY_DECL(sum_i8);
int32_t sum_i8(const int8_t *arr, int n) {
    return KCOPY_PICK(sum_i8)(arr, n);
}

KCOPY_DECL(sum_i8_avx512);
int32_t sum_i8_avx512(const int8_t *arr, int n) {
    return KCOPY_PICK(sum_i8_avx512)(arr, n);
}

/* ── rht ── */
KCOPY_DECL(tr_rht);
void tr_rht(const TrRhtPlan *pl, float *x, const uint32_t *sign_bits, float *tmp) {
    KCOPY_PICK(tr_rht)(pl, x, sign_bits, tmp);
}

KCOPY_DECL(tr_rht_plan_free);
void tr_rht_plan_free(TrRhtPlan *pl) {
    KCOPY_PICK(tr_rht_plan_free)(pl);
}

KCOPY_DECL(tr_rht_plan_get);
const TrRhtPlan *tr_rht_plan_get(int n) {
    return KCOPY_PICK(tr_rht_plan_get)(n);
}

KCOPY_DECL(tr_rht_plan_init);
int tr_rht_plan_init(TrRhtPlan *pl, int n) {
    return KCOPY_PICK(tr_rht_plan_init)(pl, n);
}

KCOPY_DECL(tr_rht_scalar);
void tr_rht_scalar(const TrRhtPlan *pl, float *x, const uint32_t *sign_bits, float *tmp) {
    KCOPY_PICK(tr_rht_scalar)(pl, x, sign_bits, tmp);
}

KCOPY_DECL(tr_signs_from_seed);
void tr_signs_from_seed(uint32_t *sign_bits, int n, uint64_t seed) {
    KCOPY_PICK(tr_signs_from_seed)(sign_bits, n, seed);
}

/* ── trellis_enc ── */
KCOPY_DECL(tr_encode);
TernaryError tr_encode(TrEncoded *e, const float *w, int n, int d, int k, uint64_t sign_seed,
                       ThreadPool *tp) {
    return KCOPY_PICK(tr_encode)(e, w, n, d, k, sign_seed, tp);
}

KCOPY_DECL(tr_encoded_free);
void tr_encoded_free(TrEncoded *e) {
    KCOPY_PICK(tr_encoded_free)(e);
}

KCOPY_DECL(tr_viterbi_row);
float tr_viterbi_row(const float *x, int n, int k, const float *table, unsigned start,
                     uint16_t *states, void *scratch) {
    return KCOPY_PICK(tr_viterbi_row)(x, n, k, table, start, states, scratch);
}

KCOPY_DECL(tr_viterbi_row_scalar);
float tr_viterbi_row_scalar(const float *x, int n, int k, const float *table, unsigned start,
                            uint16_t *states, void *scratch) {
    return KCOPY_PICK(tr_viterbi_row_scalar)(x, n, k, table, start, states, scratch);
}

KCOPY_DECL(tr_viterbi_scratch_bytes);
size_t tr_viterbi_scratch_bytes(int n, int k) {
    return KCOPY_PICK(tr_viterbi_scratch_bytes)(n, k);
}

/* ── trellis_ldlq ── */
KCOPY_DECL(tr_encode_ldlq);
TernaryError tr_encode_ldlq(TrEncoded *e, const float *w, int d, int k, const TrLdlqEnv *env,
                            ThreadPool *tp) {
    return KCOPY_PICK(tr_encode_ldlq)(e, w, d, k, env, tp);
}

KCOPY_DECL(tr_ldlq_env_free);
void tr_ldlq_env_free(TrLdlqEnv *env) {
    KCOPY_PICK(tr_ldlq_env_free)(env);
}

KCOPY_DECL(tr_ldlq_env_init);
TernaryError tr_ldlq_env_init(TrLdlqEnv *env, const float *h, int n, uint64_t sign_seed,
                              ThreadPool *tp) {
    return KCOPY_PICK(tr_ldlq_env_init)(env, h, n, sign_seed, tp);
}

/* ── temperature ── */
KCOPY_DECL(apply_temperature);
void apply_temperature(float *logits, int vocab_size, float temperature) {
    KCOPY_PICK(apply_temperature)(logits, vocab_size, temperature);
}

#endif /* TN_KERNEL_DISPATCH */
