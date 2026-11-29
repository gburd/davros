/*
 * gemm_tiled_task.inc: the row-block loop of the tiled GEMM and its F16 row
 * conversion, shared by gemm_tiled_avx2.c, gemm_tiled_avx512.c and
 * gemm_tiled_neon.c. Each includes this file once, after it defines
 *   static inline void gt_tile(float *out, size_t ld, const float *const w[GT_TM],
 *                              const float *const x[GT_TN], int rm, int rn, int n);
 * (out[t * ld + i] = dot(w[i], x[t]) for i < rm, t < rn, in tn_vec_dot's
 * order for that ISA) and GT_TASK, the exported name of the pool task.
 */

/* count F16 weights as F32 into dst (exact, as every conversion here). */
static void gt_f16_rows(float *dst, const tn_u16 *src, size_t count) {
    size_t j = 0;
#if TN_HAS_AVX2
    for (; j + 8 <= count; j += 8)
        _mm256_storeu_ps(dst + j, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + j))));
#else
    for (; j + 4 <= count; j += 4)
        vst1q_f32(dst + j, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src + j))));
#endif
    for (; j < count; j++) dst[j] = tn_f16_to_f32(src[j]);
}

/* count BF16 weights as F32 into dst (exact: the high half of the F32). */
static void gt_bf16_rows(float *dst, const tn_u16 *src, size_t count) {
    for (size_t j = 0; j < count; j++) {
        const uint32_t u = (uint32_t)src[j] << 16;
        memcpy(dst + j, &u, sizeof(u));
    }
}

/* Pool task over row blocks [start, end) of a->rb rows each. */
void GT_TASK(void *arg, int thread_id, int start, int end) {
    const GemmArgs *a = (const GemmArgs *)arg;
    const int n = a->n;
    for (int blk = start; blk < end; blk++) {
        const int r0 = blk * a->rb;
        const int r1 = r0 + a->rb < a->d ? r0 + a->rb : a->d;
        const float *rows;
        if (a->w32) {
            rows = a->w32 + (size_t)r0 * n;
        } else {
            float *buf = a->scratch + (size_t)thread_id * a->rb * n;
            if (a->bf16) gt_bf16_rows(buf, a->w16 + (size_t)r0 * n, (size_t)(r1 - r0) * n);
            else gt_f16_rows(buf, a->w16 + (size_t)r0 * n, (size_t)(r1 - r0) * n);
            rows = buf;
        }
        for (int t0 = 0; t0 < a->n_tokens; t0 += a->tb) {
            const int t1 = t0 + a->tb < a->n_tokens ? t0 + a->tb : a->n_tokens;
            for (int i = r0; i < r1; i += GT_TM) {
                const int rm = r1 - i < GT_TM ? r1 - i : GT_TM;
                const float *wp[GT_TM];
                for (int q = 0; q < GT_TM; q++) wp[q] = rows + (size_t)(i - r0 + (q < rm ? q : 0)) * n;
                for (int t = t0; t < t1; t += GT_TN) {
                    const int rn = t1 - t < GT_TN ? t1 - t : GT_TN;
                    const float *xp[GT_TN];
                    for (int q = 0; q < GT_TN; q++) xp[q] = a->x + (size_t)(t + (q < rn ? q : 0)) * n;
                    gt_tile(a->out + (size_t)t * a->d + i, (size_t)a->d, wp, xp, rm, rn, n);
                }
            }
        }
    }
}
