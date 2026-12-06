/*
 * gemm_tiled_task.inc: the row-block loop of the tiled GEMM and its F16 row
 * conversion, shared by gemm_tiled_avx2.c, gemm_tiled_avx512.c and
 * gemm_tiled_neon.c. Each includes this file once, after it defines
 *   static inline void gt_tile(float *out, size_t ld, const GtTile *tl);
 * (one tile pass, gemm_tiled_kernels.h, in tn_vec_dot's order for that
 * ISA) and GT_TASK, the exported name of the pool task; and
 *   static inline void gt_rows1(float out[GT_RM1], const tn_u16 *const w[GT_RM1],
 *                               const float *x, int n, int bf16);
 * (GT_RM1 F16 or BF16 rows against one token, each in tn_vec_dot's order)
 * and GT_GEMV_F16 / GT_GEMV_BF16, the exported names of its two tasks.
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

/* Rows [r0, r1) as F32 over columns [c0, c0 + width), stride width, into
 * dst (F16 and BF16 weights; F32 rows are read in place). */
static void gt_rows(const GemmArgs *a, float *dst, int r0, int r1, int c0, int width) {
    for (int r = r0; r < r1; r++) {
        const tn_u16 *src = a->w16 + (size_t)r * a->n + (size_t)c0;
        float *d = dst + (size_t)(r - r0) * (size_t)width;
        if (a->bf16) gt_bf16_rows(d, src, (size_t)width);
        else gt_f16_rows(d, src, (size_t)width);
    }
}

/* Every tile of rows [r0, r1) x tokens [t0, t1) over columns [j0, j1):
 * rows holds the rows from column wcol on, with stride rs; acc holds the
 * tiles' carried accumulators (NULL: one pass over all columns). */
static void gt_tiles(const GemmArgs *a, const float *rows, size_t rs, int wcol, int r0, int r1,
                     int t0, int t1, int j0, int j1, float *acc) {
    GtTile tl;
    tl.n = a->n;
    tl.j0 = j0;
    tl.j1 = j1;
    tl.wcol = wcol;
    int k = 0;
    for (int i = r0; i < r1; i += GT_TM) {
        tl.rm = r1 - i < GT_TM ? r1 - i : GT_TM;
        for (int q = 0; q < GT_TM; q++)
            tl.w[q] = rows + (size_t)(i - r0 + (q < tl.rm ? q : 0)) * rs;
        for (int t = t0; t < t1; t += GT_TN, k++) {
            tl.rn = t1 - t < GT_TN ? t1 - t : GT_TN;
            for (int q = 0; q < GT_TN; q++)
                tl.x[q] = a->x + (size_t)(t + (q < tl.rn ? q : 0)) * a->n;
            tl.acc = acc ? acc + (size_t)k * GT_ACC_FLOATS : NULL;
            gt_tile(a->out + (size_t)t * a->d + i, (size_t)a->d, &tl);
        }
    }
}

/* One row block, rows [r0, r1), over panels of kb columns: per token
 * block, panel by panel, the tiles carrying their accumulators (2026-12-02,
 * ROADMAP 5.13 "blocking over n"). A panel's rows (converted per token
 * block for F16 and BF16) and tokens stay in cache however wide the rows
 * are, so the row block can be wide and the tokens stream from memory
 * once per rb rows instead of once per 4. */
static void gt_panels(const GemmArgs *a, float *slice, int r0, int r1) {
    float *acc = slice + (a->w32 ? 0 : (size_t)a->rb * (size_t)a->kb);
    for (int t0 = 0; t0 < a->n_tokens; t0 += a->tb) {
        const int t1 = t0 + a->tb < a->n_tokens ? t0 + a->tb : a->n_tokens;
        for (int p0 = 0; p0 < a->n; p0 += a->kb) {
            const int p1 = p0 + a->kb < a->n ? p0 + a->kb : a->n;
            if (a->w32) {
                gt_tiles(a, a->w32 + (size_t)r0 * a->n, (size_t)a->n, 0, r0, r1, t0, t1, p0, p1,
                         acc);
            } else {
                gt_rows(a, slice, r0, r1, p0, p1 - p0);
                gt_tiles(a, slice, (size_t)(p1 - p0), p0, r0, r1, t0, t1, p0, p1, acc);
            }
        }
    }
}

/* Pool task over row blocks [start, end) of a->rb rows each. */
void GT_TASK(void *arg, int thread_id, int start, int end) {
    const GemmArgs *a = (const GemmArgs *)arg;
    float *slice = a->scratch ? a->scratch + (size_t)thread_id * a->per : NULL;
    for (int blk = start; blk < end; blk++) {
        const int r0 = blk * a->rb;
        const int r1 = r0 + a->rb < a->d ? r0 + a->rb : a->d;
        if (a->kb) {
            gt_panels(a, slice, r0, r1);
            continue;
        }
        const float *rows = a->w32 ? a->w32 + (size_t)r0 * a->n : slice;
        if (!a->w32) gt_rows(a, slice, r0, r1, 0, a->n);
        for (int t0 = 0; t0 < a->n_tokens; t0 += a->tb) {
            const int t1 = t0 + a->tb < a->n_tokens ? t0 + a->tb : a->n_tokens;
            gt_tiles(a, rows, (size_t)a->n, 0, r0, r1, t0, t1, 0, a->n, NULL);
        }
    }
}

/* One token: groups [start, end) of GT_RM1 rows. A last group of fewer
 * rows points the missing ones at its first row and drops their results.
 * MSVC has no always_inline. */
#if defined(__GNUC__)
static inline __attribute__((always_inline))
#else
static inline
#endif
void gt_gemv_run(const GemmArgs *a, int start, int end, int bf16) {
    for (int g = start; g < end; g++) {
        const int i = g * GT_RM1, rm = a->d - i < GT_RM1 ? a->d - i : GT_RM1;
        const tn_u16 *w[GT_RM1];
        for (int q = 0; q < GT_RM1; q++) w[q] = a->w16 + (size_t)(i + (q < rm ? q : 0)) * a->n;
        float r[GT_RM1];
        gt_rows1(r, w, a->x, a->n, bf16);
        for (int q = 0; q < rm; q++) a->out[i + q] = r[q];
    }
}

void GT_GEMV_F16(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    gt_gemv_run((const GemmArgs *)arg, start, end, 0);
}

void GT_GEMV_BF16(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    gt_gemv_run((const GemmArgs *)arg, start, end, 1);
}
