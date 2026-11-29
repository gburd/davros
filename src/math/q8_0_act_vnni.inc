/*
 * q8_0_act_vnni.inc: the vpdpbusd forms of q8_0_act.c's AVX2 kernels.
 * q8_0_act.c includes this file twice, once per encoding, with
 *   Q8A_VNNI_FN(name)      the function name for this encoding,
 *   Q8A_VNNI_TARGET        a target attribute that enables the encoding,
 *   Q8A_DPBUSD(acc, u, s)  the matching intrinsic.
 * The target attribute lets the dist build (q8_0_act.c at -mavx2) carry
 * both forms; tn_q8_0_act_vnni_ok() picks the one the CPU runs.  Each
 * function gives the bits its AVX2 caller's maddubs path gives (Q5_0 runs
 * unsigned and subtracts 16 * sum(a) per block, which its caller matches
 * only up to rounding, as before).
 */

Q8A_VNNI_TARGET
static float Q8A_VNNI_FN(dot_q5_0)(const uint8_t *row, const TnQ8_0ActBlock *a, int nb) {
    __m256 acc = _mm256_setzero_ps();
    float corr = 0.0f;
    const __m256i hb = _mm256_set1_epi8(0x10);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * Q5_0_BYTES;
        const float dw = q8a_f16(blk);
        const __m256i u = _mm256_or_si256(q8a_nibbles32(blk + 6),
                                          _mm256_and_si256(q8a_bits32(blk + 2), hb));
        const __m256i qa = _mm256_loadu_si256((const __m256i *)a[b].qs);
        const __m256i p = Q8A_DPBUSD(_mm256_setzero_si256(), u, qa);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * a[b].d), _mm256_cvtepi32_ps(p), acc);
        corr += dw * a[b].s;
    }
    return q8a_hsum8(acc) - 16.0f * corr;
}

Q8A_VNNI_TARGET
static float Q8A_VNNI_FN(dot_q5_1)(const uint8_t *row, const TnQ8_0ActBlock *a, int nb) {
    float mins = 0.0f;
    __m256 acc = _mm256_setzero_ps();
    const __m256i hb = _mm256_set1_epi8(0x10);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * Q5_1_BYTES;
        const float dw = q8a_f16(blk), mw = q8a_f16(blk + 2);
        const __m256i u = _mm256_or_si256(q8a_nibbles32(blk + 8),
                                          _mm256_and_si256(q8a_bits32(blk + 4), hb));
        const __m256i qa = _mm256_loadu_si256((const __m256i *)a[b].qs);
        const __m256i p = Q8A_DPBUSD(_mm256_setzero_si256(), u, qa);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * a[b].d), _mm256_cvtepi32_ps(p), acc);
        mins += mw * a[b].s;
    }
    return q8a_hsum8(acc) + mins;
}

Q8A_VNNI_TARGET
static float Q8A_VNNI_FN(dot_q8_0)(const uint8_t *row, const TnQ8_0ActBlock *a, int nb) {
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * Q8_0_BYTES;
        const __m256i qw = _mm256_loadu_si256((const __m256i *)(blk + 2));
        const __m256i qa = _mm256_loadu_si256((const __m256i *)a[b].qs);
        const __m256i p = Q8A_DPBUSD(_mm256_setzero_si256(), _mm256_sign_epi8(qw, qw),
                                     _mm256_sign_epi8(qa, qw));
        acc = fmaf(q8a_f16(blk) * a[b].d, (float)q8a_hsum_i32(p), acc);
    }
    return acc;
}

/* q8_0_rows4() with vpdpbusd: the weights go unsigned (w ^ 0x80 = w + 128)
 * and each dpbusd starts at -128 * the activation lane sums, which leaves
 * the exact signed sum, so the result keeps q8_0_rows4()'s bits.  Whole
 * kernels live here, not per-block helpers: a target-attribute function is
 * not inlined into a caller without that target. */
Q8A_VNNI_TARGET
static void Q8A_VNNI_FN(rows4)(const uint8_t *row0, size_t row_bytes, const TnQ8_0ActBlock *a,
                               int nb, float *out) {
    const __m256i off = _mm256_set1_epi8((char)0x80);
    __m128 acc = _mm_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *bk = row0 + (size_t)b * Q8_0_BYTES;
        for (int r = 0; r < 4; r++) TN_PREFETCH_T0(bk + (size_t)r * row_bytes + Q8A_ROW_PREFETCH);
        const __m256i qa = _mm256_loadu_si256((const __m256i *)a[b].qs);
        const __m256i nc = _mm256_sub_epi32(_mm256_setzero_si256(),
                                            Q8A_DPBUSD(_mm256_setzero_si256(), off, qa));
        __m256i p[4];
        for (int r = 0; r < 4; r++)
            p[r] = Q8A_DPBUSD(nc, _mm256_xor_si256(
                       _mm256_loadu_si256((const __m256i *)(bk + (size_t)r * row_bytes + 2)), off), qa);
        const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]), _mm256_hadd_epi32(p[2], p[3]));
        const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
        const __m128 dw = _mm_setr_ps(q8a_f16(bk), q8a_f16(bk + row_bytes),
                                      q8a_f16(bk + 2 * row_bytes), q8a_f16(bk + 3 * row_bytes));
        acc = _mm_fmadd_ps(_mm_mul_ps(dw, _mm_set1_ps(a[b].d)), _mm_cvtepi32_ps(s), acc);
    }
    _mm_storeu_ps(out, acc);
}

/* q8_0_tile() with vpdpbusd, same offset trick as rows4 above. */
Q8A_VNNI_TARGET
static void Q8A_VNNI_FN(tile)(const uint8_t *row0, size_t row_bytes, const TnQ8_0ActBlock *act0,
                              int nb, float *out, size_t out_stride) {
    const __m256i off = _mm256_set1_epi8((char)0x80);
    /* Pair (r, t) is lane 4 * (r % 2) + t of acc[r / 2]. */
    __m256 acc[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int b = 0; b < nb; b++) {
        float dw[Q8T_R], da[Q8T_T];
        __m256i qa[Q8T_T], nc[Q8T_T], p[Q8T_R * Q8T_T];
        for (int t = 0; t < Q8T_T; t++) {
            const TnQ8_0ActBlock *ab = act0 + (size_t)t * (size_t)nb + b;
            da[t] = ab->d;
            qa[t] = _mm256_loadu_si256((const __m256i *)ab->qs);
            nc[t] = _mm256_sub_epi32(_mm256_setzero_si256(),
                                     Q8A_DPBUSD(_mm256_setzero_si256(), off, qa[t]));
        }
        for (int r = 0; r < Q8T_R; r++) {
            const uint8_t *blk = row0 + (size_t)r * row_bytes + (size_t)b * Q8_0_BYTES;
            dw[r] = q8a_f16(blk);
            const __m256i uw = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(blk + 2)), off);
            for (int t = 0; t < Q8T_T; t++) p[r * Q8T_T + t] = Q8A_DPBUSD(nc[t], uw, qa[t]);
        }
        const __m256 dav = _mm256_setr_ps(da[0], da[1], da[2], da[3], da[0], da[1], da[2], da[3]);
        for (int h = 0; h < 2; h++) {
            const __m256 dwv = _mm256_setr_ps(dw[2 * h], dw[2 * h], dw[2 * h], dw[2 * h],
                                              dw[2 * h + 1], dw[2 * h + 1], dw[2 * h + 1], dw[2 * h + 1]);
            acc[h] = _mm256_fmadd_ps(_mm256_mul_ps(dwv, dav),
                                     _mm256_cvtepi32_ps(q8a_reduce8(p + 8 * h)), acc[h]);
        }
    }
    float o[Q8T_R * Q8T_T];
    _mm256_storeu_ps(o, acc[0]);
    _mm256_storeu_ps(o + 8, acc[1]);
    for (int r = 0; r < Q8T_R; r++)
        for (int t = 0; t < Q8T_T; t++) out[(size_t)t * out_stride + r] = o[r * Q8T_T + t];
}

/* tn_dot_q5_0_q8_0's vpdpbusd form, Q4T_R rows x Q8T_T tokens (2026-11-30):
 * each weight block decoded once, each activation block loaded once; every
 * pair keeps the single dot's accumulator, correction sum and per-block
 * expressions, so each result has its bits. */
Q8A_VNNI_TARGET
static void Q8A_VNNI_FN(tile_q5_0)(const uint8_t *row0, size_t row_bytes,
                                   const TnQ8_0ActBlock *act0, int nb, float *out,
                                   size_t out_stride) {
    const __m256i hb = _mm256_set1_epi8(0x10);
    __m256 acc[Q4T_R][Q8T_T];
    float corr[Q4T_R][Q8T_T];
    for (int r = 0; r < Q4T_R; r++)
        for (int t = 0; t < Q8T_T; t++) {
            acc[r][t] = _mm256_setzero_ps();
            corr[r][t] = 0.0f;
        }
    for (int b = 0; b < nb; b++) {
        __m256i u[Q4T_R];
        float dw[Q4T_R];
        for (int r = 0; r < Q4T_R; r++) {
            const uint8_t *blk = row0 + (size_t)r * row_bytes + (size_t)b * Q5_0_BYTES;
            dw[r] = q8a_f16(blk);
            u[r] = _mm256_or_si256(q8a_nibbles32(blk + 6), _mm256_and_si256(q8a_bits32(blk + 2), hb));
        }
        for (int t = 0; t < Q8T_T; t++) {
            const TnQ8_0ActBlock *ab = act0 + (size_t)t * (size_t)nb + b;
            const __m256i qa = _mm256_loadu_si256((const __m256i *)ab->qs);
            for (int r = 0; r < Q4T_R; r++) {
                const __m256i p = Q8A_DPBUSD(_mm256_setzero_si256(), u[r], qa);
                acc[r][t] = _mm256_fmadd_ps(_mm256_set1_ps(dw[r] * ab->d), _mm256_cvtepi32_ps(p),
                                            acc[r][t]);
                corr[r][t] += dw[r] * ab->s;
            }
        }
    }
    for (int r = 0; r < Q4T_R; r++)
        for (int t = 0; t < Q8T_T; t++)
            out[(size_t)t * out_stride + r] = q8a_hsum8(acc[r][t]) - 16.0f * corr[r][t];
}
