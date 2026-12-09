/*
 * matmul_q4k_x8_tokens.inc: the multi-token GEMM over x8-repacked Q4_K
 * weights (gemm8_q4k_x8_q8k_tokens), written once for two encodings.
 * matmul_q4k_x8.c includes this file once per form, with
 *   Q4X8_TOKENS_FN          the function's name,
 *   Q4X8_TARGET             a target attribute for the form (or nothing),
 *   Q4X8_SCALEMASK          the byte shuffle that lines the sub-block
 *                           scales up with the integer sums,
 *   Q4X8_WIDEN(v)           the widening of those scale bytes,
 *   Q4X8_STEP(acc, u, s)    one step of 4-bit weights u (unsigned) against
 *                           int8 activations s into acc,
 *   Q4X8_SCALE(acc, sc)     the scaling of a half sub-block's sums.
 * The AVX2 form sums maddubs pairs in i16 and scales them with one madd;
 * the AVX-VNNI form sums four products per int32 lane with vpdpbusd and
 * scales with one mullo.  Both give the same int32 per lane (weights 0..15,
 * activations -127..127: eight steps of two products reach 30480, so the
 * i16 sums never wrap, and both i16 halves of a lane share one scale), and
 * the rest is common, so the two forms give the same bits.
 */

Q4X8_TARGET
static void Q4X8_TOKENS_FN(float *out, size_t out_stride, const TnQ8KActBlock *acts,
                           size_t acts_stride, const TnQ4KX8Block *b_ptr, int nb, int n_tokens) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    const __m128i deltamask = _mm_set_epi8(15, 14, 7, 6, 13, 12, 5, 4, 11, 10, 3, 2, 9, 8, 1, 0);
    const __m128i scalemask = Q4X8_SCALEMASK;
    const __m256i finalpermutemask = _mm256_set_epi32(7, 5, 3, 1, 6, 4, 2, 0);
    const __m256i m4b = _mm256_set1_epi8(0x0F);

    for (int t0 = 0; t0 < n_tokens; t0 += GEMM_T) {
        int nt = n_tokens - t0 < GEMM_T ? n_tokens - t0 : GEMM_T;
        __m256 acc_row[GEMM_T], acc_min_rows[GEMM_T];
        for (int t = 0; t < nt; t++) {
            acc_row[t] = _mm256_setzero_ps();
            acc_min_rows[t] = _mm256_setzero_ps();
        }

        for (int b = 0; b < nb; b++) {
            const __m256 col_scale_f32 = _mm256_cvtph_ps(
                _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)b_ptr[b].d), deltamask));
            const __m256 col_dmin_f32 =
                _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)b_ptr[b].dmin));
            __m256i iacc_b[GEMM_T], iacc_min_b[GEMM_T], q8s[GEMM_T];
            for (int t = 0; t < nt; t++) {
                const TnQ8KActBlock *a = acts + (size_t)(t0 + t) * acts_stride + b;
                const __m256i q8sums = _mm256_loadu_si256((const __m256i *)a->bsums);
                __m256i q = _mm256_castsi128_si256(_mm_hadd_epi16(
                    _mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1)));
                q8s[t] = _mm256_permute2f128_si256(q, q, 0);
                iacc_b[t] = _mm256_setzero_si256();
                iacc_min_b[t] = _mm256_setzero_si256();
            }

            for (int sb = 0; sb < 4; sb++) {
                const uint8_t *qs = b_ptr[b].qs + sb * 256;
                __m256i raw[8], lo[8], hi[8], mix0[8], mix1[8];
                for (int k = 0; k < 8; k++) {
                    raw[k] = _mm256_loadu_si256((const __m256i *)(qs + 32 * k));
                    lo[k] = _mm256_and_si256(raw[k], m4b);
                    hi[k] = _mm256_and_si256(_mm256_srli_epi16(raw[k], 4), m4b);
                }
                /* k = 2j (0123 rows) and 2j+1 (4567 rows) of column chunk j */
                for (int j = 0; j < 4; j++) {
                    mix0[2 * j] = _mm256_blend_epi32(lo[2 * j],
                                                     _mm256_shuffle_epi32(lo[2 * j + 1], 177), 170);
                    mix0[2 * j + 1] = _mm256_blend_epi32(_mm256_shuffle_epi32(lo[2 * j], 177),
                                                         lo[2 * j + 1], 170);
                    mix1[2 * j] = _mm256_blend_epi32(hi[2 * j],
                                                     _mm256_shuffle_epi32(hi[2 * j + 1], 177), 170);
                    mix1[2 * j + 1] = _mm256_blend_epi32(_mm256_shuffle_epi32(hi[2 * j], 177),
                                                         hi[2 * j + 1], 170);
                }

                uint32_t utmp_0[4], utmp_1[4];
                memcpy(utmp_0, b_ptr[b].scales + 24 * sb, 12);
                utmp_0[3] = ((utmp_0[2] >> 4) & kmask2) | (((utmp_0[1] >> 6) & kmask3) << 4);
                const uint32_t uaux_0 = utmp_0[1] & kmask1;
                utmp_0[1] = (utmp_0[2] & kmask2) | (((utmp_0[0] >> 6) & kmask3) << 4);
                utmp_0[2] = uaux_0;
                utmp_0[0] &= kmask1;
                memcpy(utmp_1, b_ptr[b].scales + 12 + sb * 24, 12);
                utmp_1[3] = ((utmp_1[2] >> 4) & kmask2) | (((utmp_1[1] >> 6) & kmask3) << 4);
                const uint32_t uaux_1 = utmp_1[1] & kmask1;
                utmp_1[1] = (utmp_1[2] & kmask2) | (((utmp_1[0] >> 6) & kmask3) << 4);
                utmp_1[2] = uaux_1;
                utmp_1[0] &= kmask1;
                const __m128i mins_and_scales_0 =
                    _mm_set_epi32((int)utmp_0[3], (int)utmp_0[2], (int)utmp_0[1], (int)utmp_0[0]);
                const __m256i scales_0 = Q4X8_WIDEN(_mm_shuffle_epi8(mins_and_scales_0, scalemask));
                const __m128i mins_and_scales_1 =
                    _mm_set_epi32((int)utmp_1[3], (int)utmp_1[2], (int)utmp_1[1], (int)utmp_1[0]);
                const __m256i scales_1 = Q4X8_WIDEN(_mm_shuffle_epi8(mins_and_scales_1, scalemask));
                const __m256i mins_01 = _mm256_cvtepu8_epi16(
                    _mm_unpacklo_epi8(_mm_shuffle_epi32(mins_and_scales_0, 78),
                                      _mm_shuffle_epi32(mins_and_scales_1, 78)));

                for (int t = 0; t < nt; t++) {
                    const TnQ8KActBlock *a = acts + (size_t)(t0 + t) * acts_stride + b;
                    __m256i l00 =
                        _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(a->qs + sb * 64)));
                    __m256i l01 = _mm256_castsi128_si256(
                        _mm_loadu_si128((const __m128i *)(a->qs + 16 + sb * 64)));
                    __m256i l10 = _mm256_castsi128_si256(
                        _mm_loadu_si128((const __m128i *)(a->qs + 32 + sb * 64)));
                    __m256i l11 = _mm256_castsi128_si256(
                        _mm_loadu_si128((const __m128i *)(a->qs + 48 + sb * 64)));
                    l00 = _mm256_permute2f128_si256(l00, l00, 0);
                    l01 = _mm256_permute2f128_si256(l01, l01, 0);
                    l10 = _mm256_permute2f128_si256(l10, l10, 0);
                    l11 = _mm256_permute2f128_si256(l11, l11, 0);

                    __m256i i0 = _mm256_setzero_si256(), i1 = _mm256_setzero_si256();
                    i0 = Q4X8_STEP(i0, mix0[0], _mm256_shuffle_epi32(l00, 0));
                    i0 = Q4X8_STEP(i0, mix0[1], _mm256_shuffle_epi32(l00, 85));
                    i0 = Q4X8_STEP(i0, mix0[2], _mm256_shuffle_epi32(l00, 170));
                    i0 = Q4X8_STEP(i0, mix0[3], _mm256_shuffle_epi32(l00, 255));
                    i0 = Q4X8_STEP(i0, mix0[4], _mm256_shuffle_epi32(l01, 0));
                    i0 = Q4X8_STEP(i0, mix0[5], _mm256_shuffle_epi32(l01, 85));
                    i0 = Q4X8_STEP(i0, mix0[6], _mm256_shuffle_epi32(l01, 170));
                    i0 = Q4X8_STEP(i0, mix0[7], _mm256_shuffle_epi32(l01, 255));
                    i0 = Q4X8_SCALE(i0, scales_0);
                    i1 = Q4X8_STEP(i1, mix1[0], _mm256_shuffle_epi32(l10, 0));
                    i1 = Q4X8_STEP(i1, mix1[1], _mm256_shuffle_epi32(l10, 85));
                    i1 = Q4X8_STEP(i1, mix1[2], _mm256_shuffle_epi32(l10, 170));
                    i1 = Q4X8_STEP(i1, mix1[3], _mm256_shuffle_epi32(l10, 255));
                    i1 = Q4X8_STEP(i1, mix1[4], _mm256_shuffle_epi32(l11, 0));
                    i1 = Q4X8_STEP(i1, mix1[5], _mm256_shuffle_epi32(l11, 85));
                    i1 = Q4X8_STEP(i1, mix1[6], _mm256_shuffle_epi32(l11, 170));
                    i1 = Q4X8_STEP(i1, mix1[7], _mm256_shuffle_epi32(l11, 255));
                    i1 = Q4X8_SCALE(i1, scales_1);

                    const __m256i q8s_sb = _mm256_shuffle_epi32(q8s[t], 0);
                    iacc_min_b[t] =
                        _mm256_add_epi32(iacc_min_b[t], _mm256_madd_epi16(q8s_sb, mins_01));
                    q8s[t] = _mm256_bsrli_epi128(q8s[t], 4);
                    iacc_b[t] = _mm256_add_epi32(iacc_b[t], _mm256_add_epi32(i0, i1));
                }
            }

            for (int t = 0; t < nt; t++) {
                const __m256 row_scale_f32 =
                    _mm256_set1_ps(acts[(size_t)(t0 + t) * acts_stride + b].d);
                acc_row[t] =
                    _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_b[t]),
                                    _mm256_mul_ps(col_scale_f32, row_scale_f32), acc_row[t]);
                acc_min_rows[t] =
                    _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_min_b[t]),
                                    _mm256_mul_ps(col_dmin_f32, row_scale_f32), acc_min_rows[t]);
            }
        }
        for (int t = 0; t < nt; t++) {
            __m256 r = _mm256_permutevar8x32_ps(acc_row[t], finalpermutemask);
            _mm256_storeu_ps(out + (size_t)(t0 + t) * out_stride,
                             _mm256_sub_ps(r, acc_min_rows[t]));
        }
    }
}
