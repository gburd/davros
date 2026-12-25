#ifndef DAVROS_MATH_KERNEL_COPIES_H
#define DAVROS_MATH_KERNEL_COPIES_H

/*
 * math/kernel_copies: the portable build's (`make dist`) copies of the
 * directly-called model kernels.
 *
 * The matmul and activation kernels below are called straight from the
 * forward pass, not through simd_dispatch's function pointers, and pick
 * their SIMD path at compile time (TN_HAS_AVX2, TN_HAS_AVX512,
 * TN_HAS_ARM_DOTPROD).  A -march=native build compiles them once, for its
 * own CPU.  The portable build compiles each of their TUs once per copy: on
 * x86-64 three times, at the baseline (DIST_MARCH, x86-64-v2), with -mavx2
 * -mfma -mf16c, and with the AVX-512 flags as well; on AArch64 twice, at
 * the baseline (armv8-a) and with the dotprod extension (armv8-a+dotprod).
 * Each copy renames every external function of those TUs (this header,
 * forced in with -include and TN_KERNEL_COPY = 1, 2 or 3), so the copies
 * link side by side, and math/kernel_dispatch.c defines the public names:
 * each calls the copy for the CPU, chosen once at start-up.
 *
 * NB: a new external function in one of these TUs goes into the rename list
 * below and gets a wrapper in kernel_dispatch.c, or `make dist` fails to
 * link: a duplicate definition if it is not renamed, an undefined one if it
 * is renamed but has no wrapper.  Data definitions in those TUs are compiled
 * into the baseline copy only (see TN_KERNEL_OWNS_DATA).
 */

/* The copy the kernels run: TN_KCOPY_BASE, _AVX2 or _AVX512 (x86-64), or
 * TN_KCOPY_BASE or _DOTPROD (AArch64) in the portable build, chosen once
 * before main; 0 in a build with one copy. */
enum { TN_KCOPY_BASE = 1, TN_KCOPY_AVX2 = 2, TN_KCOPY_AVX512 = 3, TN_KCOPY_DOTPROD = 2 };
int tn_kernel_copy_level(void);

/* "AVX-512", "AVX2", "dotprod" or "baseline" in the portable build;
 * "native" (one copy, built for the build's flags) otherwise. */
const char *tn_kernel_copy_name(void);

/* True in a build without copies, and in the baseline copy: the one TU
 * copy that defines the kernel TUs' global variables. */
#if !defined(TN_KERNEL_COPY) || TN_KERNEL_COPY == 1
#define TN_KERNEL_OWNS_DATA 1
#else
#define TN_KERNEL_OWNS_DATA 0
#endif

#if defined(TN_KERNEL_COPY)
#if TN_KERNEL_COPY == 1
#define TN_KERNEL_TAG base
#elif TN_KERNEL_COPY == 2 && defined(__aarch64__)
#define TN_KERNEL_TAG dotprod
#elif TN_KERNEL_COPY == 2
#define TN_KERNEL_TAG avx2
#elif TN_KERNEL_COPY == 3 && !defined(__aarch64__)
#define TN_KERNEL_TAG avx512
#else
#error "TN_KERNEL_COPY must be 1 (baseline), 2 (AVX2 or dotprod) or 3 (AVX-512)"
#endif
#define TN_KCOPY__(name, tag) name##__##tag
#define TN_KCOPY_(name, tag) TN_KCOPY__(name, tag)
#define TN_KCOPY(name) TN_KCOPY_(name, TN_KERNEL_TAG)

#define tn_ternary_matmul_packed_batch TN_KCOPY(tn_ternary_matmul_packed_batch)
#define tn_matmul_f32_batch TN_KCOPY(tn_matmul_f32_batch)
#define tn_matmul_f16_batch TN_KCOPY(tn_matmul_f16_batch)
#define tn_matmul_bf16w_batch TN_KCOPY(tn_matmul_bf16w_batch)
#define parallel_matmul_f16 TN_KCOPY(parallel_matmul_f16)
#define tn_f16_row_dot TN_KCOPY(tn_f16_row_dot)
#define tn_dot_iq2xxs_q8k TN_KCOPY(tn_dot_iq2xxs_q8k)
#define tn_dot_iq1s_q8k TN_KCOPY(tn_dot_iq1s_q8k)
#define tn_dot_iq2xs_q8k TN_KCOPY(tn_dot_iq2xs_q8k)
#define tn_dot_iq2s_q8k TN_KCOPY(tn_dot_iq2s_q8k)
#define tn_dot_iq3xxs_q8k TN_KCOPY(tn_dot_iq3xxs_q8k)
#define tn_dot_iq3s_q8k TN_KCOPY(tn_dot_iq3s_q8k)
#define tn_dot_iq1m_q8k TN_KCOPY(tn_dot_iq1m_q8k)
#define tn_dot_iq23_q8k TN_KCOPY(tn_dot_iq23_q8k)
#define tn_dot_iq23_q8k_scalar TN_KCOPY(tn_dot_iq23_q8k_scalar)
#define tn_iq23_unit_scratch_bytes TN_KCOPY(tn_iq23_unit_scratch_bytes)
#define tn_iq23_unit TN_KCOPY(tn_iq23_unit)
#define tn_dot_tq1_0_q8k TN_KCOPY(tn_dot_tq1_0_q8k)
#define tn_dot_iq2xxs_q8k_scalar TN_KCOPY(tn_dot_iq2xxs_q8k_scalar)
#define tn_dot_iq2xxs_q8k_multi TN_KCOPY(tn_dot_iq2xxs_q8k_multi)
#define parallel_matmul_kq_tokens TN_KCOPY(parallel_matmul_kq_tokens)
#define tn_dot_q2k_row_q8k TN_KCOPY(tn_dot_q2k_row_q8k)
#define tn_dot_q3k_row_q8k TN_KCOPY(tn_dot_q3k_row_q8k)
#define tn_dot_q5k_row_q8k TN_KCOPY(tn_dot_q5k_row_q8k)
#define tn_dot_iq4xs_row_q8k TN_KCOPY(tn_dot_iq4xs_row_q8k)
#define tn_e8m0_half_to_f32 TN_KCOPY(tn_e8m0_half_to_f32)
#define tn_dequant_mxfp4 TN_KCOPY(tn_dequant_mxfp4)
#define tn_dot_mxfp4_q8_0 TN_KCOPY(tn_dot_mxfp4_q8_0)
#define tn_dot_mxfp4_q8_0_multi TN_KCOPY(tn_dot_mxfp4_q8_0_multi)
#define parallel_matmul_nvfp4 TN_KCOPY(parallel_matmul_nvfp4)
#define tn_dot_nvfp4_q8_0 TN_KCOPY(tn_dot_nvfp4_q8_0)
#define tn_dot_nvfp4_q8_0_scalar TN_KCOPY(tn_dot_nvfp4_q8_0_scalar)
#define matmul_q2_0_uses_vnni TN_KCOPY(matmul_q2_0_uses_vnni)
#define parallel_matmul_q2_0 TN_KCOPY(parallel_matmul_q2_0)
#define parallel_matmul_q2_0_batch TN_KCOPY(parallel_matmul_q2_0_batch)
#define parallel_matvec_q2k TN_KCOPY(parallel_matvec_q2k)
#define parallel_matmul_q4k TN_KCOPY(parallel_matmul_q4k)
#define parallel_matmul_q4k_batch TN_KCOPY(parallel_matmul_q4k_batch)
#define parallel_matmul_q4k_batch_preq TN_KCOPY(parallel_matmul_q4k_batch_preq)
#define parallel_matmul_q4k_preq TN_KCOPY(parallel_matmul_q4k_preq)
#define parallel_matmul_q4k_tokens TN_KCOPY(parallel_matmul_q4k_tokens)
#define tn_dot_q4k_row_q8k TN_KCOPY(tn_dot_q4k_row_q8k)
#define tn_dot_q4k_row_q8k_multi TN_KCOPY(tn_dot_q4k_row_q8k_multi)
#define tn_q4k_vnni_ok TN_KCOPY(tn_q4k_vnni_ok)
#define tn_quantize_q8k TN_KCOPY(tn_quantize_q8k)
#define parallel_matmul_q4k_x8_preq TN_KCOPY(parallel_matmul_q4k_x8_preq)
#define parallel_matmul_q4k_x8_tokens_preq TN_KCOPY(parallel_matmul_q4k_x8_tokens_preq)
#define tn_q4k_repack_x8 TN_KCOPY(tn_q4k_repack_x8)
#define tn_q4k_x8_has_simd TN_KCOPY(tn_q4k_x8_has_simd)
#define tn_q4k_x8_vnni_ok TN_KCOPY(tn_q4k_x8_vnni_ok)
#define tn_q4k_x8_unit_amx TN_KCOPY(tn_q4k_x8_unit_amx)
#define tn_q4k_x8_unit_scratch_bytes TN_KCOPY(tn_q4k_x8_unit_scratch_bytes)
#define tn_q4k_x8_unit TN_KCOPY(tn_q4k_x8_unit)
#define parallel_matmul_q5_0 TN_KCOPY(parallel_matmul_q5_0)
#define parallel_matmul_q5_0_batch TN_KCOPY(parallel_matmul_q5_0_batch)
#define parallel_matmul_q5_1 TN_KCOPY(parallel_matmul_q5_1)
#define parallel_matmul_q5_1_batch TN_KCOPY(parallel_matmul_q5_1_batch)
#define parallel_matmul_q6k TN_KCOPY(parallel_matmul_q6k)
#define parallel_matmul_q6k_tokens TN_KCOPY(parallel_matmul_q6k_tokens)
#define tn_dot_q6k_row_q8k TN_KCOPY(tn_dot_q6k_row_q8k)
#define tn_dot_q6k_row_q8k_multi TN_KCOPY(tn_dot_q6k_row_q8k_multi)
#define tn_dot_q6k_row_q8k_scalar TN_KCOPY(tn_dot_q6k_row_q8k_scalar)
#define parallel_matmul_q8_0 TN_KCOPY(parallel_matmul_q8_0)
#define parallel_matmul_q8_0_batch TN_KCOPY(parallel_matmul_q8_0_batch)
#define tr_matmul TN_KCOPY(tr_matmul)
#define tr_matmul_scalar TN_KCOPY(tr_matmul_scalar)
#define parallel_matmul_bf16 TN_KCOPY(parallel_matmul_bf16)
#define parallel_matmul_bf16_tokens TN_KCOPY(parallel_matmul_bf16_tokens)
#define parallel_matmul_float32 TN_KCOPY(parallel_matmul_float32)
#define parallel_matmul_i4 TN_KCOPY(parallel_matmul_i4)
#define parallel_matmul_i4_tokens TN_KCOPY(parallel_matmul_i4_tokens)
#define parallel_matmul_i8 TN_KCOPY(parallel_matmul_i8)
#define parallel_matmul_i8_tokens TN_KCOPY(parallel_matmul_i8_tokens)
#define parallel_ternary_matmul TN_KCOPY(parallel_ternary_matmul)
#define parallel_ternary_matmul_packed TN_KCOPY(parallel_ternary_matmul_packed)
#define parallel_ternary_matmul_packed_preq TN_KCOPY(parallel_ternary_matmul_packed_preq)
#define tn_preq_prepare TN_KCOPY(tn_preq_prepare)
#define parallel_matmul_q8a TN_KCOPY(parallel_matmul_q8a)
#define parallel_matmul_q8a_multi TN_KCOPY(parallel_matmul_q8a_multi)
#define parallel_matmul_q8a_tokens TN_KCOPY(parallel_matmul_q8a_tokens)
#define tn_dot_q4_0_q8_0 TN_KCOPY(tn_dot_q4_0_q8_0)
#define tn_dot_q4_1_q8_0 TN_KCOPY(tn_dot_q4_1_q8_0)
#define tn_dot_iq4nl_q8_0 TN_KCOPY(tn_dot_iq4nl_q8_0)
#define tn_dot_q5_0_q8_0 TN_KCOPY(tn_dot_q5_0_q8_0)
#define tn_dot_q5_1_q8_0 TN_KCOPY(tn_dot_q5_1_q8_0)
#define tn_dot_q8_0_q8_0 TN_KCOPY(tn_dot_q8_0_q8_0)
#define tn_q8_0_act_vnni_ok TN_KCOPY(tn_q8_0_act_vnni_ok)
#define tn_q8_0_i8mm_ok TN_KCOPY(tn_q8_0_i8mm_ok)
#define tn_quantize_q8_0_act TN_KCOPY(tn_quantize_q8_0_act)
#define quantize_row_to_i8 TN_KCOPY(quantize_row_to_i8)
#define quantize_row_to_i8_avx2 TN_KCOPY(quantize_row_to_i8_avx2)
#define quantize_row_to_i8_avx512 TN_KCOPY(quantize_row_to_i8_avx512)
#define sum_i8 TN_KCOPY(sum_i8)
#define sum_i8_avx512 TN_KCOPY(sum_i8_avx512)
#define tr_rht TN_KCOPY(tr_rht)
#define tr_rht_plan_free TN_KCOPY(tr_rht_plan_free)
#define tr_rht_plan_get TN_KCOPY(tr_rht_plan_get)
#define tr_rht_plan_init TN_KCOPY(tr_rht_plan_init)
#define tr_rht_scalar TN_KCOPY(tr_rht_scalar)
#define tr_signs_from_seed TN_KCOPY(tr_signs_from_seed)
#define tr_encode TN_KCOPY(tr_encode)
#define tr_encoded_free TN_KCOPY(tr_encoded_free)
#define tr_viterbi_row TN_KCOPY(tr_viterbi_row)
#define tr_viterbi_row_scalar TN_KCOPY(tr_viterbi_row_scalar)
#define tr_viterbi_scratch_bytes TN_KCOPY(tr_viterbi_scratch_bytes)
#define tr_encode_ldlq TN_KCOPY(tr_encode_ldlq)
#define tr_ldlq_env_free TN_KCOPY(tr_ldlq_env_free)
#define tr_ldlq_env_init TN_KCOPY(tr_ldlq_env_init)
#define apply_temperature TN_KCOPY(apply_temperature)
#endif /* TN_KERNEL_COPY */

#endif /* DAVROS_MATH_KERNEL_COPIES_H */
