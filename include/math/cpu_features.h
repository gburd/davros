#ifndef TN_CPU_FEATURES_H
#define TN_CPU_FEATURES_H

#include "core/platform.h"
#include <stdbool.h>

/*
 * Runtime CPU feature detection (Phase 16-S.1)
 *
 * Complements the compile-time TN_HAS_* macros in platform.h.
 * Use this at startup to select the correct SIMD kernel for the CPU
 * that is actually RUNNING the binary (which may differ from the CPU
 * that compiled it when cross-compiling or using portable builds).
 *
 * Detection methods:
 *   x86-64 Linux/macOS/Windows : CPUID instruction via GCC __cpuid_count()
 *   ARM Linux                  : getauxval(AT_HWCAP / AT_HWCAP2)
 *   ARM macOS (Apple Silicon)  : sysctlbyname("hw.optional.arm.FEAT_*")
 *   RISC-V Linux               : riscv_hwprobe(2), else getauxval(AT_HWCAP)
 *   RISC-V FreeBSD             : elf_aux_info(AT_HWCAP), V only (no Zvfhmin)
 */

typedef struct {
    /* x86-64 features */
    bool avx2;           /* AVX2 + FMA3 — Haswell 2013+ */
    bool avx512f;        /* AVX-512 Foundation — Ice Lake 2019+, Skylake-X 2017+ */
    bool avx512vnni;     /* AVX-512 VNNI int8 — Ice Lake 2019+, Zen4 2022+ */
    bool avx_vnni;       /* AVX-VNNI 256-bit int8 — Alder Lake 2021+, Zen3 2020+ */
    bool avx512bf16;     /* AVX-512 BF16 — Sapphire Rapids 2023+, Zen4 2022+ */
    bool avx512fp16;     /* AVX-512 FP16 — Sapphire Rapids 2023+, Meteor Lake 2023+ */
    bool avx512bw;       /* AVX-512 BW (byte/word) — Skylake-X 2017+, required for vpermt2w */
    bool avx512vbmi;     /* AVX-512 VBMI (byte permute) — Ice Lake 2019+ */
    bool avx_f16c;       /* AVX + F16C (Ivy Bridge 2012+), FMA or not */

    /* ARM features */
    bool neon;           /* NEON baseline — all ARMv8-A */
    bool arm_dotprod;    /* SDOT/UDOT int8 — Cortex-A75+ 2017+, Apple M1+ */
    bool arm_sve2;       /* SVE2 scalable vectors — Cortex-X4+, Apple M4+ */
    bool arm_bf16;       /* ARM BF16 — Cortex-A78+, Apple M2+ */
    bool arm_i8mm;       /* SMMLA int8 matrix multiply: Neoverse V1/V2/N2, Cortex-X2+, Apple M2+ */

    /* RISC-V features */
    bool rvv;            /* V: RVV 1.0 vectors (VLEN >= 128) */
    bool rvv_zvfhmin;    /* Zvfhmin: f16 <-> f32 vector conversion */

    /* Apple Silicon specific */
    bool apple_silicon;  /* True if running on Apple M-series */

    /* Populated name string for logging */
    char best_backend[32];
} TnCpuFeatures;

/*
 * Probe CPU capabilities at runtime.
 * Safe to call multiple times — detection results are cached.
 * Returns pointer to a static TnCpuFeatures (no allocation).
 */
const TnCpuFeatures *tn_cpu_features_detect(void);

/*
 * True when the RVV kernels (matmul_rvv.c) should run: the CPU has V and
 * TN_FORCE_BACKEND is not "scalar" (the A/B switch, as for simd_dispatch).
 * Always false off RISC-V.
 */
bool tn_cpu_use_rvv(void);

/*
 * True when the last tn_simd_init() ran with TN_FORCE_BACKEND "scalar"
 * (--simd scalar); false before any. Kernels that pick their own SIMD at
 * run time (the RVV ones, matmul_f16.c's AVX+F16C rows) stand down, so a
 * forced scalar backend runs the F16/BF16 projections in tn_vec_dot's
 * scalar order. The classifier head and the quantized kernels follow the
 * CPU, not the flag (kernel_dispatch.c).
 */
bool tn_cpu_force_scalar(void);

/* Records tn_simd_init()'s forced-scalar choice for tn_cpu_force_scalar(). */
void tn_cpu_set_force_scalar(bool on);

/*
 * Print a formatted table of detected CPU features to stdout.
 * Useful for boot diagnostics and --verbose mode.
 */
void tn_cpu_features_report(const TnCpuFeatures *f);

/*
 * Return a short human-readable string for the best available SIMD tier.
 * E.g. "AVX-512 VNNI", "AVX-VNNI", "AVX-512F", "AVX2", "NEON+dotprod", "NEON", "Scalar"
 */
const char *tn_cpu_best_backend_name(const TnCpuFeatures *f);

#endif /* TN_CPU_FEATURES_H */
