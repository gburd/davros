/* _DEFAULT_SOURCE for syscall() (riscv_hwprobe) under strict -std=c99 on glibc. */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "math/cpu_features.h"
#include "core/platform.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "core/isa_check.h"

/* ── x86-64 CPUID detection ───────────────────────────────────────────────── */
#if TN_ARCH_X86
#include "core/x86_cpuid.h"

/*
 * CPUID leaf/sub-leaf/register/bit positions for each feature:
 *
 * Leaf 1, ECX:
 *   [28] AVX
 *
 * Leaf 7, sub-leaf 0, EBX:
 *   [5]  AVX2
 *   [16] AVX-512F
 *   [30] AVX-512BW
 *
 * Leaf 7, sub-leaf 0, ECX:
 *   [11] AVX-512VNNI
 *   [1]  AVX-512VBMI
 *
 * Leaf 7, sub-leaf 0, EDX:
 *   [23] AVX-512FP16
 *
 * Leaf 7, sub-leaf 1, EAX:
 *   [4]  AVX-VNNI  (256-bit VNNI without AVX-512 — Alder Lake+, Zen3+)
 *   [5]  AVX-512BF16
 */
static void detect_x86(TnCpuFeatures *f) {
    unsigned int eax, ebx, ecx, edx;

    /* CPUID reports what the CPU has; XCR0 reports which register state the
     * OS saves on context switch. AVX needs XMM+YMM (bits 1-2), AVX-512 also
     * opmask+ZMM (bits 5-7); without them the instructions fault. */
    int os_avx = 0, os_avx512 = 0;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) && ((ecx >> 27) & 1) && ((ecx >> 28) & 1)) {
        unsigned long long xcr0 = tn_read_xcr0();
        os_avx    = (xcr0 & 0x06) == 0x06;
        os_avx512 = os_avx && (xcr0 & 0xe0) == 0xe0;
    }

    /* Leaf 7, sub-leaf 0 — extended features */
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        f->avx2        = os_avx    && ((ebx >> 5)  & 1);
        f->avx512f     = os_avx512 && ((ebx >> 16) & 1);
        f->avx512bw    = os_avx512 && ((ebx >> 30) & 1);
        f->avx512vnni  = os_avx512 && ((ecx >> 11) & 1);
        f->avx512vbmi  = os_avx512 && ((ecx >> 1)  & 1);
        f->avx512fp16  = os_avx512 && ((edx >> 23) & 1);
    }

    /* Leaf 7, sub-leaf 1 — additional extended features */
    if (__get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx)) {
        f->avx_vnni    = os_avx    && ((eax >> 4) & 1);
        f->avx512bf16  = os_avx512 && ((eax >> 5) & 1);
    }
}

/* Each flag says a kernel set may run, so it needs every feature that set
 * was compiled with: the AVX2 kernels are built with -mavx2 -mfma -mf16c,
 * the AVX-512 ones also with -mavx512{f,bw,vl,dq} (Knights Landing has F
 * without the rest).  tn_isa_cpu() also drops what TN_CPU_DISABLE names. */
static void apply_isa_mask(TnCpuFeatures *f) {
    const uint32_t isa = tn_isa_cpu();
    const uint32_t avx2_set = TN_ISA_AVX2 | TN_ISA_FMA | TN_ISA_F16C;
    const uint32_t avx512_set = TN_ISA_AVX512F | TN_ISA_AVX512BW | TN_ISA_AVX512VL |
                                TN_ISA_AVX512DQ;
    f->avx2 = f->avx2 && (isa & avx2_set) == avx2_set;
    f->avx512f = f->avx512f && f->avx2 && (isa & avx512_set) == avx512_set;
    f->avx512bw = f->avx512bw && f->avx512f;
    f->avx512vnni = f->avx512vnni && f->avx512f && (isa & TN_ISA_AVX512VNNI);
    f->avx512vbmi = f->avx512vbmi && f->avx512f && (isa & TN_ISA_AVX512VBMI);
    f->avx512bf16 = f->avx512bf16 && f->avx512f && (isa & TN_ISA_AVX512BF16);
    f->avx512fp16 = f->avx512fp16 && f->avx512f && (isa & TN_ISA_AVX512FP16);
    f->avx_vnni = f->avx_vnni && f->avx2 && (isa & TN_ISA_AVXVNNI);
    f->avx_f16c = (isa & (TN_ISA_AVX | TN_ISA_F16C)) == (TN_ISA_AVX | TN_ISA_F16C);
}

/* The portable build has VNNI kernels (per-file flags and target attributes)
 * though this file is compiled at the baseline, so it carries the VNNI probe
 * under a target attribute. */
#if TN_HAS_AVX512VNNI || defined(TN_FORCE_DISPATCH_ALL)
#  define CPUF_VNNI_PROBE 1
#else
#  define CPUF_VNNI_PROBE 0
#endif

#if TN_HAS_AVX512VBMI || CPUF_VNNI_PROBE
#include <signal.h>
#include <setjmp.h>
#include <immintrin.h>
#endif

#if TN_HAS_AVX512VBMI
static sigjmp_buf g_vbmi_test_jmpbuf;

static void vbmi_test_sigill_handler(int sig) {
    (void)sig;
    siglongjmp(g_vbmi_test_jmpbuf, 1);
}

/*
 * CPUID can lie in virtualized environments: a hypervisor can advertise a
 * feature bit that the underlying execution unit cannot actually retire.
 * Confirmed empirically on a Firecracker microVM host where CPUID leaf 7
 * ECX bit 1 (AVX-512VBMI) reads 1 — matching this build's own compile-time
 * `-march=native` detection — but real execution of vpermb/vpermi2b faults
 * with SIGILL (see docs/ai/mistakes.md). Execute one real VBMI instruction
 * under a SIGILL trap to verify actual usability before any caller trusts
 * the CPUID-reported bit; this only runs once, at startup, when the raw
 * CPUID probe above already said VBMI is present.
 */
static bool verify_avx512vbmi_executable(void) {
    struct sigaction sa, old_sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = vbmi_test_sigill_handler;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGILL, &sa, &old_sa) != 0) return true; /* can't test; trust CPUID */

    bool ok = true;
    if (sigsetjmp(g_vbmi_test_jmpbuf, 1) == 0) {
        __m512i idx  = _mm512_set1_epi8(0);
        __m512i data = _mm512_set1_epi8((char)0x5A);
        __m512i res  = _mm512_permutexvar_epi8(idx, data);
        int8_t buf[64];
        _mm512_storeu_si512((void *)buf, res);
        if (buf[0] != 0x5A) ok = false; /* correctness, not just "didn't crash" */
    } else {
        ok = false;
    }
    sigaction(SIGILL, &old_sa, NULL);
    return ok;
}
#endif /* TN_HAS_AVX512VBMI */

#if CPUF_VNNI_PROBE
static sigjmp_buf g_vnni_test_jmpbuf;

static void vnni_test_sigill_handler(int sig) {
    (void)sig;
    siglongjmp(g_vnni_test_jmpbuf, 1);
}

/*
 * Same CPUID-lies-in-virtualization class of bug as
 * verify_avx512vbmi_executable() above (see docs/ai/mistakes.md,
 * 2026-07-16 entry) — confirmed independently for AVX-512VNNI on this
 * project's own sandboxed dev host: CPUID leaf 7 ECX bit 11 reads 1 and
 * `-march=native` sets `TN_HAS_AVX512VNNI=1`, but a gcc-compiled
 * `vpdpbusds` (matmul_q2_0_vnni.c's `_mm512_dpbusds_epi32`) reproducibly
 * faults with SIGILL on this host (clang-compiled code happens not to
 * trigger it — almost certainly differing register/instruction scheduling
 * around the same faulting opcode, not a difference in HOST capability, so
 * this cannot be trusted as "clang is safe, gcc isn't"). Execute one real
 * VNNI dot-product instruction under a SIGILL trap, same pattern as the
 * VBMI check, before any caller trusts the CPUID-reported bit.
 */
__attribute__((target("avx512f,avx512vnni")))
static bool verify_avx512vnni_executable(void) {
    struct sigaction sa, old_sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = vnni_test_sigill_handler;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGILL, &sa, &old_sa) != 0) return true; /* can't test; trust CPUID */

    bool ok = true;
    if (sigsetjmp(g_vnni_test_jmpbuf, 1) == 0) {
        __m512i acc = _mm512_setzero_si512();
        __m512i a   = _mm512_set1_epi8(1);
        __m512i b   = _mm512_set1_epi8(1);
        acc = _mm512_dpbusds_epi32(acc, a, b);
        int32_t buf[16];
        _mm512_storeu_si512((void *)buf, acc);
        /* vpdpbusd sums the FOUR adjacent u8*s8 products of each 32-bit
         * lane: 1*1*4 = 4. (2026-10-21: this compared against 64, so the
         * check failed on every VNNI host and silently disabled every
         * runtime-gated VNNI kernel — see mistakes.md.) */
        if (buf[0] != 4) ok = false;
    } else {
        ok = false;
    }
    sigaction(SIGILL, &old_sa, NULL);
    return ok;
}
#endif /* CPUF_VNNI_PROBE */
#endif /* TN_ARCH_X86 */

/* ── ARM feature detection ────────────────────────────────────────────────── */
#if TN_ARCH_ARM

#if TN_POSIX && !TN_APPLE
#include <sys/auxv.h>
#include <asm/hwcap.h>

/* HWCAP bit positions — from <asm/hwcap.h> on Linux ARM64 */
#ifndef HWCAP_ASIMDDP
    #define HWCAP_ASIMDDP (1 << 20)  /* SDOT/UDOT dotprod */
#endif
#ifndef HWCAP_SVE
    #define HWCAP_SVE     (1 << 22)
#endif
#ifndef HWCAP2_SVE2
    #define HWCAP2_SVE2   (1 << 1)
#endif
#ifndef HWCAP2_BF16
    #define HWCAP2_BF16   (1 << 14)
#endif
#ifndef HWCAP2_I8MM
    #define HWCAP2_I8MM   (1 << 13)
#endif

static void detect_arm_linux(TnCpuFeatures *f) {
    unsigned long hwcap  = getauxval(AT_HWCAP);
    unsigned long hwcap2 = getauxval(AT_HWCAP2);

    f->neon        = true;  /* mandatory on AArch64 */
    f->arm_dotprod = (hwcap & HWCAP_ASIMDDP) != 0;
    f->arm_sve2    = (hwcap2 & HWCAP2_SVE2)  != 0;
    f->arm_bf16    = (hwcap2 & HWCAP2_BF16)  != 0;
    f->arm_i8mm    = (hwcap2 & HWCAP2_I8MM)  != 0;
}
#endif /* TN_POSIX && !TN_APPLE */

#if TN_APPLE
#include <sys/sysctl.h>

static bool sysctl_bool(const char *name) {
    int val = 0;
    size_t sz = sizeof(val);
    return sysctlbyname(name, &val, &sz, NULL, 0) == 0 && val != 0;
}

static void detect_arm_apple(TnCpuFeatures *f) {
    f->neon          = true;   /* baseline on all Apple Silicon */
    f->apple_silicon = true;
    f->arm_dotprod   = sysctl_bool("hw.optional.arm.FEAT_DotProd");
    f->arm_sve2      = false;  /* Apple does not expose SVE2 */
    f->arm_bf16      = sysctl_bool("hw.optional.arm.FEAT_BF16");
    f->arm_i8mm      = sysctl_bool("hw.optional.arm.FEAT_I8MM");
}
#endif /* TN_APPLE */

#if TN_WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifndef PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
#define PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE 43
#endif
#ifndef PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE
#define PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE 66   /* as llama.cpp ggml-feats.h defines it */
#endif

static void detect_arm_windows(TnCpuFeatures *f) {
    f->neon        = true;   /* mandatory on ARM64 */
    f->arm_dotprod = IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE) != 0;
    f->arm_i8mm    = IsProcessorFeaturePresent(PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE) != 0;
}
#endif /* TN_WIN32 */

#endif /* TN_ARCH_ARM */

/* ── RISC-V feature detection ─────────────────────────────────────────────── */
#if TN_ARCH_RISCV && defined(__linux__)
#include <sys/auxv.h>
#include <sys/syscall.h>
#include <unistd.h>
#if defined(__NR_riscv_hwprobe)
#include <asm/hwprobe.h>
#endif

/* riscv_hwprobe (Linux 6.4+) names the vector extensions; without it the V
 * bit of AT_HWCAP still says whether the kernel enabled vectors. */
static void detect_riscv_linux(TnCpuFeatures *f) {
    f->rvv = (getauxval(AT_HWCAP) & (1UL << ('V' - 'A'))) != 0;
#if defined(__NR_riscv_hwprobe) && defined(RISCV_HWPROBE_EXT_ZVFHMIN)
    struct riscv_hwprobe p = { .key = RISCV_HWPROBE_KEY_IMA_EXT_0, .value = 0 };
    if (syscall(__NR_riscv_hwprobe, &p, 1, 0, NULL, 0) == 0 && p.key >= 0) {
        f->rvv = (p.value & RISCV_HWPROBE_IMA_V) != 0;
        f->rvv_zvfhmin = f->rvv && (p.value & RISCV_HWPROBE_EXT_ZVFHMIN) != 0;
    }
#endif
}
#endif /* TN_ARCH_RISCV && __linux__ */

#if TN_ARCH_RISCV && defined(__FreeBSD__)
#include <sys/auxv.h>

/* FreeBSD sets bit 'v' - 'a' of AT_HWCAP (HWCAP_ISA_V) when the kernel
 * found V in the CPU's ISA string and saves the vector state of its
 * threads: main since 2026-06-24 (riscv/vector.c); FreeBSD 15 and older
 * never set it, so they run the scalar kernels.  It names no Zvf*
 * extension, so the F16 kernel (Zvfhmin) stays off there. */
static void detect_riscv_freebsd(TnCpuFeatures *f) {
    unsigned long hwcap = 0;
    if (elf_aux_info(AT_HWCAP, &hwcap, sizeof(hwcap)) == 0)
        f->rvv = (hwcap & (1UL << ('v' - 'a'))) != 0;
}
#endif /* TN_ARCH_RISCV && __FreeBSD__ */

/* ── Cached result ────────────────────────────────────────────────────────── */
static TnCpuFeatures  g_features;
static atomic_int     g_detected;
static pthread_once_t g_detect_once = PTHREAD_ONCE_INIT;

/* Fills g_features. Under the once: any thread may make the first call (a
 * test or an embedder that runs no tn_simd_init() first), and a second
 * caller must not read the struct while the first fills it. */
static void detect_once(void) {
    memset(&g_features, 0, sizeof(g_features));

#if TN_ARCH_X86
    detect_x86(&g_features);
#if TN_HAS_AVX512VBMI
    /* CPUID-reported support isn't sufficient on some virtualized hosts —
     * verify the instruction actually executes before trusting the bit
     * anywhere else in the engine (see verify_avx512vbmi_executable). */
    if (g_features.avx512vbmi && !verify_avx512vbmi_executable()) {
        g_features.avx512vbmi = false;
    }
#endif
#if CPUF_VNNI_PROBE
    /* Same verified-execution safety net as VBMI above — see
     * verify_avx512vnni_executable(). */
    if (g_features.avx512vnni && !verify_avx512vnni_executable()) {
        g_features.avx512vnni = false;
    }
#endif
    apply_isa_mask(&g_features);
#endif

#if TN_ARCH_ARM
#  if TN_APPLE
    detect_arm_apple(&g_features);
#  elif TN_POSIX
    detect_arm_linux(&g_features);
#  elif TN_WIN32
    detect_arm_windows(&g_features);
#  endif
    if (tn_isa_disabled() & TN_ISA_DOTPROD) g_features.arm_dotprod = false;
#endif

#if TN_ARCH_RISCV && defined(__linux__)
    detect_riscv_linux(&g_features);
#elif TN_ARCH_RISCV && defined(__FreeBSD__)
    detect_riscv_freebsd(&g_features);
#endif

    /* Populate best_backend name */
    const char *name = tn_cpu_best_backend_name(&g_features);
    strncpy(g_features.best_backend, name, sizeof(g_features.best_backend) - 1);
    g_features.best_backend[sizeof(g_features.best_backend) - 1] = '\0';

    atomic_store_explicit(&g_detected, 1, memory_order_release);
}

const TnCpuFeatures *tn_cpu_features_detect(void) {
    if (!atomic_load_explicit(&g_detected, memory_order_acquire))
        (void)pthread_once(&g_detect_once, detect_once);
    return &g_features;
}

/* An x86 tier is named only when the build has its kernels, as for dotprod
 * below: an MSVC /arch:AVX2 build has none above AVX2 on any CPU.  The
 * portable build compiles them per file and says so with
 * TN_FORCE_DISPATCH_ALL, as it does for simd_dispatch.c, which picks the
 * tier this name reports. */
#if defined(TN_FORCE_DISPATCH_DOTPROD)
#  define CPUF_DOTPROD_BUILT 1
#else
#  define CPUF_DOTPROD_BUILT TN_HAS_ARM_DOTPROD
#endif
#if defined(TN_FORCE_DISPATCH_ALL)
#  define CPUF_AVX512VNNI_BUILT 1
#  define CPUF_AVXVNNI_BUILT 1
#  define CPUF_AVX512_BUILT 1
#  define CPUF_AVX2_BUILT 1
#else
#  define CPUF_AVX512VNNI_BUILT TN_HAS_AVX512VNNI
#  define CPUF_AVXVNNI_BUILT TN_HAS_AVXVNNI
#  define CPUF_AVX512_BUILT TN_HAS_AVX512
#  define CPUF_AVX2_BUILT TN_HAS_AVX2
#endif

const char *tn_cpu_best_backend_name(const TnCpuFeatures *f) {
    /* x86 priority: AVX-512 VNNI > AVX-VNNI > AVX-512F > AVX2 > Scalar */
    if (f->avx512vnni && CPUF_AVX512VNNI_BUILT) return "AVX-512 VNNI";
    if (f->avx_vnni && CPUF_AVXVNNI_BUILT)      return "AVX-VNNI";
    if (f->avx512f && CPUF_AVX512_BUILT)        return "AVX-512F";
    if (f->avx2 && CPUF_AVX2_BUILT)             return "AVX2";

    /* ARM priority: DOTPROD > NEON > Scalar. The dotprod kernels exist only
     * when the compiler targets it (MSVC has no flag for it), or in the
     * portable build, which compiles them per file. */
    if (f->arm_dotprod && CPUF_DOTPROD_BUILT) return "NEON+dotprod";
    if (f->neon)        return "NEON";

    if (f->rvv)         return "RVV";

    return "Scalar";
}

/* Set by every tn_simd_init() (simd_dispatch.c), while TN_FORCE_BACKEND
 * holds the value it dispatches on: the --isolate-engine device process
 * and a calibrated pick unset the variable right after that call. */
static bool g_force_scalar;

void tn_cpu_set_force_scalar(bool on) { g_force_scalar = on; }

bool tn_cpu_force_scalar(void) { return g_force_scalar; }

/* The K-quant row dots ask once a block (matmul_kq.c), so the CPU's answer is
 * kept in a flag of its own: tn_cpu_features_detect()'s acquire load is a
 * fence on RISC-V. Relaxed is enough, because the flag is the whole answer and
 * guards no other data. The scalar choice is read at every call: a later
 * tn_simd_init() may change it. */
bool tn_cpu_use_rvv(void) {
    static atomic_int rvv = -1;
    int v = atomic_load_explicit(&rvv, memory_order_relaxed);
    if (v < 0) {
        v = tn_cpu_features_detect()->rvv;
        atomic_store_explicit(&rvv, v, memory_order_relaxed);
    }
    return v && !tn_cpu_force_scalar();
}

void tn_cpu_features_report(const TnCpuFeatures *f) {
    printf("CPU Feature Detection:\n");
#if TN_ARCH_X86
    printf("  [x86-64]\n");
    printf("  AVX2         : %s\n", f->avx2        ? "YES" : "no");
    printf("  AVX-512F     : %s\n", f->avx512f     ? "YES" : "no");
    printf("  AVX-512 BW   : %s  <-- byte/word ops, vpermt2w LUT kernel\n",
           f->avx512bw    ? "YES" : "no");
    printf("  AVX-512 VNNI : %s  <-- ternary int8 kernel (64 MACs/cycle)\n",
           f->avx512vnni  ? "YES" : "no");
    printf("  AVX-VNNI     : %s  <-- 256-bit int8 kernel (32 MACs/cycle)\n",
           f->avx_vnni    ? "YES" : "no");
    printf("  AVX-512 BF16 : %s\n", f->avx512bf16  ? "YES" : "no");
    printf("  AVX-512 FP16 : %s\n", f->avx512fp16  ? "YES" : "no");
    printf("  AVX-512 VBMI : %s\n", f->avx512vbmi  ? "YES" : "no");
#endif
#if TN_ARCH_ARM
    printf("  [ARM]\n");
    printf("  NEON         : %s\n", f->neon         ? "YES" : "no");
    printf("  Dotprod      : %s  <-- SDOT int8 kernel (ARM VNNI equiv)\n",
           f->arm_dotprod  ? "YES" : "no");
    printf("  SVE2         : %s\n", f->arm_sve2     ? "YES" : "no");
    printf("  BF16         : %s\n", f->arm_bf16     ? "YES" : "no");
    printf("  I8MM         : %s\n", f->arm_i8mm     ? "YES" : "no");
    printf("  Apple Silicon: %s\n", f->apple_silicon? "YES" : "no");
#endif
#if TN_ARCH_RISCV
    printf("  [RISC-V]\n");
    printf("  V (RVV 1.0)  : %s\n", f->rvv         ? "YES" : "no");
    printf("  Zvfhmin      : %s\n", f->rvv_zvfhmin ? "YES" : "no");
#endif
    printf("  Best backend : %s\n", tn_cpu_best_backend_name(f));
}
