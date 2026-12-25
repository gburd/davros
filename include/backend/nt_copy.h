#ifndef DAVROS_BACKEND_NT_COPY_H
#define DAVROS_BACKEND_NT_COPY_H

/*
 * backend/nt_copy: a copy of a large buffer that bypasses the destination's
 * cache lines (row 5-280). A plain memcpy of pieces under the C library's
 * non-temporal threshold (glibc's is several MB) reads each destination
 * line before writing it, so a copy moves about three bytes of DRAM traffic
 * for each byte copied; streaming stores move two. The CUDA MoE split's
 * staging fill, one host layer's experts into pinned memory (491 MB a layer
 * for Qwen3.6-35B-A3B on many threads at once), is bound by that traffic.
 *
 * dv_nt_copy(dst, src, n) copies n bytes: plain stores up to dst's first
 * 64-byte line, 64-byte streaming stores (AVX-512 where the CPU has it,
 * else AVX2) for the whole lines, plain stores for the tail. It is a copy:
 * dst ends with src's bytes exactly, as memcpy leaves them. Streaming
 * stores are weakly ordered, so the caller fences (dv_nt_fence) after its
 * last copy and before anything else reads dst: another thread, or a DMA
 * the caller starts. Other CPUs (no AVX2, not x86-64) and small copies take
 * memcpy. The form is chosen at run time (the CPU's own flags, read once),
 * so a portable build (make dist, x86-64-v2) carries the AVX2 and AVX-512
 * forms too; davros's tn_isa_cpu is not reachable here. Header-only, for
 * the device modules, which link nothing of davros (as backend/q4k_x8.h).
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Below this, the line setup costs more than the cache traffic it saves. */
#define DV_NT_COPY_MIN ((size_t)1 << 16)

/* shortcut: not under MSVC's ABI (cl, clang-cl), whose runtime may lack the
 * __cpu_model that __builtin_cpu_supports reads; such builds take memcpy.
 * Use the CPUID intrinsic there when a Windows host measures the fill. */
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>

/* Whether TN_CPU_DISABLE (core/isa_check.h's test switch) names feature
 * (lower case, as "avx512f"): the main binary's kernels step down for it,
 * and so does this copy. */
static inline int dv_nt_disabled(const char *feature) {
    const char *e = getenv("TN_CPU_DISABLE");
    const size_t n = strlen(feature);
    while (e && *e) {
        size_t k = 0;
        while (k < n && e[k] && (e[k] | 0x20) == feature[k]) k++;
        if (k == n && (e[k] == ',' || e[k] == '\0')) return 1;
        while (*e && *e != ',') e++;
        if (*e == ',') e++;
    }
    return 0;
}

/* 2: AVX-512F, 1: AVX2, 0: neither (memcpy), read from the CPU once (gcc's
 * and clang's flags include the OS's saving of the wide registers). */
static inline int dv_nt_level(void) {
    static int level = -1;
    if (level < 0) {
        __builtin_cpu_init();
        const int avx2 = __builtin_cpu_supports("avx2") && !dv_nt_disabled("avx2");
        level = avx2 && __builtin_cpu_supports("avx512f") && !dv_nt_disabled("avx512f") ? 2
                : avx2                                                                ? 1
                                                                                      : 0;
    }
    return level;
}

__attribute__((target("avx2"))) static inline void dv_nt_lines_avx2(unsigned char *d,
                                                                    const unsigned char *s,
                                                                    size_t lines) {
    for (size_t k = 0; k < lines; k++, d += 64, s += 64) {
        const __m256i a = _mm256_loadu_si256((const __m256i *)(const void *)s);
        const __m256i b = _mm256_loadu_si256((const __m256i *)(const void *)(s + 32));
        _mm256_stream_si256((__m256i *)(void *)d, a);
        _mm256_stream_si256((__m256i *)(void *)(d + 32), b);
    }
}

__attribute__((target("avx512f"))) static inline void dv_nt_lines_avx512(unsigned char *d,
                                                                         const unsigned char *s,
                                                                         size_t lines) {
    for (size_t k = 0; k < lines; k++, d += 64, s += 64)
        _mm512_stream_si512((void *)d, _mm512_loadu_si512((const void *)s));
}

/* dv_nt_copy at a given form (2, 1 or 0, at most dv_nt_level()), for tests. */
static inline void dv_nt_copy_at(int level, void *dst, const void *src, size_t n) {
    if (n < DV_NT_COPY_MIN) level = 0;
    if (!level) {
        memcpy(dst, src, n);
        return;
    }
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    /* The head, up to dst's first whole line; then the lines; then the tail. */
    const size_t head = (64 - ((uintptr_t)d & 63)) & 63;
    memcpy(d, s, head);
    const size_t lines = (n - head) / 64;
    if (level == 2) dv_nt_lines_avx512(d + head, s + head, lines);
    else dv_nt_lines_avx2(d + head, s + head, lines);
    const size_t done = head + lines * 64;
    memcpy(d + done, s + done, n - done);
}

static inline void dv_nt_copy(void *dst, const void *src, size_t n) {
    dv_nt_copy_at(dv_nt_level(), dst, src, n);
}

/* Orders this thread's streaming stores before its later stores (an
 * xtc_par join's signal), so dst is complete for whoever reads it next. */
static inline void dv_nt_fence(void) {
    if (dv_nt_level()) _mm_sfence();
}

#else
static inline int dv_nt_level(void) { return 0; }
static inline void dv_nt_copy_at(int level, void *dst, const void *src, size_t n) {
    (void)level;
    memcpy(dst, src, n);
}
static inline void dv_nt_copy(void *dst, const void *src, size_t n) { memcpy(dst, src, n); }
static inline void dv_nt_fence(void) {}
#endif

/* The copy dv_nt_copy takes on this CPU, for a log line. */
static inline const char *dv_nt_kind(void) {
    const int level = dv_nt_level();
    return level == 2   ? "AVX-512 streaming stores"
           : level == 1 ? "AVX2 streaming stores"
                        : "memcpy";
}

#endif /* DAVROS_BACKEND_NT_COPY_H */
