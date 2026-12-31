#ifndef DAVROS_CORE_X86_CPUID_H
#define DAVROS_CORE_X86_CPUID_H

/*
 * core/x86_cpuid: CPUID and XCR0 for x86 hosts on every compiler.
 *
 * gcc and clang have <cpuid.h> (__get_cpuid, __get_cpuid_count) and accept
 * the xgetbv bytes as inline asm. MSVC has neither: it has __cpuidex and
 * _xgetbv in <intrin.h>, and no inline asm on x64. This header gives both the
 * gcc names, with gcc's contract (0 when the leaf is above the CPU's maximum
 * of its range, basic or extended), and tn_read_xcr0(). Include only when TN_ARCH_X86.
 */

#if defined(_MSC_VER)
#include <intrin.h>

static __inline int tn__cpuid_count(unsigned leaf, unsigned sub, unsigned *a, unsigned *b,
                                    unsigned *c, unsigned *d) {
    int r[4];
    __cpuid(r, (int)(leaf & 0x80000000u));
    if ((unsigned)r[0] < leaf) return 0;
    __cpuidex(r, (int)leaf, (int)sub);
    *a = (unsigned)r[0]; *b = (unsigned)r[1]; *c = (unsigned)r[2]; *d = (unsigned)r[3];
    return 1;
}
#define __get_cpuid_count(leaf, sub, a, b, c, d) tn__cpuid_count((leaf), (sub), (a), (b), (c), (d))
#define __get_cpuid(leaf, a, b, c, d) tn__cpuid_count((leaf), 0, (a), (b), (c), (d))

/* XCR0: which register state the OS saves on a context switch. */
static __inline unsigned long long tn_read_xcr0(void) { return _xgetbv(0); }

#else
#include <cpuid.h>

/* XCR0 via xgetbv (encoded as bytes: the mnemonic needs -mxsave). */
static inline unsigned long long tn_read_xcr0(void) {
    unsigned int lo, hi;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((unsigned long long)hi << 32) | lo;
}
#endif

#endif /* DAVROS_CORE_X86_CPUID_H */
