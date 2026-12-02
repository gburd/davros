/*
 * core/isa_check.c: refuse to start on a CPU that lacks a feature the build
 * uses (include/core/isa_check.h).
 *
 * This file is compiled for plain x86-64 (the Makefile and CMake give it its
 * own -march), so the check runs on any 64-bit x86 CPU.  It runs as a
 * constructor, before main and before any other TU's code: main.c itself is
 * built with the build's -march and may already use the missing
 * instructions.
 */
#include "core/isa_check.h"
#include "core/platform.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Display names, one per TN_ISA_* bit in order (TN_CPU_DISABLE matches
 * them in any case, without dots). */
static const char *const k_names[TN_ISA_COUNT] = {
    "SSE3", "SSSE3", "SSE4.1", "SSE4.2", "POPCNT", "AVX", "F16C", "FMA", "BMI1", "BMI2",
    "AVX2", "AVX512F", "AVX512DQ", "AVX512CD", "AVX512BW", "AVX512VL", "AVX512VNNI",
    "AVX512VBMI", "AVX512BF16", "AVX512FP16", "AVXVNNI", "DOTPROD",
};

const char *tn_isa_names(uint32_t mask, char *buf, int cap) {
    int len = 0;
    if (cap <= 0) return buf;
    buf[0] = '\0';
    for (int i = 0; i < TN_ISA_COUNT; i++) {
        if (!(mask & (1u << i))) continue;
        int w = snprintf(buf + len, (size_t)(cap - len), "%s%s", len ? ", " : "", k_names[i]);
        if (w < 0 || w >= cap - len) break;
        len += w;
    }
    if (!len) snprintf(buf, (size_t)cap, "none");
    return buf;
}

/* Copies the name s up to its end or a comma into out, lower-case and
 * without dots ("SSE4.1" -> "sse41"); returns where it stopped. */
static const char *norm_name(const char *s, char *out, int cap) {
    int n = 0;
    for (; *s && *s != ','; s++) {
        char ch = *s;
        if (ch == '.') continue;
        if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
        if (n < cap - 1) out[n++] = ch;
    }
    out[n] = '\0';
    return s;
}

/* TN_CPU_DISABLE: comma-separated feature names, any case, with or without
 * the dot ("sse4.1", "SSE41"); unknown names are ignored. */
uint32_t tn_isa_disabled(void) {
    const char *e = getenv("TN_CPU_DISABLE");
    uint32_t m = 0;
    while (e && *e) {
        char tok[24], name[24];
        e = norm_name(e, tok, (int)sizeof(tok));
        if (*e == ',') e++;
        for (int i = 0; i < TN_ISA_COUNT; i++) {
            (void)norm_name(k_names[i], name, (int)sizeof(name));
            if (strcmp(tok, name) == 0) m |= 1u << i;
        }
    }
    return m;
}

#if TN_ARCH_X86
#include "core/x86_cpuid.h"


/* The AVX-family features need the OS to save the YMM (and for AVX-512 the
 * ZMM and opmask) registers: without that XCR0 state they fault even when
 * CPUID lists them. */
#define ISA_NEEDS_YMM (TN_ISA_AVX | TN_ISA_F16C | TN_ISA_FMA | TN_ISA_AVX2 | TN_ISA_AVXVNNI)
#define ISA_AVX512_ALL (TN_ISA_AVX512F | TN_ISA_AVX512DQ | TN_ISA_AVX512CD | TN_ISA_AVX512BW | \
                        TN_ISA_AVX512VL | TN_ISA_AVX512VNNI | TN_ISA_AVX512VBMI | \
                        TN_ISA_AVX512BF16 | TN_ISA_AVX512FP16)

static uint32_t cpuid_mask(void) {
    unsigned a, b, c, d;
    uint32_t m = 0;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return 0;
    if (c & (1u << 0)) m |= TN_ISA_SSE3;
    if (c & (1u << 9)) m |= TN_ISA_SSSE3;
    if (c & (1u << 19)) m |= TN_ISA_SSE41;
    if (c & (1u << 20)) m |= TN_ISA_SSE42;
    if (c & (1u << 23)) m |= TN_ISA_POPCNT;
    if (c & (1u << 28)) m |= TN_ISA_AVX;
    if (c & (1u << 29)) m |= TN_ISA_F16C;
    if (c & (1u << 12)) m |= TN_ISA_FMA;
    int osxsave = (c >> 27) & 1;
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
        if (b & (1u << 3)) m |= TN_ISA_BMI1;
        if (b & (1u << 8)) m |= TN_ISA_BMI2;
        if (b & (1u << 5)) m |= TN_ISA_AVX2;
        if (b & (1u << 16)) m |= TN_ISA_AVX512F;
        if (b & (1u << 17)) m |= TN_ISA_AVX512DQ;
        if (b & (1u << 28)) m |= TN_ISA_AVX512CD;
        if (b & (1u << 30)) m |= TN_ISA_AVX512BW;
        if (b & (1u << 31)) m |= TN_ISA_AVX512VL;
        if (c & (1u << 11)) m |= TN_ISA_AVX512VNNI;
        if (c & (1u << 1)) m |= TN_ISA_AVX512VBMI;
        if (d & (1u << 23)) m |= TN_ISA_AVX512FP16;
    }
    if (__get_cpuid_count(7, 1, &a, &b, &c, &d)) {
        if (a & (1u << 4)) m |= TN_ISA_AVXVNNI;
        if (a & (1u << 5)) m |= TN_ISA_AVX512BF16;
    }
    unsigned long long xcr0 = osxsave ? tn_read_xcr0() : 0;
    if ((xcr0 & 0x06) != 0x06) m &= ~(uint32_t)(ISA_NEEDS_YMM | ISA_AVX512_ALL);
    if ((xcr0 & 0xe0) != 0xe0) m &= ~(uint32_t)ISA_AVX512_ALL;
    return m;
}

uint32_t tn_isa_cpu(void) {
    uint32_t m = cpuid_mask() & ~tn_isa_disabled();
    /* A feature goes with what it extends, as a disabled one would on a
     * real CPU: no AVX, no AVX2; no AVX2, no AVX-512. */
    if (!(m & TN_ISA_AVX)) m &= ~(uint32_t)(ISA_NEEDS_YMM | ISA_AVX512_ALL);
    if (!(m & TN_ISA_AVX2)) m &= ~(uint32_t)(TN_ISA_AVXVNNI | ISA_AVX512_ALL);
    if (!(m & TN_ISA_AVX512F)) m &= ~(uint32_t)ISA_AVX512_ALL;
    return m;
}


/* x86-64-v2: the portable build's floor, so the oldest CPU davros runs on. */
#define ISA_X86_64_V2 (TN_ISA_SSE3 | TN_ISA_SSSE3 | TN_ISA_SSE41 | TN_ISA_SSE42 | TN_ISA_POPCNT)

int tn_isa_check_for(uint32_t needed, char *msg, int cap) {
    uint32_t missing = needed & ~tn_isa_cpu();
    if (!missing) return 0;
    /* A build that needs nothing above x86-64-v2 (the portable build among
     * them) has no other davros to point at. */
    const char *advice = (needed & ~(uint32_t)ISA_X86_64_V2)
        ? "Run a davros built on this CPU (make release), or the portable build (make dist, "
          "the released binary), which runs on any x86-64-v2 CPU.\n"
        : "This CPU is below x86-64-v2 (SSE4.2 and POPCNT), the oldest x86 level davros "
          "supports.\n";
    char miss[256], built[256];
    snprintf(msg, (size_t)cap,
             "davros: this CPU lacks %s, which this build of davros uses (it was built for %s).\n"
             "Stopping here: the first such instruction would end the process with SIGILL.\n%s",
             tn_isa_names(missing, miss, (int)sizeof(miss)),
             tn_isa_names(needed, built, (int)sizeof(built)), advice);
    return -1;
}

int tn_isa_check(char *msg, int cap) { return tn_isa_check_for(tn_isa_needed(), msg, cap); }

void tn_isa_require(void) {
    char msg[1024];
    if (tn_isa_check(msg, (int)sizeof(msg)) != 0) {
        fputs(msg, stderr);
        exit(1);
    }
}

/* Before main, so no code built for the missing features runs first; a
 * constructor with a priority runs before those without one.  main() calls
 * tn_isa_require() too, for compilers without constructors. */
#if defined(__GNUC__)
#if defined(__ELF__)
__attribute__((constructor(101)))
#else
__attribute__((constructor))
#endif
static void isa_check_at_start(void) { tn_isa_require(); }
#endif

#else /* !TN_ARCH_X86 */

uint32_t tn_isa_cpu(void) { return 0; }

int tn_isa_check_for(uint32_t needed, char *msg, int cap) {
    (void)needed;
    (void)msg;
    (void)cap;
    return 0;
}

int tn_isa_check(char *msg, int cap) { return tn_isa_check_for(0, msg, cap); }

void tn_isa_require(void) {}

#endif /* TN_ARCH_X86 */
