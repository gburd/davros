/*
 * rvv_vlen_check.c: every integer dot of src/math/matmul_rvv.c against a
 * plain C restatement of the scalar kernels' sums, bit for bit, and the
 * four-token dots against the one-token ones, at whatever VLEN the CPU (or
 * emulator) has (2026-11-25).
 *
 * The kernels strip-mine: one strip at VLEN 256 and above, two at VLEN
 * 128.  The unit tests run only at the host's VLEN (256 on the SpacemiT
 * X100), so this static, sanitizer-free driver covers the others under
 * qemu.  Build on a riscv64 host from the repository root:
 *
 *   gcc -std=c99 -O2 -Iinclude -march=rv64gc -c -o vc.o tools/rvv_vlen_check.c
 *   gcc -std=c99 -O2 -Iinclude -march=rv64gcv_zvfhmin -c -o rvv.o src/math/matmul_rvv.c
 *   gcc -static -o rvv_vlen_check vc.o rvv.o -lm
 *
 * and run it natively and under qemu-riscv64-static -cpu max,vlen=N for N
 * in 128, 256, 512 and 1024.  It prints a mismatch count per type and
 * exits 1 on any.  Build the driver and the kernels with the same compiler:
 * clang contracts a * b + c within a statement and gcc -std=c99 does not,
 * so a mix differs in the last bit.  Use an x86-hosted qemu: the riscv64-hosted qemu-user
 * 10.2.1 of Bianbu (Ubuntu) miscomputes e8 mf2 operations (lanes 1 to 7
 * of a vand.vi at vl 16, VLEN 256, come back 0).
 */
#include "math/matmul_rvv.h"
#include "core/f16.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { T_Q4_0, T_Q4_1, T_Q5_0, T_Q5_1, T_Q8_0, T_Q5K, T_Q3K, T_Q2K, T_Q4K, T_Q6K,
       T_Q4K_M4, T_Q6K_M4, T_COUNT };
static const char *const k_names[T_COUNT] = {
    "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q5_K", "Q3_K", "Q2_K", "Q4_K", "Q6_K",
    "Q4_K-multi4", "Q6_K-multi4"
};
static int g_bad[T_COUNT];

/* VLEN / 8, read with V enabled for this one instruction (the file is
 * built for RV64GC). */
static int vlenb(void) {
    long v;
    __asm__ volatile(".option push\n.option arch, +v\ncsrr %0, vlenb\n.option pop" : "=r"(v));
    return (int)v;
}

static unsigned g_seed = 7;
static unsigned rnd(void) {
    g_seed = g_seed * 1103515245u + 12345u;
    return g_seed >> 8;
}

static int8_t rnd_i8(void) { return (int8_t)((int)(rnd() % 255) - 127); }

static float f16_at(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    return tn_f16_to_f32(h);
}

static void put_f16(uint8_t *p, unsigned base, unsigned span) {
    const uint16_t h = (uint16_t)(base + rnd() % span);
    memcpy(p, &h, 2);
}

static int legacy_bytes(int t) {
    static const int bytes[] = { 18, 20, 22, 24, 34 };
    return bytes[t];
}

/* q8_0_act.c's scalar dot for the 32-element type t. */
static float ref_legacy(int t, const uint8_t *row, const TnQ8_0ActBlock *a, int nb) {
    const int q1 = t == T_Q4_1 || t == T_Q5_1, q5 = t == T_Q5_0 || t == T_Q5_1;
    float sum = 0.0f, mins = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * legacy_bytes(t);
        int32_t si = 0;
        if (t == T_Q8_0) {
            for (int j = 0; j < 32; j++) si += (int8_t)blk[2 + j] * a[b].qs[j];
            sum = fmaf(f16_at(blk) * a[b].d, (float)si, sum);
            continue;
        }
        uint32_t qh = 0;
        if (q5) memcpy(&qh, blk + 2 + 2 * q1, 4);
        const uint8_t *qs = blk + 2 + 2 * q1 + 4 * q5;
        const int off = q1 ? 0 : q5 ? 16 : 8;
        for (int j = 0; j < 16; j++) {
            int c0 = qs[j] & 15, c1 = qs[j] >> 4;
            if (q5) {
                c0 |= (int)((qh >> j) & 1) << 4;
                c1 |= (int)((qh >> (j + 16)) & 1) << 4;
            }
            si += (c0 - off) * a[b].qs[j] + (c1 - off) * a[b].qs[j + 16];
        }
        sum += f16_at(blk) * a[b].d * (float)si;
        if (q1) mins += f16_at(blk + 2) * a[b].s;
    }
    return q1 ? sum + mins : sum;
}

static float rvv_legacy(int t, const uint8_t *row, const TnQ8_0ActBlock *a, int nb) {
    switch (t) {
    case T_Q4_0: return tn_rvv_dot_q4_0_q8_0(row, a, nb);
    case T_Q4_1: return tn_rvv_dot_q4_1_q8_0(row, a, nb);
    case T_Q5_0: return tn_rvv_dot_q5_0_q8_0(row, a, nb);
    case T_Q5_1: return tn_rvv_dot_q5_1_q8_0(row, a, nb);
    default:     return tn_rvv_dot_q8_0_q8_0(row, a, nb);
    }
}

/* 19 blocks: two full chunks of the kernels' deferred sums and a tail. */
static void check_legacy(void) {
    enum { NB = 19 };
    static uint8_t row[NB * 34];
    static TnQ8_0ActBlock a[NB];
    for (int it = 0; it < 50; it++) {
        for (size_t i = 0; i < sizeof row; i++) row[i] = (uint8_t)rnd();
        for (int b = 0; b < NB; b++) {
            int s = 0;
            a[b].d = (float)(rnd() % 1000 + 1) * 1e-4f;
            for (int j = 0; j < 32; j++) {
                a[b].qs[j] = rnd_i8();
                s += a[b].qs[j];
            }
            a[b].s = a[b].d * (float)s;
        }
        for (int t = T_Q4_0; t <= T_Q8_0; t++) {
            for (int b = 0; b < NB; b++) {
                uint8_t *blk = row + (size_t)b * legacy_bytes(t);
                put_f16(blk, 0x1C00, 0x0C00);
                if (t == T_Q4_1 || t == T_Q5_1) put_f16(blk + 2, 0x9C00, 0x0400);
            }
            const float want = ref_legacy(t, row, a, NB), got = rvv_legacy(t, row, a, NB);
            if (memcmp(&want, &got, sizeof want) != 0) g_bad[t]++;
        }
    }
}

/* matmul_kq.c's scalar block sums. */
static int32_t ref_q5k_block(const uint8_t *qh, const uint8_t *qs, const uint8_t *sc,
                             const int8_t *a) {
    int32_t sum = 0;
    for (int g = 0; g < 4; g++)
        for (int i = 0; i < 32; i++) {
            const int lo = (qs[32 * g + i] & 15) | (((qh[i] >> (2 * g)) & 1) << 4);
            const int hi = (qs[32 * g + i] >> 4) | (((qh[i] >> (2 * g + 1)) & 1) << 4);
            sum += sc[2 * g] * lo * a[64 * g + i] + sc[2 * g + 1] * hi * a[64 * g + 32 + i];
        }
    return sum;
}

static int32_t ref_q2plane_block(const uint8_t *qs, const uint8_t *hm, const int *s,
                                 const int8_t *a) {
    int32_t sum = 0;
    for (int h = 0; h < 2; h++)
        for (int j = 0; j < 4; j++)
            for (int i = 0; i < 32; i++) {
                int u = (qs[32 * h + i] >> (2 * j)) & 3;
                if (hm) u |= ((hm[i] >> (4 * h + j)) & 1) << 2;
                sum += s[8 * h + 2 * j + i / 16] * u * a[128 * h + 32 * j + i];
            }
    return sum;
}

static void check_kq_blocks(void) {
    for (int it = 0; it < 100; it++) {
        uint8_t qh[32], qs[128], sc[8];
        int8_t a[256];
        int s[16];
        for (int i = 0; i < 32; i++) qh[i] = (uint8_t)rnd();
        for (int i = 0; i < 128; i++) qs[i] = (uint8_t)rnd();
        for (int i = 0; i < 8; i++) sc[i] = (uint8_t)(rnd() % 64);
        for (int i = 0; i < 16; i++) s[i] = (int)(rnd() % 64) - 32;
        for (int i = 0; i < 256; i++) a[i] = rnd_i8();
        if (tn_rvv_q5k_block_dot(qh, qs, sc, a) != ref_q5k_block(qh, qs, sc, a)) g_bad[T_Q5K]++;
        if (tn_rvv_q2k_block_dot(qs, s, a) != ref_q2plane_block(qs, NULL, s, a)) g_bad[T_Q2K]++;
    }
}

/* matmul_q4k.c's scalar row dot, its float update kept in one statement
 * as there (clang contracts within a statement; a split would differ). */
static float ref_q4k_row(const uint8_t *row, const TnQ8KActBlock *acts, int nb) {
    float dot = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 144;
        const TnQ8KActBlock *act = acts + b;
        const float d_a = act->d;
        if (d_a == 0.0f) continue;
        uint8_t sc[8], mn[8];
        const uint8_t *p = blk + 4;
        for (int j = 0; j < 4; j++) {
            sc[j] = p[j] & 63;
            mn[j] = p[j + 4] & 63;
            sc[j + 4] = (uint8_t)((p[j + 8] & 15) | ((p[j] >> 6) << 4));
            mn[j + 4] = (uint8_t)((p[j + 8] >> 4) | ((p[j + 4] >> 6) << 4));
        }
        int32_t int_dot = 0, int_min = 0;
        for (int g = 0; g < 4; g++) {
            int32_t lo = 0, hi = 0;
            for (int l = 0; l < 32; l++) {
                lo += (blk[16 + 32 * g + l] & 15) * act->qs[64 * g + l];
                hi += (blk[16 + 32 * g + l] >> 4) * act->qs[64 * g + 32 + l];
            }
            int_dot += sc[2 * g] * lo + sc[2 * g + 1] * hi;
        }
        for (int j = 0; j < 8; j++)
            int_min += mn[j] * (act->bsums[2 * j] + act->bsums[2 * j + 1]);
        uint16_t h0, h1;
        memcpy(&h0, blk, 2);
        memcpy(&h1, blk + 2, 2);
        const float d_w = (h0 & 0x7fff) ? tn_f16_to_f32(h0) : 0.0f;
        const float dmin_w = (h1 & 0x7fff) ? tn_f16_to_f32(h1) : 0.0f;
        dot += d_a * (d_w * (float)int_dot - dmin_w * (float)int_min);
    }
    return dot;
}

/* matmul_q6k.c's tn_dot_q6k_row_q8k_scalar. */
static float ref_q6k_row(const uint8_t *row, const TnQ8KActBlock *acts, int nb) {
    float dot = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 210;
        int32_t isum = 0;
        for (int h = 0; h < 2; h++)
            for (int g = 0; g < 8; g++) {
                const int part = g / 2, base = (g % 2) * 16;
                int32_t t = 0;
                for (int k = 0; k < 16; k++) {
                    const int l = base + k;
                    int low = (part & 1) ? blk[64 * h + l + 32] : blk[64 * h + l];
                    low = part >= 2 ? low >> 4 : low & 15;
                    const int hb = (blk[128 + 32 * h + l] >> (2 * part)) & 3;
                    t += ((low | (hb << 4)) - 32) * acts[b].qs[128 * h + 32 * part + l];
                }
                isum += t * (int8_t)blk[192 + 8 * h + 2 * part + (g % 2)];
            }
        dot += f16_at(blk + 208) * acts[b].d * (float)isum;
    }
    return dot;
}

/* matmul_kq.c's tn_dot_q3k_row_q8k (its scalar form): the scales decoded
 * one at a time, the codes 0..7 and the -4 taken off as 4 * bsums. */
static float ref_q3k_row(const uint8_t *row, const TnQ8KActBlock *acts, int nb) {
    float dot = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 110, *p = blk + 96;
        int s[16];
        int32_t bias = 0;
        for (int j = 0; j < 16; j++) {
            const int lo = j < 8 ? (p[j] & 15) : (p[j - 8] >> 4);
            s[j] = (lo | (((p[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) - 32;
            bias += s[j] * acts[b].bsums[j];
        }
        const int32_t int_dot = ref_q2plane_block(blk + 32, blk, s, acts[b].qs) - 4 * bias;
        dot += f16_at(blk + 108) * acts[b].d * (float)int_dot;
    }
    return dot;
}

/* Rows of 3 blocks; one activation block has scale 0 (Q4_K skips it). */
static void check_q4k_q6k_q3k(void) {
    enum { KB = 11 };   /* past one RVV_CHUNK of eight blocks */
    static uint8_t r4[KB * 144], r6[KB * 210], r3[KB * 110];
    static TnQ8KActBlock act[KB];
    for (int it = 0; it < 30; it++) {
        for (size_t i = 0; i < sizeof r4; i++) r4[i] = (uint8_t)rnd();
        for (size_t i = 0; i < sizeof r6; i++) r6[i] = (uint8_t)rnd();
        for (size_t i = 0; i < sizeof r3; i++) r3[i] = (uint8_t)rnd();
        for (int b = 0; b < KB; b++) {
            put_f16(r4 + b * 144, 0x1000, 0x0800);
            put_f16(r4 + b * 144 + 2, 0x1000, 0x0800);
            put_f16(r6 + b * 210 + 208, 0x1C00, 0x0800);
            put_f16(r3 + b * 110 + 108, 0x1C00, 0x0800);
            act[b].d = it == 3 && b == 1 ? 0.0f : (float)(rnd() % 1000 + 1) * 1e-4f;
            for (int i = 0; i < 256; i++) act[b].qs[i] = rnd_i8();
            for (int j = 0; j < 16; j++) {
                int t = 0;
                for (int i = 0; i < 16; i++) t += act[b].qs[16 * j + i];
                act[b].bsums[j] = (int16_t)t;
            }
        }
        const float w4 = ref_q4k_row(r4, act, KB), w6 = ref_q6k_row(r6, act, KB);
        const float g4 = tn_rvv_dot_q4k_q8k(r4, act, KB), g6 = tn_rvv_dot_q6k_q8k(r6, act, KB);
        if (memcmp(&g4, &w4, sizeof w4) != 0) g_bad[T_Q4K]++;
        if (memcmp(&g6, &w6, sizeof w6) != 0) g_bad[T_Q6K]++;
        const float w3 = ref_q3k_row(r3, act, KB), g3 = tn_rvv_dot_q3k_q8k(r3, act, KB);
        if (memcmp(&g3, &w3, sizeof w3) != 0) g_bad[T_Q3K]++;
    }
}

/* The four-token dots against the one-token RVV dots (checked above), bit
 * for bit: 1..4 tokens, rows of 1..11 blocks so a row ends anywhere in its
 * first or second 8-block chunk, and each token with a zero-scale block of
 * its own (blocks 1, 4, 9 and 10: the skip is per token and per block). */
static void check_multi4(void) {
    enum { KB = 11 };
    static uint8_t r4[KB * 144], r6[KB * 210];
    static TnQ8KActBlock act[4][KB];
    for (int it = 0; it < 10; it++) {
        for (size_t i = 0; i < sizeof r4; i++) r4[i] = (uint8_t)rnd();
        for (size_t i = 0; i < sizeof r6; i++) r6[i] = (uint8_t)rnd();
        for (int b = 0; b < KB; b++) {
            put_f16(r4 + b * 144, 0x1000, 0x0800);
            put_f16(r4 + b * 144 + 2, 0x1000, 0x0800);
            put_f16(r6 + b * 210 + 208, 0x1C00, 0x0800);
        }
        for (int t = 0; t < 4; t++)
            for (int b = 0; b < KB; b++) {
                static const int zero_at[4] = { 1, 4, 9, 10 };
                TnQ8KActBlock *a = &act[t][b];
                a->d = b == zero_at[t] ? 0.0f : (float)(rnd() % 1000 + 1) * 1e-4f;
                for (int i = 0; i < 256; i++) a->qs[i] = rnd_i8();
                for (int j = 0; j < 16; j++) {
                    int sum = 0;
                    for (int i = 0; i < 16; i++) sum += a->qs[16 * j + i];
                    a->bsums[j] = (int16_t)sum;
                }
            }
        const TnQ8KActBlock *ap[4] = { act[0], act[1], act[2], act[3] };
        for (int nt = 1; nt <= 4; nt++)
            for (int nb = 1; nb <= KB; nb++) {
                float m4[4], m6[4];
                tn_rvv_dot_q4k_q8k_multi4(r4, ap, nt, nb, m4);
                tn_rvv_dot_q6k_q8k_multi4(r6, ap, nt, nb, m6);
                for (int t = 0; t < nt; t++) {
                    const float s4 = tn_rvv_dot_q4k_q8k(r4, ap[t], nb);
                    const float s6 = tn_rvv_dot_q6k_q8k(r6, ap[t], nb);
                    if (memcmp(&s4, &m4[t], sizeof s4) != 0) g_bad[T_Q4K_M4]++;
                    if (memcmp(&s6, &m6[t], sizeof s6) != 0) g_bad[T_Q6K_M4]++;
                }
            }
    }
}

int main(void) {
    check_legacy();
    check_kq_blocks();
    check_q4k_q6k_q3k();
    check_multi4();
    int total = 0;
    printf("VLEN %d:", 8 * vlenb());
    for (int t = 0; t < T_COUNT; t++) {
        printf(" %s %d", k_names[t], g_bad[t]);
        total += g_bad[t];
    }
    printf(" -> %s\n", total ? "FAIL" : "ok");
    return total != 0;
}
