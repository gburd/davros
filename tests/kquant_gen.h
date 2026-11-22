#ifndef DAVROS_TESTS_KQUANT_GEN_H
#define DAVROS_TESTS_KQUANT_GEN_H

/* The inputs of tests/test_kquant.c and tools/kquant_golden.c: trial t of
 * nrow x n weights (Gaussian, outliers, zero blocks, all positive, tiny,
 * skewed) and n importance weights. */
static unsigned long long kqt_rng;
static double kqt_urand(void) {
    kqt_rng ^= kqt_rng << 13; kqt_rng ^= kqt_rng >> 7; kqt_rng ^= kqt_rng << 17;
    return (double)(kqt_rng >> 11) * (1.0 / 9007199254740992.0);
}
/* Irwin-Hall: near-Gaussian with no libm call, so every host makes the same bits. */
static float kqt_gauss(void) {
    double s = kqt_urand() + kqt_urand() + kqt_urand() + kqt_urand();
    return (float)((s - 2.0) * 1.7320508075688772);
}
static void kqt_fill(int trial, float *x, int nrow, int n, float *qw) {
    kqt_rng = 88172645463325252ull + (unsigned long long)trial;
    for (int i = 0; i < nrow * n; i++) {
        float g = kqt_gauss() * 0.02f;
        if (trial == 1 && i % 97 == 0) g *= 40.f;
        if (trial == 2 && (i / 32) % 7 == 0) g = 0.f;
        if (trial == 3) g = fabsf(g);
        if (trial == 4 && (i / 16) % 5 == 0) g = 1e-20f * g;
        if (trial == 5 && i % 3 == 0) g = -fabsf(g) * 3;
        x[i] = g;
    }
    for (int j = 0; j < n; j++)
        qw[j] = (float)(kqt_urand() * kqt_urand() * 10 + (trial == 2 && j % 50 == 0 ? 0 : 1e-3));
}

#endif
