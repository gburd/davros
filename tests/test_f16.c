/*
 * tests/test_f16.c — tn_f16_to_f32 (core/f16.h) for all 65536 halves against
 * the definition: (-1)^s * 2^(e-15) * (1 + m/1024), subnormals 2^-14 * m/1024
 * (2026-11-11: ten private copies got subnormals wrong; Qwen2.5 Q8_0 files
 * have thousands of subnormal block scales).
 */
#include "test_harness.h"
#include "core/f16.h"

#include <math.h>
#include <stdio.h>

int main(void) {
    int bad = 0, sub = 0;
    for (uint32_t h = 0; h < 65536u; h++) {
        uint32_t s = h >> 15, e = (h >> 10) & 31u, m = h & 1023u;
        float got = tn_f16_to_f32((uint16_t)h);
        if (e == 31) {
            if (m ? !isnan(got) : !(isinf(got) && (signbit(got) != 0) == (s != 0))) bad++;
            continue;
        }
        double want = e ? ldexp(1.0 + m / 1024.0, (int)e - 15) : ldexp(m / 1024.0, -14);
        if (s) want = -want;
        if ((double)got != want || (signbit(got) != 0) != (s != 0)) {
            if (bad < 4) printf("  h=0x%04x got %g want %g\n", h, (double)got, want);
            bad++;
        }
        if (e == 0 && m) sub++;
    }
    TEST_ASSERT(sub == 2046, "2046 subnormal halves checked");
    TEST_ASSERT_EQ(bad, 0, "every half converts exactly (zeros, subnormals, normals, inf, NaN)");
    TEST_SUMMARY();
}
