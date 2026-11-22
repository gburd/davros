/*
 * tools/kquant_golden.c: prints the golden table of tests/test_kquant.c from
 * llama.cpp's own quantizers.  Build against a llama.cpp checkout (7d7f028):
 *
 *   L=/path/to/llama.cpp
 *   cc -std=gnu11 -O2 -Iinclude -I$L/ggml/include -o kquant_golden \
 *      tools/kquant_golden.c src/core/sha256.c -L$L/build/bin -lggml-base -lm \
 *      -Wl,-rpath,$L/build/bin
 */
#include "ggml.h"
#include "core/sha256.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../tests/kquant_gen.h"
int main(void) {
    const int types[] = { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0,
                          GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
                          GGML_TYPE_F16, GGML_TYPE_BF16 };
    const int nrow = 16, n = 512;
    float *x = malloc(sizeof(float) * nrow * n), *qw = malloc(sizeof(float) * n);
    for (int trial = 0; trial < 6; trial++) {
        kqt_fill(trial, x, nrow, n, qw);
        for (unsigned t = 0; t < sizeof(types) / sizeof(types[0]); t++)
            for (int w = 0; w < 2; w++) {
                unsigned char *a = calloc(nrow, ggml_row_size(types[t], n));
                size_t na = ggml_quantize_chunk(types[t], x, a, 0, nrow, n, w ? qw : NULL);
                Sha256 s; unsigned char d[32]; char hex[65];
                sha256_init(&s); sha256_update(&s, a, na); sha256_final(&s, d); sha256_to_hex(d, hex);
                printf("    { %d, %2d, %d, \"%s\" },\n", trial, types[t], w, hex);
                free(a);
            }
    }
    return 0;
}
