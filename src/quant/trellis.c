/*
 * quant/trellis.c: the trellis tables, the packed row layout and the
 * DV_TR<k> tensor layout (quant/trellis.h).  Ported from LookAtMyQuant's
 * compiler_artifact.py pack_trellis / unpack_trellis (MIT, Copyright (c)
 * 2026 Shin Megami Boson; see NOTICE).
 */
#include "quant/trellis.h"
#include "core/platform.h"

#include <stdio.h>
#include <string.h>

typedef union {
    uint32_t bits[TR_STATES];
    float f[TR_STATES];
} TrTableBits;

#include "trellis_tables.inc"

const float *tr_table(int k) {
    switch (k) {
    case 1: return trellis_table_k1.f;
    case 2: return trellis_table_k2.f;
    case 3: return trellis_table_k3.f;
    case 4: return trellis_table_k4.f;
    default: return NULL;
    }
}

/* codes + scales + signs + the two-word tail. */
size_t tr_tensor_bytes(int k, uint64_t n, uint64_t d) {
    if (k < 1 || k > TR_MAX_K || n == 0 || d == 0 || n > (1u << 30) || d > (1u << 30)) return 0;
    const uint64_t words = (n + 31) / 32 * (uint64_t)k;
    const uint64_t bytes = 4 * (d * words + d + (n + 31) / 32 + 2);
    return (size_t)bytes == bytes ? (size_t)bytes : 0;
}

TernaryError tr_matrix_from_tensor(TrMatrix *m, const char *name, int k, int n, int d,
                                   const void *data, size_t size) {
    memset(m, 0, sizeof(*m));
    const size_t want = tr_tensor_bytes(k, (uint64_t)n, (uint64_t)d);
    if (want == 0 || size < want || ((uintptr_t)data & 3u)) {
        fprintf(stderr, "[trellis] tensor '%s': %zu bytes for %d x %d at %d bits (want %zu, "
                        "4-byte aligned)\n", name, size, d, n, k, want);
        return TN_ERR_INVALID_WEIGHTS;
    }
    const uint32_t *p = data;
    const size_t codes = (size_t)d * tr_row_words(n, k);
    const uint32_t *tail = p + codes + (size_t)d + (size_t)(n + 31) / 32;
    if (tail[0] != TR_TABLE_LAMQ_EMA) {
        fprintf(stderr, "[trellis] tensor '%s': unknown table id %u\n", name, tail[0]);
        return TN_ERR_INVALID_WEIGHTS;
    }
    m->n = n;
    m->d = d;
    m->sign_bits = p + codes + (size_t)d;
    m->n_groups = 1;
    m->g[0].k = k;
    m->g[0].rows = d;
    m->g[0].codes = p;
    m->g[0].scales = (const float *)(p + codes);
    m->g[0].table = tr_table(k);
    return TN_OK;
}

int tr_tensor_write(const TrMatrix *m, void *out, size_t size) {
    const TrGroup *g = &m->g[0];
    if (m->n_groups != 1 || g->row_map || g->rows != m->d ||
        size != tr_tensor_bytes(g->k, (uint64_t)m->n, (uint64_t)m->d))
        return -1;
    uint32_t *p = out;
    const size_t codes = (size_t)m->d * tr_row_words(m->n, g->k), sw = (size_t)(m->n + 31) / 32;
    memcpy(p, g->codes, codes * 4);
    memcpy(p + codes, g->scales, (size_t)m->d * 4);
    memcpy(p + codes + m->d, m->sign_bits, sw * 4);
    p[codes + m->d + sw] = TR_TABLE_LAMQ_EMA;
    p[codes + m->d + sw + 1] = 0;
    return 0;
}

int tr_is_path(const uint16_t *states, int n, int k) {
    const unsigned keep = (1u << (TR_STATE_BITS - k)) - 1u;
    if (n <= 0 || states[0] >= (1u << k)) return 0;
    for (int j = 1; j < n; j++)
        if (states[j] >= TR_STATES || (unsigned)(states[j] >> k) != (states[j - 1] & keep))
            return 0;
    return 1;
}

/* pack_trellis: symbol j (the low k bits of state j) at bit (P - 1 - j) k. */
int tr_pack_row(uint32_t *out, const uint16_t *states, int n, int k) {
    if (!tr_is_path(states, n, k)) return -1;
    const int P = tr_padded(n);
    memset(out, 0, tr_row_words(n, k) * 4);
    const unsigned mask = (1u << k) - 1u;
    for (int j = 0; j < n; j++) {
        const unsigned bit = (unsigned)(P - 1 - j) * (unsigned)k, sym = states[j] & mask;
        out[bit >> 5] |= sym << (bit & 31u);
        if ((bit & 31u) + (unsigned)k > 32u) out[(bit >> 5) + 1] |= sym >> (32u - (bit & 31u));
    }
    return 0;
}

void tr_decode_row(const TrMatrix *m, int g, int r, float *out) {
    const TrGroup *gr = &m->g[g];
    const uint32_t *row = gr->codes + (size_t)r * tr_row_words(m->n, gr->k);
    const int P = tr_padded(m->n);
    const float s = gr->scales[r];
    for (int j = 0; j < m->n; j++) out[j] = gr->table[tr_state(row, P, gr->k, j)] * s;
}
