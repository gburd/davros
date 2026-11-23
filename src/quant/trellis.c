/*
 * quant/trellis.c: the trellis tables, the packed row layout and the
 * DV_TR<k> tensor layout (quant/trellis.h).  Ported from LookAtMyQuant's
 * compiler_artifact.py pack_trellis / unpack_trellis (MIT, Copyright (c)
 * 2026 Shin Megami Boson; see NOTICE).
 */
#include "quant/trellis.h"
#include "core/platform.h"

#include <stdio.h>
#include <stdlib.h>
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

/* Reads words from a tensor's bytes without running past `avail`. */
typedef struct {
    const uint32_t *p;
    size_t at, words;   /* next word, words available */
    int bad;
} Rd;

static const uint32_t *rd_take(Rd *r, uint64_t count) {
    if (r->bad || count > r->words - r->at) { r->bad = 1; return NULL; }
    const uint32_t *q = r->p + r->at;
    r->at += (size_t)count;
    return q;
}

static TernaryError parse_fail(const char *name, const char *why) {
    fprintf(stderr, "[trellis] tensor '%s': %s\n", name, why);
    return TN_ERR_INVALID_WEIGHTS;
}

TernaryError tr_tensor_parse(TrMatrix *m, const char *name, const void *p, size_t avail,
                             uint64_t n, uint64_t d, size_t *size) {
    TrMatrix tmp;
    if (!m) m = &tmp;
    memset(m, 0, sizeof(*m));
    if (((uintptr_t)p & 3u) != 0) return parse_fail(name, "data not 4-byte aligned");
    if (n == 0 || d == 0 || n > (1u << 24) || d > (1u << 24))
        return parse_fail(name, "shape out of range");
    Rd r = { p, 0, avail / 4, 0 };
    const uint32_t *h = rd_take(&r, 6);
    if (!h) return parse_fail(name, "truncated header");
    if (h[0] != TR_MAGIC || h[1] != TR_VERSION) return parse_fail(name, "not a DVTR v1 tensor");
    if (h[2] != n || h[3] != d) return parse_fail(name, "header shape differs from the tensor's");
    if (h[4] < 1 || h[4] > TR_MAX_GROUPS || (h[5] & ~TR_FLAG_ROW_MAP))
        return parse_fail(name, "bad group count or flags");
    const int maps = (h[5] & TR_FLAG_ROW_MAP) != 0;
    m->n = (int)n;
    m->d = (int)d;
    m->n_groups = (int)h[4];
    m->sign_bits = rd_take(&r, (n + 31) / 32);
    const uint32_t *gd = rd_take(&r, 4 * (uint64_t)m->n_groups);
    if (!gd) return parse_fail(name, "truncated group table");
    uint64_t total = 0;
    for (int g = 0; g < m->n_groups; g++) {
        const uint32_t k = gd[4 * g], rows = gd[4 * g + 1], tab = gd[4 * g + 2];
        if (k < 1 || k > TR_MAX_K || rows == 0 || tab > TR_TABLE_LAMQ_EMA || gd[4 * g + 3])
            return parse_fail(name, "bad group descriptor");
        total += rows;
        TrGroup *gr = &m->g[g];
        gr->k = (int)k;
        gr->rows = (int)rows;
        if (maps) gr->row_map = (const int32_t *)rd_take(&r, rows);
        gr->codes = rd_take(&r, (uint64_t)rows * tr_row_words((int)n, (int)k));
        gr->scales = (const float *)rd_take(&r, rows);
        gr->table = tab == TR_TABLE_OWN ? (const float *)rd_take(&r, TR_STATES) : tr_table((int)k);
    }
    if (r.bad) return parse_fail(name, "truncated (parts run past the tensor's data)");
    if (total != d) return parse_fail(name, "group rows do not sum to the matrix rows");
    if (maps || m->n_groups > 1) {
        if (!maps) return parse_fail(name, "several groups need row maps");
        /* Every row exactly once.  shortcut: a heap bitmap per parse, fine at load. */
        unsigned char *seen = calloc((size_t)d, 1);
        if (!seen) return TN_ERR_OOM;
        int ok = 1;
        for (int g = 0; g < m->n_groups && ok; g++)
            for (int i = 0; i < m->g[g].rows && ok; i++) {
                const uint32_t row = (uint32_t)m->g[g].row_map[i];
                if (row >= d || seen[row]) ok = 0;
                else seen[row] = 1;
            }
        free(seen);
        if (!ok) return parse_fail(name, "row maps do not cover each row once");
    }
    *size = r.at * 4;
    return TN_OK;
}

static uint64_t words_of(const TrMatrix *m) {
    const int maps = m->n_groups > 1 || m->g[0].row_map;
    uint64_t w = 6 + (uint64_t)(m->n + 31) / 32 + 4 * (uint64_t)m->n_groups;
    for (int g = 0; g < m->n_groups; g++) {
        const TrGroup *gr = &m->g[g];
        w += (maps ? (uint64_t)gr->rows : 0) + (uint64_t)gr->rows * tr_row_words(m->n, gr->k) +
             (uint64_t)gr->rows + (gr->table == tr_table(gr->k) ? 0 : TR_STATES);
    }
    return w;
}

size_t tr_tensor_bytes(const TrMatrix *m) {
    const uint64_t b = words_of(m) * 4;
    return (size_t)b == b ? (size_t)b : 0;
}

size_t tr_tensor_bytes_encoded(int k, int n, int d) {
    const TrMatrix m = { n, d, NULL, 1, { { k, d, NULL, NULL, NULL, tr_table(k) } } };
    return k >= 1 && k <= TR_MAX_K && n > 0 && d > 0 ? tr_tensor_bytes(&m) : 0;
}

static uint32_t *put(uint32_t *o, const void *src, size_t words) {
    memcpy(o, src, words * 4);
    return o + words;
}

void tr_tensor_write(const TrMatrix *m, void *out) {
    const int maps = m->n_groups > 1 || m->g[0].row_map;
    uint32_t *o = out;
    const uint32_t h[6] = { TR_MAGIC, TR_VERSION, (uint32_t)m->n, (uint32_t)m->d,
                            (uint32_t)m->n_groups, maps ? TR_FLAG_ROW_MAP : 0u };
    o = put(o, h, 6);
    o = put(o, m->sign_bits, (size_t)(m->n + 31) / 32);
    for (int g = 0; g < m->n_groups; g++) {
        const TrGroup *gr = &m->g[g];
        const uint32_t gd[4] = { (uint32_t)gr->k, (uint32_t)gr->rows,
                                 gr->table == tr_table(gr->k) ? TR_TABLE_LAMQ_EMA : TR_TABLE_OWN,
                                 0u };
        o = put(o, gd, 4);
    }
    for (int g = 0; g < m->n_groups; g++) {
        const TrGroup *gr = &m->g[g];
        if (maps) {
            if (gr->row_map) {
                o = put(o, gr->row_map, (size_t)gr->rows);
            } else {
                for (int i = 0; i < gr->rows; i++) *o++ = (uint32_t)i;
            }
        }
        o = put(o, gr->codes, (size_t)gr->rows * tr_row_words(m->n, gr->k));
        o = put(o, gr->scales, (size_t)gr->rows);
        if (gr->table != tr_table(gr->k)) o = put(o, gr->table, TR_STATES);
    }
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
