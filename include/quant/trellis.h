#ifndef DAVROS_QUANT_TRELLIS_H
#define DAVROS_QUANT_TRELLIS_H

/*
 * quant/trellis: LookAtMyQuant's row trellis codes (tr1..tr4), its packed
 * layout, and davros's GGUF tensor types for them (2026-11-22).
 *
 * Ported from LookAtMyQuant (https://github.com/ShinMegamiBoson/lookatmyquant,
 * MIT, Copyright (c) 2026 Shin Megami Boson; see NOTICE): opgraph/codes.py
 * (viterbi, RowTrellisCode, hadamard_factors, rht) and compiler_artifact.py
 * (pack_trellis, unpack_trellis, decode_rotated).
 *
 * The code.  A matrix W (d rows x n columns) is stored as
 *     W = diag(scale) T R,   R = H diag(signs),
 * where R is a randomized Hadamard transform of the input columns
 * (quant/rht.h), scale one float per row, and T[i][j] = table[state_ij].
 * Each row is a path through a bitshift trellis of 2^12 states, from state
 * 0: state_j = ((state_{j-1} << k) | b_j) & 4095, b_j the row's k-bit symbol
 * for column j.  The table holds one value per state; davros carries the
 * four tables LookAtMyQuant fitted (L = 12, k = 1..4, seed 0, "ema" fit).
 * So y = W x = diag(scale) T (R x): rotate x once, then a table GEMV.
 *
 * The packed row (pack_trellis).  The forward symbols, padded with zeros to
 * P = n rounded up to 32, are reversed and written as a little-endian bit
 * stream of k bits each: P * k / 32 uint32 words a row.  So column j's
 * symbol sits at bit (P - 1 - j) * k, and the 12 bits starting there are
 * state_j itself (bits past the row's end read 0).
 *
 * The GGUF types DV_TR1..DV_TR4 (core/gguf_reader.h) hold one such matrix
 * with dims [n, d] (n innermost) as four parts, in order:
 *     codes   d * P * k / 32 uint32, row after row
 *     scales  d float32
 *     signs   ceil(n / 32) uint32, bit j set when column j's sign is -1
 *     tail    uint32 table id (TR_TABLE_LAMQ_EMA), uint32 0 (reserved)
 * tr_tensor_bytes() gives the size.  Other GGUF readers refuse these types.
 */

#include "core/error.h"
#include "threading/thread_pool.h"

#include <stddef.h>
#include <stdint.h>

#define TR_STATE_BITS   12
#define TR_STATES       (1 << TR_STATE_BITS)
#define TR_MAX_K        4
#define TR_MAX_GROUPS   8

/* Table ids in a tensor's tail.  1: LookAtMyQuant's fitted table for this
 * k (cache/codes/trellis_L12_k<k>_T256_s0_ema.pt). */
#define TR_TABLE_LAMQ_EMA 1u

/* The fitted table for k (1..4): 4096 float32 values, bit-exact with
 * LookAtMyQuant's float32 rounding of its file.  NULL for another k. */
const float *tr_table(int k);

/* n rounded up to a multiple of 32: the packed row's columns. */
static inline int tr_padded(int n) { return (n + 31) / 32 * 32; }

/* uint32 words of one packed row of n columns at k bits. */
static inline size_t tr_row_words(int n, int k) { return (size_t)tr_padded(n) / 32u * (size_t)k; }

/* Bytes of a DV_TR<k> tensor of d rows and n columns; 0 when the shape is
 * empty or the size overflows size_t. */
size_t tr_tensor_bytes(int k, uint64_t n, uint64_t d);

/* One row group: rows that share a width and a table.  A matrix from davros
 * has one group; LookAtMyQuant's files have up to eight per matrix. */
typedef struct {
    int k;                    /* bits a weight, 1..4 */
    int rows;
    const uint32_t *codes;    /* rows * tr_row_words(n, k) */
    const float *scales;      /* rows */
    const int32_t *row_map;   /* the matrix row of each group row; NULL: rows 0.. in order */
    const float *table;       /* TR_STATES values */
} TrGroup;

/* A trellis matrix: d rows of n columns.  Pointers are borrowed (the mapped
 * file or a buffer the creator owns). */
typedef struct {
    int n, d;
    const uint32_t *sign_bits;  /* ceil(n / 32) words */
    int n_groups;
    TrGroup g[TR_MAX_GROUPS];
} TrMatrix;

/* Points m at a DV_TR<k> tensor's bytes (size bytes, d rows of n columns).
 * Checks the size and the table id.  TN_OK, else TN_ERR_INVALID_WEIGHTS
 * with the reason on stderr (name is for the message). */
TernaryError tr_matrix_from_tensor(TrMatrix *m, const char *name, int k, int n, int d,
                                   const void *data, size_t size);

/* The 12-bit state of column j of a packed row (j < n; padded columns P). */
static inline unsigned tr_state(const uint32_t *row, int P, int k, int j) {
    const unsigned bit = (unsigned)(P - 1 - j) * (unsigned)k;
    const unsigned w = bit >> 5, off = bit & 31u;
    const unsigned words = (unsigned)P / 32u * (unsigned)k;
    uint64_t v = row[w];
    if (w + 1 < words) v |= (uint64_t)row[w + 1] << 32;
    return (unsigned)(v >> off) & (TR_STATES - 1u);
}

/* Packs one row's states (a path from state 0: tr_is_path) as pack_trellis
 * does, into tr_row_words(n, k) words at out.  -1 when not a path. */
int tr_pack_row(uint32_t *out, const uint16_t *states, int n, int k);

/* 1 when states[0..n) is a k-bit trellis path from state 0. */
int tr_is_path(const uint16_t *states, int n, int k);

/* Row r of group g decoded: out[j] = table[state_j] * scale (n floats), in
 * the rotated basis (decode_rotated). */
void tr_decode_row(const TrMatrix *m, int g, int r, float *out);

/* ── Encoder (quant/trellis_enc.c) ──────────────────────────────────────── */

/* The Viterbi search for one row x[0..n) from state 0 (RowTrellisCode with
 * no sweep): the path of least squared error to x, into states[0..n).
 * scratch: tr_viterbi_scratch_bytes(n, k) bytes, 64-byte aligned.  Returns
 * the path's cost, sum (x_j - table[s_j])^2 as the search accumulates it in
 * float32 (opgraph.codes.viterbi's arithmetic).  Picks the SIMD kernel
 * (AVX2, NEON, else scalar). */
float tr_viterbi_row(const float *x, int n, int k, const float *table, uint16_t *states,
                     void *scratch);
/* The scalar kernel (tests compare it with the SIMD one). */
float tr_viterbi_row_scalar(const float *x, int n, int k, const float *table, uint16_t *states,
                            void *scratch);
size_t tr_viterbi_scratch_bytes(int n, int k);

/* An encoded matrix that owns its buffers (codes, scales, signs). */
typedef struct {
    TrMatrix m;
    uint32_t *codes;
    float *scales;
    uint32_t *signs;
    double sq_err;          /* sum over rows of scale^2 * path cost: the rotated basis's error */
} TrEncoded;

/* Encodes W (d rows of n floats, row-major) at k bits: rotates each row by
 * R = H diag(signs) (signs from sign_seed, quant/rht.h tr_signs_from_seed),
 * scales it by its RMS, and runs the Viterbi search; rows in parallel on
 * tp (NULL: the caller).  TN_OK, TN_ERR_OOM, or TN_ERR_INVALID_CONFIG for a
 * width the Hadamard construction does not cover. */
TernaryError tr_encode(TrEncoded *e, const float *w, int n, int d, int k, uint64_t sign_seed,
                       ThreadPool *tp);
void tr_encoded_free(TrEncoded *e);

/* The DV_TR<k> tensor bytes of a one-group matrix into out (tr_tensor_bytes
 * of them).  0, or -1 for a matrix with row maps or several groups. */
int tr_tensor_write(const TrMatrix *m, void *out, size_t size);

#endif /* DAVROS_QUANT_TRELLIS_H */
