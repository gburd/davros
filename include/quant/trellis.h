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
 * The GGUF type DV_TRELLIS (core/gguf_reader.h, number 1000: above every
 * llama.cpp type, so other readers refuse it) holds one matrix with dims
 * [n, d] (n innermost) as little-endian uint32 words:
 *     header   'DVTR' (0x52545644), version 1, n, d, n_groups, flags
 *              (bit 0: groups carry row maps)
 *     signs    ceil(n / 32) words, bit j set when column j's sign is -1
 *     groups   n_groups x { k, rows, table (1: the built-in table for k;
 *              0: 4096 float32 follow the group's scales), 0 }
 *     then per group: [row map: rows words, with flag 0x1], codes
 *              (rows * tr_row_words(n, k)), scales (rows float32),
 *              [table: 4096 float32, when its table is 0]
 * A matrix davros encodes has one group and the built-in table.
 * LookAtMyQuant's files have up to eight groups of mixed k with their own
 * tables (compiler_artifact.grouped_matrix_specs), so one self-describing
 * type rather than one type a width.
 */

#include "core/error.h"
#include "threading/thread_pool.h"

#include <stddef.h>
#include <stdint.h>

#define TR_STATE_BITS   12
#define TR_STATES       (1 << TR_STATE_BITS)
#define TR_MAX_K        4
#define TR_MAX_GROUPS   8

#define TR_MAGIC        0x52545644u   /* "DVTR" */
#define TR_VERSION      1u
#define TR_FLAG_ROW_MAP 1u
/* A group's table: 1 is LookAtMyQuant's fitted table for its k
 * (cache/codes/trellis_L12_k<k>_T256_s0_ema.pt); 0, its own, in the file. */
#define TR_TABLE_OWN       0u
#define TR_TABLE_LAMQ_EMA  1u

/* The fitted table for k (1..4): 4096 float32 values, bit-exact with
 * LookAtMyQuant's float32 rounding of its file.  NULL for another k. */
const float *tr_table(int k);

/* n rounded up to a multiple of 32: the packed row's columns. */
static inline int tr_padded(int n) { return (n + 31) / 32 * 32; }

/* uint32 words of one packed row of n columns at k bits. */
static inline size_t tr_row_words(int n, int k) { return (size_t)tr_padded(n) / 32u * (size_t)k; }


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

/* Parses a DV_TRELLIS tensor of d rows and n columns at p, of which avail
 * bytes are readable: checks the header against the shape, every group
 * (k, a table id, row counts summing to d, every row map entry < d and each
 * row covered once), and that the parts fit in avail.  Sets *size to the
 * tensor's bytes and, when m is non-NULL, points m into p.  TN_OK, else
 * TN_ERR_INVALID_WEIGHTS with the reason on stderr (name: for the message).
 * Does not check the codes (any bits are a valid path). */
TernaryError tr_tensor_parse(TrMatrix *m, const char *name, const void *p, size_t avail,
                             uint64_t n, uint64_t d, size_t *size);

/* Bytes of the DV_TRELLIS form of m, 0 on overflow. */
size_t tr_tensor_bytes(const TrMatrix *m);

/* The same for a matrix the encoder writes (one group, the built-in table
 * for k) of d rows and n columns, before encoding it.  0 on overflow. */
size_t tr_tensor_bytes_encoded(int k, int n, int d);

/* m as a DV_TRELLIS tensor into out (tr_tensor_bytes(m) bytes).  A group
 * whose table is tr_table(k) is written as the built-in one. */
void tr_tensor_write(const TrMatrix *m, void *out);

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

/* The Viterbi search for one row x[0..n) after state `start` (0: a row's
 * first column, RowTrellisCode with no sweep; else viterbi's `start`): the
 * path of least squared error to x, into states[0..n).
 * scratch: tr_viterbi_scratch_bytes(n, k) bytes, 64-byte aligned.  Returns
 * the path's cost, sum (x_j - table[s_j])^2 as the search accumulates it in
 * float32 (opgraph.codes.viterbi's arithmetic).  Picks the SIMD kernel
 * (AVX2, NEON, else scalar). */
float tr_viterbi_row(const float *x, int n, int k, const float *table, unsigned start,
                     uint16_t *states, void *scratch);
/* The scalar kernel (tests compare it with the SIMD one). */
float tr_viterbi_row_scalar(const float *x, int n, int k, const float *table, unsigned start,
                            uint16_t *states, void *scratch);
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

/* ── Importance-weighted encoder (quant/trellis_ldlq.c) ─────────────────── */

/* What block LDLQ needs of one input: the sign bits, U (the upper Cholesky
 * factor of (R H R^T + 1% of its mean diagonal)^-1, n x n doubles) and the
 * columns whose diagonal is 0.  Shared by every matrix that reads the same
 * input (q, k and v; gate and up), as LookAtMyQuant shares one rotation. */
typedef struct {
    int n;
    uint32_t *signs;
    double *u;
    unsigned char *dead;
} TrLdlqEnv;

/* From h, the inputs' second moment sum x x^T (n x n floats, row-major,
 * symmetric) and a seed for the signs, factored on tp.  TN_OK, TN_ERR_OOM,
 * TN_ERR_INVALID_CONFIG (no Hadamard construction for n), or
 * TN_ERR_INVALID_WEIGHTS (h not finite). */
TernaryError tr_ldlq_env_init(TrLdlqEnv *env, const float *h, int n, uint64_t sign_seed,
                              ThreadPool *tp);
void tr_ldlq_env_free(TrLdlqEnv *env);

/* Encodes W (d rows of env->n floats) at k bits by block LDLQ (opgraph's
 * ldlq_words with RowTrellisCode width 16, look 8): the error weighted by H
 * instead of the plain squared error.  Rows in parallel on tp.  e->sq_err
 * is the plain squared error in the rotated basis.  TN_OK, TN_ERR_OOM. */
TernaryError tr_encode_ldlq(TrEncoded *e, const float *w, int d, int k, const TrLdlqEnv *env,
                            ThreadPool *tp);

#endif /* DAVROS_QUANT_TRELLIS_H */
