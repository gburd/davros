#ifndef DAVROS_QUANT_IMATRIX_H
#define DAVROS_QUANT_IMATRIX_H

/*
 * quant/imatrix: importance matrices, llama.cpp's definition
 * (tools/imatrix/imatrix.cpp at 7d7f028): per weight matrix, the sum over
 * every input row the matrix multiplied of x[j]^2 for each input column j
 * ("in_sum2"), the sum of x[j] ("in_sum") and the number of rows
 * ("counts"); one set per expert for a 3-D MoE tensor.  The quantizer's
 * importance weight for column j is in_sum2[j] / count.
 *
 * Files: llama.cpp's GGUF imatrix (general.type "imatrix", tensors
 * "<name>.in_sum2", "<name>.counts", "<name>.in_sum") and its older .dat
 * format are both read; davros writes the GGUF form.
 */

#include <stddef.h>
#include <stdint.h>

typedef struct {
    char    *name;       /* the weight's GGUF name, "blk.0.attn_q.weight" */
    int64_t  ne0;        /* input columns */
    int      n_mat;      /* experts (1 for a 2-D matrix) */
    float   *in_sum2;    /* [n_mat * ne0] */
    float   *in_sum;     /* [n_mat * ne0], NULL when the file had none */
    int64_t *counts;     /* [n_mat] rows seen per expert */
} ImatEntry;

typedef struct {
    ImatEntry *e;
    int n, cap;
    int chunk_count, chunk_size;  /* llama.cpp's metadata; 0 if unknown */
    char **datasets;
    int n_datasets;
    int legacy;                   /* read from a .dat file: in_sum2 holds mean * ncall */
} ImatSet;

/* The entry for name, or NULL. */
ImatEntry *imat_find(const ImatSet *s, const char *name);

/* The entry for name with ne0 columns and n_mat experts, created zeroed when
 * missing.  NULL on a shape that disagrees with an existing entry or OOM. */
ImatEntry *imat_get(ImatSet *s, const char *name, int64_t ne0, int n_mat);

/* Reads a GGUF or .dat imatrix into *s (zeroed first).  0, or -1 with a
 * message on stderr. */
int imat_load(ImatSet *s, const char *path);

/* Writes s as a GGUF imatrix.  0, or -1 with a message. */
int imat_save(const ImatSet *s, const char *path);

/* The quantizer's importance weights for entry e: n_mat * ne0 floats into
 * out, llama-quantize's load_imatrix normalization (sum / count, 1 for an
 * expert that saw no rows; a .dat file's values divided by its ncall). */
void imat_weights(const ImatSet *s, const ImatEntry *e, float *out);

void imat_free(ImatSet *s);

#endif /* DAVROS_QUANT_IMATRIX_H */
