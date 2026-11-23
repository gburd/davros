#ifndef DAVROS_QUANT_LAMQ_ARTIFACT_H
#define DAVROS_QUANT_LAMQ_ARTIFACT_H

/*
 * quant/lamq_artifact: reads LookAtMyQuant's opgraph-packed-1 files
 * (artifact.json + weights.bin, compiler_artifact.py read_artifact /
 * validate_artifact_layout; MIT, Copyright (c) 2026 Shin Megami Boson; see
 * NOTICE) into davros's trellis form (2026-11-22).
 *
 * The layout: artifact.json names every tensor of weights.bin (dtype,
 * shape, byte offset, sha256), lists the coded matrices ("matrices": a
 * "grouped" matrix has a "signs" tensor, int8 +-1 per column, and groups
 * <key>.{rows,codes,scales,table}; a "table" matrix, the embedding, has
 * row buckets each holding a grouped matrix) and the uncoded tensors
 * ("dense").  A trellis group's codes are pack_trellis rows, so they are
 * used as they are; its table, F32 4096 values, may differ from davros's
 * (LookAtMyQuant fits tables per group), so it is kept.
 *
 * What is read: grouped matrices whose groups are all trellis (k 1..4,
 * 12-bit states, start state 0).  Scalar groups (Lloyd-Max codes of
 * "kind": "scalar", the Qwen3.5 release's embedding buckets) and table
 * matrices are listed as unsupported.
 */

#include "core/error.h"
#include "memory/mapped_file.h"
#include "quant/trellis.h"

typedef struct {
    char name[256];          /* the Hugging Face name, e.g. model.layers.0.mlp.up_proj.weight */
    TrMatrix m;              /* points into the mapped weights.bin and `own` */
} LamqMatrix;

typedef struct {
    MappedFile blob;
    int n_matrices;
    LamqMatrix *mat;
    int n_unsupported;       /* matrices not read (scalar groups, embedding tables) */
    void *own;               /* converted row maps and sign bits */
    char source_model[256];
} LamqArtifact;

/* Opens dir/artifact.json and dir/weights.bin, checks the layout (format,
 * blob size, every tensor inside the blob, the dtypes and shapes a grouped
 * matrix needs) and, with verify, every tensor's sha256.  TN_OK, or an
 * error with the reason on stderr. */
TernaryError lamq_open(LamqArtifact *a, const char *dir, int verify);
void lamq_close(LamqArtifact *a);

#endif /* DAVROS_QUANT_LAMQ_ARTIFACT_H */
