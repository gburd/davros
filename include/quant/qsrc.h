#ifndef DAVROS_QUANT_QSRC_H
#define DAVROS_QUANT_QSRC_H

/*
 * quant/qsrc: the quantizer's source model, a GGUF file, through the same
 * calls and fields as core/src_tensor.h (wip/w3-src: src_model_open,
 * src_model_header, src_model_n_tensors, src_model_tensor, SrcTensor).
 * shortcut: GGUF only; when core/src_tensor.h merges, delete this file and
 * rename qsrc_ to src_ (and QSrc to Src) in quant/requant.c, which also
 * gives the quantizer safetensors directories.
 */

#include "core/error.h"
#include "core/gguf_reader.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *name;
    int         dtype;      /* GGUFType */
    int         n_dims;
    uint64_t    dims[4];    /* dims[0] innermost, unused dims 1 */
    const void *data;
    size_t      size_bytes;
} QSrcTensor;

typedef struct QSrcModel QSrcModel;

TernaryError qsrc_model_open(QSrcModel **out, const char *path);
void qsrc_model_close(QSrcModel *m);
const GGUFHeader *qsrc_model_header(const QSrcModel *m);
size_t qsrc_model_n_tensors(const QSrcModel *m);
int qsrc_model_tensor(const QSrcModel *m, size_t i, QSrcTensor *out);

#endif /* DAVROS_QUANT_QSRC_H */
