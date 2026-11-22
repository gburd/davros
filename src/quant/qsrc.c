/*
 * quant/qsrc.c: see quant/qsrc.h.
 */
#include "quant/qsrc.h"
#include "memory/mapped_file.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct QSrcModel {
    MappedFile mf;
    GGUFHeader hdr;   /* ~1.6 MB: the struct is heap-allocated */
};

TernaryError qsrc_model_open(QSrcModel **out, const char *path) {
    *out = NULL;
    QSrcModel *m = calloc(1, sizeof(*m));
    if (!m) return TN_ERR_OOM;
    TernaryError e = mapped_file_open(&m->mf, path);
    if (e != TN_OK) {
        fprintf(stderr, "Error: cannot open %s\n", path);
        free(m);
        return e;
    }
    e = gguf_read_header(&m->hdr, m->mf.data, m->mf.size);
    if (e != TN_OK) {
        fprintf(stderr, "Error: %s is not a GGUF file davros can read\n", path);
        qsrc_model_close(m);
        return e;
    }
    for (uint64_t i = 0; i < m->hdr.n_tensors; i++)
        if (!m->hdr.tensors[i].data) {
            fprintf(stderr, "Error: %s: tensor %s lies past the end of the file\n", path,
                    m->hdr.tensors[i].name);
            qsrc_model_close(m);
            return TN_ERR_INVALID_WEIGHTS;
        }
    *out = m;
    return TN_OK;
}

void qsrc_model_close(QSrcModel *m) {
    if (!m) return;
    gguf_header_free(&m->hdr);
    mapped_file_close(&m->mf);
    free(m);
}

const GGUFHeader *qsrc_model_header(const QSrcModel *m) { return &m->hdr; }

size_t qsrc_model_n_tensors(const QSrcModel *m) { return (size_t)m->hdr.n_tensors; }

int qsrc_model_tensor(const QSrcModel *m, size_t i, QSrcTensor *out) {
    if (i >= m->hdr.n_tensors) return -1;
    const GGUFTensor *t = &m->hdr.tensors[i];
    memset(out, 0, sizeof(*out));
    out->name = t->name;
    out->dtype = (int)t->type;
    out->n_dims = (int)t->n_dims;
    for (int d = 0; d < 4; d++) out->dims[d] = d < out->n_dims ? t->dims[d] : 1;
    out->data = t->data;
    out->size_bytes = t->size_bytes;
    return 0;
}
