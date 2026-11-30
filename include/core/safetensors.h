#ifndef TN_SAFETENSORS_H
#define TN_SAFETENSORS_H

/*
 * core/safetensors: read one .safetensors file (Hugging Face's format: an
 * 8-byte little-endian header length N, N bytes of JSON naming every tensor's
 * dtype, shape and byte range, then the tensor bytes).
 *
 * The header is a trust boundary: st_parse() refuses a header longer than
 * ST_MAX_HEADER, JSON that is not an object of tensor entries, a shape whose
 * element count or byte size overflows, a byte range outside the data or not
 * equal to the shape's size, more than ST_MAX_DIMS dims, and any dtype but
 * F32, F16, BF16, U8, I32, F8_E4M3 and I64 (named in the message; U8 is
 * read as GGUF_TYPE_I8 bytes, for MXFP4 blocks, I32 for AWQ/GPTQ packed
 * weights, F8_E4M3 as ST_DTYPE_F8_E4M3 for FP8 checkpoints, I64 for BERT's
 * position_ids buffer, and core/hf_config.c refuses them anywhere else).
 *
 * NB: the format does not align tensor data; StEntry.data may be misaligned
 * for its element type (core/hf_config.c copies such tensors).
 */

#include "core/error.h"
#include "memory/mapped_file.h"
#include <stddef.h>
#include <stdint.h>

#define ST_MAX_HEADER (100u * 1024u * 1024u) /* the format's own limit */
#define ST_MAX_DIMS   4
#define ST_MAX_NAME   256
/* StEntry.dtype of an F8_E4M3 tensor: not a GGUF type (GGUF has no FP8);
 * core/hf_config.c converts such tensors before any GGUF reader sees them. */
#define ST_DTYPE_F8_E4M3 2000

typedef struct {
    char        name[ST_MAX_NAME];
    int         dtype;               /* GGUFType: F32, F16, BF16; I8 for U8, I32, I64;
                                        ST_DTYPE_F8_E4M3 */
    int         n_dims;              /* 0..ST_MAX_DIMS (0: a scalar) */
    uint64_t    shape[ST_MAX_DIMS];  /* as in the file: shape[0] outermost */
    const void *data;
    size_t      size_bytes;
} StEntry;

typedef struct {
    MappedFile mf;
    StEntry   *e;
    int        n;
} StFile;

/* Parses the safetensors bytes buf[0..size) into f->e / f->n (entries point
 * into buf). label names the file in messages. On error prints why and
 * leaves f->e NULL. Does not touch f->mf. */
TernaryError st_parse(StFile *f, const void *buf, size_t size, const char *label);

/* Maps path and parses it. */
TernaryError st_open(StFile *f, const char *path);

/* Frees the entries and unmaps; safe on a zeroed StFile. */
void st_close(StFile *f);

#endif /* TN_SAFETENSORS_H */
