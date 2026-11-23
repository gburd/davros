#ifndef DAVROS_QUANT_GGUF_WRITE_H
#define DAVROS_QUANT_GGUF_WRITE_H

/*
 * quant/gguf_write: writes a GGUF v3 file the way llama.cpp's gguf.cpp does
 * (same header layout, alignment padding and tensor offsets), so a file
 * davros writes from the same metadata, tensors and bytes is byte-identical
 * to llama-quantize's.
 *
 * A general.alignment key (gw_kv_u32 or gw_kv_copy) sets the alignment the
 * file is laid out with, so the key always describes the layout.
 *
 * Use: gw_init, add the metadata (gw_kv_*) and every tensor's shape and type
 * (gw_tensor) in file order, gw_begin (writes the header), then
 * gw_tensor_data for each tensor in the same order, then gw_finish.
 */

#include "core/gguf_reader.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

typedef struct {
    char name[GGUF_MAX_KEY_LEN];
    uint32_t n_dims;
    uint64_t dims[4];
    int type;
    uint64_t offset;   /* from the data region's start */
    size_t size;       /* bytes, without padding */
} GwTensor;

typedef struct {
    FILE *f;
    unsigned char *kv;   /* the serialized key-value pairs */
    size_t kv_len, kv_cap;
    uint64_t n_kv;
    GwTensor *t;
    int n_t, cap_t, next;
    size_t alignment;    /* GGUF_DEFAULT_ALIGNMENT, or a general.alignment key given first */
    size_t cur;          /* bytes of tensor `next` written so far (gw_tensor_part) */
    int failed;          /* an allocation or write failed: gw_finish reports it */
} GgufWriter;

/* Opens path for writing.  0, or -1 with a message on stderr. */
int gw_init(GgufWriter *w, const char *path);

void gw_kv_u32(GgufWriter *w, const char *key, uint32_t v);
void gw_kv_i32(GgufWriter *w, const char *key, int32_t v);
void gw_kv_u64(GgufWriter *w, const char *key, uint64_t v);
void gw_kv_f32(GgufWriter *w, const char *key, float v);
void gw_kv_str(GgufWriter *w, const char *key, const char *v);
void gw_kv_str_array(GgufWriter *w, const char *key, const char *const *v, int n);

/* Copies one metadata entry of a parsed source header (its arrays still in
 * the source's mapping). */
void gw_kv_copy(GgufWriter *w, const GGUFMeta *m);

/* Declares the next tensor of `size` bytes; size 0 takes it from type and
 * shape (gw_tensor_bytes).  -1 when that is 0 (a type quant/kquant.h does
 * not write, or a row not a whole number of blocks). */
int gw_tensor(GgufWriter *w, const char *name, uint32_t n_dims, const uint64_t *dims, int type,
              size_t size);

/* Writes the header, key-value pairs and tensor table. */
int gw_begin(GgufWriter *w);

/* Writes the next tensor's bytes (n must be its size) and its padding. */
int gw_tensor_data(GgufWriter *w, const void *data, size_t n);

/* Writes the next n bytes of the current tensor; the tensor is done (and
 * padded) when its size has been written.  -1 past its end. */
int gw_tensor_part(GgufWriter *w, const void *data, size_t n);

/* Closes the file.  0 if every write succeeded, else -1 (and a message). */
int gw_finish(GgufWriter *w);

/* An upper bound of the bytes a GGUF written from h's metadata and tensor
 * table spends besides tensor data: the header, h's key-value pairs plus
 * extra_kv_bytes of added ones, the tensor infos, and the padding. */
size_t gw_header_bytes(const GGUFHeader *h, int extra_kv_bytes);

/* Bytes of a tensor of this type and shape, 0 if the type is not one
 * quant/kquant.h writes or the shape does not fit its blocks. */
size_t gw_tensor_bytes(int type, uint32_t n_dims, const uint64_t *dims);

#endif /* DAVROS_QUANT_GGUF_WRITE_H */
