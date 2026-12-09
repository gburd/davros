#ifndef TN_SRC_MODEL_BUILD_H
#define TN_SRC_MODEL_BUILD_H

/*
 * core/src_model_build.h: the inside of a SrcModel (core/src_tensor.h), for
 * the files that assemble one from a Hugging Face directory:
 * core/src_model.c (the plumbing), core/hf_config.c (config.json and the
 * tensor names) and tokenizer/hf_tokenizer.c (tokenizer.json). Nothing else
 * includes this but tests/test_safetensors.c, which counts the buffers a model
 * keeps.
 */

#include "core/safetensors.h"
#include "core/src_tensor.h"
#include "api/json_value.h"
#include "memory/mapped_file.h"

struct SrcModel {
    SrcKind     kind;
    GGUFHeader *hdr;          /* heap (it is large) */
    int         hdr_taken;    /* src_model_take_header() moved its strings out */
    MappedFile  mf;           /* SRC_KIND_GGUF */
    MappedFile *splits;       /* a split GGUF's files after the first (-00002-of-N on) */
    int         n_splits;
    char      **paths;        /* SRC_KIND_GGUF: the first file's path, then each split's */
    StFile     *shards;       /* SRC_KIND_SAFETENSORS */
    int         n_shards;
    void      **owned;        /* buffers the header points at: arrays, converted tensors */
    size_t      n_owned, cap_owned;
    /* AWQ/GPTQ experts alive while loading, in experts' worth (a repacked
     * expert 1, a layer's stack its expert count), and the most at once:
     * tests check each stack frees its experts before the next one. */
    int         experts_live, experts_peak;
    size_t      bytes;        /* the source's file bytes (all shards) */
    uint64_t    id;           /* src_model_id() */
};

/* Keeps buf until src_model_close (NULL is passed through); NULL when the
 * list cannot grow (buf is freed then). */
void *src_own(SrcModel *m, void *buf);

/* Metadata entries, under GGUF keys. 0 on success, -1 when the table is
 * full or out of memory (with a message). */
int src_meta_u32(SrcModel *m, const char *key, uint32_t v);
int src_meta_f32(SrcModel *m, const char *key, float v);
int src_meta_bool(SrcModel *m, const char *key, int v);
int src_meta_str(SrcModel *m, const char *key, const char *s);
/* An array of count elements of elem_type at data (in GGUF's own encoding:
 * packed scalars, or [u64 len][bytes] strings), which m owns. */
int src_meta_array(SrcModel *m, const char *key, GGUFValType elem_type, const void *data,
                   uint64_t count);

/* A tensor of a GGUF name; dims[0] innermost. 0 on success, -1 when the
 * table is full or the name is too long (with a message). */
int src_tensor_add(SrcModel *m, const char *name, int dtype, int n_dims, const uint64_t *dims,
                   const void *data, size_t size_bytes);

/* A growing [u64 len][bytes] string array (tokenizer.ggml.tokens / merges). */
typedef struct {
    uint8_t *b;
    size_t   n, cap;
    uint64_t count;
} SrcStrArray;
int src_strarr_push(SrcStrArray *a, const char *s, size_t len);

/* The largest config.json vocab_size read (the largest real vocabularies
 * hold about 262k tokens); a larger one is refused before the tokenizer
 * allocates a string per id. */
#define HF_MAX_VOCAB (1L << 22)

/* 1 when path is a regular file. 0 with errno ENOENT when there is none,
 * and 0 with a message when it is something else (a FIFO, whose open would
 * block forever; a device; a directory). */
int src_regular_file(const char *path);

/* The whole file at path, NUL-terminated (*len without the NUL), or NULL
 * when it cannot be read, is not a regular file, or is larger than max
 * bytes. */
char *src_read_file(const char *path, size_t max, size_t *len);

/* path parsed as one JSON document, or NULL with a message (missing files
 * are silent when quiet_missing). */
JsonValue *src_read_json(const char *path, int quiet_missing);

/* The shard files of the HF directory dir: each file
 * model.safetensors.index.json's weight_map names, once, in first-mention
 * order, or model.safetensors without an index. Calls fn(ud, path) for each
 * (fn NULL: only counts) and stops at the first error. Returns the count, or
 * -1 (with a message) when the index is malformed, names a path that is not
 * a bare file name in dir, or fn fails. */
typedef TernaryError (*SrcShardFn)(void *ud, const char *path);
int src_hf_shards(const char *dir, SrcShardFn fn, void *ud);

/* config.json and the safetensors shards of dir -> metadata and tensors
 * (core/hf_config.c). */
TernaryError hf_config_build(SrcModel *m, const char *dir, const JsonValue *cfg);

/* tokenizer.json + tokenizer_config.json of dir -> tokenizer.ggml.* metadata
 * (tokenizer/hf_tokenizer.c). vocab_size is the model's (config.json). */
TernaryError hf_tokenizer_build(SrcModel *m, const char *dir, const JsonValue *cfg,
                                int vocab_size, const char *arch);

#endif /* TN_SRC_MODEL_BUILD_H */
