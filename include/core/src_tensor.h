#ifndef TN_SRC_TENSOR_H
#define TN_SRC_TENSOR_H

/*
 * core/src_tensor.h: a model's source tensors, whatever file they came from
 * (ROADMAP 5.10, 5.12).
 *
 * A SrcModel is a GGUF file or a Hugging Face checkpoint directory
 * (config.json, model.safetensors or model-*-of-*.safetensors with
 * model.safetensors.index.json, tokenizer.json, tokenizer_config.json).
 * Either way it presents the model as a GGUF reader would see the GGUF that
 * llama.cpp's convert_hf_to_gguf.py writes for it:
 *
 *   - metadata under GGUF keys ("general.architecture", "<arch>.block_count",
 *     "<arch>.attention.head_count", "tokenizer.ggml.tokens", ...), read with
 *     the gguf_meta_*() functions on src_model_header();
 *   - tensors under GGUF names ("blk.0.attn_q.weight"), dims[0] innermost;
 *   - tensor data in the layout the GGUF holds: for the llama family
 *     (llama, mistral, mixtral) attn_q and attn_k rows are permuted as
 *     convert_hf_to_gguf.py's LlamaModel.permute does, so a quantizer or a
 *     loader sees the same bytes from either source.
 *
 * The loader (cli/model_load.c) and the quantizer (quant/) both read models
 * through this, so neither needs to know which kind of file it has.
 */

#include "core/error.h"
#include "core/gguf_reader.h"
#include <stddef.h>
#include <stdint.h>

typedef enum {
    SRC_KIND_GGUF = 0,        /* one .gguf file */
    SRC_KIND_SAFETENSORS = 1  /* a Hugging Face checkpoint directory */
} SrcKind;

/* One tensor, as the GGUF of the model would hold it. Every pointer stays
 * valid until src_model_close(). */
typedef struct {
    const char *name;       /* GGUF name ("blk.3.ffn_down.weight") */
    int         dtype;      /* GGUFType: F32, F16 or BF16 from safetensors; any type from GGUF */
    int         n_dims;     /* 1..4 */
    uint64_t    dims[4];    /* dims[0] innermost (columns of a matrix), unused dims 1 */
    const void *data;       /* size_bytes bytes */
    size_t      size_bytes;
} SrcTensor;

typedef struct SrcModel SrcModel;

/* Opens path: a directory is read as a Hugging Face checkpoint, anything else
 * as a GGUF file. Prints the reason on stderr and returns an error when the
 * files are malformed or hold something davros does not read (a dtype other
 * than F32/F16/BF16, an architecture it has no mapping for). */
TernaryError src_model_open(SrcModel **out, const char *path);

/* Frees everything; NULL is a no-op. */
void src_model_close(SrcModel *m);

SrcKind src_model_kind(const SrcModel *m);

/* "gguf" or "safetensors" (/v1/models, the log). */
const char *src_kind_name(SrcKind k);

/* The metadata and tensor table, GGUF-shaped (see the header comment).
 * Owned by m. */
const GGUFHeader *src_model_header(const SrcModel *m);

/* Tensor count, and tensor i (0 <= i < count) into *out; 0 on success, -1
 * when i is out of range. */
size_t src_model_n_tensors(const SrcModel *m);
int src_model_tensor(const SrcModel *m, size_t i, SrcTensor *out);

/* The number of files of a split GGUF (split.count), 1 otherwise. */
int src_model_n_files(const SrcModel *m);

/* File k (0 <= k < src_model_n_files) of a GGUF model: its path, and its
 * mapping (*data, *size: a tensor whose data lies inside it is at file
 * offset data - *data). 0, or -1 for a Hugging Face directory or k out of
 * range. The strings and the mapping live until src_model_close(). */
int src_model_gguf_file(const SrcModel *m, int k, const char **path, const uint8_t **data,
                        size_t *size);

/* Bytes of the files the model was read from (every shard). */
size_t src_model_bytes(const SrcModel *m);

/* An identity of the model's files for the disk KV store (--kv-disk-dir):
 * for a GGUF, kv_disk_file_id() of the file (header, metadata, tensor infos
 * and sampled data pages); for a directory, the same of every shard plus the
 * whole of config.json, tokenizer.json, tokenizer_config.json,
 * tokenizer.model, chat_template.jinja and added_tokens.json, so another
 * model, a changed shard or a changed config or tokenizer gets another id. */
uint64_t src_model_id(const SrcModel *m);

/* For the loader: copies the header into *out and hands it the header's
 * heap strings, so the caller frees *out with gguf_header_free() and still
 * calls src_model_close(m) (after it, since tensor data stays in m). */
void src_model_take_header(SrcModel *m, GGUFHeader *out);

/* 1 when path names a directory (the --model test for an HF checkpoint). */
int src_path_is_dir(const char *path);

/* Bytes a model path holds: the file's size, with every other split's for
 * a gguf-split model's -00001-of-NNNNN.gguf; or for a directory the sum of
 * the shard files the loader reads (model.safetensors.index.json's
 * weight_map, else model.safetensors; a consolidated.safetensors beside
 * them is not counted); 0 when unreadable. Device sizing (device_setup.c,
 * device_multi.c) and --models-dir's budget estimate read it. */
size_t src_path_bytes(const char *path);

#endif /* TN_SRC_TENSOR_H */
