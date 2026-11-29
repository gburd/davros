#ifndef TN_CORE_HF_QUANT_H
#define TN_CORE_HF_QUANT_H

/*
 * core/hf_quant.h: the AWQ and GPTQ linear layers of a Hugging Face
 * checkpoint, repacked into GGUF block types when the directory is opened
 * (ROADMAP 5.10, 5.15). core/hf_config.c calls these; the repacked tensor
 * then goes through the same name mapping and llama row permutation as a
 * float projection, and the loader runs it on its Q4_0 / Q5_0 / Q8_0 kernels.
 */

#include "api/json_value.h"
#include "core/error.h"
#include "core/safetensors.h"

#include <stddef.h>
#include <stdint.h>

typedef enum { HF_QUANT_NONE = 0, HF_QUANT_AWQ, HF_QUANT_GPTQ } HfQuantMethod;

/* config.json's quantization_config, as far as the repack needs it. */
typedef struct {
    HfQuantMethod method;
    int bits;          /* 4 (AWQ, GPTQ) or 8 (GPTQ) */
    int group_size;    /* inputs per group; <= 0: one group per output (GPTQ -1) */
    int zero_offset;   /* GPTQ "gptq" checkpoints store zero - 1: 1; AWQ: 0 */
} HfQuant;

/* The quantization_config of config.json cfg into *q (HF_QUANT_NONE when
 * there is none). TN_OK, or TN_ERR_UNSUPPORTED / TN_ERR_INVALID_CONFIG with
 * a message for a method or a setting davros does not read. */
TernaryError hf_quant_config(HfQuant *q, const JsonValue *cfg);

/* One quantized linear's tensors (shapes as in the file). g_idx is GPTQ's
 * optional input-to-group map, NULL when absent. */
typedef struct {
    const StEntry *qweight, *qzeros, *scales, *g_idx;
} HfQuantParts;

/* The repacked linear: rows (outputs) x cols (inputs) GGUF blocks of type
 * (GGUF_TYPE_Q4_0, Q5_0 or Q8_0) in data (malloc'd; the caller frees it),
 * bytes long; exact is 0 when the weights were requantized to Q8_0 rather
 * than copied (act-order groups that mix inside a 32-input block, 8-bit
 * with zeros other than 128). */
typedef struct {
    int      type;
    uint64_t rows, cols;
    void    *data;
    size_t   bytes;
    int      exact;
} HfQuantOut;

/* Repacks p under q. label names the linear in messages. TN_OK, or an
 * error with a message when a part is missing or of the wrong dtype or
 * shape, a group index is out of range, or memory runs out. */
TernaryError hf_quant_repack(const HfQuant *q, const HfQuantParts *p, const char *label,
                             HfQuantOut *out);

#endif /* TN_CORE_HF_QUANT_H */
