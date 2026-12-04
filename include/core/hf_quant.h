#ifndef TN_CORE_HF_QUANT_H
#define TN_CORE_HF_QUANT_H

/*
 * core/hf_quant.h: the AWQ, GPTQ and FP8 linear layers of a Hugging Face
 * checkpoint, converted to GGUF types when the directory is opened (ROADMAP
 * 5.10, 5.15). core/hf_config.c calls these; the result then goes through
 * the same name mapping and llama row permutation as a float projection, and
 * the loader runs it on its Q4_0 / Q5_0 / Q8_0 or F16 kernels.
 */

#include "api/json_value.h"
#include "core/error.h"
#include "core/safetensors.h"

#include <stddef.h>
#include <stdint.h>

typedef enum {
    HF_QUANT_NONE = 0, HF_QUANT_AWQ, HF_QUANT_GPTQ, HF_QUANT_FP8,
    HF_QUANT_NVFP4   /* compressed-tensors nvfp4-pack-quantized */
} HfQuantMethod;

/* config.json's quantization_config, as far as the repack needs it. */
typedef struct {
    HfQuantMethod method;
    int bits;          /* 4 (AWQ, GPTQ) or 8 (GPTQ) */
    int group_size;    /* inputs per group, 1 .. 2^20; -1: one group per output (GPTQ) */
    int zero_offset;   /* GPTQ "gptq" checkpoints store zero - 1: 1; AWQ: 0 */
    int block[2];      /* FP8: scale block (outputs, inputs); 0: per tensor or per channel */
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

/* An FP8 (E4M3) linear w [out, in] and its scale (F32 or BF16): one value
 * (per tensor), [out, 1] (per output) or, with q->block set, [ceil(out /
 * block[0]), ceil(in / block[1])]. Every weight is multiplied by its scale
 * (DeepSeek-V3's weight_scale_inv and compressed-tensors' weight_scale both
 * multiply) and rounded to F16, out * in values into a malloc'd *f16.
 * TN_OK, or an error with a message for a wrong shape or dtype. */
TernaryError hf_fp8_to_f16(const HfQuant *q, const StEntry *w, const StEntry *scale,
                           const char *label, uint16_t **f16);

/* A compressed-tensors NVFP4 linear (llm-compressor's nvfp4-pack-quantized)
 * as F16: packed U8 [out, in / 2], two E2M1 codes a byte (input 2i in the
 * low nibble, 2i + 1 in the high; bit 3 the sign, bits 0..2 index 0, 0.5,
 * 1, 1.5, 2, 3, 4, 6), scale F8_E4M3 [out, in / 16], global F32 [1]. Each
 * weight is code * (scale / global), as compressed_tensors' _dequantize
 * computes it in float32, rounded once to F16; out * in values into a
 * malloc'd *f16. TN_OK, or an error with a message for a wrong shape or
 * dtype or a non-finite or zero global scale. */
TernaryError hf_nvfp4_to_f16(const StEntry *packed, const StEntry *scale, const StEntry *global,
                             const char *label, uint16_t **f16);

#endif /* TN_CORE_HF_QUANT_H */
