/*
 * core/hf_quant.c: AWQ and GPTQ linears repacked into GGUF blocks
 * (core/hf_quant.h).
 *
 * Both formats hold, per linear, integer codes q, per-group zero points z
 * and F16 scales s, and dequantize as W[out j][in k] = (q - z) * s, with
 * (z, s) those of the group of input k:
 *
 *   AWQ (AutoAWQ "gemm", awq/modules/linear/gemm.py WQLinear_GEMM.from_linear):
 *     qweight [in, out/8]  I32, 8 outputs a word; output 8c+o is nibble
 *                          k_awq_nibble[o] (the pack order 0,2,4,6,1,3,5,7)
 *     qzeros  [in/g, out/8] I32, packed as qweight
 *     scales  [in/g, out]   F16; group of k: k / g
 *   GPTQ (AutoGPTQ qlinear_cuda_old / exllama, the "gptq" checkpoint format):
 *     qweight [in*bits/32, out] I32, 32/bits inputs a word, input k in
 *                          bits (k % (32/bits)) * bits of word k / (32/bits)
 *     qzeros  [groups, out*bits/32] I32, outputs packed the same way; the
 *                          zero is the stored value + 1 (+0 for "gptq_v2")
 *     The "gptq" (v1) + 1 has no wrap, as vLLM's q_gemm.cu reads it
 *     (zeros[i] + zero_offset); AutoGPTQ's torch dequant wraps it
 *     ((stored + 1) & maxq), and GPTQModel's v1 -> v2 converter reads a
 *     stored maxq as zero 0. The two differ only in an asymmetric v1 group
 *     whose true zero is 0 (no negative weight); every checkpoint measured
 *     here is symmetric. davros follows vLLM, the server these checkpoints
 *     are served by and compared against, and either reading fits Q5_0.
 *     scales  [groups, out] F16; group of k: g_idx[k], else k / g
 *
 * GGUF blocks hold 32 inputs of one output with one F16 scale, so a block
 * is exact when its 32 inputs share one group:
 *   - 4-bit, every zero 8 (GPTQ sym): Q4_0, nibble q, scale s;
 *   - 4-bit otherwise (AWQ, GPTQ asym): Q5_0, code q - z + 16 (q - z lies
 *     in [-16, 14] for GPTQ's z = stored + 1 <= 16, [-15, 15] for AWQ);
 *   - 8-bit, every zero 128 (GPTQ sym): Q8_0, int8 q - 128, scale s.
 * Any other linear (act-order g_idx that mixes groups inside a block,
 * 8-bit asymmetric zeros) is dequantized to F32 and requantized to Q8_0
 * as llama.cpp's quantize_row_q8_0 does: within about 0.56 of a Q8_0 step
 * of the checkpoint's values (half a step, plus the F16 rounding of the
 * block scale d = amax / 127: 127 |d - fp16(d)| at most), not equal to
 * them.
 *
 * FP8 (DeepSeek-V3 / Qwen3 "fp8" with weight_scale_inv per 128x128 block;
 * compressed-tensors "float-quantized" with weight_scale per tensor or per
 * output): W = e4m3(w) * scale, rounded to F16. F16 keeps 10 mantissa bits
 * against E4M3's 3, so the only change is the rounding of the product
 * (relative RMS 1.3e-4 on Qwen3-1.7B-FP8; Q8_0 would be 5.6e-3).
 */
#include "core/hf_quant.h"
#include "backend/to_q8_0.h"
#include "core/f16.h"
#include "core/fp8.h"
#include "core/gguf_reader.h"
#include "quant/kquant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ── quantization_config ─────────────────────────────────────────────────── */

/* 1 when v is a string equal to s ignoring ASCII case ("GEMM" vs "gemm"). */
static int str_eq_nocase(const JsonValue *v, const char *s) {
    if (!v || v->type != JV_STR || v->len != strlen(s)) return 0;
    for (size_t i = 0; i < v->len; i++) {
        char a = v->s[i], b = s[i];
        if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
        if (a != b) return 0;
    }
    return 1;
}

static long qc_int(const JsonValue *qc, const char *key, long def) {
    const JsonValue *v = json_value_get(qc, key);
    return v && v->type == JV_NUM ? strtol(v->s, NULL, 10) : def;
}

static int qc_false(const JsonValue *qc, const char *key) {
    const JsonValue *v = json_value_get(qc, key);
    return v && v->type == JV_BOOL && !v->b;
}

/* A JSON array of two positive integers into b; 0 when v is not one. */
static int int_pair(const JsonValue *v, int *b) {
    if (!v || v->type != JV_ARR || v->n != 2) return 0;
    for (int i = 0; i < 2; i++) {
        if (v->v[i].type != JV_NUM) return 0;
        long x = strtol(v->v[i].s, NULL, 10);
        if (x <= 0 || x > 65536) return 0;
        b[i] = (int)x;
    }
    return 1;
}

/* "fp8" (weight_block_size) and compressed-tensors "float-quantized" (8-bit
 * float weights per tensor, channel or block) into q. */
static TernaryError fp8_config(HfQuant *q, const JsonValue *qc, int ct) {
    q->method = HF_QUANT_FP8;
    q->bits = 8;
    if (!ct) {
        const JsonValue *fmt = json_value_get(qc, "fmt");
        const JsonValue *bs = json_value_get(qc, "weight_block_size");
        if ((fmt && !str_eq_nocase(fmt, "e4m3")) ||
            (bs && bs->type != JV_NULL && !int_pair(bs, q->block))) {
            fprintf(stderr, "[hf] quantization_config: davros reads fp8 checkpoints in e4m3 "
                            "with a weight_block_size of two positive integers or none\n");
            return TN_ERR_UNSUPPORTED;
        }
        return TN_OK;
    }
    const JsonValue *groups = json_value_get(qc, "config_groups");
    if (!str_eq_nocase(json_value_get(qc, "format"), "float-quantized") || !groups ||
        groups->type != JV_OBJ || groups->n == 0) {
        fprintf(stderr, "[hf] quantization_config: of compressed-tensors, davros reads the "
                        "float-quantized (FP8) format only\n");
        return TN_ERR_UNSUPPORTED;
    }
    for (int i = 0; i < groups->n; i++) {
        const JsonValue *w = json_value_get(&groups->v[i], "weights");
        const JsonValue *st = w ? json_value_get(w, "strategy") : NULL;
        const JsonValue *bs = w ? json_value_get(w, "block_structure") : NULL;
        int block[2] = { 0, 0 };
        if (!w || qc_int(w, "num_bits", 0) != 8 || !str_eq_nocase(json_value_get(w, "type"), "float") ||
            !(str_eq_nocase(st, "tensor") || str_eq_nocase(st, "channel") ||
              (str_eq_nocase(st, "block") && int_pair(bs, block))) ||
            (i > 0 && (block[0] != q->block[0] || block[1] != q->block[1]))) {
            fprintf(stderr, "[hf] quantization_config: compressed-tensors group '%s' is not 8-bit "
                            "float weights per tensor, channel or block (one block size)\n",
                    groups->keys[i]);
            return TN_ERR_UNSUPPORTED;
        }
        q->block[0] = block[0];
        q->block[1] = block[1];
    }
    return TN_OK;
}

/* compressed-tensors nvfp4-pack-quantized: every group 4-bit float weights,
 * tensor_group strategy, groups of 16 (llm-compressor's NVFP4 and
 * NVFP4A16 schemes). Input activations, when quantized, are dropped:
 * davros quantizes its own. */
static TernaryError nvfp4_config(HfQuant *q, const JsonValue *qc) {
    q->method = HF_QUANT_NVFP4;
    q->bits = 4;
    q->group_size = 16;
    const JsonValue *groups = json_value_get(qc, "config_groups");
    if (!groups || groups->type != JV_OBJ || groups->n == 0) {
        fprintf(stderr, "[hf] quantization_config: nvfp4-pack-quantized needs config_groups\n");
        return TN_ERR_INVALID_CONFIG;
    }
    for (int i = 0; i < groups->n; i++) {
        const JsonValue *w = json_value_get(&groups->v[i], "weights");
        if (!w || qc_int(w, "num_bits", 0) != 4 || qc_int(w, "group_size", 0) != 16 ||
            !str_eq_nocase(json_value_get(w, "type"), "float") ||
            !str_eq_nocase(json_value_get(w, "strategy"), "tensor_group")) {
            fprintf(stderr, "[hf] quantization_config: compressed-tensors group '%s' is not "
                            "NVFP4 weights (4-bit float, tensor_group, groups of 16)\n",
                    groups->keys[i]);
            return TN_ERR_UNSUPPORTED;
        }
    }
    return TN_OK;
}

TernaryError hf_quant_config(HfQuant *q, const JsonValue *cfg) {
    memset(q, 0, sizeof(*q));
    const JsonValue *qc = json_value_get(cfg, "quantization_config");
    if (!qc || qc->type != JV_OBJ) return TN_OK;
    const JsonValue *m = json_value_get(qc, "quant_method");
    const int awq = str_eq_nocase(m, "awq"), gptq = str_eq_nocase(m, "gptq");
    if (str_eq_nocase(m, "fp8")) return fp8_config(q, qc, 0);
    if (str_eq_nocase(m, "compressed-tensors") &&
        str_eq_nocase(json_value_get(qc, "format"), "nvfp4-pack-quantized"))
        return nvfp4_config(q, qc);
    if (str_eq_nocase(m, "compressed-tensors")) return fp8_config(q, qc, 1);
    if (str_eq_nocase(m, "modelopt")) {
        fprintf(stderr, "[hf] quantization_config: NVIDIA ModelOpt checkpoints (NVFP4, FP8) are "
                        "not read; compressed-tensors NVFP4 and FP8 are\n");
        return TN_ERR_UNSUPPORTED;
    }
    /* Other methods (GPT-OSS's mxfp4) are read from their tensors' dtypes. */
    if (!awq && !gptq) return TN_OK;
    q->method = awq ? HF_QUANT_AWQ : HF_QUANT_GPTQ;
    /* Checked as read: an int cast first would wrap 2^32 + 4 to 4. GPTQ's
     * "one group per output" is -1, and nothing else below 1. */
    const long bits = qc_int(qc, "bits", 0), group = qc_int(qc, "group_size", -1);
    if ((bits != 4 && bits != 8) || (group != -1 && (group < 1 || group > (1L << 20)))) {
        fprintf(stderr, "[hf] quantization_config: bits %ld, group_size %ld; davros reads 4 or 8 "
                        "bits and a group_size of -1 or 1 to 1048576\n", bits, group);
        return TN_ERR_UNSUPPORTED;
    }
    q->bits = (int)bits;
    q->group_size = (int)group;
    if (awq) {
        const JsonValue *ver = json_value_get(qc, "version");
        if ((ver && !str_eq_nocase(ver, "gemm")) || q->bits != 4 || q->group_size <= 0 ||
            qc_false(qc, "zero_point")) {
            fprintf(stderr, "[hf] quantization_config: davros reads AWQ \"gemm\" checkpoints of 4 "
                            "bits with groups and zero points\n");
            return TN_ERR_UNSUPPORTED;
        }
        return TN_OK;
    }
    const JsonValue *fmt = json_value_get(qc, "checkpoint_format");
    const JsonValue *marlin = json_value_get(qc, "is_marlin_format");
    if (fmt && !str_eq_nocase(fmt, "gptq") && !str_eq_nocase(fmt, "gptq_v2")) {
        fprintf(stderr, "[hf] quantization_config: GPTQ checkpoint_format '%s' is not read "
                        "(gptq and gptq_v2 are)\n", fmt->type == JV_STR ? fmt->s : "?");
        return TN_ERR_UNSUPPORTED;
    }
    if (marlin && marlin->type == JV_BOOL && marlin->b) {
        fprintf(stderr, "[hf] quantization_config: davros does not read Marlin-packed GPTQ "
                        "checkpoints\n");
        return TN_ERR_UNSUPPORTED;
    }
    q->zero_offset = str_eq_nocase(fmt, "gptq_v2") ? 0 : 1;
    return TN_OK;
}

/* ── Reading the parts ───────────────────────────────────────────────────── */

/* Word i of an I32 tensor (safetensors data may be misaligned). */
static uint32_t word(const StEntry *e, size_t i) {
    uint32_t v;
    memcpy(&v, (const uint8_t *)e->data + 4 * i, 4);
    return v;
}

static uint16_t scale_bits(const StEntry *s, size_t i) {
    uint16_t h;
    memcpy(&h, (const uint8_t *)s->data + 2 * i, 2);
    return h;
}

/* AWQ: output o of a word of 8 is nibble k_awq_nibble[o] (AWQ_REVERSE_ORDER). */
static const int k_awq_nibble[8] = { 0, 4, 1, 5, 2, 6, 3, 7 };

/* The linear being read: shape, group map and the code and zero of an
 * (input, output) pair. */
typedef struct {
    const HfQuant      *q;
    const HfQuantParts *p;
    uint64_t rows, cols, groups;
    int32_t *gidx;               /* [cols]: the group of each input */
    int16_t *zero;               /* [groups][rows]: zero points, unpacked */
} Lin;

/* The codes of inputs [32b, 32b + 32) of every output into c, c[j * 32 + i]
 * for output j, input 32b + i. Both layouts keep these inputs' words
 * together (AWQ: 32 rows of qweight; GPTQ: 32 / (32 / bits) rows), so the
 * file is read in order. */
static void codes_block(const Lin *L, uint64_t b, uint8_t *c) {
    const StEntry *qw = L->p->qweight;
    if (L->q->method == HF_QUANT_AWQ) {
        const uint64_t wpr = L->rows / 8;   /* words per qweight row (one input) */
        for (int i = 0; i < 32; i++) {
            const uint64_t k = b * 32 + (uint64_t)i;
            for (uint64_t w8 = 0; w8 < wpr; w8++) {
                const uint32_t w = word(qw, (size_t)(k * wpr + w8));
                for (int o = 0; o < 8; o++)
                    c[(w8 * 8 + (uint64_t)o) * 32 + (uint64_t)i] =
                        (uint8_t)((w >> (4 * k_awq_nibble[o])) & 15u);
            }
        }
        return;
    }
    const int bits = L->q->bits, per = 32 / bits;
    const uint32_t mask = (1u << bits) - 1u;
    for (int r = 0; r < 32 / per; r++) {
        const uint64_t kw = b * 32 / (uint64_t)per + (uint64_t)r;
        for (uint64_t j = 0; j < L->rows; j++) {
            const uint32_t w = word(qw, (size_t)(kw * L->rows + j));
            for (int i = 0; i < per; i++)
                c[j * 32 + (uint64_t)(r * per + i)] = (uint8_t)((w >> (bits * i)) & mask);
        }
    }
}

static int zero_unpack(const Lin *L, uint64_t g, uint64_t j) {
    if (L->q->method == HF_QUANT_AWQ) {
        const uint32_t w = word(L->p->qzeros, (size_t)(g * (L->rows / 8) + j / 8));
        return (int)((w >> (4 * k_awq_nibble[j % 8])) & 15u);
    }
    const int bits = L->q->bits, per = 32 / bits;
    const uint32_t w = word(L->p->qzeros, (size_t)(g * (L->rows / (uint64_t)per) + j / (uint64_t)per));
    return (int)((w >> (bits * (int)(j % (uint64_t)per))) & ((1u << bits) - 1u)) + L->q->zero_offset;
}

/* Shapes and dtypes of the parts, rows/cols/groups, and the group map. */
static TernaryError lin_open(Lin *L, const HfQuant *q, const HfQuantParts *p, const char *label) {
    memset(L, 0, sizeof(*L));
    L->q = q;
    L->p = p;
    const StEntry *w = p->qweight, *z = p->qzeros, *s = p->scales;
    if (!w || !z || !s || w->dtype != GGUF_TYPE_I32 || z->dtype != GGUF_TYPE_I32 ||
        s->dtype != GGUF_TYPE_F16 || w->n_dims != 2 || z->n_dims != 2 || s->n_dims != 2 ||
        (p->g_idx && (p->g_idx->dtype != GGUF_TYPE_I32 || p->g_idx->n_dims != 1))) {
        fprintf(stderr, "[hf] %s: needs I32 qweight and qzeros and F16 scales (2-D), and an I32 "
                        "g_idx if any\n", label);
        return TN_ERR_INVALID_WEIGHTS;
    }
    const uint64_t per = (uint64_t)(32 / q->bits);
    if (q->method == HF_QUANT_AWQ) {
        L->cols = w->shape[0];
        L->rows = w->shape[1] * 8;
    } else {
        L->cols = w->shape[0] * per;
        L->rows = w->shape[1];
    }
    L->groups = s->shape[0];
    const uint64_t g = q->group_size > 0 ? (uint64_t)q->group_size : L->cols;
    const uint64_t zcols = q->method == HF_QUANT_AWQ ? L->rows / 8 : L->rows / per;
    if (L->cols == 0 || L->rows == 0 || L->cols % 32 != 0 || L->rows % per != 0 ||
        s->shape[1] != L->rows || z->shape[0] != L->groups || z->shape[1] != zcols ||
        L->groups == 0 || (!p->g_idx && L->groups != (L->cols + g - 1) / g) ||
        (p->g_idx && p->g_idx->shape[0] != L->cols) || L->cols > (1u << 30)) {
        fprintf(stderr, "[hf] %s: qweight, qzeros, scales%s shapes do not agree (inputs a "
                        "multiple of 32, group size %d)\n",
                label, p->g_idx ? ", g_idx" : "", q->group_size);
        return TN_ERR_INVALID_WEIGHTS;
    }
    L->gidx = (int32_t *)malloc((size_t)L->cols * sizeof(int32_t));
    if (!L->gidx) return TN_ERR_OOM;
    for (uint64_t k = 0; k < L->cols; k++) {
        const int64_t gi = p->g_idx ? (int64_t)(int32_t)word(p->g_idx, (size_t)k) : (int64_t)(k / g);
        if (gi < 0 || (uint64_t)gi >= L->groups) {
            fprintf(stderr, "[hf] %s: g_idx[%llu] = %lld is outside the %llu groups\n", label,
                    (unsigned long long)k, (long long)gi, (unsigned long long)L->groups);
            free(L->gidx);
            L->gidx = NULL;
            return TN_ERR_INVALID_WEIGHTS;
        }
        L->gidx[k] = (int32_t)gi;
    }
    L->zero = (int16_t *)malloc((size_t)(L->groups * L->rows) * sizeof(int16_t));
    if (!L->zero) {
        free(L->gidx);
        L->gidx = NULL;
        return TN_ERR_OOM;
    }
    for (uint64_t gi = 0; gi < L->groups; gi++)
        for (uint64_t j = 0; j < L->rows; j++)
            L->zero[gi * L->rows + j] = (int16_t)zero_unpack(L, gi, j);
    return TN_OK;
}

static int zero_at(const Lin *L, uint64_t g, uint64_t j) { return L->zero[g * L->rows + j]; }

/* ── Writing blocks ──────────────────────────────────────────────────────── */

/* 1 when every block of 32 inputs lies in one group. */
static int blocks_uniform(const Lin *L) {
    for (uint64_t k = 0; k < L->cols; k += 32)
        for (int i = 1; i < 32; i++)
            if (L->gidx[k + (uint64_t)i] != L->gidx[k]) return 0;
    return 1;
}

/* 1 when every zero point equals want. */
static int zeros_all(const Lin *L, int want) {
    for (uint64_t g = 0; g < L->groups; g++)
        for (uint64_t j = 0; j < L->rows; j++)
            if (zero_at(L, g, j) != want) return 0;
    return 1;
}

/* Block (j, b) of an exact type from its 32 codes q: the inputs of output
 * j in one group. */
static void put_exact(const Lin *L, int type, uint64_t j, uint64_t b, const uint8_t *q,
                      uint8_t *o) {
    const uint64_t g = (uint64_t)L->gidx[b * 32];
    const uint16_t d = scale_bits(L->p->scales, (size_t)(g * L->rows + j));
    const int z = zero_at(L, g, j);
    memcpy(o, &d, 2);
    if (type == GGUF_TYPE_Q8_0) {
        for (int i = 0; i < 32; i++) o[2 + i] = (uint8_t)(int8_t)(q[i] - z);
        return;
    }
    if (type == GGUF_TYPE_Q4_0) {
        for (int i = 0; i < 16; i++) o[2 + i] = (uint8_t)(q[i] | (q[16 + i] << 4));
        return;
    }
    /* Q5_0: [d][qh u32][qs 16]; code c = q - z + 16, low nibble in qs (input
     * i in the low half of byte i, input i + 16 in its high half), bit 4 in
     * qh bit i. */
    uint32_t qh = 0;
    uint8_t *qs = o + 6;
    for (int i = 0; i < 32; i++) {
        const int c = q[i] - z + 16;
        if (i < 16) qs[i] = (uint8_t)(c & 15);
        else qs[i - 16] = (uint8_t)(qs[i - 16] | ((c & 15) << 4));
        qh |= (uint32_t)((c >> 4) & 1) << i;
    }
    memcpy(o + 2, &qh, 4);
}

/* Block (j, b) requantized to Q8_0 from the dequantized values of its 32
 * codes q; sc is the scales as F32, [groups][rows]. */
static void put_requant(const Lin *L, uint64_t j, uint64_t b, const uint8_t *q, const float *sc,
                        uint8_t *o) {
    float x[32];
    for (int i = 0; i < 32; i++) {
        const uint64_t g = (uint64_t)L->gidx[b * 32 + (uint64_t)i];
        x[i] = (float)(q[i] - zero_at(L, g, j)) * sc[g * L->rows + j];
    }
    kq_quantize_rows(GGUF_TYPE_Q8_0, x, o, 1, 32, NULL);
}

TernaryError hf_quant_repack(const HfQuant *q, const HfQuantParts *p, const char *label,
                             HfQuantOut *out) {
    memset(out, 0, sizeof(*out));
    Lin L;
    TernaryError e = lin_open(&L, q, p, label);
    if (e != TN_OK) return e;
    int type = GGUF_TYPE_Q8_0, exact = 0;
    if (blocks_uniform(&L)) {
        exact = 1;
        if (q->bits == 4) type = zeros_all(&L, 8) ? GGUF_TYPE_Q4_0 : GGUF_TYPE_Q5_0;
        else if (!zeros_all(&L, 128)) exact = 0;
    }
    const size_t bb = type == GGUF_TYPE_Q4_0 ? 18 : type == GGUF_TYPE_Q5_0 ? 22 : 34;
    const uint64_t nb = L.cols / 32;
    const size_t bytes = (size_t)(L.rows * nb) * bb;
    uint8_t *d = (uint8_t *)calloc(1, bytes);
    uint8_t *codes = (uint8_t *)malloc((size_t)L.rows * 32);
    float *sc = exact ? NULL : (float *)malloc((size_t)(L.groups * L.rows) * sizeof(float));
    if (!d || !codes || (!exact && !sc)) {
        free(d);
        free(codes);
        free(sc);
        free(L.gidx);
        free(L.zero);
        return TN_ERR_OOM;
    }
    for (size_t i = 0; sc && i < (size_t)(L.groups * L.rows); i++)
        sc[i] = tn_f16_to_f32(scale_bits(p->scales, i));
    /* Block column by block column: the 32 inputs' codes for every output
     * are unpacked once, then written out row by row. */
    for (uint64_t b = 0; b < nb; b++) {
        codes_block(&L, b, codes);
        for (uint64_t j = 0; j < L.rows; j++) {
            uint8_t *o = d + (size_t)(j * nb + b) * bb;
            if (exact) put_exact(&L, type, j, b, codes + j * 32, o);
            else put_requant(&L, j, b, codes + j * 32, sc, o);
        }
    }
    free(codes);
    free(sc);
    free(L.gidx);
    free(L.zero);
    out->type = type;
    out->rows = L.rows;
    out->cols = L.cols;
    out->data = d;
    out->bytes = bytes;
    out->exact = exact;
    return TN_OK;
}

/* ── FP8 ─────────────────────────────────────────────────────────────────── */

/* Element i of an F32 or BF16 scale tensor. */
static float scale_f32(const StEntry *s, size_t i) {
    if (s->dtype == GGUF_TYPE_F32) {
        float f;
        memcpy(&f, (const uint8_t *)s->data + 4 * i, 4);
        return f;
    }
    uint16_t h;
    memcpy(&h, (const uint8_t *)s->data + 2 * i, 2);
    const uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

TernaryError hf_fp8_to_f16(const HfQuant *q, const StEntry *w, const StEntry *scale,
                           const char *label, uint16_t **f16) {
    *f16 = NULL;
    if (w->n_dims != 2 || !scale || (scale->dtype != GGUF_TYPE_F32 && scale->dtype != GGUF_TYPE_BF16)) {
        fprintf(stderr, "[hf] %s: an FP8 linear needs 2 dims and an F32 or BF16 weight scale\n",
                label);
        return TN_ERR_INVALID_WEIGHTS;
    }
    const uint64_t rows = w->shape[0], cols = w->shape[1];
    if (rows == 0 || cols == 0) {
        fprintf(stderr, "[hf] %s: an FP8 linear of %llu x %llu has no weights\n", label,
                (unsigned long long)rows, (unsigned long long)cols);
        return TN_ERR_INVALID_WEIGHTS;
    }
    uint64_t sn = 1;
    for (int i = 0; i < scale->n_dims; i++) sn *= scale->shape[i];
    /* Which scale a weight takes: one, one per output, or one per block. */
    uint64_t br = 0, bc = 0;   /* block (rows, cols); 0: per tensor */
    if (sn == 1) {
        br = bc = 0;
    } else if (sn == rows && (scale->n_dims == 1 || scale->shape[1] == 1)) {
        br = 1;
        bc = cols;
    } else if (q->block[0] > 0 && scale->n_dims == 2 &&
               scale->shape[0] == (rows + (uint64_t)q->block[0] - 1) / (uint64_t)q->block[0] &&
               scale->shape[1] == (cols + (uint64_t)q->block[1] - 1) / (uint64_t)q->block[1]) {
        br = (uint64_t)q->block[0];
        bc = (uint64_t)q->block[1];
    } else {
        fprintf(stderr, "[hf] %s: weight scale of %llu values fits neither a tensor, an output "
                        "nor a %dx%d block layout\n",
                label, (unsigned long long)sn, q->block[0], q->block[1]);
        return TN_ERR_INVALID_WEIGHTS;
    }
    uint16_t *o = (uint16_t *)malloc((size_t)(rows * cols) * sizeof(uint16_t));
    if (!o) return TN_ERR_OOM;
    float lut[256];
    for (int i = 0; i < 256; i++) lut[i] = tn_e4m3_to_f32((uint8_t)i);
    const uint8_t *src = (const uint8_t *)w->data;
    const uint64_t run = br ? bc : cols, scols = br ? (cols + bc - 1) / bc : 1;
    for (uint64_t r = 0; r < rows; r++)
        for (uint64_t c0 = 0; c0 < cols; c0 += run) {
            const float sc = br ? scale_f32(scale, (size_t)((r / br) * scols + c0 / bc))
                                : scale_f32(scale, 0);
            const uint64_t c1 = c0 + run < cols ? c0 + run : cols;
            for (uint64_t c = c0; c < c1; c++)
                o[r * cols + c] = dv_float_to_half(lut[src[r * cols + c]] * sc);
        }
    *f16 = o;
    return TN_OK;
}

/* ── NVFP4 (compressed-tensors) ──────────────────────────────────────────── */

TernaryError hf_nvfp4_to_f16(const StEntry *packed, const StEntry *scale, const StEntry *global,
                             const char *label, uint16_t **f16) {
    static const float e2m1[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    *f16 = NULL;
    if (packed->n_dims != 2 || packed->dtype != GGUF_TYPE_I8 || !scale || scale->n_dims != 2 ||
        scale->dtype != ST_DTYPE_F8_E4M3 || !global || global->dtype != GGUF_TYPE_F32 ||
        global->size_bytes != 4) {
        fprintf(stderr, "[hf] %s: an NVFP4 linear needs a 2-dim U8 weight_packed, an F8_E4M3 "
                        "weight_scale and one F32 weight_global_scale\n", label);
        return TN_ERR_INVALID_WEIGHTS;
    }
    const uint64_t rows = packed->shape[0], cols = packed->shape[1] * 2;
    if (rows == 0 || cols % 16 != 0 || scale->shape[0] != rows || scale->shape[1] != cols / 16) {
        fprintf(stderr, "[hf] %s: NVFP4 weight_scale [%llu, %llu] does not match %llu x %llu "
                        "weights in groups of 16\n", label,
                (unsigned long long)scale->shape[0], (unsigned long long)scale->shape[1],
                (unsigned long long)rows, (unsigned long long)cols);
        return TN_ERR_INVALID_WEIGHTS;
    }
    float g;
    memcpy(&g, global->data, 4);
    if (!(g > 0.0f) || !isfinite(g)) {
        fprintf(stderr, "[hf] %s: NVFP4 weight_global_scale %g is not a positive number\n",
                label, (double)g);
        return TN_ERR_INVALID_WEIGHTS;
    }
    uint16_t *o = (uint16_t *)malloc((size_t)(rows * cols) * sizeof(uint16_t));
    if (!o) return TN_ERR_OOM;
    const uint8_t *pk = (const uint8_t *)packed->data, *sc = (const uint8_t *)scale->data;
    for (uint64_t r = 0; r < rows; r++)
        for (uint64_t c0 = 0; c0 < cols; c0 += 16) {
            /* scale / global in float32, as _dequantize divides before it
             * multiplies the codes. */
            const float s = tn_e4m3_to_f32(sc[r * (cols / 16) + c0 / 16]) / g;
            for (uint64_t c = c0; c < c0 + 16; c++) {
                const uint8_t b = pk[(r * cols + c) / 2], nib = (uint8_t)(c % 2 ? b >> 4 : b & 15);
                const float v = (nib & 8 ? -e2m1[nib & 7] : e2m1[nib & 7]) * s;
                o[r * cols + c] = dv_float_to_half(v);
            }
        }
    *f16 = o;
    return TN_OK;
}
