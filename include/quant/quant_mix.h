#ifndef DAVROS_QUANT_QUANT_MIX_H
#define DAVROS_QUANT_QUANT_MIX_H

/*
 * quant/quant_mix: which GGUF type each tensor of a model gets for a
 * llama.cpp file type (Q4_K_M, Q3_K_S, Q8_0 ...), ported from llama.cpp's
 * src/llama-quant.cpp at 7d7f028 (tensor_allows_quantization,
 * llama_tensor_get_type, tensor_type_fallback, llama_ftype_get_default_type)
 * for the file types whose tensor types davros can write (quant/kquant.h):
 * F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q2_K_S, Q3_K_S/M/L,
 * Q4_K_S/M, Q5_K_S/M, Q6_K.  The IQ mixes are refused.
 *
 * The _M/_L mixes count attn_v and ffn_down tensors as they go, so tensors
 * must be passed in llama.cpp's order (qmix_name_cmp) and each exactly once.
 */

#include <stdint.h>

/* llama.cpp's llama_ftype values. */
enum {
    QMIX_FTYPE_ALL_F32 = 0, QMIX_FTYPE_F16 = 1, QMIX_FTYPE_Q4_0 = 2, QMIX_FTYPE_Q4_1 = 3,
    QMIX_FTYPE_Q8_0 = 7, QMIX_FTYPE_Q5_0 = 8, QMIX_FTYPE_Q5_1 = 9, QMIX_FTYPE_Q2_K = 10,
    QMIX_FTYPE_Q3_K_S = 11, QMIX_FTYPE_Q3_K_M = 12, QMIX_FTYPE_Q3_K_L = 13,
    QMIX_FTYPE_Q4_K_S = 14, QMIX_FTYPE_Q4_K_M = 15, QMIX_FTYPE_Q5_K_S = 16,
    QMIX_FTYPE_Q5_K_M = 17, QMIX_FTYPE_Q6_K = 18, QMIX_FTYPE_Q2_K_S = 21, QMIX_FTYPE_BF16 = 32,
    /* davros's own: LookAtMyQuant trellis codes at k = 1..4 bits for the
     * attention and FFN projections (quant/trellis.h), Q8_0 for the
     * embedding and output head.  Numbered past llama.cpp's. */
    QMIX_FTYPE_TR1 = 1001, QMIX_FTYPE_TR2 = 1002, QMIX_FTYPE_TR3 = 1003, QMIX_FTYPE_TR4 = 1004
};

/* A tensor type of the plan that is a trellis code at k bits: written as
 * GGUF_TYPE_DV_TRELLIS (one group, the built-in table for k).  Never a
 * GGUFType; qmix_trellis_k() tells them apart. */
#define QMIX_TYPE_TR(k) (1100 + (k))

/* k (1..4) of a QMIX_TYPE_TR type, else 0. */
int qmix_trellis_k(int type);

/* Whether a trellis code can hold this tensor: a 2-D attention or FFN
 * projection whose width the RHT covers. */
int qmix_trellis_fits(const char *name, int n_dims, int64_t ne0);

/* A --tensor-type override: tensors whose name matches pattern get type. */
typedef struct {
    const char *pattern;   /* lowercased, as llama-quantize stores it */
    int type;              /* GGUFType */
} QmixOverride;

typedef struct {
    int ftype;
    int pure;                    /* --pure: every quantizable tensor gets the default type */
    int has_imatrix;
    int falcon;                  /* general.architecture is falcon */
    int is_70b;                  /* llama.cpp's LLM_TYPE_70B for this arch and shape */
    int n_gqa, n_expert, n_layer;
    int has_tied_embeddings;     /* no output.weight: token_embd takes the output's type */
    const QmixOverride *ov;
    int n_ov;
    /* Running counts, as llama.cpp keeps them. */
    int n_attention_wv, i_attention_wv, i_ffn_down, i_ffn_gate, i_ffn_up;
    int n_fallback;
} QmixState;

/* Name (case-insensitive) of a file type to its value and canonical name
 * ("Q4_K" is Q4_K_M, as in llama-quantize).  0, or -1 if unknown or not
 * one davros writes. */
int qmix_ftype_parse(const char *s, int *ftype, const char **canon);

/* A GGUF type name (case-insensitive, "q8_0") to its GGUFType, or "TR1"..
 * "TR4" to QMIX_TYPE_TR(k); -1 if unknown or not one davros writes. */
int qmix_type_parse(const char *s);

/* The default tensor type of a file type. */
int qmix_default_type(int ftype);

/* Whether llama.cpp quantizes this tensor at all (2-D+ weights, not norms,
 * routers, conv kernels, position embeddings ...). */
int qmix_allows(const char *name, int n_dims);

/* llama.cpp's weights_map order: by layer number (non-layer tensors first),
 * then name.  For qsort over const char *. */
int qmix_name_cmp(const char *a, const char *b);

/* Fills the counts that depend on the whole tensor list (attn_v count, tied
 * embeddings).  Call once with every tensor name before qmix_tensor_type. */
void qmix_prepare(QmixState *qs, const char *const *names, int n);

/* The type tensor `name` (ne0 columns, GGUF type cur_type) is written as.
 * A tensor qmix_allows refuses keeps cur_type.  A trellis type goes only to
 * a 2-D attention or FFN projection whose width has a Hadamard
 * construction (quant/rht.h); anything else asked for one gets Q8_0 (F16
 * when its rows are not whole Q8_0 blocks), counted as a fallback when an
 * override asked for it. */
int qmix_tensor_type(QmixState *qs, const char *name, int n_dims, int64_t ne0, int cur_type);

/* Whether a --tensor-type pattern matches a tensor name: the pattern must
 * be one or more whole dot-separated parts of the name (output matches
 * output.weight, not blk.0.attn_output.weight). */
int qmix_pattern_matches(const char *name, const char *pattern);

/* The index of the first --tensor-type override that matches name, or -1. */
int qmix_override_index(const QmixState *qs, const char *name);

/* Whether a tensor of this name and type needs importance weights
 * (llama.cpp: Q2_K tensors of a Q2_K_S file). */
int qmix_requires_imatrix(const char *name, int type, int ftype);

#endif /* DAVROS_QUANT_QUANT_MIX_H */
