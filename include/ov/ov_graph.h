#ifndef DAVROS_OV_OV_GRAPH_H
#define DAVROS_OV_OV_GRAPH_H

/*
 * ov/ov_graph: a dense decoder's prompt chunk as one static OpenVINO graph
 * (docs/design/npu-openvino.md, ROADMAP 5.7), for the davros-openvino
 * module and tools/ov_prefill. Header-only users link src/ov/ov_graph.c and
 * src/ov/ov_ir.c; nothing else of davros.
 *
 * The graph runs every layer of the model for C rows, one sequence's
 * consecutive positions, and stops before the final norm (the host runs
 * the head). Its inputs, by index:
 *   0      x     [C][dim]            the rows' embeddings
 *   1, 2   cq sq [C][n_heads * hd]   RoPE cos and sin per query place
 *   3, 4   ck sk [C][n_kv * hd]      the same for the keys
 *   5      mask  [C][P + C]          additive attention mask (0 or -30000)
 *   6 + 2l, 7 + 2l   (P > 0 only) layer l's past K and V, [n_kv][P][hd]
 * and its outputs, by index:
 *   0      x     [C][dim]            hidden states after the last layer
 *   1 + 2l, 2 + 2l   layer l's K (after RoPE) and V of the rows, [n_kv][C][hd]
 * P is the past positions the graph reads: 0 for a chunk at position 0
 * (no KV input), else the slot's context. The mask says which past and
 * which chunk positions a row sees.
 *
 * Projections: Q8_0 keeps its codes (i8 and f16 scales), Q4_0 its nibbles
 * (u4, zero point 8, f16 scales), the NPU plugin's compressed matmul
 * patterns; every other type is dequantized and stored as i8 blocks of
 * 32 with an f16 scale (amax / 127), Q4_K in the loader's x8 layout read
 * back to rows first.
 */

#include "core/config.h"
#include "core/moe_config.h"
#include "core/weights.h"
#include "ov/ov_ir.h"

#include <stddef.h>

#define OV_GRAPH_IN_X    0
#define OV_GRAPH_IN_CQ   1
#define OV_GRAPH_IN_SQ   2
#define OV_GRAPH_IN_CK   3
#define OV_GRAPH_IN_SK   4
#define OV_GRAPH_IN_MASK 5
#define OV_GRAPH_IN_PAST 6

/* n_elems values of GGUF type gguf_type as F32 (DvHost.dequant): 0, or -1. */
typedef int (*OvDequantFn)(float *out, const void *data, int gguf_type, size_t n_elems);

/* NULL when ov_graph_build can build this model, else why not. */
const char *ov_graph_supported(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc);

/* Builds the graph for C rows reading P past positions into ir (zeroed by
 * the caller). Returns 0, or -1 with the reason in err. */
int ov_graph_build(OvIr *ir, const Config *cfg, const TransformerWeights *w, int C, int P,
                   OvDequantFn dequant, char *err, size_t err_cap);

/* The RoPE tables of rows at positions pos0 .. pos0 + C - 1 (rows past n
 * repeat row n - 1's angles; they are padding): cq and sq [C][n_heads * hd],
 * ck and sk [C][n_kv * hd], from the base frequencies freq [hd / 2]. */
void ov_graph_rope(const Config *cfg, const float *freq, int C, int pos0, int n, float *cq,
                   float *sq, float *ck, float *sk);

/* The mask [C][P + C] of n rows at positions pos0 .. pos0 + n - 1: row r
 * sees past positions [0, pos0) and chunk rows [0, r]; padding rows see
 * their own position only. */
void ov_graph_mask(int C, int P, int pos0, int n, float *mask);

#endif /* DAVROS_OV_OV_GRAPH_H */
