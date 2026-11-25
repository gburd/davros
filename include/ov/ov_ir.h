#ifndef DAVROS_TOOLS_OV_IR_H
#define DAVROS_TOOLS_OV_IR_H

/*
 * tools/ov_ir: writes an OpenVINO IR v11 model into memory, for
 * ov_core_read_model_from_memory_buffer (docs/design/npu-openvino.md). The
 * OpenVINO C API cannot build a graph op by op, so the NPU tools describe
 * their graph here: every node has one output whose element type and static
 * shape the caller states, and constants are copied into one weights buffer
 * that the IR's Const layers point into by offset.
 *
 * Allocation failure aborts the process (these are tools, not the engine).
 */

#include <stddef.h>
#include <stdint.h>

typedef enum { OVE_F32 = 0, OVE_F16, OVE_I8, OVE_U4, OVE_I64 } OvElem;

#define OVIR_MAX_RANK 4

typedef struct {
    OvElem  elem;
    int     rank;
    int64_t dims[OVIR_MAX_RANK];
    int     out_port;   /* the port id of the node's output */
} OvIrNode;

typedef struct {
    char     *layers, *edges;
    size_t    layers_n, layers_cap, edges_n, edges_cap;
    uint8_t  *w;        /* the weights buffer the Const layers point into */
    size_t    w_n, w_cap;
    OvIrNode *nodes;
    int       n_nodes, nodes_cap;
} OvIr;

/* A Parameter (a model input) of the given type and shape. Returns its id. */
int ovir_param(OvIr *ir, const char *name, OvElem e, int rank, const int64_t *dims);

/* A Const over a copy of bytes (elements of e, packed: two u4 per byte, the
 * even element in the low nibble). Returns its id. */
int ovir_const(OvIr *ir, OvElem e, int rank, const int64_t *dims, const void *data,
               size_t bytes);

/* A rank-1 i64 Const (shapes, axes, orders). */
int ovir_const_i64(OvIr *ir, int n, const int64_t *vals);

/* A [1] f32 Const. */
int ovir_const_f32(OvIr *ir, float v);

/* A rank-0 (scalar) i64 Const (Gather's axis). */
int ovir_scalar_i64(OvIr *ir, int64_t v);

/* An op of opset `opset` with n_in inputs (node ids) and the attribute XML
 * `attrs` (the inside of <data .../>, "" for none). The caller states the
 * output's type and shape. Returns its id. */
int ovir_op(OvIr *ir, const char *type, const char *opset, const char *attrs, int n_in,
            const int *in, OvElem e, int rank, const int64_t *dims);

/* Marks node `in` as a model output. */
void ovir_result(OvIr *ir, int in);

/* The finished XML (caller frees) and its length. The weights stay in
 * ir->w[0 .. ir->w_n); free them with ovir_free after the model is compiled
 * and no longer read. */
char *ovir_finish(OvIr *ir, size_t *len);

void ovir_free(OvIr *ir);

#endif /* DAVROS_TOOLS_OV_IR_H */
