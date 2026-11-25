/*
 * ov/ov_ir.c: the in-memory OpenVINO IR v11 writer (ov/ov_ir.h).
 */
#include "ov/ov_ir.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const ET[] = { "f32", "f16", "i8", "u4", "i64" };
static const char *const PREC[] = { "FP32", "FP16", "I8", "U4", "I64" };

/* Grows p to hold need elements. NULL (p untouched, still owned by the
 * caller) when realloc fails. */
static void *grow(void *p, size_t *cap, size_t need, size_t elem) {
    if (need <= *cap) return p;
    size_t c = *cap ? *cap : 4096;
    while (c < need) c *= 2;
    void *q = realloc(p, c * elem);
    if (!q) return NULL;
    *cap = c;
    return q;
}

/* Appends printf output to one of the two XML strings; on allocation
 * failure sets *oom and appends nothing. */
static void put(int *oom, char **s, size_t *n, size_t *cap, const char *fmt, ...) {
    for (;;) {
        if (*oom) return;
        char *g = (char *)grow(*s, cap, *n + 256, 1);
        if (!g) { *oom = 1; return; }
        *s = g;
        va_list ap;
        va_start(ap, fmt);
        int k = vsnprintf(*s + *n, *cap - *n, fmt, ap);
        va_end(ap);
        if (k < 0) { *oom = 1; return; }
        if (*n + (size_t)k < *cap) { *n += (size_t)k; return; }
        g = (char *)grow(*s, cap, *n + (size_t)k + 1, 1);
        if (!g) { *oom = 1; return; }
        *s = g;
    }
}

#define PUT_L(ir, ...) put(&(ir)->oom, &(ir)->layers, &(ir)->layers_n, &(ir)->layers_cap, __VA_ARGS__)
#define PUT_E(ir, ...) put(&(ir)->oom, &(ir)->edges, &(ir)->edges_n, &(ir)->edges_cap, __VA_ARGS__)

static void port(OvIr *ir, int id, OvElem e, int rank, const int64_t *dims) {
    PUT_L(ir, "<port id=\"%d\" precision=\"%s\">", id, PREC[e]);
    for (int i = 0; i < rank; i++) PUT_L(ir, "<dim>%lld</dim>", (long long)dims[i]);
    PUT_L(ir, "</port>");
}

/* A new node's id. After a failure (ir->oom) every call returns node 0,
 * a dummy, so a builder may keep going and check ovir_finish once. */
static int new_node(OvIr *ir, OvElem e, int rank, const int64_t *dims, int out_port) {
    if (rank < 0 || rank > OVIR_MAX_RANK) ir->oom = 1;
    if (!ir->nodes) {
        ir->nodes = (OvIrNode *)calloc(64, sizeof(OvIrNode));
        if (!ir->nodes) { ir->oom = 1; return 0; }
        ir->nodes_cap = 64;
    }
    if (ir->oom) return 0;
    size_t cap = (size_t)ir->nodes_cap;
    OvIrNode *g = (OvIrNode *)grow(ir->nodes, &cap, (size_t)ir->n_nodes + 1, sizeof(OvIrNode));
    if (!g) { ir->oom = 1; return 0; }
    ir->nodes = g;
    ir->nodes_cap = (int)cap;
    OvIrNode *n = &ir->nodes[ir->n_nodes];
    memset(n, 0, sizeof(*n));
    n->elem = e;
    n->rank = rank;
    if (rank) memcpy(n->dims, dims, (size_t)rank * sizeof(int64_t));
    n->out_port = out_port;
    return ir->n_nodes++;
}

int ovir_param(OvIr *ir, const char *name, OvElem e, int rank, const int64_t *dims) {
    int id = new_node(ir, e, rank, dims, 0);
    PUT_L(ir, "<layer id=\"%d\" name=\"%s\" type=\"Parameter\" version=\"opset1\"><data shape=\"",
          id, name);
    for (int i = 0; i < rank; i++) PUT_L(ir, i ? ",%lld" : "%lld", (long long)dims[i]);
    PUT_L(ir, "\" element_type=\"%s\"/><output>", ET[e]);
    port(ir, 0, e, rank, dims);
    PUT_L(ir, "</output></layer>");
    return id;
}

int ovir_const(OvIr *ir, OvElem e, int rank, const int64_t *dims, const void *data,
               size_t bytes) {
    /* 64-byte aligned offsets, so every constant starts on a cache line. */
    size_t off = (ir->w_n + 63) & ~(size_t)63;
    uint8_t *g = ir->oom ? NULL : (uint8_t *)grow(ir->w, &ir->w_cap, off + bytes, 1);
    if (!g) {
        ir->oom = 1;
        return new_node(ir, e, rank, dims, 0);
    }
    ir->w = g;
    memset(ir->w + ir->w_n, 0, off - ir->w_n);
    memcpy(ir->w + off, data, bytes);
    ir->w_n = off + bytes;
    int id = new_node(ir, e, rank, dims, 0);
    PUT_L(ir, "<layer id=\"%d\" name=\"c%d\" type=\"Const\" version=\"opset1\"><data "
              "element_type=\"%s\" shape=\"", id, id, ET[e]);
    for (int i = 0; i < rank; i++) PUT_L(ir, i ? ",%lld" : "%lld", (long long)dims[i]);
    PUT_L(ir, "\" offset=\"%zu\" size=\"%zu\"/><output>", off, bytes);
    port(ir, 0, e, rank, dims);
    PUT_L(ir, "</output></layer>");
    return id;
}

int ovir_const_i64(OvIr *ir, int n, const int64_t *vals) {
    int64_t d = n;
    return ovir_const(ir, OVE_I64, 1, &d, vals, (size_t)n * sizeof(int64_t));
}

int ovir_const_f32(OvIr *ir, float v) {
    int64_t d = 1;
    return ovir_const(ir, OVE_F32, 1, &d, &v, sizeof(v));
}

int ovir_scalar_i64(OvIr *ir, int64_t v) {
    return ovir_const(ir, OVE_I64, 0, NULL, &v, sizeof(v));
}

int ovir_op(OvIr *ir, const char *type, const char *opset, const char *attrs, int n_in,
            const int *in, OvElem e, int rank, const int64_t *dims) {
    int id = new_node(ir, e, rank, dims, n_in);
    PUT_L(ir, "<layer id=\"%d\" name=\"l%d\" type=\"%s\" version=\"%s\">", id, id, type, opset);
    if (attrs && attrs[0]) PUT_L(ir, "<data %s/>", attrs);
    PUT_L(ir, "<input>");
    for (int i = 0; i < n_in; i++) {
        const OvIrNode *src = &ir->nodes[in[i]];
        port(ir, i, src->elem, src->rank, src->dims);
        PUT_E(ir, "<edge from-layer=\"%d\" from-port=\"%d\" to-layer=\"%d\" to-port=\"%d\"/>",
              in[i], src->out_port, id, i);
    }
    PUT_L(ir, "</input><output>");
    port(ir, n_in, e, rank, dims);
    PUT_L(ir, "</output></layer>");
    return id;
}

void ovir_result(OvIr *ir, int in) {
    const OvIrNode src = ir->nodes[in];
    int id = new_node(ir, src.elem, src.rank, src.dims, -1);
    PUT_L(ir, "<layer id=\"%d\" name=\"out%d\" type=\"Result\" version=\"opset1\"><input>", id, id);
    port(ir, 0, src.elem, src.rank, src.dims);
    PUT_L(ir, "</input></layer>");
    PUT_E(ir, "<edge from-layer=\"%d\" from-port=\"%d\" to-layer=\"%d\" to-port=\"0\"/>",
          in, src.out_port, id);
}

char *ovir_finish(OvIr *ir, size_t *len) {
    char *s = NULL;
    size_t n = 0, cap = 0;
    int oom = ir->oom;
    put(&oom, &s, &n, &cap, "<?xml version=\"1.0\"?><net name=\"davros\" version=\"11\"><layers>");
    char *g = oom ? NULL : (char *)grow(s, &cap, n + ir->layers_n + ir->edges_n + 64, 1);
    if (!g) {
        free(s);
        return NULL;
    }
    s = g;
    memcpy(s + n, ir->layers, ir->layers_n);
    n += ir->layers_n;
    put(&oom, &s, &n, &cap, "</layers><edges>");
    if (!oom) {
        memcpy(s + n, ir->edges, ir->edges_n);
        n += ir->edges_n;
    }
    put(&oom, &s, &n, &cap, "</edges></net>");
    if (oom) {
        free(s);
        return NULL;
    }
    *len = n;
    return s;
}

void ovir_free(OvIr *ir) {
    free(ir->layers);
    free(ir->edges);
    free(ir->w);
    free(ir->nodes);
    memset(ir, 0, sizeof(*ir));
}
