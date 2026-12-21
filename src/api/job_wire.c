/*
 * api/job_wire.c: an encoder job's data as bytes (api/job_wire.h).
 */
#include "api/job_wire.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void put(JobWire *w, const void *src, size_t n) {
    if (w->oom) return;
    if (w->n + n > w->cap) {
        size_t c = w->cap ? w->cap : 256;
        while (c < w->n + n) c *= 2;
        unsigned char *np = (unsigned char *)realloc(w->p, c);
        if (!np) { w->oom = 1; return; }
        w->p = np;
        w->cap = c;
    }
    memcpy(w->p + w->n, src, n);
    w->n += n;
}

void job_wire_byte(JobWire *w, unsigned char b) { put(w, &b, 1); }

void job_wire_int(JobWire *w, int v) {
    int32_t x = v;
    put(w, &x, sizeof(x));
}

void job_wire_ints(JobWire *w, const int *v, int n) {
    job_wire_int(w, n);
    for (int i = 0; i < n; i++) job_wire_int(w, v[i]);
}

void job_wire_floats(JobWire *w, const float *v, int n) {
    job_wire_int(w, n);
    if (n > 0) put(w, v, (size_t)n * sizeof(float));
}

static int get(JobWireRd *r, void *dst, size_t n) {
    if (r->bad || n > r->n - r->off) { r->bad = 1; return -1; }
    memcpy(dst, r->p + r->off, n);
    r->off += n;
    return 0;
}

int job_wire_get_int(JobWireRd *r) {
    int32_t x = 0;
    return get(r, &x, sizeof(x)) == 0 ? (int)x : 0;
}

int *job_wire_get_ints(JobWireRd *r, int max, int *n) {
    *n = 0;
    int k = job_wire_get_int(r);
    if (r->bad || k < 0 || k > max || (size_t)k > (r->n - r->off) / sizeof(int32_t)) {
        r->bad = 1;
        return NULL;
    }
    if (k == 0) return NULL;
    int *v = (int *)malloc((size_t)k * sizeof(int));
    if (!v) { r->bad = 1; return NULL; }
    for (int i = 0; i < k; i++) v[i] = job_wire_get_int(r);
    *n = k;
    return v;
}

void job_wire_get_floats(JobWireRd *r, float *dst, int n) {
    if (job_wire_get_int(r) != n || n < 0) { r->bad = 1; return; }
    if (n > 0) (void)get(r, dst, (size_t)n * sizeof(float));
}
