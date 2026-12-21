#ifndef DAVROS_API_JOB_WIRE_H
#define DAVROS_API_JOB_WIRE_H

/*
 * api/job_wire — the request data and results of an encoder job as bytes,
 * for --isolate-engine (docs/design/engine-process.md section 1).
 *
 * An embeddings, rerank or decision job runs in the engine process, which
 * gets its inputs (token ids, decision markers) in the JobSpec's payload
 * and hands its outputs (vectors, scores) back after the EpDone of its
 * EP_DONE record. Both ends are the same binary, so values cross as host
 * int32 and float. Every count is written before its values, and a reader
 * checks each against what is left, so a truncated buffer sets bad
 * instead of reading past its end.
 */

#include <stddef.h>

typedef struct JobWire {
    unsigned char *p;   /* malloc'd; the caller frees it */
    size_t         n, cap;
    int            oom;   /* an append failed: p holds less than was written */
} JobWire;

typedef struct JobWireRd {
    const unsigned char *p;
    size_t               n, off;
    int                  bad;   /* a read ran past the end or met a bad count */
} JobWireRd;

void job_wire_byte(JobWire *w, unsigned char b);
void job_wire_int(JobWire *w, int v);
/* n, then the n values. */
void job_wire_ints(JobWire *w, const int *v, int n);
void job_wire_floats(JobWire *w, const float *v, int n);

int job_wire_get_int(JobWireRd *r);
/* A malloc'd copy of the next int array and its count in *n; NULL with *n
 * 0 for an empty one. Sets bad (and returns NULL) when the count is
 * negative or over max, or the values run past the end. */
int *job_wire_get_ints(JobWireRd *r, int max, int *n);
/* The next float array into dst, which holds n: bad unless it has n. */
void job_wire_get_floats(JobWireRd *r, float *dst, int n);

#endif /* DAVROS_API_JOB_WIRE_H */
