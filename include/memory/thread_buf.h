#ifndef TN_THREAD_BUF_H
#define TN_THREAD_BUF_H

/*
 * memory/thread_buf — grow-only scratch buffers, one per thread (2026-11-15).
 *
 * Kernels that are not handed a RunState (q8_0_act.c, matmul_q4k.c,
 * moe_experts.c, top_p.c) keep a scratch buffer between calls so the hot
 * path does not malloc. A file-scope static made two forward passes in one
 * process (a CPU and a GPU device thread, or two engines) overwrite each
 * other's scratch; with one buffer per thread each dispatching thread has
 * its own. Kernels the SIMD pool runs do not call tn_thread_buf(): the
 * dispatching thread grows the buffer before threadpool_dispatch and hands
 * the pointer to the workers in the task's argument struct. Sampling does
 * call it on pool workers (batch_core consume, one session per task), so
 * each worker grows its own.
 *
 * A thread's buffers are freed when it exits (a pthread key destructor), so
 * device threads that come and go do not leak them. Use:
 *
 *     static TN_THREAD_LOCAL TnThreadBuf s_buf;
 *     float *p = (float *)tn_thread_buf(&s_buf, n * sizeof(float));
 */

#include "core/platform.h"
#include <stddef.h>

typedef struct TnThreadBuf {
    void               *p;      /* TN_SIMD_ALIGN-aligned, or NULL */
    size_t              cap;    /* bytes at p */
    struct TnThreadBuf *next;   /* this thread's registered buffers */
    int                 registered;
} TnThreadBuf;

/* At least `bytes` of scratch from `b`, which must be a TN_THREAD_LOCAL
 * variable. NB: contents are not kept when the buffer grows. Returns NULL
 * on allocation failure (b keeps its old buffer) or for bytes == 0. */
void *tn_thread_buf(TnThreadBuf *b, size_t bytes);

#endif /* TN_THREAD_BUF_H */
