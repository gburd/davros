#ifndef TN_THREAD_POOL_H
#define TN_THREAD_POOL_H

#include "core/platform.h"
#include <stdbool.h>
#include <stdatomic.h>

/**
 * Task function signature for thread pool dispatch.
 *
 * @param arg       Opaque user data passed through from dispatch
 * @param thread_id Which worker thread is executing (0-based)
 * @param start     Start index of this thread's work slice (inclusive)
 * @param end       End index of this thread's work slice (exclusive)
 */
typedef void (*tn_task_fn)(void *arg, int thread_id, int start, int end);

struct xtc_par;   /* libxtc's xtc_par_t (<xtc_par.h>) */

/**
 * The SIMD pool: libxtc's data-parallel pool (xtc_par, ROADMAP 2.10) of
 * num_threads participants, num_threads - 1 OS threads plus the
 * dispatching thread. A dispatch cuts its items into chunks that every
 * participant claims, so a thread that lost its core claims fewer; the
 * dispatch waits only for the threads that joined it.
 */
typedef struct {
    struct xtc_par *par;     /* NULL for a one-thread pool (dispatches run inline) */
    int num_threads;         /* participants: the pool's threads + the dispatcher */

    /* Load accounting (/metrics davros_simd_pool_*): wall time inside
     * threadpool_dispatch, the part of it the caller spent waiting for
     * joined workers after its own last chunk (xtc_par's join time), and
     * dispatches. Written by the caller thread only; read from any thread. */
    atomic_llong dispatch_ns;
    atomic_llong barrier_ns;
    atomic_llong dispatches;
} ThreadPool;

/* Totals since create (any thread; NULL tp gives zeros). */
void threadpool_load(const ThreadPool *tp, long long *dispatch_ns, long long *barrier_ns,
                     long long *dispatches);

/**
 * Create a thread pool with n worker threads.
 * Returns NULL on allocation or thread creation failure.
 */
ThreadPool *threadpool_create(int n);

/* threadpool_create with the n - 1 pool threads pinned, thread i to
 * cpus[i] (xtc_par's cpus; cpus NULL: not pinned). The dispatching
 * thread (participant 0) is its caller's: pin it there. NULL when a CPU
 * cannot be used. */
ThreadPool *threadpool_create_ex(int n, const int *cpus);

/**
 * Dispatch work across the pool.
 *
 * Calls fn on consecutive chunks [start, end) that cover 0..total once,
 * from whichever participants claim them, and returns when every chunk is
 * done. fn must not depend on which thread or chunk computes an item;
 * thread_id (0..num_threads-1) is unique among concurrent calls, so it can
 * index per-thread scratch.
 *
 * @param tp    Thread pool
 * @param fn    Task function called by each worker
 * @param arg   Opaque data forwarded to fn
 * @param total Number of work items to distribute
 */
void threadpool_dispatch(ThreadPool *tp, tn_task_fn fn, void *arg, int total);

/**
 * threadpool_dispatch with chunks of `chunk` items (the last may be
 * shorter). chunk <= 0 picks threadpool_chunk_size(tp, total). tp may be
 * NULL (runs fn(arg, 0, 0, total) inline).
 */
void threadpool_dispatch_chunked(ThreadPool *tp, tn_task_fn fn, void *arg,
                                 int total, int chunk);

/** About TP_CHUNKS_PER_THREAD chunks per thread; a multiple of 8 items once that is >= 8. */
int threadpool_chunk_size(const ThreadPool *tp, int total);

/**
 * Destroy the thread pool. Signals all workers to exit and joins them.
 * Frees all resources. tp is invalid after this call.
 */
void threadpool_destroy(ThreadPool *tp);

#endif /* TN_THREAD_POOL_H */
