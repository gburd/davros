#ifndef TN_THREAD_POOL_H
#define TN_THREAD_POOL_H

#include "core/platform.h"
#include <stdbool.h>
#include <stdatomic.h>

/* POSIX threads; on Windows, MSVC builds get libxtc's compat <pthread.h>
 * (SRWLOCK, CONDITION_VARIABLE, _beginthreadex). */
#include <pthread.h>

/**
 * Task function signature for thread pool dispatch.
 *
 * @param arg       Opaque user data passed through from dispatch
 * @param thread_id Which worker thread is executing (0-based)
 * @param start     Start index of this thread's work slice (inclusive)
 * @param end       End index of this thread's work slice (exclusive)
 */
typedef void (*tn_task_fn)(void *arg, int thread_id, int start, int end);

typedef struct xtc_notify TpNotify;   /* libxtc's xtc_notify_t (<xtc_sync.h>) */
struct xtc_par;                       /* libxtc's xtc_par_t (<xtc_par.h>) */

/* One worker's parking state, a cache line of its own. */
typedef struct {
    TpNotify  *wake;     /* the dispatcher signals it while `parked` is set */
    atomic_int parked;   /* 1 while the worker sleeps (or is about to) on `wake` */
    char       pad[64 - sizeof(void *) - sizeof(atomic_int)];
} TpWorker;

/**
 * Thread pool for parallel work distribution.
 *
 * N-1 OS threads plus the dispatching thread. A dispatch cuts its items
 * into chunks that every participant claims from one counter, so a thread
 * that lost its core simply claims fewer; the dispatch waits only for the
 * workers that joined it (see thread_pool.c for the gate protocol).
 */
typedef struct {
    /* DAVROS_POOL=xtc_par (ROADMAP 2.10 A/B): the dispatches run on
     * libxtc's xtc_par pool instead of the threads below, which are then
     * not started. NULL: davros's own pool. */
    struct xtc_par *par;
    pthread_t *threads;
    TpWorker  *workers;      /* [num_workers] */
    TpNotify  *done;         /* the last leaving worker wakes a parked dispatcher */
    int num_threads;         /* participants: num_workers + the dispatcher */
    int num_workers;         /* OS threads, num_threads - 1 */
    long long spin_ns;       /* poll this long before parking; 0 when all HT siblings are in use */
    atomic_llong contended_until;   /* xtc_clock_mono ns: poll briefly until then (thread_pool.c) */
    void *worker_args;       /* [num_workers] thread start arguments */

    /* The current dispatch: written by the dispatcher before it opens the gate. */
    tn_task_fn task_fn;
    void *task_arg;
    int task_total, task_chunk, task_nchunks;
    atomic_int next;         /* the next unclaimed chunk */

    /* epoch << 32 | TP_GATE_CLOSED | joined workers still running. */
    atomic_ullong gate;
    atomic_int    caller_parked;
    atomic_bool   shutdown;

    /* Load accounting (/metrics davros_simd_pool_*): wall time inside
     * threadpool_dispatch, the part of it the caller spent waiting for
     * joined workers after the last chunk was claimed, and dispatches.
     * Written by the caller thread only; read from any thread. */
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
 * cpus[i] (xtc_thread_set_cpus; cpus NULL: not pinned). The dispatching
 * thread (participant n - 1) is its caller's: pin it there. A CPU that
 * cannot be used leaves that thread unpinned. */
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
