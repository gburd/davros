#include "threading/thread_pool.h"
#include "threading/cpu_plan.h"

#include <stdlib.h>
#include <string.h>
#include <xtc.h>
#include <xtc_dump.h>
#include <xtc_par.h>

/*
 * The SIMD pool on libxtc's xtc_par (ROADMAP 2.10, 2026-12-02): N-1 OS
 * worker threads plus the dispatching thread, which works too (so N
 * threads on N cores, never N+1).
 *
 * xtc_par has the shape davros's own pool had (libxtc report 21.1 asked
 * for it): a dispatch's items in chunks every participant claims, so a
 * thread whose core another process took claims fewer instead of holding
 * up a fixed slice; a join that waits only for the threads that took
 * part; a poll between dispatches, then a sleep. Measured against
 * davros's pool before it went (interleaved, 6-8 rounds, SmolLM2-1.7B
 * Q8_0 decode): floki i7-12800H 4 P-core threads 25.62 against 25.63
 * tok/s, 6 threads 28.64 against 28.82; a c7i.4xlarge 8 threads 33.24
 * against 33.39; all inside the A/A noise.
 *
 * Polling. While the pool's threads have their cores to themselves, a
 * poll of TP_SPIN_US covers the gaps between the dispatches of one decode
 * step (on wixa, ARM, a third of a step's gaps last 32-256 us, and a 50 us
 * poll parked and woke the workers for each: 1.4-2.4% of decode). When the
 * pool uses every hardware thread (both SMT siblings of each core), a poll
 * steals a slot a sibling is computing on: it does not poll.
 *
 * Shared cores. A poller that keeps losing its core to another process
 * opens xtc_par's contended window (report 33): since libxtc 2.7 a lease
 * of TP_CONTENDED_MS for that thread alone, renewed while the kernel's
 * run delay for it keeps growing, during which it polls spin / 6. A
 * c7i.4xlarge (8 pool threads on CPUs 0-7, SmolLM2-1.7B Q8_0 decode, 8
 * interleaved rounds) with a busy loop on CPU 3: 36.77 tok/s with the
 * window off, 37.30 with 2.7's default 50 ms lease (+1.5%), 38.27 with
 * 1 s (+4.0%, every round). On the quiet host every arm read
 * 46.42-46.49, as did every arm with a 2 ms burst on CPU 3 every 1.1 s
 * (the stray the trigger must not mistake for a competitor).
 *
 * Pool-wide (TP_CONTENDED_WIDE; xtc_par's contended_pool, libxtc
 * v2026.12.25): one thread's arming opens every thread's window, as 2.6's
 * did, and each thread still renews its own. A pinned pool ignores it.
 * The same host and decode against the per-thread lease (256 tokens,
 * interleaved rounds, paired medians): a busy loop on CPU 3 +1.1% (24
 * rounds, the fastest arm in 19); a busy loop on each of the pool's
 * eight CPUs +2.5% (8 rounds, the fastest in all 8); the quiet host +0.6%
 * and the 2 ms stray -0.2%, both inside the spread of two runs of one
 * build (16 and 24 rounds). libxtc measured +3.9% for the busy core on a
 * bare-metal host, and a loss on its own bench with every CPU busy,
 * which this decode does not show.
 */

/* Chunks per participant: more lets the others absorb a slow thread's
 * share, fewer saves claims. Overridable with DAVROS_POOL_CHUNKS (A/B aid). */
#define TP_CHUNKS_PER_THREAD 8
/* Poll budget before sleeping while the threads keep their cores.
 * Overridable with DAVROS_POOL_SPIN_US (A/B aid). */
#define TP_SPIN_US 300
/* The contended window's length. Overridable with DAVROS_POOL_CONTENDED_MS
 * (A/B aid), which takes xtc_par's meaning of contended_ns: below 0 the
 * window is off, 0 is libxtc's default (a 50 ms lease), above 0 the length. */
#define TP_CONTENDED_MS 1000
/* 1: one thread's arming opens every thread's window (xtc_par's
 * contended_pool). Overridable with DAVROS_POOL_CONTENDED_WIDE (A/B aid):
 * 0 keeps each thread's window its own. */
#define TP_CONTENDED_WIDE 1

/* A positive integer from the environment, else `def`. */
static int env_int(const char *name, int def) {
    const char *e = getenv(name);
    if (!e || !*e) return def;
    int v = atoi(e);
    return v >= 0 ? v : def;
}

static int tp_chunks_per_thread(void) {
    static atomic_int s = -1;
    int v = atomic_load(&s);
    if (v < 0) {
        int c = env_int("DAVROS_POOL_CHUNKS", TP_CHUNKS_PER_THREAD);
        v = c > 0 ? c : 1;
        atomic_store(&s, v);
    }
    return v;
}

ThreadPool *threadpool_create(int n) { return threadpool_create_ex(n, NULL); }

ThreadPool *threadpool_create_ex(int n, const int *cpus) {
    if (n <= 0) return NULL;
    ThreadPool *tp = calloc(1, sizeof(ThreadPool));
    if (!tp) return NULL;
    tp->num_threads = n;
    atomic_init(&tp->dispatch_ns, 0);
    atomic_init(&tp->barrier_ns, 0);
    atomic_init(&tp->dispatches, 0);
    if (n == 1) return tp;   /* every dispatch runs inline */
    xtc_par_opts_t o = XTC_PAR_OPTS_INIT;
    o.n_workers = n;
    o.cpus = cpus;
    o.spin_ns = n >= tn_cpu_physical_cores() * 2
                    ? 0 : (int64_t)env_int("DAVROS_POOL_SPIN_US", TP_SPIN_US) * 1000;
    o.chunks_per_worker = tp_chunks_per_thread();
    const char *ce = getenv("DAVROS_POOL_CONTENDED_MS");
    o.contended_ns = (int64_t)(ce && *ce ? atoi(ce) : TP_CONTENDED_MS) * 1000000;
    o.contended_pool = env_int("DAVROS_POOL_CONTENDED_WIDE", TP_CONTENDED_WIDE) != 0;
    o.name = "simd";
    if (xtc_par_create(&o, &tp->par) != XTC_OK) {
        free(tp);
        return NULL;
    }
    return tp;
}

void threadpool_load(const ThreadPool *tp, long long *dispatch_ns, long long *barrier_ns,
                     long long *dispatches) {
    *dispatch_ns = tp ? atomic_load(&((ThreadPool *)tp)->dispatch_ns) : 0;
    *barrier_ns = tp ? atomic_load(&((ThreadPool *)tp)->barrier_ns) : 0;
    *dispatches = tp ? atomic_load(&((ThreadPool *)tp)->dispatches) : 0;
}

int threadpool_chunk_size(const ThreadPool *tp, int total) {
    int nt = tp ? tp->num_threads : 1;
    int c = (total + nt * tp_chunks_per_thread() - 1) / (nt * tp_chunks_per_thread());
    if (c >= 8) c = (c + 7) & ~7;  /* whole SIMD row groups */
    return c < 1 ? 1 : c;
}

void threadpool_dispatch_chunked(ThreadPool *tp, tn_task_fn fn, void *arg,
                                 int total, int chunk) {
    if (!fn || total <= 0) return;
    if (!tp || !tp->par) { fn(arg, 0, 0, total); return; }
    if (chunk <= 0) chunk = threadpool_chunk_size(tp, total);
    long long t_begin = (long long)xtc_clock_mono();
    /* xtc_par calls fn as worker 0 (the caller) .. n-1: the per-thread
     * scratch indexing the tasks use. Its join time is the barrier. */
    xtc_par_stat_t s0 = XTC_PAR_STAT_INIT, s1 = XTC_PAR_STAT_INIT;
    (void)xtc_par_stat(tp->par, &s0);
    /* XTC_E_STATE: a dispatch overlapping one in flight (another thread, or
     * from inside fn), which is a davros bug: nothing ran, and returning
     * would hand the caller stale output. Not inline either: that would
     * reuse worker 0's scratch of the dispatch in flight. */
    int rc = xtc_par_run(tp->par, (xtc_par_fn)fn, arg, total, chunk);
    XTC_ASSERT_F(rc == XTC_OK, "[threading] the simd pool refused a dispatch of %d items (%d): "
                 "a dispatch overlapped one in flight", total, rc);
    (void)xtc_par_stat(tp->par, &s1);
    long long t_end = (long long)xtc_clock_mono();
    atomic_fetch_add_explicit(&tp->dispatch_ns, t_end - t_begin, memory_order_relaxed);
    atomic_fetch_add_explicit(&tp->barrier_ns, s1.join_ns - s0.join_ns, memory_order_relaxed);
    atomic_fetch_add_explicit(&tp->dispatches, 1, memory_order_relaxed);
}

void threadpool_dispatch(ThreadPool *tp, tn_task_fn fn, void *arg, int total) {
    if (!tp || !fn || total <= 0) return;
    threadpool_dispatch_chunked(tp, fn, arg, total, 0);
}

void threadpool_destroy(ThreadPool *tp) {
    if (!tp) return;
    xtc_par_destroy(tp->par);
    free(tp);
}
