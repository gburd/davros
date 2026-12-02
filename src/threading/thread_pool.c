#include "threading/thread_pool.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <xtc.h>
#include <xtc_par.h>
#include <xtc_sync.h>
#include <xtc_thread.h>

/*
 * The SIMD pool: N-1 OS worker threads plus the dispatching thread, which
 * works too (so N threads on N cores, never N+1).
 *
 * A dispatch cuts its items into chunks (about TP_CHUNKS_PER_THREAD per
 * thread) that every participant claims from one atomic counter. A thread
 * that runs slowly or late, because another process shares its core, claims
 * fewer chunks instead of holding up a fixed slice of its own. Measured
 * 2026-11-21 on arnold (8 threads in 8 cores, one busy loop on one of them):
 * the old fixed-slice pool, which waited for every worker at a spin barrier,
 * fell from 14.2 to 4.0 tok/s on SmolLM2-1.7B and from 87 to 2.8 on
 * SmolLM2-135M.
 *
 * The gate. The dispatcher waits only for workers that joined the dispatch,
 * never for one that has not woken up yet. `gate` packs the dispatch epoch
 * (high 32 bits), TP_GATE_CLOSED and the count of joined workers still
 * inside the dispatch. The dispatcher publishes the task, then stores a new
 * epoch with the gate open and the count 0. A worker that sees the new epoch
 * joins with a CAS that bumps the count only while the gate is open and the
 * epoch is unchanged, claims chunks until none are left, and leaves by
 * decrementing the count. When the dispatcher finds no chunk left to claim
 * it closes the gate (no more joins) and waits for the count to reach 0. A
 * worker that wakes after the close skips the dispatch: every chunk is
 * already claimed. The task fields are only read by joined workers, so the
 * next dispatch may overwrite them once the count is 0.
 *
 * Waiting. Between dispatches a worker polls the gate, then parks on its
 * own xtc_notify; the dispatcher wakes parked workers after opening the
 * gate. The dispatcher's own wait for the joined workers polls the same
 * way, then parks on `done`. How long to poll depends on whether the pool's
 * threads have their cores to themselves. While they do, a poll of
 * spin_ns (TP_SPIN_US) covers the gaps between the dispatches of one
 * decode step (on wixa, ARM, most are under 16 us but a third of a step's
 * gaps last 32-256 us, and a 50 us poll parked and woke the workers for
 * each: 1.4-2.4% of decode). Once a polling thread sees its own clock jump
 * (TP_PREEMPT_US between two reads that are a few microseconds apart),
 * something else ran on its core, and for TP_CONTENDED_MS every thread
 * polls only TP_SPIN_SHORT_US. A thread that parks quickly uses little CPU,
 * so on a shared core the kernel runs it soon after the wake (a sleeper's
 * lag credit), and the chunk claim keeps whatever it misses from stalling
 * the others; a thread that polls long competes with the other process for
 * its core and loses that credit. Both park hand-offs are Dekker-style
 * (store own flag, then load the other side's word, all seq_cst), so a wake
 * is never lost; a stray stored signal only costs one extra gate check.
 */

#define TP_GATE_CLOSED (1ull << 31)
#define TP_GATE_COUNT  (TP_GATE_CLOSED - 1)
#define TP_GATE_EPOCH(g) ((unsigned)((g) >> 32))

/* Chunks per participant: more lets the others absorb a slow thread's
 * share, fewer saves claims. Overridable with DAVROS_POOL_CHUNKS (A/B aid). */
#define TP_CHUNKS_PER_THREAD 8
/* Poll budget before parking while the threads keep their cores: longer
 * than a decode step's gaps between dispatches, shorter than the time
 * between steps of a quiet server. Overridable with DAVROS_POOL_SPIN_US
 * (A/B aid). */
#define TP_SPIN_US 300
/* The budget for TP_CONTENDED_MS after a polling thread lost its core. */
#define TP_SPIN_SHORT_US 50
#define TP_CONTENDED_MS 1000
/* A gap this long between two clock reads of one poll loop (a few
 * microseconds apart when the thread runs) means it was descheduled. */
#define TP_PREEMPT_US 200
/* Polls between clock reads while spinning. */
#define TP_SPIN_CLOCK_EVERY 64

/*
 * Count distinct (physical_id, core_id) pairs from /proc/cpuinfo.
 * Returns logical core count as fallback if /proc/cpuinfo is unavailable.
 */
static int detect_physical_cores(void) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return xtc_ncpus();
    int phys_ids[512], core_ids[512], count = 0;
    int cur_phys = -1, cur_core = -1;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "physical id", 11) == 0) {
            char *p = strchr(line, ':');
            if (p) cur_phys = (int)strtol(p + 1, NULL, 10);
        } else if (strncmp(line, "core id", 7) == 0) {
            char *p = strchr(line, ':');
            if (p) cur_core = (int)strtol(p + 1, NULL, 10);
            if (cur_phys >= 0 && cur_core >= 0 && count < 512) {
                int found = 0;
                for (int i = 0; i < count; i++) {
                    if (phys_ids[i] == cur_phys && core_ids[i] == cur_core) {
                        found = 1; break;
                    }
                }
                if (!found) {
                    phys_ids[count] = cur_phys;
                    core_ids[count] = cur_core;
                    count++;
                }
            }
            cur_phys = -1; cur_core = -1;
        }
    }
    fclose(f);
    return count > 0 ? count : xtc_ncpus();
}

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
#  include <immintrin.h>
#  define CPU_RELAX() _mm_pause()
#elif defined(__aarch64__) && defined(__GNUC__)
/* isb stalls for tens of cycles, like x86 pause; an empty body made the
 * spin a few microseconds on ARM, so workers slept on the condvar between
 * the matmuls of one token and paid a futex wake for each. */
#  define CPU_RELAX() __asm__ __volatile__("isb" ::: "memory")
#elif defined(_M_ARM64)
#  include <intrin.h>
#  define CPU_RELAX() __isb(_ARM64_BARRIER_SY)   /* MSVC's form of the isb above */
#else
#  define CPU_RELAX() do {} while(0)
#endif

/* A positive integer from the environment, else `def`. */
static int env_int(const char *name, int def) {
    const char *e = getenv(name);
    if (!e || !*e) return def;
    int v = atoi(e);
    return v >= 0 ? v : def;
}

static int tp_chunks_per_thread(void) {
    static int v = -1;
    if (v < 0) {
        int c = env_int("DAVROS_POOL_CHUNKS", TP_CHUNKS_PER_THREAD);
        v = c > 0 ? c : 1;
    }
    return v;
}

/*
 * Poll until done(tp, arg) holds or the poll budget passes: tp->spin_ns, or
 * TP_SPIN_SHORT_US while the pool counts as contended. Returns 1 if it
 * holds. The clock is read every TP_SPIN_CLOCK_EVERY polls only; a jump
 * between two reads marks the pool contended (see the header).
 */
static int spin_until(const ThreadPool *tp, int (*done)(const ThreadPool *, unsigned),
                      unsigned arg) {
    if (tp->spin_ns <= 0) return done(tp, arg);
    ThreadPool *p = (ThreadPool *)tp;
    long long now = (long long)xtc_clock_mono();
    long long spin = tp->spin_ns;
    if (now < atomic_load_explicit(&p->contended_until, memory_order_relaxed) &&
        spin > TP_SPIN_SHORT_US * 1000LL)
        spin = TP_SPIN_SHORT_US * 1000LL;
    long long deadline = now + spin;
    for (;;) {
        for (int i = 0; i < TP_SPIN_CLOCK_EVERY; i++) {
            if (done(tp, arg)) return 1;
            CPU_RELAX();
        }
        long long t = (long long)xtc_clock_mono();
        if (t - now > TP_PREEMPT_US * 1000LL) {   /* it lost its core: park now */
            atomic_store_explicit(&p->contended_until, t + TP_CONTENDED_MS * 1000000LL,
                                  memory_order_relaxed);
            return done(tp, arg);
        }
        now = t;
        if (now >= deadline) return done(tp, arg);
    }
}

/* A new dispatch (or shutdown) since epoch `seen`. */
static int gate_moved(const ThreadPool *tp, unsigned seen) {
    ThreadPool *p = (ThreadPool *)tp;
    return atomic_load(&p->shutdown) || TP_GATE_EPOCH(atomic_load(&p->gate)) != seen;
}

/* The joined workers of epoch `epoch` have all left. */
static int gate_drained(const ThreadPool *tp, unsigned epoch) {
    (void)epoch;
    ThreadPool *p = (ThreadPool *)tp;
    return (atomic_load(&p->gate) & TP_GATE_COUNT) == 0;
}

/* Claim and run chunks of the current dispatch until none are left. */
static void run_chunks(ThreadPool *tp, int thread_id) {
    const int total = tp->task_total, chunk = tp->task_chunk, nchunks = tp->task_nchunks;
    for (;;) {
        int k = atomic_fetch_add_explicit(&tp->next, 1, memory_order_relaxed);
        if (k >= nchunks) return;
        int start = k * chunk;
        int end = total - start < chunk ? total : start + chunk;
        tp->task_fn(tp->task_arg, thread_id, start, end);
    }
}

/* Join epoch `epoch` if its gate is still open; 1 if joined. */
static int gate_join(ThreadPool *tp, unsigned epoch) {
    unsigned long long g = atomic_load_explicit(&tp->gate, memory_order_relaxed);
    for (;;) {
        if (TP_GATE_EPOCH(g) != epoch || (g & TP_GATE_CLOSED)) return 0;
        if (atomic_compare_exchange_weak_explicit(&tp->gate, &g, g + 1, memory_order_acquire,
                                                  memory_order_relaxed))
            return 1;
    }
}

/* Leave a joined dispatch; the last one out wakes a parked dispatcher. */
static void gate_leave(ThreadPool *tp) {
    unsigned long long g = atomic_fetch_sub(&tp->gate, 1ull) - 1;
    if ((g & TP_GATE_COUNT) == 0 && (g & TP_GATE_CLOSED) &&
        atomic_exchange(&tp->caller_parked, 0))
        (void)xtc_notify_signal(tp->done);
}

typedef struct {
    ThreadPool *tp;
    int         id;
    int         cpu;   /* pin to it at start; -1: not pinned */
} TpWorkerArg;

static void *worker_entry(void *opaque) {
    TpWorkerArg *wa = (TpWorkerArg *)opaque;
    ThreadPool *tp = wa->tp;
    const int id = wa->id;
    TpWorker *self = &tp->workers[id];
    unsigned seen = 0;
    if (wa->cpu >= 0) (void)xtc_thread_set_cpus(&wa->cpu, 1);

    for (;;) {
        /* Wait for a new epoch: poll, then park. */
        while (!spin_until(tp, gate_moved, seen)) {
            atomic_store(&self->parked, 1);
            if (gate_moved(tp, seen)) {
                atomic_store(&self->parked, 0);
                break;
            }
            (void)xtc_notify_wait(self->wake, -1);
        }
        if (atomic_load_explicit(&tp->shutdown, memory_order_acquire)) return NULL;
        seen = TP_GATE_EPOCH(atomic_load_explicit(&tp->gate, memory_order_relaxed));
        if (!gate_join(tp, seen)) continue;
        run_chunks(tp, id);
        gate_leave(tp);
    }
}

/* Free what threadpool_create made; the workers have been joined. */
static void tp_free(ThreadPool *tp) {
    if (tp->workers)
        for (int i = 0; i < tp->num_workers; i++) xtc_notify_destroy(tp->workers[i].wake);
    xtc_notify_destroy(tp->done);
    free(tp->workers);
    free(tp->worker_args);
    free(tp->threads);
    free(tp);
}

/* Stop and join the first `started` workers. */
static void tp_stop(ThreadPool *tp, int started) {
    atomic_store(&tp->shutdown, true);
    for (int i = 0; i < started; i++) (void)xtc_notify_signal(tp->workers[i].wake);
    for (int i = 0; i < started; i++) pthread_join(tp->threads[i], NULL);
}

/* DAVROS_POOL=xtc_par: the pool is libxtc's xtc_par (n - 1 threads and
 * the dispatcher, chunks_per_worker and spin as this pool's), read once. */
static int use_xtc_par(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("DAVROS_POOL");
        v = e && strcmp(e, "xtc_par") == 0;
    }
    return v;
}

/* The xtc_par form of threadpool_create; NULL when libxtc refuses it. */
static ThreadPool *par_create(ThreadPool *tp, int n, const int *cpus) {
    xtc_par_opts_t o = XTC_PAR_OPTS_INIT;
    o.n_workers = n;
    o.cpus = cpus;
    o.spin_ns = tp->spin_ns;
    o.chunks_per_worker = tp_chunks_per_thread();
    o.name = "simd";
    if (xtc_par_create(&o, &tp->par) != XTC_OK) {
        free(tp);
        return NULL;
    }
    tp->num_workers = 0;   /* no threads of this pool's own */
    return tp;
}

ThreadPool *threadpool_create(int n) { return threadpool_create_ex(n, NULL); }

ThreadPool *threadpool_create_ex(int n, const int *cpus) {
    if (n <= 0) return NULL;

    ThreadPool *tp = calloc(1, sizeof(ThreadPool));
    if (!tp) return NULL;
    tp->num_threads = n;
    tp->num_workers = n - 1;

    /* When the pool uses every hardware thread (both HT siblings of each
     * core), a poll steals a slot a sibling is computing on: park at once. */
    tp->spin_ns = n >= detect_physical_cores() * 2
                      ? 0 : (long long)env_int("DAVROS_POOL_SPIN_US", TP_SPIN_US) * 1000;
    atomic_init(&tp->gate, 0);
    atomic_init(&tp->next, 0);
    atomic_init(&tp->caller_parked, 0);
    atomic_init(&tp->shutdown, false);
    atomic_init(&tp->dispatch_ns, 0);
    atomic_init(&tp->barrier_ns, 0);
    atomic_init(&tp->dispatches, 0);
    atomic_init(&tp->contended_until, 0);
    if (n > 1 && use_xtc_par()) return par_create(tp, n, cpus);

    size_t nw = (size_t)(n > 1 ? n - 1 : 1);
    tp->threads = malloc(sizeof(pthread_t) * nw);
    tp->workers = calloc(nw, sizeof(TpWorker));
    tp->worker_args = calloc(nw, sizeof(TpWorkerArg));
    if (!tp->threads || !tp->workers || !tp->worker_args ||
        xtc_notify_create(&tp->done) != XTC_OK) {
        tp->num_workers = 0;
        tp_free(tp);
        return NULL;
    }
    for (int i = 0; i < tp->num_workers; i++) {
        if (xtc_notify_create(&tp->workers[i].wake) != XTC_OK) {
            tp->num_workers = i;
            tp_free(tp);
            return NULL;
        }
        atomic_init(&tp->workers[i].parked, 0);
    }
    TpWorkerArg *args = (TpWorkerArg *)tp->worker_args;
    for (int i = 0; i < tp->num_workers; i++) {
        args[i].tp = tp;
        args[i].id = i;
        args[i].cpu = cpus ? cpus[i] : -1;
        if (pthread_create(&tp->threads[i], NULL, worker_entry, &args[i]) != 0) {
            tp_stop(tp, i);
            tp_free(tp);
            return NULL;
        }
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
    if (!tp || tp->num_threads <= 1) { fn(arg, 0, 0, total); return; }
    if (chunk <= 0) chunk = threadpool_chunk_size(tp, total);
    long long t_begin = (long long)xtc_clock_mono();
    if (tp->par) {
        /* xtc_par calls fn as worker 0 (the caller) .. n-1: the same
         * per-thread scratch indexing. Its join time is the barrier. */
        xtc_par_stats_t s0 = XTC_PAR_STATS_INIT, s1 = XTC_PAR_STATS_INIT;
        (void)xtc_par_stats(tp->par, &s0);
        (void)xtc_par_run(tp->par, (xtc_par_fn)fn, arg, total, chunk);
        (void)xtc_par_stats(tp->par, &s1);
        long long t_end = (long long)xtc_clock_mono();
        atomic_fetch_add_explicit(&tp->dispatch_ns, t_end - t_begin, memory_order_relaxed);
        atomic_fetch_add_explicit(&tp->barrier_ns, s1.join_ns - s0.join_ns, memory_order_relaxed);
        atomic_fetch_add_explicit(&tp->dispatches, 1, memory_order_relaxed);
        return;
    }

    /* Publish the task, then open the gate of a new epoch. */
    tp->task_fn = fn;
    tp->task_arg = arg;
    tp->task_total = total;
    tp->task_chunk = chunk;
    tp->task_nchunks = (int)(((long)total + chunk - 1) / chunk);
    atomic_store_explicit(&tp->next, 0, memory_order_relaxed);
    unsigned epoch = TP_GATE_EPOCH(atomic_load_explicit(&tp->gate, memory_order_relaxed)) + 1;
    atomic_store(&tp->gate, (unsigned long long)epoch << 32);
    for (int i = 0; i < tp->num_workers; i++)
        if (atomic_load(&tp->workers[i].parked) && atomic_exchange(&tp->workers[i].parked, 0))
            (void)xtc_notify_signal(tp->workers[i].wake);

    /* Work alongside, then close the gate and wait for the joined workers. */
    run_chunks(tp, tp->num_threads - 1);
    long long t_own = (long long)xtc_clock_mono();
    atomic_fetch_or(&tp->gate, TP_GATE_CLOSED);
    while (!spin_until(tp, gate_drained, epoch)) {
        atomic_store(&tp->caller_parked, 1);
        if (gate_drained(tp, epoch)) {
            atomic_store(&tp->caller_parked, 0);
            break;
        }
        (void)xtc_notify_wait(tp->done, -1);
    }
    /* A signal left stored by a worker that saw us parked just before we
     * found the count at 0 only makes a later park return early: every
     * park sits in a loop that re-tests its condition. */

    long long t_end = (long long)xtc_clock_mono();
    atomic_fetch_add_explicit(&tp->dispatch_ns, t_end - t_begin, memory_order_relaxed);
    atomic_fetch_add_explicit(&tp->barrier_ns, t_end - t_own, memory_order_relaxed);
    atomic_fetch_add_explicit(&tp->dispatches, 1, memory_order_relaxed);
}

void threadpool_dispatch(ThreadPool *tp, tn_task_fn fn, void *arg, int total) {
    if (!tp || !fn || total <= 0) return;
    threadpool_dispatch_chunked(tp, fn, arg, total, 0);
}

void threadpool_destroy(ThreadPool *tp) {
    if (!tp) return;
    if (tp->par) {
        xtc_par_destroy(tp->par);
        free(tp);
        return;
    }
    tp_stop(tp, tp->num_workers);
    tp_free(tp);
}
