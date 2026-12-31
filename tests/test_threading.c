#include "test_harness.h"
#include "threading/cpu_probe.h"
#include "threading/thread_pool.h"
#include "math/parallel_matmul.h"
#include "math/simd_dispatch.h"
#include "math/ternary_matmul.h"
#include "math/ternary_matmul_packed.h"
#include "memory/aligned_alloc.h"
#include "core/platform.h"
#include "core/step_timing.h"
#include "math/attn_tile.h"
#include "math/cpu_features.h"
#include "math/matmul_iq23.h"
#include "math/matmul_q2_0.h"
#include "math/matmul_q4k.h"
#include "math/matmul_q4k_x8.h"
#include "math/q4k_amx.h"
#include "math/q8_0_act.h"
#include "transformer/moe_ffn.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <xtc.h>
#if !defined(_WIN32)
#include <signal.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

/*
 * The kernels' switches that are read at the first call and kept in a static
 * (an environment variable, a CPU flag): the pool's threads and every thread
 * that runs a forward pass ask, so a first call may come from several threads
 * at once. Four threads make each switch's first call here and must agree;
 * under `make test-tsan` a switch kept in a plain int is a data race. NB:
 * first in main(), before tn_simd_init(): a switch that is already filled
 * races nobody, and tn_simd_init() fills the CPU's feature record, whose
 * first call the threads make here too.
 */
enum { LAZY_THREADS = 4, LAZY_SWITCHES = 12, LAZY_N = 128, LAZY_D = 4 };
typedef struct {
    long long v[LAZY_SWITCHES];
    float     dot[2 * LAZY_D];   /* the packed-ternary rows, then the Q2_0 rows */
} LazyCalls;

/* LAZY_D rows of LAZY_N 2-bit codes, as packed ternary and as Q2_0 (a 2-byte scale a block). */
static float   g_lazy_x[LAZY_N];
static tn_u8   g_lazy_tern[LAZY_D * (LAZY_N / 4)];
static uint8_t g_lazy_q2[LAZY_D * (2 + LAZY_N / 4)];

static void *lazy_first_calls(void *arg) {
    LazyCalls *c = (LazyCalls *)arg;
    c->v[0] = tn_q4k_x8_vnni_ok();
    c->v[1] = tn_q4k_vnni_unit_ok();
    c->v[2] = tn_q4k_vnni_ok();
    c->v[3] = tn_q8_0_act_vnni_ok();
    c->v[4] = tn_attn_tile_ok(64);
    c->v[5] = (long long)tn_iq23_unit_scratch_bytes(4);
    c->v[6] = threadpool_chunk_size(NULL, 1000);
    c->v[7] = moe_fused_enabled();
    c->v[8] = tn_step_timing_enabled();
    c->v[9] = tn_q8_0_i8mm_ok();
    c->v[10] = tn_cpu_features_detect()->avx2;
    c->v[11] = tn_cpu_use_rvv();
#if TN_HAS_AVX512VNNI
    /* The packed-ternary and Q2_0 VNNI kernels pick their weight unpack by the CPU's VBMI flag. */
    if (tn_cpu_features_detect()->avx512vnni) {
        const float scale = 0.75f;
        ternary_matmul_packed_vnni(c->dot, g_lazy_x, g_lazy_tern, LAZY_N, LAZY_D, &scale, 0);
        parallel_matmul_q2_0_vnni(c->dot + LAZY_D, g_lazy_x, g_lazy_q2, LAZY_N, LAZY_D, NULL);
    }
#endif
    return NULL;
}

static void test_lazy_switches_first_call_from_threads(void) {
    static LazyCalls c[LAZY_THREADS];
    pthread_t th[LAZY_THREADS];
    for (int i = 0; i < LAZY_N; i++) g_lazy_x[i] = (float)((i * 37) % 23) / 11.0f - 1.0f;
    for (int r = 0; r < LAZY_D; r++) {
        uint8_t *blk = g_lazy_q2 + r * (2 + LAZY_N / 4);
        blk[1] = 0x3c;   /* the block's scale: 1.0 as a little-endian fp16 */
        for (int i = 0; i < LAZY_N / 4; i++) {   /* four codes in 0..2 a byte */
            int   k = r * 7 + i;
            tn_u8 b = (tn_u8)((k % 3) | ((k / 3) % 3) << 2 | ((k / 9) % 3) << 4 |
                              ((k / 27) % 3) << 6);
            blk[2 + i] = g_lazy_tern[r * (LAZY_N / 4) + i] = b;
        }
    }
    for (int t = 0; t < LAZY_THREADS; t++)
        TEST_ASSERT(pthread_create(&th[t], NULL, lazy_first_calls, &c[t]) == 0, "thread started");
    for (int t = 0; t < LAZY_THREADS; t++) pthread_join(th[t], NULL);
    for (int t = 1; t < LAZY_THREADS; t++)
        TEST_ASSERT(memcmp(&c[t], &c[0], sizeof(c[0])) == 0,
                    "every thread read the same switches");
}

/* ---- CPU Probe ---- */

static void test_cpu_probe_returns_positive(void) {
    int n = tn_get_optimal_thread_count();
    TEST_ASSERT(n >= 1, "thread count is at least 1");
    TEST_ASSERT(n <= 1024, "thread count is reasonable (<=1024)");
}

static void test_x86_avx2_threads(void) {
    TEST_ASSERT(tn_threads_for_x86_avx2(8, 8) == 8, "no SMT (a 258V's 4 P + 4 LP-E): every core");
    TEST_ASSERT(tn_threads_for_x86_avx2(16, 8) == 8, "2-way SMT: one thread per core");
    TEST_ASSERT(tn_threads_for_x86_avx2(20, 14) == 10, "SMT on some cores: half the CPUs");
    TEST_ASSERT(tn_threads_for_x86_avx2(1, 1) == 1, "one CPU: one thread");
    TEST_ASSERT(tn_threads_for_x86_avx2(2, 1) == 1, "one SMT core: one thread");
}

/* ---- Thread Pool Basic ---- */

/* Simple task: each thread writes its thread_id into a shared array */
static void write_id_task(void *arg, int thread_id, int start, int end) {
    int *buf = (int *)arg;
    for (int i = start; i < end; i++) {
        buf[i] = thread_id;
    }
}

static void test_threadpool_create_destroy(void) {
    ThreadPool *tp = threadpool_create(2);
    TEST_ASSERT(tp != NULL, "threadpool_create(2) returns non-NULL");
    threadpool_destroy(tp);
}

static void test_threadpool_dispatch_basic(void) {
    int n = 100;
    int buf[100];
    memset(buf, -1, sizeof(buf));

    ThreadPool *tp = threadpool_create(4);
    TEST_ASSERT(tp != NULL, "pool created for dispatch test");

    threadpool_dispatch(tp, write_id_task, buf, n);

    /* Every element should have been assigned a valid thread id */
    int all_valid = 1;
    for (int i = 0; i < n; i++) {
        if (buf[i] < 0 || buf[i] >= 4) {
            all_valid = 0;
            break;
        }
    }
    TEST_ASSERT(all_valid, "all work items processed by valid thread ids");

    threadpool_destroy(tp);
}

static void test_threadpool_single_thread(void) {
    int n = 10;
    int buf[10];
    memset(buf, -1, sizeof(buf));

    ThreadPool *tp = threadpool_create(1);
    TEST_ASSERT(tp != NULL, "single-thread pool created");

    threadpool_dispatch(tp, write_id_task, buf, n);

    /* Single thread => all items processed by thread 0 */
    int all_zero = 1;
    for (int i = 0; i < n; i++) {
        if (buf[i] != 0) { all_zero = 0; break; }
    }
    TEST_ASSERT(all_zero, "single thread processes all items");

    threadpool_destroy(tp);
}

static void test_threadpool_dispatch_multiple(void) {
    /* Dispatch multiple times to ensure pool is reusable */
    int n = 50;
    int buf[50];
    ThreadPool *tp = threadpool_create(3);
    TEST_ASSERT(tp != NULL, "pool created for multi-dispatch");

    for (int round = 0; round < 5; round++) {
        memset(buf, -1, sizeof(buf));
        threadpool_dispatch(tp, write_id_task, buf, n);

        int all_valid = 1;
        for (int i = 0; i < n; i++) {
            if (buf[i] < 0 || buf[i] >= 3) { all_valid = 0; break; }
        }
        TEST_ASSERT(all_valid, "multi-dispatch: all items valid");
    }

    threadpool_destroy(tp);
}

/* ---- Parallel MatMul ---- */

static void test_parallel_matmul_matches_scalar(void) {
    /* Use a moderately sized problem: 64 output rows, 128 input dim */
    int d = 64;
    int n = 128;
    float scale = 0.5f;

    float *x = (float *)tn_aligned_alloc((size_t)n * sizeof(float), TN_SIMD_ALIGN);
    float *out_scalar = (float *)tn_aligned_alloc((size_t)d * sizeof(float), TN_SIMD_ALIGN);
    float *out_parallel = (float *)tn_aligned_alloc((size_t)d * sizeof(float), TN_SIMD_ALIGN);
    tn_i8 *w = (tn_i8 *)tn_aligned_alloc((size_t)d * (size_t)n * sizeof(tn_i8), TN_SIMD_ALIGN);

    TEST_ASSERT(x && out_scalar && out_parallel && w, "parallel matmul alloc OK");

    /* Fill input with a pattern */
    for (int i = 0; i < n; i++) {
        x[i] = (float)(i % 7) - 3.0f;  /* values in [-3, 3] */
    }

    /* Fill weights with ternary values */
    for (int i = 0; i < d * n; i++) {
        w[i] = (tn_i8)((i % 3) - 1);  /* cycles through -1, 0, 1 */
    }

    /* Scalar reference */
    ternary_matmul(out_scalar, x, w, n, d, scale);

    /* Parallel version */
    ThreadPool *tp = threadpool_create(4);
    TEST_ASSERT(tp != NULL, "pool for parallel matmul");

    parallel_ternary_matmul(out_parallel, x, w, n, d, scale, tp);

    /* Compare results */
    int all_match = 1;
    for (int i = 0; i < d; i++) {
        if (fabsf(out_scalar[i] - out_parallel[i]) > 1e-5f) {
            all_match = 0;
            break;
        }
    }
    TEST_ASSERT(all_match, "parallel matmul matches scalar reference");

    threadpool_destroy(tp);
    tn_aligned_free(x);
    tn_aligned_free(out_scalar);
    tn_aligned_free(out_parallel);
    tn_aligned_free(w);
}

static void test_parallel_matmul_null_pool_fallback(void) {
    /* NULL pool should fall back to single-threaded */
    int d = 8, n = 4;
    float scale = 1.0f;

    tn_i8 w[] = { 1, -1, 0, 1,
                   0,  1, 1, 0,
                   1,  1, 1, 1,
                  -1, -1, -1, -1,
                   1,  0,  0,  1,
                   0,  0,  0,  0,
                  -1,  1, -1,  1,
                   1, -1,  1, -1 };
    float x[] = { 1.0f, 2.0f, 3.0f, 4.0f };
    float out_ref[8], out_null[8];

    ternary_matmul(out_ref, x, w, n, d, scale);
    parallel_ternary_matmul(out_null, x, w, n, d, scale, NULL);

    int match = 1;
    for (int i = 0; i < d; i++) {
        if (fabsf(out_ref[i] - out_null[i]) > 1e-5f) { match = 0; break; }
    }
    TEST_ASSERT(match, "NULL pool fallback matches scalar");
}

static void test_parallel_matmul_large(void) {
    /* Larger problem: 512 output rows, 1024 input dim (more realistic) */
    int d = 512;
    int n = 1024;
    float scale = 0.25f;

    float *x = (float *)tn_aligned_alloc((size_t)n * sizeof(float), TN_SIMD_ALIGN);
    float *out_scalar = (float *)tn_aligned_alloc((size_t)d * sizeof(float), TN_SIMD_ALIGN);
    float *out_parallel = (float *)tn_aligned_alloc((size_t)d * sizeof(float), TN_SIMD_ALIGN);
    tn_i8 *w = (tn_i8 *)tn_aligned_alloc((size_t)d * (size_t)n * sizeof(tn_i8), TN_SIMD_ALIGN);

    TEST_ASSERT(x && out_scalar && out_parallel && w, "large matmul alloc OK");

    for (int i = 0; i < n; i++) {
        x[i] = (float)((i * 7 + 3) % 11) - 5.0f;
    }
    for (int i = 0; i < d * n; i++) {
        int v = (i * 13 + 5) % 5;  /* 0..4 mapped to {-1, -1, 0, 1, 1} */
        w[i] = (tn_i8)(v <= 1 ? -1 : (v == 2 ? 0 : 1));
    }

    /* Use the SIMD-dispatched version as reference (same kernel parallel_matmul uses) */
    tn_ternary_matmul(out_scalar, x, w, n, d, scale);

    ThreadPool *tp = threadpool_create(4);
    TEST_ASSERT(tp != NULL, "pool for large matmul");

    parallel_ternary_matmul(out_parallel, x, w, n, d, scale, tp);

    int all_match = 1;
    for (int i = 0; i < d; i++) {
        if (fabsf(out_scalar[i] - out_parallel[i]) > 1e-5f) {
            all_match = 0;
            break;
        }
    }
    TEST_ASSERT(all_match, "large parallel matmul matches single-threaded");

    threadpool_destroy(tp);
    tn_aligned_free(x);
    tn_aligned_free(out_scalar);
    tn_aligned_free(out_parallel);
    tn_aligned_free(w);
}

/* ---- FM-006 Stress Tests ---- */

/*
 * FM-006 deadlock regression: rapid sequential dispatches.
 * The original bug (fixed by epoch-based inner wait in 741021a) caused
 * threads trapped in the inner wait to re-enter sleep instead of claiming
 * work when a new dispatch arrived before they fully transitioned to the
 * outer wait. This test hammers the pool with 100 back-to-back dispatches
 * to confirm no deadlock under rapid reuse.
 */
static void test_threadpool_stress_sequential(void) {
    int n = 50;
    int buf[50];
    ThreadPool *tp = threadpool_create(4);
    TEST_ASSERT(tp != NULL, "stress: pool created");

    for (int round = 0; round < 100; round++) {
        memset(buf, -1, sizeof(buf));
        threadpool_dispatch(tp, write_id_task, buf, n);

        int all_valid = 1;
        for (int i = 0; i < n; i++) {
            if (buf[i] < 0 || buf[i] >= 4) { all_valid = 0; break; }
        }
        TEST_ASSERT(all_valid, "stress: all items valid after dispatch");
    }

    threadpool_destroy(tp);
}

/* Accumulator task for verifying correctness under stress */
static void accumulate_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    int *buf = (int *)arg;
    for (int i = start; i < end; i++) {
        buf[i] += 1;
    }
}

/*
 * Stress test: dispatch the same buffer many times, verify cumulative result.
 * Each dispatch increments every element by 1, so after N dispatches
 * every element should equal N.
 */
static void test_threadpool_stress_accumulate(void) {
    int n = 200;
    int buf[200];
    int rounds = 50;
    memset(buf, 0, sizeof(buf));

    ThreadPool *tp = threadpool_create(4);
    TEST_ASSERT(tp != NULL, "accumulate stress: pool created");

    for (int round = 0; round < rounds; round++) {
        threadpool_dispatch(tp, accumulate_task, buf, n);
    }

    int all_correct = 1;
    for (int i = 0; i < n; i++) {
        if (buf[i] != rounds) { all_correct = 0; break; }
    }
    TEST_ASSERT(all_correct, "accumulate stress: all elements equal to round count");

    threadpool_destroy(tp);
}

/*
 * Stress test with varying work sizes per dispatch.
 * Exercises edge cases: total < num_threads, total == 1, large total.
 */
static void test_threadpool_stress_varying_sizes(void) {
    int buf[1024];
    int sizes[] = {1, 2, 3, 4, 5, 7, 10, 16, 50, 100, 512, 1024};
    int num_sizes = (int)(sizeof(sizes) / sizeof(sizes[0]));

    ThreadPool *tp = threadpool_create(4);
    TEST_ASSERT(tp != NULL, "varying sizes: pool created");

    for (int s = 0; s < num_sizes; s++) {
        int n = sizes[s];
        memset(buf, -1, (size_t)n * sizeof(int));
        threadpool_dispatch(tp, write_id_task, buf, n);

        int all_valid = 1;
        for (int i = 0; i < n; i++) {
            if (buf[i] < 0 || buf[i] >= 4) { all_valid = 0; break; }
        }
        TEST_ASSERT(all_valid, "varying sizes: all items valid");
    }

    threadpool_destroy(tp);
}

/*
 * Stress test: many sequential parallel matmuls on the same pool.
 * This is the real-world usage pattern: a single thread pool is reused
 * across all layers of a transformer forward pass.
 */
static void test_parallel_matmul_repeated(void) {
    int d = 64;
    int n = 128;
    float scale = 0.5f;

    float *x = (float *)tn_aligned_alloc((size_t)n * sizeof(float), TN_SIMD_ALIGN);
    float *out_scalar = (float *)tn_aligned_alloc((size_t)d * sizeof(float), TN_SIMD_ALIGN);
    float *out_parallel = (float *)tn_aligned_alloc((size_t)d * sizeof(float), TN_SIMD_ALIGN);
    tn_i8 *w = (tn_i8 *)tn_aligned_alloc((size_t)d * (size_t)n * sizeof(tn_i8), TN_SIMD_ALIGN);

    TEST_ASSERT(x && out_scalar && out_parallel && w, "repeated matmul alloc OK");

    for (int i = 0; i < n; i++) {
        x[i] = (float)(i % 7) - 3.0f;
    }
    for (int i = 0; i < d * n; i++) {
        w[i] = (tn_i8)((i % 3) - 1);
    }

    ternary_matmul(out_scalar, x, w, n, d, scale);

    ThreadPool *tp = threadpool_create(4);
    TEST_ASSERT(tp != NULL, "pool for repeated matmul");

    /* Simulate 32 transformer layers reusing the same pool */
    for (int layer = 0; layer < 32; layer++) {
        parallel_ternary_matmul(out_parallel, x, w, n, d, scale, tp);

        int all_match = 1;
        for (int i = 0; i < d; i++) {
            if (fabsf(out_scalar[i] - out_parallel[i]) > 1e-5f) {
                all_match = 0;
                break;
            }
        }
        TEST_ASSERT(all_match, "repeated matmul: layer result matches scalar");
    }

    threadpool_destroy(tp);
    tn_aligned_free(x);
    tn_aligned_free(out_scalar);
    tn_aligned_free(out_parallel);
    tn_aligned_free(w);
}

/* ---- Main ---- */

/* Counts each item's visits and each thread's items; thread 0 is slow: it
 * holds its first chunk until the others have run every item outside it
 * (30 s at most), so the test needs no guess at when they are scheduled. */
typedef struct {
    atomic_int hits[256];
    atomic_int per_thread[4];
} SlowArgs;

static void slow_thread0_task(void *arg, int thread_id, int start, int end) {
    SlowArgs *a = (SlowArgs *)arg;
    if (thread_id == 0 && atomic_load(&a->per_thread[0]) == 0) {
        const int64_t until = xtc_clock_mono() + 30ll * 1000 * 1000 * 1000;
        while (atomic_load(&a->per_thread[1]) + atomic_load(&a->per_thread[2]) +
               atomic_load(&a->per_thread[3]) < 256 - (end - start) && xtc_clock_mono() < until)
            xtc_thrd_sleep_ns(200000);
    }
    for (int i = start; i < end; i++) {
        atomic_fetch_add(&a->hits[i], 1);
        atomic_fetch_add(&a->per_thread[thread_id], 1);
    }
}

/*
 * A thread that runs slowly (as when another process shares its core) must
 * not keep a fixed share of the items: the others claim its chunks. Every
 * item is still computed exactly once.
 */
static void test_threadpool_slow_thread_sheds_work(void) {
    ThreadPool *tp = threadpool_create(4);
    TEST_ASSERT(tp != NULL, "slow thread: pool created");
    if (!tp) return;
    static SlowArgs a;
    for (int i = 0; i < 256; i++) atomic_init(&a.hits[i], 0);
    for (int i = 0; i < 4; i++) atomic_init(&a.per_thread[i], 0);
    threadpool_dispatch(tp, slow_thread0_task, &a, 256);
    int once = 1;
    for (int i = 0; i < 256; i++) once &= atomic_load(&a.hits[i]) == 1;
    TEST_ASSERT(once, "slow thread: every item computed exactly once");
    TEST_ASSERT(atomic_load(&a.per_thread[0]) < 256 / 4,
                "slow thread: it ran fewer items than an even share");
    threadpool_destroy(tp);
}

/*
 * Packed ternary matmul on the pool: the same bits as one call of the
 * backend's kernel, and on an int8 backend (AVX-VNNI, ARM dotprod) x is
 * quantized once per dispatch, not once per chunk (the kernel itself is
 * never called).
 */
static atomic_int g_quant_calls, g_kernel_calls;
static tn_matmul_packed_quant_fn g_real_quant;
static tn_matmul_packed_fn g_real_kernel;
static float counting_quant(const float *x, int8_t *q_x, int n, int32_t *sum_qx) {
    atomic_fetch_add(&g_quant_calls, 1);
    return g_real_quant(x, q_x, n, sum_qx);
}
static void counting_kernel(float *out, const float *x, const tn_u8 *w, int n, int d,
                            const float *scales, int group_size) {
    atomic_fetch_add(&g_kernel_calls, 1);
    g_real_kernel(out, x, w, n, d, scales, group_size);
}

static void test_parallel_packed_quantizes_once(void) {
    enum { N = 512, D = 1024 };
    float scale = 0.75f;
    static float x[N], ref[D], par[D];
    static tn_u8 w[D * (N / 4)];
    for (int i = 0; i < N; i++) x[i] = (float)((i * 37) % 23) / 11.0f - 1.0f;
    for (int i = 0; i < D * (N / 4); i++) {   /* four 2-bit codes in 0..2 */
        unsigned v = (unsigned)i * 2654435761u;
        w[i] = (tn_u8)(((v >> 3) % 3) | ((v >> 9) % 3) << 2 | ((v >> 15) % 3) << 4 |
                       ((v >> 21) % 3) << 6);
    }
    tn_ternary_matmul_packed(ref, x, w, N, D, &scale, 0);
    ThreadPool *tp = threadpool_create(4);
    TEST_ASSERT(tp != NULL, "packed once: pool created");
    if (!tp) return;
    g_real_quant = tn_ternary_packed_quant;
    g_real_kernel = tn_ternary_matmul_packed;
    atomic_init(&g_quant_calls, 0);
    atomic_init(&g_kernel_calls, 0);
    if (g_real_quant) tn_ternary_packed_quant = counting_quant;
    tn_ternary_matmul_packed = counting_kernel;
    parallel_ternary_matmul_packed(par, x, w, N, D, scale, tp);
    tn_ternary_packed_quant = g_real_quant;
    tn_ternary_matmul_packed = g_real_kernel;
    TEST_ASSERT(memcmp(ref, par, sizeof(ref)) == 0, "packed once: same bits as one kernel call");
    if (g_real_quant) {
        TEST_ASSERT(atomic_load(&g_quant_calls) == 1, "packed once: x quantized once per dispatch");
        TEST_ASSERT(atomic_load(&g_kernel_calls) == 0, "packed once: no chunk re-quantizes x");
    }
    threadpool_destroy(tp);
}

#if !defined(_WIN32)
/* A dispatch from inside a dispatch on the same pool, which xtc_par refuses
 * (XTC_E_STATE) and runs nothing of. Whichever worker runs first makes it:
 * worker 0 may run no chunk at all, as another can claim both. */
static ThreadPool *g_nested_tp;
static atomic_int g_nested_once;
static void nested_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id; (void)start; (void)end;
    if (atomic_exchange(&g_nested_once, 1) == 0)
        threadpool_dispatch(g_nested_tp, write_id_task, arg, 8);
}

/* A refused dispatch must not return as if it ran (its output would be
 * whatever was there before): the process aborts, naming the pool. Run in
 * a child, which makes its own pool (pool threads do not survive fork). */
static void test_threadpool_refused_dispatch_aborts(void) {
    int fds[2];
    TEST_ASSERT(pipe(fds) == 0, "refused dispatch: a pipe");
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        dup2(fds[1], 2);
        close(fds[0]);
        close(fds[1]);
        int buf[8];
        g_nested_tp = threadpool_create(2);
        threadpool_dispatch(g_nested_tp, nested_task, buf, 2);
        _exit(0);   /* reached only if the refusal was dropped */
    }
    close(fds[1]);
    static char err[8192];
    size_t n = 0;
    ssize_t r;
    while (n < sizeof(err) - 1 && (r = read(fds[0], err + n, sizeof(err) - 1 - n)) > 0)
        n += (size_t)r;
    err[n] = '\0';
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    TEST_ASSERT(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT,
                "a refused dispatch aborts the process");
    TEST_ASSERT(strstr(err, "simd pool refused a dispatch") != NULL, "naming the pool");
}
#endif

/*
 * Row 5-115: the pool runs the ternary kernel tn_simd_init() picked, so TN_FORCE_BACKEND=avx2
 * on an int8 VNNI CPU gives the float kernel's bits, on both the plain and the layer-level
 * pre-quantized paths. (Both chose the AVX-512 VNNI kernel at compile time before.)
 */
static void test_parallel_packed_follows_forced_backend(void) {
    enum { N = 512, D = 256 };
    float scale = 0.5f;
    static float x[N], ref[D], par[D], pre[D];
    static tn_u8 w[D * (N / 4)];
    static int8_t qbuf[N];
    for (int i = 0; i < N; i++) x[i] = (float)((i * 29) % 31) / 7.0f - 2.0f;
    for (int i = 0; i < D * (N / 4); i++) {   /* four 2-bit codes in 0..2 */
        unsigned v = (unsigned)i * 2246822519u;
        w[i] = (tn_u8)(((v >> 3) % 3) | ((v >> 9) % 3) << 2 | ((v >> 15) % 3) << 4 |
                       ((v >> 21) % 3) << 6);
    }
    ThreadPool *tp = threadpool_create(4);
    TEST_ASSERT(tp != NULL, "forced backend: pool created");
    if (!tp) return;
    const char *names[] = { "avx2", "scalar" };
    for (int k = 0; k < 2; k++) {
        setenv("TN_FORCE_BACKEND", names[k], 1);
        tn_simd_init();
        tn_ternary_matmul_packed(ref, x, w, N, D, &scale, 0);
        parallel_ternary_matmul_packed(par, x, w, N, D, scale, tp);
        TnPreqActivation preq;
        tn_preq_prepare(&preq, qbuf, x, N);
        parallel_ternary_matmul_packed_preq(pre, x, w, N, D, scale, &preq, tp);
        TEST_ASSERT(memcmp(ref, par, sizeof(ref)) == 0,
                    "forced backend: the pool runs the forced kernel");
        TEST_ASSERT(memcmp(ref, pre, sizeof(ref)) == 0,
                    "forced backend: the pre-quantized path runs the forced kernel");
    }
    unsetenv("TN_FORCE_BACKEND");
    tn_simd_init();
    threadpool_destroy(tp);
}

int main(void) {
    /* Initialize SIMD dispatch (needed for parallel_matmul) */
    RUN_TEST(test_lazy_switches_first_call_from_threads);
    tn_simd_init();

    RUN_TEST(test_cpu_probe_returns_positive);
    RUN_TEST(test_x86_avx2_threads);
    RUN_TEST(test_threadpool_create_destroy);
#if !defined(_WIN32)
    RUN_TEST(test_threadpool_refused_dispatch_aborts);
#endif
    RUN_TEST(test_threadpool_dispatch_basic);
    RUN_TEST(test_threadpool_single_thread);
    RUN_TEST(test_threadpool_dispatch_multiple);
    RUN_TEST(test_parallel_matmul_matches_scalar);
    RUN_TEST(test_parallel_matmul_null_pool_fallback);
    RUN_TEST(test_parallel_matmul_large);
    RUN_TEST(test_threadpool_stress_sequential);
    RUN_TEST(test_threadpool_stress_accumulate);
    RUN_TEST(test_threadpool_stress_varying_sizes);
    RUN_TEST(test_parallel_matmul_repeated);
    RUN_TEST(test_threadpool_slow_thread_sheds_work);
    RUN_TEST(test_parallel_packed_quantizes_once);
    RUN_TEST(test_parallel_packed_follows_forced_backend);

    TEST_SUMMARY();
}
