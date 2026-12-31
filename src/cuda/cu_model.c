/*
 * cuda/cu_model.c: see cuda/cu_model.h.
 */
#include "cuda/cu_model.h"

#include "backend/nt_copy.h"
#include "backend/q4k_x8.h"
#include "backend/q8_0_r16.h"
#include "backend/to_q8_0.h"
#include "core/gguf_reader.h"
#include "cuda/cu_compat.h"
#include "cuda/cu_kernels.h"
#include "cuda/cu_nccl.h"
#include "quant/rht.h"
#include "quant/trellis.h"
#include "transformer/gemma4.h"
#include "transformer/qwen4.h"
#include "transformer/qwen4_qsa.h"
#include "transformer/nemotron_h.h"

#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__linux__)
#include <unistd.h>
#endif

/* cuBLAS takes projections of at least this many rows by default: from 8
 * rows its tensor-core GEMM over F16 weights beats the GEMV (L4 sweep,
 * 2026-11-21; on a T4 with the staged GEMV, 2026-12-03: SmolLM2-1.7B F16
 * 21 ms at 8 rows on cuBLAS against 25 on the GEMV). Types with a faster
 * GEMV keep it longer (gemm_from). */
#define CU_GEMM_ROWS 8
/* Steps of at most this many rows replay a CUDA graph per shape (decode
 * steps recur; larger mixed and prefill steps vary and launch directly). */
#define CU_GRAPH_MAX_ROWS 64
#define CU_GRAPH_CACHE 48
/* How long the MoE split's device thread polls for a segment's end before
 * it sleeps on the event (seg_wait). A decode segment's kernels run about
 * 90-130 us (thor, Qwen3.6-35B-A3B, 1-4 rows), and waking from the event's
 * blocking sync took about 19 us of each (40 segments a token). */
#define CU_SEG_POLL_NS 500000LL
/* The most EOS-mask entries a step's greedy rows carry together (DvStep.mask:
 * 16 KB pinned, its copy a few us); a row past it gets its logits back. */
#define CU_MASK_MAX 4096
/* Split-K attention for GEMV-sized steps (up to CU_GEMV_MAX_ROWS rows):
 * every row's positions in chunks of a fixed length per model (at least
 * CU_ATTN_MIN_CHUNK, at most CU_ATTN_MAX_SPLIT chunks for max_seq), one
 * block each, so a row's result does not depend on the step's other rows
 * (batch invariance, test_cu_model part 9). Larger steps have rows enough
 * for the device and run unsplit. A step launches only the chunks its
 * longest context reaches (in groups of CU_ATTN_SPLIT_STEP, so a decode
 * shape's graph is captured again every 2048 positions rather than at
 * each chunk): the chunks past every row's context would add exact zeros.
 * The chunk does not grow with max_seq up to 131072 positions: at the
 * server's default slot sizes a 32-chunk cap made it 2048 positions or
 * more, so one row of an 8-KV-head model ran 16 blocks on a 40-SM T4
 * (Llama-3.2-1B, 1 row at 4096 positions: 168 us a layer, 48 GB/s). */
#define CU_ATTN_MAX_SPLIT 512
#define CU_ATTN_MIN_CHUNK 256
#define CU_ATTN_SPLIT_STEP 8
/* Runs of at least this many prompt rows (rows of one slot at consecutive
 * positions that want no logits) take cu_attention_rows; DAVROS_CU_ATTN_ROWS
 * overrides (0: never). 1, so a prompt row's attention kernel does not
 * depend on how many of its prompt's rows share its step (ROADMAP 3.18). */
#define CU_ATTN_ROWS_MIN 1
/* The cuBLAS workspace: set explicitly, so a graph capture never makes
 * cuBLAS allocate. A constant for a second reason: lt_runs() reads it, so
 * a size that came from a setting or from the free memory would choose
 * the prompt rows' cuBLASLt algorithm, and with it their bits. */
#define CU_BLAS_WS (32u << 20)
/* A part's weights, norms, head, RoPE table and scratch are pieces of one
 * device allocation (its arena), each at a multiple of this (cuBLAS's and
 * the kernels' alignment). One allocation per piece cost up to 2 MiB more
 * each: cudaMalloc rounds a request over 1 MiB up to a 2 MiB multiple, so
 * SmolLM2-1.7B Q8_0 took 12.7% more device memory than it asked for. */
#define CU_ARENA_ALIGN 256
/* What cudaMalloc takes from the device for a request over 1 MiB: whole
 * 2 MiB granules (measured with cudaMemGetInfo on an RTX 3070 Ti, driver
 * 595; smaller requests share 2 MiB pages). test_cu_model part 12 checks
 * it on the device it runs on. */
#define CU_ALLOC_GRAIN ((size_t)2 << 20)

static const DvHost *g_host;

void cu_set_host(const DvHost *host) { g_host = host; }

const DvHost *cu_host(void) { return g_host; }

/* ── Device ───────────────────────────────────────────────────────────── */

struct CuDev {
    int              index;
    char             name[256];
    size_t           mem;
    int              sms;
    int              cc;             /* compute capability, 10 major + minor */
    unsigned         attn_rows;      /* head widths cu_attention_rows fits (cu_attn_rows_setup) */
    int              q8_mma;         /* runs the int8 tensor-core GEMV (cu_gemv_q8_mma_usable) */
    int              kq_gemm;        /* runs cu_kq_gemm (cu_kq_gemm_usable) */
    int              kq_max;         /* most rows kq_rows gives it (kq_rows_limit), 0: none */
    cudaStream_t     stream;
    cublasHandle_t   blas;
    void            *blas_ws;
#if !defined(DAVROS_HIP)
    cublasLtHandle_t blas_lt;        /* prompt rows' fixed-algorithm GEMMs (CuGemm) */
#endif
    /* Two (start, end) event pairs, alternating by step: the gap from one
     * step's end to the next one's start reads the previous pair. */
    cudaEvent_t      ev_start[2], ev_end[2];
    int              cur;            /* the pair of the step in flight */
    int              have_prev;      /* the other pair holds the previous step */
    int              chained;        /* the step in flight began right after a collect */
    int              collected;      /* a collect since the last begin */
    atomic_ullong    busy_ns, steps;
    /* CUDA has no pollable completion and no timed event wait, and the
     * host's wait for a step (DvHost.wait_offload) must be bounded: a host
     * function queued after each step's end event (step_done) bumps wdone
     * and signals wcv (on CLOCK_MONOTONIC), so a wait is a timed wait on
     * wcv. One step in flight per device: one wait slot, filled at arm. */
    pthread_mutex_t  wmu;
    pthread_cond_t   wcv;
    unsigned         wseq;           /* steps queued */
    unsigned         wdone;          /* steps whose host function ran */
    struct CuWait {
        struct CuDev *d;
        cudaEvent_t   ev;            /* the waited step's end event */
        unsigned      seq;           /* its wseq */
        CuTp         *tp;            /* NCCL's group, whose stall fails the wait (NULL: none) */
    } wait;
};

static void set_err(char *err, size_t cap, const char *fmt, const char *detail) {
    if (err && cap) snprintf(err, cap, fmt, detail);
}

/* The device's architecture as the build names it: "sm_89" (CUDA_ARCH) or
 * "gfx90a" (HIP_ARCH; gcnArchName less its feature flags, ":sramecc+"). */
static void dev_arch(const struct cudaDeviceProp *p, char *buf, size_t cap) {
#if defined(DAVROS_HIP)
    snprintf(buf, cap, "%.*s", (int)strcspn(p->gcnArchName, ":"), p->gcnArchName);
#else
    snprintf(buf, cap, "sm_%d%d", p->major, p->minor);
#endif
}

int cu_list_devices(char *buf, size_t cap) {
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (buf && cap) buf[0] = '\0';
    if (e != cudaSuccess) {
        if (buf && cap) snprintf(buf, cap, "no " CU_API " device: %s", cudaGetErrorString(e));
        return -1;
    }
    size_t used = 0;
    for (int i = 0; i < n && buf && used < cap; i++) {
        struct cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, i) != cudaSuccess) continue;
        char arch[64];
        dev_arch(&p, arch, sizeof(arch));
        int w = snprintf(buf + used, cap - used, "%d: %s (%.1f GB, %s)\n", i, p.name,
                         (double)p.totalGlobalMem / 1e9, arch);
        if (w < 0) break;
        used += (size_t)w;
    }
    return n;
}

/* Queued on the stream after a step's end event (cudaLaunchHostFunc): the
 * step is done. Runs on a CUDA runtime thread while the stream waits for
 * it, so it makes no CUDA call and only signals. */
static void CUDART_CB step_done(void *arg) {
    CuDev *d = (CuDev *)arg;
    pthread_mutex_lock(&d->wmu);
    d->wdone++;
    pthread_cond_broadcast(&d->wcv);
    pthread_mutex_unlock(&d->wmu);
}

/* The clock wcv's deadlines are on. POSIX: CLOCK_MONOTONIC (the condattr
 * of cu_dev_open), so a wall-clock step cannot stretch a bounded wait.
 * Windows (libxtc's compat pthread shim): the shim turns a CLOCK_REALTIME
 * deadline back into a relative timeout at once, so only the moment of the
 * call matters and there is no condattr clock to set. */
static void wait_clock_now(struct timespec *ts) {
#if defined(_WIN32)
    timespec_get(ts, TIME_UTC);
#else
    clock_gettime(CLOCK_MONOTONIC, ts);
#endif
}

/* wait_clock_now in nanoseconds. */
static long long mono_ns(void) {
    struct timespec t;
    wait_clock_now(&t);
    return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static int tp_nccl_overdue(CuTp *g);
#if !defined(DAVROS_HIP)
static void lt_plans(CuModel *m);
#endif

/* The host's wait for one step (a DvWaitFn, through DvHost.wait_offload;
 * arg is its CuWait, filled at arm): at most timeout_ns (-1: no limit) for
 * its host function, then its end event's status. 0 done, 1 not yet, -1
 * failed. It reads only what arm_wait captured, the counter and, under
 * NCCL, the group's ranks, so a begin on the device meanwhile does not
 * change what it waits for. A host function is not called once the
 * context has failed, so a wait that times out asks the event too: an
 * error ends the wait at once, as does an NCCL step tp_nccl_overdue gives
 * up on. */
static int step_wait(void *arg, int64_t timeout_ns) {
    const struct CuWait *w = (const struct CuWait *)arg;
    CuDev *d = w->d;
    /* wdone - seq: wrap-safe "has step seq's host function run". */
    pthread_mutex_lock(&d->wmu);
    if (timeout_ns < 0) {
        while ((int)(d->wdone - w->seq) < 0) pthread_cond_wait(&d->wcv, &d->wmu);
    } else if ((int)(d->wdone - w->seq) < 0) {
        struct timespec ts;
        wait_clock_now(&ts);
        int64_t ns = ts.tv_nsec + timeout_ns;
        ts.tv_sec += (time_t)(ns / 1000000000LL);
        ts.tv_nsec = (long)(ns % 1000000000LL);
        while ((int)(d->wdone - w->seq) < 0 &&
               pthread_cond_timedwait(&d->wcv, &d->wmu, &ts) == 0) {}
    }
    int done = (int)(d->wdone - w->seq) >= 0;
    pthread_mutex_unlock(&d->wmu);
    cudaSetDevice(d->index);
    cudaError_t q = cudaEventQuery(w->ev);
    if (q == cudaSuccess) return 0;
    if (!done && q == cudaErrorNotReady && w->tp && tp_nccl_overdue(w->tp)) return -1;
    return !done && q == cudaErrorNotReady ? 1 : -1;
}

/* The most rows a step runs on cu_kq_gemm: CU_KQ_MAX_ROWS on every device,
 * or DAVROS_CU_KQ_ROWS=n (0 to CU_KQ_MAX_ROWS; tests, A/B). It is fixed at
 * open and never follows free memory, so a weight's kernel never depends
 * on whether its F16 copy fit. On Turing this costs a model whose copies
 * all fit: cuBLAS on the copies is faster from 8 rows (T4, SmolLM2-1.7B
 * Q4_K_M, 8 / 16 / 24 / 32 rows 20.9 / 26.4 / 30.7 / 34.4 ms against
 * 21.9 / 27.5 / 37.3 / 42.6; row 5-128 is a Turing tile for 24-32 rows),
 * while a 16-row limit there would send every weight without a copy back
 * to dequantizing (24 / 32 rows 38.6 / 44.8 ms against 64.1 / 68.7). */
static int kq_rows_limit(void) {
    const char *e = getenv("DAVROS_CU_KQ_ROWS");
    int r = e && *e ? atoi(e) : CU_KQ_MAX_ROWS;
    return r < 0 ? 0 : r > CU_KQ_MAX_ROWS ? CU_KQ_MAX_ROWS : r;
}

#if !defined(DAVROS_HIP)
static void lt_warm(CuDev *d);
#endif

CuDev *cu_dev_open(int index, char *err, size_t err_cap) {
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess || n == 0) {
        set_err(err, err_cap, "no " CU_API " device (%s)", e != cudaSuccess ? cudaGetErrorString(e) : "none found");
        return NULL;
    }
    if (index < 0) index = 0;
    if (index >= n) {
        if (err && err_cap) snprintf(err, err_cap, "no " CU_API " device %d (%d found)", index, n);
        return NULL;
    }
    CuDev *d = (CuDev *)calloc(1, sizeof(*d));
    if (!d) return NULL;
    d->index = index;
    struct cudaDeviceProp p;
    if (cudaSetDevice(index) != cudaSuccess || cudaGetDeviceProperties(&p, index) != cudaSuccess) {
        set_err(err, err_cap, "%s", "could not open the " CU_API " device");
        free(d);
        return NULL;
    }
#if defined(DAVROS_HIP)
    const char *nokernel = cu_kernels_check();   /* the module holds code for this gfx target */
#else
    const char *nokernel = p.major < 7 ? "compute capability below 7.0" : cu_kernels_check();
#endif
    if (nokernel) {
        char arch[64];
        dev_arch(&p, arch, sizeof(arch));
        if (err && err_cap)
            snprintf(err, err_cap, "%s (%s) cannot run this davros-" CU_BACKEND_NAME ".so: %s; rebuild with "
                     CU_ARCH_VAR "=%s", p.name, arch, nokernel, arch);
        free(d);
        return NULL;
    }
    snprintf(d->name, sizeof(d->name), "%s", p.name);
    d->mem = p.totalGlobalMem;
    d->sms = p.multiProcessorCount;
    d->cc = p.major * 10 + p.minor;
    /* DAVROS_CU_SMEM_LIMIT=bytes (tests) lowers the limit, as on a GPU
     * with less shared memory per block, to exercise the fallback. */
    int optin = (int)p.sharedMemPerBlockOptin;
    const char *lim = getenv("DAVROS_CU_SMEM_LIMIT");
    if (lim && *lim && atoi(lim) < optin) optin = atoi(lim);
    d->attn_rows = cu_attn_rows_setup(optin);
    d->q8_mma = cu_gemv_q8_mma_usable();
    d->kq_gemm = cu_kq_gemm_usable();
    d->kq_max = d->kq_gemm ? kq_rows_limit() : 0;
    if (CU_TENSOR_CORES && d->attn_rows != (CU_ATTN_ROWS_HD64 | CU_ATTN_ROWS_HD128))
        fprintf(stderr, CU_TAG " %s: %d KiB of shared memory per block; prompts at head width %s run on the "
                "one-row attention kernel\n", p.name, optin / 1024,
                d->attn_rows == 0 ? "64 and 128" : d->attn_rows & CU_ATTN_ROWS_HD64 ? "128" : "64");
    int ok = cudaStreamCreateWithFlags(&d->stream, cudaStreamNonBlocking) == cudaSuccess;
    for (int i = 0; ok && i < 2; i++)
        ok = cudaEventCreate(&d->ev_start[i]) == cudaSuccess &&
             cudaEventCreateWithFlags(&d->ev_end[i], cudaEventBlockingSync) == cudaSuccess;
    ok = ok && cublasCreate(&d->blas) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cudaMalloc(&d->blas_ws, CU_BLAS_WS) == cudaSuccess;
    ok = ok && cublasSetStream(d->blas, d->stream) == CUBLAS_STATUS_SUCCESS &&
         cublasSetWorkspace(d->blas, d->blas_ws, CU_BLAS_WS) == CUBLAS_STATUS_SUCCESS;
#if !defined(DAVROS_HIP)
    ok = ok && cublasLtCreate(&d->blas_lt) == CUBLAS_STATUS_SUCCESS;
    if (ok) lt_warm(d);
#endif
#if defined(DAVROS_HIP)
    /* rocBLAS before 5.0 (ROCm 6) defaults to atomics, which make its GEMMs depend on
     * scheduling and break batch invariance; cuBLAS and rocBLAS 5+ do not use them. */
    ok = ok && hipblasSetAtomicsMode(d->blas, HIPBLAS_ATOMICS_NOT_ALLOWED) == HIPBLAS_STATUS_SUCCESS;
#endif
    ok = ok && pthread_mutex_init(&d->wmu, NULL) == 0;
    /* The host's slices are measured on the monotonic clock: a wall-clock
     * step must not stretch a bounded wait. */
#if defined(_WIN32)
    if (ok && pthread_cond_init(&d->wcv, NULL) != 0) {
        pthread_mutex_destroy(&d->wmu);
        ok = 0;
    }
#else
    pthread_condattr_t ca;
    int ca_ok = ok && pthread_condattr_init(&ca) == 0;
    if (ok && (!ca_ok || pthread_condattr_setclock(&ca, CLOCK_MONOTONIC) != 0 ||
               pthread_cond_init(&d->wcv, &ca) != 0)) {
        pthread_mutex_destroy(&d->wmu);
        ok = 0;
    }
    if (ca_ok) pthread_condattr_destroy(&ca);
#endif
    if (!ok) {
        set_err(err, err_cap, "%s", "could not set up the " CU_API " stream, events or cuBLAS");
        if (d->blas) cublasDestroy(d->blas);
#if !defined(DAVROS_HIP)
        if (d->blas_lt) cublasLtDestroy(d->blas_lt);
#endif
        cudaFree(d->blas_ws);
        for (int i = 0; i < 2; i++) {
            if (d->ev_start[i]) cudaEventDestroy(d->ev_start[i]);
            if (d->ev_end[i]) cudaEventDestroy(d->ev_end[i]);
        }
        if (d->stream) cudaStreamDestroy(d->stream);
        free(d);
        return NULL;
    }
    return d;
}

void cu_dev_close(CuDev *d) {
    if (!d) return;
    cudaSetDevice(d->index);
    cudaStreamSynchronize(d->stream);   /* every step's host function has run */
    pthread_mutex_destroy(&d->wmu);
    pthread_cond_destroy(&d->wcv);
    cublasDestroy(d->blas);
#if !defined(DAVROS_HIP)
    cublasLtDestroy(d->blas_lt);
#endif
    cudaFree(d->blas_ws);
    for (int i = 0; i < 2; i++) {
        cudaEventDestroy(d->ev_start[i]);
        cudaEventDestroy(d->ev_end[i]);
    }
    cudaStreamDestroy(d->stream);
    free(d);
}

const char *cu_dev_name(const CuDev *d) { return d ? d->name : ""; }
size_t cu_dev_memory(const CuDev *d) { return d ? d->mem : 0; }

size_t cu_dev_free(const CuDev *d) {
    size_t fr = 0, tot = 0;
    if (!d || cudaSetDevice(d->index) != cudaSuccess || cudaMemGetInfo(&fr, &tot) != cudaSuccess) return 0;
    return fr;
}

int cu_dev_integrated(const CuDev *d) {
    int v = 0;
    return d && cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, d->index) == cudaSuccess && v;
}

void cu_dev_driver(const CuDev *d, char *buf, size_t cap) {
    if (!cap) return;
    buf[0] = '\0';
    if (!d) return;
    int drv = 0, rt = 0, major = 0, minor = 0;
    (void)cudaDriverGetVersion(&drv);
    (void)cudaRuntimeGetVersion(&rt);
    (void)cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d->index);
    (void)cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d->index);
    snprintf(buf, cap, "cuda driver %d runtime %d sm_%d%d", drv, rt, major, minor);
}

void cu_dev_busy(const CuDev *d, unsigned long long *busy_ns, unsigned long long *steps) {
    *busy_ns = d ? atomic_load(&((CuDev *)d)->busy_ns) : 0;
    *steps = d ? atomic_load(&((CuDev *)d)->steps) : 0;
}

/* Queues the step's host function after its end event and offers the host
 * its wait (DvHost.wait_offload), which fails when tp (NCCL's group, NULL
 * for none) gives the step up: 0, or -1 when the function could not be
 * queued (end then synchronizes on the event). */
static int arm_wait(CuDev *d, CuTp *tp) {
    /* After the graph launch or the recorded kernels and the end event,
     * never inside a capture: a captured host function would become a host
     * node that runs again on every replay. */
    cudaSetDevice(d->index);
    pthread_mutex_lock(&d->wmu);
    d->wseq++;
    pthread_mutex_unlock(&d->wmu);
    if (cudaLaunchHostFunc(d->stream, step_done, d) != cudaSuccess) {
        pthread_mutex_lock(&d->wmu);
        d->wseq--;
        pthread_mutex_unlock(&d->wmu);
        (void)cudaGetLastError();
        return -1;
    }
    /* The slot is the device's own: one step in flight, and the host's
     * wait for it returns before end, which comes before the next begin. */
    d->wait = (struct CuWait){ d, d->ev_end[d->cur], d->wseq, tp };
    if (g_host && g_host->wait_offload) (void)g_host->wait_offload(step_wait, &d->wait);
    return 0;
}

/* After the host's wait (or none): whether the step failed, and its device
 * time (and the gap since the previous step) into the counters. */
static int collect(CuDev *d) {
    d->collected = 1;
    if (cudaEventSynchronize(d->ev_end[d->cur]) != cudaSuccess) return -1;
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, d->ev_start[d->cur], d->ev_end[d->cur]) == cudaSuccess && ms >= 0.0f) {
        atomic_fetch_add(&d->busy_ns, (unsigned long long)((double)ms * 1e6));
        atomic_fetch_add(&d->steps, 1);
    }
    float gap = 0.0f;
    if (g_host && g_host->step_gap && d->chained && d->have_prev &&
        cudaEventElapsedTime(&gap, d->ev_end[d->cur ^ 1], d->ev_start[d->cur]) == cudaSuccess && gap >= 0.0f)
        g_host->step_gap((double)gap / 1e3);
    d->have_prev = 1;
    return 0;
}

/* ── Model ────────────────────────────────────────────────────────────── */

/* A trellis matrix on the device (2026-11-23): one allocation (q) with the
 * sign bits, Paley's B^T (p > 2) and per row group its codes, scales, row
 * map and table, at these byte offsets. */
typedef struct {
    int a, p, n_groups;
    float norm;               /* (float)(1 / sqrt(n)), as tr_rht */
    int rot;                  /* matrices of one input with the same signs share a rotation id */
    const uint32_t *host_signs;
    size_t signs, bt;
    struct { int k, rows, has_map; size_t codes, scales, map, table; } g[TR_MAX_GROUPS];
} CuTr;

/* One projection: the stored weights (q, of type wt) and the F16 form
 * cuBLAS reads (h: q itself for F16 weights, a copy, or NULL); tr, for
 * trellis weights (wt CU_WT_TR); lt, the fixed cuBLASLt algorithm of its
 * shape (lt_plan; NULL: cublasGemmEx picks one per call). */
typedef struct CuLtPlan CuLtPlan;
typedef struct {
    void *q, *h;
    int   wt, n, d;
    CuTr *tr;
    const CuLtPlan *lt;
} CuW;

/* A layer's routed experts on the device (row 5-18): the F32 router
 * [ne][dim], and gate (e1), up (e3) and down (e2) of every expert in the
 * GEMV's device layout at strides s13 and s2. GPT-OSS's biases: the
 * router's logit bias rb [ne], and b1, b3 [ne][ehid] and b2 [ne][dim];
 * NULL: none. */
typedef struct {
    float *router;
    void  *e1, *e3, *e2;
    int    t13, t2;
    size_t s13, s2;
    float *rb, *b1, *b3, *b2;
    float *psb;   /* DeepSeek-V3's selection-only bias [ne] (exp_probs_b); NULL: none */
    /* The layer's shared expert (Qwen2-MoE, Qwen3.5-MoE; sh1.q NULL: none): gate, up and
     * down as dense projections, and the gate's row [dim] (NULL: weight 1). */
    CuW    sh1, sh3, sh2;
    float *shg;
    /* Gemma 4 26B-A4B (record_g4_moe; rsc NULL: none): the router's input scale over
     * sqrt(dim) [dim], each expert's output scale [ne], and the norms before the experts,
     * after the dense branch (CuLayer.w1 .. w3) and after the experts [dim]. */
    float *rsc, *esc, *pre2, *pn1, *pn2;
} CuExperts;

/* A host layer's router and experts as the streamed prompt steps copy
 * them (CuModel.st_*): byte offsets into one buffer, each 256-aligned, in
 * upload_moe's layout (gate, up and down of every expert at strides s13
 * and s2; the GPT-OSS biases and DeepSeek-V3's selection bias where the
 * model has them, else NO_PIECE). */
#define NO_PIECE ((size_t)-1)
typedef struct {
    size_t router, rb, e1, e3, e2, b1, b3, b2, psb, bytes;
    size_t s13, s2;
    int    t13, t2;
} CuStLay;

typedef struct {
    CuW       wq, wk, wv, wo, w1, w2, w3;
    float    *rms_att, *rms_ffn, *bq, *bk, *bv, *qn, *kn;
    float    *bo, *sinks;   /* output bias [dim] and sink logits [nq] (GPT-OSS); NULL: none */
    float    *post_att, *post_ffn;   /* Gemma's norms of wo's and w2's outputs; NULL: none */
    /* The layer's attention shape (layer_hd, config_layer_kv_heads): head width, KV heads,
     * Q and K/V widths, and its KV's first element of a slot's position. Gemma 4's layers
     * differ; every other model's equal CuModel's. */
    int       hd, nk, qd, kvd, kv_ofs;
    /* Paged with sliding blocks (CuModel.swa): 1 for a sliding-window layer, whose KV is in
     * kc_swa's blocks at kv_ofs (counted among the part's sliding layers), else 0. */
    int       kv_kind;
    int       no_wv;                 /* no attn_v: V is K's projection (Gemma 4's global layers) */
    /* A layer that reads an earlier layer's KV (Gemma 4's shared-KV layers, config_kv_source):
     * kv_src the source's index in the part, whose kv_ofs its attention reads; it holds no KV
     * (kvd 0: kv_ofs skips it) and has no K or V projection. -1: its own KV. */
    int       kv_src;
    int       hid;                   /* its dense FFN's width (Gemma 4's differ: w->ffn_dim) */
    /* Gemma 4's per-layer embedding tail (gemma4_layer_tail): inp_gate [ple_dim] x [dim],
     * proj [dim] x [ple_dim] and post_norm [dim]; pg.q NULL: none. */
    CuW       pg, pp;
    float    *ppn;
    float     out_scale;             /* x *= it after the layer (layer_output_scale); 0: none */
    CuExperts ex;   /* ex.router NULL: no device experts (dense, or the MoE split's host layer) */
    /* Qwen3.5's Gated DeltaNet layer (lin set; li its index among the
     * part's linear layers, and no KV: kv_ofs skips it): the qkv, z, alpha,
     * beta and out projections, the conv taps [conv][k], A and dt_bias
     * [nv], the gated norm [128]. */
    int       lin, li;
    CuW       lqkv, lz, la, lb, lout;
    float    *lconv, *lssm_a, *ldtb, *lnorm;
    /* An LFM2 short-conv layer (sc set; si its index among the part's, for scs; no KV): in_proj
     * [3 dim] x [dim], out_proj [dim] x [dim] and the taps [dim][K]. */
    int       sc, si;
    CuW       sc_in, sc_out;
    float    *sc_conv;
    /* Qwen4's sparse attention indexer of a full layer (qsa set; qi its
     * index among the part's indexer layers): the key and query
     * projections and their norms (qwen4_qsa.h). */
    int       qsa, qi;
    CuW       xk, xq;
    float    *xkn, *xqn;
    /* An absorbed MLA layer (record_mla; CuModel.mla): the query's rows (mqn: wq, or the
     * query LoRA's q_b [nq (nope + rope)] after q_a [ql] and its norm mqa_n), the KV
     * compression (mla_kv [lora + rope]) and the latent's norm mla_n, and the per-head
     * k_b [nq][lora][nope] and v_b [nq][v][lora] stacks in the GEMV's layout at strides skb and
     * svb, of types tkb and tvb; wo is CuLayer's. */
    CuW       mq_w, mqa_w, mla_kv;
    float    *mqa_n, *mla_n;
    void     *mkb, *mvb;
    size_t    skb, svb;
    int       tkb, tvb;
} CuLayer;

/* The tokens a Qwen4 part keeps per slot for the n-gram hash: the last
 * Q4_TOKS by position (stage_meta), at least ngram - 1. */
#define Q4_TOKS 8

/* A slot's rows a draft undo covers: its decode row and up to 8 drafts (backend.h seq_arm),
 * as the Vulkan module's VK_Q35_RB_ROWS. */
#define CU_RB_ROWS 9

/* The rows a step's armed slots list at most (CuModel.rb_cap). */
static int rb_cap_rows(int n_slots, int max_rows) {
    const long all = (long)n_slots * CU_RB_ROWS;
    return all < max_rows ? (int)all : max_rows;
}

/* The ints of the undo's lists (rb_list_d): the step's (the listed rows' count and their device
 * rows, then the armed slots' count and the slots: rb_step_ints, which an armed step copies
 * in), then a settle's (its rows' positions, slots and order, CU_RB_ROWS each, then Qwen4's
 * ring rows: a count and CU_RB_ROWS). */
static size_t rb_step_ints(int n_slots, int cap) { return 2 + (size_t)cap + (size_t)n_slots; }
static size_t rb_list_ints(int n_slots, int cap) {
    return rb_step_ints(n_slots, cap) + 4 * (size_t)CU_RB_ROWS + 1;
}

/* The undo's arena pieces (alloc_buffers' order, part_layout's count): b[0] the snapshot (every
 * slot's rs and cs), b[1] the qkv records, b[2] beta's records (alpha's the same), b[3] the
 * lists. */
static void rb_bytes(size_t b[4], int n_slots, int cap, int n_lin, int nv, int ss, int ck,
                     int conv) {
    const size_t lin = (size_t)n_lin, c = (size_t)cap;
    b[0] = (size_t)n_slots * lin * ((size_t)nv * (size_t)ss * (size_t)ss +
                                    (size_t)(ck - 1) * (size_t)conv) * 4;
    b[1] = lin * c * (size_t)conv * 4;
    b[2] = lin * c * (size_t)nv * 4;
    b[3] = rb_list_ints(n_slots, cap) * 4;
}
/* A layer's projections, in CuLayer order (those it does not hold have no
 * weights: q and tr NULL). */
#define CU_LAYER_WS 21
static void layer_ws(CuLayer *y, CuW **ws) {
    /* Gemma 4's F32 tail weights, an F32 shared expert and Qwen3.5's F32 alpha and beta run on
     * the F32 GEMV alone (tail_mm), no projection kernel: an empty entry. */
    static CuW none;
    CuW *sh[3] = { &y->ex.sh1, &y->ex.sh3, &y->ex.sh2 };
    for (int i = 0; i < 3; i++)   /* DeepSeek2's F32 shared expert: tail_mm too */
        if (sh[i]->wt == CU_WT_F32) sh[i] = &none;
    CuW *t[CU_LAYER_WS] = { &y->wq, &y->wk, &y->wv, &y->wo, &y->w1, &y->w2, &y->w3,
                            sh[0], sh[1], sh[2], &y->lqkv, &y->lz,
                            y->la.wt == CU_WT_F32 ? &none : &y->la,
                            y->lb.wt == CU_WT_F32 ? &none : &y->lb, &y->lout, &y->xk, &y->xq,
                            y->pg.wt == CU_WT_F32 ? &none : &y->pg,
                            y->pp.wt == CU_WT_F32 ? &none : &y->pp, &y->sc_in, &y->sc_out };
    memcpy(ws, t, sizeof(t));
}

typedef struct {
    uint64_t        key;
    cudaGraphExec_t exec;
    unsigned long   used;
} CuGraph;

/* A part's device copy of a LoRA adapter, and of a control vector (row 5-93). */
typedef struct {
    unsigned long long id;     /* LoRAWeights.id; 0: empty */
    unsigned long long used;   /* ex_clock at its last step */
    void *buf;                 /* every layer's and target's A then B, f16 */
    size_t bytes;              /* buf's, counted in device_bytes */
} CuLoraDev;

typedef struct {
    const SteerVec *v;
    char *buf;                 /* [n_layers][dim] f32, inv_norm2 [n_layers], has [n_layers] */
} CuSteerDev;

struct CuModel {
    CuDev *dev;
    const Config *cfg;
    const TransformerWeights *w;
    int n_slots, max_seq, max_rows;
    /* KV in blocks of CU_KV_BS positions (docs/design/gpu-paged-kv.md): n_kv_blocks in all,
     * max_blocks a sequence. paged: the host's tables name them (DvPartSpec.kv_blocks); else
     * the fixed table, slot s's position p in block s x max_blocks + p / CU_KV_BS. The step's
     * tables (stage_tables) go up in tbl_h's copy to tbl_d with the meta. */
    int n_kv_blocks, max_blocks, paged;
    int *tbl_d, *tbl_h;
    size_t tbl_ints;
    /* Paged with sliding blocks (row 5-274, DvPartSpec.kv_blocks_swa): the part's sliding
     * layers keep their KV in n_kv_blocks_swa blocks of their own (kc_swa, vc_swa, kv_sc_swa;
     * pos_elems_swa a position's elements), named by the host's sliding tables, which
     * stage_tables puts tbl_ints ints after the full ones in tbl_h and tbl_d. The full blocks
     * (kc, vc) then hold the other layers only (pos_elems). */
    int swa, n_kv_blocks_swa, pos_elems_swa;
    void *kc_swa, *vc_swa;
    const int **tbl_rows_swa;          /* [max_rows]: the host's sliding tables, device order */
    const int *const *step_table_swa;  /* the next begin's (cu_model_set_tables_swa) */
    const int **tbl_rows;           /* [max_rows]: the host's tables in device order */
    const int *const *step_table;   /* the next begin's host tables (cu_model_set_tables) */
    int dim, hidden, nq, nk, hd, kv_dim, qd, vocab;
    /* With per-layer shapes (Gemma 4) hd, kv_dim and qd are the widest layer's (the scratch);
     * pos_elems: a slot position's KV elements, every layer's heads x width. */
    int pos_elems;
    int mixed;                /* the layers have more than one shape: no cu_attention_rows */
    int l0, n_layers, first, last;
    CuLayer *L;
    CuW cls;
    float *rms_final, *freq;
    float *freq_swa;          /* the sliding layers' own RoPE table [hd / 2] (Gemma 3), or NULL */
    CuRope rope;              /* the RoPE options (rot, YaRN's ramp), set at create */
    CuRope rope_swa;          /* freq_swa's: the whole head, unscaled */
    void *kc, *vc;            /* the KV cache: F16 elements, or 8-bit codes (kv_q8) */
    int kv_q8;                /* 8-bit KV (cu_kv_q8 at create) */
    CuKvScales kv_sc;         /* kv_q8: the codes' scales */
    CuKvScales kv_sc_swa;     /* and the sliding blocks' (swa) */
    /* Scratch, [max_rows] rows each. */
    float *x, *xb, *q, *k, *v, *att, *hb, *hb2, *logits, *attn_part;
    void *xh;                 /* F16 activations for cuBLAS [max_rows][widest input] */
    const float *xh_of;       /* the buffer xh holds, converted in this step; NULL: none */
    void *xq;                 /* 8-bit activations (cu_quant_q8) [max_rows][widest], then scales */
    const float *xq_of;       /* the buffer xq holds; NULL: none */
    int q8_act;               /* integer GEMVs on 8-bit activations (default; tests turn it off) */
    void *wtmp;               /* F16 dequant scratch for a weight without a copy (NULL: none) */
    size_t wtmp_bytes;
    int xq_rows;              /* the rows xq holds (its scales follow them) */
    int xq_k;                 /* xq holds cu_quant_q8k's 256-blocks, not cu_quant_q8's 32-blocks */
    /* cuBLASLt plans (lt_plans), one per shape of the weights that GEMM. */
    CuLtPlan *lt;
    int n_lt;
    int n_dec;                /* this step: rows that want logits, first in its rows (stage_meta) */
    int n_gr;                 /* this step: rows 0 .. n_gr - 1 by their count (mm), the rest GEMM */
    /* Routed experts (some layer's ex.router set): ne experts, top_k picks a
     * row, ehid wide; scratch for E = max_rows x top_k entries. */
    int ne, top_k, ehid, moe_gating, moe_norm;   /* moe_gating: cu_moe_route's gating */
    float moe_scale;
    int moe_grp, moe_grp_used;           /* expert groups (DeepSeek-V3); 0: none */
    float *rlog, *wgt, *eh, *eh2, *ey;   /* [R][ne], [E], [E][ehid] x 2, [E][dim] */
    int *pick, *eid, *eer, *eofs;        /* [E] x 3, [ne + 1] */
    int shid;                            /* shared expert width, 0: no device layer has one */
    float *shy, *shl;                    /* its output [R][dim] and gate logits [R] */
    /* Absorbed MLA (DeepSeek-V2/V3, mla 1; record_mla), the Vulkan module's form: the latent
     * and rope widths, nope and v head widths, the query LoRA's width (0: none) and the
     * attention scale; a layer's KV is one F16 row of lora + rope a position (hd that, nk 1),
     * the latent serving as K and V. mla_freq [rope / 2] and mla_rope its RoPE table and
     * options; the scratch rows mq ([R][nq][nope + rope]), mqn ([R][nq][nope], k_b's input),
     * mqa ([R][nq][lora + rope], the attention's query), mla_in ([R][lora + rope]), mlat
     * ([R][nq][lora]: q_abs, then the latent sums) and mqr ([R][ql]); mpick [R][nq]: h, the
     * head of entry r nq + h, and its sort (meid, meer, mofs). */
    int mla, mla_lora, mla_rope, mla_nope, mla_v, mla_ql;
    float mla_scale;
    CuRope mla_rp;
    float *mla_freq, *mq, *mqn, *mqa, *mla_in, *mlat, *mqr;
    int *mpick, *meid, *meer, *mofs;
    /* Qwen3.5 (q35 1; 2: Qwen3-Next's head blocks): the part's linear
     * (n_lin) and attention (n_kvl) layers, their shape, each slot's
     * recurrent state rs [slot][n_lin][nv][ss][ss] and conv history cs
     * [slot][n_lin][ck - 1][conv] (the Vulkan module's layout), the
     * linear layers' scratch rows and the full layers' [Q | gate] rows. */
    int q35, n_lin, n_kvl, nkh, nv, ss, ck, conv, vd;
    float *rs, *cs, *sqkv, *sconv, *sz, *score, *sbeta, *salpha, *qg;
    /* LFM2's short convolutions (record_sconv; MoEConfig.sconv_layers): the part's n_sc conv
     * layers of sc_k taps, each slot's history scs [slot][n_sc][sc_k - 1][dim] (b * x), and the
     * step's in_proj rows sbcx [rows][3 dim] and conv output sco [rows][dim]. cu_q35_conv runs
     * the conv in its gated form. */
    int n_sc, sc_k;
    float *scs, *sbcx, *sco;
    /* Draft rows' undo (cu_model_seq_arm, cu_model_seq_settle; the Vulkan module's rb_*,
     * the same contract). rb_n[s] > 0: slot s's rows at positions [rb_p0[s], rb_p0[s] +
     * rb_n[s]) in the next step are drafts. That step (plan_rb) lists the armed slots' rows,
     * slot by slot in position order, in rb_list_h (count, then device rows; then the armed
     * slots' count and the slots), which record_in copies to rb_list_d: rb_k0[s] is slot s's
     * first entry, rb_pos[s] its first row's position, rb_rows[s] its rows. The step copies
     * those slots' rs and cs into rb_snap ([slot][rs | cs]) before its first layer, and each
     * linear layer's qkv, beta and alpha rows of the listed rows into rb_qkv [n_lin][rb_cap]
     * [conv], rb_beta and rb_alpha [n_lin][rb_cap][nv] (entry order); rb_snapped[s]: that
     * step took slot s's snapshot. Qwen4's n-gram conv ring and token ring, by position,
     * which drafts overwrite: rb_ple holds the listed slots' ring copies ([slot][kr][hc *
     * dim]) then the listed rows' conv inputs ([rb_cap][hc * dim]), rb_tok each slot's token
     * ring before the step and its rows' tokens ([slot][Q4_TOKS + CU_RB_ROWS], host). The
     * copies run from the device list, so an armed step keeps its CUDA graph (key bit 57). */
    float *rb_snap, *rb_qkv, *rb_beta, *rb_alpha, *rb_ple;
    int *rb_list_d, *rb_list_h;
    int *rb_p0, *rb_n, *rb_k0, *rb_pos, *rb_rows, *rb_snapped, *rb_tok;
    int rb_cap, rb_on;   /* rb_cap: listed rows at most; rb_on: this step has armed slots */
    /* Qwen4 (q4 set; transformer/qwen4.h): the hc residual streams of the
     * step's rows res [R][hc * dim] and the mixers' scratch (xn [R][hc *
     * dim], lo [R][lr + hc], lr [R][lr], gate [R][hc * dim], inj [R][hc]);
     * each layer's attention and FFN mixer and the head's (q4_mix: 2 a
     * layer, then the head), their norms (q4_norm, the same order). The
     * n-gram embedding's layer ple (-1: none), its key and value, norms
     * and conv taps, each slot's conv history ple_hist [slot][(k - 1)
     * ngram][hc * dim] (a ring by position), and the step's rows: the
     * decoded table rows (in meta after ord), key, val, gv and cn. Each
     * slot's last ngram - 1 tokens by position (q4_tok [slot][Q4_TOKS],
     * host side), from which stage_meta hashes each row's n-grams. */
    const Qwen4Weights *q4;
    int q4_hc, lr, wide, ple, ple_w;   /* q4_hc: Qwen4's residual streams (hc in qwen4.h) */
    CuW *q4_mix_down, *q4_mix_up;
    float **q4_norm;
    CuW ple_key, ple_val;
    float *ple_nk, *ple_nq, *ple_nc, *ple_conv, *ple_hist;
    float *res, *xn, *lo, *lrb, *gate, *inj, *pkey, *pval, *pgv, *pcn;
    int *q4_tok;
    /* Qwen4's indexer (qsa_layers > 0): its shape, each slot's raw keys
     * [indexer layer][slot][max_seq][qsa_d] and pooled keys [indexer layer]
     * [slot][max_seq / ratio + 1][qsa_d], the step's raw keys and queries,
     * the rows' block scores [R][max_seq / ratio + 1], picked cells [R]
     * [qsa_stride] and their counts [R] (0: dense). */
    int qsa_layers, qsa_d, qsa_h, qsa_ratio, qsa_top, qsa_stride, qsa_rot;
    float *qsa_raw, *qsa_pool, *qsa_kr, *qsa_q, *qsa_score, *qsa_freq;
    int *qsa_sel, *qsa_nsel;
    /* Gemma 4 26B-A4B (some device layer has CuExperts.rsc): the dense branch's output, and
     * the router's input then the routed branch's output (record_g4_moe), [R][dim]. */
    int    g4moe;
    float *g4a, *g4b;
    /* Gemma 4's per-layer embeddings (gemma4_ple_rows), g4_pw = n_layers x ple_dim wide, 0:
     * none (a part past layer 0 is refused). The model-wide projection g4_mp, its slices'
     * norm g4_pn [ple_dim] times 1 / sqrt(2); each row's per_layer_token_embd row, scaled by
     * sqrt(ple_dim) / sqrt(2) on the host (in meta after the n-gram rows, [R][g4_pw]); the
     * step's rows g4_ple [R][g4_pw], and a layer's gate g4_gate and its slice g4_sl
     * [R][ple_dim]. */
    int g4_pw;
    CuW g4_mp;
    float *g4_pn, *g4_ple, *g4_gate, *g4_sl;
    int attn_split, attn_chunk;   /* split attention's chunks per row and their length */
    int attn_rows_min;            /* shortest run for cu_attention_rows (0: never) */
    int n_blocks, n_rest;         /* this step: run blocks, rows left to cu_attention (meta) */
    int n_split;                  /* this step: chunks cu_attention launches (1: unsplit) */
    /* Device meta: x rows (first part: embeddings), pos, slot, the wanted
     * rows' indexes; its pinned host twin is copied in at a step's start. */
    char *meta_d, *meta_h;
    size_t meta_bytes;
    /* An eager step's first-part rows (stage_meta's rows_deferred): each
     * device row's step row (row_src) and the step's tokens, which
     * record_in embeds into meta_h piece by piece, each piece's copy
     * queued as soon as it is written, so the copy runs under the host's
     * embedding. */
    int *row_src;
    int rows_deferred;
    const int *step_tokens;
    int capturing;            /* graph_for is recording the step */
    float *out_h;             /* pinned: the step's logits (last part) or hidden rows */
    int *ids_d, *ids_h;       /* the wanted rows' greedy ids (row 5-193): after logits, out_h */
    int n_greedy;             /* this step: wanted rows whose want is 2 (stage_meta) */
    unsigned char *greedy;    /* [max_rows] host: wanted row i's want was 2 */
    /* The step's EOS masks (DvStep.mask of its greedy rows): mask_h[0] the
     * count, then that many offsets into logits that get -inf; copied in
     * outside the graph (queue_step), at most CU_MASK_MAX a step. */
    int *mask_d, *mask_h;
    int n_mask;
    int gemm_rows, graphs_on;
    int kq_off;               /* DAVROS_CU_KQ=0: no cu_kq_gemm (tests, A/B) */
    CuGraph graph[CU_GRAPH_CACHE];
    unsigned long graph_tick;
    unsigned long long graph_replays, graph_captures;
    unsigned long long run_blocks;   /* run blocks sent to cu_attention_rows since create */
    /* cu_model_set_taps (DvBackendOps.set_taps): the hidden rows a draft
     * reads. tap[j] is a layer-input index of the part or DV_TAP_*;
     * tap_d [2][max_rows][tap_w] gets them in device order (record_tap),
     * then in step order in its second half and in tap_h (pinned). taps_ok:
     * the last end's step kept them. */
    int tap[DFLASH_MAX_TAPS], n_tap, tap_w, taps_ok;
    float *tap_d, *tap_h;
    int step_rows;            /* the last step's rows (tap_d's step-order half holds them) */
    /* A DFlash draft on the part's device (row 3-134, cu_model_create_draft): draft is a
     * model of its own on the same stream with F16 KV, whose head is this part's (cls_lent:
     * the draft frees none) and whose context rows come from this part's taps. In the
     * draft: dfc and dfc_norm, its fc and fc's norm; ctx_in [max_rows][n_taps * target
     * dim], the context rows' taps; ctx_h (pinned) and ctx_d [4][max_rows], their step
     * rows, positions and slots, then a block step's attention ends by device row
     * (record_attn); ctx_ev after their copy in; blk_h, a block step's tokens, positions,
     * slots and wants (host). */
    struct CuModel *draft;
    int cls_lent;
    CuW dfc;
    float *dfc_norm, *ctx_in;
    int *ctx_h, *ctx_d, *blk_h;
    cudaEvent_t ctx_ev;
    size_t bf16_sat;          /* BF16 weights past F16's range, saturated at upload */
    int pending, pending_n;   /* a step in flight; its output rows */
    int pending_ids;          /* its greedy rows (n_greedy at begin): end_ids has ids */
    int end_failed;           /* the last end's step failed (cu_model_step_failed) */
    const DvHostFfn *host;    /* the MoE split: layers whose FFN the host runs (NULL: none) */
    float *hx_h;              /* pinned: a host layer's rows, read back and written again */
    /* The MoE split's streamed prompt steps (DvHostFfn.stream_rows; row
     * 5-223): from st_rows rows (0: never) a host layer's router and
     * experts are copied to st_dev for the step and its FFN runs there.
     * The host fills st_host[b] while the GPU works; st_ev[b] marks the
     * copy out of it done. st_lay[i]: part layer i's set (bytes 0: not a
     * host layer). */
    int st_rows;
    int st_ok;                /* the part streams (st_wanted): set before the upload */
    CuStLay *st_lay;
    void *st_dev;
    unsigned char *st_host[2];
    cudaEvent_t st_ev[2];
    size_t st_bytes;
    /* A streamed layer's picks come back (st_pick_h, pinned; st_pev after
     * the copy) before its experts are copied, so only the picked ones are
     * (st_used [ne]); st_copied counts the experts copied from the host. */
    int *st_pick_h;
    cudaEvent_t st_pev;
    unsigned char *st_used;
    unsigned long long st_copied;
    unsigned long long seg_polled;   /* the split's segments whose end seg_wait's poll saw */
    /* The MoE split's cache of hot experts with the host's bits (row
     * 5-245, DvHostFfn.run_cached): part layer i keeps hc[i].n of its
     * experts in hc[i].w (gate, up, down at strides s13, s13, s2, GGUF's
     * own blocks), and runs a step's picks of them on cu_hx_experts while
     * the host runs the rest. NULL: no such cache. */
    struct CuHotLayer *hc;
    int hc_poly;              /* the host's SiLU: 1 its AVX-512 polynomial, 0 glibc's expf */
    int hc_steps;             /* steps since create, for the hit counts' decay */
    unsigned long long hc_picks, hc_dev;   /* picks the cache layers saw, and ran here */
    unsigned long long st_gathered;       /* streamed experts taken from the slots (5-257) */
    void *hc_in;              /* device: a step's Q8_K rows, slots, rows; then g, u, hq, y */
    unsigned char *hc_host;   /* pinned: the same lists in, y out */
    cudaEvent_t hc_ev;        /* the device's picks are back in hc_host */
    size_t hc_xq, hc_lists, hc_y;   /* byte offsets in hc_in / hc_host */
    float *hc_g, *hc_u, *hc_yd;
    void *hc_hq;
    const char *hc_why;       /* why the part made no cache though asked */
    int hc_rows;              /* the rows of the layer run_cached is running */
    int hc_entries, hc_rows_sh;   /* its launch's cached and shared picks (hc_wait) */
    /* The host layers' shared experts with the host's bits (row 5-305,
     * DvHostFfn.shared_used): part layer i's runs here when sx_on[i] (its
     * Q8_0 matrices in L[i].ex.sh1..sh2), through run_cached with
     * sx_dev[i]'s entry ne set; sx_dev[i] is hc[i].on_dev when the layer
     * has cache slots, else its own [ne + 1]. sx_in (device) holds a step's
     * Q8_0 rows (sx_x0), then g and u; sx_y is the pinned output. NULL:
     * no layer's runs here. */
    unsigned char *sx_on;
    unsigned char **sx_dev;
    void *sx_in;
    unsigned char *sx_x0h;    /* pinned: a step's Q8_0 rows in */
    float *sx_y;              /* pinned: [max_rows][dim] the shared outputs out */
    size_t sx_x0;             /* byte offset of g in sx_in (the rows come first) */
    unsigned long long sx_picks;   /* shared picks run here since create */
    cudaEvent_t sx_ev;        /* the device's picks of a run_cached launch are back */
    int failed;               /* a launch failed while queueing the step */
    /* Device memory the part holds: each allocation (the arena, kc, vc,
     * wtmp, each F16 copy) at its cost in whole granules (alloc_cost). */
    size_t device_bytes;
    int    small_allocs;      /* dev_alloc's allocations under a granule (cu_model_small_allocs) */
    char *arena;              /* every piece but kc, vc, wtmp and the copies (dev_take) */
    size_t arena_cap, arena_used;
    size_t weight_bytes;      /* weights, norms, head and RoPE table: the arena's first pieces */
    size_t copies_bytes;      /* their F16 copies for cuBLAS (make_f16_copies), at alloc_cost */
    size_t copies_want;       /* the copies of every quantized weight, at alloc_cost */
    /* Trellis projections: their rotated input [max_rows][tr_wide] (one
     * buffer: the stream orders each rotation after the matmuls that read
     * the one before), which buffer and rotation it holds in this step
     * (xr_of NULL: none), and the next rotation id. */
    float *xr;
    const float *xr_of;
    int xr_rot;
    int tr_wide, tr_rot_next;
    /* Tensor parallel (2026-11-30, ROADMAP 5.6): rank tp_rank of tp_n
     * (tp_n 1: a whole model). The rank holds query heads [q0, q0 + nq)
     * and KV heads [k0, k0 + nk) of the model's (nq, nk, qd, kv_dim are
     * the rank's), FFN rows [f0, f0 + hidden), and wo and w2 restricted to
     * its columns; each layer's attention and FFN outputs are partial sums
     * that cu_tp_allreduce adds over the ranks (tp_part, tp_hbuf, ...).
     * Rank 0 alone runs the classifier, on the whole vocabulary; the other
     * ranks' steps end after the last layer. full_qd, full_hidden: the
     * model's widths. */
    int tp_rank, tp_n, q0, k0, f0, full_qd, full_hidden;
    float *tp_part;           /* the rank's partial sum [max_rows][dim] */
    float *tp_hbuf;           /* host-mapped [2][tp_n][max_rows * dim] (the group's, device view) */
    unsigned *tp_flags;       /* host-mapped [tp_n * 32] (the group's, device view) */
    unsigned *tp_counter;     /* device: [0] the last sync point */
    int *tp_err;              /* device: a wait ran past its budget */
    int *tp_err_h;            /* pinned twin of tp_err, copied out at the step's end */
    long long tp_budget;      /* nanoseconds a wait may spin (30 s) */
    /* The group's NCCL communicators (cu_tp_create; NULL: the mapped-host
     * all-reduce): tp_out sums tp_part over the ranks there, in place. */
    CuNcclGroup *tp_nccl;
    /* The classifier split by vocabulary (ROADMAP 5.6, row 5-40): every
     * rank of the last part holds rows [cls_v0, cls_v0 + cls_vn) of the
     * head (head 1) and writes those logits into rank 0's out_h, whose
     * address and pitch out_all names (rank 0's own out_h, the group's
     * host view). tp_n 1: the whole vocabulary, out_all = out_h. */
    int head, cls_v0, cls_vn;
    float *out_all;
    /* LoRA adapters and steering (row 5-93), set for the next step by
     * cu_model_set_extras. lora_dev[] holds device copies of the adapters
     * recent steps ran (n_slots entries at most, by LoRAWeights.id), their
     * modules in lora_tab_h / lora_tab_d [layer][target][n_slots]; each
     * step row's entry (-1: none) and steering in lora_slot_h, steer_h, in
     * device row order in ex_h (pinned: [max_rows] ints, then [max_rows]
     * CuSteerRow), copied to ex_d at the step's start. steer_dev[] the vectors
     * steps met, by address. */
    CuLoraDev *lora_dev;
    unsigned long long ex_clock;
    CuLoraMod *lora_tab_h, *lora_tab_d;
    int *lora_slot_h;
    CuSteerRow *steer_h;
    void *ex_h, *ex_d;
    float *ex_t;              /* the shrink's output [max_rows][3][CU_LORA_KMAX] */
    CuSteerDev *steer_dev;
    int n_steer_dev;
    int lora_on, steer_on;    /* the next step's (cu_model_set_extras) */
};

/* Part layer i's projections (i == n_layers: the head's) into ws, at most
 * CU_PART_WS, and their count: the layer's (layer_ws), then Gemma 4's per-layer embedding
 * projection with layer 0, or Qwen4's mixers of the layer and, at its n-gram layer, the key
 * and value (the head: the classifier, then the head's mixer). Entries without weights (q
 * and tr NULL) are not on the device. */
#define CU_PART_WS (CU_LAYER_WS + 6)
static int part_ws(CuModel *m, int i, CuW **ws) {
    int k = 0;
    if (i < m->n_layers) {
        layer_ws(&m->L[i], ws);
        k = CU_LAYER_WS;
    } else if (m->head) {
        ws[k++] = &m->cls;
        if (m->dfc.q) ws[k++] = &m->dfc;   /* a DFlash draft's fc, beside its lent head */
    }
    if (i == 0 && m->g4_pw > 0 && m->g4_mp.wt != CU_WT_F32) ws[k++] = &m->g4_mp;
    if (!m->q4) return k;
    for (int j = 2 * i; j < 2 * i + (i < m->n_layers ? 2 : 1); j++) {
        ws[k++] = &m->q4_mix_down[j];
        ws[k++] = &m->q4_mix_up[j];
    }
    if (i == m->ple) {
        ws[k++] = &m->ple_key;
        ws[k++] = &m->ple_val;
    }
    return k;
}

static int head_width(const Config *cfg, const MoEConfig *mc) {
    /* Absorbed MLA: the cache's one row of latent and rope key a position (record_mla). */
    if (mc && mc->has_mla) return mc->kv_lora_rank + mc->qk_rope_head_dim;
    return mc && (mc->has_qk_norm || mc->has_linear_attn) && mc->attn_head_dim > 0
               ? mc->attn_head_dim : cfg->dim / cfg->n_heads;
}

/* Layer l's head width and KV head count, as the CPU's wide-head cache keeps them
 * (config_layer_head_dim, config_layer_kv_heads): Gemma 4's sliding layers have their own
 * width (MoEConfig.attn_head_dim_swa), its global layers their own KV head count
 * (Config.kv_heads_global); every other model's layers share head_width and n_kv_heads. */
static int layer_hd(const Config *cfg, const MoEConfig *mc, int l) {
    return config_layer_head_dim(cfg, head_width(cfg, mc), mc ? mc->attn_head_dim_swa : 0, l);
}

/* Layer l's KV heads: absorbed MLA keeps one row a position, one head (head_width). */
static int layer_nk(const Config *cfg, const MoEConfig *mc, int l) {
    return mc && mc->has_mla ? 1 : config_layer_kv_heads(cfg, l);
}

/* Layers [l0, l1)'s widest head and K/V row, a slot position's KV elements over all of them,
 * and a width that is not a multiple of 32 (no 8-bit KV, cu_kv_q8), else the widest. */
/* A part's attention shape: the widest head and K/V width (the scratch), the 8-bit KV's
 * width test (q8_hd), and a position's KV elements over every layer (pos_elems), of which
 * pos_elems_swa are the sliding-window layers' (the share sliding blocks would hold). */
typedef struct { int hd, kvd, q8_hd; size_t pos_elems, pos_elems_swa; } PartShape;

static PartShape part_shape(const Config *cfg, const MoEConfig *mc, int l0, int l1) {
    PartShape s = { 0, 0, 0, 0, 0 };
    int odd = 0;
    for (int l = l0; l < l1; l++) {
        /* A Gated DeltaNet layer (Qwen3.5) keeps no KV; nor does a layer that reads an earlier
         * layer's (Gemma 4), whose widths the scratch still takes. */
        if (mc && mc->has_linear_attn && !q35_layer_is_full_attn(mc, l)) continue;
        if (moe_layer_is_sconv(mc, l)) continue;   /* LFM2's short convolutions */
        const int hd = layer_hd(cfg, mc, l), kvd = hd * layer_nk(cfg, mc, l);
        if (hd > s.hd) s.hd = hd;
        if (kvd > s.kvd) s.kvd = kvd;
        if (hd % 32) odd = hd;
        if (config_kv_source(cfg, l) != l) continue;
        s.pos_elems += (size_t)kvd;
        if (config_layer_is_swa(cfg, l)) s.pos_elems_swa += (size_t)kvd;
    }
    s.q8_hd = odd ? odd : s.hd;
    /* cu_attn_mla reads F16 rows only: an MLA part's 8-bit KV request keeps F16 (cu_kv_q8). */
    if (mc && mc->has_mla) s.q8_hd = 1;
    return s;
}

/* The sliding layers' RoPE table's width (rope_freq_swa): Gemma 4's own, else the head's. */
static int swa_width(const Config *cfg, const MoEConfig *mc) {
    return mc && mc->attn_head_dim_swa > 0 ? mc->attn_head_dim_swa : head_width(cfg, mc);
}

/* A part's attention layers among [l0, l1): every layer, or Qwen3.5's
 * full-attention ones, or LFM2's attention ones (the only layers with KV). */
static int kv_layers(const MoEConfig *mc, int l0, int l1) {
    int n = 0;
    if (mc && mc->sconv_layers) {
        for (int l = l0; l < l1; l++) n += !moe_layer_is_sconv(mc, l);
        return n;
    }
    if (!(mc && mc->has_linear_attn)) return l1 - l0;
    for (int l = l0; l < l1; l++) n += q35_layer_is_full_attn(mc, l);
    return n;
}

/* Whether a part of head width hd keeps its KV in 8 bits: --kv-type i8 or
 * i4 (DvHost.kv_type; the GPU has no 4-bit KV, as on Vulkan), or
 * DAVROS_CU_KV=q8 (tests; f16 forces F16). An 8-bit cache needs hd a
 * multiple of 32 (one scale per 32 elements) and keeps F16 otherwise. */
int cu_kv_q8(int hd) {
    const char *e = getenv("DAVROS_CU_KV");
    int q8 = g_host && g_host->kv_type && g_host->kv_type() != 0;   /* KV_TYPE_F32 */
    if (e && strcmp(e, "q8") == 0) q8 = 1;
    if (e && strcmp(e, "f16") == 0) q8 = 0;
    return q8 && hd % 32 == 0;
}

/* KV bytes per element, in 1/16 bytes: F16 32, 8-bit 17 (a byte and two
 * bytes of scale per 32). */
static size_t kv_sixteenths(int hd) { return cu_kv_q8(hd) ? 17 : 32; }

static const float *qk_norm_w(const TransformerWeights *w, const MoEConfig *mc, int l, int k) {
    float **wide = k ? w->qwen3moe_attn_k_norm : w->qwen3moe_attn_q_norm;
    float **std = k ? w->q35_attn_k_norm : w->q35_attn_q_norm;
    if (mc && mc->has_qk_norm && wide) return wide[l];
    return std ? std[l] : NULL;
}

/* The trellis weight type: not a cu_gemv type, run by cu_tr_*. */
#define CU_WT_TR 16

static int map_type(int t) {
    if (t == WEIGHT_TYPE_Q4_0) return CU_WT_Q4_0;          /* 4 and 5 bits on the device (5-77) */
    if (t == WEIGHT_TYPE_Q5_0) return CU_WT_Q5_0;
    if (dv_q8_0_source_type(t) >= 0) return CU_WT_Q8_0;   /* converted at upload (dv_to_q8_0) */
    switch (t) {
    case WEIGHT_TYPE_TRELLIS: return CU_WT_TR;
    case WEIGHT_TYPE_F16: case WEIGHT_TYPE_BF16: return CU_WT_F16;   /* BF16 converted at upload */
    case WEIGHT_TYPE_Q8_0: case WEIGHT_TYPE_Q8_0_R16: return CU_WT_Q8_0;
    case WEIGHT_TYPE_Q4K: case WEIGHT_TYPE_Q4K_X8: return CU_WT_Q4K;
    case WEIGHT_TYPE_Q6K: return CU_WT_Q6K;
    default: return -1;
    }
}

/* Whether the model is Gemma 4 26B-A4B's layout: routed experts beside a dense GeGLU FFN
 * in every layer (gemma4_moe_ffn). */
static int g4_moe(const TransformerWeights *w) { return w->g4 && w->g4->router_scale; }

/* Why a model's layer l cannot run here, or NULL. host_ffn: the layer has
 * no dense FFN projections (routed experts, on the host or the device), so
 * only its attention projections are checked; lin: a Gated DeltaNet layer
 * (q35_unsupported checks its projections), so only its FFN's are. moe_l: a
 * routed-expert layer (host or device), whose post-FFN norm only Gemma 4's
 * MoE layers run. */
static const char *layer_unsupported(const TransformerWeights *w, int l, int host_ffn, int lin,
                                     int moe_l) {
    const int t[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l],
                       w->w1_type[l], w->w2_type[l], w->w3_type[l] };
    const int np = host_ffn ? 4 : 7, p0 = lin ? 4 : 0;
    for (int i = p0; i < np; i++)
        if (map_type(t[i]) < 0 && !(i == 2 && !w->wv[l]))   /* no attn_v: V from K */
            return "only F16, BF16, Q8_0, Q4_0/1, Q5_0/1, Q2_K-Q6_K and trellis projection weights run on " CU_API " so far";
    const void *ws[7] = { w->wq[l], w->wk[l], w->wv[l], w->wo[l], w->w1[l], w->w2[l], w->w3[l] };
    for (int i = p0; i < np; i++) {
        int a, p;
        /* cu_tr_rht: the row in 48 KiB of shared memory, a thread per Paley output. */
        if (t[i] == WEIGHT_TYPE_TRELLIS &&
            (tr_rht_factor(((const TrMatrix *)ws[i])->n, &a, &p) != 0 || p > 256 ||
             ((const TrMatrix *)ws[i])->n > 12288))
            return "a trellis matrix wider than the " CU_API " rotation takes";
    }
    /* MLA keeps its latent's norm in rms_attn_sub_norm (upload_mla); its wq .. wo are
     * its own (lin set, mla_unsupported). */
    if ((w->rms_attn_sub_norm && w->rms_attn_sub_norm[l] && !(lin && w->mla_wkv_a)) ||
        (w->rms_ffn_sub_norm && w->rms_ffn_sub_norm[l]))
        return "sub-norms are not on the " CU_API " path yet";
    /* Gemma's post-norms run in a dense layer (post_norm) and in Gemma 4's MoE layers (after
     * both branches); another routed-expert layer's FFN adds into x itself. */
    if (w->rms_post_ffn_weight && w->rms_post_ffn_weight[l] && moe_l && !g4_moe(w))
        return "a post-FFN norm after routed experts is not on the " CU_API " path yet";
    if ((w->b1 && w->b1[l]) || (w->b2 && w->b2[l]) || (w->att_norm_b && w->att_norm_b[l]))
        return "FFN and attention-norm biases (Phi-2) are not on the " CU_API " path yet";
    if (!host_ffn && !w->w3[l]) return "a gateless FFN (Phi-2) is not on the " CU_API " path yet";
    if (w->ffn_norm_b && w->ffn_norm_b[l])
        return "FFN-norm biases (StarCoder2) are not on the " CU_API " path yet";
    return NULL;
}

/* A GGUF expert type as a cu_moe_gemv weight type, or -1. */
static int expert_type(int gguf) {
    switch (gguf) {
    case GGUF_TYPE_F16: return CU_WT_F16;
    case GGUF_TYPE_Q8_0: return CU_WT_Q8_0;
    case GGUF_TYPE_Q4_K: return CU_WT_Q4K;
    case GGUF_TYPE_Q5_K: return CU_WT_Q5K;
    case GGUF_TYPE_Q6_K: return CU_WT_Q6K;
    case GGUF_TYPE_MXFP4: return CU_WT_MXFP4;
    case GGUF_TYPE_Q5_0: return CU_WT_Q5_0;
    case GGUF_TYPE_Q5_1: return CU_WT_Q5_1;
    default: return -1;
    }
}

/* Whether expert type t (expert_type) is a 256-element K-quant block, which the
 * 8-bit GEMV (cu_moe_gemv_kq8) runs. */
static int expert_kq(int t) { return t == CU_WT_Q4K || t == CU_WT_Q5K || t == CU_WT_Q6K; }

/* The fewest decode rows of a step whose routed experts of types t13 (gate and up) and t2
 * (down) run on cu_moe_gemm (cu_moe_gemm_from: more for K-quants on 8-bit activations). */
static int moe_gemm_from(const CuModel *m, int t13, int t2) {
    return cu_moe_gemm_from(m->ne, m->top_k, m->q8_act && expert_kq(t13) && expert_kq(t2));
}

/* A layer whose experts the device runs: neither the MoE split's host
 * layer nor a dense one. */
static int device_moe(const MoEConfig *mc, const unsigned char *host, int l) {
    return mc && mc->is_moe && moe_layer_is_moe(mc, l) && !(host && host[l]);
}

/* An MLA k_b or v_b stack's loader type (WEIGHT_TYPE_*, mla_head_stack) as the expert type
 * cu_moe_gemv reads it in, or -1: each head's matrix is one "expert" (record_mla). */
static int mla_stack_type(int weight_type) {
    switch (weight_type) {
    case WEIGHT_TYPE_F16: return CU_WT_F16;
    case WEIGHT_TYPE_Q8_0: return CU_WT_Q8_0;
    case WEIGHT_TYPE_Q4K: return CU_WT_Q4K;
    case WEIGHT_TYPE_Q6K: return CU_WT_Q6K;
    case WEIGHT_TYPE_Q5_0: return CU_WT_Q5_0;
    case WEIGHT_TYPE_Q5_1: return CU_WT_Q5_1;
    default: return -1;
    }
}

/* Bytes of one row of n weights of an MLA stack type mla_stack_type takes, as the loader's
 * tn_dense_row_bytes steps through the stack (mla_head_stack); 0 for any other type. */
static size_t mla_row_bytes(int weight_type, int n) {
    switch (weight_type) {
    case WEIGHT_TYPE_F16: return (size_t)n * 2;
    case WEIGHT_TYPE_Q8_0: return (size_t)n / 32 * 34;
    case WEIGHT_TYPE_Q4K: return (size_t)n / 256 * 144;
    case WEIGHT_TYPE_Q6K: return (size_t)n / 256 * 210;
    case WEIGHT_TYPE_Q5_0: return (size_t)n / 32 * 22;
    case WEIGHT_TYPE_Q5_1: return (size_t)n / 32 * 24;
    default: return 0;
    }
}

/* MLA's attention scale, mla_attention.c's mla_kq_scale (llama.cpp deepseek2.cpp's kq_scale):
 * mscale^2 / sqrt(nope + rope), with mscale = 1 + rope_yarn_log_mul ln(1 / freq_scale) under
 * YaRN, else 1. This must stay identical to the CPU's. */
static float mla_kq_scale(const Config *cfg, const MoEConfig *mc) {
    float mscale = 1.0f;
    if (cfg->rope_yarn_ext_factor != 0.0f && cfg->rope_yarn_log_mul != 0.0f &&
        cfg->rope_freq_scale < 1.0f)
        mscale = 1.0f + cfg->rope_yarn_log_mul * logf(1.0f / cfg->rope_freq_scale);
    return mscale * mscale / sqrtf((float)(mc->qk_nope_head_dim + mc->qk_rope_head_dim));
}

/* Whether an MLA model's attention runs on the device (record_mla), or why not: the absorbed
 * layout only (the fused one, legacy V2-Lite files, expands K and V per head), widths the
 * kernels take, per-head k_b and v_b stacks cu_moe_gemv reads, and one device (tensor
 * parallel splits no latent). */
static const char *mla_unsupported(const Config *cfg, const TransformerWeights *w,
                                   const MoEConfig *mc) {
    if (!mc->mla_absorbed)
        return "MLA's fused layout (a legacy file without a query LoRA) runs on the CPU only";
    const int lora = mc->kv_lora_rank, rope = mc->qk_rope_head_dim, nope = mc->qk_nope_head_dim;
    const int vd = mc->v_head_dim, ql = mc->q_lora_rank;
    if (lora % 32 || nope % 32 || vd % 32 || rope % 4 || rope <= 0 || (ql > 0 && ql % 32))
        return "MLA widths that are not multiples of 32 (the rope width of 4)";
    if (lora + rope > 640 || lora > 512)
        return "an MLA latent row wider than cu_attn_mla takes (640, a latent of 512)";
    if (cfg->n_heads > CU_MOE_MAXE) return "more MLA heads than the head sort takes";
    for (int l = 0; l < cfg->n_layers; l++) {
        const int kt = mla_stack_type(w->mla_wk_b_type[l]);
        const int vt = mla_stack_type(w->mla_wv_b_type[l]);
        if (kt < 0 || vt < 0)
            return "only F16, Q8_0, Q5_0, Q5_1, Q4_K and Q6_K MLA k_b and v_b stacks run on "
                   CU_API;
        if (((kt == CU_WT_Q4K || kt == CU_WT_Q6K) && nope % 256) ||
            ((vt == CU_WT_Q4K || vt == CU_WT_Q6K) && lora % 256))
            return "K-quant MLA k_b or v_b stacks need widths that are multiples of 256";
        const int t[4] = { ql > 0 ? w->mla_wq_a_type[l] : w->mla_wq_type[l],
                           ql > 0 ? w->mla_wq_b_type[l] : WEIGHT_TYPE_F16,
                           w->mla_wkv_a_type[l], w->wo_type[l] };
        for (int i = 0; i < 4; i++)
            if (map_type(t[i]) < 0 || map_type(t[i]) == CU_WT_TR)
                return "an MLA projection type the " CU_API " module does not read";
    }
    return NULL;
}

/* A shared expert matrix's GGUF type (shared_w*_type_per_layer) as the loader type the
 * dense projections' upload takes (map_type), or -1. */
static int shared_type(int gguf) {
    switch (gguf) {
    case GGUF_TYPE_F32: return WEIGHT_TYPE_F32;   /* DeepSeek2's (DS_LOAD_SHEXP_HEAP) */
    case GGUF_TYPE_F16: return WEIGHT_TYPE_F16;
    case GGUF_TYPE_BF16: return WEIGHT_TYPE_BF16;
    case GGUF_TYPE_Q8_0: return WEIGHT_TYPE_Q8_0;
    case GGUF_TYPE_Q4_K: return WEIGHT_TYPE_Q4K;
    case GGUF_TYPE_Q5_K: return WEIGHT_TYPE_Q5K;
    case GGUF_TYPE_Q6_K: return WEIGHT_TYPE_Q6K;
    case GGUF_TYPE_Q4_0: return WEIGHT_TYPE_Q4_0;
    case GGUF_TYPE_Q4_1: return WEIGHT_TYPE_Q4_1;
    case GGUF_TYPE_Q5_0: return WEIGHT_TYPE_Q5_0;
    case GGUF_TYPE_Q5_1: return WEIGHT_TYPE_Q5_1;
    case GGUF_TYPE_Q2_K: return WEIGHT_TYPE_Q2K;
    case GGUF_TYPE_Q3_K: return WEIGHT_TYPE_Q3K;
    case GGUF_TYPE_IQ4_XS: return WEIGHT_TYPE_IQ4XS;
    case GGUF_TYPE_IQ4_NL: return WEIGHT_TYPE_IQ4NL;
    default: return -1;
    }
}

/* Whether layer l has a shared expert (n_shared_experts, its gate, up and down). */
static int has_shared(const TransformerWeights *w, const MoEConfig *mc, int l) {
    return mc->n_shared_experts > 0 && w->moe_shared_w1 && w->moe_shared_w1[l];
}

/* Why device layer l's shared expert cannot run here, or NULL: types the dense upload
 * takes (K-quants on 256-wide inputs, the rest on 32-wide), a width within the FFN
 * buffers (hb, hb2: hidden_dim wide). */
static const char *shared_unsupported(const Config *cfg, const TransformerWeights *w,
                                      const MoEConfig *mc, int l) {
    const int sh = mc->shared_expert_hidden_dim;
    if (!w->moe_shared_w3 || !w->moe_shared_w2 || !w->moe_shared_w3[l] || !w->moe_shared_w2[l] ||
        !w->shared_w1_type_per_layer || !w->shared_w2_type_per_layer ||
        !w->shared_w3_type_per_layer)
        return "a shared expert without its up and down matrices or their types";
    if (sh <= 0 || sh % 32 || sh > cfg->hidden_dim)
        return "a shared expert wider than the FFN buffers or not a multiple of 32";
    const int t[3] = { w->shared_w1_type_per_layer[l], w->shared_w3_type_per_layer[l],
                       w->shared_w2_type_per_layer[l] };
    for (int i = 0; i < 3; i++) {
        const int lt = shared_type(t[i]);
        if (lt < 0 || (lt != WEIGHT_TYPE_F32 && map_type(lt) < 0))
            return "a shared expert type the " CU_API " module does not read";
        const int kq = lt == WEIGHT_TYPE_Q4K || lt == WEIGHT_TYPE_Q5K || lt == WEIGHT_TYPE_Q6K ||
                       lt == WEIGHT_TYPE_Q2K || lt == WEIGHT_TYPE_Q3K || lt == WEIGHT_TYPE_IQ4XS;
        if (kq && (i == 2 ? sh : cfg->dim) % 256)
            return "K-quant shared experts need widths that are multiples of 256";
    }
    return NULL;
}

/* Why the device cannot run a MoE model's routed experts (the layers that
 * are not host's), or NULL; vk_model.c's moe_supported, for the GEMV's
 * weight types. */
static const char *moe_unsupported(const Config *cfg, const TransformerWeights *w,
                                   const MoEConfig *mc, const unsigned char *host) {
    int dev = 0;
    for (int l = 0; l < cfg->n_layers; l++) dev += device_moe(mc, host, l);
    if (!dev) return NULL;
#if defined(DAVROS_HIP)
    /* Not run on an AMD GPU yet (none in reach), as the MoE split. */
    return "routed experts are not tested on HIP yet";
#endif
    /* DeepSeek's leading dense layers run the dense FFN (device_moe); Llama 4's interleaved
     * ones do not run here. */
    if (mc->moe_layer_step > 0)
        return "dense layers among the MoE layers are not on the " CU_API " expert path yet";
    if (mc->num_experts_per_tok < 1 || mc->num_experts_per_tok > CU_MOE_MAXK ||
        mc->num_experts > CU_MOE_MAXE)
        return "more experts per token than the " CU_API " router takes";
    if (mc->expert_gating_func != 0 && mc->expert_gating_func != MOE_GATING_SOFTMAX &&
        mc->expert_gating_func != MOE_GATING_SIGMOID &&
        mc->expert_gating_func != MOE_GATING_SOFTMAX_WEIGHT)
        return "only softmax, sigmoid and softmax-of-the-picks expert gating run on " CU_API;
    if (mc->weight_before_ffn)
        return "routing weights before the FFN are not on the " CU_API " path yet";
    if (mc->n_expert_groups > CU_MOE_MAXG)
        return "more expert groups than the " CU_API " router takes";
    if (!w->has_expert_quant || !w->moe_gate_w || !w->expert_w13_quant_per_layer ||
        !w->expert_w2_quant_per_layer)
        return "experts not in the GGUF stacked layout";
    if (mc->expert_hidden_dim % 32) return "expert width not a multiple of 32";
    for (int l = 0; l < cfg->n_layers; l++) {
        if (!device_moe(mc, host, l)) continue;
        /* A router logit bias, the experts' biases (GPT-OSS) and a selection-only bias
         * (DeepSeek-V3's moe_probs_b) run on the device's layers. */
        int a = expert_type(w->expert_w13_quant_per_layer[l]);
        int b = expert_type(w->expert_w2_quant_per_layer[l]);
        if (a < 0 || b < 0)
            return "only F16, Q8_0, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K and MXFP4 expert weights run "
                   "on " CU_API " so far";
        if ((expert_kq(a) && cfg->dim % 256) || (expert_kq(b) && mc->expert_hidden_dim % 256))
            return "K-quant experts need widths that are multiples of 256";
        if (has_shared(w, mc, l)) {
            const char *why = shared_unsupported(cfg, w, mc, l);
            if (why) return why;
        }
    }
    return NULL;
}

static int cls_type(const TransformerWeights *w);

/* A weight type upload_weight takes (no trellis), for Qwen4's mixers and n-gram projections. */
static int plain_type_ok(int t) {
    const int wt = map_type(t);
    return wt >= 0 && wt != CU_WT_TR;
}

/* Qwen4's hyper-connections, n-gram embedding and indexer as this module
 * runs them (record_q4_*), or why not. A Qwen4 part holds every layer: a
 * later part would get one row of dim, not the hc streams, and the n-gram
 * layer needs the tokens. */
static const char *q4_unsupported(const Config *cfg, const TransformerWeights *w,
                                  const MoEConfig *mc) {
    const Qwen4Weights *q = w->q4;
    if (!mc || !mc->has_linear_attn || !mc->is_moe || !q->attn || !q->ffn)
        return "Qwen4 without its Gated DeltaNet and routed experts is not a model this path knows";
    if (q->mtp_eh) return "Qwen4's MTP block runs on the CPU only";
    for (int j = 0; j <= 2 * cfg->n_layers; j++) {
        const Qwen4Mixer *x = j == 2 * cfg->n_layers ? &q->head
                              : j % 2 ? &q->ffn[j / 2] : &q->attn[j / 2];
        if (!plain_type_ok(x->down_type) || !plain_type_ok(x->up_type))
            return "a hyper-connection mixer type the " CU_API " module does not read";
    }
    if ((q->hc * cfg->dim) % 256 || q->low_rank % 32)
        return "hyper-connection widths the " CU_API " kernels do not take";
    if (q->ple_layer >= 0) {
        const int emb = q->n_heads * q->row_dim;
        if (!plain_type_ok(q->key_type) || !plain_type_ok(q->value_type) || emb % 32 ||
            q->conv_k > 8)
            return "an n-gram embedding the " CU_API " module does not read";
    }
    for (int l = 0; q->qsa && mc->qsa_ratio > 0 && l < cfg->n_layers; l++) {
        const Qwen4Indexer *ix = &q->qsa[l];
        if (!q35_layer_is_full_attn(mc, l)) continue;
        if (!ix->k_proj) return "a full layer without its sparse attention indexer";
        /* qsa_pool_kernel's key in 512 floats of shared memory; the picked cells' scores in
         * 40 KiB (cu_attention_sel); the decode attention's head widths. */
        if (mc->qsa_dim > 512 || mc->qsa_dim % 32 || (mc->qsa_top_k + mc->qsa_ratio) * 4 > 40960 ||
            mc->qsa_top_k % mc->qsa_ratio || !plain_type_ok(ix->k_type) ||
            !plain_type_ok(ix->q_type) || mc->attn_head_dim % 64 || mc->attn_head_dim > 256)
            return "a sparse attention indexer the " CU_API " module does not take";
    }
    return NULL;
}

/* Qwen3.5/3.6's shapes and weights as cu_q35_conv and cu_q35_delta take
 * them (the Vulkan module's q35_supported), or why not. */
static const char *q35_unsupported(const Config *cfg, const TransformerWeights *w,
                                   const MoEConfig *mc) {
    if (mc->ssm_state_size != 128 || mc->ssm_conv_kernel < 2 || mc->ssm_conv_kernel > 8)
        return "a Gated DeltaNet state other than 128 wide, or a conv kernel outside 2-8, is "
               "not on the " CU_API " path yet";
    if (mc->ssm_time_step_rank % mc->ssm_group_count ||
        mc->ssm_inner_size != mc->ssm_time_step_rank * mc->ssm_state_size)
        return "a Gated DeltaNet head layout the " CU_API " kernels do not take";
    if (cfg->dim % 256 || mc->ssm_inner_size % 256)
        return "Gated DeltaNet widths that are not multiples of 256";
    if (mc->attn_rope_dim % 2) return "an odd partial-rotary width";
    for (int l = 0; l < cfg->n_layers; l++) {
        if (q35_layer_is_full_attn(mc, l)) continue;
        for (int k = 0; k < 5; k++) {
            const int t = w->q35_ssm_type[k][l];
            /* llama.cpp's quantize keeps alpha and beta in F32: the F32 GEMV runs them. */
            if (t == WEIGHT_TYPE_F32 && (k == 2 || k == 3)) continue;
            if (map_type(t) < 0 || map_type(t) == CU_WT_TR)
                return "only F16, BF16, Q8_0, Q4_0/1, Q5_0/1 and Q2_K-Q6_K Gated DeltaNet "
                       "weights (and F32 alpha and beta) run on " CU_API " so far";
        }
    }
    return NULL;
}
const char *cu_model_supported(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc) {
    return cu_model_supported_split(cfg, w, mc, NULL);
}

/* Dense LFM2's short-conv layers as record_sconv takes them, or why not (the Vulkan module's
 * sconv_supported): the hybrid stack's layers in the loader's views, every layer marked a
 * short conv in sconv_layers one, taps cu_q35_conv holds in registers (2 to 8). */
static const char *sconv_unsupported(const Config *cfg, const TransformerWeights *w,
                                     const MoEConfig *mc) {
    const NemotronHWeights *nw = w->nemo;
    if (!nw || nw->ink || nw->n_layers != cfg->n_layers || cfg->n_layers > 64)
        return "an LFM2 model without its layer views is not one the " CU_API " path knows";
    if (nw->conv_len < 2 || nw->conv_len > 8)
        return "an LFM2 short convolution of other than 2 to 8 taps is not on the " CU_API " path";
    if (nw->head_dim != cfg->dim / cfg->n_heads || nw->n_kv_heads != cfg->n_kv_heads)
        return "an LFM2 attention shape the " CU_API " path does not know";
    for (int l = 0; l < cfg->n_layers; l++) {
        const NemoLayer *L = &nw->layers[l];
        if ((L->kind == NEMO_SHORTCONV) != moe_layer_is_sconv(mc, l) ||
            (L->kind != NEMO_SHORTCONV && L->kind != NEMO_ATTN) || !L->ffn.gate ||
            L->ffn.router)
            return "an LFM2 layer the " CU_API " path does not know";
        if (L->kind == NEMO_SHORTCONV &&
            (map_type(L->conv.in_type) < 0 || map_type(L->conv.in_type) == CU_WT_TR ||
             map_type(L->conv.out_type) < 0 || map_type(L->conv.out_type) == CU_WT_TR))
            return "an LFM2 short-conv projection type the " CU_API " module does not read";
    }
    return NULL;
}

const char *cu_model_supported_split(const Config *cfg, const TransformerWeights *w,
                                     const MoEConfig *mc, const unsigned char *host) {
    if (!cfg || !w) return "no model";
    if (!g_host || !g_host->dequant) return "the " CU_API " module was not given the host's helpers";
    if (w->q35_is_q2_0_model ||
        (mc && (mc->is_ssm || (mc->is_nemotron_h && !mc->sconv_layers) || mc->is_rwkv7)))
        return "only attention models, Qwen3.5/3.6's Gated DeltaNet and LFM2's short "
               "convolutions run on " CU_API " so far";
    if (mc && mc->sconv_layers) {
        const char *why = sconv_unsupported(cfg, w, mc);
        if (why) return why;
    }
    if (mc && mc->has_mla) {
        const char *why = mla_unsupported(cfg, w, mc);
        if (why) return why;
    }
    if (mc && mc->has_linear_attn) {
        const char *why = q35_unsupported(cfg, w, mc);
        if (why) return why;
    }
    /* Routed experts run on the device (record_moe) or, the MoE split, on
     * the host. */
    if (mc && mc->is_moe) {
        const char *why = moe_unsupported(cfg, w, mc, host);
        if (why) return why;
    }
    if (host && !(mc && mc->is_moe)) return "the host runs only routed-expert FFNs";
#if defined(DAVROS_HIP)
    /* Not run on an AMD GPU yet (none in reach), as tensor parallel. */
    if (host) return "the MoE split (--cpu-moe) is not tested on HIP yet";
#endif
    if (w->layers_are_ternary || w->wcls_is_ternary) return "ternary weights run on the CPU only";
    if (cfg->is_encoder) return "encoder models run through enc_create (cuda/cu_encoder.h), not as parts";
    int hd = head_width(cfg, mc);
    if (hd != cfg->dim / cfg->n_heads &&
        !(mc && (mc->has_qk_norm || mc->has_linear_attn || mc->has_mla)))
        return "head width differs from dim/heads";
    /* rope_kernel rotates rope_dim dims (Phi-3) as pairs of the same layout. */
    if (cfg->rope_dim % 2) return "an odd partial-rotary width";
    /* Gemma 3's sliding layers' own base runs (freq_swa, rope_swa) over the whole head. */
    if (w->rope_freq_swa && cfg->rope_dim > 0 && cfg->rope_dim < hd)
        return "sliding layers' own RoPE base with a partial rotary width is not on the " CU_API
               " path yet";
    /* Gemma's embedding and query scales, its final soft-cap (Gemma 4) and its attention
     * soft-cap (Gemma 2, CuAttnOpt.softcap) run; Qwen4's sparse attention takes no soft-cap. */
    if (cfg->attn_softcap != 0.0f && (cfg->attn_softcap < 0.0f || w->q4))
        return "an attention soft-cap beside Qwen4's sparse attention is not on the " CU_API
               " path";
    /* act_type 2 is Gemma's GeGLU in a dense FFN and in Gemma 4's experts; act_type 3
     * (GPT-OSS's clamped SwiGLU) is the routed experts' alone: a model with it has no dense
     * FFN for the dense kernels to gate. */
    if (cfg->act_type != 0 && cfg->act_type != 1 &&
        !(cfg->act_type == 2 && (!(mc && mc->is_moe) || g4_moe(w))) &&
        !(cfg->act_type == 3 && mc && mc->is_moe && mc->first_k_dense_replace == 0 &&
          mc->moe_layer_step <= 1))
        return "only SiLU, ReLU^2 and GeGLU gates (and GPT-OSS's experts' clamped SwiGLU) run on "
               CU_API;
    /* SmolLM3's NoPE layers (nope_step, every fourth) leave Q and K unrotated; Llama 4's own
     * NoPE layers also scale Q by a temperature, and its chunked attention and QK L2 norm
     * are not here. */
    if (cfg->attn_temp_floor > 0 || cfg->attn_chunk > 0 || cfg->qk_l2_norm)
        return "Llama 4's chunked and NoPE attention is not on the " CU_API " path yet";
    if (cfg->layer_norm || cfg->parallel_ffn)
        return "LayerNorm and the parallel attention + FFN block (Phi-2) are not on the " CU_API
               " path yet";
    if (w->final_norm_b || w->wcls_b)
        return "final-norm and classifier biases (Phi-2) are not on the " CU_API " path yet";
    /* Granite's residual scale runs on the attention's and the dense FFN's outputs; routed
     * experts (Granite-MoE) add theirs to the residual in cu_moe_combine, unscaled. */
    if (cfg->residual_scale != 0.0f && mc && mc->is_moe)
        return "Granite-MoE's residual scale is not on the " CU_API " path yet";
    if (cfg->qk_norm_full)
        return "a QK-norm over all heads (OLMo 2) is not on the " CU_API " path yet";
    /* Gemma 4's pieces run: the V norm (beside the per-head QK-norm), per-layer head widths
     * and KV head counts, V from K, layer_output_scale, the experts beside the dense FFN,
     * shared-KV layers, per-layer FFN widths and per-layer embeddings. */
    if (cfg->v_norm && !qk_norm_w(w, mc, 0, 0))
        return "a V norm without the per-head QK-norm";
    /* V from K's projection (Gemma 4's global layers: record_attn copies K into V) is the
     * wide-head attention's, qwen3moe_attention.c's; MLA's V is the latent (record_mla). */
    for (int l = 0; l < cfg->n_layers; l++)
        if (!w->wv[l] && !(mc && (mc->has_qk_norm || mc->has_mla)) &&
            !(mc && mc->has_linear_attn && !q35_layer_is_full_attn(mc, l)) &&
            !moe_layer_is_sconv(mc, l))
            return "a layer without attn_v outside the wide-head attention";
    if (cfg->ple_dim > 0 && (!w->g4 || !w->g4->tok || !g_host->dequant ||
                             gguf_row_bytes((GGUFType)w->g4->tok_type,
                                            (size_t)cfg->n_layers * cfg->ple_dim) == 0))
        return "per-layer embeddings in a table the host cannot decode";
    if (cfg->ple_dim % 32) return "a per-layer embedding width that is not a multiple of 32";
    for (int l = 0; cfg->ple_dim > 0 && l < cfg->n_layers; l++)
        for (int k = 0; k < 2; k++) {
            const int t = k ? w->g4->proj_type[l] : w->g4->gate_type[l];
            if (t != WEIGHT_TYPE_F32 && (map_type(t) < 0 || map_type(t) == CU_WT_TR))
                return "a per-layer embedding tail weight of a type the " CU_API " module does not "
                       "take";
        }
    const int mpt = cfg->ple_dim > 0 ? w->g4->model_proj_type[0] : WEIGHT_TYPE_F32;
    if (mpt != WEIGHT_TYPE_F32 && (map_type(mpt) < 0 || map_type(mpt) == CU_WT_TR))
        return "a per-layer embedding projection of a type the " CU_API " module does not take";
    if (g4_moe(w) && !(mc && mc->is_moe))
        return "Gemma 4's routed-expert tables without routed experts";
    if (w->g3n || cfg->altup_n > 0)
        return "AltUp streams and LAuReL (Gemma 3n) are not on the " CU_API " path yet";
    if (w->q4) {
        const char *why = q4_unsupported(cfg, w, mc);
        if (why) return why;
    }
    if (w->ffn_sparsity)
        return "the FFN's activation sparsity (Gemma 3n) is not on the " CU_API " path yet";
    if (w->ffn_dim)
        for (int l = 0; l < cfg->n_layers; l++)
            if (w->ffn_dim[l] % 32) return "a layer's FFN width is not a multiple of 32";
    /* MLA's attention is its own kernel (cu_attn_mla, mla_unsupported). */
    for (int l = 0; !(mc && mc->has_mla) && l < cfg->n_layers; l++) {
        const int lnk = config_layer_kv_heads(cfg, l);
        if (lnk <= 0 || cfg->n_heads % lnk) return "heads not a multiple of KV heads";
        if (!cu_attn_ok(layer_hd(cfg, mc, l), cfg->n_heads / lnk))
            return CU_API " attention takes head widths 64, 128, 256 and 512 with at most 8 "
                          "query heads per KV head";
    }
    if (cfg->dim % 32 || cfg->hidden_dim % 32) return "model width not a multiple of 32";
    for (int l = 0; l < cfg->n_layers; l++) {
        /* An MLA layer has no wq .. wo of the generic attention (mla_unsupported checks its
         * own), as a Gated DeltaNet layer has none. */
        const int lin = (mc && mc->has_linear_attn && !q35_layer_is_full_attn(mc, l)) ||
                        (mc && mc->has_mla) || moe_layer_is_sconv(mc, l);
        /* A device MoE layer's dense projections: Gemma 4's branch beside the experts. */
        const int host_l = host && host[l], moe_l = host_l || device_moe(mc, host, l);
        const int no_ffn = host_l || (moe_l && !g4_moe(w));
        const char *why = layer_unsupported(w, l, no_ffn, lin, moe_l);
        if (why) return why;
    }
    /* A table kept in the file (GPT-OSS's Q8_0 token_embd) decodes a row at
     * a time through the host's dequant (embed_row); upload_cls then needs
     * a head of its own or a BF16 one. */
    if (w->embd_raw && gguf_row_bytes((GGUFType)w->embd_raw_type, (size_t)cfg->dim) == 0)
        return "a quantized embedding table of a type the host cannot decode";
    if (!w->embd_f32 && !w->token_embedding_table && !w->embd_raw) return "no embedding table";
    if (!w->embd_f32 && !w->token_embedding_table && !w->wcls &&
        cls_type(w) == WEIGHT_TYPE_F16)
        return "no classifier the " CU_API " module can upload";
    return NULL;
}

static float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, mant = h & 0x3ffu, u;
    if (e == 0x1f) u = sign | 0x7f800000u | (mant << 13);
    else if (e != 0) u = sign | ((e + 112) << 23) | (mant << 13);
    else if (mant == 0) u = sign;
    else {
        e = 113;
        while (!(mant & 0x400u)) { mant <<= 1; e--; }
        u = sign | (e << 23) | ((mant & 0x3ffu) << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static size_t arena_round(size_t bytes) {
    return (bytes + CU_ARENA_ALIGN - 1) & ~(size_t)(CU_ARENA_ALIGN - 1);
}

/* The next piece of m's arena, bytes long (rounded to CU_ARENA_ALIGN);
 * NULL when the arena has no room (part_layout, which sized it, missed a
 * piece). */
static void *dev_take(CuModel *m, size_t bytes) {
    const size_t b = arena_round(bytes);
    if (!m->arena) return NULL;
    if (b > m->arena_cap - m->arena_used) {
        fprintf(stderr, CU_TAG " the part's byte count missed a piece (%zu more bytes, %zu of %zu "
                "used): a bug\n",
                b, m->arena_used, m->arena_cap);
        return NULL;
    }
    void *p = m->arena + m->arena_used;
    m->arena_used += b;
    return p;
}

/* The device memory an allocation of bytes takes: whole CU_ALLOC_GRAIN
 * granules (for 1 MiB or less an upper bound: such allocations share
 * pages). */
static size_t alloc_cost(size_t bytes) {
    return bytes == 0 ? 0 : (bytes + CU_ALLOC_GRAIN - 1) / CU_ALLOC_GRAIN * CU_ALLOC_GRAIN;
}

static void *dev_upload(CuModel *m, const void *src, size_t bytes) {
    void *p = dev_take(m, bytes);
    return p && cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess ? p : NULL;
}

/* An allocation of its own (the KV and wtmp, which the arena leaves out),
 * counted at its alloc_cost. */
static void *dev_alloc(CuModel *m, size_t bytes) {
    void *p = NULL;
    if (bytes == 0) bytes = 16;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return NULL;
    m->device_bytes += alloc_cost(bytes);
    m->small_allocs += bytes < CU_ALLOC_GRAIN;
    return p;
}

/* A trellis matrix (the loader's TrMatrix) into o: one allocation, each
 * part 16-byte aligned. rot: the id of an earlier matrix of the layer
 * (prev[0..n_prev)) with the same width and signs, else a new one. 0 or -1. */
/* The device layout of trellis matrix tm into t: its factorization and
 * each part's byte offset. Returns the allocation's bytes, 0 when n has no
 * factorization. */
static size_t tr_layout(CuTr *t, const TrMatrix *tm) {
    t->n_groups = tm->n_groups;
    t->norm = (float)(1.0 / sqrt((double)tm->n));
    if (tr_rht_factor(tm->n, &t->a, &t->p) != 0) return 0;
    const size_t sw = (size_t)(tm->n + 31) / 32;
    size_t at = 0;
#define TR_PART(field, bytes) do { t->field = at; at += ((bytes) + 15) & ~(size_t)15; } while (0)
    TR_PART(signs, sw * 4);
    if (t->p > 2) TR_PART(bt, (size_t)t->p * t->p * 4);
    for (int g = 0; g < tm->n_groups; g++) {
        const TrGroup *gr = &tm->g[g];
        t->g[g].k = gr->k;
        t->g[g].rows = gr->rows;
        t->g[g].has_map = gr->row_map != NULL;
        TR_PART(g[g].codes, (size_t)gr->rows * tr_row_words(tm->n, gr->k) * 4);
        TR_PART(g[g].scales, (size_t)gr->rows * 4);
        if (gr->row_map) TR_PART(g[g].map, (size_t)gr->rows * 4);
        TR_PART(g[g].table, (size_t)TR_STATES * 4);
    }
#undef TR_PART
    return at;
}

static int upload_tr(CuModel *m, CuW *o, const TrMatrix *tm, CuW *const *prev, int n_prev) {
    CuTr *t = (CuTr *)calloc(1, sizeof(*t));
    if (!t) return -1;
    o->tr = t;
    const size_t at = tr_layout(t, tm), sw = (size_t)(tm->n + 31) / 32;
    if (at == 0) return -1;
    t->rot = ++m->tr_rot_next;
    for (int i = 0; i < n_prev; i++)
        if (prev[i]->tr && prev[i]->n == tm->n &&
            memcmp(prev[i]->tr->host_signs, tm->sign_bits, sw * 4) == 0)
            t->rot = prev[i]->tr->rot;
    t->host_signs = tm->sign_bits;
    unsigned char *h = (unsigned char *)calloc(1, at);
    if (!h) return -1;
    memcpy(h + t->signs, tm->sign_bits, sw * 4);
    int ok = t->p <= 2 || tr_paley_t((float *)(void *)(h + t->bt), t->p - 1) == 0;
    for (int g = 0; g < tm->n_groups; g++) {
        const TrGroup *gr = &tm->g[g];
        memcpy(h + t->g[g].codes, gr->codes, (size_t)gr->rows * tr_row_words(tm->n, gr->k) * 4);
        memcpy(h + t->g[g].scales, gr->scales, (size_t)gr->rows * 4);
        if (gr->row_map) memcpy(h + t->g[g].map, gr->row_map, (size_t)gr->rows * 4);
        memcpy(h + t->g[g].table, gr->table, (size_t)TR_STATES * 4);
    }
    o->q = ok ? dev_upload(m, h, at) : NULL;
    free(h);
    if (o->q && o->n > m->tr_wide) m->tr_wide = o->n;
    return o->q ? 0 : -1;
}

/* A weight of loader type t, d rows of n, in its device form (the header's
 * layouts). Returns 0 or -1. prev: the layer's projections before this one
 * (trellis matrices share rotations with them). */
static int upload_weight_tr(CuModel *m, CuW *o, const void *src, int t, int n, int d, CuW *const *prev,
                            int n_prev);
static int upload_weight(CuModel *m, CuW *o, const void *src, int t, int n, int d) {
    return upload_weight_tr(m, o, src, t, n, d, NULL, 0);
}

/* The device bytes of a plain weight in the layout of type wt (cu_kernels.h). */
static size_t plain_bytes(int wt, int n, int d) {
    size_t e = (size_t)n * (size_t)d;
    switch (wt) {
    case CU_WT_F16: return e * 2;
    case CU_WT_Q8_0: return e + (size_t)d * ((size_t)n / 32) * 2;
    case CU_WT_Q4_0: return e / 2 + (size_t)d * ((size_t)n / 32) * 2;
    case CU_WT_Q5_0: return e / 2 + (size_t)d * ((size_t)n / 32) * 6;
    case CU_WT_Q5_1: return e / 2 + (size_t)d * ((size_t)n / 32) * 8;
    case CU_WT_Q4K: return e / 256 * 144;
    case CU_WT_Q5K: return e / 256 * 176;
    case CU_WT_MXFP4: return e / 2 + e / 32;
    default: return e / 256 * 212;   /* CU_WT_Q6K */
    }
}

/* ── Tensor-parallel slices (2026-11-30) ─────────────────────────────── */

/* Bytes of one GGUF row of n elements of loader type t (not trellis, not
 * Q4K_X8, whose rows interleave in eights): what a row slice copies. */
static size_t tp_row_bytes(int t, int n) {
    size_t e = (size_t)n;
    switch (t) {
    case WEIGHT_TYPE_F16: case WEIGHT_TYPE_BF16: return e * 2;
    case WEIGHT_TYPE_Q8_0: return e / 32 * 34;
    case WEIGHT_TYPE_Q4_0: return e / 32 * 18;
    case WEIGHT_TYPE_Q4_1: return e / 32 * 20;
    case WEIGHT_TYPE_Q5_0: return e / 32 * 22;
    case WEIGHT_TYPE_Q5_1: return e / 32 * 24;
    case WEIGHT_TYPE_Q4K: return e / 256 * 144;
    case WEIGHT_TYPE_Q5K: return e / 256 * 176;
    case WEIGHT_TYPE_Q6K: return e / 256 * 210;
    case WEIGHT_TYPE_Q3K: return e / 256 * 110;
    case WEIGHT_TYPE_Q2K: return e / 256 * 84;
    case WEIGHT_TYPE_IQ4XS: return e / 256 * 136;
    case WEIGHT_TYPE_IQ4NL: return e / 32 * 18;
    case WEIGHT_TYPE_IQ2XS: return e / 256 * 74;
    case WEIGHT_TYPE_IQ2S: return e / 256 * 82;
    case WEIGHT_TYPE_IQ3XXS: return e / 256 * 98;
    case WEIGHT_TYPE_IQ3S: return e / 256 * 110;
    case WEIGHT_TYPE_IQ1M: return e / 256 * 56;
    case WEIGHT_TYPE_IQ2XXS: return e / 256 * 66;
    case WEIGHT_TYPE_IQ1S: return e / 256 * 50;
    default: return 0;
    }
}

/* The elements a block of loader type t holds: 1 for F16 and BF16 (any
 * column), 32 or 256 for a quantized type, 0 for a type a slice does not
 * take. */
static int tp_block(int t) {
    switch (t) {
    case WEIGHT_TYPE_F16: case WEIGHT_TYPE_BF16: return 1;
    case WEIGHT_TYPE_Q8_0: case WEIGHT_TYPE_Q4_0: case WEIGHT_TYPE_Q4_1: case WEIGHT_TYPE_Q5_0:
    case WEIGHT_TYPE_Q5_1: case WEIGHT_TYPE_IQ4NL: return 32;
    case WEIGHT_TYPE_Q4K: case WEIGHT_TYPE_Q5K: case WEIGHT_TYPE_Q6K: case WEIGHT_TYPE_Q3K:
    case WEIGHT_TYPE_Q2K: case WEIGHT_TYPE_IQ4XS: case WEIGHT_TYPE_IQ2XS: case WEIGHT_TYPE_IQ2S:
    case WEIGHT_TYPE_IQ3XXS: case WEIGHT_TYPE_IQ3S: case WEIGHT_TYPE_IQ1M:
    case WEIGHT_TYPE_IQ2XXS: case WEIGHT_TYPE_IQ1S: return 256;
    default: return 0;
    }
}

static int tp_gguf_type(int t) {
    switch (t) {
    case WEIGHT_TYPE_Q4K: return GGUF_TYPE_Q4_K;
    case WEIGHT_TYPE_Q5K: return GGUF_TYPE_Q5_K;
    case WEIGHT_TYPE_Q6K: return GGUF_TYPE_Q6_K;
    case WEIGHT_TYPE_Q3K: return GGUF_TYPE_Q3_K;
    case WEIGHT_TYPE_Q2K: return GGUF_TYPE_Q2_K;
    case WEIGHT_TYPE_IQ4XS: return GGUF_TYPE_IQ4_XS;
    case WEIGHT_TYPE_IQ4NL: return GGUF_TYPE_IQ4_NL;
    case WEIGHT_TYPE_IQ2XS: return GGUF_TYPE_IQ2_XS;
    case WEIGHT_TYPE_IQ2S: return GGUF_TYPE_IQ2_S;
    case WEIGHT_TYPE_IQ3XXS: return GGUF_TYPE_IQ3_XXS;
    case WEIGHT_TYPE_IQ3S: return GGUF_TYPE_IQ3_S;
    case WEIGHT_TYPE_IQ1M: return GGUF_TYPE_IQ1_M;
    case WEIGHT_TYPE_IQ2XXS: return GGUF_TYPE_IQ2_XXS;
    case WEIGHT_TYPE_IQ1S: return GGUF_TYPE_IQ1_S;
    default: return -1;
    }
}

/* The loader type of a rank's slice of a weight of loader type t: rows
 * [j0, j0 + dj) whole (cols 0), or columns [c0, c0 + cn) of every row
 * (cols 1). The slice keeps t (Q4_K for a Q4K_X8 source) for rows and for
 * columns on t's blocks. K-quant columns off the 256 blocks are
 * requantized: to Q8_0 where the upload converts t to Q8_0 anyway (Q5_K,
 * Q3_K, Q2_K: the same 32-blocks, so one GPU's bits), else (Q4_K, Q6_K,
 * which run as stored) to F16, which keeps their values to F16 rounding.
 * A Q8_0 requantization of Q4_K and Q6_K moved SmolLM2-1.7B Q4_K_M's
 * logits 2.3e-2 (relative L2) from one GPU's at 3 ranks, over the tests'
 * 1e-2. -1 when the type cannot be sliced so (trellis). */
static int tp_slice_type(int t, int cols, int c0, int cn) {
    if (t == WEIGHT_TYPE_Q4K_X8) t = WEIGHT_TYPE_Q4K;
    if (t == WEIGHT_TYPE_Q8_0_R16) t = WEIGHT_TYPE_Q8_0;
    const int blk = tp_block(t);
    if (blk == 0) return -1;
    if (!cols || (c0 % blk == 0 && cn % blk == 0)) return t;
    if (blk != 256 || c0 % 32 || cn % 32) return -1;
    return dv_q8_0_source_type(t) >= 0 ? WEIGHT_TYPE_Q8_0 : WEIGHT_TYPE_F16;
}

/* A rank's slice of weight src (loader type t, d rows of n) in GGUF form
 * on the host, of loader type *t_out (tp_slice_type). NULL (free() it
 * otherwise) when the type cannot be sliced so or out of memory. */
static void *tp_slice(const void *src, int t, int n, int d, int cols, int j0, int dj, int c0,
                      int cn, int *t_out) {
    unsigned char *unx8 = NULL;
    const int ts = tp_slice_type(t, cols, c0, cn);
    *t_out = ts;
    if (ts < 0) return NULL;
    if (t == WEIGHT_TYPE_Q4K_X8) {   /* back to GGUF Q4_K rows first */
        unx8 = (unsigned char *)malloc((size_t)d * tp_row_bytes(WEIGHT_TYPE_Q4K, n));
        if (!unx8) return NULL;
        dv_q4k_unpack_x8(unx8, (const unsigned char *)src, n, d);
        src = unx8;
        t = WEIGHT_TYPE_Q4K;
    } else if (t == WEIGHT_TYPE_Q8_0_R16) {   /* back to GGUF Q8_0 rows first */
        unx8 = (unsigned char *)malloc((size_t)d * tp_row_bytes(WEIGHT_TYPE_Q8_0, n));
        if (!unx8) return NULL;
        dv_q8_0_unpack_r16(unx8, (const unsigned char *)src, n, d);
        src = unx8;
        t = WEIGHT_TYPE_Q8_0;
    }
    const size_t rb = tp_row_bytes(t, n), sb = tp_row_bytes(ts, cols ? cn : n);
    unsigned char *out = NULL;
    if (!cols) {
        out = (unsigned char *)malloc((size_t)dj * rb);
        if (out) memcpy(out, (const unsigned char *)src + (size_t)j0 * rb, (size_t)dj * rb);
    } else if (ts == t) {
        const size_t off = tp_row_bytes(t, c0);
        out = (unsigned char *)malloc((size_t)d * sb);
        for (int j = 0; out && j < d; j++)
            memcpy(out + (size_t)j * sb, (const unsigned char *)src + (size_t)j * rb + off, sb);
    } else {
        /* Each row dequantized, the slice's columns requantized. */
        float *row = (float *)malloc((size_t)n * sizeof(float));
        out = row ? (unsigned char *)malloc((size_t)d * sb) : NULL;
        for (int j = 0; out && j < d; j++) {
            if (g_host->dequant(row, (const unsigned char *)src + (size_t)j * rb, tp_gguf_type(t),
                                (size_t)n) != 0) {
                free(out);
                out = NULL;
                break;
            }
            unsigned char *o = out + (size_t)j * sb;
            if (ts == WEIGHT_TYPE_Q8_0) {
                for (int b = 0; b < cn / 32; b++)
                    dv_q8_0_block(o + (size_t)b * 34, row + c0 + b * 32);
            } else {
                for (int k = 0; k < cn; k++) {
                    uint16_t h = dv_float_to_half(row[c0 + k]);
                    memcpy(o + (size_t)k * 2, &h, 2);
                }
            }
        }
        free(row);
    }
    free(unx8);
    return out;
}

/* The device bytes tp_slice's result takes once uploaded (upload_plain's
 * layout of its type); 0 when it cannot be sliced. */
static size_t tp_slice_bytes(int t, int n, int d, int cols, int dj, int c0, int cn) {
    const int ts = tp_slice_type(t, cols, c0, cn);
    if (ts < 0) return 0;
    return cols ? plain_bytes(map_type(ts), cn, d) : plain_bytes(map_type(ts), n, dj);
}

/* A weight of loader type t (not trellis), d rows of n, in the device
 * layout of shader type wt, on the host: *h a buffer to free (NULL when
 * src is that layout already); returns what to copy, NULL on failure.
 * into (NULL: none) takes the layout instead, plain_bytes(wt, n, d) of
 * it, and is returned (*h NULL). */
/* BF16 weights past F16's range that plain_host saturated since model_create began (the
 * part's load line prints the count). Not per thread: two parts created at once on two
 * devices would share it, and only the message would be off. */
static size_t s_bf16_sat;

static const void *plain_host(const void *src, int t, int wt, int n, int d, unsigned char **hp,
                              unsigned char *into) {
    size_t e = (size_t)n * (size_t)d;
    unsigned char *h = NULL;
    size_t bytes = plain_bytes(wt, n, d);
    *hp = NULL;
    if (wt == CU_WT_F16) {
        if (t == WEIGHT_TYPE_BF16) {
            h = into ? into : (unsigned char *)malloc(bytes);
            if (!h) return NULL;
            const size_t sat = dv_bf16_to_f16((uint16_t *)(void *)h, (const uint16_t *)src, e);
            if (!into) s_bf16_sat += sat;   /* an upload's: st_fill_task's run on threads */
        }
    } else if (wt == CU_WT_Q4_0 || wt == CU_WT_Q5_0 || wt == CU_WT_Q5_1) {
        /* GGUF blocks [scale f16, (Q5_1: min f16,) (Q5_0, Q5_1: qh u32,) 16
         * nibble bytes] split into nibbles, (Q5_x: qh,) then scales (Q5_1:
         * scale and min). */
        const size_t nb = (size_t)n / 32, sb = wt == CU_WT_Q5_1 ? 4 : 2;
        const size_t bb = wt == CU_WT_Q4_0 ? 18 : wt == CU_WT_Q5_0 ? 22 : 24;
        h = into ? into : (unsigned char *)malloc(bytes);
        if (!h) return NULL;
        unsigned char *qh = h + e / 2, *sc = wt == CU_WT_Q4_0 ? qh : qh + (size_t)d * nb * 4;
        for (size_t i = 0; i < (size_t)d * nb; i++) {
            const unsigned char *blk = (const unsigned char *)src + i * bb;
            memcpy(sc + i * sb, blk, sb);
            if (wt != CU_WT_Q4_0) memcpy(qh + i * 4, blk + sb, 4);
            memcpy(h + i * 16, blk + bb - 16, 16);
        }
    } else if (wt == CU_WT_Q8_0) {
        size_t nb = (size_t)n / 32;
        unsigned char *conv = NULL;
        const int st = dv_q8_0_source_type(t);
        if (st >= 0) {   /* another 32-element or K-quant type: Q8_0 blocks first */
            conv = (unsigned char *)malloc((size_t)d * nb * 34);
            if (!conv || dv_to_q8_0(conv, src, st, n, d, g_host->dequant) != 0) { free(conv); return NULL; }
        } else if (t == WEIGHT_TYPE_Q8_0_R16) {   /* back to GGUF rows */
            conv = (unsigned char *)malloc((size_t)d * nb * 34);
            if (!conv) return NULL;
            dv_q8_0_unpack_r16(conv, (const unsigned char *)src, n, d);
        }
        h = into ? into : (unsigned char *)malloc(bytes);
        if (!h) { free(conv); return NULL; }
        const unsigned char *s = conv ? conv : (const unsigned char *)src;
        for (size_t j = 0; j < (size_t)d; j++)
            for (size_t b = 0; b < nb; b++) {
                const unsigned char *blk = s + (j * nb + b) * 34;
                memcpy(h + e + (j * nb + b) * 2, blk, 2);
                memcpy(h + j * (size_t)n + b * 32, blk + 2, 32);
            }
        free(conv);
    } else if (wt == CU_WT_Q4K) {
        if (t == WEIGHT_TYPE_Q4K_X8) {
            h = into ? into : (unsigned char *)malloc(bytes);
            if (!h) return NULL;
            dv_q4k_unpack_x8(h, (const unsigned char *)src, n, d);
        }
    } else if (wt == CU_WT_MXFP4) {
        /* GGUF's 17-byte blocks [E8M0 e, 16 code bytes] split into codes,
         * then exponents (16-byte aligned code loads). */
        const size_t nb = e / 32;
        h = into ? into : (unsigned char *)malloc(bytes);
        if (!h) return NULL;
        for (size_t i = 0; i < nb; i++) {
            const unsigned char *blk = (const unsigned char *)src + i * 17;
            memcpy(h + i * 16, blk + 1, 16);
            h[nb * 16 + i] = blk[0];
        }
    } else if (wt == CU_WT_Q6K) {
        size_t nb = e / 256;
        h = into ? into : (unsigned char *)malloc(bytes);
        if (!h) return NULL;
        for (size_t i = 0; i < nb; i++) {
            const unsigned char *b = (const unsigned char *)src + i * 210;
            memcpy(h + i * 192, b, 192);
            unsigned char *tl = h + nb * 192 + i * 20;
            memcpy(tl, b + 192, 16);
            uint16_t f16;
            memcpy(&f16, b + 208, 2);
            float f = half_to_float(f16);
            memcpy(tl + 16, &f, 4);
        }
    }
    if (into) {   /* the caller's buffer: src itself when already in the layout */
        if (!h) dv_nt_copy(into, src, bytes);   /* the staging fill: st_fill_task fences */
        return into;
    }
    *hp = h;
    return h ? (const void *)h : src;
}

/* plain_host's weight on the device: a piece of m's arena, or (m NULL) an
 * allocation of its own whose bytes are added to *total. NULL on failure. */
static void *upload_plain(CuModel *m, const void *src, int t, int wt, int n, int d, size_t *total) {
    size_t bytes = plain_bytes(wt, n, d);
    unsigned char *h;
    const void *from = plain_host(src, t, wt, n, d, &h, NULL);
    if (!from) return NULL;
    void *p = NULL;
    if (m) {
        p = dev_upload(m, from, bytes);
    } else if (cudaMalloc(&p, bytes) == cudaSuccess &&
               cudaMemcpy(p, from, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(p);
        p = NULL;
    }
    free(h);
    if (p && !m) *total += bytes;
    return p;
}

/* The loader type of a GGUF expert type (expert_type's). */
static int expert_loader_type(int gguf) {
    switch (gguf) {
    case GGUF_TYPE_F16: return WEIGHT_TYPE_F16;
    case GGUF_TYPE_Q8_0: return WEIGHT_TYPE_Q8_0;
    case GGUF_TYPE_Q4_K: return WEIGHT_TYPE_Q4K;
    case GGUF_TYPE_Q5_K: return WEIGHT_TYPE_Q5K;
    case GGUF_TYPE_Q5_0: return WEIGHT_TYPE_Q5_0;
    case GGUF_TYPE_Q5_1: return WEIGHT_TYPE_Q5_1;
    default: return WEIGHT_TYPE_Q6K;
    }
}

/* ne experts of d rows of n (the loader's per-expert pointers ex, GGUF type
 * gt) as one piece of m's arena, expert e at e x *stride, each in the
 * GEMV's device layout. NULL on failure. */
/* ne matrices of d rows of n (ex[e], loader type t) in the GEMV's device layout of type wt
 * as one piece of m's arena, matrix e at e x *stride. NULL on failure. */
static void *upload_stack(CuModel *m, tn_i8 *const *ex, int wt, int t, int ne, int n, int d,
                          size_t *stride) {
    const size_t one = plain_bytes(wt, n, d);
    *stride = one;
    unsigned char *dst = (unsigned char *)dev_take(m, one * (size_t)ne);
    if (!dst) return NULL;
    for (int e = 0; e < ne; e++) {
        unsigned char *h;
        const void *from = plain_host(ex[e], t, wt, n, d, &h, NULL);
        int ok = from && cudaMemcpy(dst + (size_t)e * one, from, one, cudaMemcpyHostToDevice) ==
                             cudaSuccess;
        free(h);
        if (!ok) return NULL;
    }
    return dst;
}

static void *upload_experts(CuModel *m, tn_i8 *const *ex, int gt, int ne, int n, int d,
                            size_t *stride) {
    return upload_stack(m, ex, expert_type(gt), expert_loader_type(gt), ne, n, d, stride);
}

static int upload_weight_tr(CuModel *m, CuW *o, const void *src, int t, int n, int d, CuW *const *prev,
                            int n_prev) {
    o->wt = map_type(t);
    o->n = n;
    o->d = d;
    if (o->wt == CU_WT_TR) return upload_tr(m, o, (const TrMatrix *)src, prev, n_prev);
    o->q = upload_plain(m, src, t, o->wt, n, d, NULL);
    if (o->wt == CU_WT_F16) o->h = o->q;
    return o->q ? 0 : -1;
}

void *cu_weight_upload_f16(const void *src, int weight_type, int n, int d, size_t *total) {
    const int wt = map_type(weight_type);
    if (wt < 0 || wt == CU_WT_TR) return NULL;
    size_t qbytes = 0;
    void *q = upload_plain(NULL, src, weight_type, wt, n, d, &qbytes);
    if (!q || wt == CU_WT_F16) {
        if (q) *total += qbytes;
        return q;
    }
    void *h = NULL;
    const size_t bytes = (size_t)n * (size_t)d * 2;
    int ok = cudaMalloc(&h, bytes) == cudaSuccess && cu_dequant_f16(NULL, q, wt, n, d, 0, d, h) == 0 &&
             cudaDeviceSynchronize() == cudaSuccess;
    cudaFree(q);
    if (!ok) {
        cudaFree(h);
        return NULL;
    }
    *total += bytes;
    return h;
}

void *cu_dev_stream(const CuDev *d) { return d ? (void *)d->stream : NULL; }
void *cu_dev_blas(const CuDev *d) { return d ? (void *)d->blas : NULL; }
int cu_dev_index(const CuDev *d) { return d ? d->index : -1; }
int cu_dev_kq_rows(const CuDev *d) { return d ? d->kq_max : 0; }

void cu_dev_add_busy(CuDev *d, unsigned long long ns) {
    atomic_fetch_add(&d->busy_ns, ns);
    atomic_fetch_add(&d->steps, 1);
}

/* The classifier: the loader's raw Q8_0 / K-quant head as stored, else
 * F16 from the BF16 or F32 table. */
/* The classifier's loader type as upload_cls stores it: the raw form
 * (Q8_0, Q6_K, Q4_K), else F16 from the BF16 or F32 copy. */
static int cls_type(const TransformerWeights *w) {
    if (w->wcls_raw && w->wcls_raw_type == GGUF_TYPE_Q8_0) return WEIGHT_TYPE_Q8_0;
    if (w->wcls_raw && w->wcls_raw_type == GGUF_TYPE_Q6_K) return WEIGHT_TYPE_Q6K;
    if (w->wcls_raw && w->wcls_raw_type == GGUF_TYPE_Q4_K) return WEIGHT_TYPE_Q4K;
    return WEIGHT_TYPE_F16;
}

/* Rank r of n's rows of the classifier (row slices: a vocabulary entry is
 * one row, whole, so any type slices): vn rows from v0, in 64s with the
 * remainder on the last rank. n 1: the whole vocabulary. */
typedef struct { int v0, vn; } TpVocab;

static TpVocab tp_vocab(const TransformerWeights *w, int vocab, int r, int n) {
    (void)w;
    TpVocab v = { 0, vocab };
    if (n <= 1) return v;
    const int per = (vocab / n) / 64 * 64;
    v.v0 = per * r;
    v.vn = r == n - 1 ? vocab - v.v0 : per;
    return v;
}

/* The head's rows [cls_v0, cls_v0 + cls_vn) on the device. */
static int upload_cls(CuModel *m) {
    const TransformerWeights *w = m->w;
    const int t = cls_type(w);
    if (t != WEIGHT_TYPE_F16) {
        const size_t rb = tp_row_bytes(t, m->dim);
        const unsigned char *rows = (const unsigned char *)w->wcls_raw + (size_t)m->cls_v0 * rb;
        return upload_weight(m, &m->cls, rows, t, m->dim, m->cls_vn);
    }
    size_t e = (size_t)m->cls_vn * (size_t)m->dim, off = (size_t)m->cls_v0 * (size_t)m->dim;
    uint16_t *h = (uint16_t *)malloc(e * sizeof(uint16_t));
    if (!h) return -1;
    const uint16_t *bf = w->wcls ? w->wcls : w->token_embedding_table;
    if (bf) bf += off;
    const float *ef = w->embd_f32 ? w->embd_f32 + off : NULL;
    for (size_t i = 0; i < e; i++) {
        float f;
        if (bf) {
            uint32_t u = (uint32_t)bf[i] << 16;
            memcpy(&f, &u, 4);
        } else {
            f = ef[i];
        }
        h[i] = dv_float_to_half(f);
    }
    int rc = upload_weight(m, &m->cls, h, WEIGHT_TYPE_F16, m->dim, m->cls_vn);
    free(h);
    return rc;
}

/* Weight o as [d][n] F16 into dst: cu_dequant_f16, or for trellis
 * weights each row group at its rows (in the rotated basis). */
static int dequant_w(void *st, const CuW *o, void *dst) {
    if (o->wt != CU_WT_TR) return cu_dequant_f16(st, o->q, o->wt, o->n, o->d, 0, o->d, dst);
    const CuTr *t = o->tr;
    const char *b = (const char *)o->q;
    for (int g = 0; g < t->n_groups; g++)
        if (cu_tr_dequant_f16(st, (const uint32_t *)(const void *)(b + t->g[g].codes),
                              (const float *)(const void *)(b + t->g[g].scales),
                              t->g[g].has_map ? (const int *)(const void *)(b + t->g[g].map) : NULL,
                              (const float *)(const void *)(b + t->g[g].table), o->n, t->g[g].k, t->g[g].rows,
                              dst) != 0)
            return -1;
    return 0;
}

/* F16 copies of the quantized weights for cuBLAS. They double or triple
 * a quantized model's footprint, so they take at most half the device
 * memory free once the part's own buffers exist (each part, model or
 * process after this one finds at least the other half), less a 512 MiB
 * reserve, and at most DAVROS_CU_F16_COPIES_MB MiB when that is set (0:
 * none). Every layer's in order, then the classifier, while the budget
 * lasts. A weight without one is dequantized into wtmp before a GEMM;
 * wtmp is sized for the largest projection without a copy. */
static void make_f16_copies(CuModel *m, size_t keep) {
    const size_t reserve = 512u << 20;
    size_t fr = 0, tot = 0, budget = 0;
    if (cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr / 2 > reserve) budget = fr / 2 - reserve;
    /* keep: what the part still makes after its copies (a DFlash draft) stays free. */
    if (budget > 0 && fr > keep + reserve && fr - keep - reserve < budget)
        budget = fr - keep - reserve;
    else if (fr <= keep + reserve)
        budget = 0;
    const char *cap = getenv("DAVROS_CU_F16_COPIES_MB");
    if (cap && *cap && (size_t)atoll(cap) * (1u << 20) < budget) budget = (size_t)atoll(cap) * (1u << 20);
    size_t need_tmp = 0;
    int all = 1;
    for (int i = 0; i <= m->n_layers; i++) {
        CuW *ws[CU_PART_WS] = { NULL };
        const int k = part_ws(m, i, ws);
        for (int j = 0; j < k; j++) {
            CuW *o = ws[j];
            /* A copy already, or not on the device (the MoE split's host FFN). */
            if (o->h || (!o->q && !o->tr)) continue;
            /* A host layer's shared expert that only cu_hx_shared reads (no streamed
             * prompt step runs it on the GEMM): no copy. */
            if (i < m->n_layers && !m->st_ok && m->host && m->host->layers[m->l0 + i] &&
                (o == &m->L[i].ex.sh1 || o == &m->L[i].ex.sh3 || o == &m->L[i].ex.sh2))
                continue;
            size_t bytes = (size_t)o->n * (size_t)o->d * 2;
            m->copies_want += alloc_cost(bytes);   /* as copies_bytes, so have <= want */
            void *p = NULL;
            if (all && m->copies_bytes + alloc_cost(bytes) <= budget &&
                cudaMalloc(&p, bytes) == cudaSuccess) {
                if (dequant_w(NULL, o, p) == 0) {
                    o->h = p;
                    m->copies_bytes += alloc_cost(bytes);
                    continue;
                }
                cudaFree(p);
            }
            all = 0;   /* keep the layers in order: no copy for later weights */
            if (o != &m->cls && bytes > need_tmp) need_tmp = bytes;
        }
    }
    cudaDeviceSynchronize();
    m->device_bytes += m->copies_bytes;
    if (need_tmp > 0) {
        m->wtmp = dev_alloc(m, need_tmp);
        m->wtmp_bytes = m->wtmp ? need_tmp : 0;
    }
}

/* A projection's F16 copy and host-side trellis layout; its stored
 * weights are a piece of the arena. */
static void free_w(CuW *o) {
    if (o->h && o->h != o->q) cudaFree(o->h);
    free(o->tr);
}

static void hc_free(CuModel *m);
static void sx_free(CuModel *m);

void cu_model_free(CuModel *m) {
    if (!m) return;
    cudaSetDevice(m->dev->index);
    cudaStreamSynchronize(m->dev->stream);
    /* A part freed half made (FAIL) has m->L and Qwen4's arrays or not. */
    for (int i = 0; m->L && i < m->n_layers; i++) {
        CuW *ws[CU_LAYER_WS];
        layer_ws(&m->L[i], ws);
        for (int j = 0; j < CU_LAYER_WS; j++) free_w(ws[j]);
    }
    for (int j = 0; m->q4_mix_down && m->q4_mix_up && j <= 2 * m->n_layers; j++) {
        free_w(&m->q4_mix_down[j]);
        free_w(&m->q4_mix_up[j]);
    }
    free_w(&m->ple_key);
    free_w(&m->ple_val);
    free_w(&m->g4_mp);
    cu_model_free(m->draft);
    if (!m->cls_lent) free_w(&m->cls);
    free_w(&m->dfc);
    free(m->blk_h);
    cudaFreeHost(m->ctx_h);
    if (m->ctx_ev) cudaEventDestroy(m->ctx_ev);
    free(m->L);
    free(m->lt);
    void *ps[] = { m->arena, m->kc, m->vc, m->wtmp, m->kv_sc.k, m->kv_sc.v, m->st_dev,
                   m->qsa_raw, m->qsa_pool, m->tap_d, m->tbl_d, m->kc_swa, m->vc_swa,
                   m->kv_sc_swa.k, m->kv_sc_swa.v };
    free(m->tbl_rows_swa);
    cudaFreeHost(m->tap_h);
    for (size_t j = 0; j < sizeof(ps) / sizeof(*ps); j++) cudaFree(ps[j]);
    for (int b = 0; b < 2; b++) {
        cudaFreeHost(m->st_host[b]);
        if (m->st_ev[b]) cudaEventDestroy(m->st_ev[b]);
    }
    cudaFreeHost(m->st_pick_h);
    if (m->st_pev) cudaEventDestroy(m->st_pev);
    free(m->st_used);
    free(m->st_lay);
    sx_free(m);
    hc_free(m);
    free(m->q4_mix_down);
    free(m->q4_mix_up);
    free(m->q4_norm);
    free(m->q4_tok);
    free(m->rb_tok);
    free(m->rb_p0);
    cudaFreeHost(m->rb_list_h);
    cudaFreeHost(m->tp_err_h);
    cudaFreeHost(m->hx_h);
    cudaFreeHost(m->meta_h);
    if (m->tbl_h) cudaFreeHost(m->tbl_h);
    free(m->tbl_rows);
    cudaFreeHost(m->mask_h);
    free(m->greedy);
    free(m->row_src);
    cudaFreeHost(m->out_h);
    for (int i = 0; i < CU_GRAPH_CACHE; i++)
        if (m->graph[i].exec) cudaGraphExecDestroy(m->graph[i].exec);
    for (int k = 0; m->lora_dev && k < m->n_slots; k++) cudaFree(m->lora_dev[k].buf);
    for (int k = 0; k < m->n_steer_dev; k++) cudaFree(m->steer_dev[k].buf);
    free(m->lora_dev);
    free(m->steer_dev);
    free(m->lora_tab_h);
    free(m->lora_slot_h);
    free(m->steer_h);
    cudaFree(m->lora_tab_d);
    cudaFree(m->ex_d);
    cudaFree(m->ex_t);
    cudaFreeHost(m->ex_h);
    free(m);
}

#define FAIL(msg) do { if (err && err_cap) snprintf(err, err_cap, "%s", msg); cu_model_free(m); return NULL; } while (0)

/* A tensor-parallel rank's share of projection i (wq .. w3, CuLayer
 * order) of a layer: rows [j0, j0 + dj) (cols 0) or columns [c0, c0 + cn)
 * (cols 1, wo and w2: row-parallel). */
typedef struct { int cols, j0, dj, c0, cn; } TpShare;

static TpShare tp_share(const CuModel *m, int i) {
    const int hd = m->hd;
    TpShare sh = { 0, 0, 0, 0, 0 };
    switch (i) {
    case 0: sh.j0 = m->q0 * hd; sh.dj = m->qd; break;              /* wq */
    case 1: case 2: sh.j0 = m->k0 * hd; sh.dj = m->kv_dim; break;  /* wk, wv */
    case 3: sh.cols = 1; sh.c0 = m->q0 * hd; sh.cn = m->qd; break;  /* wo */
    case 4: case 6: sh.j0 = m->f0; sh.dj = m->hidden; break;       /* w1, w3 */
    default: sh.cols = 1; sh.c0 = m->f0; sh.cn = m->hidden; break;  /* w2 */
    }
    return sh;
}

/* Projection i of layer l for this rank: the whole weight (tp_n 1), or
 * its share (tp_slice) uploaded as a weight of the slice's shape. */
static int upload_proj(CuModel *m, CuW *const *ws, int i, const void *src, int t, int n, int d) {
    if (m->tp_n == 1) return upload_weight_tr(m, ws[i], src, t, n, d, ws, i);
    TpShare sh = tp_share(m, i);
    int ts = t;
    void *h = tp_slice(src, t, n, d, sh.cols, sh.j0, sh.dj, sh.c0, sh.cn, &ts);
    if (!h) return -1;
    int rc = upload_weight_tr(m, ws[i], h, ts, sh.cols ? sh.cn : n, sh.cols ? d : sh.dj, ws, i);
    free(h);
    return rc;
}

static int upload_tail_w(CuModel *m, CuW *o, const void *src, int t, int n, int d);

/* Layer l's shared expert into x: three dense projections, then its
 * gate's row (F32; upload_moe's, and a streamed host layer's). */
static int upload_shared(CuModel *m, CuExperts *x, const MoEConfig *mc, int l) {
    const TransformerWeights *w = m->w;
    const int sh = mc->shared_expert_hidden_dim;
    if (upload_tail_w(m, &x->sh1, w->moe_shared_w1[l], shared_type(w->shared_w1_type_per_layer[l]),
                      m->dim, sh) != 0 ||
        upload_tail_w(m, &x->sh3, w->moe_shared_w3[l], shared_type(w->shared_w3_type_per_layer[l]),
                      m->dim, sh) != 0 ||
        upload_tail_w(m, &x->sh2, w->moe_shared_w2[l], shared_type(w->shared_w2_type_per_layer[l]),
                      sh, m->dim) != 0)
        return -1;
    if (w->moe_shared_gate && w->moe_shared_gate[l]) {
        x->shg = (float *)dev_upload(m, w->moe_shared_gate[l], (size_t)m->dim * 4);
        if (!x->shg) return -1;
    }
    m->shid = sh;
    return 0;
}

/* Layer l's router and experts (CuExperts) into m's arena, in
 * part_layout's order, then its shared expert where it has one. */
static int upload_moe(CuModel *m, CuExperts *x, const MoEConfig *mc, int l) {
    const TransformerWeights *w = m->w;
    const int g13 = w->expert_w13_quant_per_layer[l], g2 = w->expert_w2_quant_per_layer[l];
    x->t13 = expert_type(g13);
    x->t2 = expert_type(g2);
    x->router = (float *)dev_upload(m, w->moe_gate_w[l], (size_t)m->ne * (size_t)m->dim * 4);
    x->e1 = upload_experts(m, w->moe_w1[l], g13, m->ne, m->dim, m->ehid, &x->s13);
    x->e3 = upload_experts(m, w->moe_w3[l], g13, m->ne, m->dim, m->ehid, &x->s13);
    x->e2 = upload_experts(m, w->moe_w2[l], g2, m->ne, m->ehid, m->dim, &x->s2);
    if (!x->router || !x->e1 || !x->e3 || !x->e2) return -1;
    const size_t ne = (size_t)m->ne, eh = (size_t)m->ehid;
    float *const *src[4] = { w->moe_gate_b, w->moe_b1, w->moe_b3, w->moe_b2 };
    float **dst[4] = { &x->rb, &x->b1, &x->b3, &x->b2 };
    const size_t bytes[4] = { ne * 4, ne * eh * 4, ne * eh * 4, ne * (size_t)m->dim * 4 };
    for (int i = 0; i < 4; i++) {
        if (!src[i] || !src[i][l]) continue;
        *dst[i] = (float *)dev_upload(m, src[i][l], bytes[i]);
        if (!*dst[i]) return -1;
    }
    if (w->moe_probs_b && w->moe_probs_b[l]) {
        x->psb = (float *)dev_upload(m, w->moe_probs_b[l], ne * 4);
        if (!x->psb) return -1;
    }
    if (has_shared(w, mc, l) && upload_shared(m, x, mc, l) != 0) return -1;
    if (g4_moe(w)) {
        /* Gemma 4: the router's input scale over sqrt(dim), the experts' output scales and
         * the three branch norms. */
        const Gemma4Weights *g = w->g4;
        float *rs = (float *)malloc((size_t)m->dim * sizeof(float));
        if (!rs) return -1;
        const float inv = 1.0f / sqrtf((float)m->dim);
        for (int i = 0; i < m->dim; i++) rs[i] = g->router_scale[l][i] * inv;
        x->rsc = (float *)dev_upload(m, rs, (size_t)m->dim * 4);
        free(rs);
        x->esc = (float *)dev_upload(m, g->expert_scale[l], ne * 4);
        x->pre2 = (float *)dev_upload(m, g->pre_norm_2[l], (size_t)m->dim * 4);
        x->pn1 = (float *)dev_upload(m, g->post_norm_1[l], (size_t)m->dim * 4);
        x->pn2 = (float *)dev_upload(m, g->post_norm_2[l], (size_t)m->dim * 4);
        if (!x->rsc || !x->esc || !x->pre2 || !x->pn1 || !x->pn2) return -1;
        m->g4moe = 1;
    }
    return 0;
}

/* Layer l's router and experts as a streamed prompt step copies them
 * (CuStLay); bytes 0 when an expert type has no device layout. */
static CuStLay st_layout(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                         int l) {
    CuStLay y;
    memset(&y, 0, sizeof(y));
    y.t13 = expert_type(w->expert_w13_quant_per_layer[l]);
    y.t2 = expert_type(w->expert_w2_quant_per_layer[l]);
    /* A shared expert is not in the set: it stays on the device (upload_layer).
     * shortcut: Gemma 4's layers do not stream (its set holds no dense branch); stream
     * them when a split Gemma 4 needs it. */
    if (y.t13 < 0 || y.t2 < 0 || g4_moe(w)) return y;
    const size_t ne = (size_t)mc->num_experts, eh = (size_t)mc->expert_hidden_dim;
    const size_t dim = (size_t)cfg->dim;
    y.s13 = plain_bytes(y.t13, (int)dim, (int)eh);
    y.s2 = plain_bytes(y.t2, (int)eh, (int)dim);
    size_t off = 0;
#define ST_PIECE(field, b) do { (field) = off; off += ((b) + 255) / 256 * 256; } while (0)
    ST_PIECE(y.router, ne * dim * 4);
    ST_PIECE(y.e1, ne * y.s13);
    ST_PIECE(y.e3, ne * y.s13);
    ST_PIECE(y.e2, ne * y.s2);
    y.rb = y.b1 = y.b3 = y.b2 = y.psb = NO_PIECE;
    if (w->moe_gate_b && w->moe_gate_b[l]) ST_PIECE(y.rb, ne * 4);
    if (w->moe_b1 && w->moe_b1[l]) ST_PIECE(y.b1, ne * eh * 4);
    if (w->moe_b3 && w->moe_b3[l]) ST_PIECE(y.b3, ne * eh * 4);
    if (w->moe_b2 && w->moe_b2[l]) ST_PIECE(y.b2, ne * dim * 4);
    if (w->moe_probs_b && w->moe_probs_b[l]) ST_PIECE(y.psb, ne * 4);
#undef ST_PIECE
    y.bytes = off;
    return y;
}

/* Whether host layer l's shared expert runs on the device with the host's
 * bits (row 5-305, sx_setup checks it at create): a host of
 * DV_ABI_SHARED_EXPERT_ROWS with run_cached and expert_ref, a layer the
 * host runs in part (partial_ok), and a shared expert that is Q8_0 in all
 * three matrices, of a width the kernels take (cu_hx_shared). The upload
 * and part_layout's count both ask this. */
static int sx_wanted(const TransformerWeights *w, const MoEConfig *mc, int l,
                     const DvHostFfn *host) {
    if (!host || !g_host || g_host->abi < DV_ABI_SHARED_EXPERT_ROWS || !host->shared_used ||
        !host->run_cached || !host->expert_ref || !host->partial_ok || !host->layers[l] ||
        !host->partial_ok[l] || !mc || !has_shared(w, mc, l) || !w->moe_shared_w2[l] ||
        !w->moe_shared_w3[l] || !w->shared_w1_type_per_layer || !w->shared_w2_type_per_layer ||
        !w->shared_w3_type_per_layer || mc->shared_expert_hidden_dim % 32 ||
        mc->shared_expert_hidden_dim > 4096)
        return 0;
    return w->shared_w1_type_per_layer[l] == GGUF_TYPE_Q8_0 &&
           w->shared_w3_type_per_layer[l] == GGUF_TYPE_Q8_0 &&
           w->shared_w2_type_per_layer[l] == GGUF_TYPE_Q8_0;
}

/* Whether a part with the MoE split's host FFN streams its prompt steps:
 * the host asks (stream_rows not 0) and can fill buffers (par), the part
 * is one rank, and the device's expert kernels run every layer's experts
 * (moe_unsupported with no host layers), each host layer's in a device
 * layout. */
static int st_wanted(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                     int l0, int l1, const DvHostFfn *host, int tp_n) {
    if (!host || !host->stream_rows || *host->stream_rows == 0 || !host->par || tp_n > 1 ||
        !mc || !mc->is_moe || moe_unsupported(cfg, w, mc, NULL))
        return 0;
    for (int l = l0; l < l1; l++)
        if (host->layers[l] && st_layout(cfg, w, mc, l).bytes == 0) return 0;
    return 1;
}

/* The largest host layer's set of layers [l0, l1). */
static size_t st_biggest(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                         int l0, int l1, const unsigned char *host) {
    size_t big = 0;
    for (int l = l0; l < l1; l++) {
        if (!host[l]) continue;
        const size_t b = st_layout(cfg, w, mc, l).bytes;
        if (b > big) big = b;
    }
    return big;
}

/* Uploads layer l of the model into y. Returns 0 or -1. */
/* Qwen4's mixers (each layer's attention and FFN mixer, then the head's:
 * norms, down with its injection rows, up) and the n-gram embedding's key,
 * value, norms and conv taps, after the layers in part_layout's order. */
static int upload_q4(CuModel *m) {
    const Qwen4Weights *q = m->q4;
    const int nm = 2 * m->n_layers + 1;
    m->q4_mix_down = (CuW *)calloc((size_t)nm, sizeof(CuW));
    m->q4_mix_up = (CuW *)calloc((size_t)nm, sizeof(CuW));
    m->q4_norm = (float **)calloc((size_t)nm, sizeof(float *));
    if (!m->q4_mix_down || !m->q4_mix_up || !m->q4_norm) return -1;
    for (int i = 0; i < nm; i++) {
        const Qwen4Mixer *x = i == nm - 1 ? &q->head : i % 2 ? &q->ffn[i / 2] : &q->attn[i / 2];
        const int nd = m->lr + (i == nm - 1 ? 0 : m->q4_hc);
        m->q4_norm[i] = (float *)dev_upload(m, x->norm, (size_t)m->wide * 4);
        if (!m->q4_norm[i] ||
            upload_weight(m, &m->q4_mix_down[i], x->down, x->down_type, m->wide, nd) != 0 ||
            upload_weight(m, &m->q4_mix_up[i], x->up, x->up_type, m->lr, m->wide) != 0)
            return -1;
    }
    /* The indexers of the part's full layers, in layer order. */
    for (int i = 0; m->qsa_layers > 0 && i < m->n_layers; i++) {
        CuLayer *y = &m->L[i];
        const Qwen4Indexer *ix = &q->qsa[m->l0 + i];
        if (!y->qsa) continue;
        if (upload_weight(m, &y->xk, ix->k_proj, ix->k_type, m->dim, m->qsa_d) != 0 ||
            upload_weight(m, &y->xq, ix->q_proj, ix->q_type, m->dim, m->qsa_h * m->qsa_d) != 0)
            return -1;
        y->xkn = (float *)dev_upload(m, ix->k_norm, (size_t)m->qsa_d * 4);
        y->xqn = (float *)dev_upload(m, ix->q_norm, (size_t)m->qsa_d * 4);
        if (!y->xkn || !y->xqn) return -1;
    }
    if (m->ple < 0) return 0;
    if (upload_weight(m, &m->ple_key, q->key, q->key_type, m->ple_w, m->wide) != 0 ||
        upload_weight(m, &m->ple_val, q->value, q->value_type, m->ple_w, m->dim) != 0)
        return -1;
    m->ple_nk = (float *)dev_upload(m, q->norm_key, (size_t)m->wide * 4);
    m->ple_nq = (float *)dev_upload(m, q->norm_query, (size_t)m->wide * 4);
    m->ple_nc = (float *)dev_upload(m, q->norm_conv, (size_t)m->wide * 4);
    m->ple_conv = (float *)dev_upload(m, q->conv, (size_t)m->wide * q->conv_k * 4);
    return m->ple_nk && m->ple_nq && m->ple_nc && m->ple_conv ? 0 : -1;
}

/* One of Gemma 4's per-layer embedding weights (a layer's inp_gate and proj, the model-wide
 * projection) into o: F32 (the real E2B and E4B files keep inp_gate and proj so) as it is, for
 * the F32 GEMV (tail_mm); any other type as a projection (upload_weight). */
static int upload_tail_w(CuModel *m, CuW *o, const void *src, int t, int n, int d) {
    if (t != WEIGHT_TYPE_F32) return upload_weight(m, o, src, t, n, d);
    o->wt = CU_WT_F32;
    o->n = n;
    o->d = d;
    o->q = dev_upload(m, src, (size_t)n * (size_t)d * 4);
    return o->q ? 0 : -1;
}

/* Gemma 4's per-layer embedding projection (per_layer_model_proj) and its slices' norm, the
 * norm's weight with gemma4_ple_rows' 1 / sqrt(2), as part_layout counts them. */
static int upload_g4_ple(CuModel *m) {
    const Gemma4Weights *g4 = m->w->g4;
    const int pd = m->cfg->ple_dim;
    if (upload_tail_w(m, &m->g4_mp, g4->model_proj[0], g4->model_proj_type[0], m->dim,
                      m->g4_pw) != 0)
        return -1;
    float *pn = (float *)malloc((size_t)pd * sizeof(float));
    if (!pn) return -1;
    for (int i = 0; i < pd; i++) pn[i] = g4->proj_norm[i] * (1.0f / sqrtf(2.0f));
    m->g4_pn = (float *)dev_upload(m, pn, (size_t)pd * 4);
    free(pn);
    return m->g4_pn ? 0 : -1;
}

/* Qwen3.5's Gated DeltaNet projections of layer l into y (y->lin set), in
 * part_layout's order: qkv, z, alpha, beta, out, then the conv taps, A,
 * dt_bias and the gated norm (the Vulkan module's upload_linear). */
static int upload_linear(CuModel *m, CuLayer *y, int l) {
    const TransformerWeights *w = m->w;
    CuW *const ws[5] = { &y->lqkv, &y->lz, &y->la, &y->lb, &y->lout };
    const tn_i8 *src[5] = { w->q35_ssm_qkv[l], w->q35_ssm_gate[l], w->q35_ssm_alpha[l],
                            w->q35_ssm_beta[l], w->q35_ssm_out[l] };
    const int n[5] = { m->dim, m->dim, m->dim, m->dim, m->vd };
    const int d[5] = { m->conv, m->vd, m->nv, m->nv, m->dim };
    for (int k = 0; k < 5; k++)   /* F32 alpha and beta as they are (record_linear) */
        if (upload_tail_w(m, ws[k], src[k], w->q35_ssm_type[k][l], n[k], d[k]) != 0) return -1;
    y->lconv = (float *)dev_upload(m, w->q35_ssm_conv1d[l], (size_t)m->conv * (size_t)m->ck * 4);
    y->lssm_a = (float *)dev_upload(m, w->q35_ssm_a[l], (size_t)m->nv * 4);
    y->ldtb = (float *)dev_upload(m, w->q35_ssm_dt_bias[l], (size_t)m->nv * 4);
    y->lnorm = (float *)dev_upload(m, w->q35_ssm_norm[l], (size_t)m->ss * 4);
    return y->lconv && y->lssm_a && y->ldtb && y->lnorm ? 0 : -1;
}

/* LFM2's short-conv layer l into y (y->sc set), in part_layout's order: in_proj, out_proj,
 * then the taps. 0, or -1 when an upload failed. */
static int upload_sconv(CuModel *m, CuLayer *y, int l) {
    const NemoShortConv *C = &m->w->nemo->layers[l].conv;
    if (upload_weight(m, &y->sc_in, C->in_proj, C->in_type, m->dim, 3 * m->dim) != 0 ||
        upload_weight(m, &y->sc_out, C->out_proj, C->out_type, m->dim, m->dim) != 0)
        return -1;
    y->sc_conv = (float *)dev_upload(m, C->conv, (size_t)m->dim * (size_t)m->sc_k * 4);
    return y->sc_conv ? 0 : -1;
}

/* MLA layer l into y (record_mla's weights, CuLayer's comment): the query (or its LoRA, its
 * norm and q_b), the KV compression, the latent's norm, k_b and v_b as per-head stacks in the
 * GEMV's layout, and wo. 0, or -1 when an upload failed. */
static int upload_mla(CuModel *m, CuLayer *y, int l) {
    const TransformerWeights *w = m->w;
    const int dim = m->dim, nq = m->nq, lora = m->mla_lora, rope = m->mla_rope;
    const int nope = m->mla_nope, vd = m->mla_v, ql = m->mla_ql, qw = nope + rope;
    if (ql > 0) {
        if (upload_weight(m, &y->mqa_w, w->mla_wq_a[l], w->mla_wq_a_type[l], dim, ql) != 0 ||
            upload_weight(m, &y->mq_w, w->mla_wq_b[l], w->mla_wq_b_type[l], ql, nq * qw) != 0)
            return -1;
        y->mqa_n = (float *)dev_upload(m, w->mla_q_a_norm[l], (size_t)ql * 4);
        if (!y->mqa_n) return -1;
    } else if (upload_weight(m, &y->mq_w, w->mla_wq[l], w->mla_wq_type[l], dim, nq * qw) != 0) {
        return -1;
    }
    if (upload_weight(m, &y->mla_kv, w->mla_wkv_a[l], w->mla_wkv_a_type[l], dim,
                      lora + rope) != 0 ||
        upload_weight(m, &y->wo, w->wo[l], w->wo_type[l], nq * vd, dim) != 0)
        return -1;
    y->mla_n = (float *)dev_upload(m, w->rms_attn_sub_norm[l], (size_t)lora * 4);
    if (!y->mla_n) return -1;
    /* Head h's k_b [lora][nope] and v_b [v][lora] at h x their row bytes (mla_head_stack). */
    const int kt = w->mla_wk_b_type[l], vt = w->mla_wv_b_type[l];
    const size_t kb1 = (size_t)lora * mla_row_bytes(kt, nope);
    const size_t vb1 = (size_t)vd * mla_row_bytes(vt, lora);
    tn_i8 **hs = (tn_i8 **)malloc(2 * (size_t)nq * sizeof(*hs));
    if (!hs) return -1;
    for (int h = 0; h < nq; h++) {
        hs[h] = w->mla_wk_b[l] + (size_t)h * kb1;
        hs[nq + h] = w->mla_wv_b[l] + (size_t)h * vb1;
    }
    y->tkb = mla_stack_type(kt);
    y->tvb = mla_stack_type(vt);
    y->mkb = upload_stack(m, hs, y->tkb, kt, nq, nope, lora, &y->skb);
    y->mvb = upload_stack(m, hs + nq, y->tvb, vt, nq, lora, vd, &y->svb);
    free(hs);
    return y->mkb && y->mvb ? 0 : -1;
}

static int upload_layer(CuModel *m, CuLayer *y, const MoEConfig *mc, int l) {
    const TransformerWeights *w = m->w;
    /* The layer's own attention shape (Gemma 4's differ by layer); a tensor-parallel rank
     * takes the model's, which every layer shares there. */
    y->hd = m->tp_n > 1 ? m->hd : layer_hd(m->cfg, mc, l);
    y->nk = m->tp_n > 1 ? m->nk : layer_nk(m->cfg, mc, l);
    y->qd = m->tp_n > 1 ? m->qd : m->nq * y->hd;
    /* A layer that reads an earlier layer's KV (Gemma 4) holds none: kvd 0. */
    const int src_l = config_kv_source(m->cfg, l);
    y->kvd = src_l != l ? 0 : y->nk * y->hd;
    y->kv_src = src_l != l ? src_l - m->l0 : -1;
    y->hid = w->ffn_dim ? w->ffn_dim[l] : m->full_hidden;
    /* A Gated DeltaNet or short-conv layer (y->lin, y->sc) holds no KV: the next layer's
     * starts where its would. With sliding blocks each kind counts its own layers. */
    y->kv_kind = m->swa && config_layer_is_swa(m->cfg, l);
    y->kv_ofs = 0;
    for (int j = 0; j < l - m->l0; j++)
        if (!m->L[j].lin && !m->L[j].sc && m->L[j].kv_kind == y->kv_kind)
            y->kv_ofs += m->L[j].kvd;
    y->no_wv = !w->wv[l];
    if (w->g4 && w->g4->out_scale && w->g4->out_scale[l]) y->out_scale = *w->g4->out_scale[l];
    int dim = m->dim, fq = m->tp_n > 1 ? m->full_qd : y->qd, fh = y->hid;
    int fk = m->tp_n > 1 ? m->hd * m->cfg->n_kv_heads : y->kvd;
    /* In CuLayer order (wq .. w3), so each sees the ones before it. */
    CuW *const ws[7] = { &y->wq, &y->wk, &y->wv, &y->wo, &y->w1, &y->w2, &y->w3 };
    const void *src[7] = { w->wq[l], w->wk[l], w->wv[l], w->wo[l], w->w1[l], w->w2[l], w->w3[l] };
    const int ty[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l], w->w1_type[l],
                        w->w2_type[l], w->w3_type[l] };
    /* The model's shapes; a rank takes its share (upload_proj). The MoE
     * split: a host layer's FFN stays in the host's mmap; a device MoE
     * layer's experts follow (upload_moe). Qwen3.5's wq gives [Q | gate],
     * twice the query width; its linear layers have no wq .. wo. */
    const int nn[7] = { dim, dim, dim, fq, dim, fh, dim };
    const int dd[7] = { m->q35 ? 2 * fq : fq, fk, fk, dim, fh, dim, fh };
    const int host_l = m->host && m->host->layers[l];
    /* Gemma 4's dense branch beside a device layer's experts (record_g4_moe). */
    const int np = host_l || (device_moe(mc, NULL, l) && !g4_moe(w)) ? 4 : 7;
    if (y->lin && upload_linear(m, y, l) != 0) return -1;
    if (y->sc && upload_sconv(m, y, l) != 0) return -1;
    if (m->mla && upload_mla(m, y, l) != 0) return -1;
    for (int i = y->lin || y->sc || m->mla ? 4 : 0; i < np; i++) {
        if (y->kv_src >= 0 && (i == 1 || i == 2)) continue;   /* no K or V of its own */
        if (src[i] && upload_proj(m, ws, i, src[i], ty[i], nn[i], dd[i]) != 0) return -1;
    }
    if (!host_l && device_moe(mc, NULL, l) && upload_moe(m, &y->ex, mc, l) != 0) return -1;
    /* A streamed host layer's shared expert stays on the device: its set
     * holds only the routed experts (st_layout). So does one whose shared
     * expert runs here with the host's bits (sx_wanted; Q8_0, which
     * upload_tail_w keeps in the GEMV's layout, the one cu_hx_shared reads). */
    if (host_l && (m->st_ok || sx_wanted(w, mc, l, m->host)) && has_shared(w, mc, l) &&
        upload_shared(m, &y->ex, mc, l) != 0)
        return -1;
    /* Qwen4: the hyper-connection mixers are the norms (upload_q4). */
    if (!m->q4) {
        y->rms_att = (float *)dev_upload(m, w->rms_att_weight[l], (size_t)dim * 4);
        y->rms_ffn = (float *)dev_upload(m, w->rms_ffn_weight[l], (size_t)dim * 4);
        if (!y->rms_att || !y->rms_ffn) return -1;
    }
    if (w->bq && w->bq[l]) {
        const int hd = m->hd;
        y->bq = (float *)dev_upload(m, w->bq[l] + (size_t)m->q0 * hd, (size_t)m->qd * 4);
        y->bk = (float *)dev_upload(m, w->bk[l] + (size_t)m->k0 * hd, (size_t)m->kv_dim * 4);
        y->bv = (float *)dev_upload(m, w->bv[l] + (size_t)m->k0 * hd, (size_t)m->kv_dim * 4);
        if (!y->bq || !y->bk || !y->bv) return -1;
    }
    const float *qn = qk_norm_w(w, mc, l, 0), *kn = qk_norm_w(w, mc, l, 1);
    if (qn && kn) {
        y->qn = (float *)dev_upload(m, qn, (size_t)y->hd * 4);
        y->kn = (float *)dev_upload(m, kn, (size_t)y->hd * 4);
        if (!y->qn || !y->kn) return -1;
    }
    /* Every rank adds the output bias to its copy of x after wo's all-reduce; the sinks are
     * this rank's heads'. */
    if (w->bo && w->bo[l]) {
        y->bo = (float *)dev_upload(m, w->bo[l], (size_t)dim * 4);
        if (!y->bo) return -1;
    }
    if (w->attn_sinks && w->attn_sinks[l]) {
        y->sinks = (float *)dev_upload(m, w->attn_sinks[l] + m->q0, (size_t)m->nq * 4);
        if (!y->sinks) return -1;
    }
    if (w->rms_post_att_weight && w->rms_post_att_weight[l]) {
        y->post_att = (float *)dev_upload(m, w->rms_post_att_weight[l], (size_t)dim * 4);
        if (!y->post_att) return -1;
    }
    if (w->rms_post_ffn_weight && w->rms_post_ffn_weight[l]) {
        y->post_ffn = (float *)dev_upload(m, w->rms_post_ffn_weight[l], (size_t)dim * 4);
        if (!y->post_ffn) return -1;
    }
    if (m->cfg->ple_dim > 0) {
        /* Gemma 4's per-layer embedding tail (part_layout counts it last too). */
        const Gemma4Weights *g4 = w->g4;
        const int pd = m->cfg->ple_dim;
        if (upload_tail_w(m, &y->pg, g4->gate[l], g4->gate_type[l], dim, pd) != 0 ||
            upload_tail_w(m, &y->pp, g4->proj[l], g4->proj_type[l], pd, dim) != 0)
            return -1;
        y->ppn = (float *)dev_upload(m, g4->post_norm[l], (size_t)dim * 4);
        if (!y->ppn) return -1;
    }
    return 0;
}

/* The bytes of the meta block's int section (pos, slot, idx, run blocks, the rest and ord:
 * 7 ints a row) for R rows, rounded up to 16 so the float rows after it (Qwen4's n-gram
 * rows, Gemma 4's token rows) stay as aligned as the block: the kernels read their x as
 * float4. Every site that finds those rows takes their offset from here. */
static size_t meta_ints_bytes(size_t R) { return (7 * R * 4 + 15) & ~(size_t)15; }

/* KV, scratch, the pinned host buffers and the attention partials. */
static int alloc_buffers(CuModel *m) {
    size_t R = (size_t)m->max_rows, dim = (size_t)m->dim, kvd = (size_t)m->kv_dim, hid = (size_t)m->hidden;
    size_t qd = (size_t)m->qd;
    size_t kv = (size_t)m->n_kv_blocks * (size_t)m->pos_elems * CU_KV_BS;
    /* The step's tables: R offsets, and max_blocks entries for each slot a step may hold;
     * with sliding blocks a second such region after the first (tbl_swa). */
    m->tbl_ints = R + (size_t)(m->n_slots < m->max_rows ? m->n_slots : m->max_rows) *
                          (size_t)m->max_blocks;
    const size_t regions = m->swa ? 2 : 1;
    m->tbl_d = (int *)dev_alloc(m, regions * m->tbl_ints * 4);   /* fixed_bytes counts it */
    m->tbl_rows = (const int **)calloc(R, sizeof(const int *));
    if (m->swa) m->tbl_rows_swa = (const int **)calloc(R, sizeof(const int *));
    if (!m->tbl_d || !m->tbl_rows || (m->swa && !m->tbl_rows_swa) ||
        cudaMallocHost((void **)&m->tbl_h, regions * m->tbl_ints * 4) != cudaSuccess) {
        m->tbl_h = NULL;
        return -1;
    }
    m->kc = dev_alloc(m, kv * (m->kv_q8 ? 1 : 2));
    /* Absorbed MLA keeps one row a position, K and V at once: no V cache. */
    m->vc = m->mla ? NULL : dev_alloc(m, kv * (m->kv_q8 ? 1 : 2));
    if (m->kv_q8) {
        m->kv_sc.k = dev_alloc(m, kv / 32 * 2);
        m->kv_sc.v = dev_alloc(m, kv / 32 * 2);
        if (!m->kv_sc.k || !m->kv_sc.v) return -1;
    }
    if (m->swa) {
        const size_t ks = (size_t)m->n_kv_blocks_swa * (size_t)m->pos_elems_swa * CU_KV_BS;
        m->kc_swa = dev_alloc(m, ks * (m->kv_q8 ? 1 : 2));
        m->vc_swa = dev_alloc(m, ks * (m->kv_q8 ? 1 : 2));
        if (!m->kc_swa || !m->vc_swa) return -1;
        if (m->kv_q8) {
            m->kv_sc_swa.k = dev_alloc(m, ks / 32 * 2);
            m->kv_sc_swa.v = dev_alloc(m, ks / 32 * 2);
            if (!m->kv_sc_swa.k || !m->kv_sc_swa.v) return -1;
        }
    }
    /* The rest from the arena, as part_layout counts them. */
    m->x = (float *)dev_take(m, R * dim * 4);
    m->xb = (float *)dev_take(m, R * dim * 4);
    m->q = (float *)dev_take(m, R * qd * 4);
    m->k = (float *)dev_take(m, R * kvd * 4);
    m->v = (float *)dev_take(m, R * kvd * 4);
    m->att = (float *)dev_take(m, R * qd * 4);
    m->hb = (float *)dev_take(m, R * hid * 4);
    m->hb2 = (float *)dev_take(m, R * hid * 4);
    if (m->n_sc > 0) {
        /* LFM2: each slot's short-conv history, and the conv layers' rows. */
        m->scs = (float *)dev_take(m, (size_t)m->n_slots * (size_t)m->n_sc *
                                          (size_t)(m->sc_k - 1) * (size_t)m->dim * 4);
        m->sbcx = (float *)dev_take(m, R * 3 * (size_t)m->dim * 4);
        m->sco = (float *)dev_take(m, R * (size_t)m->dim * 4);
        if (!m->scs || !m->sbcx || !m->sco) return -1;
    }
    if (m->q35) {
        /* The per-slot state: the recurrent state and the conv history. */
        const size_t ns = (size_t)m->n_slots * (size_t)m->n_lin;
        m->rs = (float *)dev_take(m, ns * (size_t)m->nv * (size_t)m->ss * (size_t)m->ss * 4);
        m->cs = (float *)dev_take(m, ns * (size_t)(m->ck - 1) * (size_t)m->conv * 4);
        m->sqkv = (float *)dev_take(m, R * (size_t)m->conv * 4);
        m->sconv = (float *)dev_take(m, R * (size_t)m->conv * 4);
        m->sz = (float *)dev_take(m, R * (size_t)m->vd * 4);
        m->score = (float *)dev_take(m, R * (size_t)m->vd * 4);
        m->sbeta = (float *)dev_take(m, R * (size_t)m->nv * 4);
        m->salpha = (float *)dev_take(m, R * (size_t)m->nv * 4);
        m->qg = (float *)dev_take(m, R * 2 * qd * 4);
        if (!m->rs || !m->cs || !m->sqkv || !m->sconv || !m->sz || !m->score || !m->sbeta ||
            !m->salpha || !m->qg)
            return -1;
        /* The draft undo's snapshot, records and row list (part_layout counts them). A MoE
         * split part takes none: it refuses the undo (cu_model_seq_arm). */
        if (!m->host && m->tp_n == 1) {
            const size_t S = (size_t)m->n_slots, li = rb_list_ints(m->n_slots, m->rb_cap) * 4;
            size_t b[4];
            rb_bytes(b, m->n_slots, m->rb_cap, m->n_lin, m->nv, m->ss, m->ck, m->conv);
            m->rb_snap = (float *)dev_take(m, b[0]);
            m->rb_qkv = (float *)dev_take(m, b[1]);
            m->rb_beta = (float *)dev_take(m, b[2]);
            m->rb_alpha = (float *)dev_take(m, b[2]);
            m->rb_list_d = (int *)dev_take(m, b[3]);
            m->rb_p0 = (int *)calloc(S * 6, sizeof(int));
            if (cudaMallocHost((void **)&m->rb_list_h, li) != cudaSuccess) m->rb_list_h = NULL;
            if (!m->rb_snap || !m->rb_qkv || !m->rb_beta || !m->rb_alpha || !m->rb_list_d ||
                !m->rb_p0 || !m->rb_list_h)
                return -1;
            m->rb_n = m->rb_p0 + S; m->rb_k0 = m->rb_n + S; m->rb_pos = m->rb_k0 + S;
            m->rb_rows = m->rb_pos + S; m->rb_snapped = m->rb_rows + S;
            memset(m->rb_list_h, 0, li);
        }
    }
    if (m->mla) {
        /* record_mla's rows (CuModel.mla's comment), the RoPE table and the head of each
         * (row, head) entry with its sort (part_layout counts them in this order). */
        const size_t nq = (size_t)m->nq, E = R * nq, lora = (size_t)m->mla_lora;
        const size_t rope = (size_t)m->mla_rope, nope = (size_t)m->mla_nope;
        float *fr = (float *)malloc(rope / 2 * sizeof(float));
        if (!fr) return -1;
        g_host->rope_freqs(fr, (int)rope, m->cfg->rope_theta > 0.0f ? m->cfg->rope_theta : 10000.0f,
                           NULL, 0);
        m->mla_freq = (float *)dev_upload(m, fr, rope / 2 * 4);
        free(fr);
        m->mq = (float *)dev_take(m, E * (nope + rope) * 4);
        m->mqn = (float *)dev_take(m, E * nope * 4);
        m->mqa = (float *)dev_take(m, E * (lora + rope) * 4);
        m->mla_in = (float *)dev_take(m, R * (lora + rope) * 4);
        m->mlat = (float *)dev_take(m, E * lora * 4);
        if (m->mla_ql > 0) m->mqr = (float *)dev_take(m, R * (size_t)m->mla_ql * 4);
        int *pk = (int *)malloc(E * sizeof(int));
        if (!pk) return -1;
        for (size_t i = 0; i < E; i++) pk[i] = (int)(i % nq);
        m->mpick = (int *)dev_upload(m, pk, E * 4);
        free(pk);
        m->meid = (int *)dev_take(m, E * 4);
        m->meer = (int *)dev_take(m, E * 4);
        m->mofs = (int *)dev_take(m, (nq + 1) * 4);
        if (!m->mla_freq || !m->mq || !m->mqn || !m->mqa || !m->mla_in || !m->mlat ||
            (m->mla_ql > 0 && !m->mqr) || !m->mpick || !m->meid || !m->meer || !m->mofs)
            return -1;
    }
    if (m->q4) {
        /* The step's streams and mixer scratch; the n-gram embedding's rows
         * and each slot's conv ring ((k - 1) ngram + 1 rows, cu_ple_conv). */
        const size_t W = (size_t)m->wide, lr = (size_t)m->lr, hc = (size_t)m->q4_hc;
        m->res = (float *)dev_take(m, R * W * 4);
        m->xn = (float *)dev_take(m, R * W * 4);
        m->lo = (float *)dev_take(m, R * (lr + hc) * 4);
        m->lrb = (float *)dev_take(m, R * lr * 4);
        m->gate = (float *)dev_take(m, R * W * 4);
        m->inj = (float *)dev_take(m, R * hc * 4);
        if (!m->res || !m->xn || !m->lo || !m->lrb || !m->gate || !m->inj) return -1;
        if (m->ple >= 0) {
            const size_t kr = (size_t)(m->q4->conv_k - 1) * (size_t)m->q4->ngram + 1;
            m->pkey = (float *)dev_take(m, R * W * 4);
            m->pval = (float *)dev_take(m, R * dim * 4);
            m->pgv = (float *)dev_take(m, R * W * 4);
            m->pcn = (float *)dev_take(m, R * W * 4);
            m->ple_hist = (float *)dev_take(m, (size_t)m->n_slots * kr * W * 4);
            m->q4_tok = (int *)calloc((size_t)m->n_slots * Q4_TOKS, sizeof(int));
            if (!m->pkey || !m->pval || !m->pgv || !m->pcn || !m->ple_hist || !m->q4_tok)
                return -1;
            /* The draft undo's ring copies and rows' conv inputs, and the token rings. */
            if (m->rb_p0) {
                m->rb_ple = (float *)dev_take(m, ((size_t)m->n_slots * kr + (size_t)m->rb_cap) *
                                                     W * 4);
                m->rb_tok = (int *)calloc((size_t)m->n_slots * (Q4_TOKS + CU_RB_ROWS),
                                          sizeof(int));
                if (!m->rb_ple || !m->rb_tok) return -1;
            }
        }
        if (m->qsa_layers > 0) {
            /* The indexer's keys a slot and layer, and the step's rows' scratch. */
            const size_t S = (size_t)m->n_slots, L = (size_t)m->qsa_layers, d = (size_t)m->qsa_d;
            const size_t nb = (size_t)m->max_seq / m->qsa_ratio + 1;
            m->qsa_raw = (float *)dev_alloc(m, L * S * (size_t)m->max_seq * d * 4);
            m->qsa_pool = (float *)dev_alloc(m, L * S * nb * d * 4);
            m->qsa_kr = (float *)dev_take(m, R * d * 4);
            m->qsa_q = (float *)dev_take(m, R * (size_t)m->qsa_h * d * 4);
            m->qsa_score = (float *)dev_take(m, R * nb * 4);
            m->qsa_sel = (int *)dev_take(m, R * (size_t)m->qsa_stride * 4);
            m->qsa_nsel = (int *)dev_take(m, R * 4);
            if (!m->qsa_raw || !m->qsa_pool || !m->qsa_kr || !m->qsa_q || !m->qsa_score ||
                !m->qsa_sel || !m->qsa_nsel)
                return -1;
        }
    }
    size_t wide = hid > dim ? hid : dim;
    if (qd > wide) wide = qd;
    if ((size_t)m->vd > wide) wide = (size_t)m->vd;
    if ((size_t)m->wide > wide) wide = (size_t)m->wide;
    if ((size_t)m->ple_w > wide) wide = (size_t)m->ple_w;
    if (m->dfc.q && (size_t)m->dfc.n > wide) wide = (size_t)m->dfc.n;   /* a draft's fc input */
    m->xh = dev_take(m, R * wide * 2);
    m->xq = dev_take(m, R * wide + R * (wide / 32) * 4);
    if (m->head) m->logits = (float *)dev_take(m, R * (size_t)m->cls_vn * 4 + R * 4);
    if (m->head) m->ids_d = (int *)(void *)(m->logits + R * (size_t)m->cls_vn);
    if (m->head) m->mask_d = (int *)dev_take(m, (size_t)(1 + CU_MASK_MAX) * 4);
    if (m->tr_wide > 0) m->xr = (float *)dev_take(m, R * (size_t)m->tr_wide * 4);
    m->attn_chunk = (m->max_seq + CU_ATTN_MAX_SPLIT - 1) / CU_ATTN_MAX_SPLIT;
    if (m->attn_chunk < CU_ATTN_MIN_CHUNK) m->attn_chunk = CU_ATTN_MIN_CHUNK;
    m->attn_split = (m->max_seq + m->attn_chunk - 1) / m->attn_chunk;
    if (m->attn_split > 1) {
        size_t rows = R < CU_GEMV_MAX_ROWS ? R : CU_GEMV_MAX_ROWS;
        m->attn_part = (float *)dev_take(m, rows * (size_t)m->nq * (size_t)m->attn_split *
                                                (size_t)(m->hd + 2) * 4);
    }
    if (m->ne > 0) {   /* routed experts on the device: E = R x top_k entries */
        const size_t E = R * (size_t)m->top_k, ne = (size_t)m->ne, eh = (size_t)m->ehid;
        m->rlog = (float *)dev_take(m, R * ne * 4);
        m->pick = (int *)dev_take(m, E * 4);
        m->wgt = (float *)dev_take(m, E * 4);
        m->eid = (int *)dev_take(m, E * 4);
        m->eer = (int *)dev_take(m, E * 4);
        m->eofs = (int *)dev_take(m, (ne + 1) * 4);
        m->eh = (float *)dev_take(m, E * eh * 4);
        m->eh2 = (float *)dev_take(m, E * eh * 4);
        m->ey = (float *)dev_take(m, E * dim * 4);
        if (!m->rlog || !m->pick || !m->wgt || !m->eid || !m->eer || !m->eofs || !m->eh ||
            !m->eh2 || !m->ey)
            return -1;
        if (m->shid > 0) {
            m->shy = (float *)dev_take(m, R * dim * 4);
            m->shl = (float *)dev_take(m, R * 4);
            if (!m->shy || !m->shl) return -1;
        }
        if (m->g4moe) {
            m->g4a = (float *)dev_take(m, R * dim * 4);
            m->g4b = (float *)dev_take(m, R * dim * 4);
            if (!m->g4a || !m->g4b) return -1;
        }
    }
    if (m->g4_pw > 0) {   /* Gemma 4's per-layer embedding rows, a layer's gate and slice */
        const size_t pd = (size_t)m->cfg->ple_dim;
        m->g4_ple = (float *)dev_take(m, R * (size_t)m->g4_pw * 4);
        m->g4_gate = (float *)dev_take(m, R * pd * 4);
        m->g4_sl = (float *)dev_take(m, R * pd * 4);
        if (!m->g4_ple || !m->g4_gate || !m->g4_sl) return -1;
    }
    /* x rows, then pos, slot, idx (R each), run blocks (2R), the rest (R),
     * the device row of each step row (ord, R: the recurrent kernels'
     * order), and Qwen4's decoded n-gram table rows ([R][ple_w], device
     * order) or Gemma 4's per-layer token rows ([R][g4_pw], device order). */
    m->meta_bytes = R * dim * 4 + meta_ints_bytes(R) + R * (size_t)(m->ple_w + m->g4_pw) * 4;
    m->meta_d = (char *)dev_take(m, m->meta_bytes);
    /* Rank 0 of the last part holds every rank's logits (out_all); the
     * other ranks' heads write into it and need no output of their own. */
    size_t out = R * (m->last ? (size_t)m->vocab : dim) * 4;
    if (m->last) out += R * 4;   /* the greedy ids after the logits (ids_h) */
    if (m->head && !m->last) out = 16;
    if (cudaMallocHost((void **)&m->meta_h, m->meta_bytes) != cudaSuccess) m->meta_h = NULL;
    /* Portable: other devices' ranks copy their logits into rank 0's. */
    if (cudaHostAlloc((void **)&m->out_h, out, cudaHostAllocPortable) != cudaSuccess)
        m->out_h = NULL;
    m->out_all = m->out_h;
    m->ids_h = m->last && m->out_h ? (int *)(void *)(m->out_h + R * (size_t)m->vocab) : NULL;
    m->greedy = (unsigned char *)calloc(R, 1);
    m->row_src = (int *)calloc(R, sizeof(int));
    const size_t mask_bytes = (size_t)(1 + CU_MASK_MAX) * 4;
    if (m->head && cudaMallocHost((void **)&m->mask_h, mask_bytes) != cudaSuccess)
        m->mask_h = NULL;
    if (m->tp_n > 1) {
        m->tp_part = (float *)dev_take(m, R * dim * 4);
        m->tp_counter = (unsigned *)dev_take(m, 16);
        m->tp_err = (int *)dev_take(m, 16);
        if (cudaMallocHost((void **)&m->tp_err_h, sizeof(int)) != cudaSuccess) m->tp_err_h = NULL;
        if (!m->tp_part || !m->tp_counter || !m->tp_err || !m->tp_err_h ||
            cudaMemset(m->tp_counter, 0, 16) != cudaSuccess ||
            cudaMemset(m->tp_err, 0, 16) != cudaSuccess)
            return -1;
    }
    if (m->host && cudaMallocHost((void **)&m->hx_h, R * dim * 4) != cudaSuccess) m->hx_h = NULL;
    if (m->host && !m->hx_h) return -1;
    if (m->dfc.q) {   /* a DFlash draft's context rows (cu_model_draft_ctx) */
        m->ctx_in = (float *)dev_take(m, R * (size_t)m->dfc.n * 4);
        m->ctx_d = (int *)dev_take(m, 4 * R * 4);
        if (cudaMallocHost((void **)&m->ctx_h, 4 * R * 4) != cudaSuccess) m->ctx_h = NULL;
        m->blk_h = (int *)calloc(4 * R + R / sizeof(int) + 1, sizeof(int));
        if (!m->ctx_in || !m->ctx_d || !m->ctx_h || !m->blk_h ||
            cudaEventCreateWithFlags(&m->ctx_ev, cudaEventDisableTiming) != cudaSuccess)
            return -1;
    }
    return m->kc && (m->vc || m->mla) && m->x && m->xb && m->q && m->k && m->v && m->att &&
           m->hb && m->hb2 && m->xh && m->xq &&
           (m->tr_wide == 0 || m->xr) &&
           (!m->head || m->logits) && (m->attn_split == 1 || m->attn_part) &&
           m->meta_d && m->meta_h && m->greedy && m->row_src &&
           (!m->head || (m->mask_d && m->mask_h)) &&
           m->out_h ? 0 : -1;
}

/* Rank r of n's first unit of `units` (heads, or FFN rows in 32s), so
 * the ranks' shares differ by at most one unit. */
static int tp_first(int units, int r, int n) { return (int)((long long)units * r / n); }

/* Rank r of n's shares of a model (n 1: the whole model): KV heads
 * [k0, k0 + nk) with their query heads [q0, q0 + nq), FFN rows [f0, f0 +
 * hid). model_create and cu_tp_fixed_bytes both take them from here. */
typedef struct { int q0, nq, k0, nk, f0, hid; } TpShape;

static TpShape tp_shape(const Config *cfg, int r, int n) {
    TpShape t = { 0, cfg->n_heads, 0, cfg->n_kv_heads, 0, cfg->hidden_dim };
    if (n <= 1) return t;
    const int group = cfg->n_heads / cfg->n_kv_heads, units = cfg->hidden_dim / 32;
    t.k0 = tp_first(cfg->n_kv_heads, r, n);
    t.nk = tp_first(cfg->n_kv_heads, r + 1, n) - t.k0;
    t.q0 = t.k0 * group;
    t.nq = t.nk * group;
    t.f0 = tp_first(units, r, n) * 32;
    t.hid = tp_first(units, r + 1, n) * 32 - t.f0;
    return t;
}

/* What a tensor-parallel rank gets from its group (cu_tp_create); NULL
 * for a whole model. */
typedef struct {
    int rank, n;
    float *hbuf;          /* device views of the group's mapped buffers */
    unsigned *flags;
} TpRank;

/* A DFlash draft a part makes beside its model (cu_model_create_draft), NULL: none. */
typedef struct { const Config *cfg; const TransformerWeights *w; const MoEConfig *mc; } CuDraftIn;

static CuModel *model_create(CuDev *d, const Config *cfg, const TransformerWeights *w,
                             const MoEConfig *mc, int l0, int l1, int n_slots, int max_seq,
                             int max_rows, const int kv_blocks[2], const TpRank *tp,
                             const DvHostFfn *host, const CuDraftIn *draft, char *err,
                             size_t err_cap);
static int draft_attach(CuModel *m, const CuDraftIn *in, char *err, size_t err_cap);
static size_t part_layout(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                          int l0, int l1, int n_slots, int max_seq, int max_rows, int rank, int n,
                          const DvHostFfn *hf, int stream, size_t *tmp);
static int st_setup(CuModel *m, const MoEConfig *mc);
static void hc_setup(CuModel *m, const MoEConfig *mc);
static void sx_setup(CuModel *m, const MoEConfig *mc);
static size_t sx_bytes(int max_rows, int dim, int sh);
static int sx_any(const TransformerWeights *w, const MoEConfig *mc, int l0, int l1,
                  const DvHostFfn *host);
static int qsa_layer_count(const MoEConfig *mc, int l0, int l1);

/* The dims of a head RoPE rotates: Phi-3's rope_dim or Qwen3.5's attn_rope_dim, else the
 * whole head (hd). */
static int rope_rot(const Config *cfg, const MoEConfig *mc, int hd) {
    if (mc && mc->has_linear_attn && mc->attn_rope_dim > 0 && mc->attn_rope_dim < hd)
        return mc->attn_rope_dim;
    return cfg->rope_dim > 0 && cfg->rope_dim < hd ? cfg->rope_dim : hd;
}

/* m->rope from the model's settings: the rotated dims, the layout, and YaRN's ramp bounds
 * over them (qwen3moe_attention.c's q3_rope_rotate, attention.c's expression). Qwen3.5
 * rotates its partial width in NEOX pairs, unscaled (rope_apply_neox_partial). */
static void rope_setup(CuModel *m, const Config *cfg, const MoEConfig *mc) {
    CuRope *r = &m->rope;
    r->layout = cfg->rope_layout;
    r->rot = rope_rot(cfg, mc, head_width(cfg, mc));
    r->freq_scale = cfg->rope_freq_scale > 0.0f ? cfg->rope_freq_scale : 1.0f;
    r->ext_factor = cfg->rope_yarn_ext_factor;
    r->attn_factor = cfg->rope_yarn_attn_factor;
    r->corr0 = r->corr1 = 0.0f;
    /* Gemma 3's sliding layers: the whole head, no scaling (q3_rope_rotate). */
    m->rope_swa = *r;
    m->rope_swa.rot = swa_width(cfg, mc);
    m->rope_swa.freq_scale = 1.0f;
    m->rope_swa.ext_factor = 0.0f;
    m->rope_swa.attn_factor = 1.0f;
    /* Qwen3.5 and LFM2 rotate NEOX pairs, unscaled (LFM2: nemotron_h.c's attn_rows). */
    if (m->q35 || m->n_sc) {
        r->layout = 1;
        r->freq_scale = r->attn_factor = 1.0f;
        r->ext_factor = 0.0f;
    }
    if (m->mla) {
        /* MLA's q_pe and k_pe: NORM pairs over its rope width with the model's YaRN
         * (mla_attention.c's rope_apply_yarn and yarn_corr_dims over rope), the rope key one
         * head at the end of a row of lora + rope (kstride). */
        CuRope *q = &m->mla_rp;
        *q = *r;
        q->layout = 0;
        q->rot = m->mla_rope;
        q->kstride = m->mla_lora + m->mla_rope;
        q->corr0 = q->corr1 = 0.0f;
        if (q->ext_factor != 0.0f) {
            const float pi = 3.14159265358979323846f, lb = logf(cfg->rope_theta);
            const float rd = (float)q->rot, ctx = (float)cfg->rope_orig_ctx_len;
            float a = floorf(rd * logf(ctx / (cfg->rope_yarn_beta_fast * 2.0f * pi)) / (2.0f * lb));
            float b = ceilf(rd * logf(ctx / (cfg->rope_yarn_beta_slow * 2.0f * pi)) / (2.0f * lb));
            q->corr0 = a < 0.0f ? 0.0f : a > rd - 1.0f ? rd - 1.0f : a;
            q->corr1 = b < 0.0f ? 0.0f : b > rd - 1.0f ? rd - 1.0f : b;
        }
    }
    if (r->ext_factor == 0.0f) return;
    const float pi = 3.14159265358979323846f, log_base = logf(cfg->rope_theta);
    const float rd = (float)r->rot, ctx = (float)cfg->rope_orig_ctx_len;
    float start = floorf(rd * logf(ctx / (cfg->rope_yarn_beta_fast * 2.0f * pi)) /
                         (2.0f * log_base));
    float end = ceilf(rd * logf(ctx / (cfg->rope_yarn_beta_slow * 2.0f * pi)) / (2.0f * log_base));
    r->corr0 = start < 0.0f ? 0.0f : start > rd - 1.0f ? rd - 1.0f : start;
    r->corr1 = end < 0.0f ? 0.0f : end > rd - 1.0f ? rd - 1.0f : end;
}

CuModel *cu_model_create(CuDev *d, const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                         int l0, int l1, int n_slots, int max_seq, int max_rows, char *err, size_t err_cap) {
    return model_create(d, cfg, w, mc, l0, l1, n_slots, max_seq, max_rows, NULL, NULL, NULL,
                        NULL, err, err_cap);
}

CuModel *cu_model_create_split(CuDev *d, const Config *cfg, const TransformerWeights *w,
                               const MoEConfig *mc, int l0, int l1, int n_slots, int max_seq,
                               int max_rows, const DvHostFfn *host, char *err, size_t err_cap) {
    return model_create(d, cfg, w, mc, l0, l1, n_slots, max_seq, max_rows, NULL, NULL, host,
                        NULL, err, err_cap);
}

CuModel *cu_model_create_draft(CuDev *d, const Config *cfg, const TransformerWeights *w,
                               const MoEConfig *mc, int l0, int l1, int n_slots, int max_seq,
                               int max_rows, const int kv_blocks[2], const DvHostFfn *host,
                               const Config *dc, const TransformerWeights *dw,
                               const MoEConfig *dmc, char *err, size_t err_cap) {
    const CuDraftIn in = { dc, dw, dmc };
    return model_create(d, cfg, w, mc, l0, l1, n_slots, max_seq, max_rows, kv_blocks, NULL, host,
                        dc ? &in : NULL, err, err_cap);
}

CuModel *cu_model_create_paged(CuDev *d, const Config *cfg, const TransformerWeights *w,
                               const MoEConfig *mc, int l0, int l1, int n_slots, int max_seq,
                               int max_rows, int kv_blocks, const DvHostFfn *host, char *err,
                               size_t err_cap) {
    const int kb[2] = { kv_blocks, 0 };
    return model_create(d, cfg, w, mc, l0, l1, n_slots, max_seq, max_rows, kb, NULL, host,
                        NULL, err, err_cap);
}

CuModel *cu_model_create_swa(CuDev *d, const Config *cfg, const TransformerWeights *w,
                             const MoEConfig *mc, int l0, int l1, int n_slots, int max_seq,
                             int max_rows, const int kv_blocks[2], char *err, size_t err_cap) {
    return model_create(d, cfg, w, mc, l0, l1, n_slots, max_seq, max_rows, kv_blocks, NULL, NULL,
                        NULL, err, err_cap);
}

/* kv_blocks: NULL, the fixed table; else the full blocks and the sliding blocks of a paged
 * part (DvPartSpec.kv_blocks, kv_blocks_swa). */
static CuModel *model_create(CuDev *d, const Config *cfg, const TransformerWeights *w,
                             const MoEConfig *mc, int l0, int l1, int n_slots, int max_seq,
                             int max_rows, const int kv_blocks[2], const TpRank *tp,
                             const DvHostFfn *host, const CuDraftIn *draft, char *err,
                             size_t err_cap) {
    if (!d || !cfg || !w || l0 < 0 || l0 >= l1 || l1 > cfg->n_layers || n_slots < 1 ||
        max_seq < 1 || max_rows < 1 || (host && (!host->layers || !host->run || tp))) {
        if (err && err_cap) snprintf(err, err_cap, "bad part: layers %d-%d", l0, l1 - 1);
        return NULL;
    }
    if (!mc && (w->nemo || (w->qwen3moe_attn_q_norm && w->qwen3moe_attn_q_norm[l0]))) {
        if (err && err_cap) snprintf(err, err_cap, "this model needs its MoEConfig (DvPartSpec.mc)");
        return NULL;
    }
    const char *why = cu_model_supported_split(cfg, w, mc, host ? host->layers : NULL);
    if (!why && tp && mc && mc->has_linear_attn)
        why = "tensor parallel does not split Gated DeltaNet layers yet";
    if (!why && w->q4 && (l0 != 0 || l1 != cfg->n_layers))
        why = "a Qwen4 part holds every layer (the hc streams and the n-gram embedding do not "
              "cross parts yet)";
    /* As the CPU's parts (cpu_backend.c's wide_range_why): Gemma 4's per-layer embeddings come
     * from the tokens, and a shared-KV layer reads a layer of its own part. */
    if (!why && cfg->ple_dim > 0 && l0 != 0)
        why = "Gemma 4's per-layer embeddings come from the tokens: its GPU part starts at layer 0";
    for (int l = l0; !why && l < l1; l++)
        if (config_kv_source(cfg, l) < l0)
            why = "a layer of the range reads the KV of a layer before it (Gemma 4's shared KV)";
    for (int l = l0; !why && tp && l < l1; l++) {
        if (device_moe(mc, NULL, l)) why = "tensor parallel does not split routed experts yet";
        else if ((w->rms_post_att_weight && w->rms_post_att_weight[l]) ||
                 (w->rms_post_ffn_weight && w->rms_post_ffn_weight[l]))
            why = "tensor parallel does not take Gemma's post-norms yet";
    }
    if (why) {
        if (err && err_cap) snprintf(err, err_cap, "%s", why);
        return NULL;
    }
    CuModel *m = (CuModel *)calloc(1, sizeof(*m));
    if (!m) return NULL;
    s_bf16_sat = 0;
    m->dev = d; m->cfg = cfg; m->w = w; m->host = host;
    /* The split's prompt steps stream the host layers' experts to the
     * device where its expert kernels run them (st_setup sets what the
     * host's stream_rows becomes); else they run on the host. */
    const int stream = st_wanted(cfg, w, mc, l0, l1, host, tp ? tp->n : 1);
    if (host && host->stream_rows && !stream) *host->stream_rows = 0;
    m->st_ok = stream;
    m->n_slots = n_slots; m->max_seq = max_seq; m->max_rows = max_rows;
    m->max_blocks = (max_seq + CU_KV_BS - 1) / CU_KV_BS;
    m->paged = kv_blocks && kv_blocks[0] > 0;
    m->n_kv_blocks = m->paged ? kv_blocks[0] : n_slots * m->max_blocks;
    m->dim = cfg->dim; m->hidden = cfg->hidden_dim; m->nq = cfg->n_heads; m->nk = cfg->n_kv_heads;
    m->hd = head_width(cfg, mc); m->vocab = cfg->vocab_size;
    if (mc && mc->has_mla) {
        m->nk = 1;   /* one latent row a position (head_width) */
        m->mla = 1;
        m->mla_lora = mc->kv_lora_rank; m->mla_rope = mc->qk_rope_head_dim;
        m->mla_nope = mc->qk_nope_head_dim; m->mla_v = mc->v_head_dim;
        m->mla_ql = mc->q_lora_rank > 0 ? mc->q_lora_rank : 0;
        m->mla_scale = mla_kq_scale(cfg, mc);
    }
    m->full_qd = m->hd * m->nq; m->full_hidden = m->hidden;
    for (int l = l0; l < l1; l++)
        if ((stream || !(host && host->layers[l])) && device_moe(mc, NULL, l)) {
            m->ne = mc->num_experts; m->top_k = mc->num_experts_per_tok;
            m->ehid = mc->expert_hidden_dim;
            m->moe_gating = mc->expert_gating_func == MOE_GATING_SIGMOID ? 1
                            : mc->expert_gating_func == MOE_GATING_SOFTMAX_WEIGHT ? 2 : 0;
            m->moe_norm = mc->expert_weights_norm != 0;
            m->moe_scale = mc->expert_weights_scale;
            m->moe_grp = mc->n_expert_groups > 1 ? mc->n_expert_groups : 0;
            m->moe_grp_used = mc->n_group_used;
            break;
        }
    m->tp_n = 1;
    if (tp) {
        /* KV heads split over the ranks, each rank the query heads of its
         * KV heads (GQA groups stay whole), FFN rows in units of 32. */
        const TpShape sh = tp_shape(cfg, tp->rank, tp->n);
        m->tp_rank = tp->rank; m->tp_n = tp->n; m->tp_hbuf = tp->hbuf; m->tp_flags = tp->flags;
        m->q0 = sh.q0; m->nq = sh.nq; m->k0 = sh.k0; m->nk = sh.nk;
        m->f0 = sh.f0; m->hidden = sh.hid;
        m->tp_budget = 30LL * 1000000000LL;
    }
    m->kv_dim = m->hd * m->nk; m->qd = m->hd * m->nq;
    m->pos_elems = m->kv_dim * kv_layers(mc, l0, l1);
    if (mc && mc->has_linear_attn) {
        m->q35 = mc->q35_block_heads ? 2 : 1;
        m->nkh = mc->ssm_group_count; m->nv = mc->ssm_time_step_rank;
        m->ss = mc->ssm_state_size; m->ck = mc->ssm_conv_kernel;
        m->vd = mc->ssm_inner_size; m->conv = 2 * m->nkh * m->ss + m->vd;
    }
    m->n_kvl = kv_layers(mc, l0, l1);
    m->n_lin = m->q35 ? l1 - l0 - m->n_kvl : 0;
    for (int l = l0; mc && mc->sconv_layers && l < l1; l++) m->n_sc += moe_layer_is_sconv(mc, l);
    if (m->n_sc > 0) m->sc_k = w->nemo->conv_len;
    m->rb_cap = rb_cap_rows(n_slots, max_rows);
    m->ple = -1;
    if (w->q4) {
        m->q4 = w->q4;
        m->q4_hc = w->q4->hc; m->lr = w->q4->low_rank; m->wide = m->q4_hc * m->dim;
        m->ple = w->q4->ple_layer;
        m->ple_w = m->ple >= 0 ? w->q4->n_heads * w->q4->row_dim : 0;
        m->qsa_layers = w->q4->qsa ? qsa_layer_count(mc, l0, l1) : 0;
        if (m->qsa_layers > 0) {
            m->qsa_d = mc->qsa_dim; m->qsa_h = mc->qsa_heads; m->qsa_ratio = mc->qsa_ratio;
            m->qsa_top = mc->qsa_top_k / mc->qsa_ratio;
            m->qsa_stride = mc->qsa_top_k + mc->qsa_ratio - 1;
            m->qsa_rot = mc->attn_rope_dim;
        }
    }
    m->kv_q8 = cu_kv_q8(m->hd);
    if (!tp) {
        /* Per-layer shapes (Gemma 4; tensor parallel refuses its post-norms): the scratch
         * takes the widest layer's, the KV every layer's own (part_shape). */
        const PartShape ps = part_shape(cfg, mc, l0, l1);
        m->hd = ps.hd; m->kv_dim = ps.kvd; m->qd = m->hd * m->nq; m->full_qd = m->qd;
        m->pos_elems = (int)ps.pos_elems;
        m->kv_q8 = cu_kv_q8(ps.q8_hd);
        for (int l = l0; l < l1; l++)
            m->mixed |= layer_hd(cfg, mc, l) != m->hd || layer_nk(cfg, mc, l) != m->nk;
        /* Sliding blocks when the host asks for them and the part has both kinds of layer:
         * the full blocks then hold the other layers' elements only. */
        m->swa = m->paged && !m->mla && kv_blocks[1] > 0 && ps.pos_elems_swa > 0 &&
                 ps.pos_elems_swa < ps.pos_elems;
        if (m->swa) {
            m->n_kv_blocks_swa = kv_blocks[1];
            m->pos_elems_swa = (int)ps.pos_elems_swa;
            m->pos_elems -= m->pos_elems_swa;
        }
    }
    if (w->dflash) m->kv_q8 = 0;   /* a draft's KV is F16 (draft_kv_bytes_per_pos) */
    m->l0 = l0; m->n_layers = l1 - l0; m->first = l0 == 0;
    m->g4_pw = cfg->ple_dim > 0 ? cfg->n_layers * cfg->ple_dim : 0;   /* a first part's */
    m->last = l1 == cfg->n_layers && m->tp_rank == 0;
    m->head = l1 == cfg->n_layers;
    {
        const TpVocab tv = tp_vocab(w, cfg->vocab_size, m->tp_rank, m->tp_n);
        m->cls_v0 = tv.v0;
        m->cls_vn = tv.vn;
    }
    m->gemm_rows = CU_GEMM_ROWS;
    if (getenv("DAVROS_CU_GEMM_ROWS")) m->gemm_rows = atoi(getenv("DAVROS_CU_GEMM_ROWS"));   /* tuning */
    if (m->gemm_rows < 1) m->gemm_rows = CU_GEMM_ROWS;
    m->kq_off = getenv("DAVROS_CU_KQ") && atoi(getenv("DAVROS_CU_KQ")) == 0;
    m->graphs_on = 1;
    m->q8_act = !getenv("DAVROS_CU_Q8_F32");   /* tuning: F32 activations for the integer GEMVs */
    m->attn_rows_min = getenv("DAVROS_CU_ATTN_ROWS") ? atoi(getenv("DAVROS_CU_ATTN_ROWS")) : CU_ATTN_ROWS_MIN;
    cudaSetDevice(d->index);
    m->L = (CuLayer *)calloc((size_t)m->n_layers, sizeof(CuLayer));
    if (!m->L) FAIL("out of memory");
    size_t tmp_max = 0;   /* wtmp: make_f16_copies sizes it from the copies it made */
    m->arena_cap = part_layout(cfg, w, mc, l0, l1, n_slots, max_seq, max_rows, m->tp_rank, m->tp_n,
                               host, stream, &tmp_max);
    if (m->arena_cap == 0) FAIL("a projection weight this module cannot size");
    if (cudaMalloc((void **)&m->arena, m->arena_cap) != cudaSuccess) {
        m->arena = NULL;
        (void)cudaGetLastError();
        FAIL("out of device memory uploading the weights");
    }
    m->device_bytes = alloc_cost(m->arena_cap);
    for (int i = 0, nl = 0, nq_ = 0, ns_ = 0; i < m->n_layers; i++) {
        CuLayer *y = &m->L[i];
        y->lin = m->q35 && !q35_layer_is_full_attn(mc, l0 + i);
        if (y->lin) y->li = nl++;
        y->sc = moe_layer_is_sconv(mc, l0 + i);
        if (y->sc) y->si = ns_++;
        y->qsa = m->qsa_layers > 0 && !y->lin;
        if (y->qsa) y->qi = nq_++;
        if (upload_layer(m, y, mc, l0 + i) != 0) FAIL("out of device memory uploading the weights");
    }
    if (m->q4 && upload_q4(m) != 0) FAIL("out of device memory uploading the weights");
    if (w->dflash) {
        /* A DFlash draft's fc and its norm (part_layout counts them after the layers). */
        const struct DflashWeights *df = w->dflash;
        if (upload_weight(m, &m->dfc, df->fc, df->fc_type, df->n_taps * df->target_dim,
                          m->dim) != 0 ||
            !(m->dfc_norm = (float *)dev_upload(m, df->fc_norm, (size_t)m->dim * 4)))
            FAIL("out of device memory uploading the draft's input projection");
    }
    if (m->g4_pw > 0 && upload_g4_ple(m) != 0)
        FAIL("out of device memory uploading the per-layer embedding projection");
    if (m->head) {
        /* Qwen4 has no output norm: the head's mixer is it (record_out). */
        if (!m->q4) m->rms_final = (float *)dev_upload(m, w->rms_final_weight, (size_t)m->dim * 4);
        if ((!m->q4 && !m->rms_final) || (!w->dflash && upload_cls(m) != 0))
            FAIL("out of device memory uploading the classifier");
    }
    rope_setup(m, cfg, mc);
    float *fr = (float *)malloc((size_t)(m->rope.rot / 2) * sizeof(float));
    if (!fr) FAIL("out of memory");
    /* LongRoPE (Phi-3): the long factors when the model's context (Config.seq_len, which sizes
     * the CPU's states) passes the original one, the short ones (rope_freq_factors) otherwise,
     * as qwen3moe_run_state.c's table, whatever context the part was fitted to. */
    const float *ff = cfg->rope_factors_long && cfg->seq_len > cfg->rope_orig_ctx_len
                          ? cfg->rope_factors_long : cfg->rope_freq_factors;
    g_host->rope_freqs(fr, m->rope.rot, cfg->rope_theta, ff, cfg->rope_n_freq_factors);
    m->freq = (float *)dev_upload(m, fr, (size_t)(m->rope.rot / 2) * 4);
    free(fr);
    /* Qwen4's indexer rotates its queries and pooled keys with the attention's
     * table (the CPU's q35_rope_freq over attn_rope_dim). */
    m->qsa_freq = m->freq;
    if (m->qsa_layers > 0 && m->qsa_rot != m->rope.rot) FAIL("an indexer rotary width the "
                                                            "attention's table does not cover");
    if (w->rope_freq_swa) {
        m->freq_swa = (float *)dev_upload(m, w->rope_freq_swa,
                                          (size_t)(swa_width(cfg, mc) / 2) * 4);
        if (!m->freq_swa) FAIL("out of device memory (RoPE table)");
    }
    m->weight_bytes = m->arena_used;
    if (!m->freq || alloc_buffers(m) != 0) FAIL("out of device memory (KV cache or scratch)");
    /* Before the copies, which take half of what is left: the set's
     * buffer is counted in the part's fixed bytes (part_layout). */
    if (stream) *host->stream_rows = st_setup(m, mc);
    hc_setup(m, mc);
    sx_setup(m, mc);
    m->bf16_sat = s_bf16_sat;   /* the draft's model_create counts its own */
    /* A draft after the copies, which leave its bytes free: so the model gets the copies it
     * gets without one (the draft's bytes are in the room the host fitted the context to). */
    make_f16_copies(m, draft ? cu_model_draft_bytes(draft->cfg, draft->w, draft->mc, n_slots,
                                                    max_seq, max_rows) : 0);
    if (draft && draft_attach(m, draft, err, err_cap) != 0) {
        cu_model_free(m);
        return NULL;
    }
#if !defined(DAVROS_HIP)
    lt_plans(m);
#endif
    if (cudaDeviceSynchronize() != cudaSuccess) FAIL("a " CU_API " error while uploading the model");
    /* The total is DvBackendOps.part_memory (device_setup's [GPU] line);
     * this says what it holds. */
    printf("[GPU] %s, layers %d-%d: weights %.2f GB, F16 copies for cuBLAS %.2f of %.2f GB, "
           "%s KV and scratch %.2f GB\n", d->name, l0, l1 - 1, (double)m->weight_bytes / 1e9,
           (double)m->copies_bytes / 1e9, (double)m->copies_want / 1e9, m->kv_q8 ? "8-bit" : "F16",
           (double)(m->device_bytes - m->weight_bytes - m->copies_bytes) / 1e9);
    if (!draft) m->bf16_sat = s_bf16_sat;
    if (m->bf16_sat)
        fprintf(stderr, "[GPU] %zu BF16 weights past F16's range saturated to +-65504\n",
                m->bf16_sat);
    if (!m->kv_q8 && g_host && g_host->kv_type && g_host->kv_type() != 0 && m->hd % 32)
        fprintf(stderr, "[GPU] 8-bit KV needs a head width that is a multiple of 32 "
                "(this model: %d): F16 KV\n", m->hd);
    atomic_store(&d->busy_ns, 0);
    atomic_store(&d->steps, 0);
    d->have_prev = 0;
    return m;
}

size_t cu_model_device_bytes(const CuModel *m) { return m ? m->device_bytes : 0; }

unsigned long long cu_model_hc_device_picks(const CuModel *m) { return m ? m->hc_dev : 0; }
unsigned long long cu_model_st_gathered(const CuModel *m) { return m ? m->st_gathered : 0; }
unsigned long long cu_model_st_copied(const CuModel *m) { return m ? m->st_copied : 0; }
unsigned long long cu_model_seg_polled(const CuModel *m) { return m ? m->seg_polled : 0; }
unsigned long long cu_model_sx_picks(const CuModel *m) { return m ? m->sx_picks : 0; }
size_t cu_model_arena_unused(const CuModel *m) { return m ? m->arena_cap - m->arena_used : 0; }
int cu_model_small_allocs(const CuModel *m) { return m ? m->small_allocs : 0; }

void cu_model_memory(const CuModel *m, size_t *weights, size_t *copies, size_t *copies_want) {
    *weights = m ? m->weight_bytes : 0;
    *copies = m ? m->copies_bytes : 0;
    *copies_want = m ? m->copies_want : 0;
}

/* Qwen4's indexer layers among [l0, l1): the full layers where the model
 * has an indexer (mc->qsa_ratio set: the loader gives every full layer one,
 * as the CPU's kv_strategy counts them), else 0. */
static int qsa_layer_count(const MoEConfig *mc, int l0, int l1) {
    if (!mc || mc->qsa_ratio <= 0 || !mc->has_linear_attn) return 0;
    int n = 0;
    for (int l = l0; l < l1; l++) n += q35_layer_is_full_attn(mc, l);
    return n;
}

/* The bytes a position adds to a part's indexer keys: a raw key, and a
 * pooled key per ratio positions, a layer (alloc_buffers' qsa_raw and
 * qsa_pool, whose one block more a slot is in fixed_bytes). */
static size_t qsa_bytes_per_pos(const MoEConfig *mc, int layers) {
    if (layers == 0) return 0;
    const size_t key = (size_t)mc->qsa_dim * 4;
    return (size_t)layers * (key + (key + (size_t)mc->qsa_ratio - 1) / (size_t)mc->qsa_ratio);
}

size_t cu_model_kv_bytes_per_pos(const Config *cfg, const MoEConfig *mc, int l0, int l1) {
    if (!cfg || l0 < 0 || l1 <= l0) return 0;
    const PartShape ps = part_shape(cfg, mc, l0, l1);
    /* K and V a position, or MLA's one row that is both (record_mla). */
    const size_t copies = mc && mc->has_mla ? 1 : 2;
    return copies * ps.pos_elems * kv_sixteenths(ps.q8_hd) / 16 +
           qsa_bytes_per_pos(mc, qsa_layer_count(mc, l0, l1));
}

size_t cu_model_kv_bytes_per_pos_swa(const Config *cfg, const MoEConfig *mc, int l0, int l1) {
    if (!cfg || l0 < 0 || l1 <= l0 || (mc && mc->has_mla)) return 0;
    const PartShape ps = part_shape(cfg, mc, l0, l1);
    if (ps.pos_elems_swa == 0 || ps.pos_elems_swa == ps.pos_elems) return 0;
    return 2 * ps.pos_elems_swa * kv_sixteenths(ps.q8_hd) / 16;
}

/* A projection's device bytes as upload_weight_tr stores it (0 for a type
 * this module does not take, or a trellis matrix it cannot factor). */
static size_t weight_bytes(const void *src, int t, int n, int d) {
    const int wt = map_type(t);
    if (wt < 0) return 0;
    if (wt != CU_WT_TR) return plain_bytes(wt, n, d);
    CuTr tr;
    memset(&tr, 0, sizeof(tr));
    return tr_layout(&tr, (const TrMatrix *)src);
}

/* A per-layer embedding tail weight's bytes as upload_tail_w stores it. */
static size_t tail_bytes(const void *src, int t, int n, int d) {
    return t == WEIGHT_TYPE_F32 ? (size_t)n * (size_t)d * 4 : weight_bytes(src, t, n, d);
}

/* The classifier's bytes as upload_cls stores it. */
static size_t cls_bytes(const TransformerWeights *w, int dim, int vocab) {
    switch (cls_type(w)) {
    case WEIGHT_TYPE_Q8_0: return plain_bytes(CU_WT_Q8_0, dim, vocab);
    case WEIGHT_TYPE_Q6K: return plain_bytes(CU_WT_Q6K, dim, vocab);
    case WEIGHT_TYPE_Q4K: return plain_bytes(CU_WT_Q4K, dim, vocab);
    default: return plain_bytes(CU_WT_F16, dim, vocab);
    }
}

/* The device bytes of projection i of layer l (loader type *t) as rank r
 * of n stores it (tp_slice_bytes for a share), the input width its F16
 * copy and wtmp cover, *n_out x *d_out, and in *t the type it is stored
 * as (tp_slice_type). */
static size_t proj_bytes(int i, const void *src, int *t, int n, int d, const TpShape *sh, int hd,
                         int tp_n, int *n_out, int *d_out) {
    *n_out = n;
    *d_out = d;
    if (tp_n <= 1) return weight_bytes(src, *t, n, d);
    int cols = i == 3 || i == 5, dj = 0, c0 = 0, cn = 0;
    switch (i) {
    case 0: dj = sh->nq * hd; break;
    case 1: case 2: dj = sh->nk * hd; break;
    case 3: c0 = sh->q0 * hd; cn = sh->nq * hd; break;
    case 4: case 6: dj = sh->hid; break;
    default: c0 = sh->f0; cn = sh->hid; break;
    }
    if (cols) *n_out = cn;
    else *d_out = dj;
    const size_t b = tp_slice_bytes(*t, n, d, cols, dj, c0, cn);
    *t = tp_slice_type(*t, cols, c0, cn);
    return b;
}

/* upload_shared's pieces of layer l onto *off (rounded as dev_take
 * rounds them), its widest dequant scratch into *tmp; 0 when a type has no
 * device layout. */
static int shared_pieces(const TransformerWeights *w, const MoEConfig *mc, int l, size_t dim,
                         size_t *tmp, size_t *off) {
    const int s = mc->shared_expert_hidden_dim;
    const int st[3] = { shared_type(w->shared_w1_type_per_layer[l]),
                        shared_type(w->shared_w3_type_per_layer[l]),
                        shared_type(w->shared_w2_type_per_layer[l]) };
    for (int i = 0; i < 3; i++) {
        const int wt = st[i] == WEIGHT_TYPE_F32 ? CU_WT_F32 : map_type(st[i]);
        const int pn = i == 2 ? s : (int)dim, pd = i == 2 ? (int)dim : s;
        if (wt < 0) return 0;
        *off += arena_round(wt == CU_WT_F32 ? (size_t)pn * pd * 4 : plain_bytes(wt, pn, pd));
        if (wt != CU_WT_F16 && (size_t)pn * (size_t)pd * 2 > *tmp)
            *tmp = (size_t)pn * (size_t)pd * 2;
    }
    if (w->moe_shared_gate && w->moe_shared_gate[l]) *off += arena_round(dim * 4);
    return 1;
}

/* The bytes of rank r of n's arena for layers [l0, l1) (n 1: a whole
 * part): every piece model_create takes from it, each rounded as
 * dev_take rounds it, in upload_layer's, the head's and alloc_buffers'
 * order; *tmp the dequant scratch (wtmp) at its largest, an allocation of
 * its own. hf (NULL: none) is the MoE split's host FFN: its layers are the
 * ones whose FFN the host runs, which upload only their attention
 * projections (and the shared expert, when streamed or sx_wanted). 0 for a
 * bad range or a weight it cannot size. */
static size_t part_layout(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                          int l0, int l1, int n_slots, int max_seq, int max_rows, int rank, int n,
                          const DvHostFfn *hf, int stream, size_t *tmp) {
    const unsigned char *host = hf ? hf->layers : NULL;
    *tmp = 0;
    if (!cfg || !w || l0 < 0 || l1 <= l0 || l1 > cfg->n_layers || max_seq < 1 || max_rows < 1 ||
        n < 1 || rank < 0 || rank >= n)
        return 0;
    const TpShape sh = tp_shape(cfg, rank, n);
    /* A whole part's scratch takes its widest layer's shape (part_shape; Gemma 4). */
    const PartShape ps = part_shape(cfg, mc, l0, l1);
    const size_t dim = (size_t)cfg->dim, R = (size_t)max_rows;
    const size_t hd = n > 1 ? (size_t)head_width(cfg, mc) : (size_t)ps.hd;
    const size_t fhid = (size_t)cfg->hidden_dim;
    const size_t kvd = n > 1 ? hd * (size_t)sh.nk : (size_t)ps.kvd, qd = hd * (size_t)sh.nq;
    const size_t hid = (size_t)sh.hid;
    const int head = l1 == cfg->n_layers;
    const TpVocab tv = tp_vocab(w, cfg->vocab_size, rank, n);
    size_t total = 0, tr_wide = 0;
#define PIECE(bytes) (total += arena_round(bytes))
    /* Step 1: the layers, as upload_layer (upload_proj's shares): a Gated
     * DeltaNet layer's projections and vectors (upload_linear) first. */
    const int q35 = mc && mc->has_linear_attn;
    const size_t q35vd = q35 ? (size_t)mc->ssm_inner_size : 0;
    const size_t q35nv = q35 ? (size_t)mc->ssm_time_step_rank : 0;
    const size_t q35conv = q35 ? 2 * (size_t)mc->ssm_group_count * (size_t)mc->ssm_state_size +
                                     q35vd : 0;
    for (int l = l0; l < l1; l++) {
        const void *src[7] = { w->wq[l], w->wk[l], w->wv[l], w->wo[l], w->w1[l], w->w2[l],
                               w->w3[l] };
        const int ty[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l],
                            w->w1_type[l], w->w2_type[l], w->w3_type[l] };
        /* The layer's own Q and K/V widths (a rank's model is uniform: tp refuses Gemma 4);
         * Qwen3.5's wq gives [Q | gate], twice the query width. */
        const int lhd = n > 1 ? head_width(cfg, mc) : layer_hd(cfg, mc, l);
        const int fqd = lhd * cfg->n_heads, fkvd = lhd * (n > 1 ? cfg->n_kv_heads
                                                                 : layer_nk(cfg, mc, l));
        const int lh = w->ffn_dim ? w->ffn_dim[l] : (int)fhid;   /* Gemma 4's differ */
        const int nn[7] = { (int)dim, (int)dim, (int)dim, fqd, (int)dim, lh, (int)dim };
        const int dd[7] = { q35 ? 2 * fqd : fqd, fkvd, fkvd, (int)dim, lh, (int)dim, lh };
        const int shared_kv = config_kv_source(cfg, l) != l;   /* no K or V of its own */
        const int moe_l = !(host && host[l]) && device_moe(mc, NULL, l);
        const int np = (host && host[l]) || (moe_l && !g4_moe(w)) ? 4 : 7;
        const int lin = q35 && !q35_layer_is_full_attn(mc, l);
        if (lin) {
            const int ln[5] = { (int)dim, (int)dim, (int)dim, (int)dim, (int)q35vd };
            const int ld[5] = { (int)q35conv, (int)q35vd, (int)q35nv, (int)q35nv, (int)dim };
            const void *ls[5] = { w->q35_ssm_qkv[l], w->q35_ssm_gate[l], w->q35_ssm_alpha[l],
                                  w->q35_ssm_beta[l], w->q35_ssm_out[l] };
            for (int k = 0; k < 5; k++) {
                const size_t b = tail_bytes(ls[k], w->q35_ssm_type[k][l], ln[k], ld[k]);
                if (b == 0) return 0;
                PIECE(b);
                const size_t h = (size_t)ln[k] * (size_t)ld[k] * 2;
                if (map_type(w->q35_ssm_type[k][l]) != CU_WT_F16 && h > *tmp) *tmp = h;
            }
            PIECE(q35conv * (size_t)mc->ssm_conv_kernel * 4);
            PIECE(q35nv * 4);
            PIECE(q35nv * 4);
            PIECE((size_t)mc->ssm_state_size * 4);
        }
        if (moe_layer_is_sconv(mc, l)) {   /* upload_sconv, in its order */
            const NemoShortConv *C = &w->nemo->layers[l].conv;
            const int st[2] = { C->in_type, C->out_type }, sd[2] = { 3 * (int)dim, (int)dim };
            const void *ss[2] = { C->in_proj, C->out_proj };
            for (int k = 0; k < 2; k++) {
                const size_t b = weight_bytes(ss[k], st[k], (int)dim, sd[k]);
                if (b == 0) return 0;
                PIECE(b);
                const size_t h = dim * (size_t)sd[k] * 2;
                if (map_type(st[k]) != CU_WT_F16 && h > *tmp) *tmp = h;
            }
            PIECE(dim * (size_t)w->nemo->conv_len * 4);
        }
        if (mc && mc->has_mla) {   /* upload_mla, in its order */
            const int nq = cfg->n_heads, lora = mc->kv_lora_rank, rope = mc->qk_rope_head_dim;
            const int nope = mc->qk_nope_head_dim, vd = mc->v_head_dim;
            const int ql = mc->q_lora_rank > 0 ? mc->q_lora_rank : 0, qw = nope + rope;
            const void *ms[4] = { ql > 0 ? (const void *)w->mla_wq_a[l]
                                         : (const void *)w->mla_wq[l],
                                  ql > 0 ? (const void *)w->mla_wq_b[l] : NULL,
                                  w->mla_wkv_a[l], w->wo[l] };
            const int mt[4] = { ql > 0 ? w->mla_wq_a_type[l] : w->mla_wq_type[l],
                                ql > 0 ? w->mla_wq_b_type[l] : 0, w->mla_wkv_a_type[l],
                                w->wo_type[l] };
            const int mn[4] = { (int)dim, ql, (int)dim, nq * vd };
            const int md[4] = { ql > 0 ? ql : nq * qw, nq * qw, lora + rope, (int)dim };
            for (int k = 0; k < 4; k++) {
                if (!ms[k]) continue;
                const size_t b = weight_bytes(ms[k], mt[k], mn[k], md[k]);
                if (b == 0) return 0;
                PIECE(b);
                const size_t h = (size_t)mn[k] * (size_t)md[k] * 2;
                if (map_type(mt[k]) != CU_WT_F16 && h > *tmp) *tmp = h;
            }
            if (ql > 0) PIECE((size_t)ql * 4);
            PIECE((size_t)lora * 4);
            const int kt = mla_stack_type(w->mla_wk_b_type[l]);
            const int vt = mla_stack_type(w->mla_wv_b_type[l]);
            if (kt < 0 || vt < 0) return 0;
            PIECE((size_t)nq * plain_bytes(kt, nope, lora));
            PIECE((size_t)nq * plain_bytes(vt, lora, vd));
        }
        for (int i = lin || moe_layer_is_sconv(mc, l) || (mc && mc->has_mla) ? 4 : 0; i < np;
             i++) {
            if (!src[i] || (shared_kv && (i == 1 || i == 2))) continue;   /* V from K (Gemma 4) */
            int pn, pd, ts = ty[i];
            size_t b = proj_bytes(i, src[i], &ts, nn[i], dd[i], &sh, (int)hd, n, &pn, &pd);
            if (b == 0) return 0;
            PIECE(b);
            const int wt = map_type(ts);
            size_t h = (size_t)pn * (size_t)pd * 2;
            if (wt != CU_WT_F16 && h > *tmp) *tmp = h;
            if (wt == CU_WT_TR && (size_t)pn > tr_wide) tr_wide = (size_t)pn;
        }
        if (moe_l) {   /* upload_moe: the router, then gate, up and down of every expert */
            const size_t ne = (size_t)mc->num_experts, eh = (size_t)mc->expert_hidden_dim;
            const int a = expert_type(w->expert_w13_quant_per_layer[l]);
            const int c = expert_type(w->expert_w2_quant_per_layer[l]);
            if (a < 0 || c < 0) return 0;
            PIECE(ne * dim * 4);
            PIECE(ne * plain_bytes(a, (int)dim, (int)eh));
            PIECE(ne * plain_bytes(a, (int)dim, (int)eh));
            PIECE(ne * plain_bytes(c, (int)eh, (int)dim));
            if (w->moe_gate_b && w->moe_gate_b[l]) PIECE(ne * 4);
            if (w->moe_probs_b && w->moe_probs_b[l]) PIECE(ne * 4);
            if (w->moe_b1 && w->moe_b1[l]) PIECE(ne * eh * 4);
            if (w->moe_b3 && w->moe_b3[l]) PIECE(ne * eh * 4);
            if (w->moe_b2 && w->moe_b2[l]) PIECE(ne * dim * 4);
            if (has_shared(w, mc, l) && !shared_pieces(w, mc, l, dim, tmp, &total)) return 0;
            if (g4_moe(w)) {   /* upload_moe's Gemma 4 scales and norms */
                PIECE(dim * 4);
                PIECE(ne * 4);
                for (int k = 0; k < 3; k++) PIECE(dim * 4);
            }
        }
        /* upload_layer's resident shared expert of a streamed host layer, or of
         * one whose shared expert runs here with the host's bits. */
        if (host && host[l] && (stream || sx_wanted(w, mc, l, hf)) && has_shared(w, mc, l) &&
            !shared_pieces(w, mc, l, dim, tmp, &total))
            return 0;
        if (!w->q4) {
            PIECE(dim * 4);
            PIECE(dim * 4);
        }
        if (w->bq && w->bq[l]) {
            PIECE(qd * 4);
            PIECE(kvd * 4);
            PIECE(kvd * 4);
        }
        if (qk_norm_w(w, mc, l, 0) && qk_norm_w(w, mc, l, 1)) {
            PIECE((size_t)lhd * 4);
            PIECE((size_t)lhd * 4);
        }
        if (w->bo && w->bo[l]) PIECE(dim * 4);
        if (w->attn_sinks && w->attn_sinks[l]) PIECE((size_t)sh.nq * 4);
        if (w->rms_post_att_weight && w->rms_post_att_weight[l]) PIECE(dim * 4);
        if (w->rms_post_ffn_weight && w->rms_post_ffn_weight[l]) PIECE(dim * 4);
        if (cfg->ple_dim > 0) {   /* upload_layer's per-layer embedding tail */
            const Gemma4Weights *g4 = w->g4;
            const int pd = cfg->ple_dim;
            const size_t bg = tail_bytes(g4->gate[l], g4->gate_type[l], (int)dim, pd);
            const size_t bp = tail_bytes(g4->proj[l], g4->proj_type[l], pd, (int)dim);
            if (bg == 0 || bp == 0) return 0;
            PIECE(bg);
            PIECE(bp);
            PIECE(dim * 4);
            if (g4->gate_type[l] != WEIGHT_TYPE_F32 && map_type(g4->gate_type[l]) != CU_WT_F16 &&
                dim * (size_t)pd * 2 > *tmp)
                *tmp = dim * (size_t)pd * 2;
        }
    }
    /* Qwen4's mixers and n-gram embedding (upload_q4); a Qwen4 part holds
     * every layer, so l0 0 and l1 n_layers here. */
    const Qwen4Weights *q4 = w->q4;
    const size_t q4w = q4 ? (size_t)q4->hc * dim : 0, q4lr = q4 ? (size_t)q4->low_rank : 0;
    const size_t ple_w = q4 && q4->ple_layer >= 0 ? (size_t)q4->n_heads * q4->row_dim : 0;
    for (int i = 0; q4 && i <= 2 * (l1 - l0); i++) {
        const Qwen4Mixer *x = i == 2 * (l1 - l0) ? &q4->head : i % 2 ? &q4->ffn[l0 + i / 2]
                                                                       : &q4->attn[l0 + i / 2];
        const size_t nd = q4lr + (i == 2 * (l1 - l0) ? 0 : (size_t)q4->hc);
        const size_t bd = weight_bytes(x->down, x->down_type, (int)q4w, (int)nd);
        const size_t bu = weight_bytes(x->up, x->up_type, (int)q4lr, (int)q4w);
        if (bd == 0 || bu == 0) return 0;
        PIECE(q4w * 4);
        PIECE(bd);
        PIECE(bu);
        if (map_type(x->down_type) != CU_WT_F16 && q4w * nd * 2 > *tmp) *tmp = q4w * nd * 2;
        if (map_type(x->up_type) != CU_WT_F16 && q4w * q4lr * 2 > *tmp) *tmp = q4w * q4lr * 2;
    }
    for (int l = l0; q4 && q4->qsa && l < l1; l++) {
        if (qsa_layer_count(mc, l, l + 1) == 0) continue;
        const Qwen4Indexer *ix = &q4->qsa[l];
        const int qd_ = mc->qsa_dim, qh = mc->qsa_heads;
        const size_t bk = weight_bytes(ix->k_proj, ix->k_type, (int)dim, qd_);
        const size_t bq = weight_bytes(ix->q_proj, ix->q_type, (int)dim, qh * qd_);
        if (bk == 0 || bq == 0) return 0;
        PIECE(bk);
        PIECE(bq);
        if (map_type(ix->k_type) != CU_WT_F16 && dim * qd_ * 2 > *tmp) *tmp = dim * qd_ * 2;
        if (map_type(ix->q_type) != CU_WT_F16 && dim * qh * qd_ * 2 > *tmp)
            *tmp = dim * qh * qd_ * 2;
        PIECE((size_t)qd_ * 4);
        PIECE((size_t)qd_ * 4);
    }
    if (ple_w) {
        const size_t bk = weight_bytes(q4->key, q4->key_type, (int)ple_w, (int)q4w);
        const size_t bv = weight_bytes(q4->value, q4->value_type, (int)ple_w, (int)dim);
        if (bk == 0 || bv == 0) return 0;
        PIECE(bk);
        PIECE(bv);
        if (map_type(q4->key_type) != CU_WT_F16 && q4w * ple_w * 2 > *tmp) *tmp = q4w * ple_w * 2;
        if (map_type(q4->value_type) != CU_WT_F16 && dim * ple_w * 2 > *tmp) *tmp = dim * ple_w * 2;
        for (int k = 0; k < 3; k++) PIECE(q4w * 4);
        PIECE(q4w * (size_t)q4->conv_k * 4);
    }
    if (cfg->ple_dim > 0 && l0 == 0) {   /* upload_g4_ple: the projection, its norm */
        const Gemma4Weights *g4 = w->g4;
        const size_t pw = (size_t)cfg->n_layers * cfg->ple_dim;
        const size_t bm = tail_bytes(g4->model_proj[0], g4->model_proj_type[0], (int)dim,
                                     (int)pw);
        if (bm == 0) return 0;
        PIECE(bm);
        PIECE((size_t)cfg->ple_dim * 4);
        if (g4->model_proj_type[0] != WEIGHT_TYPE_F32 &&
            map_type(g4->model_proj_type[0]) != CU_WT_F16 && dim * pw * 2 > *tmp)
            *tmp = dim * pw * 2;
    }
    /* Step 2: the head and the RoPE table. A DFlash draft's head is its target's (lent by
     * cu_model_create_draft); it has its fc and fc's norm, and the context rows' taps and
     * lists instead. */
    if (w->dflash) {
        const struct DflashWeights *df = w->dflash;
        const size_t fb = weight_bytes(df->fc, df->fc_type, df->n_taps * df->target_dim,
                                       (int)dim);
        if (fb == 0) return 0;
        PIECE(fb);
        PIECE(dim * 4);
        PIECE(R * (size_t)df->n_taps * (size_t)df->target_dim * 4);
        PIECE(4 * R * 4);
    }
    if (head) {
        if (!q4) PIECE(dim * 4);
        if (!w->dflash) PIECE(cls_bytes(w, (int)dim, tv.vn));
    }
    PIECE(rope_rot(cfg, mc, head_width(cfg, mc)) / 2 * 4);
    if (w->rope_freq_swa) PIECE((size_t)swa_width(cfg, mc) / 2 * 4);
    /* Step 3: alloc_buffers' scratch (the KV is its own allocation). */
    size_t wide = hid > dim ? hid : dim;
    if (qd > wide) wide = qd;
    const size_t rows[8] = { R * dim, R * dim, R * qd, R * kvd, R * kvd, R * qd, R * hid, R * hid };
    for (int k = 0; k < 8; k++) PIECE(rows[k] * 4);
    if (mc && mc->sconv_layers) {   /* alloc_buffers' short-conv history and rows */
        size_t sc = 0;
        for (int l = l0; l < l1; l++) sc += (size_t)moe_layer_is_sconv(mc, l);
        PIECE((size_t)n_slots * sc * (size_t)(w->nemo->conv_len - 1) * dim * 4);
        PIECE(R * 3 * dim * 4);
        PIECE(R * dim * 4);
    }
    if (q35) {   /* alloc_buffers' state for its slots and the linear layers' scratch */
        const size_t ns = (size_t)n_slots * (size_t)(l1 - l0 - kv_layers(mc, l0, l1));
        const size_t ss = (size_t)mc->ssm_state_size;
        PIECE(ns * q35nv * ss * ss * 4);
        PIECE(ns * (size_t)(mc->ssm_conv_kernel - 1) * q35conv * 4);
        PIECE(R * q35conv * 4);
        PIECE(R * q35conv * 4);
        PIECE(R * q35vd * 4);
        PIECE(R * q35vd * 4);
        PIECE(R * q35nv * 4);
        PIECE(R * q35nv * 4);
        PIECE(R * 2 * qd * 4);
        if (!host && n == 1) {   /* alloc_buffers' draft undo: rb_bytes */
            size_t b[4];
            rb_bytes(b, n_slots, rb_cap_rows(n_slots, max_rows), l1 - l0 - kv_layers(mc, l0, l1),
                     (int)q35nv, (int)ss, mc->ssm_conv_kernel, (int)q35conv);
            PIECE(b[0]);
            PIECE(b[1]);
            PIECE(b[2]);
            PIECE(b[2]);
            PIECE(b[3]);
        }
    }
    if (mc && mc->has_mla) {   /* alloc_buffers' MLA rows, RoPE table, heads and their sort */
        const size_t nq = (size_t)cfg->n_heads, E = R * nq, lora = (size_t)mc->kv_lora_rank;
        const size_t rope = (size_t)mc->qk_rope_head_dim, nope = (size_t)mc->qk_nope_head_dim;
        PIECE(rope / 2 * 4);
        PIECE(E * (nope + rope) * 4);
        PIECE(E * nope * 4);
        PIECE(E * (lora + rope) * 4);
        PIECE(R * (lora + rope) * 4);
        PIECE(E * lora * 4);
        if (mc->q_lora_rank > 0) PIECE(R * (size_t)mc->q_lora_rank * 4);
        PIECE(E * 4);
        PIECE(E * 4);
        PIECE(E * 4);
        PIECE((nq + 1) * 4);
    }
    if (q4) {   /* alloc_buffers' streams, mixer scratch and n-gram rows and ring */
        const size_t q4w = (size_t)q4->hc * dim, hc = (size_t)q4->hc;
        PIECE(R * q4w * 4);
        PIECE(R * q4w * 4);
        PIECE(R * (q4lr + hc) * 4);
        PIECE(R * q4lr * 4);
        PIECE(R * q4w * 4);
        PIECE(R * hc * 4);
        if (ple_w) {
            const size_t kr = (size_t)(q4->conv_k - 1) * (size_t)q4->ngram + 1;
            PIECE(R * q4w * 4);
            PIECE(R * dim * 4);
            PIECE(R * q4w * 4);
            PIECE(R * q4w * 4);
            PIECE((size_t)n_slots * kr * q4w * 4);
            if (q35 && !host && n == 1)   /* the draft undo's ring copies and rows */
                PIECE(((size_t)n_slots * kr + (size_t)rb_cap_rows(n_slots, max_rows)) * q4w * 4);
        }
        if (qsa_layer_count(mc, l0, l1) > 0) {   /* alloc_buffers' indexer scratch */
            const size_t d = (size_t)mc->qsa_dim, nb = (size_t)max_seq / mc->qsa_ratio + 1;
            PIECE(R * d * 4);
            PIECE(R * (size_t)mc->qsa_heads * d * 4);
            PIECE(R * nb * 4);
            PIECE(R * (size_t)(mc->qsa_top_k + mc->qsa_ratio - 1) * 4);
            PIECE(R * 4);
        }
        if (q4w > wide) wide = q4w;
        if (ple_w > wide) wide = ple_w;
    }
    if (q35vd > wide) wide = q35vd;
    if (w->dflash) {
        const size_t fn = (size_t)w->dflash->n_taps * (size_t)w->dflash->target_dim;
        if (fn > wide) wide = fn;
    }
    PIECE(R * wide * 2);
    PIECE(R * wide + R * (wide / 32) * 4);
    if (head) PIECE(R * (size_t)tv.vn * 4 + R * 4);   /* the logits, then the greedy ids */
    if (head) PIECE((size_t)(1 + CU_MASK_MAX) * 4);   /* the greedy rows' EOS masks */
    if (tr_wide > 0) PIECE(R * tr_wide * 4);
    size_t chunk = ((size_t)max_seq + CU_ATTN_MAX_SPLIT - 1) / CU_ATTN_MAX_SPLIT;
    if (chunk < CU_ATTN_MIN_CHUNK) chunk = CU_ATTN_MIN_CHUNK;
    size_t split = ((size_t)max_seq + chunk - 1) / chunk;
    if (split > 1)
        PIECE((R < CU_GEMV_MAX_ROWS ? R : CU_GEMV_MAX_ROWS) * (size_t)sh.nq * split * (hd + 2) * 4);
    int moe_dev = 0;
    for (int l = l0; l < l1; l++)
        moe_dev += (stream || !(host && host[l])) && device_moe(mc, NULL, l);
    if (moe_dev) {   /* alloc_buffers' routed-expert scratch (a streamed host layer's too) */
        const size_t E = R * (size_t)mc->num_experts_per_tok, ne = (size_t)mc->num_experts;
        const size_t eh = (size_t)mc->expert_hidden_dim;
        PIECE(R * ne * 4);
        for (int k = 0; k < 4; k++) PIECE(E * 4);
        PIECE((ne + 1) * 4);
        PIECE(E * eh * 4);
        PIECE(E * eh * 4);
        PIECE(E * dim * 4);
        int shared = 0;
        for (int l = l0; l < l1; l++)
            shared |= (stream || !(host && host[l])) && device_moe(mc, NULL, l) &&
                      has_shared(w, mc, l);
        if (shared) {   /* alloc_buffers' shy, shl */
            PIECE(R * dim * 4);
            PIECE(R * 4);
        }
        int g4 = 0;
        for (int l = l0; l < l1; l++) g4 |= !(host && host[l]) && device_moe(mc, NULL, l);
        if (g4 && g4_moe(w)) {   /* alloc_buffers' g4a, g4b */
            PIECE(R * dim * 4);
            PIECE(R * dim * 4);
        }
    }
    /* Gemma 4's per-layer embeddings (a first part's): alloc_buffers' rows, gate and slice. */
    const size_t g4pw = cfg->ple_dim > 0 && l0 == 0 ? (size_t)cfg->n_layers * cfg->ple_dim : 0;
    if (g4pw) {
        PIECE(R * g4pw * 4);
        PIECE(R * (size_t)cfg->ple_dim * 4);
        PIECE(R * (size_t)cfg->ple_dim * 4);
    }
    PIECE(R * dim * 4 + meta_ints_bytes(R) + R * (ple_w + g4pw) * 4);
    if (n > 1) {   /* tp_part, tp_counter, tp_err */
        PIECE(R * dim * 4);
        PIECE(16);
        PIECE(16);
    }
#undef PIECE
    return total;
}

/* part_layout's arena and wtmp at their alloc_cost, and a granule for
 * each KV allocation's rounding (the KV itself is kv_bytes_per_pos's): K
 * and V, and with an 8-bit cache their scales. */
static size_t fixed_bytes(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                          int l0, int l1, int n_slots, int max_seq, int max_rows, int rank, int n,
                          const DvHostFfn *host) {
    size_t tmp = 0;
    const int stream = st_wanted(cfg, w, mc, l0, l1, host, n);
    const unsigned char *hl = host ? host->layers : NULL;
    const size_t arena = part_layout(cfg, w, mc, l0, l1, n_slots, max_seq, max_rows, rank, n, host,
                                     stream, &tmp);
    if (arena == 0) return 0;
    const int kv_allocs = (cu_kv_q8(part_shape(cfg, mc, l0, l1).q8_hd) ? 4 : 2) /
                          (mc && mc->has_mla ? 2 : 1);
    const size_t st = stream ? alloc_cost(st_biggest(cfg, w, mc, l0, l1, hl)) : 0;
    /* Qwen4's indexer keys: alloc_buffers' two allocations at their alloc_cost, less the
     * per-position bytes the KV count adds for them (cu_model_kv_bytes_per_pos). */
    size_t qsa = 0;
    const int ql = w->q4 ? qsa_layer_count(mc, l0, l1) : 0;
    if (ql > 0) {
        const size_t S = (size_t)n_slots, d = (size_t)mc->qsa_dim * 4;
        const size_t nb = (size_t)max_seq / (size_t)mc->qsa_ratio + 1;
        const size_t raw = (size_t)ql * S * (size_t)max_seq * d, pool = (size_t)ql * S * nb * d;
        const size_t per_pos = S * (size_t)max_seq * qsa_bytes_per_pos(mc, ql);
        const size_t held = alloc_cost(raw) + alloc_cost(pool);
        qsa = held > per_pos ? held - per_pos : 0;
    }
    /* The step's block tables (alloc_buffers' tbl_d). */
    const size_t mb = ((size_t)max_seq + CU_KV_BS - 1) / CU_KV_BS;
    const size_t tbl = alloc_cost(((size_t)max_rows +
                                   (size_t)(n_slots < max_rows ? n_slots : max_rows) * mb) * 4);
    /* sx_setup's buffer (its pinned host buffers are not device memory). */
    const size_t sx = n == 1 && sx_any(w, mc, l0, l1, host)
                          ? alloc_cost(sx_bytes(max_rows, cfg->dim, mc->shared_expert_hidden_dim))
                          : 0;
    return alloc_cost(arena) + alloc_cost(tmp) + (size_t)kv_allocs * CU_ALLOC_GRAIN + st + qsa +
           tbl + sx;
}

size_t cu_model_swa_fixed_bytes(const Config *cfg, const MoEConfig *mc, int l0, int l1,
                                int n_slots, int max_seq, int max_rows) {
    if (cu_model_kv_bytes_per_pos_swa(cfg, mc, l0, l1) == 0) return 0;
    const int kv_allocs = cu_kv_q8(part_shape(cfg, mc, l0, l1).q8_hd) ? 4 : 2;
    const size_t mb = ((size_t)max_seq + CU_KV_BS - 1) / CU_KV_BS;
    const size_t ints = (size_t)max_rows + (size_t)(n_slots < max_rows ? n_slots : max_rows) * mb;
    /* alloc_buffers' tbl_d holds both regions in one allocation. */
    return (size_t)kv_allocs * CU_ALLOC_GRAIN + alloc_cost(2 * ints * 4) - alloc_cost(ints * 4);
}

size_t cu_tp_fixed_bytes(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                         int l0, int l1, int max_seq, int max_rows, int rank, int n) {
    return fixed_bytes(cfg, w, mc, l0, l1, 1, max_seq, max_rows, rank, n, NULL);
}

/* Mirrors cu_model_create: its arena (upload_layer, the head, the RoPE
 * table and alloc_buffers less the KV) and make_f16_copies' wtmp at its
 * largest (no copy at all, which is what a part sized to the last byte
 * gets), as the device takes them. */
size_t cu_model_fixed_bytes(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                            int l0, int l1, int n_slots, int max_seq, int max_rows,
                            const DvHostFfn *host) {
    return fixed_bytes(cfg, w, mc, l0, l1, n_slots, max_seq, max_rows, 0, 1, host);
}

size_t cu_tp_kv_bytes_per_pos(const Config *cfg, const MoEConfig *mc, int l0, int l1, int rank,
                              int n) {
    if (!cfg || l0 < 0 || l1 <= l0 || n < 1 || rank < 0 || rank >= n) return 0;
    const TpShape sh = tp_shape(cfg, rank, n);
    const int hd = head_width(cfg, mc);
    return (size_t)2 * (size_t)(l1 - l0) * (size_t)(hd * sh.nk) * kv_sixteenths(hd) / 16;
}

void cu_model_set_graphs(CuModel *m, int on) { if (m) m->graphs_on = on; }
int cu_model_kv_q8(const CuModel *m) { return m ? m->kv_q8 : 0; }
void cu_model_set_q8_activations(CuModel *m, int on) {
    if (!m || m->q8_act == on) return;
    m->q8_act = on;
    /* Graphs recorded before ran the other activations' kernels. */
    for (int i = 0; i < CU_GRAPH_CACHE; i++) {
        if (m->graph[i].exec) cudaGraphExecDestroy(m->graph[i].exec);
        m->graph[i].exec = NULL;
        m->graph[i].used = 0;
    }
}

void cu_model_graph_stats(const CuModel *m, unsigned long long *replays, unsigned long long *captures) {
    *replays = m ? m->graph_replays : 0;
    *captures = m ? m->graph_captures : 0;
}

unsigned long long cu_model_run_blocks(const CuModel *m) { return m ? m->run_blocks : 0; }

void cu_model_wait_stats(const CuModel *m, unsigned *queued, unsigned *ran) {
    CuDev *d = m ? m->dev : NULL;
    *queued = *ran = 0;
    if (!d) return;
    pthread_mutex_lock(&d->wmu);
    *queued = d->wseq;
    *ran = d->wdone;
    pthread_mutex_unlock(&d->wmu);
}

/* ── One step ─────────────────────────────────────────────────────────── */

#define CHK(call) do { if ((call) != 0) m->failed = 1; } while (0)

/* The most rows of a step that cu_kq_gemm (cu_tr_gemm for trellis) runs for
 * weight wt (0: none): a Q4_K, Q6_K, Q8_0, Q4_0, Q5_0 or trellis weight on
 * a device that runs it, whether or not it has an F16 copy, so a weight's
 * kernel at a row count follows from the device, its type and the rows
 * alone and the copies only make the steps past it faster. It takes the
 * steps from gemm_from's rows on, where cuBLAS would first dequantize a
 * weight without a copy into wtmp: that pass alone costs more than the
 * GEMM through CU_KQ_MAX_ROWS rows (T4, SmolLM2-1.7B Q4_K_M: a 16-row step
 * 56 ms with it, 28 without). */
static int kq_rows(const CuModel *m, const CuW *wt) {
    if (!m->dev->kq_max || m->kq_off) return 0;
    int t = wt->wt == CU_WT_Q4K || wt->wt == CU_WT_Q6K || wt->wt == CU_WT_Q8_0 ||
            wt->wt == CU_WT_Q4_0 || wt->wt == CU_WT_Q5_0 || wt->wt == CU_WT_TR;
    return t && wt->n % 32 == 0 ? m->dev->kq_max : 0;
}

/* The fewest rows at which mm() takes cuBLAS for weight wt; INT_MAX: never
 * (no F16 copy and no wtmp room for it). */
static int gemm_from(const CuModel *m, const CuW *wt) {
    if (!wt->h && !(m->wtmp && (size_t)wt->n * wt->d * 2 <= m->wtmp_bytes)) return INT_MAX;
    /* Q8_0, Q4_0 and Q5_0 on 8-bit activations in blocks of 32, and Q4_K
     * and Q6_K in blocks of 256, run integer dots, which beat cuBLAS and
     * cu_kq_gemm through CU_GEMV_MAX_ROWS rows (K-quants on a T4 and an
     * L4, Qwen2.5-7B Q4_K_M and Q6_K, SmolLM2-1.7B: 8 to 16 rows 0.37-0.95
     * of cu_kq_gemm's time, 2026-12-09). */
    const int q8_dots = wt->wt == CU_WT_Q8_0 || wt->wt == CU_WT_Q4_0 || wt->wt == CU_WT_Q5_0 ||
                        wt->wt == CU_WT_Q4K || wt->wt == CU_WT_Q6K;
    if (q8_dots && m->q8_act && m->gemm_rows < CU_GEMV_MAX_ROWS + 1) return CU_GEMV_MAX_ROWS + 1;
    /* F16 runs the GEMV through CU_GEMV_F16_ROWS (gemv_f16_kernel), which
     * beats cuBLAS's fixed plan there and keeps a 1-row step's bits (T4,
     * SmolLM2-1.7B F16, 8 rows 22.0 ms against 24.2). */
    if (wt->wt == CU_WT_F16 && m->gemm_rows < CU_GEMV_F16_ROWS + 1) return CU_GEMV_F16_ROWS + 1;
    return m->gemm_rows;
}

#if !defined(DAVROS_HIP)
/* The rows a weight shape's cuBLASLt algorithm is picked at. One algorithm
 * runs every row count, so it is a compromise: over m 1 to 512 on a T4
 * (ten shapes from 576 x 576 to 11008 x 4096), a pick at 128 rows cost
 * 8.9% more than cublasGemmEx's own pick per m, at 64 19%, at 256 14%,
 * and at 512 16%. */
#define CU_LT_PICK_ROWS 128
#define CU_LT_OFFERS 8   /* algorithms asked for a shape */

/* The rows of a trial call (lt_holds). On an RTX PRO 6000 (27 shapes) 25
 * of the 202 algorithms that run gave a row other bits by its place in
 * the call, and a call of 64 rows showed every one: none differed only
 * in longer calls. */
#define CU_LT_TRIAL_ROWS 64

/* The workspace an algorithm wants grows with a call's rows, so whether it
 * fits CU_BLAS_WS is asked at this count, whatever the part's max_rows (a
 * setting): two servers then run one algorithm. A longer step is several
 * calls (gemm_rows), which a row's bits do not show. On an RTX PRO 6000
 * (24 shapes) calls of 256 rows would cost a step of 512 up to a fifth
 * more, and at 1024 rows two shapes have no algorithm that fits. */
#define CU_LT_CALL_ROWS 512
#define CU_LT_CALL_MAX 4096   /* the longest call looked for (lt_pick) */

/* A weight shape's GEMM through cuBLASLt with one algorithm for every row
 * count (lt_plans). cublasGemmEx picks its algorithm per call by the row
 * count, so a row's bits there change with the step's other rows. A fixed
 * algorithm does not by itself keep them: some give a row other bits by
 * its place in the call, and no attribute cuBLASLt reports tells which,
 * so lt_pick runs each one before it takes it. */
struct CuLtPlan {
    int n, d, ok;
    int call;       /* the most rows of one call */
    const CuW *w;   /* a weight of the shape, for the trial */
    cublasLtMatmulDescOpaque_t op;
    cublasLtMatmulAlgo_t algo;
};

/* W [d][n] F16 (A, transposed), x [rows][n] F16 (B) and out [rows][d] F32
 * (C and D), in cuBLASLt's column-major terms. */
static void lt_layouts(const CuLtPlan *p, int rows, cublasLtMatrixLayoutOpaque_t *a,
                       cublasLtMatrixLayoutOpaque_t *b, cublasLtMatrixLayoutOpaque_t *c) {
    (void)cublasLtMatrixLayoutInit(a, CUDA_R_16F, (uint64_t)p->n, (uint64_t)p->d, p->n);
    (void)cublasLtMatrixLayoutInit(b, CUDA_R_16F, (uint64_t)p->n, (uint64_t)rows, p->n);
    (void)cublasLtMatrixLayoutInit(c, CUDA_R_32F, (uint64_t)p->d, (uint64_t)rows, p->d);
}

/* Whether algo runs p's shape at rows rows within the workspace. */
static int lt_runs(CuDev *dv, const CuLtPlan *p, const cublasLtMatmulAlgo_t *algo, int rows) {
    cublasLtMatrixLayoutOpaque_t a, b, c;
    cublasLtMatmulHeuristicResult_t r;
    lt_layouts(p, rows, &a, &b, &c);
    return cublasLtMatmulAlgoCheck(dv->blas_lt, (cublasLtMatmulDesc_t)&p->op, &a, &b, &c, &c,
                                   algo, &r) == CUBLAS_STATUS_SUCCESS &&
           r.workspaceSize <= CU_BLAS_WS;
}

/* The largest power of two dividing both 256 and v: the alignment, in
 * bytes, of row r of a buffer of rows v bytes long at any r. */
static int align_of(int v) {
    int a = 256;
    while (a > 1 && v % a) a /= 2;
    return a;
}

/* cuBLASLt's suggestions for p's shape at CU_LT_PICK_ROWS rows into r, its
 * fastest first, and p's operation. The prompt rows of a step start at
 * any row, so the inputs and outputs are only as aligned as a row is
 * long. Returns how many. */
static int lt_offers(CuDev *dv, CuLtPlan *p, cublasLtMatmulHeuristicResult_t r[CU_LT_OFFERS]) {
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    const size_t ws = CU_BLAS_WS;
    const uint32_t al_a = 256, al_b = (uint32_t)align_of(2 * p->n),
                   al_c = (uint32_t)align_of(4 * p->d);
    if (cublasLtMatmulDescInit(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS)
        return 0;
    cublasLtMatmulDesc_t op = &p->op;
    cublasLtMatmulPreference_t pref = NULL;
    int ok = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) ==
                 CUBLAS_STATUS_SUCCESS &&
             cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) ==
                 CUBLAS_STATUS_SUCCESS &&
             cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS;
    const struct { cublasLtMatmulPreferenceAttributes_t at; const void *v; size_t sz; } set[] = {
        { CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws) },
        { CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &al_a, sizeof(al_a) },
        { CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &al_b, sizeof(al_b) },
        { CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &al_c, sizeof(al_c) },
        { CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &al_c, sizeof(al_c) },
    };
    for (size_t i = 0; ok && i < sizeof(set) / sizeof(*set); i++)
        ok = cublasLtMatmulPreferenceSetAttribute(pref, set[i].at, set[i].v, set[i].sz) ==
             CUBLAS_STATUS_SUCCESS;
    int got = 0;
    cublasLtMatrixLayoutOpaque_t a, b, c;
    lt_layouts(p, CU_LT_PICK_ROWS, &a, &b, &c);
    if (ok && cublasLtMatmulAlgoGetHeuristic(dv->blas_lt, op, &a, &b, &c, &c, pref, CU_LT_OFFERS, r,
                                             &got) != CUBLAS_STATUS_SUCCESS)
        got = 0;
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    return got;
}

/* out [rows][d] (+)= x [rows][n] . W^T through algo, on the device's stream. Returns 0, or -1. */
static int lt_mul(CuDev *dv, const CuLtPlan *p, const cublasLtMatmulAlgo_t *algo, const void *w,
                  const void *x, int rows, float *out, int acc) {
    const float one = 1.0f, beta = acc ? 1.0f : 0.0f;
    cublasLtMatrixLayoutOpaque_t a, b, c;
    lt_layouts(p, rows, &a, &b, &c);
    return cublasLtMatmul(dv->blas_lt, (cublasLtMatmulDesc_t)&p->op, &one, w, &a, x, &b, &beta, out,
                          &c, out, &c, algo, dv->blas_ws, CU_BLAS_WS,
                          dv->stream) == CUBLAS_STATUS_SUCCESS ? 0 : -1;
}

/* A shape's trial: rows equal input rows x and room for rows + 1 output rows y on the device, h
 * the host's copy of y, and w, a weight of the shape. */
typedef struct {
    const void *w;
    uint16_t *x;
    float *y, *h;
    int rows;
} CuLtTrial;

/* Fills the trial's input with one row, repeated: random signs, mantissas and exponents (2^-7 to
 * 2^0), so that a sum rounds differently in another order. Equal values, or values of one
 * exponent, can sum exactly and hide it. Returns 0, or -1. */
static int lt_input(CuDev *dv, const CuLtTrial *t, int n) {
    uint16_t *x = (uint16_t *)t->h;
    uint32_t s = 2463534242u;
    for (int i = 0; i < n; i++) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        x[i] = (uint16_t)((s & 0x83ffu) | (8u + (s >> 16) % 8u) << 10);
    }
    for (int r = 1; r < t->rows; r++) memcpy(x + (size_t)r * n, x, (size_t)n * 2);
    return cudaMemcpyAsync(t->x, x, (size_t)t->rows * n * 2, cudaMemcpyHostToDevice,
                           dv->stream) == cudaSuccess &&
           cudaStreamSynchronize(dv->stream) == cudaSuccess ? 0 : -1;
}

/* Whether algo gives equal input rows equal bits: at every place of one call, in a call of one
 * row that starts at another row of both buffers, and when either adds to what is there.
 * bad_row: a test's (cu_model_test_lt_offers), the output row to read one bit wrong; -1: none. */
static int lt_holds(CuDev *dv, const CuLtPlan *p, const cublasLtMatmulAlgo_t *algo,
                    const CuLtTrial *t, int bad_row) {
    const size_t d = (size_t)p->d, all = (size_t)t->rows + 1;
    for (int acc = 0; acc < 2; acc++) {
        if (lt_mul(dv, p, algo, t->w, t->x, t->rows, t->y, acc) != 0 ||
            lt_mul(dv, p, algo, t->w, t->x + (size_t)(t->rows - 1) * p->n, 1,
                   t->y + (size_t)t->rows * d, acc) != 0 ||
            cudaMemcpyAsync(t->h, t->y, all * d * 4, cudaMemcpyDeviceToHost, dv->stream) !=
                cudaSuccess ||
            cudaStreamSynchronize(dv->stream) != cudaSuccess)
            return 0;
        if (bad_row >= 0 && (size_t)bad_row / all == (size_t)acc)
            ((unsigned char *)(t->h + (size_t)bad_row % all * d))[0] ^= 1;
        for (size_t r = 1; r < all; r++)
            if (memcmp(t->h + r * d, t->h, d * 4) != 0) return 0;
    }
    return 1;
}

/* Picks p's algorithm: the first of lt_offers that runs at 1 and at CU_LT_CALL_ROWS rows and that
 * lt_holds passes. Sets p->call to the longest call of it that fits the workspace. Neither depends
 * on m's max_rows. The trial's buffers are its own and freed here: the head's outputs are the
 * largest, 65 rows of the vocabulary. Without room for them the first that runs is taken untried,
 * since cublasGemmEx would take another at another row count. bad, bad_row: a test's
 * (cu_model_test_lt_offers): the first bad offers get lt_holds's bad_row. r gets the offers.
 * Returns the picked one's index, or -1 when none passes. */
static int lt_pick(CuModel *m, CuLtPlan *p, int bad, int bad_row,
                   cublasLtMatmulHeuristicResult_t r[CU_LT_OFFERS]) {
    CuDev *dv = m->dev;
    const CuW *o = p->w;
    const int got = lt_offers(dv, p, r);
    CuLtTrial t = { .w = o->h ? o->h : m->wtmp, .rows = CU_LT_TRIAL_ROWS };
    /* The input follows the outputs, at the 256 bytes lt_offers promises for a buffer's start. */
    const size_t xb = (size_t)t.rows * p->n * 2,
                 yb = (((size_t)t.rows + 1) * p->d * 4 + 255) & ~(size_t)255;
    int pick = -1, ready = 0;
    t.h = (float *)malloc(xb > yb ? xb : yb);
    const int room = t.h && cudaMalloc((void **)&t.y, yb + xb) == cudaSuccess;
    /* A failed allocation, this one or one before, stays CUDA's last error, which every later
     * kernel launch (dequant_w) would report as its own. */
    (void)cudaGetLastError();
    if (room) {
        t.x = (uint16_t *)(void *)((char *)t.y + yb);
        ready = (o->h || dequant_w((void *)dv->stream, o, m->wtmp) == 0) &&
                lt_input(dv, &t, p->n) == 0;
    }
    if (!ready)
        fprintf(stderr, CU_TAG " cuBLASLt's algorithms for %d x %d not tried (%s): its first is "
                "taken, and a prompt's logits can depend on how it is cut into chunks\n",
                p->d, p->n, !t.h ? "no host memory" : !room ? "no device memory"
                                                            : "a copy to the device failed");
    for (int i = 0; pick < 0 && i < got; i++)
        if (lt_runs(dv, p, &r[i].algo, 1) && lt_runs(dv, p, &r[i].algo, CU_LT_CALL_ROWS) &&
            (!ready || lt_holds(dv, p, &r[i].algo, &t, i < bad ? bad_row : -1)))
            pick = i;
    if (room) cudaFree(t.y);
    free(t.h);
    if (pick >= 0) {
        p->algo = r[pick].algo;
        p->call = CU_LT_CALL_ROWS;
        while (p->call < CU_LT_CALL_MAX && lt_runs(dv, p, &p->algo, 2 * p->call)) p->call *= 2;
    }
    return pick;
}

/* One heuristic query at device open, its answer unused: cuBLASLt's first query in a process
 * takes a 2 MiB granule of device memory for itself, which would otherwise fall to the
 * process's first part (lt_plans), outside the bytes that part was counted at. */
static void lt_warm(CuDev *d) {
    CuLtPlan p;
    cublasLtMatmulHeuristicResult_t r[CU_LT_OFFERS];
    memset(&p, 0, sizeof(p));
    p.n = 256;
    p.d = 256;
    (void)lt_offers(d, &p, r);
}

/* One plan per shape of m's weights that can take cuBLAS (an F16 copy, or
 * room in wtmp), after make_f16_copies. A shape without one keeps
 * cublasGemmEx, whose bits depend on the step's rows. */
static void lt_plans(CuModel *m) {
    cublasLtMatmulHeuristicResult_t r[CU_LT_OFFERS];
    m->lt = (CuLtPlan *)calloc((size_t)CU_PART_WS * (m->n_layers + 1), sizeof(CuLtPlan));
    if (!m->lt) return;
    for (int i = 0; i <= m->n_layers; i++) {
        CuW *ws[CU_PART_WS] = { NULL };
        const int nw = part_ws(m, i, ws);
        for (int j = 0; j < nw; j++) {
            CuW *o = ws[j];
            if (!o->q && !o->tr) continue;   /* the host's FFN (MoE split) */
            if (!o->h && !(m->wtmp && (size_t)o->n * o->d * 2 <= m->wtmp_bytes)) continue;
            int k = 0;
            while (k < m->n_lt && (m->lt[k].n != o->n || m->lt[k].d != o->d)) k++;
            if (k == m->n_lt) {
                m->lt[k].n = o->n;
                m->lt[k].d = o->d;
                m->n_lt++;
                m->lt[k].w = o;
                m->lt[k].ok = lt_pick(m, &m->lt[k], 0, 0, r) >= 0;
                if (!m->lt[k].ok)
                    fprintf(stderr, CU_TAG " no cuBLASLt algorithm found for %d x %d that gives a "
                            "row the same bits at every place in a step: cuBLAS picks one per step "
                            "there, and a prompt's logits can depend on how it is cut into "
                            "chunks\n", o->d, o->n);
            }
            o->lt = m->lt[k].ok ? &m->lt[k] : NULL;
        }
    }
}
#endif

/* out rows [r0, r0 + rows) (+)= W . xh's rows [r0, r0 + rows): cuBLAS on
 * wt's F16 copy, or on wtmp after dequantizing wt into it; through its
 * fixed cuBLASLt algorithm where it has one, in calls that fit its workspace. */
static void gemm_rows(CuModel *m, const CuW *wt, int r0, int rows, float *out, int acc) {
    const void *wh = wt->h;
    if (!wh) {
        CHK(dequant_w((void *)m->dev->stream, wt, m->wtmp));
        wh = m->wtmp;
    }
    const float one = 1.0f, beta = acc ? 1.0f : 0.0f;
    const void *xh = (const char *)m->xh + (size_t)r0 * wt->n * 2;
    out += (size_t)r0 * wt->d;
#if !defined(DAVROS_HIP)
    if (wt->lt) {
        const int call = wt->lt->call;
        for (int r = 0; r < rows; r += call)
            CHK(lt_mul(m->dev, wt->lt, &wt->lt->algo, wh, (const char *)xh + (size_t)r * wt->n * 2,
                       rows - r < call ? rows - r : call, out + (size_t)r * wt->d, acc));
        return;
    }
#endif
    /* Row-major out [rows][d] = x [rows][n] . W^T, W [d][n]: in column-major
     * terms C (d x rows) = A^T B with A = W (n x d), B = x (n x rows). */
    if (cublasGemmEx(m->dev->blas, CUBLAS_OP_T, CUBLAS_OP_N, wt->d, rows, wt->n, &one, wh,
                     CUDA_R_16F, wt->n, xh, CUDA_R_16F, wt->n, &beta, out, CUDA_R_32F, wt->d,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
        m->failed = 1;
}

/* A trellis weight's input: x rotated by its signs into m->xr, unless
 * xr holds that already (xr_of, reset with xh_of at every new input). */
static const float *tr_input(CuModel *m, const CuW *wt, const float *x, int rows) {
    const CuTr *t = wt->tr;
    if (m->xr_of == x && m->xr_rot == t->rot) return m->xr;
    const char *b = (const char *)wt->q;
    CHK(cu_tr_rht((void *)m->dev->stream, x, m->xr, (const uint32_t *)(const void *)(b + t->signs),
                  t->p > 2 ? (const float *)(const void *)(b + t->bt) : NULL, wt->n, t->a, t->p, t->norm, rows));
    if (m->xh_of == m->xr) m->xh_of = NULL;   /* its F16 copy is of the old rotation */
    m->xr_of = x;
    m->xr_rot = t->rot;
    return m->xr;
}

/* The kernels mm_by_rows runs a weight on, which mm_kind picks. */
enum { MK_TR_GEMV, MK_Q8, MK_Q4_0, MK_KQ8, MK_GEMV, MK_TR_GEMM, MK_KQ_GEMM, MK_BLAS, MK_N };

/* The kernel mm_by_rows runs weight wt on for a step of rows rows: below
 * gemm_from's rows a GEMV (trellis codes, the integer dots on 8-bit
 * activations for Q8_0, Q4_0, Q5_0, Q4_K and Q6_K, else the plain one),
 * then cu_kq_gemm (cu_tr_gemm) through kq_rows, then cuBLAS. */
static int mm_kind(const CuModel *m, const CuW *wt, int rows) {
    const int t = wt->wt;
    if (rows < gemm_from(m, wt)) {
        if (t == CU_WT_TR) return MK_TR_GEMV;
        if (m->q8_act && t == CU_WT_Q8_0) return MK_Q8;
        if (m->q8_act && (t == CU_WT_Q4_0 || t == CU_WT_Q5_0)) return MK_Q4_0;
        if (m->q8_act && (t == CU_WT_Q4K || t == CU_WT_Q6K)) return MK_KQ8;
        return MK_GEMV;
    }
    if (rows <= kq_rows(m, wt)) return t == CU_WT_TR ? MK_TR_GEMM : MK_KQ_GEMM;
    return MK_BLAS;
}

/* out (+)= W . x for rows rows, the kernel picked by that count: cuBLAS
 * over the F16 weights (converting x to F16 once per input buffer:
 * m->xh_of) from gemm_from's rows on, cu_kq_gemm through kq_rows, else
 * the GEMV over the stored weights; for Q8_0, Q4_0 and Q5_0 weights on
 * 8-bit activations in blocks of 32, and Q4_K and Q6_K on 8-bit blocks of
 * 256 (quantized once per input buffer, row count and form: m->xq_of,
 * xq_rows, xq_k), as the CPU's paths for those types. */
static void mm_by_rows(CuModel *m, const CuW *wt, const float *x, float *out, int rows, int acc) {
    void *st = (void *)m->dev->stream;
    const int k = mm_kind(m, wt, rows);
    if (wt->wt == CU_WT_TR) {
        x = tr_input(m, wt, x, rows);
        if (k == MK_TR_GEMV) {
            const CuTr *t = wt->tr;
            const char *b = (const char *)wt->q;
            for (int g = 0; g < t->n_groups; g++)
                CHK(cu_tr_gemv(st, (const uint32_t *)(const void *)(b + t->g[g].codes),
                               (const float *)(const void *)(b + t->g[g].scales),
                               t->g[g].has_map ? (const int *)(const void *)(b + t->g[g].map) : NULL,
                               (const float *)(const void *)(b + t->g[g].table), x, out, wt->n, wt->d, t->g[g].k,
                               t->g[g].rows, rows, acc));
            return;
        }
    }
    if (k == MK_Q8) {
        if (m->xq_of != x || m->xq_rows != rows || m->xq_k) {
            CHK(cu_quant_q8(st, x, m->xq, wt->n, rows));
            m->xq_of = x;
            m->xq_rows = rows;
            m->xq_k = 0;
        }
        CHK(cu_gemv_q8(st, wt->q, m->xq, out, wt->n, wt->d, rows, acc, m->dev->q8_mma));
        return;
    }
    if (k == MK_Q4_0) {
        if (m->xq_of != x || m->xq_rows != rows || m->xq_k) {
            CHK(cu_quant_q8(st, x, m->xq, wt->n, rows));
            m->xq_of = x;
            m->xq_rows = rows;
            m->xq_k = 0;
        }
        CHK(cu_gemv_q4_0(st, wt->q, wt->wt, m->xq, out, wt->n, wt->d, rows, acc));
        return;
    }
    if (k == MK_KQ8) {
        if (m->xq_of != x || m->xq_rows != rows || !m->xq_k) {
            CHK(cu_quant_q8k(st, x, m->xq, wt->n, rows));
            m->xq_of = x;
            m->xq_rows = rows;
            m->xq_k = 1;
        }
        CHK(cu_gemv_kq8(st, wt->q, wt->wt, m->xq, out, wt->n, wt->d, rows, acc));
        return;
    }
    if (k == MK_GEMV) {
        CHK(cu_gemv(st, wt->q, wt->wt, x, out, wt->n, wt->d, rows, acc));
        return;
    }
    if (m->xh_of != x) {
        CHK(cu_f32_to_f16(st, x, m->xh, (size_t)rows * wt->n));
        m->xh_of = x;
    }
    if (k == MK_TR_GEMM) {   /* x: the rotated input (tr_input) */
        const CuTr *t = wt->tr;
        const char *b = (const char *)wt->q;
        for (int g = 0; g < t->n_groups; g++)
            CHK(cu_tr_gemm(st, (const uint32_t *)(const void *)(b + t->g[g].codes),
                           (const float *)(const void *)(b + t->g[g].scales),
                           t->g[g].has_map ? (const int *)(const void *)(b + t->g[g].map) : NULL,
                           (const float *)(const void *)(b + t->g[g].table), m->xh, out, wt->n,
                           wt->d, t->g[g].k, t->g[g].rows, rows, acc));
        return;
    }
    if (k == MK_KQ_GEMM) {
        CHK(cu_kq_gemm(st, wt->q, wt->wt, m->xh, out, wt->n, wt->d, rows, acc));
        return;
    }
    gemm_rows(m, wt, 0, rows, out, acc);
}

/* out (+)= W . x for rows rows, by role (row 5-147). The first n_gr rows
 * are decode rows (stage_meta puts them first) and take the kernel of
 * their own count (mm_by_rows: the GEMV, cu_kq_gemm or cuBLAS). The rest
 * are prompt rows, a chunk's last row among them: they take cuBLAS,
 * through the weight's fixed cuBLASLt algorithm, wherever the part's
 * steps take cuBLAS for that weight at all, else the GEMV with the
 * others. So a step's prompt rows never move a decode row off its kernel,
 * and a prompt row's bits do not depend on how its prompt is cut into
 * chunks or on what else is in the step. */
static void mm(CuModel *m, const CuW *wt, const float *x, float *out, int rows, int acc) {
    const int nd = m->n_gr < rows ? m->n_gr : rows, g = gemm_from(m, wt);
    if (nd == rows || g > m->max_rows) {
        mm_by_rows(m, wt, x, out, rows, acc);
        return;
    }
    const float *xi = wt->wt == CU_WT_TR ? tr_input(m, wt, x, rows) : x;
    if (m->xh_of != xi) {
        CHK(cu_f32_to_f16((void *)m->dev->stream, xi, m->xh, (size_t)rows * wt->n));
        m->xh_of = xi;
    }
    /* Want rows on cuBLAS as well: one call for every row, which under a
     * fixed algorithm gives each row the bits of a call of its own. */
    if (nd >= g && nd > kq_rows(m, wt)) {
        gemm_rows(m, wt, 0, rows, out, acc);
        return;
    }
    if (nd > 0) mm_by_rows(m, wt, x, out, nd, acc);
    gemm_rows(m, wt, nd, rows - nd, out, acc);
}

/* Whether mm(m, wt, x, ., rows) converts x itself to F16 (cu_f32_to_f16
 * into m->xh) for this step: some of its rows take cuBLAS or cu_kq_gemm
 * on the F16 activations. Trellis weights convert their rotated input,
 * not x. */
static int mm_reads_xh(const CuModel *m, const CuW *wt, int rows) {
    const int nd = m->n_gr < rows ? m->n_gr : rows, g = gemm_from(m, wt);
    if (wt->wt == CU_WT_TR || wt->wt == CU_WT_F32) return 0;
    return nd == rows || g > m->max_rows ? rows >= g : 1;
}

/* The rows of x that mm(m, wt, x, ., rows) reads in F32 when xh already
 * holds x as F16 (the rest it reads from xh only): the decode rows that
 * run a GEMV, all of them for a trellis weight (its rotation). */
static int mm_f32_rows(const CuModel *m, const CuW *wt, int rows) {
    const int nd = m->n_gr < rows ? m->n_gr : rows, g = gemm_from(m, wt);
    if (wt->wt == CU_WT_TR || wt->wt == CU_WT_F32) return rows;
    if (nd == rows || g > m->max_rows) return rows >= g ? 0 : rows;
    return nd >= g ? 0 : nd;
}

/* Whether mm() runs weight wt for a step of n rows on cu_gemv_kq8 (a Q4_K
 * or Q6_K weight on 8-bit activations, every row on the GEMV). */
static int on_kq8(const CuModel *m, const CuW *wt, int n) {
    if ((wt->wt != CU_WT_Q4K && wt->wt != CU_WT_Q6K) || !m->q8_act || n > CU_GEMV_MAX_ROWS)
        return 0;
    const int g = gemm_from(m, wt), nd = m->n_gr < n ? m->n_gr : n;
    return n < g && (nd == n || g > m->max_rows);
}

/* A layer's Q, K and V projections of m->xb in one cu_gemv_kq8_segs
 * launch when mm() would run each on cu_gemv_kq8: K and V are a fraction
 * of Q's rows on models with few KV heads (a 7B's 512 of 3584), and their
 * own launches fill few SMs of the device. Each output keeps the bits of
 * its own launch. Returns 0, having run nothing, when they do not all
 * take that kernel. */
static int qkv_segs(CuModel *m, const CuLayer *y, int n) {
    const CuW *ws[3] = { &y->wq, &y->wk, &y->wv };
    for (int i = 0; i < 3; i++)
        if (!on_kq8(m, ws[i], n)) return 0;
    void *st = (void *)m->dev->stream;
    const float *x = m->xb;
    if (m->xq_of != x || m->xq_rows != n || !m->xq_k) {
        CHK(cu_quant_q8k(st, x, m->xq, y->wq.n, n));
        m->xq_of = x;
        m->xq_rows = n;
        m->xq_k = 1;
    }
    const void *w[3] = { y->wq.q, y->wk.q, y->wv.q };
    const int wt[3] = { y->wq.wt, y->wk.wt, y->wv.wt }, d[3] = { y->wq.d, y->wk.d, y->wv.d };
    float *out[3] = { m->q35 ? m->qg : m->q, m->k, m->v };
    const int rc = cu_gemv_kq8_segs(st, w, wt, m->xq, out, y->wq.n, d, 3, n);
    CHK(rc < 0 ? -1 : 0);
    for (int i = 0; rc == 1 && i < 3; i++)   /* a tuning the fused launch does not run */
        CHK(cu_gemv_kq8(st, w[i], wt[i], m->xq, out[i], y->wq.n, d[i], n, 0));
    return 1;
}

/* A row-parallel projection's output added to the residual m->x: the
 * whole sum on one device (tp_n 1), else this rank's partial into
 * tp_part and the group's all-reduce added to m->x. Every rank's x then
 * holds the same bits, so the next norm and the next layer agree. */
static void tp_out(CuModel *m, const CuW *wt, const float *in, int n) {
    if (m->tp_n == 1) {
        mm(m, wt, in, m->x, n, 1);
        return;
    }
    mm(m, wt, in, m->tp_part, n, 0);
    const size_t count = (size_t)n * (size_t)m->dim;
    if (m->tp_nccl) {
        /* NCCL's sum is one result every rank gets, so the ranks stay in
         * step; its order is NCCL's, not rank order. */
        CHK(cu_nccl_allreduce(m->tp_nccl, m->tp_rank, m->tp_part, count, (void *)m->dev->stream));
        CHK(cu_add_bias((void *)m->dev->stream, m->x, m->tp_part, 1, (int)count));
        return;
    }
    CHK(cu_tp_allreduce((void *)m->dev->stream, m->x, m->tp_part, m->tp_hbuf, m->tp_flags,
                        m->tp_counter, m->tp_err, m->tp_rank, m->tp_n, count, m->tp_budget));
}

/* ── LoRA adapters and steering on the part (row 5-93) ─────────────────────────
 *
 * cu_model_set_extras (before begin) uploads what the step's rows need and
 * fills the host tables (lora_slot_h, steer_h) in step row order;
 * stage_meta puts them in device row order (ex_slot_h, ex_steer_h), and
 * the step's first launch copies them to the device, so a graph replay
 * reads the next step's. The recording depends only on whether the step
 * has adapters and steering (graph_for's bits 58 and 59). cu_lora follows
 * lora_matmul.c: t = A x in f32 from the projection's f32 input, then
 * y += scale * B t, a row without an adapter never written; one launch
 * for the targets that share an input. */
#define CU_LORA_TARGETS 7

/* The input and output widths of target t at part layer y. */
static void lora_shape(const CuModel *m, const CuLayer *y, int t, int *n, int *d) {
    const int in[CU_LORA_TARGETS] = { m->dim, m->dim, m->dim, y->qd, m->dim, m->dim, y->hid };
    const int out[CU_LORA_TARGETS] = { y->qd, y->kvd, y->kvd, m->dim, y->hid, y->hid, m->dim };
    *n = in[t];
    *d = out[t];
}

/* Entry k: l's A and B as f16 for the part's layers, and their modules
 * into lora_tab_h's entry k ([layer][target][n_slots]), copied to the
 * device. Returns 0, or -1 out of device memory. */
static int lora_dev_load(CuModel *m, int k, const LoRAWeights *l) {
    size_t bytes = 0;
    for (int i = 0; i < m->n_layers; i++)
        for (int t = 0; t < CU_LORA_TARGETS; t++) {
            const LoRAModule *mo = lora_target(l, (LoRaTargetBit)t, m->l0 + i);
            int n, d;
            lora_shape(m, &m->L[i], t, &n, &d);
            if (mo && mo->rank > 0) bytes += (size_t)mo->rank * (size_t)(n + d) * 2;
        }
    uint16_t *h = (uint16_t *)malloc(bytes ? bytes : 2);
    void *dv = NULL;
    if (!h || cudaMalloc(&dv, bytes ? bytes : 2) != cudaSuccess) {
        free(h);
        return -1;
    }
    size_t at = 0;
    for (int i = 0; i < m->n_layers; i++)
        for (int t = 0; t < CU_LORA_TARGETS; t++) {
            const LoRAModule *mo = lora_target(l, (LoRaTargetBit)t, m->l0 + i);
            CuLoraMod *e = &m->lora_tab_h[((size_t)i * CU_LORA_TARGETS + t) * m->n_slots + k];
            memset(e, 0, sizeof(*e));
            if (!mo || mo->rank <= 0) continue;
            int n, d;
            lora_shape(m, &m->L[i], t, &n, &d);
            const size_t na = (size_t)mo->rank * n, nb = (size_t)d * mo->rank;
            for (size_t j = 0; j < na; j++) h[at + j] = dv_float_to_half(mo->A[j]);
            /* B [d][rank] goes in transposed, [rank][d] (lora_b_kernel reads it by output). */
            for (int o = 0; o < d; o++)
                for (int k = 0; k < mo->rank; k++)
                    h[at + na + (size_t)k * d + o] =
                        dv_float_to_half(mo->B[(size_t)o * mo->rank + k]);
            e->a = (const char *)dv + at * 2;
            e->b = (const char *)dv + (at + na) * 2;
            e->rank = mo->rank;
            e->scale = mo->scale;
            at += na + nb;
        }
    const size_t tab = (size_t)m->n_layers * CU_LORA_TARGETS * m->n_slots * sizeof(CuLoraMod);
    const int ok = (!bytes || cudaMemcpy(dv, h, bytes, cudaMemcpyHostToDevice) == cudaSuccess) &&
                   cudaMemcpy(m->lora_tab_d, m->lora_tab_h, tab, cudaMemcpyHostToDevice) ==
                       cudaSuccess;
    free(h);
    if (!ok) {
        cudaFree(dv);
        return -1;
    }
    m->lora_dev[k].id = l->id;
    m->lora_dev[k].buf = dv;
    m->lora_dev[k].bytes = bytes ? bytes : 2;
    m->device_bytes += m->lora_dev[k].bytes;
    return 0;
}

/* The entry holding l, loading it into the least recently used entry no
 * row of this step took yet when none does; -1 out of memory. A step's
 * rows have at most n_slots adapters. */
static int lora_dev_find(CuModel *m, const LoRAWeights *l) {
    int victim = -1;
    for (int k = 0; k < m->n_slots; k++) {
        if (m->lora_dev[k].id == l->id) return k;
        if (m->lora_dev[k].used == m->ex_clock) continue;
        if (victim < 0 || m->lora_dev[k].used < m->lora_dev[victim].used) victim = k;
    }
    if (victim < 0) return -1;
    cudaFree(m->lora_dev[victim].buf);
    m->device_bytes -= m->lora_dev[victim].bytes;
    memset(&m->lora_dev[victim], 0, sizeof(m->lora_dev[victim]));
    return lora_dev_load(m, victim, l) == 0 ? victim : -1;
}

/* The device copy of v (its rows, has and inv_norm2), kept for the part's
 * life: vectors are never freed while parts exist. */
static const CuSteerDev *steer_dev_find(CuModel *m, const SteerVec *v) {
    for (int i = 0; i < m->n_steer_dev; i++)
        if (m->steer_dev[i].v == v) return &m->steer_dev[i];
    if (m->n_steer_dev >= STEER_MAX_VECTORS + 1 || v->dim != m->dim) return NULL;
    const size_t nl = (size_t)v->n_layers, fb = nl * (size_t)v->dim * 4;
    char *dv = NULL;
    if (cudaMalloc((void **)&dv, fb + nl * 4 + nl) != cudaSuccess) return NULL;
    if (cudaMemcpy(dv, v->v, fb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dv + fb, v->inv_norm2, nl * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dv + fb + nl * 4, v->has, nl, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dv);
        return NULL;
    }
    CuSteerDev *e = &m->steer_dev[m->n_steer_dev++];
    e->v = v;
    e->buf = dv;
    m->device_bytes += fb + nl * 4 + nl;
    return e;
}

unsigned cu_model_extras(const CuModel *m, const char *why[2]) {
    /* Each reason names both features, so one string serves both. */
    const char *no = !m ? "no " CU_API " part"
                   : m->host ? "LoRA adapters and steering do not run on a " CU_API " MoE split "
                               "part (host FFN) yet"
                   : m->tp_n > 1 ? "LoRA adapters and steering do not run on a tensor-parallel "
                                   "part yet"
                   : m->q4 || m->q35 ? "LoRA adapters and steering do not run on Qwen3.5 or "
                                       "Qwen4 (nor on the CPU)"
                   : m->n_sc ? "LoRA adapters and steering do not run on LFM2 (nor on the CPU)"
                   : m->g4_pw > 0 || m->w->g4 ? "LoRA adapters and steering do not run on a "
                                                CU_API " Gemma 4 part yet"
                   : m->mla ? "LoRA adapters and steering do not run on a "
                              CU_API " MLA (DeepSeek-V2/V3) part yet"
                   : NULL;
    if (why) why[0] = why[1] = no;
    return no ? 0u : (unsigned)(DV_STEP_LORA | DV_STEP_STEER);
}

/* The step tables, made at the first step with extras. */
static int extras_alloc(CuModel *m) {
    if (m->lora_tab_d) return 0;
    const size_t R = (size_t)m->max_rows;
    const size_t tab = (size_t)m->n_layers * CU_LORA_TARGETS * m->n_slots * sizeof(CuLoraMod);
    m->lora_dev = (CuLoraDev *)calloc((size_t)m->n_slots, sizeof(CuLoraDev));
    m->steer_dev = (CuSteerDev *)calloc(STEER_MAX_VECTORS + 1, sizeof(CuSteerDev));
    m->lora_tab_h = (CuLoraMod *)calloc(1, tab);
    m->lora_slot_h = (int *)malloc(R * sizeof(int));
    m->steer_h = (CuSteerRow *)malloc(R * sizeof(CuSteerRow));
    if (!m->lora_dev || !m->steer_dev || !m->lora_tab_h || !m->lora_slot_h || !m->steer_h ||
        cudaMalloc((void **)&m->lora_tab_d, tab) != cudaSuccess ||
        cudaMalloc((void **)&m->ex_d, R * (sizeof(int) + sizeof(CuSteerRow))) != cudaSuccess ||
        cudaMalloc((void **)&m->ex_t, R * 3 * CU_LORA_KMAX * sizeof(float)) != cudaSuccess ||
        cudaMallocHost((void **)&m->ex_h, R * (sizeof(int) + sizeof(CuSteerRow))) != cudaSuccess)
        return -1;
    return cudaMemcpy(m->lora_tab_d, m->lora_tab_h, tab, cudaMemcpyHostToDevice) == cudaSuccess
               ? 0 : -1;
}

int cu_model_set_extras(CuModel *m, const DvRowExtras *ex, int n) {
    if (!m) return -1;
    m->lora_on = m->steer_on = 0;
    if (!ex) return 0;
    if (n > m->max_rows || !cu_model_extras(m, NULL)) return -1;
    cudaSetDevice(m->dev->index);
    if (extras_alloc(m) != 0) return -1;
    m->ex_clock++;
    for (int r = 0; r < n; r++) {
        m->lora_slot_h[r] = -1;
        memset(&m->steer_h[r], 0, sizeof(m->steer_h[r]));
        const LoRAWeights *l = ex[r].lora;
        if (l) {
            if (l->rank > CU_LORA_KMAX) {
                fprintf(stderr, CU_TAG " a LoRA adapter of rank %d: a part takes rank %d at "
                        "most\n", l->rank, CU_LORA_KMAX);
                return -1;
            }
            const int k = lora_dev_find(m, l);
            if (k < 0) return -1;
            m->lora_dev[k].used = m->ex_clock;
            m->lora_slot_h[r] = k;
            m->lora_on = 1;
        }
        /* steer_apply's rule: nothing for a scale of 0 or an empty range. */
        const SteerUse *u = &ex[r].steer;
        if (!u->v || u->scale == 0.0f || u->l1 < 0 || u->l1 < u->l0) continue;
        const CuSteerDev *d = steer_dev_find(m, u->v);
        if (!d) return -1;
        const size_t nl = (size_t)u->v->n_layers, fb = nl * (size_t)u->v->dim * 4;
        CuSteerRow *sr = &m->steer_h[r];
        sr->v = (const float *)d->buf;
        sr->inv_norm2 = (const float *)(d->buf + fb);
        sr->has = (const unsigned char *)(d->buf + fb + nl * 4);
        sr->scale = u->scale;
        sr->mode = (int)u->mode;
        sr->l0 = u->l0 < 0 ? 0 : u->l0;
        sr->l1 = u->l1;
        m->steer_on = 1;
    }
    return 0;
}

/* Step row r's tables into device row i (stage_meta's order). */
static void extras_row(CuModel *m, int r, int i) {
    if (!m->lora_on && !m->steer_on) return;
    int *slot = (int *)m->ex_h;
    CuSteerRow *sr = (CuSteerRow *)(slot + m->max_rows);
    slot[i] = m->lora_slot_h[r];
    sr[i] = m->steer_h[r];
}

/* The step's device-ordered tables to the device, on the stream ahead of
 * the step (graph or not: the graph reads them where they are). */
static void extras_copy(CuModel *m, int n) {
    if (!m->lora_on && !m->steer_on) return;
    const size_t R = (size_t)m->max_rows;
    if (cudaMemcpyAsync(m->ex_d, m->ex_h, R * sizeof(int), cudaMemcpyHostToDevice,
                        m->dev->stream) != cudaSuccess ||
        cudaMemcpyAsync((char *)m->ex_d + R * sizeof(int), (char *)m->ex_h + R * sizeof(int),
                        (size_t)n * sizeof(CuSteerRow), cudaMemcpyHostToDevice,
                        m->dev->stream) != cudaSuccess)
        m->failed = 1;
}

/* LoRA for targets ts[0..nt) of part layer i, all reading x (n rows), into ys[] (one
 * launch: cu_lora). */
static void lora_group(CuModel *m, int i, const int *ts, int nt, const float *x, float *const *ys,
                       int n) {
    CuLoraGroup g;
    memset(&g, 0, sizeof(g));
    int in = 0;
    for (int j = 0; j < nt; j++) {
        lora_shape(m, &m->L[i], ts[j], &in, &g.d[j]);
        g.tab[j] = m->lora_tab_d + ((size_t)i * CU_LORA_TARGETS + ts[j]) * m->n_slots;
        g.y[j] = ys[j];
    }
    g.nt = nt;
    CHK(cu_lora((void *)m->dev->stream, x, &g, (const int *)m->ex_d, m->ex_t, in, n));
}

/* Steering after part layer i for n rows of x. */
static void record_steer(CuModel *m, int i, int n) {
    CHK(cu_steer((void *)m->dev->stream, m->x,
                 (const CuSteerRow *)((const char *)m->ex_d + (size_t)m->max_rows * sizeof(int)),
                 m->dim, n, m->l0 + i));
    m->xh_of = m->xq_of = m->xr_of = NULL;
}

/* Gemma's post-norms and Granite's residual scale (one rank: tensor parallel refuses both):
 * x += residual_scale * rmsnorm(wt . in + b) by the norm w, as qwen3moe_attention.c and ffn.c
 * order them; b NULL: no bias, w NULL: no norm, a zero residual_scale: 1.
 * lt: the LoRA target of wt at part layer li (-1: none), whose delta goes
 * in before the bias and the norm, as on the CPU. */
static void post_norm(CuModel *m, const CuW *wt, const float *in, const float *w,
                      const float *b, int n, int li, int lt) {
    void *st = (void *)m->dev->stream;
    const float rs = m->cfg->residual_scale;
    mm(m, wt, in, m->xb, n, 0);
    if (m->lora_on && lt >= 0) {
        float *ys[1] = { m->xb };
        lora_group(m, li, &lt, 1, in, ys, n);
    }
    if (b) CHK(cu_add_bias(st, m->xb, b, n, m->dim));
    if (w) CHK(cu_rmsnorm(st, m->xb, w, m->xb, m->dim, n, m->cfg->rms_norm_eps));
    if (rs > 0.0f) CHK(cu_scale(st, m->xb, (size_t)n * m->dim, 0, rs));
    CHK(cu_add_bias(st, m->x, m->xb, 1, n * m->dim));
    m->xh_of = m->xq_of = m->xr_of = NULL;
}

/* m->xb = the RMSNorm of m->x's n rows by w, as the input of the ws's
 * matmuls (fix 1 of w9-gpufill): when one of them reads it as F16, the
 * norm writes m->xh too, with the bits cu_f32_to_f16 would give it, and
 * F32 only for the rows a GEMV reads. So no projection's output changes,
 * and the prompt rows skip a conversion pass and an F32 write. */
static void norm_rows(CuModel *m, const float *w, const CuW *const *ws, int nw, int n) {
    void *st = (void *)m->dev->stream;
    const float eps = m->cfg->rms_norm_eps;
    int h = 0, r32 = 0;
    for (int i = 0; i < nw; i++) {
        const int f = mm_f32_rows(m, ws[i], n);
        h |= mm_reads_xh(m, ws[i], n);
        if (f > r32) r32 = f;
    }
    m->xh_of = m->xq_of = m->xr_of = NULL;
    if (!h) {
        CHK(cu_rmsnorm(st, m->x, w, m->xb, m->dim, n, eps));
        return;
    }
    /* LoRA's shrink reads every row of xb in F32. */
    CHK(cu_rmsnorm_h(st, m->x, w, m->xb, m->xh, m->dim, n, m->lora_on ? n : r32, eps));
    m->xh_of = m->xb;
}

/* Rows a piece of a deferred step's embedding takes (record_in_pieces):
 * 2048 rows of Llama-3.2-1B embed in about 1.7 ms on an L4 host and
 * copy in 1.25 ms, so 8 pieces put all but the last piece's copy under
 * the embedding. */
#define CU_EMBED_PIECES 8

static void embed_row(const Config *cfg, const TransformerWeights *w, float *out, int t, int dim);

/* Device rows [i0, i1) of a deferred step (stage_meta's rows_deferred):
 * each its step row's embedding, as stage_meta writes one. */
static void embed_rows(CuModel *m, int i0, int i1) {
    const int dim = m->dim;
    for (int i = i0; i < i1; i++) {
        float *row = (float *)(void *)m->meta_h + (size_t)i * dim;
        const int t = m->step_tokens[m->row_src[i]];
        if (t < 0 || t >= m->vocab) memset(row, 0, (size_t)dim * 4);
        else embed_row(m->cfg, m->w, row, t, dim);
    }
}

/* A deferred step's rows: embedded piece by piece, each piece's copy
 * queued as soon as it is written, so the copies run under the rest of
 * the embedding. meta_h is free to write: the previous step's copies out
 * of it ran before its end, which was collected before this begin. */
static void record_in_pieces(CuModel *m, int n) {
    cudaStream_t s = m->dev->stream;
    const size_t rb = (size_t)m->dim * 4;
    const int per = (n + CU_EMBED_PIECES - 1) / CU_EMBED_PIECES;
    for (int i0 = 0; i0 < n; i0 += per) {
        const int i1 = i0 + per < n ? i0 + per : n;
        embed_rows(m, i0, i1);
        if (cudaMemcpyAsync((char *)m->x + (size_t)i0 * rb, m->meta_h + (size_t)i0 * rb,
                            (size_t)(i1 - i0) * rb, cudaMemcpyHostToDevice, s) != cudaSuccess)
            m->failed = 1;
    }
    m->rows_deferred = 0;
}

/* out = wt . x for n rows: an F32 tail weight on the F32 GEMV (cu_gemv_wide, each row's bits
 * its own at any row count), any other on mm(). */
static void tail_mm(CuModel *m, const CuW *wt, const float *x, float *out, int n) {
    if (wt->wt != CU_WT_F32) {
        mm(m, wt, x, out, n, 0);
        return;
    }
    CHK(cu_gemv_wide((void *)m->dev->stream, wt->q, CU_WT_F32, x, out, wt->n, wt->d, n, 0));
}

/* Gemma 4's per-layer embedding rows of the step (gemma4_ple_rows) into g4_ple: the
 * projection of the scaled embedding rows x, each layer's slice RMS-normed (the norm's
 * weight carries the 1 / sqrt(2); eps rms_norm_eps x dim, the CPU's form), plus the token
 * rows stage_meta put in meta after the n-gram rows (the Vulkan module's record_g4_ple). */
static void record_g4_ple(CuModel *m, int n) {
    void *st = (void *)m->dev->stream;
    const Config *cfg = m->cfg;
    const size_t R = (size_t)m->max_rows;
    const float *tok = (const float *)(const void *)(m->meta_d + R * (size_t)m->dim * 4 +
                                                     meta_ints_bytes(R) + R * (size_t)m->ple_w * 4);
    tail_mm(m, &m->g4_mp, m->x, m->g4_ple, n);
    CHK(cu_rmsnorm(st, m->g4_ple, m->g4_pn, m->g4_ple, cfg->ple_dim, n * cfg->n_layers,
                   cfg->rms_norm_eps * (float)m->dim));
    CHK(cu_add_bias(st, m->g4_ple, tok, 1, n * m->g4_pw));
    m->xh_of = m->xq_of = m->xr_of = NULL;
}

/* Gemma 4's per-layer embedding tail of layer y, part layer l, for n rows of x
 * (gemma4_layer_tail before its output scale): gate = GELU(inp_gate . x) times layer l's
 * slice of g4_ple (copied out contiguous), then x += post_norm(proj . gate). */
static void record_g4_tail(CuModel *m, const CuLayer *y, int l, int n) {
    void *st = (void *)m->dev->stream;
    const size_t pd = (size_t)m->cfg->ple_dim;
    tail_mm(m, &y->pg, m->x, m->g4_gate, n);
    CHK(cudaMemcpy2DAsync(m->g4_sl, pd * 4, m->g4_ple + (size_t)l * pd, (size_t)m->g4_pw * 4,
                          pd * 4, (size_t)n, cudaMemcpyDeviceToDevice, (cudaStream_t)st) ==
                cudaSuccess ? 0 : -1);
    CHK(cu_act_mul(st, m->g4_gate, m->g4_sl, (size_t)n * pd, 2));
    m->xh_of = m->xq_of = m->xr_of = NULL;
    tail_mm(m, &y->pp, m->g4_gate, m->xb, n);
    CHK(cu_rmsnorm(st, m->xb, y->ppn, m->xb, m->dim, n, m->cfg->rms_norm_eps));
    CHK(cu_add_bias(st, m->x, m->xb, 1, n * m->dim));
    m->xh_of = m->xq_of = m->xr_of = NULL;
}

/* Qwen4's conv ring rows a slot (ple_hist's: the dilated conv's reach plus the row). */
static size_t ple_ring_rows(const CuModel *m) {
    return (size_t)(m->q4->conv_k - 1) * (size_t)m->q4->ngram + 1;
}

/* The draft undo's snapshot, at an armed step's start (after the list copy, before the first
 * layer): each listed slot's rs and cs into rb_snap ([slot][rs | cs]) and Qwen4's conv ring
 * into rb_ple, by the device's slot list (rb_list_d after the rows), so a graph serves any. */
static void record_rb_snapshot(CuModel *m) {
    void *st = (void *)m->dev->stream;
    const size_t rsf = (size_t)m->n_lin * (size_t)m->nv * (size_t)m->ss * (size_t)m->ss;
    const size_t csf = (size_t)m->n_lin * (size_t)(m->ck - 1) * (size_t)m->conv;
    const int *slots = m->rb_list_d + m->rb_cap + 1;
    if (cudaMemcpyAsync(m->rb_list_d, m->rb_list_h, rb_step_ints(m->n_slots, m->rb_cap) * 4,
                        cudaMemcpyHostToDevice, m->dev->stream) != cudaSuccess)
        m->failed = 1;
    CHK(cu_list_rows(st, m->rs, m->rb_snap, slots, m->n_slots, (int)rsf, rsf, rsf + csf, 2));
    CHK(cu_list_rows(st, m->cs, m->rb_snap + rsf, slots, m->n_slots, (int)csf, csf, rsf + csf,
                     2));
    if (m->rb_ple) {
        const size_t hf = ple_ring_rows(m) * (size_t)m->wide;
        CHK(cu_list_rows(st, m->ple_hist, m->rb_ple, slots, m->n_slots, (int)hf, hf, hf, 2));
    }
}

/* Linear layer li's qkv, beta and alpha rows of the armed slots' listed rows into their
 * records (entry k of the list: rb_qkv [li][k][conv], rb_beta and rb_alpha [li][k][nv]). */
static void record_rb_rows(CuModel *m, int li) {
    void *st = (void *)m->dev->stream;
    const size_t cap = (size_t)m->rb_cap, cw = (size_t)m->conv, nv = (size_t)m->nv;
    CHK(cu_list_rows(st, m->sqkv, m->rb_qkv + (size_t)li * cap * cw, m->rb_list_d, m->rb_cap,
                     m->conv, 0, 0, 0));
    CHK(cu_list_rows(st, m->sbeta, m->rb_beta + (size_t)li * cap * nv, m->rb_list_d, m->rb_cap,
                     m->nv, 0, 0, 0));
    CHK(cu_list_rows(st, m->salpha, m->rb_alpha + (size_t)li * cap * nv, m->rb_list_d,
                     m->rb_cap, m->nv, 0, 0, 0));
}

/* A step's pieces, queued on m's stream: the meta copy in (record_in),
 * layer l (record_layer), the head or the hidden rows out (record_out).
 * record_step queues them in order; a tensor-parallel group without
 * graphs interleaves its ranks' layers (cu_tp_begin). */
static void record_in(CuModel *m, int n) {
    cudaStream_t s = m->dev->stream;
    size_t off = (size_t)m->max_rows * m->dim * 4;
    /* pos, slot, idx, blocks, the rest, ord and the n-gram rows in one
     * copy, then the rows. */
    if (cudaMemcpyAsync(m->meta_d + off, m->meta_h + off,
                        meta_ints_bytes((size_t)m->max_rows) +
                            (size_t)n * (m->ple_w + m->g4_pw) * 4,
                        cudaMemcpyHostToDevice, s) != cudaSuccess)
        m->failed = 1;
    /* The block tables: the row offsets and at most one sequence's entries a row, a size of
     * n alone, so a graph of n rows copies what any step of n rows wrote (stage_tables). */
    const size_t seqs = (size_t)(n < m->n_slots ? n : m->n_slots);
    const size_t tb = ((size_t)m->max_rows + seqs * m->max_blocks) * 4;
    if (cudaMemcpyAsync(m->tbl_d, m->tbl_h, tb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        (m->swa && cudaMemcpyAsync(m->tbl_d + m->tbl_ints, m->tbl_h + m->tbl_ints, tb,
                                   cudaMemcpyHostToDevice, s) != cudaSuccess))
        m->failed = 1;
    if (m->rows_deferred)
        record_in_pieces(m, n);
    else if (cudaMemcpyAsync(m->x, m->meta_h, (size_t)n * m->dim * 4, cudaMemcpyHostToDevice,
                             s) != cudaSuccess)
        m->failed = 1;
    extras_copy(m, n);
    /* Qwen4: every stream starts as the row's embedding. */
    if (m->q4) CHK(cu_hc_combine((void *)s, m->res, m->x, NULL, n, m->q4_hc, m->dim));
    if (m->g4_pw > 0) record_g4_ple(m, n);
    if (m->rb_on) record_rb_snapshot(m);
}

/* Layer l's attention, its residual add included (record_attn), and its
 * FFN (record_ffn); record_layer queues both. The MoE split queues a host
 * layer's attention only and hands its rows to the host (record_seg). */
/* Qwen3.5's Gated DeltaNet layer l for n rows (qwen35_attention.c's
 * q35_linear_rows): x += out . gated_norm(recurrence(conv(qkv))), the
 * state in rs and cs (cu_q35_conv, cu_q35_delta, rows in step order). */
static void record_linear(CuModel *m, int l, int n) {
    void *st = (void *)m->dev->stream;
    const int R = m->max_rows;
    const int *pos = (const int *)(m->meta_d + (size_t)R * m->dim * 4), *slot = pos + R;
    const int *ord = pos + 6 * R;
    const CuLayer *y = &m->L[l];
    /* Step 1: the input norm and the four projections from it. */
    const CuW *in[4] = { &y->lqkv, &y->lz, &y->la, &y->lb };
    if (!m->q4) norm_rows(m, y->rms_att, in, 4, n);
    mm(m, &y->lqkv, m->xb, m->sqkv, n, 0);
    mm(m, &y->lz, m->xb, m->sz, n, 0);
    tail_mm(m, &y->lb, m->xb, m->sbeta, n);
    tail_mm(m, &y->la, m->xb, m->salpha, n);
    if (m->rb_on) record_rb_rows(m, y->li);
    /* Step 2: the causal conv + SiLU, then the recurrence and gated norm. */
    CHK(cu_q35_conv(st, m->sqkv, m->sconv, m->cs, y->lconv, pos, slot, ord, n, m->conv, m->ck,
                    y->li, m->n_lin, 0));
    CHK(cu_q35_delta(st, m->sconv, m->sz, m->sbeta, m->salpha, m->rs, m->score, y->lssm_a,
                     y->ldtb, y->lnorm, pos, slot, ord, n, m->nkh, m->nv, y->li, m->n_lin,
                     m->q35 == 2, m->q4 != NULL, m->cfg->rms_norm_eps, m->n_slots));
    /* Step 3: x += out . core. */
    m->xh_of = m->xq_of = m->xr_of = NULL;
    mm(m, &y->lout, m->score, m->x, n, 1);
}

/* Qwen4's indexer on full layer y (qwen4_qsa_rows): every row's raw key into
 * its slot's keys, the blocks the rows complete pooled, then each row's
 * queries normed and rotated, its blocks scored and picked (cu_qsa_pick:
 * none while the row's blocks fit the budget), and the rows with picks
 * attend to those cells only (cu_attention_sel over m->att's dense rows).
 * xb holds the block's input (the mixer's output). */
static void record_qsa(CuModel *m, const CuLayer *y, int n, float scale) {
    void *st = (void *)m->dev->stream;
    const int R = m->max_rows, d = m->qsa_d, S = m->n_slots;
    const int *pos = (const int *)(m->meta_d + (size_t)R * m->dim * 4), *slot = pos + R;
    const size_t nb = (size_t)m->max_seq / m->qsa_ratio + 1;
    float *raw = m->qsa_raw + (size_t)y->qi * S * m->max_seq * d;
    float *pool = m->qsa_pool + (size_t)y->qi * S * nb * d;
    const float eps = m->cfg->rms_norm_eps;
    mm(m, &y->xk, m->xb, m->qsa_kr, n, 0);
    CHK(cu_qsa_store(st, m->qsa_kr, raw, pool, y->xkn, m->qsa_freq, pos, slot, n, d,
                     m->qsa_ratio, m->max_seq, m->qsa_rot, eps));
    mm(m, &y->xq, m->xb, m->qsa_q, n, 0);
    CuRope rq = { 1, m->qsa_rot, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0 };
    CHK(cu_qk_norm(st, m->qsa_q, NULL, NULL, y->xqn, NULL, n, m->qsa_h, 0, 0, d, eps));
    CHK(cu_rope(st, m->qsa_q, NULL, pos, m->qsa_freq, n, m->qsa_h, 0, d, &rq));
    CHK(cu_qsa_pick(st, m->qsa_q, pool, pos, slot, m->qsa_score, m->qsa_sel, m->qsa_nsel, n,
                    m->qsa_h, d, m->qsa_ratio, m->qsa_top, m->max_seq, m->qsa_stride));
    CHK(cu_attention_sel(st, m->q, m->kc, m->vc, m->kv_q8 ? &m->kv_sc : NULL, m->tbl_d, m->qsa_sel,
                         m->qsa_nsel, m->att, n, m->nq, y->nk, y->hd, m->max_seq, y->kv_ofs,
                         m->pos_elems, m->qsa_stride, scale));
}

/* An absorbed MLA layer's attention for n rows (mla_absorbed_forward_rows' order, the Vulkan
 * module's record_mla): x += wo . v_b(attention over the latent cache of q_abs = k_b . q_nope
 * and q_pe). A position's KV row is [rmsnorm(c) | rope(k_pe)] (cu_kv_store with one head of
 * lora + rope, K only); each head's k_b and v_b run as cu_moe_gemv "experts" over the step's
 * (row, head) entries, sorted by head once a step (cu_moe_sort on mpick). */
static void record_mla(CuModel *m, int l, int n) {
    void *st = (void *)m->dev->stream;
    const Config *cfg = m->cfg;
    const CuLayer *y = &m->L[l];
    const int dim = m->dim, R = m->max_rows, nq = m->nq, lora = m->mla_lora;
    const int rope = m->mla_rope, nope = m->mla_nope, vd = m->mla_v, qw = nope + rope;
    const int kw = lora + rope, E = n * nq;
    const float eps = cfg->rms_norm_eps;
    const int *pos = (const int *)(m->meta_d + (size_t)R * dim * 4);
    /* Step 1: the input norm, the KV compression and the query (or its LoRA). norm_rows leaves
     * the prompt rows of xb only in xh (F16), so both matmuls on xb run before the query
     * LoRA's q_b converts mqr into xh. */
    const CuW *in1[2] = { m->mla_ql > 0 ? &y->mqa_w : &y->mq_w, &y->mla_kv };
    norm_rows(m, y->rms_att, in1, 2, n);
    mm(m, &y->mla_kv, m->xb, m->mla_in, n, 0);
    if (m->mla_ql > 0) {
        mm(m, &y->mqa_w, m->xb, m->mqr, n, 0);
        CHK(cu_rmsnorm(st, m->mqr, y->mqa_n, m->mqr, m->mla_ql, n, eps));
        mm(m, &y->mq_w, m->mqr, m->mq, n, 0);
    } else {
        mm(m, &y->mq_w, m->xb, m->mq, n, 0);
    }
    /* Step 2: the latent's norm (each row's first lora, in place), then RoPE on q_pe (each
     * head's last rope of qw) and k_pe (the row's last rope of kw), NORM pairs with YaRN. */
    CHK(cu_mla_rows(st, m->mla_in, y->mla_n, NULL, n, lora, kw, 0, 0, 0, eps, 0));
    CHK(cu_rope(st, m->mq + nope, m->mla_in + lora, pos, m->mla_freq, n, nq, 1, qw, &m->mla_rp));
    /* Step 3: the cache row [c | k_pe] at each row's position (K only). */
    CHK(cu_kv_store(st, m->mla_in, NULL, m->kc, NULL, NULL, pos, m->tbl_d, n, 1, kw, m->max_seq,
                    y->kv_ofs, m->pos_elems));
    /* Step 4: q_nope compact, q_abs = k_b[h] . q_nope[h] into mlat, then [q_abs | q_pe] into
     * the attention's query rows. The entries sort by head once for both stacks. */
    CHK(cu_mla_rows(st, m->mq, NULL, m->mqn, E, nope, qw, 0, nope, 0, 0.0f, 1));
    CHK(cu_moe_sort(st, m->mpick, m->meid, m->meer, m->mofs, E, nq));
    CHK(cu_moe_gemv(st, y->mkb, y->skb, y->tkb, m->mqn, m->mlat, m->mofs, m->meer, nope, lora, nq,
                    1, E, 1, 1));
    CHK(cu_mla_rows(st, m->mlat, NULL, m->mqa, E, lora, lora, 0, kw, 0, 0.0f, 1));
    CHK(cu_mla_rows(st, m->mq, NULL, m->mqa, E, rope, qw, nope, kw, lora, 0.0f, 1));
    /* Step 5: the attention, a block a (row, head), into each entry's latent sum. */
    CHK(cu_attn_mla(st, m->mqa, m->kc, pos, m->tbl_d, m->mlat, n, nq, kw, lora, m->max_seq,
                    y->kv_ofs, m->pos_elems, m->mla_scale));
    /* Step 6: each head's v_b over its latent sum into att, then x += wo . att. */
    CHK(cu_moe_gemv(st, y->mvb, y->svb, y->tvb, m->mlat, m->att, m->mofs, m->meer, lora, vd, nq, 1,
                    E, 1, 1));
    m->xh_of = m->xq_of = m->xr_of = NULL;
    if (cfg->residual_scale > 0.0f) {
        post_norm(m, &y->wo, m->att, NULL, NULL, n, l, -1);
        return;
    }
    mm(m, &y->wo, m->att, m->x, n, 1);
}

/* An LFM2 short-conv layer for n rows (nemotron_h.c's shortconv_rows): [b | c | x] =
 * in_proj(rmsnorm(x)), then x += out_proj(c * conv(b * x)), the history in scs
 * (cu_q35_conv's gated form, rows in step order). */
static void record_sconv(CuModel *m, int l, int n) {
    void *st = (void *)m->dev->stream;
    const int R = m->max_rows;
    const int *pos = (const int *)(m->meta_d + (size_t)R * m->dim * 4), *slot = pos + R;
    const int *ord = pos + 6 * R;
    const CuLayer *y = &m->L[l];
    const CuW *in[1] = { &y->sc_in };
    norm_rows(m, y->rms_att, in, 1, n);
    mm(m, &y->sc_in, m->xb, m->sbcx, n, 0);
    CHK(cu_q35_conv(st, m->sbcx, m->sco, m->scs, y->sc_conv, pos, slot, ord, n, m->dim, m->sc_k,
                    y->si, m->n_sc, 1));
    m->xh_of = m->xq_of = m->xr_of = NULL;
    mm(m, &y->sc_out, m->sco, m->x, n, 1);
}

static void record_attn(CuModel *m, int l, int n) {
    if (m->L[l].lin) {
        record_linear(m, l, n);
        return;
    }
    if (m->L[l].sc) {
        record_sconv(m, l, n);
        return;
    }
    if (m->mla) {
        record_mla(m, l, n);
        return;
    }
    void *st = (void *)m->dev->stream;
    const Config *cfg = m->cfg;
    int dim = m->dim, R = m->max_rows;
    const CuLayer *y = &m->L[l];
    /* The layer's own shape (Gemma 4's layers differ in head width and KV heads). A layer that
     * reads an earlier layer's KV (kv_src) computes Q alone: its K stays as it is (the rope
     * below rotates it unread) and its attention reads the source's cells. */
    const int hd = y->hd, nk = y->nk, own_kv = y->kv_src < 0;
    const CuLayer *kl = own_kv ? y : &m->L[y->kv_src];   /* the layer whose KV it reads */
    const int kv_ofs = kl->kv_ofs;
    /* Its kind's blocks: the sliding layers' own (CuModel.swa), else the part's. */
    void *const kc = kl->kv_kind ? m->kc_swa : m->kc, *const vc = kl->kv_kind ? m->vc_swa : m->vc;
    const int *const tbl = kl->kv_kind ? m->tbl_d + m->tbl_ints : m->tbl_d;
    const int pe = kl->kv_kind ? m->pos_elems_swa : m->pos_elems;
    float scale = cfg->attn_scale > 0.0f ? cfg->attn_scale : 1.0f / sqrtf((float)hd);
    float eps = cfg->rms_norm_eps;
    const int *pos = (const int *)(m->meta_d + (size_t)R * dim * 4), *slot = pos + R, *idx = slot + R;
    const int *blocks = idx + R, *rest = blocks + 2 * R;
    /* A DFlash draft's block rows attend to every row of their block (cu_model_draft_block's
     * attention ends, by device row): K, V and RoPE stay at the rows' positions. */
    const int *apos = m->dfc.q ? m->ctx_d + 3 * R : pos;
    float *part = m->attn_split > 1 && m->n_rest <= CU_GEMV_MAX_ROWS ? m->attn_part : NULL;
    const int *rmap = m->n_blocks > 0 ? rest : NULL;
    const CuW *qkv[3] = { &y->wq, &y->wk, &y->wv };
    if (!m->q4) norm_rows(m, y->rms_att, qkv, !own_kv ? 1 : y->no_wv ? 2 : 3, n);
    /* Qwen3.5: wq gives each head's Q and its output gate, split here. */
    if (!own_kv) {
        mm(m, &y->wq, m->xb, m->q, n, 0);
    } else if (y->no_wv || !qkv_segs(m, y, n)) {
        mm(m, &y->wq, m->xb, m->q35 ? m->qg : m->q, n, 0);
        mm(m, &y->wk, m->xb, m->k, n, 0);
        if (!y->no_wv) mm(m, &y->wv, m->xb, m->v, n, 0);
    }
    /* LoRA's q, k and v deltas, before the biases, norms and RoPE (attention.c's order). */
    if (m->lora_on) {
        static const int T_QKV[3] = { LORA_TARGET_Q, LORA_TARGET_K, LORA_TARGET_V };
        float *ys[3] = { m->q, m->k, m->v };
        lora_group(m, l, T_QKV, 3, m->xb, ys, n);
    }
    /* No attn_v (Gemma 4's global layers): V is K's projection, before K's norm and RoPE
     * (qwen3moe_attention.c's order). */
    if (own_kv && y->no_wv)
        CHK(cudaMemcpyAsync(m->v, m->k, (size_t)n * (size_t)y->kvd * 4, cudaMemcpyDeviceToDevice,
                            (cudaStream_t)st) == cudaSuccess ? 0 : -1);
    if (m->q35) CHK(cu_q35_gate(st, m->qg, m->q, n, m->nq, hd, 0));
    if (y->bq) {
        CHK(cu_add_bias(st, m->q, y->bq, n, m->qd));
        CHK(cu_add_bias(st, m->k, y->bk, n, m->kv_dim));
        CHK(cu_add_bias(st, m->v, y->bv, n, m->kv_dim));
    }
    /* Gemma 4's V norm (no weight) rides along as nk more heads. */
    if (y->qn)
        CHK(cu_qk_norm(st, m->q, m->k, m->v, y->qn, y->kn, n, m->nq, nk,
                       cfg->v_norm && own_kv ? nk : 0, hd, eps));
    const int own = m->freq_swa && config_layer_is_swa(cfg, m->l0 + l);
    /* SmolLM3's NoPE layers leave Q and K unrotated (qwen3moe_attention.c's q3_rope). */
    if (!config_layer_is_nope(cfg, m->l0 + l))
        CHK(cu_rope(st, m->q, m->k, pos, own ? m->freq_swa : m->freq, n, m->nq, nk, hd,
                    own ? &m->rope_swa : &m->rope));
    const CuAttnOpt ao = { config_layer_is_swa(cfg, m->l0 + l) ? cfg->swa_window : 0, y->sinks,
                           cfg->attn_softcap };
    const CuKvScales *ksc = !m->kv_q8 ? NULL : kl->kv_kind ? &m->kv_sc_swa : &m->kv_sc;
    if (own_kv)
        CHK(cu_kv_store(st, m->k, m->v, kc, vc, ksc, pos, tbl, n, nk, hd, m->max_seq, kv_ofs, pe));
    CHK(cu_attention_rows(st, m->q, kc, vc, ksc, apos, tbl, m->att, blocks, m->n_blocks, m->nq, nk,
                          hd, m->max_seq, kv_ofs, pe, scale, &ao));
    CHK(cu_attention(st, m->q, kc, vc, ksc, apos, tbl, m->att, part, m->n_rest, m->nq, nk, hd,
                     m->max_seq, kv_ofs, pe, scale, m->n_split, m->attn_chunk, rmap, &ao));
    /* Qwen4's sparse attention: rows past the indexer's budget attend to their
     * picked cells only, over the dense output just written. */
    if (y->qsa) record_qsa(m, y, n, scale);
    if (m->q35) CHK(cu_q35_gate(st, m->qg, m->att, n, m->nq, hd, 1));
    if (y->post_att || cfg->residual_scale > 0.0f) {
        post_norm(m, &y->wo, m->att, y->post_att, y->bo, n, l, LORA_TARGET_O);
        return;
    }
    tp_out(m, &y->wo, m->att, n);
    /* LoRA's o delta into the residual, where wo's product went, before the bias. */
    if (m->lora_on) {
        static const int T_O[1] = { LORA_TARGET_O };
        float *ys[1] = { m->x };
        lora_group(m, l, T_O, 1, m->att, ys, n);
        m->xh_of = m->xq_of = m->xr_of = NULL;
    }
    if (y->bo) CHK(cu_add_bias(st, m->x, y->bo, n, dim));
}

/* GPT-OSS's gate and up biases (ex->b1, ex->b3) on E sorted entries of
 * gate g and up u, before the act (moe_experts.c adds them to the
 * projections); no-ops for an expert set without biases. */
static void moe_gate_bias(CuModel *m, const CuExperts *ex, float *g, float *u, const int *eid,
                          const int *er, int E) {
    void *st = (void *)m->dev->stream;
    if (ex->b1) CHK(cu_moe_bias(st, g, ex->b1, eid, er, E, m->ehid, 0));
    if (ex->b3) CHK(cu_moe_bias(st, u, ex->b3, eid, er, E, m->ehid, 0));
}

/* Rows [r0, r0 + rows) of the step through the routed experts, their
 * picks and weights already in m->pick and m->wgt (cu_moe_route): the
 * rows' entries grouped by expert, gate and up for every entry from its
 * row of xb, the gate, and down into its entries of m->ey, on the F16
 * tensor cores (gemm: cu_moe_gemm, row 5-123) or the GEMV (K-quants on
 * 8-bit activations, cu_moe_gemv_kq8, row 5-240; else cu_moe_gemv). An entry's
 * result depends on its row and the kernel alone, not on the other
 * entries, so rows split over two calls of one kernel get the bits of
 * one call. Each expert's weights are read once a call for all the
 * entries that picked it. */
static void moe_rows(CuModel *m, const CuExperts *ex, int r0, int rows, int gemm) {
    void *st = (void *)m->dev->stream;
    const int dim = m->dim, k = m->top_k, E = rows * k, eh = m->ehid, ne = m->ne;
    const size_t e0 = (size_t)r0 * k;
    const float *xb = m->xb + (size_t)r0 * dim;
    float *g = m->eh + e0 * eh, *u = m->eh2 + e0 * eh, *y = m->ey + e0 * dim;
    const int *o = m->eofs, *er = m->eer + e0, *eid = m->eid + e0;
    CHK(cu_moe_sort(st, m->pick + e0, m->eid + e0, m->eer + e0, m->eofs, E, ne));
    if (gemm) {
        /* Down reads the activated gate as F16, converted into u's buffer,
         * which act_mul is done with. */
        CHK(cu_f32_to_f16(st, xb, m->xh, (size_t)rows * dim));
        m->xh_of = NULL;   /* xh holds these rows only */
        CHK(cu_moe_gemm(st, ex->e1, ex->s13, ex->t13, m->xh, g, o, er, dim, eh, ne, k, rows, 1, 0));
        CHK(cu_moe_gemm(st, ex->e3, ex->s13, ex->t13, m->xh, u, o, er, dim, eh, ne, k, rows, 1, 0));
        moe_gate_bias(m, ex, g, u, eid, er, E);
        CHK(cu_act_mul(st, g, u, (size_t)E * eh, m->cfg->act_type));
        CHK(cu_f32_to_f16(st, g, u, (size_t)E * eh));
        CHK(cu_moe_gemm(st, ex->e2, ex->s2, ex->t2, u, y, o, er, eh, dim, ne, k, rows, 0, 1));
    } else {
        /* K-quant experts on 8-bit activations, as mm()'s cu_gemv_kq8: the
         * rows of xb (quantized once a buffer, m->xq_of), and down's input
         * into u's buffer, which act_mul is done with. */
        const int q13 = m->q8_act && expert_kq(ex->t13), q2 = m->q8_act && expert_kq(ex->t2);
        if (q13 && (m->xq_of != xb || m->xq_rows != rows || !m->xq_k)) {
            CHK(cu_quant_q8k(st, xb, m->xq, dim, rows));
            m->xq_of = xb;
            m->xq_rows = rows;
            m->xq_k = 1;
        }
        if (q13) {
            CHK(cu_moe_gemv_kq8(st, ex->e1, ex->s13, ex->t13, m->xq, g, eid, o, er, dim, eh, k, E,
                                rows, 1, 0));
            CHK(cu_moe_gemv_kq8(st, ex->e3, ex->s13, ex->t13, m->xq, u, eid, o, er, dim, eh, k, E,
                                rows, 1, 0));
        } else {
            CHK(cu_moe_gemv(st, ex->e1, ex->s13, ex->t13, xb, g, o, er, dim, eh, ne, k, E, 1, 0));
            CHK(cu_moe_gemv(st, ex->e3, ex->s13, ex->t13, xb, u, o, er, dim, eh, ne, k, E, 1, 0));
        }
        moe_gate_bias(m, ex, g, u, eid, er, E);
        CHK(cu_act_mul(st, g, u, (size_t)E * eh, m->cfg->act_type));
        if (q2) {
            CHK(cu_quant_q8k(st, g, u, eh, E));
            CHK(cu_moe_gemv_kq8(st, ex->e2, ex->s2, ex->t2, u, y, eid, o, er, eh, dim, k, E, E, 0,
                                1));
        } else {
            CHK(cu_moe_gemv(st, ex->e2, ex->s2, ex->t2, g, y, o, er, eh, dim, ne, k, E, 0, 1));
        }
    }
    if (ex->b2) CHK(cu_moe_bias(st, y, ex->b2, eid, er, E, dim, 1));
}

/* The shared expert of a device MoE layer for n rows of m->xb: m->shy = w2 . (act(w1 . xb)
 * * (w3 . xb)) on mm()'s kernels (a dense FFN's), and with a gate (Qwen2-MoE) m->shl =
 * shg . xb per row in f32 on the router's GEMV, whose bits do not depend on the step's rows.
 * cu_moe_combine adds sigmoid(shl) * shy after the routed sum, the CPU's order (moe_ffn.c
 * shared_expert_weight). */
static void record_shared(CuModel *m, const CuExperts *ex, int n) {
    void *st = (void *)m->dev->stream;
    if (ex->shg) CHK(cu_gemv_wide(st, ex->shg, CU_WT_F32, m->xb, m->shl, m->dim, 1, n, 0));
    tail_mm(m, &ex->sh1, m->xb, m->hb, n);
    tail_mm(m, &ex->sh3, m->xb, m->hb2, n);
    CHK(cu_act_mul(st, m->hb, m->hb2, (size_t)n * ex->sh1.d, m->cfg->act_type));
    tail_mm(m, &ex->sh2, m->hb, m->shy, n);
}

/* Layer y's routed experts for n rows of m->xb into the residual m->x, as
 * vk_model.c's record_moe_set: the router's logits in f32 on the GEMV,
 * whose bits do not depend on the step's rows (never F16 inputs: a
 * rounded logit can change a row's picks), top-k picks and weights, the
 * experts (moe_rows), and the picks' outputs weighted into x in pick
 * order. The experts' kernel follows a row's role, as mm()'s (row 5-181):
 * the decode rows (the first n_gr, stage_meta's device order) take the
 * kernel of their own count, cu_moe_gemm from moe_gemm_from()'s rows, and
 * the prompt rows cu_moe_gemm wherever the device runs it. So a decode row's
 * bits do not depend on the step's prompt rows, and a prompt row's not on
 * how its prompt is chunked. A streamed step reads the picks between the
 * two halves (st_ffn). */
static void record_moe_route(CuModel *m, const CuExperts *ex, int n) {
    void *st = (void *)m->dev->stream;
    if (ex->sh1.q) record_shared(m, ex, n);
    /* Gemma 4: the router reads rms(x) * router_scale / sqrt(dim) (g4a, record_g4_moe). */
    CHK(cu_gemv_wide(st, ex->router, CU_WT_F32, ex->rsc ? m->g4a : m->xb, m->rlog, m->dim, m->ne,
                     n, 0));
    CHK(cu_moe_route(st, m->rlog, ex->rb, ex->esc, m->pick, m->wgt, n, m->ne, m->top_k,
                     m->moe_gating, m->moe_norm, m->moe_scale, ex->psb, m->moe_grp,
                     m->moe_grp_used));
}

static void record_moe_experts(CuModel *m, const CuExperts *ex, int n) {
    void *st = (void *)m->dev->stream;
    const int gemm = m->dev->kq_gemm && !m->kq_off, nd = m->n_gr < n ? m->n_gr : n;
    const int from = moe_gemm_from(m, ex->t13, ex->t2);
    /* By count where every row is a decode row, or where no step of the
     * part reaches cu_moe_gemm by count (as mm(): then a prompt's last row
     * run alone, as a decode row, takes its chunk's kernel). */
    if (nd == n || !gemm || m->max_rows < from) {
        moe_rows(m, ex, 0, n, gemm && n >= from);
    } else if (nd == 0 || nd >= from) {
        moe_rows(m, ex, 0, n, 1);
    } else {
        moe_rows(m, ex, 0, nd, 0);
        moe_rows(m, ex, nd, n - nd, 1);
    }
    /* Gemma 4's routed branch into g4a, beside the dense one (record_g4_moe). */
    CHK(cu_moe_combine(st, ex->rsc ? m->g4a : m->x, m->ey, m->wgt, ex->sh1.q ? m->shy : NULL,
                       ex->sh1.q && ex->shg ? m->shl : NULL, n, m->dim, m->top_k,
                       ex->rsc != NULL));
}

static void record_moe(CuModel *m, const CuExperts *ex, int n) {
    record_moe_route(m, ex, n);
    record_moe_experts(m, ex, n);
}

/* A dense FFN's first half for n rows of x: hb = act(w1 . norm(x)) * (w3 . norm(x)), its
 * down projection's F16 input written straight from the product where it reads one (as
 * norm_rows). */
static void dense_ffn(CuModel *m, const CuLayer *y, int n) {
    void *st = (void *)m->dev->stream;
    const CuW *gu[2] = { &y->w1, &y->w3 };
    norm_rows(m, y->rms_ffn, gu, 2, n);
    mm(m, &y->w1, m->xb, m->hb, n, 0);
    mm(m, &y->w3, m->xb, m->hb2, n, 0);
    /* LoRA's gate and up deltas, before the activation (ffn.c's order). */
    if (m->lora_on) {
        static const int T_GU[2] = { LORA_TARGET_GATE, LORA_TARGET_UP };
        const int i = (int)(y - m->L);
        float *ys[2] = { m->hb, m->hb2 };
        lora_group(m, i, T_GU, 2, m->xb, ys, n);
    }
    /* The rank's share of the FFN (tensor parallel), else the layer's own width (Gemma 4's
     * differ by layer). */
    const size_t hid = m->tp_n > 1 ? (size_t)m->hidden : (size_t)y->hid, hn = (size_t)n * hid;
    if (mm_reads_xh(m, &y->w2, n)) {
        /* LoRA's down shrink reads every row of hb in F32. */
        const size_t f32 = m->lora_on ? (size_t)n : (size_t)mm_f32_rows(m, &y->w2, n);
        CHK(cu_act_mul_h(st, m->hb, m->hb2, m->xh, hn, f32 * hid, m->cfg->act_type));
        m->xh_of = m->hb;
    } else {
        CHK(cu_act_mul(st, m->hb, m->hb2, hn, m->cfg->act_type));
    }
}

/* Gemma 4 26B-A4B's FFN of device layer y for n rows of x, gemma4_moe_ffn's order: the
 * dense GeGLU branch of ffn_norm(x) (dense_ffn's hb, then w2), normed by post_norm_1, into
 * g4b; the router on rms(x) * router_scale / sqrt(dim) (rsc; its input rows in g4a) and
 * the GELU experts on pre_norm_2(x) (xb), each weight times its expert's scale, their sum
 * into g4a (record_moe); then x += post_ffw_norm(g4b + post_norm_2(g4a)). record_ffn
 * applies layer_output_scale after it, as after a dense layer. */
static void record_g4_moe(CuModel *m, const CuLayer *y, int n) {
    void *st = (void *)m->dev->stream;
    const float eps = m->cfg->rms_norm_eps;
    const size_t nd = (size_t)n * m->dim;
    /* The dense branch's down projection (dense_ffn ran the rest). */
    mm(m, &y->w2, m->hb, m->g4b, n, 0);
    CHK(cu_rmsnorm(st, m->g4b, y->ex.pn1, m->g4b, m->dim, n, eps));
    /* The routed branch: the router's rows, then the experts' input. */
    CHK(cu_rmsnorm(st, m->x, y->ex.rsc, m->g4a, m->dim, n, eps));
    CHK(cu_rmsnorm(st, m->x, y->ex.pre2, m->xb, m->dim, n, eps));
    m->xh_of = m->xq_of = m->xr_of = NULL;
    record_moe(m, &y->ex, n);
    /* The two branches into x. */
    CHK(cu_rmsnorm(st, m->g4a, y->ex.pn2, m->g4a, m->dim, n, eps));
    CHK(cu_add_bias(st, m->g4b, m->g4a, 1, (int)nd));
    CHK(cu_rmsnorm(st, m->g4b, y->post_ffn, m->g4b, m->dim, n, eps));
    CHK(cu_add_bias(st, m->x, m->g4b, 1, (int)nd));
    m->xh_of = m->xq_of = m->xr_of = NULL;
}

static void record_ffn(CuModel *m, int l, int n) {
    void *st = (void *)m->dev->stream;
    const CuLayer *y = &m->L[l];
    if (y->ex.router && !y->ex.rsc) {
        if (!m->q4) {
            CHK(cu_rmsnorm(st, m->x, y->rms_ffn, m->xb, m->dim, n, m->cfg->rms_norm_eps));
            m->xh_of = m->xq_of = m->xr_of = NULL;
        }
        record_moe(m, &y->ex, n);
        return;
    }
    dense_ffn(m, y, n);
    const int post = y->post_ffn || m->cfg->residual_scale > 0.0f;
    if (y->ex.rsc) record_g4_moe(m, y, n);
    else if (post) post_norm(m, &y->w2, m->hb, y->post_ffn, NULL, n, l, LORA_TARGET_DOWN);
    else tp_out(m, &y->w2, m->hb, n);
    /* LoRA's down delta, into the residual wo's product went to (a post-norm layer's
     * delta goes inside post_norm). */
    if (m->lora_on && !post && !y->ex.rsc) {
        static const int T_DOWN[1] = { LORA_TARGET_DOWN };
        float *ys[1] = { m->x };
        lora_group(m, l, T_DOWN, 1, m->hb, ys, n);
        m->xh_of = m->xq_of = m->xr_of = NULL;
    }
    /* Gemma 4: the per-layer embedding's tail, then x *= layer_output_scale after the FFN's
     * residual (gemma4_layer_tail). */
    if (y->pg.q) record_g4_tail(m, y, l, n);
    if (y->out_scale != 0.0f) {
        CHK(cu_scale(st, m->x, (size_t)n * m->dim, 0, y->out_scale));
        m->xh_of = m->xq_of = m->xr_of = NULL;
    }
}

/* Qwen4's mixer j (2l: layer l's attention, 2l + 1: its FFN, 2 n_layers:
 * the head's) over n rows of src [n][hc * dim] (res, or the head's
 * gathered rows): the block's input into m->xb, and with an injection
 * (inject) the logits into m->inj (qwen4.c hc_mix). */
static void record_q4_mix(CuModel *m, int j, const float *src, int n, int inject) {
    void *st = (void *)m->dev->stream;
    const int hc = m->q4_hc, lr = m->lr;
    CHK(cu_hc_norm(st, src, m->q4_norm[j], m->xn, n, hc, m->dim, m->cfg->rms_norm_eps));
    m->xh_of = m->xq_of = m->xr_of = NULL;
    mm(m, &m->q4_mix_down[j], m->xn, m->lo, n, 0);
    CHK(cu_hc_act(st, m->lo, m->lrb, m->inj, n, lr, inject ? hc : 0, hc));
    mm(m, &m->q4_mix_up[j], m->lrb, m->gate, n, 0);
    CHK(cu_hc_mix(st, m->xn, m->gate, m->xb, n, hc, m->dim));
    m->xh_of = m->xq_of = m->xr_of = NULL;
}

/* Qwen4's n-gram embedding at its layer (qwen4.c ple_apply): the step's
 * decoded table rows (meta, after ord) through key and value, the gate
 * against the streams, and the dilated conv, all added to res. */
static void record_q4_ple(CuModel *m, int n) {
    void *st = (void *)m->dev->stream;
    const int R = m->max_rows, W = m->wide;
    const int *pos = (const int *)(m->meta_d + (size_t)R * m->dim * 4), *slot = pos + R;
    const int *ord = pos + 6 * R;
    const float *emb = (const float *)(const void *)((const char *)pos + meta_ints_bytes(R));
    const float eps = m->cfg->rms_norm_eps;
    m->xh_of = m->xq_of = m->xr_of = NULL;
    mm(m, &m->ple_key, emb, m->pkey, n, 0);
    mm(m, &m->ple_val, emb, m->pval, n, 0);
    CHK(cu_ple_gate(st, m->pkey, m->res, m->pval, m->ple_nk, m->ple_nq, m->pgv, n, m->q4_hc, m->dim,
                    eps));
    CHK(cu_hc_norm(st, m->pgv, m->ple_nc, m->pcn, n, m->q4_hc, m->dim, eps));
    CHK(cu_ple_conv(st, m->res, m->pgv, m->pcn, m->ple_hist, m->ple_conv, pos, slot, ord, n, W,
                    m->q4->conv_k, m->q4->ngram));
    /* The draft undo's records of the listed rows' conv inputs (after the rings' copies). */
    if (m->rb_on && m->rb_ple)
        CHK(cu_list_rows(st, m->pcn, m->rb_ple + (size_t)m->n_slots * ple_ring_rows(m) * W,
                         m->rb_list_d, m->rb_cap, W, 0, 0, 0));
}

/* Qwen4's layer l (qwen4.c qwen4_forward_rows step 3) up to its FFN's
 * input: the n-gram embedding where it is, the attention block from its
 * mixer's output with x zeroed first (so the block's x += leaves its
 * output there) combined into the streams, then the FFN's mixer into xb
 * and x zeroed. The FFN (record_ffn, or the host's under the MoE split)
 * then leaves its output in x, and record_q4_post folds it in. */
static void record_q4_pre(CuModel *m, int l, int n) {
    void *st = (void *)m->dev->stream;
    const size_t xb = (size_t)n * m->dim * 4;
    if (l == m->ple) record_q4_ple(m, n);
    record_q4_mix(m, 2 * l, m->res, n, 1);
    if (cudaMemsetAsync(m->x, 0, xb, m->dev->stream) != cudaSuccess) m->failed = 1;
    record_attn(m, l, n);
    CHK(cu_hc_combine(st, m->res, m->x, m->inj, n, m->q4_hc, m->dim));
    record_q4_mix(m, 2 * l + 1, m->res, n, 1);
    if (cudaMemsetAsync(m->x, 0, xb, m->dev->stream) != cudaSuccess) m->failed = 1;
}

/* The FFN's output in x into the streams, by the FFN mixer's injection
 * (m->inj, which nothing between the two writes). */
static void record_q4_post(CuModel *m, int n) {
    CHK(cu_hc_combine((void *)m->dev->stream, m->res, m->x, m->inj, n, m->q4_hc, m->dim));
}

static void record_q4_layer(CuModel *m, int l, int n) {
    record_q4_pre(m, l, n);
    record_ffn(m, l, n);
    record_q4_post(m, n);
}

static void record_layer(CuModel *m, int l, int n) {
    if (m->q4) {
        record_q4_layer(m, l, n);
        return;
    }
    record_attn(m, l, n);
    record_ffn(m, l, n);
    if (m->steer_on) record_steer(m, l, n);
}

static void record_out(CuModel *m, int n, int nw) {
    cudaStream_t s = m->dev->stream;
    void *st = (void *)s;
    int dim = m->dim, R = m->max_rows;
    const int *idx = (const int *)(m->meta_d + (size_t)R * dim * 4) + 2 * R;
    if (m->tp_n > 1 && cudaMemcpyAsync(m->tp_err_h, m->tp_err, sizeof(int), cudaMemcpyDeviceToHost,
                                       s) != cudaSuccess)
        m->failed = 1;
    if (!m->head) {
        /* The hidden rows out are rank 0's (every rank's x is the same),
         * gathered back into the step's order (stage_meta's idx). */
        if (m->tp_rank != 0) return;
        CHK(cu_gather_rows(st, m->x, m->xb, idx, n, dim));
        if (cudaMemcpyAsync(m->out_h, m->xb, (size_t)n * dim * 4,
                            cudaMemcpyDeviceToHost, s) != cudaSuccess)
            m->failed = 1;
        return;
    }
    if (nw == 0) return;
    if (m->q4) {
        /* The head's mixer is the output norm, over the wanted rows'
         * streams gathered into xn (cu_hc_norm runs in place); xb gets
         * the head's input. */
        CHK(cu_gather_rows(st, m->res, m->xn, idx, nw, m->wide));
        record_q4_mix(m, 2 * m->n_layers, m->xn, nw, 0);
    } else {
        CHK(cu_gather_rows(st, m->x, m->xb, idx, nw, dim));
        CHK(cu_rmsnorm(st, m->xb, m->rms_final, m->xb, dim, nw, m->cfg->rms_norm_eps));
    }
    m->xh_of = m->xq_of = NULL;
    /* The wanted rows by their count, decode rows and chunks' last rows
     * alike: the GEMV through its switch gives each row the bits of a row
     * alone, and a GEMM of the F16 copy reads twice a Q8_0 head's bytes. */
    mm_by_rows(m, &m->cls, m->xb, m->logits, nw, 0);
    /* Granite's logit scale, then Gemma's final soft-cap (forward.c's logits_finish); before
     * the greedy argmax. */
    if (m->cfg->logit_scale > 0.0f)
        CHK(cu_scale(st, m->logits, (size_t)nw * m->cls_vn, 0, m->cfg->logit_scale));
    if (m->cfg->final_softcap > 0.0f)
        CHK(cu_scale(st, m->logits, (size_t)nw * m->cls_vn, 1, m->cfg->final_softcap));
    /* Greedy rows (row 5-193): every wanted row's argmax, a few us, and
     * only the ids back where no row needs its logits. */
    if (m->n_greedy > 0) {
        if (m->n_mask > 0) CHK(cu_mask_ids(st, m->logits, m->mask_d, CU_MASK_MAX));
        CHK(cu_argmax(st, m->logits, m->ids_d, nw, m->cls_vn, (size_t)m->cls_vn));
        if (cudaMemcpyAsync(m->ids_h, m->ids_d, (size_t)nw * sizeof(int), cudaMemcpyDeviceToHost,
                            s) != cudaSuccess)
            m->failed = 1;
        if (m->n_greedy == nw) return;
    }
    /* This rank's vocabulary columns of every wanted row, into rank 0's
     * logits (pitch vocab): the group's end waits for every rank's copy.
     * An eager step with greedy rows among them (a mixed step's decode
     * rows beside a prompt's last row) copies only the other rows'
     * logits, each run of consecutive ones in one copy; a greedy row's
     * logits stay unread (cu_model_end_ids gives its id). A graph's copy
     * takes every row: which rows are greedy is not in its key. */
    const int skip = m->n_greedy > 0 && !m->capturing;
    for (int i = 0; i < nw;) {
        if (skip && m->greedy[i]) {
            i++;
            continue;
        }
        int e = i + 1;
        while (e < nw && !(skip && m->greedy[e])) e++;
        if (cudaMemcpy2DAsync(m->out_all + (size_t)i * m->vocab + m->cls_v0, (size_t)m->vocab * 4,
                              m->logits + (size_t)i * m->cls_vn, (size_t)m->cls_vn * 4,
                              (size_t)m->cls_vn * 4, (size_t)(e - i), cudaMemcpyDeviceToHost,
                              s) != cudaSuccess)
            m->failed = 1;
        i = e;
    }
}

/* Queues one step of n rows (nw of them want logits) on the stream: the
 * meta copy in, every layer, the head or the hidden rows out. */
/* The step's rows' hidden state at tap point l (a part layer index; n_layers
 * and past: after the last layer) into tap_d's columns of each tap of it:
 * x as the layer reads it, or Qwen4's streams' mean (cu_hc_combine of
 * nothing into a zeroed row adds each stream once; the scale makes the
 * mean); after the last layer DV_TAP_HC_OUT's streams as they are, and
 * DV_TAP_NORM_OUT's x through the final norm. */
static void record_tap(CuModel *m, int l, int n) {
    cudaStream_t s = m->dev->stream;
    void *st = (void *)s;
    const size_t pitch = (size_t)m->tap_w * 4;
    for (int j = 0, col = 0; j < m->n_tap; j++) {
        const int t = m->tap[j];
        const int w = t == DV_TAP_HC_OUT ? m->wide : m->dim;
        const int here = t >= 0 ? t - m->l0 == l : l == m->n_layers;
        if (here) {
            float *dst = m->tap_d + col;
            const float *src = m->x;
            if (t >= 0 && m->q4) {
                /* The streams' mean into xb, then copied like x. */
                CHK(cu_hc_mean(st, m->res, m->xb, n, m->q4_hc, m->dim));
                src = m->xb;
            } else if (t == DV_TAP_HC_OUT) {
                src = m->res;
            } else if (t == DV_TAP_NORM_OUT) {
                CHK(cu_rmsnorm(st, m->x, m->rms_final, m->xb, m->dim, n, m->cfg->rms_norm_eps));
                src = m->xb;
            }
            if (cudaMemcpy2DAsync(dst, pitch, src, (size_t)w * 4, (size_t)w * 4, (size_t)n,
                                  cudaMemcpyDeviceToDevice, s) != cudaSuccess)
                m->failed = 1;
        }
        col += w;
    }
}

/* tap_d's rows in step order into tap_h (stage_meta's ord: step row r is
 * device row ord[r]). */
static void record_taps_out(CuModel *m, int n) {
    cudaStream_t s = m->dev->stream;
    const int R = m->max_rows;
    const int *ord = (const int *)(m->meta_d + (size_t)R * m->dim * 4) + 6 * R;
    float *step = m->tap_d + (size_t)R * m->tap_w;   /* the gather's half */
    CHK(cu_gather_rows((void *)s, m->tap_d, step, ord, n, m->tap_w));
    if (cudaMemcpyAsync(m->tap_h, step, (size_t)n * m->tap_w * 4, cudaMemcpyDeviceToHost, s) !=
        cudaSuccess)
        m->failed = 1;
}

static void record_step(CuModel *m, int n, int nw) {
    record_in(m, n);
    for (int l = 0; l < m->n_layers; l++) {
        if (m->n_tap) record_tap(m, l, n);
        record_layer(m, l, n);
    }
    if (m->n_tap) {
        record_tap(m, m->n_layers, n);
        record_taps_out(m, n);
    }
    record_out(m, n, nw);
}

/* ── The MoE split's expert cache with the host's bits (row 5-245) ──────────
 *
 * Each host layer the host runs in part (DvHostFfn.partial_ok) with Q4_K gate
 * and up and Q4_K or Q6_K down gets hc[i].n slots of its experts in their
 * GGUF bytes, the host's cache_bytes split evenly. A step's host layer with
 * slots runs through DvHostFfn.run_cached: the host routes and quantizes
 * the rows, hc_launch copies its Q8_K rows and the list of cached picks in,
 * runs them (cu_hx_experts, the host's arithmetic) and copies the outputs
 * out, the host runs its own picks meanwhile, then hc_wait waits and the
 * host sums all picks. So the cache changes no bit: the result is the
 * uncached split's (the bits check at create holds the kernels to that).
 *
 * Slots change only at a step's start (hc_refill), on the stream before the
 * step's first segment: the step before has ended (one in flight), so no
 * queued kernel reads a slot as it changes. Hits are counted from the
 * routing the host reports, halved every HC_DECAY_STEPS steps; a swap needs
 * HC_SWAP_MARGIN times the cold slot's hits, at most HC_REFILL_MAX a step. */
#define HC_DECAY_STEPS 64
#define HC_SWAP_MARGIN 2.0f
#define HC_REFILL_MAX 16
#define HC_CHECK_ROWS 3

typedef struct CuHotLayer {
    int n;                    /* slots (0: no cache for this layer) */
    int q6;                   /* down is Q6_K (else Q4_K) */
    size_t s13, s2;           /* a slot's gate (and up) bytes, and down's */
    unsigned char *w1, *w3, *w2;   /* device: [n] slots each */
    int *slot_of;             /* [ne] expert -> slot, -1 */
    int *ex_of;               /* [n] slot -> expert, -1: empty */
    unsigned char *on_dev;    /* [ne + 1] slot_of >= 0, then sx_on (DvHostFfn.run_cached's) */
    float *hits;              /* [ne] decayed pick counts */
} CuHotLayer;

/* A host layer's GGUF types for the cache, or a reason it takes none. */
static const char *hc_types(const TransformerWeights *w, int l, int *q6) {
    const int g13 = w->expert_w13_quant_per_layer ? w->expert_w13_quant_per_layer[l]
                                                  : w->expert_w13_quant_type;
    const int g2 = w->expert_w2_quant_per_layer ? w->expert_w2_quant_per_layer[l]
                                                : w->expert_w2_quant_type;
    if (g13 != GGUF_TYPE_Q4_K || (g2 != GGUF_TYPE_Q4_K && g2 != GGUF_TYPE_Q6_K))
        return g13 == GGUF_TYPE_MXFP4 || g2 == GGUF_TYPE_MXFP4
                   ? "MXFP4 experts (GPT-OSS) have no host-order GPU kernels yet"
                   : "the experts' types have no host-order GPU kernels (Q4_K gate/up and "
                     "Q4_K or Q6_K down only)";
    *q6 = g2 == GGUF_TYPE_Q6_K;
    return NULL;
}

static void hc_free(CuModel *m) {
    for (int i = 0; m->hc && i < m->n_layers; i++) {
        CuHotLayer *y = &m->hc[i];
        cudaFree(y->w1);
        cudaFree(y->w3);
        cudaFree(y->w2);
        free(y->slot_of);
        free(y->ex_of);
        free(y->on_dev);
        free(y->hits);
    }
    free(m->hc);
    m->hc = NULL;
    cudaFree(m->hc_in);
    cudaFreeHost(m->hc_host);
    if (m->hc_ev) cudaEventDestroy(m->hc_ev);
    m->hc_in = NULL;
    m->hc_host = NULL;
    m->hc_ev = NULL;
}

/* Expert e of host layer l into slot k of part layer i (synchronous: at
 * create, and from hc_refill, which runs between steps). 0 or -1. */
static int hc_put(CuModel *m, int i, int k, int e) {
    CuHotLayer *y = &m->hc[i];
    const int l = m->l0 + i;
    const TransformerWeights *w = m->w;
    const DvHostFfn *h = m->host;
    /* --expert-stream: through the host's RAM cache, not the mapping. */
    const void *mt[3] = { w->moe_w1[l][e], w->moe_w3[l][e], w->moe_w2[l][e] };
    int ref = h->expert_get ? h->expert_get(h->ud, l, e, mt) : -2;
    if (ref == -2) {
        mt[0] = w->moe_w1[l][e]; mt[1] = w->moe_w3[l][e]; mt[2] = w->moe_w2[l][e];
    }
    cudaStream_t s = m->dev->stream;
    const int ok = cudaMemcpyAsync(y->w1 + (size_t)k * y->s13, mt[0], y->s13,
                                   cudaMemcpyHostToDevice, s) == cudaSuccess &&
                   cudaMemcpyAsync(y->w3 + (size_t)k * y->s13, mt[1], y->s13,
                                   cudaMemcpyHostToDevice, s) == cudaSuccess &&
                   cudaMemcpyAsync(y->w2 + (size_t)k * y->s2, mt[2], y->s2,
                                   cudaMemcpyHostToDevice, s) == cudaSuccess &&
                   cudaStreamSynchronize(s) == cudaSuccess;
    if (ref != -2) h->expert_put(h->ud, ref);
    if (!ok) return -1;
    if (y->ex_of[k] >= 0) {
        y->slot_of[y->ex_of[k]] = -1;
        y->on_dev[y->ex_of[k]] = 0;
    }
    y->ex_of[k] = e;
    y->slot_of[e] = k;
    y->on_dev[e] = 1;
    return 0;
}

/* The device's run of `entries` picks of part layer i (slots and rows in
 * hc_host's lists, the Q8_K rows at hc_host + hc_xq), outputs to hc_host +
 * hc_y, queued on the stream; hc_run then records hc_ev, which marks them
 * back. 0 or -1. */
static int hc_run_noev(CuModel *m, int i, int n_rows, int entries) {
    const CuHotLayer *y = &m->hc[i];
    cudaStream_t s = m->dev->stream;
    const size_t xq_bytes = (size_t)n_rows * (size_t)(m->dim / 256) * cu_hx_q8k_bytes();
    const size_t lists = 2 * (size_t)m->max_rows * (size_t)m->top_k * sizeof(int);
    const int *slot = (const int *)((char *)m->hc_in + m->hc_lists);
    const int *row = slot + (size_t)m->max_rows * (size_t)m->top_k;
    if (entries == 0) return 0;
    if (cudaMemcpyAsync((char *)m->hc_in + m->hc_xq, m->hc_host + m->hc_xq, xq_bytes,
                        cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync((char *)m->hc_in + m->hc_lists, m->hc_host + m->hc_lists, lists,
                        cudaMemcpyHostToDevice, s) != cudaSuccess)
        return -1;
    if (cu_hx_experts(s, y->w1, y->w3, y->s13, y->w2, y->s2, y->q6, (char *)m->hc_in + m->hc_xq,
                      slot, row, entries, m->dim, m->ehid, m->hc_g, m->hc_u, m->hc_hq, m->hc_yd,
                      m->hc_poly) != 0)
        return -1;
    if (cudaMemcpyAsync(m->hc_host + m->hc_y, m->hc_yd, (size_t)entries * (size_t)m->dim * 4,
                        cudaMemcpyDeviceToHost, s) != cudaSuccess)
        return -1;
    return 0;
}

static int hc_run(CuModel *m, int i, int n_rows, int entries) {
    if (hc_run_noev(m, i, n_rows, entries) != 0) return -1;
    return cudaEventRecord(m->hc_ev, m->dev->stream) == cudaSuccess ? 0 : -1;
}

/* The bits check for part layer i, whose slot 0 holds an expert: the
 * host's output for HC_CHECK_ROWS rows of it (DvHostFfn.expert_ref) against
 * cu_hx_experts with each SiLU form. Returns the form that matches (0 or
 * 1, also set in hc_poly), or -1 with *why naming the first differing
 * output, or -2 when the host cannot say (expert_ref failed). */
static int hc_check(CuModel *m, int i, char *why, size_t why_cap) {
    const int R = HC_CHECK_ROWS, dim = m->dim, e = m->hc[i].ex_of[0];
    const size_t xq_row = (size_t)(dim / 256) * cu_hx_q8k_bytes();
    float *x = (float *)malloc((size_t)R * dim * sizeof(float));
    float *ref = (float *)malloc((size_t)R * dim * sizeof(float));
    int rc = -2;
    /* Rows of moderate size with a few large values, as normed rows have. */
    for (int k = 0; x && k < R * dim; k++) {
        const unsigned v = (unsigned)k * 2654435761u + 12345u;
        x[k] = ((float)(v >> 8) / 16777216.0f - 0.5f) * ((k % 61) == 0 ? 12.0f : 2.0f);
    }
    if (x && ref && R <= m->max_rows &&
        m->host->expert_ref(m->host->ud, m->l0 + i, e, x, R, m->hc_host + m->hc_xq, ref) == 0) {
        int *slot = (int *)(m->hc_host + m->hc_lists);
        int *row = slot + (size_t)m->max_rows * (size_t)m->top_k;
        for (int k = 0; k < R; k++) { slot[k] = 0; row[k] = k; }
        rc = -1;
        size_t first = 0;
        float want = 0.0f, got = 0.0f;
        for (int poly = 0; rc < 0 && poly < 2; poly++) {
            m->hc_poly = poly;
            const float *y = (const float *)(m->hc_host + m->hc_y);
            if (hc_run(m, i, R, R) != 0 || cudaEventSynchronize(m->hc_ev) != cudaSuccess) break;
            /* DAVROS_CU_HC_PLANT=1 (tests): a kernel one ulp off, which the
             * check must refuse. */
            if (getenv("DAVROS_CU_HC_PLANT"))
                ((float *)(m->hc_host + m->hc_y))[7] = nextafterf(y[7], INFINITY);
            size_t k = 0;
            while (k < (size_t)R * dim && memcmp(&y[k], &ref[k], 4) == 0) k++;
            if (k == (size_t)R * dim) rc = poly;
            else if (poly == 0 || k > first) { first = k; want = ref[k]; got = y[k]; }
        }
        if (rc < 0)
            snprintf(why, why_cap, "the GPU's expert outputs differ from the host's (layer %d, "
                     "expert %d, %s down, output %zu of %zu: host %.9g, GPU %.9g)", m->l0 + i, e,
                     m->hc[i].q6 ? "Q6_K" : "Q4_K", first, (size_t)R * dim, (double)want,
                     (double)got);
    }
    (void)xq_row;
    free(x);
    free(ref);
    return rc;
}

/* The cache's slots, step buffers and bits check, after the part's own
 * buffers (alloc_buffers). Without the host's ask (cache_bytes, a host of
 * ABI 26), nothing. Where it makes none though asked, *host->cache_why
 * says why, and the split runs as without one. */
static void hc_setup(CuModel *m, const MoEConfig *mc) {
    const DvHostFfn *h = m->host;
    static char why[320];
    if (h && h->cache_used) *h->cache_used = 0;
    if (!h || h->cache_bytes == 0 || !h->run_cached || !h->expert_ref || !h->partial_ok ||
        !mc || !mc->is_moe || m->tp_n > 1)
        return;
    const char *no = NULL;
    int nh = 0;
    size_t per_max = 0;
    for (int i = 0; i < m->n_layers; i++) {
        const int l = m->l0 + i, q6 = 0;
        int dq6 = q6;
        /* Gemma 4's experts run beside its dense branch, so the host runs no part of them
         * (host_ffn's partial_ok); the reason names what else stands in the way first. */
        if (h->layers[l] && g4_moe(m->w)) {
            no = hc_types(m->w, l, &dq6);
            if (!no && (mc->expert_hidden_dim % 256 || m->dim % 256))
                no = "expert widths that are not multiples of 256";
            if (!no)
                no = "Gemma 4's experts run beside its dense FFN, which the host's partial runs "
                     "do not take";
            continue;
        }
        if (!h->layers[l] || !h->partial_ok[l] || !moe_layer_is_moe(mc, l)) continue;
        const char *t = hc_types(m->w, l, &dq6);
        if (t) { no = t; continue; }
        nh++;
    }
    if (nh == 0 || mc->expert_hidden_dim % 256 || m->dim % 256) {
        snprintf(why, sizeof(why), "%s", no ? no : "no host layer the cache can take");
        m->hc_why = why;
        if (h->cache_why) *h->cache_why = m->hc_why;
        return;
    }
    m->ne = mc->num_experts;
    m->top_k = mc->num_experts_per_tok;
    m->ehid = mc->expert_hidden_dim;
    const size_t R = (size_t)m->max_rows, E = R * (size_t)m->top_k, dim = (size_t)m->dim;
    const size_t eh = (size_t)m->ehid, q8k = cu_hx_q8k_bytes();
    /* Step buffers: the rows' Q8_K and the two lists in; g, u, the hidden
     * rows' Q8_K and the outputs on the device; the outputs out. */
    m->hc_xq = 0;
    m->hc_lists = (R * (dim / 256) * q8k + 255) & ~(size_t)255;
    m->hc_y = m->hc_lists + ((2 * E * sizeof(int) + 255) & ~(size_t)255);
    /* The outputs: the cached picks', then room for a shared pick a row (hc_wait). */
    const size_t in_bytes = m->hc_y + (E + R) * dim * 4;
    const size_t scratch = 2 * E * eh * 4 + E * (eh / 256) * q8k + E * dim * 4 + 1024;
    m->hc = (CuHotLayer *)calloc((size_t)m->n_layers, sizeof(CuHotLayer));
    int ok = m->hc && cudaMallocHost((void **)&m->hc_host, in_bytes) == cudaSuccess &&
             cudaEventCreateWithFlags(&m->hc_ev, cudaEventDisableTiming) == cudaSuccess &&
             (m->hc_in = dev_alloc(m, in_bytes + scratch)) != NULL;
    if (ok) {
        char *sc = (char *)m->hc_in + ((in_bytes + 255) & ~(size_t)255);
        m->hc_g = (float *)sc;
        m->hc_u = m->hc_g + E * eh;
        m->hc_hq = m->hc_u + E * eh;
        m->hc_yd = (float *)((char *)m->hc_hq + ((E * (eh / 256) * q8k + 255) & ~(size_t)255));
    }
    size_t room = ok && h->cache_bytes > in_bytes + scratch
                      ? h->cache_bytes - in_bytes - scratch : 0;
    size_t used = in_bytes + scratch;
    for (int i = 0; ok && i < m->n_layers; i++) {
        CuHotLayer *y = &m->hc[i];
        const int l = m->l0 + i;
        if (!h->layers[l] || !h->partial_ok[l] || !moe_layer_is_moe(mc, l) ||
            hc_types(m->w, l, &y->q6))
            continue;
        y->s13 = (size_t)m->ehid * (dim / 256) * 144;
        y->s2 = dim * (eh / 256) * (y->q6 ? 210 : 144);
        const size_t per = 2 * y->s13 + y->s2;
        if (per > per_max) per_max = per;
        int n = (int)(room / (size_t)nh / per);
        if (n > m->ne) n = m->ne;
        if (n < 1) continue;
        y->w1 = (unsigned char *)dev_alloc(m, (size_t)n * y->s13);
        y->w3 = (unsigned char *)dev_alloc(m, (size_t)n * y->s13);
        y->w2 = (unsigned char *)dev_alloc(m, (size_t)n * y->s2);
        y->slot_of = (int *)malloc((size_t)m->ne * sizeof(int));
        y->ex_of = (int *)malloc((size_t)n * sizeof(int));
        y->on_dev = (unsigned char *)calloc((size_t)m->ne + 1, 1);   /* + the shared expert's */
        y->hits = (float *)calloc((size_t)m->ne, sizeof(float));
        ok = y->w1 && y->w3 && y->w2 && y->slot_of && y->ex_of && y->on_dev && y->hits;
        for (int e = 0; ok && e < m->ne; e++) y->slot_of[e] = -1;
        for (int k = 0; ok && k < n; k++) y->ex_of[k] = -1;
        /* The first fill: experts 0..n-1 (no counts yet; the refills move
         * them to the hot ones within the first steps). */
        for (int k = 0; ok && k < n; k++) ok = hc_put(m, i, k, k) == 0;
        if (!ok) {
            /* The device is fuller than its free count said (granules,
             * the driver's own): the layers already filled keep their
             * slots, this one and the rest get none. */
            cudaFree(y->w1);
            cudaFree(y->w3);
            cudaFree(y->w2);
            y->w1 = y->w3 = y->w2 = NULL;
            (void)cudaGetLastError();
            ok = y->slot_of && y->ex_of && y->on_dev && y->hits;
            for (int e = 0; ok && e < m->ne; e++) { y->slot_of[e] = -1; y->on_dev[e] = 0; }
            break;
        }
        y->n = n;
        used += (size_t)n * per;
    }
    int checked = -2;
    for (int i = 0; ok && checked == -2 && i < m->n_layers; i++)
        if (m->hc[i].n > 0) checked = hc_check(m, i, why, sizeof(why));
    if (!ok || checked < 0) {
        if (!ok) snprintf(why, sizeof(why), "out of device memory for the expert cache");
        else if (checked == -2) snprintf(why, sizeof(why), "no cache layer got a slot "
                                         "(%.0f MB per expert)", (double)per_max / 1e6);
        (void)cudaGetLastError();
        fprintf(stderr, "Warning: [moe-split] no expert cache on the GPU: %s\n", why);
        hc_free(m);
        m->hc_why = why;
        if (h->cache_why) *h->cache_why = m->hc_why;
        return;
    }
    m->hc_poly = checked;
    if (h->cache_used) *h->cache_used = used;
    if (h->cache_exact) *h->cache_exact = 1;
    printf("[moe-split] the GPU's expert cache has the host's bits (checked: layer %d, %d rows, "
           "SiLU %s)\n", m->l0, HC_CHECK_ROWS, checked ? "AVX-512 polynomial" : "libm expf");
}

/* hc_refill: at a step's start, per cache layer, its hottest uncached
 * expert against its coldest slot while the hot one's hits exceed the
 * cold one's by HC_SWAP_MARGIN; HC_REFILL_MAX swaps a step at most, from a
 * cursor so every layer gets its turn. */
static void hc_refill(CuModel *m) {
    if (++m->hc_steps % HC_DECAY_STEPS == 0)
        for (int i = 0; i < m->n_layers; i++)
            for (int e = 0; m->hc[i].n && e < m->ne; e++) m->hc[i].hits[e] *= 0.5f;
    int swaps = 0;
    for (int t = 0; t < m->n_layers && swaps < HC_REFILL_MAX; t++) {
        const int i = (m->hc_steps + t) % m->n_layers;
        CuHotLayer *y = &m->hc[i];
        while (y->n && swaps < HC_REFILL_MAX) {
            int hot = -1, cold = 0;
            for (int e = 0; e < m->ne; e++)
                if (y->slot_of[e] < 0 && (hot < 0 || y->hits[e] > y->hits[hot])) hot = e;
            for (int k = 1; k < y->n; k++)
                if (y->hits[y->ex_of[k]] < y->hits[y->ex_of[cold]]) cold = k;
            if (hot < 0 || y->hits[hot] <= HC_SWAP_MARGIN * y->hits[y->ex_of[cold]] ||
                y->hits[hot] < 1.0f)
                break;
            if (hc_put(m, i, cold, hot) != 0) {
                m->failed = 1;
                return;
            }
            swaps++;
        }
    }
}

/* ── The host layers' shared experts with the host's bits (row 5-305) ──────
 *
 * A host layer whose shared expert is Q8_0 throughout (sx_wanted) keeps it
 * on the device, and run_cached hands its picks out (on_dev's entry ne): the
 * host routes, quantizes the rows (Q8_K for any cached experts, Q8_0 for the
 * shared expert) and launches the device's picks before it runs its own;
 * cu_hx_shared runs the shared expert on those Q8_0 rows with the host's
 * arithmetic, and the host sums every pick. So the result is the host-only
 * split's, bit for bit, as sx_check holds at create, and the CPU no longer
 * reads the shared expert's weights each step (3.3 MB a layer for
 * Qwen3.6-35B-A3B). */


static void sx_free(CuModel *m) {
    for (int i = 0; m->sx_dev && i < m->n_layers; i++)
        if (!m->hc || m->sx_dev[i] != m->hc[i].on_dev) free(m->sx_dev[i]);
    free(m->sx_dev);
    free(m->sx_on);
    cudaFree(m->sx_in);
    cudaFreeHost(m->sx_x0h);
    cudaFreeHost(m->sx_y);
    if (m->sx_ev) cudaEventDestroy(m->sx_ev);
    m->sx_ev = NULL;
    m->sx_dev = NULL;
    m->sx_on = NULL;
    m->sx_in = NULL;
    m->sx_x0h = NULL;
    m->sx_y = NULL;
}

/* The device bytes sx_setup takes for a part of max_rows rows whose host
 * layers' shared experts are sh wide (cu_hx_shared's rows in, then g and
 * u, then the outputs), in one allocation; fixed_bytes counts it. */
static size_t sx_bytes(int max_rows, int dim, int sh) {
    const size_t R = (size_t)max_rows;
    const size_t rows = (R * (size_t)(dim / 32) * cu_hx_q80_bytes() + 255) & ~(size_t)255;
    return rows + 2 * R * (size_t)sh * 4 + R * (size_t)dim * 4;
}

/* Whether some host layer of [l0, l1) runs its shared expert here. */
static int sx_any(const TransformerWeights *w, const MoEConfig *mc, int l0, int l1,
                  const DvHostFfn *host) {
    for (int l = l0; l < l1; l++)
        if (sx_wanted(w, mc, l, host)) return 1;
    return 0;
}

static int sx_check(CuModel *m, int i, char *why, size_t why_cap);

/* The shared experts' step buffers and bits check, after hc_setup (whose
 * SiLU form, when it made a cache, the check takes first). On a failure
 * the part runs every shared expert on the host, as a module of an older
 * ABI does; the reason goes to stderr. */
static void sx_setup(CuModel *m, const MoEConfig *mc) {
    const DvHostFfn *h = m->host;
    /* A part made again for the same host (moe_cache_part) says again. */
    if (h && g_host && g_host->abi >= DV_ABI_SHARED_EXPERT_ROWS && h->shared_used)
        *h->shared_used = 0;
    if (!h || !sx_any(m->w, mc, m->l0, m->l0 + m->n_layers, h) || m->tp_n > 1) return;
    const size_t R = (size_t)m->max_rows, x0b = R * (size_t)(m->dim / 32) * cu_hx_q80_bytes();
    m->ne = mc->num_experts;
    m->top_k = mc->num_experts_per_tok;
    m->sx_x0 = (x0b + 255) & ~(size_t)255;
    m->sx_on = (unsigned char *)calloc((size_t)m->n_layers, 1);
    m->sx_dev = (unsigned char **)calloc((size_t)m->n_layers, sizeof(unsigned char *));
    int ok = m->sx_on && m->sx_dev &&
             (m->sx_in = dev_alloc(m, sx_bytes(m->max_rows, m->dim, m->shid))) != NULL &&
             cudaMallocHost((void **)&m->sx_x0h, x0b) == cudaSuccess &&
             cudaMallocHost((void **)&m->sx_y, R * (size_t)m->dim * 4) == cudaSuccess;
    ok = ok && cudaEventCreateWithFlags(&m->sx_ev, cudaEventDisableTiming) == cudaSuccess;
    int n = 0, first = -1;
    for (int i = 0; ok && i < m->n_layers; i++) {
        if (!sx_wanted(m->w, mc, m->l0 + i, h) || !m->L[i].ex.sh1.q) continue;
        m->sx_dev[i] = m->hc && m->hc[i].n ? m->hc[i].on_dev
                                           : (unsigned char *)calloc((size_t)m->ne + 1, 1);
        ok = m->sx_dev[i] != NULL;
        if (first < 0) first = i;
        n++;
    }
    char why[320] = "out of memory for the shared experts' buffers";
    if (ok && n > 0 && sx_check(m, first, why, sizeof(why)) == 0) {
        for (int i = 0; i < m->n_layers; i++) {
            if (!m->sx_dev[i]) continue;
            m->sx_on[i] = 1;
            m->sx_dev[i][m->ne] = 1;
        }
        *h->shared_used = n;
        printf("[moe-split] %d CPU layers' shared experts run on the GPU with the host's bits "
               "(checked: layer %d, %d rows)\n", n, m->l0 + first, HC_CHECK_ROWS);
        return;
    }
    (void)cudaGetLastError();
    if (n > 0 || !ok)
        fprintf(stderr, "Warning: [moe-split] shared experts stay on the CPU: %s\n", why);
    sx_free(m);
}

/* The device's shared picks of part layer i: rows row[0..n) of the Q8_0
 * rows in sx_x0h (x0_row bytes each; moved to the front in list order),
 * outputs to sx_y in list order. Queued on the stream after any cached
 * picks; the event the caller records after it marks both back. 0 or -1. */
static int sx_run(CuModel *m, int i, int n_rows, const int *row, int n, size_t x0_row) {
    cudaStream_t s = m->dev->stream;
    const CuExperts *x = &m->L[i].ex;
    const size_t q80 = cu_hx_q80_bytes(), nb = (size_t)(m->dim / 32);
    if (x0_row != nb * q80) return -1;
    /* The picks' rows to the front in list order. The list's rows ascend
     * and repeat none (one shared pick a row), so row[k] >= k and a move
     * never overwrites a row a later pick reads. */
    unsigned char *dst = (unsigned char *)m->sx_in;
    for (int k = 0; k < n; k++) {
        if (row[k] < k || row[k] >= n_rows || (k > 0 && row[k] <= row[k - 1])) return -1;
        if (k != row[k])
            memmove(m->sx_x0h + (size_t)k * x0_row, m->sx_x0h + (size_t)row[k] * x0_row, x0_row);
    }
    if (cudaMemcpyAsync(dst, m->sx_x0h, (size_t)n * x0_row, cudaMemcpyHostToDevice, s) !=
        cudaSuccess)
        return -1;
    float *g = (float *)(void *)(dst + m->sx_x0);
    float *u = g + (size_t)m->max_rows * (size_t)m->shid;
    float *y = u + (size_t)m->max_rows * (size_t)m->shid;
    m->sx_picks += (unsigned long long)n;
    if (cu_hx_shared((void *)s, x->sh1.q, x->sh3.q, x->sh2.q, dst, n, m->dim, m->shid, g, u, y,
                     m->hc_poly) != 0)
        return -1;
    return cudaMemcpyAsync(m->sx_y, y, (size_t)n * (size_t)m->dim * 4, cudaMemcpyDeviceToHost,
                           s) == cudaSuccess ? 0 : -1;
}
/* The bits check for part layer i's shared expert: the host's output for
 * HC_CHECK_ROWS rows (DvHostFfn.expert_ref of expert ne, which also gives
 * their Q8_0 rows) against cu_hx_shared, with the cache's SiLU form when
 * hc_setup checked one, else each form in turn (hc_poly gets the one that
 * matches). 0, or -1 with why set. */
static int sx_check(CuModel *m, int i, char *why, size_t why_cap) {
    const int R = HC_CHECK_ROWS, dim = m->dim;
    float *x = (float *)malloc((size_t)R * dim * sizeof(float));
    float *ref = (float *)malloc((size_t)R * dim * sizeof(float));
    int rc = -1;
    snprintf(why, why_cap, "the host gave no reference for layer %d's shared expert", m->l0 + i);
    /* Rows of moderate size with a few large values, as hc_check's. */
    for (int k = 0; x && k < R * dim; k++) {
        const unsigned v = (unsigned)k * 2654435761u + 12345u;
        x[k] = ((float)(v >> 8) / 16777216.0f - 0.5f) * ((k % 61) == 0 ? 12.0f : 2.0f);
    }
    int row[HC_CHECK_ROWS];
    for (int k = 0; k < R; k++) row[k] = k;
    const size_t x0_row = (size_t)(dim / 32) * cu_hx_q80_bytes();
    if (x && ref && R <= m->max_rows &&
        m->host->expert_ref(m->host->ud, m->l0 + i, m->ne, x, R, m->sx_x0h, ref) == 0) {
        const int forms = m->hc ? 1 : 2;
        size_t first = 0;
        for (int f = 0; rc < 0 && f < forms; f++) {
            if (!m->hc) m->hc_poly = f;
            if (sx_run(m, i, R, row, R, x0_row) != 0 ||
                cudaEventRecord(m->sx_ev, m->dev->stream) != cudaSuccess ||
                cudaEventSynchronize(m->sx_ev) != cudaSuccess) {
                snprintf(why, why_cap, "a " CU_API " error in the shared expert's kernels");
                break;
            }
            /* DAVROS_CU_SX_PLANT=1 (tests): a kernel one ulp off, which the
             * check must refuse. */
            if (getenv("DAVROS_CU_SX_PLANT")) m->sx_y[7] = nextafterf(m->sx_y[7], INFINITY);
            size_t k = 0;
            while (k < (size_t)R * dim && memcmp(&m->sx_y[k], &ref[k], 4) == 0) k++;
            if (k == (size_t)R * dim) rc = 0;
            else if (f == 0 || k > first) {
                first = k;
                snprintf(why, why_cap, "the GPU's shared-expert outputs differ from the host's "
                         "(layer %d, output %zu of %zu: host %.9g, GPU %.9g)", m->l0 + i, k,
                         (size_t)R * dim, (double)ref[k], (double)m->sx_y[k]);
            }
        }
    }
    m->sx_picks = 0;   /* the check's picks are not a step's */
    free(x);
    free(ref);
    return rc;
}

/* DvHostDev for run_cached: the launch copies the rows and lists the host
 * gives into hc_host, counts the hits, and queues the device's picks: the
 * cached experts' on cu_hx_experts, then the shared expert's (expert ne,
 * the list's last) on cu_hx_shared. */
typedef struct { CuModel *m; int i; } HcRun;

/* The event a run_cached launch of part layer i records after its picks:
 * sx_ev where the layer's shared expert runs here, else the cache's. */
static cudaEvent_t hc_done_ev(const CuModel *m, int i) {
    return m->sx_on && m->sx_on[i] ? m->sx_ev : m->hc_ev;
}

static int hc_launch(void *arg, const DvHostRoute *dv) {
    HcRun *r = (HcRun *)arg;
    CuModel *m = r->m;
    const int n = m->hc_rows, has_c = m->hc && m->hc[r->i].n > 0;
    /* The shared picks are the list's last (expert ne), one a row at most. */
    int n_sh = 0;
    while (n_sh < dv->n_dev && dv->expert[dv->n_dev - 1 - n_sh] == m->ne) n_sh++;
    const int n_c = dv->n_dev - n_sh;
    if (dv->n_dev > m->max_rows * (m->top_k + 1) || n_sh > n || n_c > m->max_rows * m->top_k ||
        (n_sh > 0 && (!m->sx_on || !m->sx_on[r->i] || !dv->x0)) || (n_c > 0 && !has_c))
        return -1;
    m->hc_rows_sh = n_sh;
    m->hc_entries = n_c;
    if (has_c) {
        CuHotLayer *y = &m->hc[r->i];
        for (int j = 0; dv->pick && j < n * m->top_k; j++)
            if (dv->pick[j] >= 0 && dv->pick[j] < m->ne) y->hits[dv->pick[j]] += 1.0f;
        m->hc_picks += (unsigned long long)n * (unsigned long long)m->top_k;
        m->hc_dev += (unsigned long long)n_c;
        if (dv->xq_row != (size_t)(m->dim / 256) * cu_hx_q8k_bytes()) return -1;
        memcpy(m->hc_host + m->hc_xq, dv->xq, (size_t)n * dv->xq_row);
        int *slot = (int *)(m->hc_host + m->hc_lists);
        int *row = slot + (size_t)m->max_rows * (size_t)m->top_k;
        for (int j = 0; j < n_c; j++) {
            slot[j] = y->slot_of[dv->expert[j]];
            row[j] = dv->row[j];
            if (slot[j] < 0) return -1;
        }
        if (hc_run_noev(m, r->i, n, n_c) != 0) return -1;
    }
    if (n_sh > 0) {
        memcpy(m->sx_x0h, dv->x0, (size_t)n * dv->x0_row);
        if (sx_run(m, r->i, n, dv->row + n_c, n_sh, dv->x0_row) != 0) return -1;
    }
    return cudaEventRecord(hc_done_ev(m, r->i), m->dev->stream) == cudaSuccess ? 0 : -1;
}

/* The device's outputs in the list's order: the cached picks' in hc_host,
 * then the shared picks', which are copied after them (pinned to pinned,
 * a few KB). */
static const float *hc_wait(void *arg) {
    HcRun *r = (HcRun *)arg;
    CuModel *m = r->m;
    if (cudaEventSynchronize(hc_done_ev(m, r->i)) != cudaSuccess) return NULL;
    if (m->hc_rows_sh == 0) return (const float *)(m->hc_host + m->hc_y);
    if (m->hc_entries == 0) return m->sx_y;
    float *y = (float *)(m->hc_host + m->hc_y);
    memcpy(y + (size_t)m->hc_entries * (size_t)m->dim, m->sx_y,
           (size_t)m->hc_rows_sh * (size_t)m->dim * 4);
    return y;
}

/* The MoE split's wait for the segment whose end event ev was just
 * recorded, before the host's FFN reads its rows: polled for up to
 * CU_SEG_POLL_NS, then the event's blocking sync. The device thread is the
 * host pool's dispatching thread, and no expert runs while a segment does,
 * so the poll takes no core the host's experts could use. 0, or -1 on a
 * device error. */
static int seg_wait(CuModel *m, cudaEvent_t ev) {
    const long long t0 = mono_ns();
    cudaError_t q;
    while ((q = cudaEventQuery(ev)) == cudaErrorNotReady && mono_ns() - t0 < CU_SEG_POLL_NS) {}
    if (q == cudaSuccess) {
        m->seg_polled++;
        return 0;
    }
    if (q != cudaErrorNotReady) return -1;
    return cudaEventSynchronize(ev) == cudaSuccess ? 0 : -1;
}

/* Part layer i's host FFN for the n rows in hx_h: with the device's cached
 * picks where it has a cache layer, else the host's alone. */
static int host_layer_ffn(CuModel *m, int i, int n) {
    const DvHostFfn *h = m->host;
    const int cached = m->hc && m->hc[i].n, shared = m->sx_on && m->sx_on[i];
    if (!cached && !shared) return h->run(h->ud, m->l0 + i, m->hx_h, n);
    HcRun r = { m, i };
    const DvHostDev dev = { hc_launch, hc_wait, &r };
    m->hc_rows = n;
    return h->run_cached(h->ud, m->l0 + i, m->hx_h, n, shared ? m->sx_dev[i] : m->hc[i].on_dev,
                         &dev);
}

/* The MoE split (m->host): one segment of a step, the layers from part
 * layer `from` up to the attention of the next host layer, whose rows go
 * to hx_h (*stop gets that layer; -1 when the segment ran to the end and
 * queued the head or the hidden rows out). A segment after the first
 * takes its rows from hx_h, which the host's FFN wrote. */
static void record_seg(CuModel *m, int n, int nw, int from, int *stop) {
    cudaStream_t s = m->dev->stream;
    const size_t rows = (size_t)n * m->dim * 4;
    *stop = -1;
    if (from == 0) record_in(m, n);
    else if (cudaMemcpyAsync(m->x, m->hx_h, rows, cudaMemcpyHostToDevice, s) != cudaSuccess)
        m->failed = 1;
    /* Qwen4: the host's rows are its FFN's output, which the streams take. */
    if (from > 0 && m->q4) record_q4_post(m, n);
    for (int l = from; l < m->n_layers; l++) {
        if (m->q4) record_q4_pre(m, l, n);
        else record_attn(m, l, n);
        if (m->host->layers[m->l0 + l]) {
            /* Qwen4's host FFN reads its mixer's output (xb), the others
             * the residual stream after the attention (x). */
            if (cudaMemcpyAsync(m->hx_h, m->q4 ? m->xb : m->x, rows, cudaMemcpyDeviceToHost,
                                s) != cudaSuccess)
                m->failed = 1;
            *stop = l;
            return;
        }
        record_ffn(m, l, n);
        if (m->q4) record_q4_post(m, n);
    }
    record_out(m, n, nw);
}

/* The first host layer at or after part layer i, or -1. */
static int st_next(const CuModel *m, int i) {
    for (; i < m->n_layers; i++)
        if (m->host->layers[m->l0 + i]) return i;
    return -1;
}

/* The fill of one staging buffer: item e < ne is expert e (gate, up and
 * down in the GEMV's layout), item ne the router and the biases. */
typedef struct {
    const CuModel *m;
    int            l;          /* the model's layer */
    const CuStLay *y;
    unsigned char *dst;
    const unsigned char *skip; /* [ne] experts not to fill (the cache's slots); NULL: none */
    atomic_int     bad;        /* an expert's layout failed (out of memory) */
} CuStFill;

static void st_fill_task(void *arg, int i0, int i1) {
    CuStFill *f = (CuStFill *)arg;
    const CuModel *m = f->m;
    const TransformerWeights *w = m->w;
    const CuStLay *y = f->y;
    const int l = f->l;
    const int t13 = expert_loader_type(w->expert_w13_quant_per_layer[l]);
    const int t2 = expert_loader_type(w->expert_w2_quant_per_layer[l]);
    const size_t ne = (size_t)m->ne, eh = (size_t)m->ehid, dim = (size_t)m->dim;
    for (int e = i0; e < i1; e++) {
        if (f->skip && e < m->ne && f->skip[e]) continue;   /* st_gather takes it */
        if (e == m->ne) {
            memcpy(f->dst + y->router, w->moe_gate_w[l], ne * dim * 4);
            if (y->rb != NO_PIECE) memcpy(f->dst + y->rb, w->moe_gate_b[l], ne * 4);
            if (y->b1 != NO_PIECE) memcpy(f->dst + y->b1, w->moe_b1[l], ne * eh * 4);
            if (y->b3 != NO_PIECE) memcpy(f->dst + y->b3, w->moe_b3[l], ne * eh * 4);
            if (y->b2 != NO_PIECE) memcpy(f->dst + y->b2, w->moe_b2[l], ne * dim * 4);
            if (y->psb != NO_PIECE) memcpy(f->dst + y->psb, w->moe_probs_b[l], ne * 4);
            continue;
        }
        unsigned char *h;
        const size_t o13 = (size_t)e * y->s13, o2 = (size_t)e * y->s2;
        if (!plain_host(w->moe_w1[l][e], t13, y->t13, m->dim, m->ehid, &h, f->dst + y->e1 + o13) ||
            !plain_host(w->moe_w3[l][e], t13, y->t13, m->dim, m->ehid, &h, f->dst + y->e3 + o13) ||
            !plain_host(w->moe_w2[l][e], t2, y->t2, m->ehid, m->dim, &h, f->dst + y->e2 + o2))
            atomic_store(&f->bad, 1);
    }
    /* Row 5-280: plain_host's copies into the staging buffer are streaming
     * stores; they reach memory before the pool's join, so before the
     * staging buffer's copy to the device is queued. */
    dv_nt_fence();
}

/* Whether part layer i's streamed set takes some experts from the cache's
 * slots (row 5-257: st_gather) rather than from the host. */
static int st_cached(const CuModel *m, int i) {
    return m->st_rows > 0 && m->hc && m->hc[i].n > 0;
}

/* Part layer i's set into st_host[b], on the host's threads, but for the
 * experts in its cache's slots. 0 or -1. */
static int st_fill(CuModel *m, int i, int b) {
    CuStFill f;
    f.m = m;
    f.l = m->l0 + i;
    f.y = &m->st_lay[i];
    f.dst = m->st_host[b];
    f.skip = st_cached(m, i) ? m->hc[i].on_dev : NULL;
    atomic_init(&f.bad, 0);
    m->host->par(m->host->ud, st_fill_task, &f, m->ne + 1);
    return atomic_load(&f.bad) ? -1 : 0;
}

/* st_copy's part for a layer with cache slots (row 5-257): each picked
 * expert the slots hold, from the device's own copies: Q4_K as they are
 * (the GEMV's layout is GGUF's), Q6_K down through cu_q6k_plain, so st_dev
 * holds the bytes st_fill would have given it. The slots change only
 * between steps (hc_refill), so ex_of is the slots' content here. */
static void st_copy_uncached(CuModel *m, int i) {
    cudaStream_t s = m->dev->stream;
    const CuStLay *y = &m->st_lay[i];
    const CuHotLayer *c = &m->hc[i];
    unsigned char *dst = (unsigned char *)m->st_dev;
    const size_t off[3] = { y->e1, y->e3, y->e2 }, per[3] = { y->s13, y->s13, y->s2 };
    int ok = 1;
    const unsigned char *w[3] = { c->w1, c->w3, c->w2 };
    const size_t cs[3] = { c->s13, c->s13, c->s2 };
    for (int k = 0; ok && k < c->n; k++) {
        const int e = c->ex_of[k];
        if (e < 0 || !m->st_used[e]) continue;
        for (int z = 0; ok && z < 3; z++) {
            unsigned char *to = dst + off[z] + (size_t)e * per[z];
            const unsigned char *from = w[z] + (size_t)k * cs[z];
            ok = z == 2 && c->q6 ? cu_q6k_plain(s, from, to, (int)(cs[z] / 210)) == 0
                 : cudaMemcpyAsync(to, from, per[z], cudaMemcpyDeviceToDevice, s) == cudaSuccess;
        }
        m->st_gathered++;
    }
    if (!ok) m->failed = 1;
}

/* Queues the copy of part layer i's set from st_host[b] into st_dev, and
 * st_ev[b] after it: the host may fill st_host[b] again once it passed.
 * The router and the biases went ahead (st_route); of the experts, only
 * those a row picks (st_used) are copied, the cache's slots' from the
 * slots (st_copy_uncached), the rest from st_host[b] in runs. The expert
 * kernels read no expert without entries, so st_dev's others may hold
 * another layer's. */
static void st_copy(CuModel *m, int i, int b) {
    cudaStream_t s = m->dev->stream;
    const CuStLay *y = &m->st_lay[i];
    const unsigned char *on_dev = st_cached(m, i) ? m->hc[i].on_dev : NULL;
    const unsigned char *src = m->st_host[b];
    unsigned char *dst = (unsigned char *)m->st_dev;
    const size_t off[3] = { y->e1, y->e3, y->e2 }, per[3] = { y->s13, y->s13, y->s2 };
    int ok = 1;
    for (int e = 0; ok && e < m->ne;) {
        if (!m->st_used[e] || (on_dev && on_dev[e])) { e++; continue; }
        int e1 = e + 1;
        while (e1 < m->ne && m->st_used[e1] && !(on_dev && on_dev[e1])) e1++;
        for (int z = 0; ok && z < 3; z++) {
            const size_t o = off[z] + (size_t)e * per[z];
            ok = cudaMemcpyAsync(dst + o, src + o, (size_t)(e1 - e) * per[z],
                                 cudaMemcpyHostToDevice, s) == cudaSuccess;
        }
        m->st_copied += (unsigned long long)(e1 - e);
        e = e1;
    }
    if (!ok) m->failed = 1;
    if (on_dev) st_copy_uncached(m, i);
    if (cudaEventRecord(m->st_ev[b], s) != cudaSuccess) m->failed = 1;
}

/* Part layer i's router and biases from st_host[b] into st_dev, its norm,
 * router and picks (record_moe_route) for n rows of m->x, and the picks
 * back to st_pick_h; then, once they are there, st_used. Waits for the
 * device to reach the picks. */
static void st_route(CuModel *m, int i, int b, int n, CuExperts *ex) {
    cudaStream_t s = m->dev->stream;
    const CuStLay *y = &m->st_lay[i];
    const unsigned char *src = m->st_host[b];
    unsigned char *dst = (unsigned char *)m->st_dev;
    const size_t tail = y->e2 + (size_t)m->ne * y->s2;
    const size_t picks = (size_t)n * m->top_k;
    if (cudaMemcpyAsync(dst, src, y->e1, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(dst + tail, src + tail, y->bytes - tail, cudaMemcpyHostToDevice, s) !=
            cudaSuccess) {
        m->failed = 1;
        return;
    }
    /* As record_ffn: Qwen4's FFN reads its mixer's output in xb as it is. */
    if (!m->q4) {
        CHK(cu_rmsnorm((void *)s, m->x, m->L[i].rms_ffn, m->xb, m->dim, n,
                       m->cfg->rms_norm_eps));
        m->xh_of = m->xq_of = m->xr_of = NULL;
    }
    record_moe_route(m, ex, n);
    if (m->failed ||
        cudaMemcpyAsync(m->st_pick_h, m->pick, picks * 4, cudaMemcpyDeviceToHost, s) !=
            cudaSuccess ||
        cudaEventRecord(m->st_pev, s) != cudaSuccess ||
        cudaEventSynchronize(m->st_pev) != cudaSuccess) {
        m->failed = 1;
        return;
    }
    memset(m->st_used, 0, (size_t)m->ne);
    for (size_t k = 0; k < picks; k++) {
        const int e = m->st_pick_h[k];
        if (e >= 0 && e < m->ne) m->st_used[e] = 1;
    }
}

/* The CuExperts of part layer i's set in st_dev. */
static CuExperts st_experts(const CuModel *m, int i) {
    const CuStLay *y = &m->st_lay[i];
    char *b = (char *)m->st_dev;
    CuExperts ex;
    memset(&ex, 0, sizeof(ex));
    ex.router = (float *)(void *)(b + y->router);
    ex.e1 = b + y->e1;
    ex.e3 = b + y->e3;
    ex.e2 = b + y->e2;
    ex.t13 = y->t13;
    ex.t2 = y->t2;
    ex.s13 = y->s13;
    ex.s2 = y->s2;
    if (y->rb != NO_PIECE) ex.rb = (float *)(void *)(b + y->rb);
    if (y->b1 != NO_PIECE) ex.b1 = (float *)(void *)(b + y->b1);
    if (y->b3 != NO_PIECE) ex.b3 = (float *)(void *)(b + y->b3);
    if (y->b2 != NO_PIECE) ex.b2 = (float *)(void *)(b + y->b2);
    if (y->psb != NO_PIECE) ex.psb = (float *)(void *)(b + y->psb);
    /* The layer's shared expert, resident (upload_layer). */
    const CuExperts *r = &m->L[i].ex;
    ex.sh1 = r->sh1;
    ex.sh3 = r->sh3;
    ex.sh2 = r->sh2;
    ex.shg = r->shg;
    return ex;
}

/* Part layer i's FFN for n rows of m->x from its set in st_host[b]
 * (record_ffn's MoE path on st_dev): the router first, then the picked
 * experts' copy (st_route, st_copy) and the experts. */
static void st_ffn(CuModel *m, int i, int b, int n) {
    CuExperts ex = st_experts(m, i);
    st_route(m, i, b, n, &ex);
    if (m->failed) return;
    st_copy(m, i, b);
    record_moe_experts(m, &ex, n);
}

/* A host layer's part before its FFN: the attention, and for Qwen4 its
 * mixers around it (record_q4_layer's first half). */
static void st_attn(CuModel *m, int l, int n) {
    if (m->q4) record_q4_pre(m, l, n);
    else record_attn(m, l, n);
}

/* A streamed step (n >= st_rows): every layer on the device, each host
 * layer's FFN from its set copied in for the step: its router, then the
 * experts its rows pick (st_ffn, which waits for the picks). The first host
 * layer's set is filled once the layers before it are queued; each later
 * one while the GPU runs the copy and the FFN of the one before (and the
 * layers up to its own attention), into the staging buffer whose copy two
 * host layers back has passed (st_ev). The copies run on the step's
 * stream, in turn with its kernels, so a copy into st_dev follows the FFN
 * that read the set before it. */
static void record_streamed(CuModel *m, int n, int nw) {
    int b = 0, used[2] = { 0, 0 }, h = st_next(m, 0), from = 0;
    record_in(m, n);
    if (h >= 0) {
        for (int j = 0; j < h; j++) record_layer(m, j, n);
        st_attn(m, h, n);
        if (st_fill(m, h, 0) != 0) m->failed = 1;
    }
    while (h >= 0 && !m->failed) {
        used[b] = 1;
        st_ffn(m, h, b, n);
        if (m->q4) record_q4_post(m, n);
        from = h + 1;
        const int nx = st_next(m, h + 1);
        if (nx < 0) break;
        for (int j = h + 1; j < nx; j++) record_layer(m, j, n);
        st_attn(m, nx, n);
        if ((used[1 - b] && cudaEventSynchronize(m->st_ev[1 - b]) != cudaSuccess) ||
            st_fill(m, nx, 1 - b) != 0)
            m->failed = 1;
        b = 1 - b;
        h = nx;
    }
    if (m->failed) return;
    for (int j = from; j < m->n_layers; j++) record_layer(m, j, n);
    record_out(m, n, nw);
}

/* Seconds of wall time, monotonic. */
static double st_now(void) { return (double)mono_ns() / 1e9; }

/* Where streaming starts to pay (the host's *stream_rows was -1: tuning), as
 * vk_model.c's stream_probe: the first host layer's FFN at 8, 16, 32, ...
 * rows up to max_rows on the host (tc) against its set's fill (tf) and
 * its copy and FFN on the device (tg). A streamed step fills a layer
 * while the device copies and runs the one before, so a streamed layer
 * costs max(tf, tg). Returns the smallest row count from which that is
 * below the host's time at every count measured, or 0 (never). The
 * doubling stops once the host takes over ST_PROBE_STOP_S at a count
 * where streaming already won. */
#define ST_PROBE_STOP_S 0.5
static int st_probe(CuModel *m) {
    const int i = st_next(m, 0), dim = m->dim;
    enum { PROBE_N = 16 };
    int rows[PROBE_N], np = 0, from = 0;
    double tc[PROBE_N], tf[PROBE_N], tg[PROBE_N];
    float *x = (float *)malloc((size_t)m->max_rows * dim * 4);
    float *xc = (float *)malloc((size_t)m->max_rows * dim * 4);
    cudaEvent_t e0 = NULL, e1 = NULL;
    cudaStream_t s = m->dev->stream;
    int ok = i >= 0 && x && xc && cudaEventCreate(&e0) == cudaSuccess &&
             cudaEventCreate(&e1) == cudaSuccess;
    uint32_t st = 0x9e3779b9u;   /* seeded rows in [-1, 1): each routes to its own experts */
    for (size_t k = 0; ok && k < (size_t)m->max_rows * dim; k++) {
        st = st * 1664525u + 1013904223u;
        x[k] = (float)(st >> 8) / (float)(1u << 23) - 1.0f;
    }
    m->n_gr = 0;   /* every row a prompt row, as in a prompt chunk */
    for (int n = 8; ok && np < PROBE_N; n *= 2) {
        const int r = n < m->max_rows ? n : m->max_rows;
        memcpy(xc, x, (size_t)r * dim * 4);
        double t0 = st_now();
        ok = m->host->run(m->host->ud, m->l0 + i, xc, r) == 0;
        tc[np] = st_now() - t0;
        t0 = st_now();
        ok = ok && st_fill(m, i, 0) == 0;
        tf[np] = st_now() - t0;
        float ms = 0;
        m->failed = 0;
        /* The FFN's input: x, or for Qwen4 its mixer's output xb (st_route). */
        ok = ok && cudaMemcpyAsync(m->q4 ? m->xb : m->x, x, (size_t)r * dim * 4,
                                   cudaMemcpyHostToDevice, s) ==
                       cudaSuccess && cudaEventRecord(e0, s) == cudaSuccess;
        if (ok) st_ffn(m, i, 0, r);
        ok = ok && !m->failed && cudaEventRecord(e1, s) == cudaSuccess &&
             cudaEventSynchronize(e1) == cudaSuccess &&
             cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
        tg[np] = (double)ms / 1e3;
        rows[np++] = r;
        const int won = tc[np - 1] > (tf[np - 1] > tg[np - 1] ? tf[np - 1] : tg[np - 1]);
        if (r == m->max_rows || (won && tc[np - 1] > ST_PROBE_STOP_S)) break;
    }
    if (ok && np > 0) {
        char line[768];
        int len = snprintf(line, sizeof(line), "[moe-split] a prompt step's expert layer, ms on "
                           "the CPU / streamed to the GPU:");
        for (int k = 0; k < np; k++) {
            const double ts = tf[k] > tg[k] ? tf[k] : tg[k];
            if (len > 0 && (size_t)len < sizeof(line))
                len += snprintf(line + len, sizeof(line) - (size_t)len,
                                " %d rows %.1f/%.1f (fill %.1f, GPU %.1f)", rows[k], tc[k] * 1e3,
                                ts * 1e3, tf[k] * 1e3, tg[k] * 1e3);
            if (ts < tc[k]) { if (!from) from = rows[k]; }
            else from = 0;
        }
        printf("%s; streaming from %d rows%s\n", line, from, from ? "" : " (never)");
    }
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    free(x);
    free(xc);
    m->failed = 0;
    return ok ? from : 0;
}

/* The fixed stream row count (row 5-269): dv_stream_rows_fixed, which
 * counts a copy of every expert, capped at CU_STREAM_ROWS_CAP rows,
 * because a streamed step here copies only the experts its rows pick
 * (st_copy), so its cost stops growing with the model's experts. The
 * probe's crossovers with that copy: Qwen3-30B-A3B (128 experts, top 8)
 * and Qwen4-35B-A3B (256, top 8) 256 rows on an RTX 3070 Ti Laptop beside
 * an i7-12800H, 128 on an RTX PRO 4000 Blackwell beside a Xeon. The count
 * depends on the model and the device only (its kind here, its host link
 * in cu_stream_rows_link), never on a timing, so a host keeps its bits. */
#define CU_STREAM_ROWS_CAP 256
int cu_stream_rows_fixed(int ne, int top_k, int mxfp4, int integrated) {
    const int r = dv_stream_rows_fixed(ne, top_k, mxfp4, integrated);
    return r > CU_STREAM_ROWS_CAP ? CU_STREAM_ROWS_CAP : r;
}

/* Row 5-278: a device on a PCIe 5.0 x16 link (or wider) streams from
 * CU_STREAM_ROWS_FAST rows. There the streamed side is bound by the host's
 * fill and the copy, both near their fixed cost from 64 rows, and the CPU's
 * expert time per row is the same as on other hosts, so the crossover
 * halves: 128 rows on the RTX PRO 4000 Blackwell for Qwen3-30B-A3B and
 * Qwen4-35B-A3B, against 256 on the RTX 3070 Ti Laptop (PCIe 4.0 x8 as
 * built) and on the A10G (4.0 x16) for Qwen3.6-35B-A3B. */
#define CU_STREAM_ROWS_FAST 128
#define CU_LINK_FAST_GTS 32   /* PCIe 5.0: 32 GT/s a lane */
#define CU_LINK_FAST_WIDTH 16

int cu_stream_rows_link(int fixed, int gts, int width) {
    if (gts >= CU_LINK_FAST_GTS && width >= CU_LINK_FAST_WIDTH && fixed > CU_STREAM_ROWS_FAST)
        return CU_STREAM_ROWS_FAST;
    return fixed;
}

/* The GT/s a lane and the lanes of one PCIe function's widest link, from
 * its sysfs directory ("32.0 GT/s PCIe", "16"); 0 when unreadable
 * ("Unknown" on a virtual function or an emulated bridge, 255 lanes). */
static void link_of(const char *dir, int *gts, int *width) {
    char path[600], buf[64];
    *gts = *width = 0;
    snprintf(path, sizeof(path), "%s/max_link_speed", dir);
    FILE *f = fopen(path, "r");
    if (f) {
        if (fgets(buf, sizeof(buf), f)) *gts = atoi(buf);
        fclose(f);
    }
    snprintf(path, sizeof(path), "%s/max_link_width", dir);
    f = fopen(path, "r");
    if (f) {
        if (fgets(buf, sizeof(buf), f)) *width = atoi(buf);
        fclose(f);
    }
    if (*width <= 0 || *width > 32) *gts = *width = 0;
}

/* The device's host link: the narrowest and slowest of its own PCIe link
 * and every bridge's above it (a x16 card in a x8 slot runs at x8), read
 * from Linux's sysfs (/sys/bus/pci/devices/<bus id>, resolved to the path
 * through its bridges). 0 in *gts and *width when any of them is
 * unreadable, or off Linux.
 * shortcut: Linux sysfs only; Windows reads 0 and keeps the fixed count:
 * read NVML (nvmlDeviceGetMaxPcieLinkGeneration and Width, by LoadLibrary
 * of nvml.dll) when a Windows host with a PCIe 5.0 GPU can measure it. */
void cu_dev_link(const CuDev *d, int *gts, int *width) {
    *gts = *width = 0;
#if defined(__linux__)
    char id[32], link[96], rel[400], dir[512];
    if (!d || cudaDeviceGetPCIBusId(id, (int)sizeof(id), d->index) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    for (char *c = id; *c; c++) *c = (char)tolower((unsigned char)*c);
    /* The entry links to the function's place in the device tree,
     * "../../../devices/pci0000:00/0000:00:01.0/0000:01:00.0", which lists
     * the bridges above it in order. */
    snprintf(link, sizeof(link), "/sys/bus/pci/devices/%s", id);
    const ssize_t n = readlink(link, rel, sizeof(rel) - 1);
    if (n <= 0 || (size_t)n >= sizeof(rel) - 1) return;
    rel[n] = '\0';
    const char *tree = strstr(rel, "devices/");
    if (!tree) return;
    snprintf(dir, sizeof(dir), "/sys/%s", tree);
    int g = 1 << 30, w = 1 << 30, levels = 0;
    for (;;) {
        const char *base = strrchr(dir, '/');
        /* A PCI function's directory is named domain:bus:dev.fn; the chain
         * ends at the host bridge (pci0000:00). */
        if (!base || strncmp(base + 1, "pci", 3) == 0 || !strchr(base + 1, ':')) break;
        int lg, lw;
        link_of(dir, &lg, &lw);
        if (!lg) return;
        if (lg < g) g = lg;
        if (lw < w) w = lw;
        levels++;
        *strrchr(dir, '/') = '\0';
    }
    if (levels) {
        *gts = g;
        *width = w;
    }
#else
    (void)d;
#endif
}

/* Streaming for a part whose host asked for it (st_wanted): the host
 * layers' layouts, two pinned staging buffers and the device buffer, each
 * the largest host layer's set, and the experts' scratch (alloc_buffers,
 * with m->ne set). Returns what *stream_rows becomes: 0 when the buffers
 * do not fit (said), else the host's row count, the device's fixed one
 * (DV_STREAM_FIXED), or the probe's where it asked for one (-1). */
static int st_setup(CuModel *m, const MoEConfig *mc) {
    m->st_lay = (CuStLay *)calloc((size_t)m->n_layers, sizeof(CuStLay));
    if (!m->st_lay) return 0;
    for (int i = 0; i < m->n_layers; i++)
        if (m->host->layers[m->l0 + i]) {
            m->st_lay[i] = st_layout(m->cfg, m->w, mc, m->l0 + i);
            if (m->st_lay[i].bytes > m->st_bytes) m->st_bytes = m->st_lay[i].bytes;
        }
    int ok = m->st_bytes > 0;
    for (int b = 0; ok && b < 2; b++)
        ok = cudaMallocHost((void **)&m->st_host[b], m->st_bytes) == cudaSuccess &&
             cudaEventCreateWithFlags(&m->st_ev[b], cudaEventDisableTiming) == cudaSuccess;
    ok = ok &&
         cudaMallocHost((void **)&m->st_pick_h, (size_t)m->max_rows * m->top_k * 4) ==
             cudaSuccess &&
         cudaEventCreateWithFlags(&m->st_pev, cudaEventDisableTiming) == cudaSuccess &&
         (m->st_used = (unsigned char *)malloc((size_t)m->ne)) != NULL;
    if (ok) m->st_dev = dev_alloc(m, m->st_bytes);
    if (!ok || !m->st_dev) {
        (void)cudaGetLastError();
        fprintf(stderr, "[moe-split] no room for the streamed prompt steps' buffers (%.0f MB on "
                "the device, %.0f MB of pinned host RAM): prompts run the experts on the CPU\n",
                (double)m->st_bytes / 1e6, 2.0 * (double)m->st_bytes / 1e6);
        return 0;
    }
    printf("[moe-split] streamed prompt steps fill the staging buffer with %s\n", dv_nt_kind());
    const int asked = *m->host->stream_rows;
    const int i0 = st_next(m, 0);
    const int mx = i0 >= 0 && m->st_lay[i0].t13 == CU_WT_MXFP4;
    int gts = 0, width = 0;
    if (asked == DV_STREAM_FIXED) {
        cu_dev_link(m->dev, &gts, &width);
        m->st_rows = cu_stream_rows_link(cu_stream_rows_fixed(m->ne, m->top_k, mx,
                                                              cu_dev_integrated(m->dev)),
                                         gts, width);
    } else {
        m->st_rows = asked < 0 ? st_probe(m) : asked;
    }
    return m->st_rows;
}

/* The graph for (n, nw) and the step's attention plan, captured on first use; NULL when the step should
 * launch directly (graphs off, a large step, or a capture failure). */
static cudaGraphExec_t graph_for(CuModel *m, int n, int nw) {
    if (!m->graphs_on || n > CU_GRAPH_MAX_ROWS || m->host) return NULL;
    /* The recording's grids and kernels depend on (n, the decode rows:
     * n_gr, the rows that want logits: n_dec, which is nw on the head's
     * part, run blocks, rest rows, chunks), each under 1024 for a step of
     * at most CU_GRAPH_MAX_ROWS, and on whether the ids, the logits or
     * both come back (bits 61 and 62; row 5-193), and on whether the
     * greedy rows have EOS masks (bit 63: the mask kernel, its count read
     * on the device), and on whether the draft undo records (bit 57: its
     * copies, their lists read on the device), and on whether the step runs
     * adapters and steering (bits 58 and 59: their kernels, the tables read
     * on the device; row 5-93). */
    const uint64_t ids = m->n_greedy > 0, all = m->n_greedy > 0 && m->n_greedy == nw;
    const uint64_t masked = m->n_mask > 0, armed = m->rb_on != 0;
    /* Taps need no key bit: set_taps drops every graph, so each graph
     * recorded since records the taps set now. */
    const uint64_t lora = m->lora_on != 0, steer = m->steer_on != 0;
    uint64_t key = ((uint64_t)n << 50) | ((uint64_t)(unsigned)m->n_gr << 40) |
                   ((uint64_t)(unsigned)m->n_dec << 30) | ((uint64_t)(unsigned)m->n_blocks << 20) |
                   ((uint64_t)(unsigned)m->n_rest << 10) | (uint64_t)(unsigned)m->n_split |
                   (armed << 57) | (lora << 58) | (steer << 59) | (ids << 61) | (all << 62) |
                   (masked << 63);
    int lru = 0;
    for (int i = 0; i < CU_GRAPH_CACHE; i++) {
        CuGraph *c = &m->graph[i];
        if (c->exec && c->key == key) {
            c->used = ++m->graph_tick;
            m->graph_replays++;
            return c->exec;
        }
        if (c->used < m->graph[lru].used) lru = i;   /* an empty entry has used 0 */
    }
    cudaStream_t s = m->dev->stream;
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return NULL;
    m->failed = 0;
    m->capturing = 1;
    record_step(m, n, nw);
    m->capturing = 0;
    cudaGraph_t g = NULL;
    cudaError_t e = cudaStreamEndCapture(s, &g);
    cudaGraphExec_t ex = NULL;
    if (e != cudaSuccess || m->failed || !g || cudaGraphInstantiate(&ex, g, 0) != cudaSuccess) {
        if (g) cudaGraphDestroy(g);
        (void)cudaGetLastError();
        m->failed = 0;
        return NULL;
    }
    cudaGraphDestroy(g);
    if (m->graph[lru].exec) cudaGraphExecDestroy(m->graph[lru].exec);
    m->graph[lru].exec = ex;
    m->graph[lru].key = key;
    m->graph[lru].used = ++m->graph_tick;
    m->graph_captures++;
    return ex;
}

/* Splits a step's rows for attention: runs of at least attn_rows_min rows
 * of one slot at consecutive positions that want no logits go to
 * cu_attention_rows in blocks of up to CU_ATTN_RB rows, as (first row,
 * rows) pairs at map; every other row goes to cu_attention, listed at
 * map + 2 max_rows. Sets n_blocks and n_rest. A step without runs lists
 * every row: cu_attention gets no row map then (n_blocks 0), as before
 * runs had their own kernel.
 * The two kernels round differently. Each gives a row the bits of its
 * position and context alone (cu_attention_rows' tiles start at position
 * 0 whatever the run), so a row's kernel must not depend on its step's
 * other rows: a prompt row (no logits) always takes the run kernel, and a
 * row that wants logits (a decode or draft row, or a prompt's last row)
 * always takes cu_attention. A prompt then gets the same KV and first
 * token however the engine cuts it into chunks. The rows that want logits
 * are the step's first nd rows (stage_meta's device order). */
/* Writes the step's block tables into tbl_h (cu_kernels.h kv_at): R ints, device row r's
 * offset from r to its entries, then each sequence's entries for blocks 0 .. its last row's
 * pos / CU_KV_BS. A row after one of its sequence's rows shares (and may extend) their
 * entries. table NULL: the fixed table, slot s's block i being s x max_blocks + i. Returns
 * -1 for a position or block id out of range (or more sequences than the tables hold).
 * swa: the sliding tables, into the region tbl_ints ints on, where an entry below a row's
 * window less DV_SWA_MARGIN is not read (the host gave it back: -1) and is copied as it is. */
static int stage_tables(CuModel *m, int n, const int *pos, const int *slot,
                        const int *const *table, int swa) {
    int *t = m->tbl_h + (swa ? m->tbl_ints : 0);
    const int R = m->max_rows, cap = (int)m->tbl_ints - R;
    const int nkb = swa ? m->n_kv_blocks_swa : m->n_kv_blocks;
    int used = 0;
    for (int r = 0; r < n; r++) {
        const int nb = pos[r] / CU_KV_BS + 1;
        if (pos[r] < 0 || nb > m->max_blocks) return -1;
        int share = -1;
        for (int q = r - 1; q >= 0 && share < 0; q--)
            if (slot[q] == slot[r] && (!table || table[q] == table[r])) share = q;
        int first, i0 = 0;
        if (share >= 0) {
            first = t[share] + share;
            if (share == r - 1) i0 = pos[r - 1] / CU_KV_BS + 1;
        } else {
            if (used + m->max_blocks > cap) return -1;
            first = R + used;
            used += m->max_blocks;
        }
        const int lo = swa ? pos[r] + 1 - m->cfg->swa_window - DV_SWA_MARGIN : 0;
        const int live = lo > 0 ? lo / CU_KV_BS : 0;
        for (int i = i0; i < nb; i++) {
            const int b = table ? table[r][i] : slot[r] * m->max_blocks + i;
            if (i >= live && (b < 0 || b >= nkb)) return -1;
            t[first + i] = b;
        }
        t[r] = first - r;
    }
    return 0;
}

/* Tests: the cuBLASLt offer lt_pick takes for each weight shape of m, or -1, into offer[0 .. cap),
 * when the trial reads one bit of its output row `row` wrong for the first `bad` offers. Rows 0 to
 * R - 1 are the trial's call, R its one-row call, R + 1 to 2R + 1 the same when they add; R is
 * CU_LT_TRIAL_ROWS. An offer is found by the algorithm lt_pick stored, among the offers of the same
 * query: another query can return an algorithm with other bytes. The model keeps its own picks.
 * Returns the shapes; 0 on HIP. */
int cu_model_test_lt_offers(CuModel *m, int bad, int row, int *offer, int cap) {
#if defined(DAVROS_HIP)
    (void)m; (void)bad; (void)row; (void)offer; (void)cap;
    return 0;
#else
    cudaSetDevice(m->dev->index);
    for (int k = 0; k < m->n_lt && k < cap; k++) {
        CuLtPlan p = m->lt[k];
        cublasLtMatmulHeuristicResult_t r[CU_LT_OFFERS];
        memset(r, 0, sizeof(r));
        const int n = lt_pick(m, &p, bad, row, r) >= 0 ? CU_LT_OFFERS : 0;
        offer[k] = -1;
        for (int i = 0; offer[k] < 0 && i < n; i++)
            if (memcmp(&r[i].algo, &p.algo, sizeof(p.algo)) == 0) offer[k] = i;
    }
    return m->n_lt;
#endif
}

/* Tests: the most rows of one cuBLASLt call set to `rows` for every shape of m (0: left as they
 * are). Returns the least it was before; 0 without a shape. */
int cu_model_test_lt_call(CuModel *m, int rows) {
    int least = 0;
#if !defined(DAVROS_HIP)
    for (int k = 0; k < m->n_lt; k++) {
        if (!m->lt[k].ok) continue;
        if (!least || m->lt[k].call < least) least = m->lt[k].call;
        if (rows > 0) m->lt[k].call = rows;
    }
#else
    (void)m; (void)rows;
#endif
    return least;
}

/* Tests: every byte of the KV buffers set to `byte`, so that a read of a position no step wrote
 * has a known value in place of whatever the allocation held. Returns 0, or -1. */
int cu_model_test_kv_fill(CuModel *m, int byte) {
    if (!m) return -1;
    cudaSetDevice(m->dev->index);
    cudaStream_t st = m->dev->stream;   /* the steps' stream: the fill is ordered before them */
    const size_t es = m->kv_q8 ? 1 : 2;
    const size_t kv = (size_t)m->n_kv_blocks * (size_t)m->pos_elems * CU_KV_BS;
    const size_t ks = m->swa ? (size_t)m->n_kv_blocks_swa * (size_t)m->pos_elems_swa * CU_KV_BS : 0;
    int ok = cudaMemsetAsync(m->kc, byte, kv * es, st) == cudaSuccess;
    if (m->vc) ok = ok && cudaMemsetAsync(m->vc, byte, kv * es, st) == cudaSuccess;
    if (m->kv_q8)
        ok = ok && cudaMemsetAsync(m->kv_sc.k, byte, kv / 32 * 2, st) == cudaSuccess &&
             cudaMemsetAsync(m->kv_sc.v, byte, kv / 32 * 2, st) == cudaSuccess;
    if (m->swa)
        ok = ok && cudaMemsetAsync(m->kc_swa, byte, ks * es, st) == cudaSuccess &&
             cudaMemsetAsync(m->vc_swa, byte, ks * es, st) == cudaSuccess;
    if (m->swa && m->kv_q8)
        ok = ok && cudaMemsetAsync(m->kv_sc_swa.k, byte, ks / 32 * 2, st) == cudaSuccess &&
             cudaMemsetAsync(m->kv_sc_swa.v, byte, ks / 32 * 2, st) == cudaSuccess;
    /* Read back: the first and the last element of K. */
    unsigned char got[2] = { 0, 0 };
    ok = ok && cudaStreamSynchronize(st) == cudaSuccess &&
         cudaMemcpy(&got[0], m->kc, 1, cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(&got[1], (unsigned char *)m->kc + kv * es - 1, 1,
                    cudaMemcpyDeviceToHost) == cudaSuccess;
    return ok && got[0] == (unsigned char)byte && got[1] == (unsigned char)byte ? 0 : -1;
}

void cu_model_set_tables(CuModel *m, const int *const *table) {
    if (m) m->step_table = table;
}

void cu_model_set_tables_swa(CuModel *m, const int *const *table) {
    if (m) m->step_table_swa = table;
}

int cu_model_kv_blocks(const CuModel *m) { return m && m->paged ? m->n_kv_blocks : 0; }

int cu_model_kv_blocks_swa(const CuModel *m) { return m && m->swa ? m->n_kv_blocks_swa : 0; }

/* Copies the first n positions of block src's heads [h0, h0 + nh) of width hd, from element
 * ofs of a position (kv_at: a head keeps [CU_KV_BS][hd] in a block, so its first n positions
 * are its first n x hd elements), into block dst: one 2D copy per buffer at a pitch of a
 * head's CU_KV_BS x hd, for K, V and (8-bit) their scales at offset / 32. */
static int kv_heads_copy(CuModel *m, int src, int dst, int n, size_t ofs, size_t hd, size_t nh) {
    const size_t run = (size_t)CU_KV_BS * hd, blk = (size_t)m->pos_elems * CU_KV_BS;
    void *const buf[4] = { m->kc, m->vc, m->kv_q8 ? m->kv_sc.k : NULL,
                           m->kv_q8 ? m->kv_sc.v : NULL };
    for (int i = 0; i < 4; i++) {
        if (!buf[i]) continue;   /* MLA's one row is K; F16 has no scales */
        /* Codes are es bytes an element; scales one F16 per 32 elements. */
        const size_t w = i < 2 ? (m->kv_q8 ? 1 : 2) : 2, div = i < 2 ? 1 : 32;
        char *b = (char *)buf[i];
        const size_t s0 = ((size_t)src * blk + ofs * CU_KV_BS) / div * w;
        const size_t d0 = ((size_t)dst * blk + ofs * CU_KV_BS) / div * w;
        if (cudaMemcpy2DAsync(b + d0, run / div * w, b + s0, run / div * w,
                              (size_t)n * hd / div * w, nh, cudaMemcpyDeviceToDevice,
                              m->dev->stream) != cudaSuccess)
            return -1;
    }
    return 0;
}

int cu_model_kv_block_copy(CuModel *m, int src, int dst, int n) {
    if (!m || !m->paged || m->swa || m->pending || src < 0 || dst < 0 || src >= m->n_kv_blocks ||
        dst >= m->n_kv_blocks || src == dst || n < 1 || n > CU_KV_BS)
        return -1;
    if (cudaSetDevice(m->dev->index) != cudaSuccess) return -1;
    /* Every layer's heads one width: a position's heads lie in a row, one copy for all. */
    if (!m->mixed)
        return kv_heads_copy(m, src, dst, n, 0, (size_t)m->hd, (size_t)m->pos_elems / m->hd);
    for (int l = 0; l < m->n_layers; l++) {
        const CuLayer *y = &m->L[l];
        if (y->kvd > 0 && y->kv_src < 0 && !y->lin &&
            kv_heads_copy(m, src, dst, n, (size_t)y->kv_ofs, (size_t)y->hd, (size_t)y->nk) != 0)
            return -1;
    }
    return 0;
}

static void plan_attn_rows(CuModel *m, const int *pos, const int *slot, int nd, int n, int *map) {
    int *rest = map + 2 * m->max_rows;
    m->n_blocks = 0;
    m->n_rest = 0;
    for (int r = 0; r < n;) {
        /* A row that wants logits is never in a run. */
        int run = r >= nd;
        int e = r + 1;
        while (run && e < n && slot[e] == slot[r] && pos[e] == pos[e - 1] + 1) e++;
        if (run && m->attn_rows_min > 0 && e - r >= m->attn_rows_min &&
            !m->mixed && cu_attn_rows_ok(m->hd, m->dev->attn_rows)) {
            for (int b = r; b < e; b += CU_ATTN_RB) {
                map[2 * m->n_blocks] = b;
                map[2 * m->n_blocks + 1] = e - b < CU_ATTN_RB ? e - b : CU_ATTN_RB;
                m->n_blocks++;
            }
        } else {
            for (int i = r; i < e; i++) rest[m->n_rest++] = i;
        }
        r = e;
    }
}

/* The chunks cu_attention launches for this step's rest rows (rest: their
 * indexes, plan_attn_rows'): 1 for an unsplit step, else as many as the
 * longest context needs, rounded up to CU_ATTN_SPLIT_STEP and at most
 * attn_split. */
static void plan_attn_split(CuModel *m, const int *pos, const int *rest) {
    m->n_split = 1;
    if (m->attn_split <= 1 || m->n_rest > CU_GEMV_MAX_ROWS) return;
    int ctx = 1;
    for (int i = 0; i < m->n_rest; i++)
        if (pos[rest[i]] + 1 > ctx) ctx = pos[rest[i]] + 1;
    int k = (ctx + m->attn_chunk - 1) / m->attn_chunk;
    k = (k + CU_ATTN_SPLIT_STEP - 1) / CU_ATTN_SPLIT_STEP * CU_ATTN_SPLIT_STEP;
    m->n_split = k < m->attn_split ? k : m->attn_split;
}

/* lim, lowered to the most rows a step may have and still run weight wt's
 * kernel of a step of rows rows: the GEMV up to its switch, cu_kq_gemm up
 * to kq_rows (neither's bits depend on the other rows), and cuBLAS not
 * past rows (its bits depend on the shape). */
static int same_rows_w(const CuModel *m, const CuW *wt, int rows, int lim) {
    int g = gemm_from(m, wt), k = kq_rows(m, wt);
    int w = rows < g ? g - 1 : rows <= k ? k : rows;
    return w < lim ? w : lim;
}

/* The most rows (rows .. max_rows) a step may have and still run every
 * kernel a step of `rows` decode rows runs (DvBackendOps.same_kernel_rows):
 * the GEMVs are batch invariant up to the first weight that switches to
 * cuBLAS (whose bits depend on the shape, so a step already on it may not
 * grow), and split attention holds while the step has at most
 * CU_GEMV_MAX_ROWS rows for cu_attention. */
int cu_model_same_kernel_rows(const CuModel *m, int rows) {
    if (!m || rows < 1) return rows;
    int lim = m->max_rows;
    for (int l = 0; l <= m->n_layers; l++) {
        CuW *ws[CU_PART_WS];
        const int nw = part_ws((CuModel *)m, l, ws);
        for (int j = 0; j < nw; j++) {
            if (!ws[j]->q && !ws[j]->tr) continue;   /* the host's FFN (MoE split) */
            lim = same_rows_w(m, ws[j], rows, lim);
        }
        if (l == m->n_layers) break;
        const CuLayer *y = &m->L[l];
        /* A device MoE layer's decode rows take cu_moe_gemm from
         * moe_gemm_from()'s rows where the device runs it (record_moe);
         * neither expert kernel's bits depend on the other rows. */
        const int from = y->ex.router ? moe_gemm_from(m, y->ex.t13, y->ex.t2) : 0;
        if (y->ex.router && m->dev->kq_gemm && !m->kq_off && rows < from && lim >= from)
            lim = from - 1;
    }
    if (m->attn_split > 1 && rows <= CU_GEMV_MAX_ROWS && lim > CU_GEMV_MAX_ROWS) lim = CU_GEMV_MAX_ROWS;
    /* A streamed step runs the host layers' experts on the device. */
    if (m->st_rows > 0 && rows < m->st_rows && lim >= m->st_rows) lim = m->st_rows - 1;
    return lim > rows ? lim : rows;
}

int cu_model_moe_gemm_rows(const CuModel *m) {
    int from = 0;
    for (int l = 0; m && l < m->n_layers; l++) {
        const CuExperts *ex = &m->L[l].ex;
        const int r = ex->router ? moe_gemm_from(m, ex->t13, ex->t2) : 0;
        if (r && (!from || r < from)) from = r;
    }
    return m && m->dev->kq_gemm && !m->kq_off ? from : 0;
}

/* part_kernels' names for mm_kind's kernels and for the weight types. */
static const char *const MK_NAME[MK_N] = { "tr_gemv", "q8_dot", "q4_dot", "kq8", "gemv",
                                            "tr_gemm", "kq_gemm", "cublas" };

static const char *cu_wt_name(int t) {
    switch (t) {
    case CU_WT_F16: return "f16";
    case CU_WT_Q8_0: return "q8_0";
    case CU_WT_Q4K: return "q4_k";
    case CU_WT_Q5K: return "q5_k";
    case CU_WT_Q6K: return "q6_k";
    case CU_WT_F32: return "f32";
    case CU_WT_Q4_0: return "q4_0";
    case CU_WT_Q5_0: return "q5_0";
    case CU_WT_MXFP4: return "mxfp4";
    case CU_WT_Q5_1: return "q5_1";
    case CU_WT_TR: return "tr";
    default: return "other";
    }
}

/* The routed experts' kernel (moe_rows) for a step's prompt rows (prompt), or for a
 * one-row decode step: record_moe gives prompt rows cu_moe_gemm wherever a step of the
 * part reaches it, a decode row the GEMV, on 8-bit activations for K-quant gates. */
static const char *cu_expert_kind(const CuModel *m, int t13, int t2, int prompt) {
    if (prompt && m->dev->kq_gemm && !m->kq_off && m->max_rows >= moe_gemm_from(m, t13, t2))
        return "gemm";
    if (m->q8_act && expert_kq(t13)) return "kq8";
    return "gemv";
}

/* Adds kind to a '+'-joined list in buf (cap bytes) unless it is in it. */
static void kinds_add(char *buf, size_t cap, const char *kind) {
    size_t n = strlen(kind), have = strlen(buf);
    for (const char *p = buf; *p; ) {
        const char *e = strchr(p, '+');
        size_t len = e ? (size_t)(e - p) : strlen(p);
        if (len == n && strncmp(p, kind, n) == 0) return;
        p += len + (e ? 1 : 0);
    }
    if (have + n + 2 <= cap) snprintf(buf + have, cap - have, "%s%s", have ? "+" : "", kind);
}

void cu_model_kernels(const CuModel *m, char *buf, size_t cap) {
    if (!cap) return;
    buf[0] = '\0';
    if (!m) return;
    const CuDev *d = m->dev;
    char v[64];
    /* The switches: the module's code for this device, then the part's weights. */
    /* cu_gemv_q8_mma_usable wants compute 8.0, cu_kq_gemm_usable 7.5 (AR_MMA_ARCH). */
    const char *no_q8 = CU_TENSOR_CORES && d->cc < 80 ? "off:device" : "off:build";
    const char *no_kq = CU_TENSOR_CORES && d->cc < 75 ? "off:device" : "off:build";
    int lt_on = 0, lt_off = 0, q8 = 0, kinds_n = 0, blas = 0;
    char kinds[16][48];
    int kinds_t[16];
    for (int l = 0; l <= m->n_layers; l++) {
        CuW *ws[CU_PART_WS];
        const int nw = part_ws((CuModel *)m, l, ws);
        for (int j = 0; j < nw; j++) {
            const CuW *wt = ws[j];
            if (!wt->q && !wt->tr) continue;   /* the host's FFN (MoE split) */
            q8 |= wt->wt == CU_WT_Q8_0;
            /* As mm(): a step's prompt rows take cuBLAS wherever a step of the part
             * reaches it for the weight, else the kernel of the step's count. */
            const int k = gemm_from(m, wt) <= m->max_rows ? MK_BLAS : mm_kind(m, wt, m->max_rows);
            if (k == MK_BLAS) {
                blas = 1;
                if (wt->lt) lt_on++;
                else lt_off++;
            }
            int t = 0;
            while (t < kinds_n && kinds_t[t] != wt->wt) t++;
            if (t == kinds_n && kinds_n < 16) {
                kinds_t[kinds_n] = wt->wt;
                kinds[kinds_n++][0] = '\0';
            }
            if (t < kinds_n) kinds_add(kinds[t], sizeof(kinds[t]), MK_NAME[k]);
        }
    }
#if defined(DAVROS_HIP)
    (void)lt_on;
    dv_kernels_add(buf, cap, "cublaslt", blas ? "off:build" : "off:weights");
#else
    dv_kernels_add(buf, cap, "cublaslt", !blas ? "off:weights" : !lt_on ? "off:device"
                                         : lt_off ? "partial" : "on");
#endif
    const int mma_from = d->q8_mma ? cu_gemv_q8_mma_from() : 0;
    dv_kernels_add(buf, cap, "int8_mma", !d->q8_mma ? no_q8 : !q8 ? "off:weights"
                                         : !m->q8_act ? "off:DAVROS_CU_Q8_F32"
                                         : mma_from <= 0 ? "off:DAVROS_CU_Q8_MMA" : "on");
    dv_kernels_add(buf, cap, "kq_gemm", !d->kq_gemm ? no_kq : m->kq_off ? "off:DAVROS_CU_KQ"
                                        : !d->kq_max ? "off:DAVROS_CU_KQ_ROWS" : "on");
    /* plan_attn_rows' test, with the first reason it fails. */
    const int hd_ok = (m->hd == 64 || m->hd == 128) && !m->mixed;
    dv_kernels_add(buf, cap, "mma_attention", !CU_TENSOR_CORES ? "off:build"
                   : m->attn_rows_min <= 0 ? "off:DAVROS_CU_ATTN_ROWS" : !hd_ok ? "off:shape"
                   : !cu_attn_rows_ok(m->hd, d->attn_rows) ? "off:device" : "on");
    /* What a prompt step of max_rows rows runs each weight type on. */
    for (int t = 0; t < kinds_n; t++) {
        snprintf(v, sizeof(v), "prompt_%s", cu_wt_name(kinds_t[t]));
        dv_kernels_add(buf, cap, v, kinds[t]);
    }
    /* The routed experts the part runs: its own layers', or the split's streamed ones. */
    char ep[32] = "", ed[32] = "";
    for (int l = 0; l < m->n_layers; l++) {
        int t13 = -1, t2 = -1;
        if (m->L[l].ex.router) {
            t13 = m->L[l].ex.t13;
            t2 = m->L[l].ex.t2;
        } else if (m->st_rows > 0 && m->st_lay && m->st_lay[l].bytes) {
            t13 = m->st_lay[l].t13;
            t2 = m->st_lay[l].t2;
        }
        if (t13 < 0) continue;
        kinds_add(ep, sizeof(ep), cu_expert_kind(m, t13, t2, 1));
        if (m->L[l].ex.router) kinds_add(ed, sizeof(ed), cu_expert_kind(m, t13, t2, 0));
    }
    if (ep[0]) dv_kernels_add(buf, cap, "experts_prompt", ep);
    if (ed[0]) dv_kernels_add(buf, cap, "experts_decode", ed);
    /* The MoE split's expert cache (hc_setup) runs its picks with the host's arithmetic. */
    int cached = 0;
    for (int l = 0; m->hc && l < m->n_layers; l++) cached |= m->hc[l].n > 0;
    if (cached) dv_kernels_add(buf, cap, "experts_cached", "hx");
}

/* Row r's class in stage_meta's device order: 2, a row that wants no
 * logits (a prompt row); 1, a prompt chunk's last row (wanting logits,
 * right after a row of its slot's previous position that wants none);
 * else 0, a decode row (and every wanted row when merge is set). */
static int row_class(const DvStep *st, int r, int merge) {
    const unsigned char *w = st->want;
    if (w && !w[r]) return 2;
    if (merge || r == 0 || !w || w[r - 1]) return 0;
    return st->slot[r - 1] == st->slot[r] && st->pos[r - 1] == st->pos[r] - 1;
}

/* Row r's EOS mask (DvStep.mask) into the step's list, as wanted row nw's
 * offsets into logits: 1 when it fits (or the row has none), 0 when it
 * does not, and the row then gets its logits instead of an id. */
static int mask_row(CuModel *m, const DvStep *st, int r, int nw) {
    const DvMask *mk = st->mask ? &st->mask[r] : NULL;
    if (!mk || mk->n <= 0) return 1;
    if (m->n_mask + mk->n > CU_MASK_MAX) return 0;
    for (int k = 0; k < mk->n; k++) {
        if (mk->ids[k] < 0 || mk->ids[k] >= m->cls_vn) return 0;
    }
    int *at = m->mask_h + 1 + m->n_mask;
    for (int k = 0; k < mk->n; k++) at[k] = nw * m->cls_vn + mk->ids[k];
    m->n_mask += mk->n;
    return 1;
}

/* Token t's embedding row into out (dim floats): from the table the file
 * keeps (embd_raw, GPT-OSS's Q8_0 token_embd, decoded by the host's
 * dequant as the CPU's embed_token_raw; a row that does not decode becomes
 * zeros, as there), else embd_f32 or the BF16 table (DvHost.embed_token). */
static void embed_row(const Config *cfg, const TransformerWeights *w, float *out, int t, int dim) {
    if (!w->embd_raw) {
        g_host->embed_token(out, t, w->embd_f32, w->token_embedding_table, dim);
    } else {
        const size_t rb = gguf_row_bytes((GGUFType)w->embd_raw_type, (size_t)dim);
        const unsigned char *row = (const unsigned char *)w->embd_raw + (size_t)t * rb;
        if (g_host->dequant(out, row, w->embd_raw_type, (size_t)dim) != 0)
            memset(out, 0, (size_t)dim * sizeof(float));
    }
    /* Gemma's sqrt(dim), as transformer_embed_token. */
    if (cfg->embd_scale > 0.0f)
        for (int i = 0; i < dim; i++) out[i] *= cfg->embd_scale;
}

/* Qwen4's n-gram embedding rows of the step's row at device row i: the
 * table rows of token t's n-grams with its slot's tokens before pos
 * (q4_tok, by position; none before 0, which cuts the window as the CPU's
 * q4_prev reset does), decoded by the host into the meta block after ord;
 * then t becomes the slot's token at pos. A slot's rows come in position
 * order, so each row's predecessors are staged before it. */
/* Token t's row of Gemma 4's per_layer_token_embd into device row i of meta's token rows
 * (after ord), decoded by the host's dequant and scaled by sqrt(ple_dim) / sqrt(2), as
 * gemma4_ple_rows' step 2: a token outside the vocabulary takes token 0's row there too, and
 * a row that does not decode becomes zeros, as embed_token_raw's (the Vulkan module's
 * g4_tok_row). */
static void g4_tok_row(CuModel *m, int t, int i) {
    const Gemma4Weights *g4 = m->w->g4;
    const size_t pw = (size_t)m->g4_pw, R = (size_t)m->max_rows;
    float *out = (float *)(void *)(m->meta_h + R * (size_t)m->dim * 4 + meta_ints_bytes(R)) +
                 (size_t)i * pw;
    const size_t rb = gguf_row_bytes((GGUFType)g4->tok_type, pw);
    const unsigned char *row =
        (const unsigned char *)g4->tok + (size_t)(t >= 0 && t < m->vocab ? t : 0) * rb;
    if (g_host->dequant(out, row, g4->tok_type, pw) != 0) memset(out, 0, pw * sizeof(float));
    const float s = sqrtf((float)m->cfg->ple_dim) * (1.0f / sqrtf(2.0f));
    for (size_t k = 0; k < pw; k++) out[k] *= s;
}

static void stage_ngram(CuModel *m, int t, int pos, int sl, int i) {
    const Qwen4Weights *q = m->q4;
    const int R = m->max_rows;
    int *ring = m->q4_tok + (size_t)sl * Q4_TOKS;
    float *emb = (float *)(void *)(m->meta_h + (size_t)R * m->dim * 4 + meta_ints_bytes(R)) +
                 (size_t)i * m->ple_w;
    if (t < 0 || t >= m->vocab) {
        memset(emb, 0, (size_t)m->ple_w * 4);
        return;
    }
    int prev[Q4_MAX_NGRAM];
    for (int j = 0; j < Q4_MAX_NGRAM; j++)
        prev[j] = j < Q4_TOKS && pos - 1 - j >= 0 ? ring[(pos - 1 - j) % Q4_TOKS] : -1;
    uint64_t rows[Q4_MAX_PLE_HEADS];
    qwen4_ngram_rows(rows, t, prev, q);
    for (int h = 0; h < q->n_heads; h++) {
        float *o = emb + (size_t)h * q->row_dim;
        const uint8_t *src = q->table + rows[h] * q->table_row_bytes;
        if (rows[h] >= q->table_rows || g_host->dequant(o, src, q->table_type, (size_t)q->row_dim))
            memset(o, 0, (size_t)q->row_dim * 4);
    }
    ring[pos % Q4_TOKS] = t;
}

/* The host side of a step for m: the rows, positions, slots and wanted
 * rows into its meta buffer, and the attention plan. The device holds the
 * step's rows in three classes, each in step order: decode rows (wanting
 * logits; m->n_gr of them), then the last rows of prompt chunks (wanting
 * logits: a row right after a row of its slot's previous position that
 * wants none), then the prompt rows that want none; m->n_dec counts the
 * first two. mm() runs decode rows by their own count and the rest on
 * the prompt rows' GEMM, so a prompt's last row runs with its chunk (the
 * engine never cuts a prompt's last row alone: batch_core.c plan). The
 * head's idx lists the device row of each wanted row in step order, and a
 * part without the head that of each step row, which record_out gathers
 * the rows back by. Returns the rows that want logits (0 on a part
 * without the head), or -1 for a bad row. */
static int stage_meta(CuModel *m, const DvStep *st) {
    int n = st->n, dim = m->dim, R = m->max_rows;
    float *xh = (float *)m->meta_h;
    int *posb = (int *)(m->meta_h + (size_t)R * dim * 4), *slotb = posb + R, *idx = slotb + R;
    const unsigned char *w = st->want;
    /* Each row's class, and where each class starts in the device order.
     * A chunk's last row before a decode row in the step (batch_core puts
     * decode rows first) would take the wanted rows out of step order:
     * such a step runs every wanted row as a decode row (merge). */
    int at[3] = { 0, 0, 0 }, merge = 0;
    for (int r = 0; r < n; r++) {
        if (st->pos[r] < 0 || st->pos[r] >= m->max_seq || st->slot[r] < 0 || st->slot[r] >= m->n_slots) return -1;
        const int c = row_class(st, r, 0);
        if (c == 0 && at[1] > 0) merge = 1;
        at[c]++;
    }
    if (merge) {
        at[0] += at[1];
        at[1] = 0;
    }
    m->n_gr = at[0];
    m->n_dec = at[0] + at[1];
    at[2] = m->n_dec;
    at[1] = at[0];
    at[0] = 0;
    /* Each device row's input (an embedding or the previous part's row),
     * position and slot. */
    int nw = 0;
    m->n_greedy = 0;
    m->n_mask = 0;
    /* The first part's rows of a step that launches eagerly (no graph:
     * graph_for's row limit, or graphs off) are embedded in record_in, in
     * pieces under their copy. A graph's copy reads the whole of meta_h
     * at its launch, so its rows are embedded here. */
    m->rows_deferred = m->first && !m->host && m->tp_n == 1 &&
                       (n > CU_GRAPH_MAX_ROWS || !m->graphs_on);
    m->step_tokens = st->tokens;
    int *ord = idx + 4 * R;   /* after idx, the run blocks (2R) and the rest */
    for (int r = 0; r < n; r++) {
        const int i = at[row_class(st, r, merge)]++;
        float *row = xh + (size_t)i * dim;
        ord[r] = i;
        if (!m->first) {
            memcpy(row, st->x + (size_t)r * dim, (size_t)dim * 4);
        } else {
            /* The n-gram rows and Gemma 4's token rows go with the meta copy, deferred rows
             * or not. */
            if (m->ple >= 0) stage_ngram(m, st->tokens[r], st->pos[r], st->slot[r], i);
            if (m->g4_pw > 0) g4_tok_row(m, st->tokens[r], i);
            if (m->rows_deferred) {
                m->row_src[i] = r;
            } else {
                int t = st->tokens[r];
                if (t < 0 || t >= m->vocab) memset(row, 0, (size_t)dim * 4);
                else embed_row(m->cfg, m->w, row, t, dim);
            }
        }
        posb[i] = st->pos[r];
        slotb[i] = st->slot[r];
        extras_row(m, r, i);
        if (!m->head) idx[r] = i;
        else if (!w || w[r]) {
            /* want 2: the row samples greedily, its argmax on the device
             * (record_out), where one rank holds the whole vocabulary and
             * its EOS mask fits (mask_row). */
            m->greedy[nw] = w && w[r] == 2 && m->tp_n == 1 && mask_row(m, st, r, nw);
            m->n_greedy += m->greedy[nw];
            idx[nw++] = i;
        }
    }
    /* The rows' block tables in device order (the host's, by step row). */
    {
        const int *const *ht = m->step_table, *const *hs = m->step_table_swa;
        m->step_table = m->step_table_swa = NULL;
        if ((m->paged && !ht) || (m->swa && !hs)) return -1;
        for (int r = 0; m->paged && r < n; r++) m->tbl_rows[ord[r]] = ht[r];
        if (stage_tables(m, n, posb, slotb, m->paged ? m->tbl_rows : NULL, 0) != 0) return -1;
        for (int r = 0; m->swa && r < n; r++) m->tbl_rows_swa[ord[r]] = hs[r];
        if (m->swa && stage_tables(m, n, posb, slotb, m->tbl_rows_swa, 1) != 0) return -1;
    }
    plan_attn_rows(m, posb, slotb, m->n_dec, n, idx + R);
    m->run_blocks += (unsigned long long)m->n_blocks;
    plan_attn_split(m, posb, idx + 3 * R);
    return nw;
}

/* The draft undo's step half (cu_model_seq_arm): for the step about to run, each armed slot's
 * rows (rb_k0, rb_pos, rb_rows) listed by device row in rb_list_h, and the armed slots after
 * them; rb_on when any. A slot armed with drafts its step does not hold (rows past p0 + n,
 * none of them, or more than CU_RB_ROWS) is left out: its settle then fails, unless every
 * draft is kept. Qwen4's armed rows' tokens go into rb_tok after the ring copy seq_arm made. A
 * slot's rows come together and in position order in the step (cu_q35_conv's rule). */
static void plan_rb(CuModel *m, const DvStep *st) {
    m->rb_on = 0;
    if (!m->rb_p0) return;   /* no undo on this part (not Qwen3.5, the MoE split, TP) */
    const int R = m->max_rows;
    const int *ord = (const int *)(void *)(m->meta_h + (size_t)R * m->dim * 4) + 6 * R;
    int *rows = m->rb_list_h + 1, *slots = rows + m->rb_cap + 1, nr = 0, ns = 0;
    for (int r = 0; r < st->n;) {
        const int sl = st->slot[r];
        int k = r + 1;
        while (k < st->n && st->slot[k] == sl) k++;
        const int cnt = k - r;
        if (m->rb_n[sl] > 0 && cnt <= CU_RB_ROWS && nr + cnt <= m->rb_cap &&
            st->pos[r] + cnt == m->rb_p0[sl] + m->rb_n[sl] && m->rb_p0[sl] > st->pos[r]) {
            m->rb_k0[sl] = nr;
            m->rb_pos[sl] = st->pos[r];
            m->rb_rows[sl] = cnt;
            m->rb_snapped[sl] = 1;
            for (int j = 0; j < cnt; j++) {
                rows[nr++] = ord[r + j];
                if (m->rb_tok && st->tokens)
                    m->rb_tok[(size_t)sl * (Q4_TOKS + CU_RB_ROWS) + Q4_TOKS + j] =
                        st->tokens[r + j];
            }
            slots[ns++] = sl;
        }
        r = k;
    }
    m->rb_list_h[0] = nr;
    slots[-1] = ns;
    m->rb_on = ns > 0;
}

/* The device side of a whole-model step: its events around the graph or
 * the recording, on m's stream. */
static void queue_step(CuModel *m, int n, int nw) {
    CuDev *d = m->dev;
    cudaSetDevice(d->index);
    d->cur ^= 1;
    d->chained = d->collected;
    d->collected = 0;
    m->failed = 0;
    if (cudaEventRecord(d->ev_start[d->cur], d->stream) != cudaSuccess) {
        m->failed = 1;
        return;
    }
    /* The greedy rows' EOS masks, ahead of the graph: their count rides in
     * the list, so one graph serves every count (key bit 63). */
    if (m->n_mask > 0) {
        m->mask_h[0] = m->n_mask;
        if (cudaMemcpyAsync(m->mask_d, m->mask_h, (size_t)(1 + m->n_mask) * 4,
                            cudaMemcpyHostToDevice, d->stream) != cudaSuccess) {
            m->failed = 1;
            return;
        }
    }
    cudaGraphExec_t g = graph_for(m, n, nw);
    if (g) {
        if (cudaGraphLaunch(g, d->stream) != cudaSuccess) m->failed = 1;
    } else if (m->host && m->st_rows > 0 && n >= m->st_rows) {
        record_streamed(m, n, nw);
    } else if (m->host) {
        /* The MoE split: each host layer's rows come back, the host adds
         * its FFN, and the next segment takes them (on this thread). */
        d->chained = 0;   /* the gap after the previous step is not one GPU step's */
        if (m->hc) hc_refill(m);   /* the step before has ended: no kernel reads a slot */
        for (int from = 0, stop = -1; !m->failed; from = stop + 1) {
            record_seg(m, n, nw, from, &stop);
            if (stop < 0) break;
            /* Each segment's own device time into the busy total (collect
             * adds the last one's); the host's experts are not GPU time. */
            float ms = 0.0f;
            if (m->failed || cudaEventRecord(d->ev_end[d->cur], d->stream) != cudaSuccess ||
                seg_wait(m, d->ev_end[d->cur]) != 0 || host_layer_ffn(m, stop, n) != 0) {
                m->failed = 1;
                break;
            }
            if (cudaEventElapsedTime(&ms, d->ev_start[d->cur], d->ev_end[d->cur]) == cudaSuccess &&
                ms >= 0.0f)
                atomic_fetch_add(&d->busy_ns, (unsigned long long)((double)ms * 1e6));
            if (cudaEventRecord(d->ev_start[d->cur], d->stream) != cudaSuccess) m->failed = 1;
        }
    } else {
        record_step(m, n, nw);
    }
    if (cudaEventRecord(d->ev_end[d->cur], d->stream) != cudaSuccess) m->failed = 1;
}

static int model_begin(CuModel *m, const DvStep *st, int *fence_fd);

/* model_begin, after which the next step runs no adapter or steering
 * unless cu_model_set_extras says so again. */
int cu_model_begin(CuModel *m, const DvStep *st, int *fence_fd) {
    const int rc = model_begin(m, st, fence_fd);
    if (m) m->lora_on = m->steer_on = 0;
    return rc;
}

static int model_begin(CuModel *m, const DvStep *st, int *fence_fd) {
    *fence_fd = -1;
    if (!m || !st || st->n <= 0 || st->n > m->max_rows || (m->first ? !st->tokens : !st->x))
        return -1;
    /* One step in flight; a TP rank steps with its group. */
    if (m->pending || m->tp_n > 1) return -1;
    int n = st->n, nw = stage_meta(m, st);
    m->step_rows = n;
    if (nw < 0) return -1;
    plan_rb(m, st);
    queue_step(m, n, nw);
    if (m->failed) {
        cudaStreamSynchronize(m->dev->stream);
        cudaError_t e = cudaGetLastError();
        fprintf(stderr, CU_TAG " step of %d rows failed to queue: %s\n", n, cudaGetErrorString(e));
        return -1;
    }
    m->pending = 1;
    m->pending_n = m->last ? nw : n;
    m->pending_ids = m->last ? m->n_greedy : 0;
    (void)arm_wait(m->dev, NULL);   /* not armed: end waits itself */
    return 0;
}

/* A device whose synchronize fails after the last error was cleared: a
 * sticky error (a cleared ordinary one would not repeat). */
static int dev_lost(CuDev *d) {
    cudaSetDevice(d->index);
    (void)cudaGetLastError();
    return cudaDeviceSynchronize() != cudaSuccess;
}

int cu_model_device_lost(CuModel *m) { return m ? dev_lost(m->dev) : 0; }

float *cu_model_end(CuModel *m) {
    if (!m || !m->pending) return NULL;
    m->pending = 0;
    m->end_failed = collect(m->dev) != 0;
    m->taps_ok = !m->end_failed && m->n_tap > 0;
    if (m->end_failed) return NULL;
    return m->pending_n > 0 ? m->out_h : NULL;
}

int cu_model_step_failed(const CuModel *m) { return !m || m->end_failed; }

int cu_model_set_taps(CuModel *m, const int *tap, int n) {
    if (!m || m->pending || n < 0 || n > DFLASH_MAX_TAPS || (n && !tap)) return -1;
    cudaSetDevice(m->dev->index);
    cudaFree(m->tap_d);
    cudaFreeHost(m->tap_h);
    m->tap_d = NULL;
    m->tap_h = NULL;
    m->n_tap = m->tap_w = m->taps_ok = 0;
    if (n == 0) return 0;
    /* The MoE split's and tensor parallel's steps run in segments or
     * across ranks: not here yet. */
    if (m->host || m->tp_n > 1) return -1;
    int w = 0;
    for (int j = 0; j < n; j++) {
        const int t = tap[j];
        if (t >= 0 ? t < m->l0 || t >= m->l0 + m->n_layers
                   : !m->last || (t == DV_TAP_HC_OUT ? !m->q4 : t != DV_TAP_NORM_OUT || m->q4))
            return -1;
        w += t == DV_TAP_HC_OUT ? m->wide : m->dim;
    }
    const size_t bytes = (size_t)m->max_rows * (size_t)w * 4;
    if (cudaMalloc((void **)&m->tap_d, 2 * bytes) != cudaSuccess) {
        m->tap_d = NULL;
        return -1;
    }
    if (cudaMallocHost((void **)&m->tap_h, bytes) != cudaSuccess) {
        cudaFree(m->tap_d);
        m->tap_d = NULL;
        m->tap_h = NULL;
        return -1;
    }
    memcpy(m->tap, tap, (size_t)n * sizeof(int));
    m->n_tap = n;
    m->tap_w = w;
    /* Graphs recorded before the taps lack them. */
    for (int i = 0; i < CU_GRAPH_CACHE; i++) {
        if (m->graph[i].exec) cudaGraphExecDestroy(m->graph[i].exec);
        m->graph[i].exec = NULL;
        m->graph[i].used = 0;
    }
    return 0;
}

const float *cu_model_end_taps(const CuModel *m) {
    return m && m->n_tap && m->taps_ok && !m->end_failed ? m->tap_h : NULL;
}

/* The device's ids where the wanted row's want was 2, -1 elsewhere (the
 * argmax ran on every wanted row; only those rows' ids stand for them). */
const int *cu_model_end_ids(const CuModel *m) {
    if (!m || m->end_failed || !m->last || m->pending_ids == 0) return NULL;
    for (int i = 0; i < m->pending_n; i++)
        if (!m->greedy[i]) m->ids_h[i] = -1;
    return m->ids_h;
}

/* ── A DFlash draft on the part's device (row 3-134) ────────────────────── */

/* A draft's KV bytes a position: K and V of every draft layer, F16. */
static size_t draft_kv_bytes_per_pos(const Config *dc, const MoEConfig *dmc) {
    return (size_t)dc->n_layers * 2u * (size_t)dc->n_kv_heads * (size_t)head_width(dc, dmc) * 2u;
}

/* A draft's rows a step: n_slots blocks of block_size, or its part's rows if more (a
 * context step of a prompt chunk). */
static int draft_rows(const TransformerWeights *dw, int n_slots, int max_rows) {
    const int rows = n_slots * dw->dflash->block_size;
    return rows > max_rows ? rows : max_rows;
}

size_t cu_model_draft_bytes(const Config *dc, const TransformerWeights *dw, const MoEConfig *dmc,
                            int n_slots, int max_seq, int max_rows) {
    if (!dc || !dw || !dw->dflash) return 0;
    const size_t fixed = fixed_bytes(dc, dw, dmc, 0, dc->n_layers, n_slots, max_seq,
                                     draft_rows(dw, n_slots, max_rows), 0, 1, NULL);
    return fixed == 0 ? 0
                      : fixed + (size_t)n_slots * (size_t)max_seq * draft_kv_bytes_per_pos(dc, dmc);
}

static int draft_attach(CuModel *m, const CuDraftIn *in, char *err, size_t err_cap) {
    const Config *dc = in->cfg;
    const TransformerWeights *dw = in->w;
    const MoEConfig *dmc = in->mc;
    const char *why = !m || !dc || !dw || !dw->dflash ? "not a DFlash draft"
                      : m->draft ? "the part has a draft already"
                      : !m->last || !m->first || m->tp_n > 1 || m->host || m->q4
                          ? "the draft goes on a part that holds the whole model"
                      : dw->dflash->target_dim != m->dim
                          ? "its input projection does not take the model's width"
                      : dc->vocab_size != m->vocab ? "its vocabulary is not the model's"
                      : cu_model_supported(dc, dw, dmc);
    if (why) {
        if (err && err_cap) snprintf(err, err_cap, "%s", why);
        return -1;
    }
    const int rows = draft_rows(dw, m->n_slots, m->max_rows);
    CuModel *g = model_create(m->dev, dc, dw, dmc, 0, dc->n_layers, m->n_slots, m->max_seq, rows,
                              NULL, NULL, NULL, NULL, err, err_cap);
    if (!g) return -1;
    /* Every block row takes cu_attention (a run kernel reads its rows causally). */
    g->attn_rows_min = 0;
    /* The head is m's: its weights and its F16 copy. It has no fixed cuBLASLt algorithm here,
     * since lt_plans(m) runs after the draft is attached. */
    g->cls = m->cls;
    g->cls_lent = 1;
    m->draft = g;
    return 0;
}

int cu_model_draft_ctx(CuModel *tg, const int *rows, const int *pos, const int *slot, int n) {
    /* CHK marks m: here the draft, whose stream is the target's. */
    CuModel *m = tg ? tg->draft : NULL;
    if (!m || tg->pending || n < 0 || n > m->max_rows || !tg->taps_ok || tg->end_failed)
        return -1;
    if (n == 0) return 0;
    const int R = m->max_rows, tw = m->dfc.n;
    if (tw != tg->tap_w) return -1;
    for (int k = 0; k < n; k++) {
        if (rows[k] < 0 || rows[k] >= tg->step_rows || pos[k] < 0 || pos[k] >= m->max_seq ||
            slot[k] < 0 || slot[k] >= m->n_slots)
            return -1;
        m->ctx_h[k] = rows[k];
        m->ctx_h[R + k] = pos[k];
        m->ctx_h[2 * R + k] = slot[k];
    }
    cudaSetDevice(m->dev->index);
    cudaStream_t s = m->dev->stream;
    void *st = (void *)s;
    const float eps = m->cfg->rms_norm_eps;
    const int *rd = m->ctx_d, *pd = rd + R;
    m->failed = 0;
    /* The draft's KV is its slots' fixed table (it pages nothing): the rows' entries for
     * cu_kv_store, which the next block step's tables replace. */
    if (stage_tables(m, n, pos, slot, NULL, 0) != 0) return -1;
    const size_t seqs = (size_t)(n < m->n_slots ? n : m->n_slots);
    /* The step-order taps of the kept rows (record_taps_out's half of tap_d), through fc and
     * its norm: the context vector, one a row, in x. */
    const float *step = tg->tap_d + (size_t)tg->max_rows * tg->tap_w;
    if (cudaMemcpyAsync(m->ctx_d, m->ctx_h, 3 * (size_t)R * 4, cudaMemcpyHostToDevice, s) !=
            cudaSuccess ||
        cudaMemcpyAsync(m->tbl_d, m->tbl_h, ((size_t)R + seqs * m->max_blocks) * 4,
                        cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaEventRecord(m->ctx_ev, s) != cudaSuccess)
        return -1;
    CHK(cu_gather_rows(st, step, m->ctx_in, rd, n, tw));
    m->n_gr = n;   /* every row by its count (mm) */
    m->xh_of = m->xq_of = m->xr_of = NULL;
    mm(m, &m->dfc, m->ctx_in, m->x, n, 0);
    CHK(cu_rmsnorm(st, m->x, m->dfc_norm, m->x, m->dim, n, eps));
    m->xh_of = m->xq_of = m->xr_of = NULL;
    /* Each layer's K and V of that one vector: K normed per head and rotated at the row's
     * position, V as projected, into the draft's KV (dflash_inject's inject_layer). */
    for (int l = 0; l < m->n_layers; l++) {
        const CuLayer *y = &m->L[l];
        mm(m, &y->wk, m->x, m->k, n, 0);
        if (y->no_wv) {
            CHK(cudaMemcpyAsync(m->v, m->k, (size_t)n * y->kvd * 4, cudaMemcpyDeviceToDevice, s)
                    == cudaSuccess ? 0 : -1);
        } else {
            mm(m, &y->wv, m->x, m->v, n, 0);
        }
        if (y->kn) CHK(cu_qk_norm(st, NULL, m->k, NULL, NULL, y->kn, n, 0, y->nk, 0, y->hd, eps));
        CHK(cu_rope(st, NULL, m->k, pd, m->freq, n, 0, y->nk, y->hd, &m->rope));
        CHK(cu_kv_store(st, m->k, m->v, m->kc, m->vc, NULL, pd, m->tbl_d, n, y->nk, y->hd,
                        m->max_seq, y->kv_ofs, m->pos_elems));
    }
    m->xh_of = m->xq_of = m->xr_of = NULL;
    /* The pinned lists are rewritten by the next call: wait for their copy. */
    if (cudaEventSynchronize(m->ctx_ev) != cudaSuccess) m->failed = 1;
    return m->failed ? -1 : 0;
}

int cu_model_draft_block(CuModel *tg, const int *anchor, const int *pos0, const int *slot,
                         const int *want, int nb, int greedy, int *ids, float *logits) {
    CuModel *m = tg ? tg->draft : NULL;
    if (!m || tg->pending || nb <= 0 || (greedy ? !ids : !logits)) return -1;
    const struct DflashWeights *df = m->w->dflash;
    const int B = df->block_size, n = nb * B, R = m->max_rows;
    if (n > R) return -1;
    /* The step's rows, block by block: the anchor at pos0, then masks; rows 1 .. want of a
     * block want logits (2: its id alone). */
    int *tok = m->blk_h, *pos = tok + R, *sl = pos + R;
    unsigned char *wt = (unsigned char *)(void *)(sl + R);
    int nw = 0;
    for (int b = 0; b < nb; b++) {
        if (pos0[b] < 0 || pos0[b] + B > m->max_seq || slot[b] < 0 || slot[b] >= m->n_slots ||
            want[b] < 0 || want[b] >= B)
            return -1;
        for (int j = 0; j < B; j++) {
            const int r = b * B + j;
            tok[r] = j == 0 ? anchor[b] : df->mask_token;
            pos[r] = pos0[b] + j;
            sl[r] = slot[b];
            wt[r] = j >= 1 && j <= want[b] ? (unsigned char)(greedy ? 2 : 1) : 0;
            nw += wt[r] != 0;
        }
    }
    if (nw == 0) return 0;
    const DvStep st = { n, tok, NULL, pos, sl, wt, NULL, NULL, NULL, NULL };
    cudaSetDevice(m->dev->index);
    if (stage_meta(m, &st) != nw) return -1;
    /* Each row's attention end, by device row (stage_meta's ord): its block's last
     * position, or its own for a causal draft; the split covers the longest. */
    const int *ord = (const int *)(void *)(m->meta_h + (size_t)R * m->dim * 4) + 6 * R;
    int *aend = m->ctx_h + 3 * R;
    for (int r = 0; r < n; r++)
        aend[ord[r]] = df->causal ? pos[r] : pos0[r / B] + B - 1;
    const int *rest = (const int *)(void *)(m->meta_h + (size_t)R * m->dim * 4) + 5 * R;
    plan_attn_split(m, aend, rest);
    cudaStream_t s = m->dev->stream;
    m->failed = 0;
    if (cudaMemcpyAsync(m->ctx_d + 3 * R, aend, (size_t)n * 4, cudaMemcpyHostToDevice, s) !=
        cudaSuccess)
        return -1;
    /* Graphed as the target's steps (the key holds the rows' shape); the stream's order
     * puts the pass after the target's step and its own context rows. */
    cudaGraphExec_t ge = graph_for(m, n, nw);
    if (ge) {
        if (cudaGraphLaunch(ge, s) != cudaSuccess) m->failed = 1;
    } else {
        record_step(m, n, nw);
    }
    if (m->failed || cudaStreamSynchronize(s) != cudaSuccess) return -1;
    if (greedy) memcpy(ids, m->ids_h, (size_t)nw * sizeof(int));
    else memcpy(logits, m->out_h, (size_t)nw * (size_t)m->vocab * sizeof(float));
    return nw;
}

int cu_model_draft_kv(CuModel *m, int slot, int l, int pos, float *k, float *v) {
    CuModel *g = m ? m->draft : NULL;
    if (!g || m->pending || slot < 0 || slot >= g->n_slots || l < 0 || l >= g->n_layers ||
        pos < 0 || pos >= g->max_seq)
        return -1;
    const CuLayer *y = &g->L[l];
    const size_t hd = (size_t)y->hd;
    uint16_t h[2][1024];
    if (y->kvd > 1024 || cudaSetDevice(g->dev->index) != cudaSuccess ||
        cudaStreamSynchronize(g->dev->stream) != cudaSuccess)
        return -1;
    for (int h_ = 0; h_ < y->nk; h_++) {
        /* The draft's fixed table: slot s's position p in block s x max_blocks + p / CU_KV_BS
         * (cu_kernels.h kv_at's layout). */
        const size_t blk = (size_t)slot * (size_t)g->max_blocks + (size_t)pos / CU_KV_BS;
        const size_t e = (blk * (size_t)g->pos_elems + (size_t)y->kv_ofs + h_ * hd) * CU_KV_BS +
                         (size_t)(pos % CU_KV_BS) * hd;
        if (cudaMemcpy(h[0] + h_ * hd, (const uint16_t *)g->kc + e, hd * 2,
                       cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h[1] + h_ * hd, (const uint16_t *)g->vc + e, hd * 2,
                       cudaMemcpyDeviceToHost) != cudaSuccess)
            return -1;
    }
    for (int i = 0; i < y->kvd; i++) {
        k[i] = half_to_float(h[0][i]);
        v[i] = half_to_float(h[1][i]);
    }
    return 0;
}

size_t cu_model_bf16_saturated(const CuModel *m) {
    return m ? m->bf16_sat + (m->draft ? m->draft->bf16_sat : 0) : 0;
}

/* ── Tensor-parallel groups (2026-11-30, ROADMAP 5.6) ─────────────────── */

struct CuTp {
    int       n;
    CuNcclGroup *nccl;             /* NULL: the all-reduce through mapped host memory */
    CuModel  *rank[CU_TP_MAX];
    CuDev    *dev[CU_TP_MAX];
    void     *hbuf_h, *flags_h;    /* host-mapped, portable: every rank's device maps them */
    size_t    flags_bytes;
    cudaEvent_t done[CU_TP_MAX];   /* rank r's own step end; rank 0's stream waits on r > 0's */
    int       drop;                /* tests: the rank whose next step queues nothing, -1 none */
    int       slow;                /* tests: the rank whose next step starts late, -1 none */
    long long slow_ns;             /* tests: how late */
    /* Under NCCL: mono_ns() a rank was first seen past the step in flight
     * (0: not yet), for tp_nccl_overdue. */
    atomic_llong left_ns;
    int       armed;               /* the step's host function is queued (arm_wait) */
};

/* After a failed step: every rank's stream drained (a wait past its
 * budget returns), then every rank's sync counter and error flag and the
 * shared flags back to zero, so the next step starts the ranks in step.
 * Without it one rank that fell behind (a queue failure, a device fault)
 * failed every later step of the group. The mapped partials need no
 * reset: a slot is written before it is read. */
static void tp_reset(CuTp *g) {
    for (int r = 0; r < g->n; r++) {
        CuModel *m = g->rank[r];
        cudaSetDevice(m->dev->index);
        cudaStreamSynchronize(m->dev->stream);
        (void)cudaMemset(m->tp_counter, 0, 16);
        (void)cudaMemset(m->tp_err, 0, 16);
        cudaDeviceSynchronize();
        *m->tp_err_h = 0;
    }
    memset(g->flags_h, 0, g->flags_bytes);
    (void)cudaGetLastError();
}

void cu_tp_free(CuTp *g) {
    if (!g) return;
    for (int r = g->n - 1; r >= 0; r--) {
        if (g->rank[r]) {
            cudaSetDevice(g->dev[r]->index);
            cudaStreamSynchronize(g->dev[r]->stream);
        }
        cu_model_free(g->rank[r]);
        if (g->done[r]) cudaEventDestroy(g->done[r]);
    }
    cudaFreeHost(g->hbuf_h);
    cudaFreeHost(g->flags_h);
    cu_nccl_group_free(g->nccl);
    free(g);
}

const char *cu_tp_supported(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                            int n) {
    const char *why = cu_model_supported(cfg, w, mc);
    if (why) return why;
    if (n > 1 && mc && mc->has_linear_attn)
        return "tensor parallel does not split Gated DeltaNet layers yet";
    if (n > 1 && mc && mc->sconv_layers)
        return "tensor parallel does not split LFM2's short convolutions yet";
#if defined(DAVROS_HIP)
    /* Not run on an AMD GPU yet. The spin needs the group's mapped flags
     * coherent while a kernel runs: enabling it means passing
     * hipHostMallocCoherent for hbuf and flags, which ROCm otherwise
     * leaves to HIP_HOST_COHERENT. */
    if (n > 1) return "tensor parallel is not tested on HIP yet";
#endif
    if (n < 2 || n > CU_TP_MAX) return "a tensor-parallel group is 2 to " CU_TP_MAX_STR " GPUs";
    /* Serialized launches (and compute-sanitizer, which serializes too)
     * leave every all-reduce wait spinning until its budget. */
    const char *blocking = getenv("CUDA_LAUNCH_BLOCKING");
    if (blocking && *blocking && strcmp(blocking, "0") != 0)
        return "tensor parallel needs concurrent kernels, which CUDA_LAUNCH_BLOCKING=1 turns off";
    /* Uneven shares work (tp_shape), each rank at least one KV head. */
    if (cfg->n_kv_heads < n) return "the model has fewer KV heads than the group has GPUs";
    if (cfg->hidden_dim / 32 < n) return "the model's FFN is too narrow for the group";
    /* tp_shape splits one head width and KV head count: Gemma 4's per-layer shapes, V from K,
     * V norm, soft-cap and output scales are one device's (model_create). */
    if ((mc && mc->attn_head_dim_swa > 0) || cfg->kv_heads_global > 0 || cfg->v_norm ||
        cfg->final_softcap > 0.0f || w->g4)
        return "tensor parallel does not take Gemma 4's layers yet";
    /* post_norm sums a block's output on one device. */
    if (cfg->residual_scale > 0.0f) return "tensor parallel does not take Granite's residual scale";
    for (int l = 0; l < cfg->n_layers; l++) {
        const int t[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l],
                           w->w1_type[l], w->w2_type[l], w->w3_type[l] };
        for (int i = 0; i < 7; i++)
            if (tp_block(t[i] == WEIGHT_TYPE_Q4K_X8 ? WEIGHT_TYPE_Q4K
                         : t[i] == WEIGHT_TYPE_Q8_0_R16 ? WEIGHT_TYPE_Q8_0 : t[i]) == 0)
                return t[i] == WEIGHT_TYPE_TRELLIS
                           ? "trellis weights do not split over GPUs yet"
                           : "a projection weight type that does not split over GPUs";
    }
    return NULL;
}

CuTp *cu_tp_create(CuDev *const *d, int n, const Config *cfg, const TransformerWeights *w,
                   const MoEConfig *mc, int l0, int l1, int n_slots, int max_seq, int max_rows,
                   char *err, size_t err_cap) {
    const char *why = cfg && w ? cu_tp_supported(cfg, w, mc, n) : "no model";
    if (why) {
        if (err && err_cap) snprintf(err, err_cap, "%s", why);
        return NULL;
    }
    CuTp *g = (CuTp *)calloc(1, sizeof(*g));
    if (!g) return NULL;
    g->n = n;
    /* Step 1: the buffers every rank maps, zeroed (no sync point yet). */
    const size_t hb = (size_t)2 * (size_t)n * (size_t)max_rows * (size_t)cfg->dim * sizeof(float);
    const size_t fb = (size_t)n * 32 * sizeof(unsigned);
    cudaSetDevice(d[0]->index);
    if (cudaHostAlloc(&g->hbuf_h, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc(&g->flags_h, fb, cudaHostAllocMapped | cudaHostAllocPortable) !=
            cudaSuccess) {
        if (err && err_cap)
            snprintf(err, err_cap, "could not map %.1f MB of host memory for the all-reduce",
                     (double)(hb + fb) / 1e6);
        cu_tp_free(g);
        return NULL;
    }
    memset(g->hbuf_h, 0, hb);
    memset(g->flags_h, 0, fb);
    g->flags_bytes = fb;
    g->drop = -1;
    g->slow = -1;
    /* NCCL where it loads (cuda/cu_nccl.h): the mapped buffers stay for
     * the fallback and the tests. */
    int idx[CU_TP_MAX], distinct = 1;
    for (int r = 0; r < n; r++) {
        idx[r] = d[r]->index;
        for (int q = 0; q < r; q++) distinct &= idx[q] != idx[r];
    }
    /* NCCL takes one rank a device: ranks sharing one (the tests) keep
     * the mapped-host all-reduce. */
    const char *nwhy = distinct ? NULL : "two ranks on one device";
    if (distinct) g->nccl = cu_nccl_group_create(idx, n, &nwhy);
    if (g->nccl)
        fprintf(stderr, CU_TAG " tensor parallel over %d GPUs: the all-reduce through NCCL %d\n",
                n, cu_nccl_version(g->nccl));
    else
        fprintf(stderr, CU_TAG " tensor parallel over %d GPUs: the all-reduce through mapped "
                "host memory (NCCL: %s)\n", n, nwhy ? nwhy : "off, DAVROS_NCCL=0");
    /* Step 2: each rank on its device, with its device's view of them. */
    for (int r = 0; r < n; r++) {
        g->dev[r] = d[r];
        cudaSetDevice(d[r]->index);
        TpRank tr = { r, n, NULL, NULL };
        if (cu_tp_kernels_load() != 0 ||
            cudaHostGetDevicePointer((void **)&tr.hbuf, g->hbuf_h, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void **)&tr.flags, g->flags_h, 0) != cudaSuccess ||
            cudaEventCreateWithFlags(&g->done[r], cudaEventDisableTiming) != cudaSuccess) {
            if (err && err_cap)
                snprintf(err, err_cap, "%s cannot map the all-reduce buffers", d[r]->name);
            cu_tp_free(g);
            return NULL;
        }
        g->rank[r] = model_create(d[r], cfg, w, mc, l0, l1, n_slots, max_seq, max_rows, NULL,
                                  &tr, NULL, NULL, err, err_cap);
        if (!g->rank[r]) {
            cu_tp_free(g);
            return NULL;
        }
        g->rank[r]->tp_nccl = g->nccl;
    }
    /* Every rank's head slice writes rank 0's logits. */
    for (int r = 1; r < n; r++) g->rank[r]->out_all = g->rank[0]->out_h;
    /* A first all-reduce of every rank together (an NCCL group), so the
     * steps' calls, one rank after another, never start a connection. */
    if (g->nccl) {
        float *buf[CU_TP_MAX];
        void *st[CU_TP_MAX];
        for (int r = 0; r < n; r++) {
            buf[r] = g->rank[r]->tp_part;
            st[r] = (void *)g->rank[r]->dev->stream;
        }
        int ok = cu_nccl_allreduce_all(g->nccl, buf, 16, st) == 0;
        for (int r = 0; r < n; r++) {
            cudaSetDevice(d[r]->index);
            ok &= cudaStreamSynchronize(d[r]->stream) == cudaSuccess;
        }
        if (!ok) {
            fprintf(stderr, CU_TAG " NCCL's first all-reduce failed; the mapped-host one\n");
            for (int r = 0; r < n; r++) g->rank[r]->tp_nccl = NULL;
            cu_nccl_group_free(g->nccl);
            g->nccl = NULL;
        }
    }
    return g;
}

/* NCCL's collectives have no budget: a rank whose step never queued, or
 * that faulted, leaves the others' NCCL kernels spinning, and end's
 * synchronize would never return (review F2). A healthy step's ranks leave
 * it together, at the last all-reduce, give or take the head's slice and
 * the copy out. So the step is given up once some rank has left it (its
 * done event completed, or failed) and rank 0's end is still not done
 * tp_budget (30 s) later: the mapped path's budget for one sync point,
 * applied to the group's end, which never bounds a long step (review
 * w8-place-3, F15). A rank that hangs inside a kernel holds every rank in
 * the step and trips nothing here; the server's --step-timeout bounds
 * that. Called from the host's wait (step_wait) and from end. */
static int tp_nccl_overdue(CuTp *g) {
    const long long now = mono_ns();
    long long t = atomic_load(&g->left_ns);
    for (int r = 0; t == 0 && r < g->n; r++) {
        cudaSetDevice(g->rank[r]->dev->index);
        if (cudaEventQuery(g->done[r]) != cudaErrorNotReady) t = now;
    }
    if (t == 0) return 0;
    long long none = 0;
    if (!atomic_compare_exchange_strong(&g->left_ns, &none, t)) t = none;
    return now - t > g->rank[0]->tp_budget;
}

/* End's wait for rank 0's end (queued after every rank's) under NCCL: 1
 * when tp_nccl_overdue gave the step up first. */
static int tp_nccl_stalled(CuTp *g) {
    CuDev *d = g->rank[0]->dev;
    /* Armed, the wait sleeps on the step's host function; else on a seq
     * never reached, asking the event after each 1 ms slice. */
    struct CuWait w = { d, d->ev_end[d->cur], g->armed ? d->wait.seq : d->wseq + 1, NULL };
    const int64_t slice = g->armed ? 100000000LL : 1000000LL;
    for (;;) {
        /* 0 done, -1 an error (collect() reports it), 1 not yet. */
        if (step_wait(&w, slice) != 1) return 0;
        if (tp_nccl_overdue(g)) return 1;
    }
}

/* After tp_nccl_stalled: aborts every rank's communicator, so the spinning
 * NCCL kernels quit, and turns the group over to the mapped-host
 * all-reduce for good (its steps recapture graphs without NCCL). The
 * graphs holding the captured all-reduces go first: NCCL's reclaim waits
 * for them. */
static void tp_drop_nccl(CuTp *g) {
    fprintf(stderr, CU_TAG " tensor-parallel step: the group did not finish within %.0f s of "
            "a rank leaving the step under NCCL (a rank failed or never queued); aborting NCCL, "
            "the step fails and the group continues through mapped host memory\n",
            (double)g->rank[0]->tp_budget / 1e9);
    for (int r = 0; r < g->n; r++) {
        CuModel *m = g->rank[r];
        cudaSetDevice(m->dev->index);
        for (int i = 0; i < CU_GRAPH_CACHE; i++) {
            if (m->graph[i].exec) cudaGraphExecDestroy(m->graph[i].exec);
            m->graph[i].exec = NULL;
        }
        m->tp_nccl = NULL;
    }
    if (cu_nccl_abort(g->nccl) != 0)
        fprintf(stderr, CU_TAG " ncclCommAbort failed on a rank\n");
    cu_nccl_group_free(g->nccl);
    g->nccl = NULL;
}

/* Tests (cu_tp_test_slow): holds a rank's stream before its step, as a
 * slow but healthy rank would. A host function blocks its stream only;
 * it spins on the clock (test-only, and portable to the Windows build). */
static void CUDART_CB tp_test_late(void *arg) {
    const long long until = mono_ns() + *(const long long *)arg;
    while (mono_ns() < until) {}
}

/* One rank's launch of a tensor-parallel step whose every rank has a
 * graph (cu_tp_begin): its start event, the test hold, the graph. On the
 * thread run_par gives it, which needs the rank's device current; each
 * call writes only its own rank's state. */
typedef struct {
    CuTp            *g;
    cudaGraphExec_t *gx;
} TpLaunch;

static void tp_launch_rank(void *arg, int r) {
    const TpLaunch *tl = (const TpLaunch *)arg;
    CuTp *g = tl->g;
    CuModel *m = g->rank[r];
    CuDev *d = m->dev;
    cudaSetDevice(d->index);
    d->cur ^= 1;
    d->chained = d->collected;
    d->collected = 0;
    m->failed = cudaEventRecord(d->ev_start[d->cur], d->stream) != cudaSuccess;
    if (r == g->slow && cudaLaunchHostFunc(d->stream, tp_test_late, &g->slow_ns) != cudaSuccess)
        m->failed = 1;
    if (tl->gx && r != g->drop && cudaGraphLaunch(tl->gx[r], d->stream) != cudaSuccess)
        m->failed = 1;
}

/* Each rank's graph launch costs the host about 0.7 ms at 72B (5-139),
 * so launched one after another the first rank starts 2 ms before the
 * last and waits for it in every all-reduce: the host's pool launches
 * them at once (DvHost.run_par), rank by rank where the host has none
 * (or DAVROS_CU_TP_SERIAL=1, tests and A/B). */
static int tp_launch_serial(void) {
    static int serial = -1;
    if (serial < 0) {
        const char *e = getenv("DAVROS_CU_TP_SERIAL");
        serial = e && e[0] == '1';
    }
    return serial;
}

int cu_tp_begin(CuTp *g, const DvStep *st, int *fence_fd) {
    *fence_fd = -1;
    CuModel *m0 = g ? g->rank[0] : NULL;
    if (!m0 || !st || st->n <= 0 || st->n > m0->max_rows || (m0->first ? !st->tokens : !st->x) ||
        m0->pending)
        return -1;
    /* Step 1: every rank's inputs; each embeds or copies the same rows. */
    int nw = 0;
    for (int r = 0; r < g->n; r++) {
        int k = stage_meta(g->rank[r], st);
        if (k < 0) return -1;
        if (r == 0) nw = k;
    }
    /* Step 2: every rank's step on its own stream; the streams run at
     * once, each rank's all-reduce waits spinning until the others reach
     * them. Captured graphs launch one per rank. Without a graph for
     * every rank the ranks' launches interleave layer by layer, so a
     * stream whose launch queue fills (about a thousand launches) cannot
     * hold the host back from queueing the rank its spin waits for. */
    cudaGraphExec_t gx[CU_TP_MAX];
    int all = 1, failed = 0;
    for (int r = 0; r < g->n; r++) {
        CuModel *m = g->rank[r];
        cudaSetDevice(m->dev->index);
        gx[r] = graph_for(m, st->n, m->head ? nw : 0);   /* every head rank its vocab slice */
        all &= gx[r] != NULL;
    }
    TpLaunch tl = { g, all ? gx : NULL };
    const int par = all && !tp_launch_serial() && g_host && g_host->abi >= DV_ABI_RUN_PAR &&
                    g_host->size >= offsetof(DvHost, run_par) + sizeof(g_host->run_par) &&
                    g_host->run_par && g_host->run_par(tp_launch_rank, &tl, g->n) == 0;
    for (int r = g->n - 1; !par && r >= 0; r--) tp_launch_rank(&tl, r);
    cudaSetDevice(m0->dev->index);   /* run_par's caller ran any rank */
    if (!all) {
        for (int r = g->n - 1; r >= 0; r--) {
            if (r == g->drop) continue;
            cudaSetDevice(g->rank[r]->dev->index);
            record_in(g->rank[r], st->n);
        }
        for (int l = 0; l < m0->n_layers; l++)
            for (int r = g->n - 1; r >= 0; r--) {
                if (r == g->drop) continue;
                cudaSetDevice(g->rank[r]->dev->index);
                record_layer(g->rank[r], l, st->n);
            }
        for (int r = g->n - 1; r >= 0; r--) {
            if (r == g->drop) continue;
            cudaSetDevice(g->rank[r]->dev->index);
            record_out(g->rank[r], st->n, g->rank[r]->head ? nw : 0);
        }
    }
    g->drop = -1;
    g->slow = -1;
    /* Rank 0's end, the group's fence, after every rank's end. Rank 0's
     * done event comes before its waits: tp_nccl_overdue sees any rank,
     * rank 0 included, leave the step. */
    for (int r = g->n - 1; r >= 0; r--) {
        CuModel *m = g->rank[r];
        CuDev *d = m->dev;
        cudaSetDevice(d->index);
        if (cudaEventRecord(g->done[r], d->stream) != cudaSuccess) m->failed = 1;
        for (int k = 1; r == 0 && k < g->n; k++)
            if (cudaStreamWaitEvent(d->stream, g->done[k], 0) != cudaSuccess) m->failed = 1;
        if (cudaEventRecord(d->ev_end[d->cur], d->stream) != cudaSuccess) m->failed = 1;
        failed |= m->failed;
    }
    if (failed) {
        fprintf(stderr, CU_TAG " tensor-parallel step of %d rows failed to queue: %s\n", st->n,
                cudaGetErrorString(cudaGetLastError()));
        tp_reset(g);
        return -1;
    }
    for (int r = 0; r < g->n; r++) g->rank[r]->pending = 1;
    m0->pending_n = m0->last ? nw : st->n;
    atomic_store(&g->left_ns, 0);
    g->armed = arm_wait(m0->dev, g->nccl ? g : NULL) == 0;
    return 0;
}

int cu_tp_device_lost(CuTp *g) {
    int lost = 0;
    for (int r = 0; g && r < g->n; r++) lost |= dev_lost(g->dev[r]);
    return lost;
}

float *cu_tp_end(CuTp *g) {
    CuModel *m0 = g ? g->rank[0] : NULL;
    if (!m0 || !m0->pending) return NULL;
    m0->end_failed = 1;   /* until the step is known to have run */
    if (g->nccl && tp_nccl_stalled(g)) {
        for (int r = 0; r < g->n; r++) g->rank[r]->pending = 0;
        tp_drop_nccl(g);
        tp_reset(g);
        return NULL;
    }
    int bad = collect(m0->dev) != 0;
    /* Rank 0's end came after every other rank's: their events are done. */
    for (int r = 0; r < g->n; r++) {
        CuModel *m = g->rank[r];
        m->pending = 0;
        if (r > 0) {
            cudaSetDevice(m->dev->index);
            bad |= cudaEventSynchronize(m->dev->ev_end[m->dev->cur]) != cudaSuccess;
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, m->dev->ev_start[m->dev->cur],
                                     m->dev->ev_end[m->dev->cur]) == cudaSuccess &&
                ms >= 0.0f)
                cu_dev_add_busy(m->dev, (unsigned long long)((double)ms * 1e6));
        }
        if (*m->tp_err_h) {
            fprintf(stderr, CU_TAG " tensor-parallel rank %d of %d: an all-reduce wait ran past "
                    "its budget; "
                    "the group was out of step (the step fails, the next one starts in step)\n",
                    r, g->n);
            bad = 1;
        }
    }
    if (bad) {
        tp_reset(g);
        return NULL;
    }
    m0->end_failed = 0;
    return m0->pending_n > 0 ? m0->out_h : NULL;
}

int cu_tp_step_failed(const CuTp *g) { return !g || cu_model_step_failed(g->rank[0]); }

void cu_tp_test_fault(CuTp *g, int rank, double budget_s) {
    if (!g) return;
    g->drop = rank;
    for (int r = 0; budget_s > 0 && r < g->n; r++)
        g->rank[r]->tp_budget = (long long)(budget_s * 1e9);
}

void cu_tp_test_slow(CuTp *g, int rank, double late_s) {
    if (!g) return;
    g->slow = rank;
    g->slow_ns = (long long)(late_s * 1e9);
}

int cu_tp_test_same_x(CuTp *g, int rows) {
    if (!g || rows < 1 || rows > g->rank[0]->max_rows) return 0;
    const size_t b = (size_t)rows * (size_t)g->rank[0]->dim * sizeof(float);
    float *a = (float *)malloc(b), *o = (float *)malloc(b);
    int same = a && o;
    cudaSetDevice(g->rank[0]->dev->index);
    same = same && cudaMemcpy(a, g->rank[0]->x, b, cudaMemcpyDeviceToHost) == cudaSuccess;
    for (int r = 1; same && r < g->n; r++) {
        cudaSetDevice(g->rank[r]->dev->index);
        same = cudaMemcpy(o, g->rank[r]->x, b, cudaMemcpyDeviceToHost) == cudaSuccess &&
               memcmp(a, o, b) == 0;
    }
    free(a);
    free(o);
    return same;
}

size_t cu_tp_device_bytes(const CuTp *g, int rank) {
    return g && rank >= 0 && rank < g->n ? cu_model_device_bytes(g->rank[rank]) : 0;
}

int cu_tp_ranks(const CuTp *g) { return g ? g->n : 0; }

/* Every rank of a group runs one shape of the model on one kind of device. */
void cu_tp_kernels(const CuTp *g, char *buf, size_t cap) {
    if (g) cu_model_kernels(g->rank[0], buf, cap);
    else if (cap) buf[0] = '\0';
}

int cu_tp_nccl(const CuTp *g) { return g && g->nccl ? cu_nccl_version(g->nccl) : 0; }

int cu_tp_same_kernel_rows(CuTp *g, int rows) {
    if (!g) return rows;
    int lim = cu_model_same_kernel_rows(g->rank[0], rows);
    for (int r = 1; r < g->n; r++) {
        int k = cu_model_same_kernel_rows(g->rank[r], rows);
        if (k < lim) lim = k;
    }
    return g->nccl ? cu_nccl_same_kernel_rows(g->n, rows, lim) : lim;
}

CuModel *cu_tp_rank(CuTp *g, int rank) {
    return g && rank >= 0 && rank < g->n ? g->rank[rank] : NULL;
}

int cu_tp_forward(CuTp *g, const DvStep *s, float *out) {
    int fd = -1;
    if (cu_tp_begin(g, s, &fd) != 0) return -1;
    CuModel *m0 = g->rank[0];
    int rows = m0->pending_n;
    const float *o = cu_tp_end(g);
    if (!o && rows > 0) return -1;
    if (o && out) memcpy(out, o, (size_t)rows * (m0->last ? m0->vocab : m0->dim) * sizeof(float));
    return 0;
}

int cu_model_forward(CuModel *m, const DvStep *s, float *out) {
    int fd = -1;
    if (cu_model_begin(m, s, &fd) != 0) return -1;
    int rows = m->pending_n;
    const float *o = cu_model_end(m);
    if (!o && rows > 0) return -1;
    if (o && out) memcpy(out, o, (size_t)rows * (m->last ? m->vocab : m->dim) * sizeof(float));
    return 0;
}

/* ── KV by position (DvBackendOps kv_read / kv_write, ABI DV_ABI_KV_IO) ──
 * The device keeps K and V alike as [slot][layer][kv_head][pos][hd] (F16,
 * or int8 codes with an F16 scale per 32 elements at offset / 32,
 * cu_kernels.cu kv_store_kernel), each layer with its own heads and width
 * (CuLayer.kv_ofs; Gemma 4); the canonical layout (backend.h DvKvIo)
 * is per position, per layer, K then V, [kv_head][hd], the layer's own. One copy per
 * (layer, head, K or V) moves the positions' span to or from a host
 * buffer, reordered here. A tensor-parallel rank holds some heads only:
 * shortcut: no kv_io there (-1); gather the ranks when 5-114 moves a
 * tensor-parallel slot. */

int cu_model_qsa_sel(const CuModel *m, int rows, int *sel, int *nsel, int *stride) {
    if (!m || m->qsa_layers == 0 || rows < 1 || rows > m->max_rows) return -1;
    *stride = m->qsa_stride;
    if (cudaStreamSynchronize(m->dev->stream) != cudaSuccess ||
        cudaMemcpy(nsel, m->qsa_nsel, (size_t)rows * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(sel, m->qsa_sel, (size_t)rows * m->qsa_stride * 4, cudaMemcpyDeviceToHost) !=
            cudaSuccess)
        return -1;
    return 0;
}

int cu_model_kv_info(const CuModel *m, int *q8, size_t *bytes_per_pos) {
    /* Qwen3.5's and LFM2's state is not a per-position quantity: no checkpoint of it. MLA's
     * one row (K = V) has no export form yet. A paged model's slots name no KV. */
    if (!m || m->tp_n > 1 || m->q35 || m->n_sc || m->mla || m->paged) return -1;
    const size_t row = (size_t)m->pos_elems;   /* every layer's heads x width */
    *q8 = m->kv_q8;
    *bytes_per_pos = 2u * (m->kv_q8 ? row / 32u * 34u : row * 2u);
    return 0;
}

int cu_model_kv_shape(const CuModel *m, int *l0, int *l1, int *n_kv_heads, int *head_dim) {
    if (!m) return -1;
    *l0 = m->l0;
    *l1 = m->l0 + m->n_layers;
    *n_kv_heads = m->nk;
    *head_dim = m->hd;
    return 0;
}

/* Moves positions [p0, p0 + n) of one (slot, layer, head) of K or V between the device and
 * span (n x hd codes, then n x hd / 32 scales for Q8), into span (out) or from it, a copy per
 * block of the slot's fixed table it touches. Returns 0 or -1. */
static int kv_span_io(CuModel *m, int is_k, int slot, int l, int h, int p0, int n,
                      unsigned char *span, int out) {
    const CuLayer *y = &m->L[l];
    const size_t es = m->kv_q8 ? 1 : 2, hd = (size_t)y->hd;
    const size_t codes = (size_t)n * hd * es;
    const enum cudaMemcpyKind dir = out ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    for (int a = p0; a < p0 + n;) {
        const int blk = slot * m->max_blocks + a / CU_KV_BS, q = a % CU_KV_BS;
        const int k = p0 + n - a < CU_KV_BS - q ? p0 + n - a : CU_KV_BS - q;
        const size_t e0 = ((size_t)blk * (size_t)m->pos_elems + (size_t)y->kv_ofs +
                           (size_t)h * hd) * CU_KV_BS + (size_t)q * hd;
        const size_t at = (size_t)(a - p0) * hd, len = (size_t)k * hd;
        unsigned char *dc = (unsigned char *)(is_k ? m->kc : m->vc) + e0 * es;
        unsigned char *hc = span + at * es;
        if (cudaMemcpy(out ? (void *)hc : (void *)dc, out ? (void *)dc : (void *)hc, len * es,
                       dir) != cudaSuccess)
            return -1;
        if (m->kv_q8) {
            unsigned char *ds = (unsigned char *)(is_k ? m->kv_sc.k : m->kv_sc.v) + e0 / 32u * 2u;
            unsigned char *hs = span + codes + at / 32u * 2u;
            if (cudaMemcpy(out ? (void *)hs : (void *)ds, out ? (void *)ds : (void *)hs,
                           len / 32u * 2u, dir) != cudaSuccess)
                return -1;
        }
        a += k;
    }
    return 0;
}

/* Reorders one region's span to the canonical buffer (out) or from it
 * (in): row r (position p0 + r) of head h, layer l, K or V. */
static void kv_span_canon(const CuModel *m, int is_k, int l, int h, int n, unsigned char *span,
                          unsigned char *out, const unsigned char *in, size_t bpp) {
    const CuLayer *y = &m->L[l];
    const size_t hd = (size_t)y->hd;
    const size_t row = m->kv_q8 ? hd / 32u * 34u : hd * 2u, half = (size_t)y->nk * row;
    const size_t codes = (size_t)n * hd * (m->kv_q8 ? 1 : 2);
    /* The layer's K starts after every earlier layer's K and V (kv_ofs elements each). */
    const size_t lay = 2u * (m->kv_q8 ? (size_t)y->kv_ofs / 32u * 34u : (size_t)y->kv_ofs * 2u);
    for (int r = 0; r < n; r++) {
        const size_t c = (size_t)r * bpp + lay + (is_k ? 0 : half) + (size_t)h * row;
        if (!m->kv_q8) {
            if (out) memcpy(out + c, span + (size_t)r * hd * 2u, hd * 2u);
            else memcpy(span + (size_t)r * hd * 2u, in + c, hd * 2u);
            continue;
        }
        for (size_t b = 0; b < hd / 32u; b++) {
            unsigned char *sc = span + codes + ((size_t)r * hd / 32u + b) * 2u;
            unsigned char *q = span + (size_t)r * hd + b * 32u;
            if (out) {
                memcpy(out + c + b * 34u, sc, 2);
                memcpy(out + c + b * 34u + 2u, q, 32);
            } else {
                memcpy(sc, in + c + b * 34u, 2);
                memcpy(q, in + c + b * 34u + 2u, 32);
            }
        }
    }
}

/* Both directions: the device's KV into out, or in into the device. */
static int kv_io(CuModel *m, int slot, int p0, int p1, unsigned char *out,
                 const unsigned char *in) {
    int q8;
    size_t bpp;
    if (cu_model_kv_info(m, &q8, &bpp) != 0 || slot < 0 || slot >= m->n_slots || p0 < 0 ||
        p1 <= p0 || p1 > m->max_seq || (!out && !in))
        return -1;
    const int n = p1 - p0;
    const size_t hd = (size_t)m->hd;
    unsigned char *span = (unsigned char *)malloc((size_t)n * hd * (q8 ? 1 : 2) +
                                                  (q8 ? (size_t)n * hd / 32u * 2u : 0));
    if (!span) return -1;
    int rc = cudaSetDevice(m->dev->index) == cudaSuccess ? 0 : -1;
    for (int l = 0; l < m->n_layers && rc == 0; l++)
        for (int h = 0; m->L[l].kvd > 0 && h < m->L[l].nk && rc == 0; h++)   /* kvd 0: no KV */
            for (int is_k = 1; is_k >= 0 && rc == 0; is_k--) {
                if (out) {
                    rc = kv_span_io(m, is_k, slot, l, h, p0, n, span, 1);
                    if (rc == 0) kv_span_canon(m, is_k, l, h, n, span, out, NULL, bpp);
                } else {
                    kv_span_canon(m, is_k, l, h, n, span, NULL, in, bpp);
                    rc = kv_span_io(m, is_k, slot, l, h, p0, n, span, 0);
                }
            }
    free(span);
    return rc;
}

int cu_model_kv_read(CuModel *m, int slot, int p0, int p1, void *dst) {
    if (!m || m->q35 || m->n_sc) return -1;
    return kv_io(m, slot, p0, p1, (unsigned char *)dst, NULL);
}

int cu_model_kv_write(CuModel *m, int slot, int p0, int p1, const void *src) {
    if (!m || m->q35 || m->n_sc) return -1;
    return kv_io(m, slot, p0, p1, NULL, (const unsigned char *)src);
}

/* ── Draft rows' undo for a recurrent state (row 5-260; the Vulkan module's, row 5-215) ──── */

int cu_model_seq_arm(CuModel *m, int slot, int p0, int n) {
    if (!m || !m->rb_p0 || slot < 0 || slot >= m->n_slots || n < 0 || n >= CU_RB_ROWS)
        return -1;
    m->rb_p0[slot] = p0;
    m->rb_n[slot] = n;
    m->rb_snapped[slot] = 0;
    /* Qwen4's token ring before the step: stage_ngram overwrites it at each row's position. */
    if (n > 0 && m->rb_tok)
        memcpy(m->rb_tok + (size_t)slot * (Q4_TOKS + CU_RB_ROWS),
               m->q4_tok + (size_t)slot * Q4_TOKS, Q4_TOKS * sizeof(int));
    return 0;
}

/* Rows [0, rows) of slot's armed step again, from its snapshot: the state and conv history put
 * back, then each linear layer's recorded qkv, beta and alpha rows through cu_q35_conv and
 * cu_q35_delta (the step's kernels, the same order: the same bits), writing rs and cs; the
 * outputs land in scratch nobody reads. Qwen4's conv ring goes back to its copy with the
 * replayed rows' conv inputs written at their positions, and its token ring likewise (host).
 * On the stream, then a wait. 0, or -1. */
static int rb_replay(CuModel *m, int slot, int rows) {
    CuDev *d = m->dev;
    cudaStream_t s = d->stream;
    void *st = (void *)s;
    const size_t rsf = (size_t)m->n_lin * (size_t)m->nv * (size_t)m->ss * (size_t)m->ss;
    const size_t csf = (size_t)m->n_lin * (size_t)(m->ck - 1) * (size_t)m->conv;
    const size_t cap = (size_t)m->rb_cap, cw = (size_t)m->conv, nv = (size_t)m->nv;
    const int k0 = m->rb_k0[slot];
    /* The replay's rows: positions, slots, step order, then Qwen4's ring rows (in the list's
     * replay area, copied in with the rest). */
    int *h = m->rb_list_h + rb_step_ints(m->n_slots, m->rb_cap);
    int *dl = m->rb_list_d + rb_step_ints(m->n_slots, m->rb_cap);
    const int *pos = dl, *slt = dl + CU_RB_ROWS, *ord = dl + 2 * CU_RB_ROWS;
    for (int r = 0; r < rows; r++) {
        h[r] = m->rb_pos[slot] + r;
        h[CU_RB_ROWS + r] = slot;
        h[2 * CU_RB_ROWS + r] = r;
    }
    /* The ring rows the replayed rows wrote: the last kr of them at most, whose ring rows
     * differ (the scatter runs them at once). */
    const size_t kr = m->rb_ple ? ple_ring_rows(m) : 1;
    const int r0 = (size_t)rows > kr ? rows - (int)kr : 0;
    h[3 * CU_RB_ROWS] = rows - r0;
    for (int r = r0; r < rows; r++) {
        const size_t p = (size_t)(m->rb_pos[slot] + r);
        h[3 * CU_RB_ROWS + 1 + r - r0] = (int)((size_t)slot * kr + p % kr);
    }
    cudaSetDevice(d->index);
    m->failed = 0;
    if (cudaMemcpyAsync(dl, h, (4 * CU_RB_ROWS + 1) * 4, cudaMemcpyHostToDevice, s) !=
            cudaSuccess ||
        cudaMemcpyAsync(m->rs + (size_t)slot * rsf, m->rb_snap + (size_t)slot * (rsf + csf),
                        rsf * 4, cudaMemcpyDeviceToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(m->cs + (size_t)slot * csf, m->rb_snap + (size_t)slot * (rsf + csf) + rsf,
                        csf * 4, cudaMemcpyDeviceToDevice, s) != cudaSuccess)
        m->failed = 1;
    if (m->rb_ple) {
        const size_t W = (size_t)m->wide, hf = kr * W;
        if (cudaMemcpyAsync(m->ple_hist + (size_t)slot * hf, m->rb_ple + (size_t)slot * hf, hf * 4,
                            cudaMemcpyDeviceToDevice, s) != cudaSuccess)
            m->failed = 1;
        /* The replayed rows' conv inputs (records k0 + r0 ..) at their ring rows. */
        CHK(cu_list_rows(st, m->rb_ple + (size_t)m->n_slots * hf + (size_t)(k0 + r0) * W,
                         m->ple_hist, dl + 3 * CU_RB_ROWS, CU_RB_ROWS, (int)W, 0, 0, 1));
        int *tok = m->q4_tok + (size_t)slot * Q4_TOKS;
        const int *rec = m->rb_tok + (size_t)slot * (Q4_TOKS + CU_RB_ROWS);
        memcpy(tok, rec, Q4_TOKS * sizeof(int));
        for (int r = 0; r < rows; r++) {
            const int t = rec[Q4_TOKS + r], p = m->rb_pos[slot] + r;
            if (t >= 0 && t < m->vocab) tok[p % Q4_TOKS] = t;   /* as stage_ngram */
        }
    }
    for (int l = 0; l < m->n_layers; l++) {
        const CuLayer *y = &m->L[l];
        if (!y->lin) continue;
        const size_t li = (size_t)y->li;
        CHK(cu_q35_conv(st, m->rb_qkv + (li * cap + (size_t)k0) * cw, m->sconv, m->cs, y->lconv,
                        pos, slt, ord, rows, m->conv, m->ck, y->li, m->n_lin, 0));
        CHK(cu_q35_delta(st, m->sconv, m->sz, m->rb_beta + (li * cap + (size_t)k0) * nv,
                         m->rb_alpha + (li * cap + (size_t)k0) * nv, m->rs, m->score, y->lssm_a,
                         y->ldtb, y->lnorm, pos, slt, ord, rows, m->nkh, m->nv, y->li, m->n_lin,
                         m->q35 == 2, m->q4 != NULL, m->cfg->rms_norm_eps, m->n_slots));
    }
    const int failed = m->failed || cudaStreamSynchronize(s) != cudaSuccess;
    m->failed = 0;
    return failed ? -1 : 0;
}

int cu_model_seq_settle(CuModel *m, int slot, int keep) {
    if (!m || !m->rb_p0 || slot < 0 || slot >= m->n_slots) return -1;
    const int n = m->rb_n[slot];
    m->rb_n[slot] = 0;
    if (n <= 0 || keep >= n) return 0;   /* nothing armed, or every draft kept */
    /* A step that took no snapshot of the slot (plan_rb found its drafts elsewhere) has
     * nothing to replay from. */
    if (!m->rb_snapped[slot]) return -1;
    m->rb_snapped[slot] = 0;
    if (keep < 0) keep = 0;
    /* The slot's rows before its drafts (its decode row) and the kept drafts. */
    return rb_replay(m, slot, m->rb_p0[slot] - m->rb_pos[slot] + keep);
}
