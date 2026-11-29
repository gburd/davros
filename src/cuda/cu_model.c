/*
 * cuda/cu_model.c: see cuda/cu_model.h.
 */
#include "cuda/cu_model.h"

#include "backend/q4k_x8.h"
#include "backend/to_q8_0.h"
#include "core/gguf_reader.h"
#include "cuda/cu_compat.h"
#include "cuda/cu_kernels.h"
#include "quant/rht.h"
#include "quant/trellis.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <unistd.h>

/* cuBLAS takes projections of at least this many rows by default: from 8
 * rows its tensor-core GEMM over F16 weights beats the GEMV, which reads
 * the activations once per weight row (brief and L4 sweep, 2026-11-21). */
#define CU_GEMM_ROWS 8
/* Steps of at most this many rows replay a CUDA graph per shape (decode
 * steps recur; larger mixed and prefill steps vary and launch directly). */
#define CU_GRAPH_MAX_ROWS 64
#define CU_GRAPH_CACHE 48
/* Split-K attention for GEMV-sized steps (up to CU_GEMV_MAX_ROWS rows):
 * every row's positions in chunks of a fixed length per model (at least
 * CU_ATTN_MIN_CHUNK, at most CU_ATTN_MAX_SPLIT chunks for max_seq), one
 * block each, so a row's result does not depend on the step's other rows
 * (batch invariance, test_cu_model part 9). Larger steps have rows enough
 * for the device and run unsplit. */
#define CU_ATTN_MAX_SPLIT 32
#define CU_ATTN_MIN_CHUNK 128
/* Runs of at least this many rows of one slot at consecutive positions (a
 * prompt chunk) take cu_attention_rows; DAVROS_CU_ATTN_ROWS overrides (0:
 * never). The Vulkan module's ATTN_ROWS_MIN. */
#define CU_ATTN_ROWS_MIN 4
/* The cuBLAS workspace: set explicitly, so a graph capture never makes
 * cuBLAS allocate. */
#define CU_BLAS_WS (32u << 20)

static const DvHost *g_host;

void cu_set_host(const DvHost *host) { g_host = host; }

const DvHost *cu_host(void) { return g_host; }

/* ── Device ───────────────────────────────────────────────────────────── */

struct CuDev {
    int              index;
    char             name[256];
    size_t           mem;
    int              sms;
    unsigned         attn_rows;      /* head widths cu_attention_rows fits (cu_attn_rows_setup) */
    int              q8_mma;         /* runs the int8 tensor-core GEMV (cu_gemv_q8_mma_usable) */
    cudaStream_t     stream;
    cublasHandle_t   blas;
    void            *blas_ws;
    /* Two (start, end) event pairs, alternating by step: the gap from one
     * step's end to the next one's start reads the previous pair. */
    cudaEvent_t      ev_start[2], ev_end[2];
    int              cur;            /* the pair of the step in flight */
    int              have_prev;      /* the other pair holds the previous step */
    int              chained;        /* the step in flight began right after a collect */
    int              collected;      /* a collect since the last begin */
    atomic_ullong    busy_ns, steps;
    /* The waiter: waits for each armed step's end event, then makes its
     * eventfd readable (CUDA has no pollable completion). One step in
     * flight per device: one slot. */
    pthread_t        waiter;
    pthread_mutex_t  wmu;
    pthread_cond_t   wcv;
    int              wfd;            /* the armed step's eventfd (the waiter's copy), -1: none */
    cudaEvent_t      wev;            /* the event it waits for */
    int              wstop, wfailed;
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

static void *waiter_main(void *arg) {
    CuDev *d = (CuDev *)arg;
    cudaSetDevice(d->index);
    pthread_mutex_lock(&d->wmu);
    for (;;) {
        while (d->wfd < 0 && !d->wstop) pthread_cond_wait(&d->wcv, &d->wmu);
        if (d->wfd < 0) break;
        int fd = d->wfd;
        cudaEvent_t ev = d->wev;
        pthread_mutex_unlock(&d->wmu);
        /* No timeout of its own: the engine's step watchdog owns hangs. A
         * failed wait still makes the fd readable; the collect reports it. */
        cudaError_t r = cudaEventSynchronize(ev);
        pthread_mutex_lock(&d->wmu);
        d->wfailed = r != cudaSuccess;
        pthread_mutex_unlock(&d->wmu);
        uint64_t one = 1;
        ssize_t w;
        do w = write(fd, &one, sizeof(one));
        while (w < 0 && errno == EINTR);
        close(fd);
        pthread_mutex_lock(&d->wmu);
        d->wfd = -1;
        pthread_cond_broadcast(&d->wcv);
    }
    pthread_mutex_unlock(&d->wmu);
    return NULL;
}

/* Starts the waiter with process signals blocked (they go to davros' own
 * threads; faults stay on the faulting thread), as the Vulkan module's. */
static int waiter_start(CuDev *d) {
    d->wfd = -1;
    pthread_mutex_init(&d->wmu, NULL);
    pthread_cond_init(&d->wcv, NULL);
    sigset_t mask, old;
    sigfillset(&mask);
    static const int keep[] = { SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT };
    for (size_t i = 0; i < sizeof(keep) / sizeof(keep[0]); i++) sigdelset(&mask, keep[i]);
    pthread_sigmask(SIG_SETMASK, &mask, &old);
    int rc = pthread_create(&d->waiter, NULL, waiter_main, d);
    pthread_sigmask(SIG_SETMASK, &old, NULL);
    if (rc != 0) {
        pthread_mutex_destroy(&d->wmu);
        pthread_cond_destroy(&d->wcv);
        return -1;
    }
    return 0;
}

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
    /* DAVROS_CU_SMEM_LIMIT=bytes (tests) lowers the limit, as on a GPU
     * with less shared memory per block, to exercise the fallback. */
    int optin = (int)p.sharedMemPerBlockOptin;
    const char *lim = getenv("DAVROS_CU_SMEM_LIMIT");
    if (lim && *lim && atoi(lim) < optin) optin = atoi(lim);
    d->attn_rows = cu_attn_rows_setup(optin);
    d->q8_mma = cu_gemv_q8_mma_usable();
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
#if defined(DAVROS_HIP)
    /* rocBLAS before 5.0 (ROCm 6) defaults to atomics, which make its GEMMs depend on
     * scheduling and break batch invariance; cuBLAS and rocBLAS 5+ do not use them. */
    ok = ok && hipblasSetAtomicsMode(d->blas, HIPBLAS_ATOMICS_NOT_ALLOWED) == HIPBLAS_STATUS_SUCCESS;
#endif
    ok = ok && waiter_start(d) == 0;
    if (!ok) {
        set_err(err, err_cap, "%s", "could not set up the " CU_API " stream, events or cuBLAS");
        if (d->blas) cublasDestroy(d->blas);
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
    pthread_mutex_lock(&d->wmu);
    d->wstop = 1;
    pthread_cond_broadcast(&d->wcv);
    pthread_mutex_unlock(&d->wmu);
    pthread_join(d->waiter, NULL);
    pthread_mutex_destroy(&d->wmu);
    pthread_cond_destroy(&d->wcv);
    cudaSetDevice(d->index);
    cudaStreamSynchronize(d->stream);
    cublasDestroy(d->blas);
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

/* Arms the waiter for the step whose end is ev: an eventfd the caller owns
 * (*fd_out) and the waiter's dup of it. Returns 0, or -1 (nothing armed). */
static int waiter_arm(CuDev *d, cudaEvent_t ev, int *fd_out) {
    int fd = eventfd(0, EFD_CLOEXEC);
    if (fd < 0) return -1;
    int mine = dup(fd);
    if (mine < 0) {
        close(fd);
        return -1;
    }
    pthread_mutex_lock(&d->wmu);
    while (d->wfd >= 0) pthread_cond_wait(&d->wcv, &d->wmu);   /* the previous step's write */
    d->wfd = mine;
    d->wev = ev;
    pthread_cond_broadcast(&d->wcv);
    pthread_mutex_unlock(&d->wmu);
    *fd_out = fd;
    return 0;
}

/* After the step's fd signalled: whether it failed, and its device time
 * (and the gap since the previous step) into the counters. */
static int collect(CuDev *d) {
    pthread_mutex_lock(&d->wmu);
    while (d->wfd >= 0) pthread_cond_wait(&d->wcv, &d->wmu);
    int failed = d->wfailed;
    d->wfailed = 0;
    pthread_mutex_unlock(&d->wmu);
    d->collected = 1;
    if (failed || cudaEventSynchronize(d->ev_end[d->cur]) != cudaSuccess) return -1;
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
 * trellis weights (wt CU_WT_TR). */
typedef struct {
    void *q, *h;
    int   wt, n, d;
    CuTr *tr;
} CuW;

typedef struct {
    CuW    wq, wk, wv, wo, w1, w2, w3;
    float *rms_att, *rms_ffn, *bq, *bk, *bv, *qn, *kn;
} CuLayer;

typedef struct {
    uint64_t        key;
    cudaGraphExec_t exec;
    unsigned long   used;
} CuGraph;

struct CuModel {
    CuDev *dev;
    const Config *cfg;
    const TransformerWeights *w;
    int n_slots, max_seq, max_rows;
    int dim, hidden, nq, nk, hd, kv_dim, qd, vocab;
    int l0, n_layers, first, last;
    CuLayer *L;
    CuW cls;
    float *rms_final, *freq;
    void *kc, *vc;
    /* Scratch, [max_rows] rows each. */
    float *x, *xb, *q, *k, *v, *att, *hb, *hb2, *logits, *attn_part;
    void *xh;                 /* F16 activations for cuBLAS [max_rows][widest input] */
    const float *xh_of;       /* the buffer xh holds, converted in this step; NULL: none */
    void *xq;                 /* 8-bit activations (cu_quant_q8) [max_rows][widest], then scales */
    const float *xq_of;       /* the buffer xq holds; NULL: none */
    int q8_act;               /* Q8_0 GEMVs read 8-bit activations (default; tests turn it off) */
    void *wtmp;               /* F16 dequant scratch for a weight without a copy (NULL: none) */
    size_t wtmp_bytes;
    int attn_split, attn_chunk;   /* split attention's chunks per row and their length */
    int attn_rows_min;            /* shortest run for cu_attention_rows (0: never) */
    int n_blocks, n_rest;         /* this step: run blocks, rows left to cu_attention (meta) */
    /* Device meta: x rows (first part: embeddings), pos, slot, the wanted
     * rows' indexes; its pinned host twin is copied in at a step's start. */
    char *meta_d, *meta_h;
    size_t meta_bytes;
    float *out_h;             /* pinned: the step's logits (last part) or hidden rows */
    int gemm_rows, graphs_on;
    CuGraph graph[CU_GRAPH_CACHE];
    unsigned long graph_tick;
    unsigned long long graph_replays, graph_captures;
    unsigned long long run_blocks;   /* run blocks sent to cu_attention_rows since create */
    int pending, pending_n;   /* a step in flight; its output rows */
    int failed;               /* a launch failed while queueing the step */
    size_t device_bytes;      /* everything below included */
    size_t weight_bytes;      /* the weights as stored */
    size_t copies_bytes;      /* their F16 copies for cuBLAS (make_f16_copies) */
    size_t copies_want;       /* the copies of every quantized weight */
    /* Trellis projections: their rotated input [max_rows][tr_wide] (one
     * buffer: the stream orders each rotation after the matmuls that read
     * the one before), which buffer and rotation it holds in this step
     * (xr_of NULL: none), and the next rotation id. */
    float *xr;
    const float *xr_of;
    int xr_rot;
    int tr_wide, tr_rot_next;
};

static int head_width(const Config *cfg, const MoEConfig *mc) {
    return mc && mc->has_qk_norm && mc->attn_head_dim > 0 ? mc->attn_head_dim : cfg->dim / cfg->n_heads;
}

static const float *qk_norm_w(const TransformerWeights *w, const MoEConfig *mc, int l, int k) {
    float **wide = k ? w->qwen3moe_attn_k_norm : w->qwen3moe_attn_q_norm;
    float **std = k ? w->q35_attn_k_norm : w->q35_attn_q_norm;
    if (mc && mc->has_qk_norm && wide) return wide[l];
    return std ? std[l] : NULL;
}

/* The trellis weight type: not a cu_gemv type, run by cu_tr_*. */
#define CU_WT_TR 16

static int map_type(int t) {
    if (dv_q8_0_source_type(t) >= 0) return CU_WT_Q8_0;   /* converted at upload (dv_to_q8_0) */
    switch (t) {
    case WEIGHT_TYPE_TRELLIS: return CU_WT_TR;
    case WEIGHT_TYPE_F16: case WEIGHT_TYPE_BF16: return CU_WT_F16;   /* BF16 converted at upload */
    case WEIGHT_TYPE_Q8_0: return CU_WT_Q8_0;
    case WEIGHT_TYPE_Q4K: case WEIGHT_TYPE_Q4K_X8: return CU_WT_Q4K;
    case WEIGHT_TYPE_Q6K: return CU_WT_Q6K;
    default: return -1;
    }
}

/* Why a model's layer l cannot run here, or NULL. */
static const char *layer_unsupported(const TransformerWeights *w, int l) {
    const int t[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l],
                       w->w1_type[l], w->w2_type[l], w->w3_type[l] };
    for (int i = 0; i < 7; i++)
        if (map_type(t[i]) < 0)
            return "only F16, BF16, Q8_0, Q4_0/1, Q5_0/1, Q2_K-Q6_K and trellis projection weights run on " CU_API " so far";
    const void *ws[7] = { w->wq[l], w->wk[l], w->wv[l], w->wo[l], w->w1[l], w->w2[l], w->w3[l] };
    for (int i = 0; i < 7; i++) {
        int a, p;
        /* cu_tr_rht: the row in 48 KiB of shared memory, a thread per Paley output. */
        if (t[i] == WEIGHT_TYPE_TRELLIS &&
            (tr_rht_factor(((const TrMatrix *)ws[i])->n, &a, &p) != 0 || p > 256 ||
             ((const TrMatrix *)ws[i])->n > 12288))
            return "a trellis matrix wider than the " CU_API " rotation takes";
    }
    if ((w->rms_attn_sub_norm && w->rms_attn_sub_norm[l]) || (w->rms_ffn_sub_norm && w->rms_ffn_sub_norm[l]))
        return "sub-norms are not on the " CU_API " path yet";
    if ((w->rms_post_att_weight && w->rms_post_att_weight[l]) || (w->rms_post_ffn_weight && w->rms_post_ffn_weight[l]))
        return "post-norms (Gemma) are not on the " CU_API " path yet";
    if ((w->bo && w->bo[l]) || (w->attn_sinks && w->attn_sinks[l]))
        return "attention output bias and sinks (GPT-OSS) are not on the " CU_API " path yet";
    return NULL;
}

const char *cu_model_supported(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc) {
    if (!cfg || !w) return "no model";
    if (!g_host || !g_host->dequant) return "the " CU_API " module was not given the host's helpers";
    if (w->q35_is_q2_0_model || (mc && (moe_is_recurrent(mc) || mc->has_mla || mc->has_linear_attn || mc->is_ssm)))
        return "only dense attention models run on " CU_API " so far";
    if (mc && mc->is_moe) return "routed-expert (MoE) models are not on the " CU_API " path yet";
    if (w->layers_are_ternary || w->wcls_is_ternary) return "ternary weights run on the CPU only";
    if (cfg->is_encoder) return "encoder models run through enc_create (cuda/cu_encoder.h), not as parts";
    int hd = head_width(cfg, mc);
    if (hd != cfg->dim / cfg->n_heads && !(mc && mc->has_qk_norm)) return "head width differs from dim/heads";
    if (cfg->rope_yarn_ext_factor != 0.0f || cfg->rope_factors_long || cfg->rope_dim > 0 ||
        (cfg->rope_yarn_attn_factor != 0.0f && cfg->rope_yarn_attn_factor != 1.0f))
        return "YaRN, LongRoPE and partial RoPE are not on the " CU_API " path yet";
    if (cfg->embd_scale != 0.0f || cfg->attn_softcap != 0.0f || cfg->final_softcap != 0.0f ||
        cfg->attn_scale != 0.0f || cfg->swa_window > 0)
        return "Gemma's scales, soft caps and sliding windows are not on the " CU_API " path yet";
    if (cfg->act_type != 0 && cfg->act_type != 1) return "only SiLU and ReLU^2 gates run on " CU_API;
    if (cfg->n_heads % cfg->n_kv_heads) return "heads not a multiple of KV heads";
    if (!cu_attn_ok(hd, cfg->n_heads / cfg->n_kv_heads))
        return CU_API " attention takes head widths 64, 128 and 256 with at most 8 query heads per KV head";
    if (cfg->dim % 32 || cfg->hidden_dim % 32) return "model width not a multiple of 32";
    for (int l = 0; l < cfg->n_layers; l++) {
        const char *why = layer_unsupported(w, l);
        if (why) return why;
    }
    if (!w->embd_f32 && !w->token_embedding_table) return "no embedding table";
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

static void *dev_upload(CuModel *m, const void *src, size_t bytes) {
    void *p = NULL;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return NULL;
    if (cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(p);
        return NULL;
    }
    m->device_bytes += bytes;
    return p;
}

static void *dev_alloc(CuModel *m, size_t bytes) {
    void *p = NULL;
    if (bytes == 0) bytes = 16;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return NULL;
    m->device_bytes += bytes;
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
        if (prev[i]->tr && prev[i]->n == tm->n && memcmp(prev[i]->tr->host_signs, tm->sign_bits, sw * 4) == 0)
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
    case CU_WT_Q4K: return e / 256 * 144;
    default: return e / 256 * 212;   /* CU_WT_Q6K */
    }
}

/* A weight of loader type t (not trellis), d rows of n, in the device
 * layout of shader type wt, its bytes added to *total. NULL on failure. */
static void *upload_plain(const void *src, int t, int wt, int n, int d, size_t *total) {
    size_t e = (size_t)n * (size_t)d;
    unsigned char *h = NULL;
    size_t bytes = plain_bytes(wt, n, d);
    const void *from = src;
    if (wt == CU_WT_F16) {
        if (t == WEIGHT_TYPE_BF16) {
            h = (unsigned char *)malloc(bytes);
            if (!h) return NULL;
            dv_bf16_to_f16((uint16_t *)(void *)h, (const uint16_t *)src, e);
        }
    } else if (wt == CU_WT_Q8_0) {
        size_t nb = (size_t)n / 32;
        unsigned char *conv = NULL;
        const int st = dv_q8_0_source_type(t);
        if (st >= 0) {   /* another 32-element or K-quant type: Q8_0 blocks first */
            conv = (unsigned char *)malloc((size_t)d * nb * 34);
            if (!conv || dv_to_q8_0(conv, src, st, n, d, g_host->dequant) != 0) { free(conv); return NULL; }
        }
        h = (unsigned char *)malloc(bytes);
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
            h = (unsigned char *)malloc(bytes);
            if (!h) return NULL;
            dv_q4k_unpack_x8(h, (const unsigned char *)src, n, d);
        }
    } else if (wt == CU_WT_Q6K) {
        size_t nb = e / 256;
        h = (unsigned char *)malloc(bytes);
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
    if (h) from = h;
    void *p = NULL;
    if (cudaMalloc(&p, bytes) == cudaSuccess && cudaMemcpy(p, from, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(p);
        p = NULL;
    }
    free(h);
    if (p) *total += bytes;
    return p;
}

static int upload_weight_tr(CuModel *m, CuW *o, const void *src, int t, int n, int d, CuW *const *prev,
                            int n_prev) {
    o->wt = map_type(t);
    o->n = n;
    o->d = d;
    if (o->wt == CU_WT_TR) return upload_tr(m, o, (const TrMatrix *)src, prev, n_prev);
    o->q = upload_plain(src, t, o->wt, n, d, &m->device_bytes);
    if (o->wt == CU_WT_F16) o->h = o->q;
    return o->q ? 0 : -1;
}

void *cu_weight_upload_f16(const void *src, int weight_type, int n, int d, size_t *total) {
    const int wt = map_type(weight_type);
    if (wt < 0 || wt == CU_WT_TR) return NULL;
    size_t qbytes = 0;
    void *q = upload_plain(src, weight_type, wt, n, d, &qbytes);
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

void cu_dev_add_busy(CuDev *d, unsigned long long ns) {
    atomic_fetch_add(&d->busy_ns, ns);
    atomic_fetch_add(&d->steps, 1);
}

/* The classifier: the loader's raw Q8_0 / K-quant head as stored, else
 * F16 from the BF16 or F32 table. */
static int upload_cls(CuModel *m) {
    const TransformerWeights *w = m->w;
    if (w->wcls_raw && w->wcls_raw_type == GGUF_TYPE_Q8_0)
        return upload_weight(m, &m->cls, w->wcls_raw, WEIGHT_TYPE_Q8_0, m->dim, m->vocab);
    if (w->wcls_raw && w->wcls_raw_type == GGUF_TYPE_Q6_K)
        return upload_weight(m, &m->cls, w->wcls_raw, WEIGHT_TYPE_Q6K, m->dim, m->vocab);
    if (w->wcls_raw && w->wcls_raw_type == GGUF_TYPE_Q4_K)
        return upload_weight(m, &m->cls, w->wcls_raw, WEIGHT_TYPE_Q4K, m->dim, m->vocab);
    size_t e = (size_t)m->vocab * (size_t)m->dim;
    uint16_t *h = (uint16_t *)malloc(e * sizeof(uint16_t));
    if (!h) return -1;
    const uint16_t *bf = w->wcls ? w->wcls : w->token_embedding_table;
    for (size_t i = 0; i < e; i++) {
        float f;
        if (bf) {
            uint32_t u = (uint32_t)bf[i] << 16;
            memcpy(&f, &u, 4);
        } else {
            f = w->embd_f32[i];
        }
        h[i] = dv_float_to_half(f);
    }
    int rc = upload_weight(m, &m->cls, h, WEIGHT_TYPE_F16, m->dim, m->vocab);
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
static void make_f16_copies(CuModel *m) {
    const size_t reserve = 512u << 20;
    size_t fr = 0, tot = 0, budget = 0;
    if (cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr / 2 > reserve) budget = fr / 2 - reserve;
    const char *cap = getenv("DAVROS_CU_F16_COPIES_MB");
    if (cap && *cap && (size_t)atoll(cap) * (1u << 20) < budget) budget = (size_t)atoll(cap) * (1u << 20);
    size_t need_tmp = 0;
    int all = 1;
    for (int i = 0; i <= m->n_layers; i++) {
        CuW *ws[7] = { NULL };
        int k = 0;
        if (i < m->n_layers) {
            CuLayer *y = &m->L[i];
            CuW *t[7] = { &y->wq, &y->wk, &y->wv, &y->wo, &y->w1, &y->w2, &y->w3 };
            memcpy(ws, t, sizeof(t));
            k = 7;
        } else if (m->last) {
            ws[0] = &m->cls;
            k = 1;
        }
        for (int j = 0; j < k; j++) {
            CuW *o = ws[j];
            if (o->h) continue;
            size_t bytes = (size_t)o->n * (size_t)o->d * 2;
            m->copies_want += bytes;
            void *p = NULL;
            if (all && m->copies_bytes + bytes <= budget && cudaMalloc(&p, bytes) == cudaSuccess) {
                if (dequant_w(NULL, o, p) == 0) {
                    o->h = p;
                    m->copies_bytes += bytes;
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

static void free_w(CuW *o) {
    if (o->h && o->h != o->q) cudaFree(o->h);
    cudaFree(o->q);
    free(o->tr);
}

void cu_model_free(CuModel *m) {
    if (!m) return;
    cudaSetDevice(m->dev->index);
    cudaStreamSynchronize(m->dev->stream);
    for (int i = 0; m->L && i < m->n_layers; i++) {
        CuLayer *y = &m->L[i];
        CuW *ws[7] = { &y->wq, &y->wk, &y->wv, &y->wo, &y->w1, &y->w2, &y->w3 };
        for (int j = 0; j < 7; j++) free_w(ws[j]);
        void *ps[] = { y->rms_att, y->rms_ffn, y->bq, y->bk, y->bv, y->qn, y->kn };
        for (size_t j = 0; j < sizeof(ps) / sizeof(*ps); j++) cudaFree(ps[j]);
    }
    free(m->L);
    free_w(&m->cls);
    void *ps[] = { m->rms_final, m->freq, m->kc, m->vc, m->x, m->xb, m->q, m->k, m->v, m->att, m->hb, m->hb2,
                   m->logits, m->attn_part, m->xh, m->xq, m->wtmp, m->meta_d, m->xr };
    for (size_t j = 0; j < sizeof(ps) / sizeof(*ps); j++) cudaFree(ps[j]);
    cudaFreeHost(m->meta_h);
    cudaFreeHost(m->out_h);
    for (int i = 0; i < CU_GRAPH_CACHE; i++)
        if (m->graph[i].exec) cudaGraphExecDestroy(m->graph[i].exec);
    free(m);
}

#define FAIL(msg) do { if (err && err_cap) snprintf(err, err_cap, "%s", msg); cu_model_free(m); return NULL; } while (0)

/* Uploads layer l of the model into y. Returns 0 or -1. */
static int upload_layer(CuModel *m, CuLayer *y, const MoEConfig *mc, int l) {
    const TransformerWeights *w = m->w;
    int dim = m->dim, hid = m->hidden, kvd = m->kv_dim, qd = m->qd;
    /* In CuLayer order (wq .. w3), so each sees the ones before it. */
    CuW *const ws[7] = { &y->wq, &y->wk, &y->wv, &y->wo, &y->w1, &y->w2, &y->w3 };
    const void *src[7] = { w->wq[l], w->wk[l], w->wv[l], w->wo[l], w->w1[l], w->w2[l], w->w3[l] };
    const int ty[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l], w->w1_type[l],
                        w->w2_type[l], w->w3_type[l] };
    const int nn[7] = { dim, dim, dim, qd, dim, hid, dim }, dd[7] = { qd, kvd, kvd, dim, hid, dim, hid };
    for (int i = 0; i < 7; i++)
        if (upload_weight_tr(m, ws[i], src[i], ty[i], nn[i], dd[i], ws, i) != 0) return -1;
    y->rms_att = (float *)dev_upload(m, w->rms_att_weight[l], (size_t)dim * 4);
    y->rms_ffn = (float *)dev_upload(m, w->rms_ffn_weight[l], (size_t)dim * 4);
    if (!y->rms_att || !y->rms_ffn) return -1;
    if (w->bq && w->bq[l]) {
        y->bq = (float *)dev_upload(m, w->bq[l], (size_t)qd * 4);
        y->bk = (float *)dev_upload(m, w->bk[l], (size_t)kvd * 4);
        y->bv = (float *)dev_upload(m, w->bv[l], (size_t)kvd * 4);
        if (!y->bq || !y->bk || !y->bv) return -1;
    }
    const float *qn = qk_norm_w(w, mc, l, 0), *kn = qk_norm_w(w, mc, l, 1);
    if (qn && kn) {
        y->qn = (float *)dev_upload(m, qn, (size_t)m->hd * 4);
        y->kn = (float *)dev_upload(m, kn, (size_t)m->hd * 4);
        if (!y->qn || !y->kn) return -1;
    }
    return 0;
}

/* KV, scratch, the pinned host buffers and the attention partials. */
static int alloc_buffers(CuModel *m) {
    size_t R = (size_t)m->max_rows, dim = (size_t)m->dim, kvd = (size_t)m->kv_dim, hid = (size_t)m->hidden;
    size_t qd = (size_t)m->qd;
    size_t kv = (size_t)m->n_slots * m->n_layers * kvd * (size_t)m->max_seq * 2;
    m->kc = dev_alloc(m, kv);
    m->vc = dev_alloc(m, kv);
    m->x = (float *)dev_alloc(m, R * dim * 4);
    m->xb = (float *)dev_alloc(m, R * dim * 4);
    m->q = (float *)dev_alloc(m, R * qd * 4);
    m->k = (float *)dev_alloc(m, R * kvd * 4);
    m->v = (float *)dev_alloc(m, R * kvd * 4);
    m->att = (float *)dev_alloc(m, R * qd * 4);
    m->hb = (float *)dev_alloc(m, R * hid * 4);
    m->hb2 = (float *)dev_alloc(m, R * hid * 4);
    size_t wide = hid > dim ? hid : dim;
    if (qd > wide) wide = qd;
    m->xh = dev_alloc(m, R * wide * 2);
    m->xq = dev_alloc(m, R * wide + R * (wide / 32) * 4);
    if (m->last) m->logits = (float *)dev_alloc(m, R * (size_t)m->vocab * 4);
    if (m->tr_wide > 0) m->xr = (float *)dev_alloc(m, R * (size_t)m->tr_wide * 4);
    m->attn_chunk = (m->max_seq + CU_ATTN_MAX_SPLIT - 1) / CU_ATTN_MAX_SPLIT;
    if (m->attn_chunk < CU_ATTN_MIN_CHUNK) m->attn_chunk = CU_ATTN_MIN_CHUNK;
    m->attn_split = (m->max_seq + m->attn_chunk - 1) / m->attn_chunk;
    if (m->attn_split > 1) {
        size_t rows = R < CU_GEMV_MAX_ROWS ? R : CU_GEMV_MAX_ROWS;
        m->attn_part = (float *)dev_alloc(m, rows * (size_t)m->nq * (size_t)m->attn_split * (size_t)(m->hd + 2) * 4);
    }
    /* x rows, then pos, slot, idx (R each), run blocks (2R), the rest (R). */
    m->meta_bytes = R * dim * 4 + 6 * R * 4;
    m->meta_d = (char *)dev_alloc(m, m->meta_bytes);
    size_t out = R * (m->last ? (size_t)m->vocab : dim) * 4;
    if (cudaMallocHost((void **)&m->meta_h, m->meta_bytes) != cudaSuccess) m->meta_h = NULL;
    if (cudaMallocHost((void **)&m->out_h, out) != cudaSuccess) m->out_h = NULL;
    return m->kc && m->vc && m->x && m->xb && m->q && m->k && m->v && m->att && m->hb && m->hb2 && m->xh && m->xq &&
           (m->tr_wide == 0 || m->xr) &&
           (!m->last || m->logits) && (m->attn_split == 1 || m->attn_part) && m->meta_d && m->meta_h &&
           m->out_h ? 0 : -1;
}

CuModel *cu_model_create(CuDev *d, const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                         int l0, int l1, int n_slots, int max_seq, int max_rows, char *err, size_t err_cap) {
    if (!d || !cfg || !w || l0 < 0 || l0 >= l1 || l1 > cfg->n_layers || n_slots < 1 || max_seq < 1 || max_rows < 1) {
        if (err && err_cap) snprintf(err, err_cap, "bad part: layers %d-%d", l0, l1 - 1);
        return NULL;
    }
    if (!mc && w->qwen3moe_attn_q_norm && w->qwen3moe_attn_q_norm[l0]) {
        if (err && err_cap) snprintf(err, err_cap, "this model needs its MoEConfig (DvPartSpec.mc)");
        return NULL;
    }
    const char *why = cu_model_supported(cfg, w, mc);
    if (why) {
        if (err && err_cap) snprintf(err, err_cap, "%s", why);
        return NULL;
    }
    CuModel *m = (CuModel *)calloc(1, sizeof(*m));
    if (!m) return NULL;
    m->dev = d; m->cfg = cfg; m->w = w;
    m->n_slots = n_slots; m->max_seq = max_seq; m->max_rows = max_rows;
    m->dim = cfg->dim; m->hidden = cfg->hidden_dim; m->nq = cfg->n_heads; m->nk = cfg->n_kv_heads;
    m->hd = head_width(cfg, mc); m->kv_dim = m->hd * m->nk; m->qd = m->hd * m->nq; m->vocab = cfg->vocab_size;
    m->l0 = l0; m->n_layers = l1 - l0; m->first = l0 == 0; m->last = l1 == cfg->n_layers;
    m->gemm_rows = CU_GEMM_ROWS;
    if (getenv("DAVROS_CU_GEMM_ROWS")) m->gemm_rows = atoi(getenv("DAVROS_CU_GEMM_ROWS"));   /* tuning */
    if (m->gemm_rows < 1) m->gemm_rows = CU_GEMM_ROWS;
    m->graphs_on = 1;
    m->q8_act = !getenv("DAVROS_CU_Q8_F32");   /* tuning: F32 activations for Q8_0 */
    m->attn_rows_min = getenv("DAVROS_CU_ATTN_ROWS") ? atoi(getenv("DAVROS_CU_ATTN_ROWS")) : CU_ATTN_ROWS_MIN;
    cudaSetDevice(d->index);
    m->L = (CuLayer *)calloc((size_t)m->n_layers, sizeof(CuLayer));
    if (!m->L) FAIL("out of memory");
    for (int i = 0; i < m->n_layers; i++)
        if (upload_layer(m, &m->L[i], mc, l0 + i) != 0) FAIL("out of device memory uploading the weights");
    if (m->last) {
        m->rms_final = (float *)dev_upload(m, w->rms_final_weight, (size_t)m->dim * 4);
        if (!m->rms_final || upload_cls(m) != 0) FAIL("out of device memory uploading the classifier");
    }
    float *fr = (float *)malloc((size_t)(m->hd / 2) * sizeof(float));
    if (!fr) FAIL("out of memory");
    g_host->rope_freqs(fr, m->hd, cfg->rope_theta, cfg->rope_freq_factors, cfg->rope_n_freq_factors);
    m->freq = (float *)dev_upload(m, fr, (size_t)(m->hd / 2) * 4);
    free(fr);
    m->weight_bytes = m->device_bytes;
    if (!m->freq || alloc_buffers(m) != 0) FAIL("out of device memory (KV cache or scratch)");
    make_f16_copies(m);
    if (cudaDeviceSynchronize() != cudaSuccess) FAIL("a " CU_API " error while uploading the model");
    /* The total is DvBackendOps.part_memory (device_setup's [GPU] line);
     * this says what it holds. */
    printf("[GPU] %s, layers %d-%d: weights %.2f GB, F16 copies for cuBLAS %.2f of %.2f GB, KV and scratch "
           "%.2f GB\n", d->name, l0, l1 - 1, (double)m->weight_bytes / 1e9, (double)m->copies_bytes / 1e9,
           (double)m->copies_want / 1e9,
           (double)(m->device_bytes - m->weight_bytes - m->copies_bytes) / 1e9);
    atomic_store(&d->busy_ns, 0);
    atomic_store(&d->steps, 0);
    d->have_prev = 0;
    return m;
}

size_t cu_model_device_bytes(const CuModel *m) { return m ? m->device_bytes : 0; }

void cu_model_memory(const CuModel *m, size_t *weights, size_t *copies, size_t *copies_want) {
    *weights = m ? m->weight_bytes : 0;
    *copies = m ? m->copies_bytes : 0;
    *copies_want = m ? m->copies_want : 0;
}

size_t cu_model_kv_bytes_per_pos(const Config *cfg, const MoEConfig *mc, int l0, int l1) {
    if (!cfg || l0 < 0 || l1 <= l0) return 0;
    return (size_t)2 * (size_t)(l1 - l0) * (size_t)(head_width(cfg, mc) * cfg->n_kv_heads) * 2;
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

/* The classifier's bytes as upload_cls stores it. */
static size_t cls_bytes(const TransformerWeights *w, int dim, int vocab) {
    if (w->wcls_raw && w->wcls_raw_type == GGUF_TYPE_Q8_0) return plain_bytes(CU_WT_Q8_0, dim, vocab);
    if (w->wcls_raw && w->wcls_raw_type == GGUF_TYPE_Q6_K) return plain_bytes(CU_WT_Q6K, dim, vocab);
    if (w->wcls_raw && w->wcls_raw_type == GGUF_TYPE_Q4_K) return plain_bytes(CU_WT_Q4K, dim, vocab);
    return plain_bytes(CU_WT_F16, dim, vocab);
}

/* Mirrors cu_model_create: upload_layer, the head, the RoPE table and
 * alloc_buffers less the KV; make_f16_copies' wtmp at its largest (no
 * copy at all, which is what a part sized to the last byte gets). */
size_t cu_model_fixed_bytes(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc, int l0, int l1,
                            int max_seq, int max_rows) {
    if (!cfg || !w || l0 < 0 || l1 <= l0 || l1 > cfg->n_layers || max_seq < 1 || max_rows < 1) return 0;
    const size_t dim = (size_t)cfg->dim, hid = (size_t)cfg->hidden_dim, hd = (size_t)head_width(cfg, mc);
    const size_t kvd = hd * (size_t)cfg->n_kv_heads, qd = hd * (size_t)cfg->n_heads, R = (size_t)max_rows;
    const int last = l1 == cfg->n_layers;
    size_t total = 0, tmp = 0, tr_wide = 0;
    /* Step 1: the layers, as upload_layer. */
    for (int l = l0; l < l1; l++) {
        const void *src[7] = { w->wq[l], w->wk[l], w->wv[l], w->wo[l], w->w1[l], w->w2[l], w->w3[l] };
        const int ty[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l], w->w1_type[l],
                            w->w2_type[l], w->w3_type[l] };
        const int nn[7] = { (int)dim, (int)dim, (int)dim, (int)qd, (int)dim, (int)hid, (int)dim };
        const int dd[7] = { (int)qd, (int)kvd, (int)kvd, (int)dim, (int)hid, (int)dim, (int)hid };
        for (int i = 0; i < 7; i++) {
            total += weight_bytes(src[i], ty[i], nn[i], dd[i]);
            const int wt = map_type(ty[i]);
            size_t h = (size_t)nn[i] * (size_t)dd[i] * 2;
            if (wt != CU_WT_F16 && h > tmp) tmp = h;
            if (wt == CU_WT_TR && (size_t)nn[i] > tr_wide) tr_wide = (size_t)nn[i];
        }
        total += 2 * dim * 4;
        if (w->bq && w->bq[l]) total += (qd + 2 * kvd) * 4;
        if (qk_norm_w(w, mc, l, 0) && qk_norm_w(w, mc, l, 1)) total += 2 * hd * 4;
    }
    /* Step 2: the head and the RoPE table. */
    if (last) total += dim * 4 + cls_bytes(w, (int)dim, cfg->vocab_size);
    total += hd / 2 * 4;
    /* Step 3: alloc_buffers without kc and vc, then wtmp. */
    size_t wide = hid > dim ? hid : dim;
    if (qd > wide) wide = qd;
    total += R * (2 * dim + 2 * qd + 2 * kvd + 2 * hid) * 4 + R * wide * 2 + R * wide + R * (wide / 32) * 4;
    if (last) total += R * (size_t)cfg->vocab_size * 4;
    total += R * tr_wide * 4;
    size_t chunk = ((size_t)max_seq + CU_ATTN_MAX_SPLIT - 1) / CU_ATTN_MAX_SPLIT;
    if (chunk < CU_ATTN_MIN_CHUNK) chunk = CU_ATTN_MIN_CHUNK;
    size_t split = ((size_t)max_seq + chunk - 1) / chunk;
    if (split > 1) total += (R < CU_GEMV_MAX_ROWS ? R : CU_GEMV_MAX_ROWS) * (size_t)cfg->n_heads * split * (hd + 2) * 4;
    total += R * dim * 4 + 6 * R * 4;
    return total + tmp;
}

void cu_model_set_graphs(CuModel *m, int on) { if (m) m->graphs_on = on; }
void cu_model_set_q8_activations(CuModel *m, int on) { if (m) m->q8_act = on; }

void cu_model_graph_stats(const CuModel *m, unsigned long long *replays, unsigned long long *captures) {
    *replays = m ? m->graph_replays : 0;
    *captures = m ? m->graph_captures : 0;
}

unsigned long long cu_model_run_blocks(const CuModel *m) { return m ? m->run_blocks : 0; }

/* ── One step ─────────────────────────────────────────────────────────── */

#define CHK(call) do { if ((call) != 0) m->failed = 1; } while (0)

/* out (+)= W . x for rows rows: cuBLAS over the F16 weights (converting x
 * to F16 once per input buffer: m->xh_of) from gemm_rows rows on, else the
 * GEMV over the stored weights; for Q8_0 weights on 8-bit activations
 * (quantized once per input buffer: m->xq_of), as the CPU's Q8_0 path. */
/* The fewest rows at which mm() takes cuBLAS for weight wt; INT_MAX: never
 * (no F16 copy and no wtmp room for it). */
static int gemm_from(const CuModel *m, const CuW *wt) {
    if (!wt->h && !(m->wtmp && (size_t)wt->n * wt->d * 2 <= m->wtmp_bytes)) return INT_MAX;
    /* Q8_0 on 8-bit activations runs integer dots, which beat cuBLAS
     * through CU_GEMV_MAX_ROWS rows. */
    if (wt->wt == CU_WT_Q8_0 && m->q8_act && m->gemm_rows < CU_GEMV_MAX_ROWS + 1) return CU_GEMV_MAX_ROWS + 1;
    return m->gemm_rows;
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

static void mm(CuModel *m, const CuW *wt, const float *x, float *out, int rows, int acc) {
    void *st = (void *)m->dev->stream;
    const void *wh = wt->h;
    int gemm = rows >= gemm_from(m, wt);
    if (wt->wt == CU_WT_TR) {
        x = tr_input(m, wt, x, rows);
        if (!gemm) {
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
    if (!gemm && wt->wt == CU_WT_Q8_0 && m->q8_act) {
        if (m->xq_of != x) {
            CHK(cu_quant_q8(st, x, m->xq, wt->n, rows));
            m->xq_of = x;
        }
        CHK(cu_gemv_q8(st, wt->q, m->xq, out, wt->n, wt->d, rows, acc, m->dev->q8_mma));
        return;
    }
    if (!gemm) {
        CHK(cu_gemv(st, wt->q, wt->wt, x, out, wt->n, wt->d, rows, acc));
        return;
    }
    if (m->xh_of != x) {
        CHK(cu_f32_to_f16(st, x, m->xh, (size_t)rows * wt->n));
        m->xh_of = x;
    }
    if (!wh) {
        CHK(dequant_w(st, wt, m->wtmp));
        wh = m->wtmp;
    }
    const float one = 1.0f, beta = acc ? 1.0f : 0.0f;
    /* Row-major out [rows][d] = x [rows][n] . W^T, W [d][n]: in column-major
     * terms C (d x rows) = A^T B with A = W (n x d), B = x (n x rows). */
    if (cublasGemmEx(m->dev->blas, CUBLAS_OP_T, CUBLAS_OP_N, wt->d, rows, wt->n, &one, wh, CUDA_R_16F, wt->n,
                     m->xh, CUDA_R_16F, wt->n, &beta, out, CUDA_R_32F, wt->d, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
        m->failed = 1;
}

/* Queues one step of n rows (nw of them want logits) on the stream: the
 * meta copy in, every layer, the head or the hidden rows out. */
static void record_step(CuModel *m, int n, int nw) {
    cudaStream_t s = m->dev->stream;
    void *st = (void *)s;
    const Config *cfg = m->cfg;
    int dim = m->dim, hid = m->hidden, R = m->max_rows;
    float scale = 1.0f / sqrtf((float)m->hd), eps = cfg->rms_norm_eps;
    float fs = cfg->rope_freq_scale > 0.0f ? cfg->rope_freq_scale : 1.0f;
    const int *pos = (const int *)(m->meta_d + (size_t)R * dim * 4), *slot = pos + R, *idx = slot + R;
    const int *blocks = idx + R, *rest = blocks + 2 * R;
    /* The rows, then pos, slot, idx, blocks and the rest in one copy. */
    if (cudaMemcpyAsync(m->x, m->meta_h, (size_t)n * dim * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(m->meta_d + (size_t)R * dim * 4, m->meta_h + (size_t)R * dim * 4, (size_t)6 * R * 4,
                        cudaMemcpyHostToDevice, s) != cudaSuccess)
        m->failed = 1;
    int split = m->n_rest <= CU_GEMV_MAX_ROWS ? m->attn_split : 1;
    const int *rmap = m->n_blocks > 0 ? rest : NULL;
    for (int l = 0; l < m->n_layers; l++) {
        const CuLayer *y = &m->L[l];
        CHK(cu_rmsnorm(st, m->x, y->rms_att, m->xb, dim, n, eps));
        m->xh_of = m->xq_of = m->xr_of = NULL;
        mm(m, &y->wq, m->xb, m->q, n, 0);
        mm(m, &y->wk, m->xb, m->k, n, 0);
        mm(m, &y->wv, m->xb, m->v, n, 0);
        if (y->bq) {
            CHK(cu_add_bias(st, m->q, y->bq, n, m->qd));
            CHK(cu_add_bias(st, m->k, y->bk, n, m->kv_dim));
            CHK(cu_add_bias(st, m->v, y->bv, n, m->kv_dim));
        }
        if (y->qn) CHK(cu_qk_norm(st, m->q, m->k, y->qn, y->kn, n, m->nq, m->nk, m->hd, eps));
        CHK(cu_rope(st, m->q, m->k, pos, m->freq, n, m->nq, m->nk, m->hd, cfg->rope_layout, fs));
        CHK(cu_kv_store(st, m->k, m->v, m->kc, m->vc, pos, slot, n, m->nk, m->hd, m->max_seq, l, m->n_layers));
        CHK(cu_attention_rows(st, m->q, m->kc, m->vc, pos, slot, m->att, blocks, m->n_blocks, m->nq, m->nk,
                              m->hd, m->max_seq, l, m->n_layers, scale));
        CHK(cu_attention(st, m->q, m->kc, m->vc, pos, slot, m->att, m->attn_part, m->n_rest, m->nq, m->nk,
                         m->hd, m->max_seq, l, m->n_layers, scale, split, m->attn_chunk, rmap));
        mm(m, &y->wo, m->att, m->x, n, 1);
        CHK(cu_rmsnorm(st, m->x, y->rms_ffn, m->xb, dim, n, eps));
        m->xh_of = m->xq_of = m->xr_of = NULL;
        mm(m, &y->w1, m->xb, m->hb, n, 0);
        mm(m, &y->w3, m->xb, m->hb2, n, 0);
        CHK(cu_act_mul(st, m->hb, m->hb2, (size_t)n * hid, cfg->act_type));
        mm(m, &y->w2, m->hb, m->x, n, 1);
    }
    if (!m->last) {
        if (cudaMemcpyAsync(m->out_h, m->x, (size_t)n * dim * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess)
            m->failed = 1;
        return;
    }
    if (nw == 0) return;
    CHK(cu_gather_rows(st, m->x, m->xb, idx, nw, dim));
    CHK(cu_rmsnorm(st, m->xb, m->rms_final, m->xb, dim, nw, eps));
    m->xh_of = m->xq_of = NULL;
    mm(m, &m->cls, m->xb, m->logits, nw, 0);
    if (cudaMemcpyAsync(m->out_h, m->logits, (size_t)nw * m->vocab * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess)
        m->failed = 1;
}

/* The graph for (n, nw) and the step's attention plan, captured on first use; NULL when the step should
 * launch directly (graphs off, a large step, or a capture failure). */
static cudaGraphExec_t graph_for(CuModel *m, int n, int nw) {
    if (!m->graphs_on || n > CU_GRAPH_MAX_ROWS) return NULL;
    /* The recording's grids depend on (n, nw, run blocks, rest rows). */
    uint64_t key = ((uint64_t)n << 48) | ((uint64_t)(unsigned)nw << 32) | ((uint64_t)(unsigned)m->n_blocks << 16) |
                   (uint64_t)(unsigned)m->n_rest;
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
    record_step(m, n, nw);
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
 * of one slot at consecutive positions go to cu_attention_rows in blocks
 * of up to CU_ATTN_RB rows, as (first row, rows) pairs at map; every other
 * row goes to cu_attention, listed at map + 2 max_rows. Sets n_blocks and
 * n_rest. A step without runs lists every row: cu_attention gets no row
 * map then (n_blocks 0), as before runs had their own kernel. */
static void plan_attn_rows(CuModel *m, const int *pos, const int *slot, const unsigned char *want, int n,
                           int *map) {
    int *rest = map + 2 * m->max_rows;
    m->n_blocks = 0;
    m->n_rest = 0;
    for (int r = 0; r < n;) {
        int e = r + 1;
        /* A run ends after a row that wants logits (want NULL: every row
         * does): a decode row and the draft rows after it stay on
         * cu_attention, the kernel the decode row runs without drafts. */
        while (e < n && want && !want[e - 1] && slot[e] == slot[r] && pos[e] == pos[e - 1] + 1) e++;
        if (m->attn_rows_min > 0 && e - r >= m->attn_rows_min && cu_attn_rows_ok(m->hd, m->dev->attn_rows)) {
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

/* The most rows (rows .. max_rows) a step may have and still run every
 * kernel a step of `rows` decode rows runs (DvBackendOps.same_kernel_rows):
 * the GEMVs are batch invariant up to the first weight that switches to
 * cuBLAS (whose bits depend on the shape, so a step already on it may not
 * grow), and split attention holds while the step has at most
 * CU_GEMV_MAX_ROWS rows for cu_attention. */
int cu_model_same_kernel_rows(const CuModel *m, int rows) {
    if (!m || rows < 1) return rows;
    int g = m->last ? gemm_from(m, &m->cls) : INT_MAX;
    for (int l = 0; l < m->n_layers; l++) {
        const CuLayer *y = &m->L[l];
        const CuW *ws[7] = { &y->wq, &y->wk, &y->wv, &y->wo, &y->w1, &y->w2, &y->w3 };
        for (int j = 0; j < 7; j++) {
            int f = gemm_from(m, ws[j]);
            if (f < g) g = f;
        }
    }
    if (rows >= g) return rows;
    int lim = g - 1 < m->max_rows ? g - 1 : m->max_rows;
    if (m->attn_split > 1 && rows <= CU_GEMV_MAX_ROWS && lim > CU_GEMV_MAX_ROWS) lim = CU_GEMV_MAX_ROWS;
    return lim > rows ? lim : rows;
}

int cu_model_begin(CuModel *m, const DvStep *st, int *fence_fd) {
    *fence_fd = -1;
    if (!m || !st || st->n <= 0 || st->n > m->max_rows || (m->first ? !st->tokens : !st->x)) return -1;
    if (m->pending) return -1;   /* one step in flight: end the previous one first */
    CuDev *d = m->dev;
    int n = st->n, dim = m->dim, R = m->max_rows;
    /* Host side: the rows (embeddings or the previous part's), positions,
     * slots and the wanted rows' indexes into the pinned meta buffer. */
    float *xh = (float *)m->meta_h;
    int *posb = (int *)(m->meta_h + (size_t)R * dim * 4), *slotb = posb + R, *idx = slotb + R;
    if (!m->first) memcpy(xh, st->x, (size_t)n * dim * 4);
    int nw = 0;
    for (int r = 0; r < n; r++) {
        if (st->pos[r] < 0 || st->pos[r] >= m->max_seq || st->slot[r] < 0 || st->slot[r] >= m->n_slots) return -1;
        if (m->first) {
            int t = st->tokens[r];
            if (t < 0 || t >= m->vocab) memset(xh + (size_t)r * dim, 0, (size_t)dim * 4);
            else g_host->embed_token(xh + (size_t)r * dim, t, m->w->embd_f32, m->w->token_embedding_table, dim);
        }
        posb[r] = st->pos[r];
        slotb[r] = st->slot[r];
        if (m->last && (!st->want || st->want[r])) idx[nw++] = r;
    }
    plan_attn_rows(m, st->pos, st->slot, st->want, n, idx + R);
    m->run_blocks += (unsigned long long)m->n_blocks;
    cudaSetDevice(d->index);
    d->cur ^= 1;
    d->chained = d->collected;
    d->collected = 0;
    m->failed = 0;
    if (cudaEventRecord(d->ev_start[d->cur], d->stream) != cudaSuccess) return -1;
    cudaGraphExec_t g = graph_for(m, n, nw);
    if (g) {
        if (cudaGraphLaunch(g, d->stream) != cudaSuccess) m->failed = 1;
    } else {
        record_step(m, n, nw);
    }
    if (cudaEventRecord(d->ev_end[d->cur], d->stream) != cudaSuccess) m->failed = 1;
    if (m->failed) {
        cudaStreamSynchronize(d->stream);
        cudaError_t e = cudaGetLastError();
        fprintf(stderr, CU_TAG " step of %d rows failed to queue: %s\n", n, cudaGetErrorString(e));
        return -1;
    }
    m->pending = 1;
    m->pending_n = m->last ? nw : n;
    if (waiter_arm(d, d->ev_end[d->cur], fence_fd) != 0) *fence_fd = -1;   /* end waits itself */
    return 0;
}

float *cu_model_end(CuModel *m) {
    if (!m || !m->pending) return NULL;
    m->pending = 0;
    if (collect(m->dev) != 0) return NULL;
    return m->pending_n > 0 ? m->out_h : NULL;
}

int cu_model_forward(CuModel *m, const DvStep *s, float *out) {
    int fd = -1;
    if (cu_model_begin(m, s, &fd) != 0) return -1;
    if (fd >= 0) {
        struct pollfd pf = { fd, POLLIN, 0 };
        int r;
        do r = poll(&pf, 1, 60 * 1000);
        while (r < 0 && errno == EINTR);
        close(fd);
        if (r <= 0) return -1;
    }
    int rows = m->pending_n;
    const float *o = cu_model_end(m);
    if (!o && rows > 0) return -1;
    if (o && out) memcpy(out, o, (size_t)rows * (m->last ? m->vocab : m->dim) * sizeof(float));
    return 0;
}
