/*
 * tools/npu_roundtrip.c: proves davros can feed an Intel NPU (Level Zero
 * device type VPU, "Intel AI Boost") and hear back from it the way a device
 * backend would, ahead of a real NPU backend
 * (/scratch/davros/windows/npu-design.md has the plan for one).
 *
 * What it runs is a command-queue round trip, NOT inference: per iteration
 * it appends host input -> NPU buffer A -> NPU buffer B -> host output
 * copies with barriers, executes the list on the NPU's queue and signals a
 * ze_event. A real matmul on the NPU needs a compiled graph (OpenVINO IR or
 * the L0 graph extension), which this tool does not have.
 *
 * The completion path is the one a device worker needs: one persistent
 * waiter thread per device blocks in zeEventHostSynchronize, destroys the
 * event, and resolves an xtc_future; the submitter waits on the future
 * (a libxtc fiber would park on it instead). libxtc-examples 14 measured a
 * persistent waiter at 13-19 us per op against 50-100 us for a thread per
 * op.
 *
 * Level Zero is loaded at run time (ze_loader.dll / libze_loader.so.1), as
 * GPU backends are dlopen modules: the binary links no vendor runtime and
 * says so plainly on a host without one. Prints one line per check and the
 * round-trip latency; exits 0 when every check passed, 77 when the host has
 * no Level Zero VPU (skip), 1 on a failure.
 *
 *   npu_roundtrip [iterations] [bytes]       defaults 200, 65536
 */
#include <level_zero/ze_api.h>
#include <level_zero/ze_ddi.h>   /* the ze_pfn*_t function-pointer types */
#include <xtc.h>
#include <xtc_future.h>

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#define LIB_NAME "ze_loader.dll"
static void *lib_open(void) { return (void *)LoadLibraryA(LIB_NAME); }
static void *lib_sym(void *h, const char *s) { return (void *)GetProcAddress((HMODULE)h, s); }
#else
#include <dlfcn.h>
#define LIB_NAME "libze_loader.so.1"
static void *lib_open(void) { return dlopen(LIB_NAME, RTLD_NOW | RTLD_LOCAL); }
static void *lib_sym(void *h, const char *s) { return dlsym(h, s); }
#endif

/* ── The Level Zero entry points this tool calls, resolved at start ──── */

/* X(Name): the symbol is ze##Name, its pointer type ze_pfn##Name##_t. */
#define ZE_FNS(X)                                                                           \
    X(Init) X(DriverGet) X(DeviceGet) X(DeviceGetProperties) X(ContextCreate)               \
    X(ContextDestroy) X(CommandQueueCreate) X(CommandQueueDestroy)                          \
    X(CommandQueueExecuteCommandLists) X(CommandQueueSynchronize) X(CommandListCreate)      \
    X(CommandListDestroy) X(CommandListReset) X(CommandListClose)                           \
    X(CommandListAppendMemoryCopy) X(CommandListAppendBarrier) X(MemAllocDevice)            \
    X(MemAllocHost) X(MemFree) X(EventPoolCreate) X(EventPoolDestroy) X(EventCreate)        \
    X(EventDestroy) X(EventHostSynchronize)

static struct {
#define ZE_FIELD(name) ze_pfn##name##_t ze##name;
    ZE_FNS(ZE_FIELD)
#undef ZE_FIELD
} ze;

static int ze_load(void) {
    void *h = lib_open();
    if (!h) return -1;
    void *p;
#define ZE_RESOLVE(name)                                                              \
    if (!(p = lib_sym(h, "ze" #name))) {                                              \
        fprintf(stderr, "  %s: no ze%s\n", LIB_NAME, #name);                          \
        return -1;                                                                    \
    }                                                                                 \
    memcpy(&ze.ze##name, &p, sizeof(p));
    ZE_FNS(ZE_RESOLVE)
#undef ZE_RESOLVE
    return 0;
}

/* ── The device: one context, queue, list and event pool on the VPU ──── */

typedef struct {
    ze_driver_handle_t       drv;
    ze_device_handle_t       dev;
    ze_context_handle_t      ctx;
    ze_command_queue_handle_t q;
    ze_command_list_handle_t list;
    ze_event_pool_handle_t   pool;
    void                    *dev_a, *dev_b, *in, *out;   /* in, out: host memory */
    size_t                   bytes;
    char                     name[ZE_MAX_DEVICE_NAME];
} Npu;

/* The first Level Zero device of type VPU. 0, or -1 when there is none. */
static int npu_find(Npu *n) {
    uint32_t nd = 0;
    ze_driver_handle_t drv[8];
    if (ze.zeInit(0) != ZE_RESULT_SUCCESS) return -1;
    if (ze.zeDriverGet(&nd, NULL) != ZE_RESULT_SUCCESS || nd == 0) return -1;
    if (nd > 8) nd = 8;
    if (ze.zeDriverGet(&nd, drv) != ZE_RESULT_SUCCESS) return -1;
    for (uint32_t i = 0; i < nd; i++) {
        uint32_t nv = 8;
        ze_device_handle_t devs[8];
        if (ze.zeDeviceGet(drv[i], &nv, devs) != ZE_RESULT_SUCCESS) continue;
        for (uint32_t j = 0; j < nv; j++) {
            ze_device_properties_t p;
            memset(&p, 0, sizeof(p));
            p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            if (ze.zeDeviceGetProperties(devs[j], &p) != ZE_RESULT_SUCCESS) continue;
            printf("  L0 device: \"%s\" type %d\n", p.name, (int)p.type);
            if (p.type == ZE_DEVICE_TYPE_VPU && !n->dev) {
                n->drv = drv[i];
                n->dev = devs[j];
                snprintf(n->name, sizeof(n->name), "%s", p.name);
            }
        }
    }
    return n->dev ? 0 : -1;
}

/* Context, async queue, list, two device buffers, two host buffers, and a
 * host-visible event pool. 0, or -1 naming the call that failed. */
static int npu_open(Npu *n, size_t bytes) {
    n->bytes = bytes;
    ze_context_desc_t cd = { ZE_STRUCTURE_TYPE_CONTEXT_DESC, NULL, 0 };
    ze_command_queue_desc_t qd = { ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, NULL, 0, 0, 0,
                                   ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
                                   ZE_COMMAND_QUEUE_PRIORITY_NORMAL };
    ze_command_list_desc_t ld = { ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, NULL, 0, 0 };
    ze_device_mem_alloc_desc_t dd = { ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, NULL, 0, 0 };
    ze_host_mem_alloc_desc_t hd = { ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, NULL, 0 };
    ze_event_pool_desc_t pd = { ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, NULL,
                                ZE_EVENT_POOL_FLAG_HOST_VISIBLE, 1 };
    const char *what = NULL;
    if (ze.zeContextCreate(n->drv, &cd, &n->ctx) != ZE_RESULT_SUCCESS) what = "zeContextCreate";
    else if (ze.zeCommandQueueCreate(n->ctx, n->dev, &qd, &n->q) != ZE_RESULT_SUCCESS)
        what = "zeCommandQueueCreate";
    else if (ze.zeCommandListCreate(n->ctx, n->dev, &ld, &n->list) != ZE_RESULT_SUCCESS)
        what = "zeCommandListCreate";
    else if (ze.zeMemAllocDevice(n->ctx, &dd, bytes, 64, n->dev, &n->dev_a) != ZE_RESULT_SUCCESS ||
             ze.zeMemAllocDevice(n->ctx, &dd, bytes, 64, n->dev, &n->dev_b) != ZE_RESULT_SUCCESS)
        what = "zeMemAllocDevice";
    else if (ze.zeMemAllocHost(n->ctx, &hd, bytes, 64, &n->in) != ZE_RESULT_SUCCESS ||
             ze.zeMemAllocHost(n->ctx, &hd, bytes, 64, &n->out) != ZE_RESULT_SUCCESS)
        what = "zeMemAllocHost";
    else if (ze.zeEventPoolCreate(n->ctx, &pd, 1, &n->dev, &n->pool) != ZE_RESULT_SUCCESS)
        what = "zeEventPoolCreate";
    if (what) fprintf(stderr, "  %s failed\n", what);
    return what ? -1 : 0;
}

static void npu_close(Npu *n) {
    if (n->q) (void)ze.zeCommandQueueSynchronize(n->q, UINT64_MAX);
    if (n->pool) ze.zeEventPoolDestroy(n->pool);
    if (n->out) ze.zeMemFree(n->ctx, n->out);
    if (n->in) ze.zeMemFree(n->ctx, n->in);
    if (n->dev_b) ze.zeMemFree(n->ctx, n->dev_b);
    if (n->dev_a) ze.zeMemFree(n->ctx, n->dev_a);
    if (n->list) ze.zeCommandListDestroy(n->list);
    if (n->q) ze.zeCommandQueueDestroy(n->q);
    if (n->ctx) ze.zeContextDestroy(n->ctx);
}

/* Records and executes one round trip; *ev gets the event the last copy
 * signals. 0, or -1. */
static int npu_submit(Npu *n, ze_event_handle_t *ev) {
    ze_event_desc_t ed = { ZE_STRUCTURE_TYPE_EVENT_DESC, NULL, 0, ZE_EVENT_SCOPE_FLAG_HOST,
                           ZE_EVENT_SCOPE_FLAG_HOST };
    if (ze.zeEventCreate(n->pool, &ed, ev) != ZE_RESULT_SUCCESS) return -1;
    int ok = ze.zeCommandListReset(n->list) == ZE_RESULT_SUCCESS &&
        ze.zeCommandListAppendMemoryCopy(n->list, n->dev_a, n->in, n->bytes, NULL, 0, NULL) ==
            ZE_RESULT_SUCCESS &&
        ze.zeCommandListAppendBarrier(n->list, NULL, 0, NULL) == ZE_RESULT_SUCCESS &&
        ze.zeCommandListAppendMemoryCopy(n->list, n->dev_b, n->dev_a, n->bytes, NULL, 0, NULL) ==
            ZE_RESULT_SUCCESS &&
        ze.zeCommandListAppendBarrier(n->list, NULL, 0, NULL) == ZE_RESULT_SUCCESS &&
        ze.zeCommandListAppendMemoryCopy(n->list, n->out, n->dev_b, n->bytes, *ev, 0, NULL) ==
            ZE_RESULT_SUCCESS &&
        ze.zeCommandListClose(n->list) == ZE_RESULT_SUCCESS &&
        ze.zeCommandQueueExecuteCommandLists(n->q, 1, &n->list, NULL) == ZE_RESULT_SUCCESS;
    if (!ok) ze.zeEventDestroy(*ev);
    return ok ? 0 : -1;
}

/* ── The persistent waiter: ze_event -> xtc_future ───────────────────── */

typedef struct {
    pthread_mutex_t   mu;
    pthread_cond_t    cv;
    pthread_t         th;
    ze_event_handle_t ev;     /* the op to wait for, with prom */
    xtc_promise_t    *prom;
    int               quit;
} Waiter;

/* Waits for each posted event, destroys it, and resolves its promise with
 * XTC_OK or XTC_E_IO. One op at a time, as the engine has one step in
 * flight per device. */
static void *waiter_main(void *arg) {
    Waiter *w = (Waiter *)arg;
    pthread_mutex_lock(&w->mu);
    for (;;) {
        while (!w->prom && !w->quit) pthread_cond_wait(&w->cv, &w->mu);
        if (!w->prom) break;
        ze_event_handle_t ev = w->ev;
        xtc_promise_t *prom = w->prom;
        w->prom = NULL;
        pthread_mutex_unlock(&w->mu);
        int ok = ze.zeEventHostSynchronize(ev, 10ull * 1000 * 1000 * 1000) == ZE_RESULT_SUCCESS;
        ze.zeEventDestroy(ev);
        (void)xtc_promise_set(prom, 0, ok ? XTC_OK : XTC_E_IO);
        pthread_mutex_lock(&w->mu);
    }
    pthread_mutex_unlock(&w->mu);
    return NULL;
}

/* Hands ev to the waiter; *fut resolves when the NPU signalled it. */
static int waiter_post(Waiter *w, ze_event_handle_t ev, xtc_future_t **fut) {
    xtc_promise_t *prom;
    if (xtc_future_new_pair(&prom, fut) != XTC_OK) return -1;
    pthread_mutex_lock(&w->mu);
    w->ev = ev;
    w->prom = prom;
    pthread_cond_signal(&w->cv);
    pthread_mutex_unlock(&w->mu);
    return 0;
}

/* ── Main: open, run iterations, check the bytes came back ───────────── */

static int compare_sorted(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

/* Runs `iters` round trips, each with its own byte pattern in `in` and
 * `out` cleared, waiting on the future. Only the NPU's copy back writes
 * `out`, so a pattern there proves the data made the trip. Fills lat_ns
 * (one per iteration). Returns the number of iterations whose bytes did not
 * come back intact, or -1 on an L0 error. */
static int run(Npu *n, Waiter *w, int iters, int64_t *lat_ns) {
    int bad = 0;
    uint8_t *in = (uint8_t *)n->in, *out = (uint8_t *)n->out;
    for (int it = 0; it < iters; it++) {
        for (size_t i = 0; i < n->bytes; i++) in[i] = (uint8_t)(i * 31u + (unsigned)it);
        memset(out, 0, n->bytes);
        int64_t t0 = xtc_clock_mono();
        ze_event_handle_t ev;
        xtc_future_t *fut;
        if (npu_submit(n, &ev) != 0) return -1;
        if (waiter_post(w, ev, &fut) != 0) return -1;
        intptr_t v = 0;
        int rc = xtc_future_wait(fut, &v, 10LL * 1000 * 1000 * 1000);
        lat_ns[it] = xtc_clock_mono() - t0;
        if (rc != XTC_OK) return -1;
        if (memcmp(in, out, n->bytes) != 0) bad++;
    }
    return bad;
}

int main(int argc, char **argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 200;
    size_t bytes = argc > 2 ? (size_t)atol(argv[2]) : 65536;
    if (iters < 1 || bytes < 1) { fprintf(stderr, "usage: npu_roundtrip [iters] [bytes]\n"); return 2; }
    if (ze_load() != 0) {
        printf("SKIP: %s not loadable (no Level Zero runtime)\n", LIB_NAME);
        return 77;
    }
    Npu n;
    memset(&n, 0, sizeof(n));
    if (npu_find(&n) != 0) { printf("SKIP: no Level Zero device of type VPU\n"); return 77; }
    printf("  NPU: %s\n", n.name);
    if (npu_open(&n, bytes) != 0) { npu_close(&n); printf("FAIL: open\n"); return 1; }
    Waiter w;
    memset(&w, 0, sizeof(w));
    pthread_mutex_init(&w.mu, NULL);
    pthread_cond_init(&w.cv, NULL);
    if (pthread_create(&w.th, NULL, waiter_main, &w) != 0) { npu_close(&n); return 1; }
    int64_t *lat = (int64_t *)calloc((size_t)iters, sizeof(int64_t));
    int bad = lat ? run(&n, &w, iters, lat) : -1;
    pthread_mutex_lock(&w.mu);
    w.quit = 1;
    pthread_cond_signal(&w.cv);
    pthread_mutex_unlock(&w.mu);
    pthread_join(w.th, NULL);
    npu_close(&n);
    if (bad < 0) { printf("FAIL: a Level Zero call failed during the round trips\n"); free(lat); return 1; }
    qsort(lat, (size_t)iters, sizeof(int64_t), compare_sorted);
    printf("%s: %d round trips of %zu bytes host->NPU->NPU->host through a persistent waiter "
           "and xtc_future; %d with wrong bytes\n", bad ? "FAIL" : "PASS", iters, bytes, bad);
    printf("  latency per round trip: p50 %.1f us, p90 %.1f us, max %.1f us\n",
           (double)lat[iters / 2] / 1e3, (double)lat[(iters * 9) / 10] / 1e3,
           (double)lat[iters - 1] / 1e3);
    free(lat);
    return bad ? 1 : 0;
}
