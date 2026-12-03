/*
 * cuda/cu_nccl.c: NCCL loaded with dlopen for the tensor-parallel
 * all-reduce (see cuda/cu_nccl.h).
 */

#include "cuda/cu_nccl.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

int cu_nccl_same_kernel_rows(int ranks, int rows, int lim) { return ranks > 2 ? rows : lim; }

#if defined(_WIN32)
/* No NCCL on Windows: every group falls back to the mapped-host path. */
CuNcclGroup *cu_nccl_group_create(const int *dev, int n, const char **why) {
    (void)dev;
    (void)n;
    *why = "NCCL is not available on Windows";
    return NULL;
}
void cu_nccl_group_free(CuNcclGroup *g) { (void)g; }
int cu_nccl_allreduce(CuNcclGroup *g, int rank, float *buf, size_t count, void *stream) {
    (void)g; (void)rank; (void)buf; (void)count; (void)stream;
    return -1;
}
int cu_nccl_version(const CuNcclGroup *g) { (void)g; return 0; }
int cu_nccl_abort(CuNcclGroup *g) { (void)g; return -1; }
int cu_nccl_allreduce_all(CuNcclGroup *g, float *const *buf, size_t count, void *const *stream) {
    (void)g; (void)buf; (void)count; (void)stream;
    return -1;
}
#else

#include <dlfcn.h>

/* NCCL's types and values for what is used (nccl.h, stable since 2.0). */
typedef struct ncclComm *ncclComm_t;
enum { NCCL_SUCCESS = 0, NCCL_FLOAT32 = 7, NCCL_SUM = 0 };
typedef int (*NcclInitAll)(ncclComm_t *comms, int n, const int *devs);
typedef int (*NcclAllReduce)(const void *send, void *recv, size_t count, int type, int op,
                             ncclComm_t comm, void *stream);
typedef int (*NcclDestroy)(ncclComm_t comm);
typedef int (*NcclAbort)(ncclComm_t comm);
typedef int (*NcclVersion)(int *version);
typedef const char *(*NcclErrStr)(int result);
typedef int (*NcclGroup)(void);

/* dlsym's object pointer as a function pointer (POSIX allows it; ISO C
 * does not say, so through memcpy as backend.c does). */
#define SYM(lib, name, out) \
    do { \
        void *s_ = dlsym((lib), (name)); \
        memcpy(&(out), &s_, sizeof(out)); \
    } while (0)

#define CU_NCCL_MAX 8

struct CuNcclGroup {
    void         *lib;
    int           n, version;
    ncclComm_t    comm[CU_NCCL_MAX];
    NcclAllReduce all_reduce;
    NcclDestroy   destroy;
    NcclAbort     abort;
    NcclGroup     group_start, group_end;
};

/* The library handle (opened once per group; dlopen counts references),
 * or NULL with *why. */
static void *open_lib(const char **why) {
    const char *off = getenv("DAVROS_NCCL");
    if (off && strcmp(off, "0") == 0) {
        *why = NULL;   /* not wanted: nothing to report */
        return NULL;
    }
    const char *name = getenv("DAVROS_NCCL_LIB");
    void *h = dlopen(name && *name ? name : "libnccl.so.2", RTLD_NOW | RTLD_LOCAL);
    if (!h) *why = "libnccl.so.2 is not on the library path";
    return h;
}

CuNcclGroup *cu_nccl_group_create(const int *dev, int n, const char **why) {
    *why = "a group of 2 to 8 GPUs";
    if (n < 2 || n > CU_NCCL_MAX) return NULL;
    void *h = open_lib(why);
    if (!h) return NULL;
    CuNcclGroup *g = (CuNcclGroup *)calloc(1, sizeof(*g));
    NcclInitAll init = NULL;
    NcclVersion ver = NULL;
    NcclErrStr estr = NULL;
    SYM(h, "ncclCommInitAll", init);
    SYM(h, "ncclGetVersion", ver);
    SYM(h, "ncclGetErrorString", estr);
    if (!g || !init) {
        *why = !g ? "out of memory" : "the library has no ncclCommInitAll";
        free(g);
        dlclose(h);
        return NULL;
    }
    g->lib = h;
    g->n = n;
    SYM(h, "ncclAllReduce", g->all_reduce);
    SYM(h, "ncclCommDestroy", g->destroy);
    SYM(h, "ncclGroupStart", g->group_start);
    SYM(h, "ncclGroupEnd", g->group_end);
    SYM(h, "ncclCommAbort", g->abort);
    if (ver) (void)ver(&g->version);
    /* Under NCCL_LAUNCH_MODE=GROUP each comm's launch waits at an
     * intra-node barrier for every local rank, which one thread issuing
     * the ranks' calls one after another never reaches (review F9). */
    const char *mode = getenv("NCCL_LAUNCH_MODE");
    const char *refuse = !g->all_reduce || !g->destroy || !g->abort || !g->group_start ||
                                 !g->group_end
                             ? "libnccl.so.2 lacks ncclAllReduce, ncclCommDestroy, ncclCommAbort "
                               "or ncclGroupStart/End"
                         : g->version < CU_NCCL_MIN_VERSION
                             ? "NCCL older than 2.9 (no CUDA graph capture)"
                         : mode && strcasecmp(mode, "GROUP") == 0
                             ? "NCCL_LAUNCH_MODE=GROUP (one thread drives every rank)"
                             : NULL;
    if (refuse) {
        *why = refuse;
        cu_nccl_group_free(g);
        return NULL;
    }
    /* One thread drives every rank, and NCCL by default connects the ranks
     * at their first collective, which needs every rank at once: with the
     * ranks' calls issued one after another that first call hangs. So
     * connect at init (a process-wide NCCL setting; a value already set
     * wins). */
    setenv("NCCL_RUNTIME_CONNECT", "0", 0);
    int rc = init(g->comm, n, dev);
    if (rc != NCCL_SUCCESS) {
        static char msg[160];
        snprintf(msg, sizeof(msg), "ncclCommInitAll failed: %s", estr ? estr(rc) : "error");
        *why = msg;
        memset(g->comm, 0, sizeof(g->comm));
        cu_nccl_group_free(g);
        return NULL;
    }
    *why = NULL;
    return g;
}

void cu_nccl_group_free(CuNcclGroup *g) {
    if (!g) return;
    for (int r = 0; r < g->n; r++)
        if (g->comm[r]) (void)g->destroy(g->comm[r]);
    dlclose(g->lib);
    free(g);
}

int cu_nccl_allreduce(CuNcclGroup *g, int rank, float *buf, size_t count, void *stream) {
    if (!g || rank < 0 || rank >= g->n) return -1;
    return g->all_reduce(buf, buf, count, NCCL_FLOAT32, NCCL_SUM, g->comm[rank], stream) ==
                   NCCL_SUCCESS
               ? 0
               : -1;
}

int cu_nccl_version(const CuNcclGroup *g) { return g ? g->version : 0; }

int cu_nccl_abort(CuNcclGroup *g) {
    if (!g) return -1;
    /* Every rank's comm, one after another: each sets its abort flag at
     * once, and the last call reclaims them all (NCCL's commReclaim). */
    int ok = 1;
    for (int r = 0; r < g->n; r++) {
        if (g->comm[r]) ok &= g->abort(g->comm[r]) == NCCL_SUCCESS;
        g->comm[r] = NULL;
    }
    return ok ? 0 : -1;
}

int cu_nccl_allreduce_all(CuNcclGroup *g, float *const *buf, size_t count, void *const *stream) {
    if (!g || g->group_start() != NCCL_SUCCESS) return -1;
    int ok = 1;
    for (int r = 0; r < g->n; r++) ok &= cu_nccl_allreduce(g, r, buf[r], count, stream[r]) == 0;
    return g->group_end() == NCCL_SUCCESS && ok ? 0 : -1;
}

#endif
