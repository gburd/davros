/*
 * tests/modules/nccl_fake.c: a stand-in libnccl.so.2 for test_cu_nccl
 * (cuda/cu_nccl.c loads NCCL with dlopen). Built once per FAKE_NCCL kind:
 *   ok:     every entry point cu_nccl.c resolves, version 2.28.9;
 *   old:    the same at version 2.8.4 (below CU_NCCL_MIN_VERSION);
 *   noabort: no ncclCommAbort;
 *   fail:   ncclCommInitAll fails.
 * Each call is counted in the environment-free counters below, which the
 * test reads through fake_nccl_counts().
 */
#include <stddef.h>

#define FAKE_ok      0
#define FAKE_old     1
#define FAKE_noabort 2
#define FAKE_fail    3

static int n_init, n_reduce, n_destroy, n_abort;

int fake_nccl_counts(int out[4]) {
    out[0] = n_init;
    out[1] = n_reduce;
    out[2] = n_destroy;
    out[3] = n_abort;
    return 0;
}

int ncclCommInitAll(void **comms, int n, const int *devs) {
    (void)devs;
    n_init++;
    if (FAKE_NCCL == FAKE_fail) return 3;
    for (int i = 0; i < n; i++) comms[i] = (void *)(size_t)(0x100 + i);
    return 0;
}

int ncclAllReduce(const void *s, void *r, size_t c, int t, int o, void *comm, void *st) {
    (void)s; (void)r; (void)c; (void)t; (void)o; (void)comm; (void)st;
    n_reduce++;
    return 0;
}

int ncclCommDestroy(void *comm) {
    (void)comm;
    n_destroy++;
    return 0;
}

#if FAKE_NCCL != FAKE_noabort
int ncclCommAbort(void *comm) {
    (void)comm;
    n_abort++;
    return 0;
}
#endif

int ncclGetVersion(int *v) {
    *v = FAKE_NCCL == FAKE_old ? 2804 : 22809;
    return 0;
}

const char *ncclGetErrorString(int r) { return r == 3 ? "internal error (fake)" : "?"; }
int ncclGroupStart(void) { return 0; }
int ncclGroupEnd(void) { return 0; }
