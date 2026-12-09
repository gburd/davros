/*
 * tests/test_cu_nccl.c: cuda/cu_nccl.c without a GPU (review w8-place-2,
 * F1, F2, F9, F11), against stand-in libraries (tests/modules/nccl_fake.c,
 * built as build/tests/libnccl-fake-<kind>.so next to this binary).
 *
 * Checked: same_kernel_rows under NCCL keeps the ranks' limit at 2 ranks
 * and drops to the step's own rows from 3 (NCCL's ring reduces an element
 * in an order that follows the step's size); a library below NCCL 2.9, one
 * without ncclCommAbort, and NCCL_LAUNCH_MODE=GROUP are refused with a
 * reason, as is an init that fails; a full library makes the group, and
 * cu_nccl_abort aborts every rank's comm once, after which freeing the
 * group destroys none (they are gone).
 */
#include "test_harness.h"
#include "cuda/cu_nccl.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
/* No NCCL on Windows (cu_nccl.c's stub): nothing to check. */
int main(void) {
    printf("  (Windows: no NCCL) skipped\n");
    return 0;
}
#else
#include <dlfcn.h>

/* The directory of this binary (the fakes sit beside it) into buf, from
 * argv0: make's loop and ctest both run the test by its path, so this needs
 * no per-platform lookup (FreeBSD has no /proc/self/exe). A bare name falls
 * back to make's build/tests. */
static void self_dir(char *buf, size_t cap, const char *argv0) {
    snprintf(buf, cap, "build/tests");
    const char *slash = argv0 ? strrchr(argv0, '/') : NULL;
    if (!slash) return;
    snprintf(buf, cap, "%.*s", (int)(slash - argv0), argv0);
}

static const char *g_argv0;

/* A group over 3 fake devices from the fake library `kind`, or NULL with
 * *why. */
static CuNcclGroup *make(const char *kind, const char **why, char *lib, size_t cap) {
    char dir[1024];
    self_dir(dir, sizeof(dir), g_argv0);
    snprintf(lib, cap, "%s/libnccl-fake-%s.so", dir, kind);
    setenv("DAVROS_NCCL_LIB", lib, 1);
    const int dev[3] = { 0, 1, 2 };
    return cu_nccl_group_create(dev, 3, why);
}

/* The fake's call counters through h (the test's own handle, which keeps
 * the library and its counters loaded past the group's dlclose): init,
 * all-reduce, destroy, abort. */
static void counts(void *h, int out[4]) {
    memset(out, 0, 4 * sizeof(int));
    int (*fn)(int *) = NULL;
    void *s = h ? dlsym(h, "fake_nccl_counts") : NULL;
    memcpy(&fn, &s, sizeof(fn));
    if (fn) fn(out);
}

static void cap_rows(void) {
    TEST_ASSERT(cu_nccl_same_kernel_rows(2, 1, 16) == 16, "NCCL over 2 ranks: the ranks' limit");
    TEST_ASSERT(cu_nccl_same_kernel_rows(3, 1, 16) == 1, "NCCL over 3 ranks: the step's rows");
    TEST_ASSERT(cu_nccl_same_kernel_rows(4, 5, 16) == 5, "NCCL over 4 ranks: the step's rows");
}

static void refusals(void) {
    char lib[1200];
    const char *why = NULL;
    TEST_ASSERT(make("old", &why, lib, sizeof(lib)) == NULL && why && strstr(why, "2.9"),
                "NCCL 2.8 is refused, the reason names 2.9");
    TEST_ASSERT(make("noabort", &why, lib, sizeof(lib)) == NULL && why &&
                    strstr(why, "ncclCommAbort"),
                "a library without ncclCommAbort is refused");
    TEST_ASSERT(make("fail", &why, lib, sizeof(lib)) == NULL && why && strstr(why, "fake"),
                "a failing init is refused with NCCL's reason");
    setenv("NCCL_LAUNCH_MODE", "group", 1);
    TEST_ASSERT(make("ok", &why, lib, sizeof(lib)) == NULL && why && strstr(why, "GROUP"),
                "NCCL_LAUNCH_MODE=group is refused");
    unsetenv("NCCL_LAUNCH_MODE");
}

static void abort_all(void) {
    char lib[1200];
    const char *why = "unset";
    CuNcclGroup *g = make("ok", &why, lib, sizeof(lib));
    TEST_ASSERT(g != NULL && why == NULL, "a full library at 2.28.9 makes the group");
    if (!g) return;
    void *h = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
    int c[4];
    TEST_ASSERT(cu_nccl_abort(g) == 0, "cu_nccl_abort succeeds");
    counts(h, c);
    TEST_ASSERT(c[0] == 1 && c[3] == 3, "every rank's comm aborted once");
    cu_nccl_group_free(g);
    counts(h, c);
    printf("  fake counts: init %d, all-reduce %d, destroy %d, abort %d\n", c[0], c[1], c[2], c[3]);
    TEST_ASSERT(c[2] == 0 && c[3] == 3, "freeing an aborted group destroys no comm");
    if (h) dlclose(h);
}

int main(int argc, char **argv) {
    g_argv0 = argc > 0 ? argv[0] : NULL;
    RUN_TEST(cap_rows);
    RUN_TEST(refusals);
    RUN_TEST(abort_all);
    TEST_SUMMARY();
}
#endif
