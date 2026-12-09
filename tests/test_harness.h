#ifndef TN_TEST_HARNESS_H
#define TN_TEST_HARNESS_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "core/compat.h"   /* setenv, mkdtemp, ... on MSVC */
#include <xtc.h>
#include <xtc_fs.h>

/* Not every test TU uses all three counters (e.g. audit-style files with
 * their own custom pass/fail output) — marked unused since this header
 * provides them unconditionally for any file that wants TEST_ASSERT/
 * RUN_TEST/TEST_SUMMARY, not because a real caller ever ignores them. */
#if defined(__GNUC__) || defined(__clang__)
#define TN_TEST_UNUSED __attribute__((unused))
#else
#define TN_TEST_UNUSED   /* MSVC does not warn about unused statics */
#endif
static int tn_tests_run TN_TEST_UNUSED = 0;
static int tn_tests_passed TN_TEST_UNUSED = 0;
static int tn_tests_failed TN_TEST_UNUSED = 0;

/* tn_test_tmp("x.bin"): a path for a scratch file in the temporary
 * directory ($TMPDIR, else /tmp; %TEMP% on Windows, which has no /tmp).
 * The result lives in one of four rotating static buffers, so a test can
 * hold a few such paths at once. */
static const char *tn_test_tmp(const char *name) TN_TEST_UNUSED;
static const char *tn_test_tmp(const char *name) {
    static char bufs[4][512];
    static int next;
    char *b = bufs[next++ & 3];
#if defined(_WIN32)
    const char *d = getenv("TEMP");
#else
    const char *d = getenv("TMPDIR");
#endif
    snprintf(b, sizeof(bufs[0]), "%s/%s", d && *d ? d : "/tmp", name);
    return b;
}

/* tn_test_rmtree(dir): removes a scratch directory a test made and
 * everything under it (xtc_fs, so it works where there is no rm(1)).
 * Returns 0, or -1 when something could not be removed. */
static int tn_test_rmtree(const char *dir) TN_TEST_UNUSED;
static int tn_test_rmtree(const char *dir) {
    xtc_fs_dir_t *d = NULL;
    if (xtc_fs_dir_open(dir, &d) != XTC_OK) return xtc_fs_unlink(dir) == XTC_OK ? 0 : -1;
    int rc = 0;
    const char *name = NULL;
    while (xtc_fs_dir_next(d, &name) == XTC_OK && name) {
        char p[1024];
        snprintf(p, sizeof(p), "%s/%s", dir, name);
        xtc_fs_stat_t st = XTC_FS_STAT_INIT;
        if (xtc_fs_stat(p, &st) == XTC_OK && st.is_dir) rc |= tn_test_rmtree(p);
        else if (xtc_fs_unlink(p) != XTC_OK) rc = -1;
    }
    xtc_fs_dir_close(d);
    return xtc_fs_rmdir(dir) == XTC_OK && rc == 0 ? 0 : -1;
}

#define TEST_ASSERT(cond, msg) do { \
    tn_tests_run++; \
    if (!(cond)) { \
        printf("  FAIL: %s (line %d): %s\n", __func__, __LINE__, (msg)); \
        tn_tests_failed++; \
    } else { \
        tn_tests_passed++; \
    } \
} while(0)

#define TEST_ASSERT_EQ(a, b, msg) \
    TEST_ASSERT((a) == (b), msg)

#define TEST_ASSERT_FLOAT_EQ(a, b, eps, msg) \
    TEST_ASSERT(fabsf((float)(a) - (float)(b)) < (eps), msg)

#define RUN_TEST(fn) do { \
    printf("Running %s...\n", #fn); \
    fn(); \
} while(0)

#define TEST_SUMMARY() do { \
    printf("\n=== %d/%d tests passed", tn_tests_passed, tn_tests_run); \
    if (tn_tests_failed > 0) printf(", %d FAILED", tn_tests_failed); \
    printf(" ===\n"); \
    return tn_tests_failed > 0 ? 1 : 0; \
} while(0)

#endif /* TN_TEST_HARNESS_H */
