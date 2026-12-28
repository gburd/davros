#ifndef TN_TEST_RSS_H
#define TN_TEST_RSS_H

/* tn_test_rss_kib(): this process's resident set in KiB, file pages
 * included; -1 where the tests have no way to read it (macOS). Include it
 * after the test's own system headers. */
#include <stdio.h>
#if defined(__linux__)
#include <unistd.h>
#elif defined(__FreeBSD__)
#include <sys/types.h>
#include <sys/sysctl.h>
#include <sys/user.h>
#include <unistd.h>
#elif defined(__sun)
#include <procfs.h>
#elif defined(_WIN32)
#define PSAPI_VERSION 2   /* GetProcessMemoryInfo from kernel32 */
#include <windows.h>
#include <psapi.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
static long tn_test_rss_kib(void) __attribute__((unused));
#endif
static long tn_test_rss_kib(void) {
#if defined(__linux__)
    long size = 0, res = -1;
    FILE *f = fopen("/proc/self/statm", "r");
    if (f) {
        if (fscanf(f, "%ld %ld", &size, &res) != 2) res = -1;
        fclose(f);
    }
    return res < 0 ? -1 : res * (sysconf(_SC_PAGESIZE) / 1024);
#elif defined(__FreeBSD__)
    int mib[4] = { CTL_KERN, KERN_PROC, KERN_PROC_PID, (int)getpid() };
    struct kinfo_proc kp;
    size_t len = sizeof(kp);
    if (sysctl(mib, 4, &kp, &len, NULL, 0) != 0) return -1;
    return (long)kp.ki_rssize * (sysconf(_SC_PAGESIZE) / 1024);
#elif defined(__sun)
    psinfo_t ps;
    long res = -1;
    FILE *f = fopen("/proc/self/psinfo", "r");
    if (f) {
        if (fread(&ps, sizeof(ps), 1, f) == 1) res = (long)ps.pr_rssize;
        fclose(f);
    }
    return res;
#elif defined(_WIN32)
    PROCESS_MEMORY_COUNTERS m;
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &m, sizeof(m))) return -1;
    return (long)(m.WorkingSetSize / 1024);
#else
    return -1;
#endif
}

#endif
