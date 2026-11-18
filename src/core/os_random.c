/*
 * core/os_random.c — see core/os_random.h.
 */
#include "core/os_random.h"
#include "core/platform.h"

#if TN_WIN32
#include <windows.h>
#include <bcrypt.h>   /* CMakeLists.txt links bcrypt on Windows */

int tn_os_random(void *buf, size_t n) {
    /* BCryptGenRandom takes a ULONG count: draw in chunks that fit one. */
    unsigned char *p = (unsigned char *)buf;
    while (n > 0) {
        ULONG k = n > 0x10000000u ? 0x10000000u : (ULONG)n;
        if (!BCRYPT_SUCCESS(BCryptGenRandom(NULL, p, k, BCRYPT_USE_SYSTEM_PREFERRED_RNG))) return -1;
        p += k;
        n -= k;
    }
    return 0;
}

#elif defined(__linux__)
#include <errno.h>
#include <sys/random.h>

int tn_os_random(void *buf, size_t n) {
    /* getrandom needs no file descriptor (works in a chroot) and blocks
     * only until the kernel pool is first initialised, early in boot. */
    unsigned char *p = (unsigned char *)buf;
    while (n > 0) {
        ssize_t k = getrandom(p, n, 0);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return -1;
        p += k;
        n -= (size_t)k;
    }
    return 0;
}

#else
#include <stdio.h>

int tn_os_random(void *buf, size_t n) {
    FILE *f = fopen("/dev/urandom", "rb");
    if (!f) return -1;
    size_t got = fread(buf, 1, n, f);
    fclose(f);
    return got == n ? 0 : -1;
}
#endif
