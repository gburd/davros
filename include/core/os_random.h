#ifndef TN_OS_RANDOM_H
#define TN_OS_RANDOM_H

/*
 * core/os_random — bytes from the operating system's cryptographic random
 * source (2026-11-18), for ids a client must not be able to guess (the
 * stored /v1/responses conversations). Linux: getrandom(2); other POSIX
 * systems: /dev/urandom; Windows: BCryptGenRandom.
 */

#include <stddef.h>

/* Fills buf with n random bytes. Returns 0, or -1 when the source cannot be
 * read (buf is then unspecified and must not be used). */
int tn_os_random(void *buf, size_t n);

#endif /* TN_OS_RANDOM_H */
