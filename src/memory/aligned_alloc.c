/* _DEFAULT_SOURCE for madvise()/MADV_DONTNEED under strict -std=c99 on Linux. */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "memory/aligned_alloc.h"
#include <stdlib.h>
#include <string.h>

/* Returns non-zero if alignment is a power of two and >= sizeof(void*).
 * posix_memalign returns EINVAL for invalid alignments; we validate here
 * to surface the error early rather than silently returning NULL (FM-004). */
static int alignment_valid(size_t alignment) {
    return alignment >= sizeof(void *) && (alignment & (alignment - 1)) == 0;
}

#if !defined(__linux__)
#include <pthread.h>
#include <stdint.h>
#if TN_WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#endif

/* Off Linux a zeroed buffer of LAZY_MIN_BYTES or more is a mapping of its
 * own: zero-filled anonymous memory, of which no page is committed until
 * it is written, as zero_lazily() leaves a buffer on Linux. A memset
 * committed all of it: a --parallel server's two contexts of KV, zeroed at
 * start-up, pushed a model that fit out of memory (FreeBSD, a 7.7 GiB
 * model, 15.3 GiB free: ready in 61 to 101 s with the file read again; in
 * 1.6 s this way). tn_aligned_free() has to unmap such a buffer, so g_lazy
 * records each with its size.
 * NB: Windows charges the whole buffer against the commit limit at the
 * call, written or not, as its heap does for a block of this size, and
 * illumos reserves swap for it at the call (MAP_ANON without
 * MAP_NORESERVE). */
#define LAZY_MIN_BYTES ((size_t)1 << 20)
/* A mapping starts on a page boundary: 4 KiB or more on every platform. */
#define LAZY_ALIGN ((size_t)4096)

typedef struct { void *p; size_t n; } LazyBuf;
static pthread_mutex_t g_lazy_mu = PTHREAD_MUTEX_INITIALIZER;
static LazyBuf *g_lazy;
static size_t g_lazy_n, g_lazy_cap;

static void lazy_unmap(void *p, size_t n) {
#if TN_WIN32
    (void)n;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    munmap(p, n);
#endif
}

/* n bytes of zero-filled anonymous memory recorded in g_lazy, or NULL. */
static void *lazy_zeroed(size_t n) {
#if TN_WIN32
    void *p = VirtualAlloc(NULL, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p) return NULL;
#else
    void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) return NULL;
#endif
    pthread_mutex_lock(&g_lazy_mu);
    if (g_lazy_n == g_lazy_cap) {
        const size_t cap = g_lazy_cap ? g_lazy_cap * 2 : 64;
        LazyBuf *t = (LazyBuf *)realloc(g_lazy, cap * sizeof(*t));
        if (!t) {
            pthread_mutex_unlock(&g_lazy_mu);
            lazy_unmap(p, n);
            return NULL;
        }
        g_lazy = t;
        g_lazy_cap = cap;
    }
    g_lazy[g_lazy_n].p = p;
    g_lazy[g_lazy_n++].n = n;
    pthread_mutex_unlock(&g_lazy_mu);
    return p;
}

/* Unmaps ptr when it is one of g_lazy's buffers; otherwise returns 0 and
 * the caller frees it. A pointer that is not page-aligned costs the test
 * of its low bits; a page-aligned one the mutex and a scan of the table,
 * which holds two entries per run state or KV pool (more for a model with
 * a cache per layer). Decode does not see it: bench_pp tg64, SmolLM2-1.7B
 * Q8_0 on FreeBSD, 42.85 tok/s before, 42.85 after, 42.90 for a second
 * build of before. */
static int lazy_free(void *ptr) {
    if (!ptr || ((uintptr_t)ptr & (LAZY_ALIGN - 1)) != 0) return 0;
    size_t n = 0;
    int found = 0;
    pthread_mutex_lock(&g_lazy_mu);
    for (size_t i = 0; i < g_lazy_n; i++) {
        if (g_lazy[i].p != ptr) continue;
        n = g_lazy[i].n;
        g_lazy[i] = g_lazy[--g_lazy_n];
        found = 1;
        break;
    }
    pthread_mutex_unlock(&g_lazy_mu);
    if (found) lazy_unmap(ptr, n);
    return found;
}
#endif

#if TN_POSIX

void *tn_aligned_alloc(size_t size, size_t alignment) {
    if (size == 0 || !alignment_valid(alignment)) return NULL;
    if (size > (size_t)-1 - alignment) return NULL;
    void *ptr = NULL;
    int ret = posix_memalign(&ptr, alignment, size);
    return (ret == 0) ? ptr : NULL;
}

void tn_aligned_free(void *ptr) {
#if !defined(__linux__)
    if (lazy_free(ptr)) return;
#endif
    free(ptr);  /* posix_memalign pointers are free()-compatible */
}

#elif TN_WIN32
#include <malloc.h>

void *tn_aligned_alloc(size_t size, size_t alignment) {
    if (size == 0 || !alignment_valid(alignment)) return NULL;
    if (size > (size_t)-1 - alignment) return NULL;
    return _aligned_malloc(size, alignment);
}

void tn_aligned_free(void *ptr) {
    if (lazy_free(ptr)) return;
    _aligned_free(ptr);  /* MUST use _aligned_free, not free() */
}

#endif

#if defined(__linux__)
#include <stdint.h>
#include <sys/mman.h>
#include <unistd.h>

/* Large buffers: zero the whole pages inside [p, p+n) with MADV_DONTNEED
 * (private anonymous memory reads back as zero-fill-on-demand) and memset
 * only the partial head/tail pages. An explicit memset of the whole buffer
 * committed every page up front: a 135M model's 8192-token F32 KV cache
 * cost ~5 s of startup and its full size in RSS before a single token was
 * generated (2026-10-19, head-to-head sweep). Returns 0 if it did nothing. */
static int zero_lazily(void *p, size_t n) {
    long pg = sysconf(_SC_PAGESIZE);
    if (pg <= 0 || n < (size_t)pg * 16) return 0;
    uintptr_t a = (uintptr_t)p, e = a + n;
    uintptr_t lo = (a + (uintptr_t)pg - 1) & ~((uintptr_t)pg - 1);
    uintptr_t hi = e & ~((uintptr_t)pg - 1);
    if (hi <= lo || madvise((void *)lo, hi - lo, MADV_DONTNEED) != 0) return 0;
    memset(p, 0, lo - a);
    memset((void *)hi, 0, e - hi);
    return 1;
}
#endif

void *tn_aligned_calloc(size_t count, size_t elem_size, size_t alignment) {
    size_t total = count * elem_size;
    if (total == 0) return NULL;
    /* overflow check */
    if (elem_size != 0 && total / elem_size != count) return NULL;
#if !defined(__linux__)
    if (total >= LAZY_MIN_BYTES && alignment_valid(alignment) && alignment <= LAZY_ALIGN) {
        /* A refused mapping leaves the heap to try, and to fail as before. */
        void *lazy = lazy_zeroed(total);
        if (lazy) return lazy;
    }
#endif
    void *ptr = tn_aligned_alloc(total, alignment);
    if (ptr) {
#if defined(__linux__)
        if (!zero_lazily(ptr, total))
#endif
            memset(ptr, 0, total);
    }
    return ptr;
}

int tn_mem_release(void *p, size_t n) {
    if (!p || n == 0) return 0;
#if defined(__linux__)
    long pg = sysconf(_SC_PAGESIZE);
    if (pg <= 0) return 0;
    uintptr_t a = (uintptr_t)p, e = a + n;
    uintptr_t lo = (a + (uintptr_t)pg - 1) & ~((uintptr_t)pg - 1);
    uintptr_t hi = e & ~((uintptr_t)pg - 1);
    return hi > lo && madvise((void *)lo, hi - lo, MADV_DONTNEED) == 0;
#else
    return 0;
#endif
}

void tn_mem_commit(void *p, size_t n) {
    if (!p || n == 0) return;
#if defined(__linux__) && defined(MADV_POPULATE_WRITE)
    {
        long pg = sysconf(_SC_PAGESIZE);
        if (pg > 0) {
            uintptr_t a = (uintptr_t)p & ~((uintptr_t)pg - 1);
            uintptr_t e = ((uintptr_t)p + n + (uintptr_t)pg - 1) & ~((uintptr_t)pg - 1);
            if (madvise((void *)a, e - a, MADV_POPULATE_WRITE) == 0) return;
        }   /* EINVAL on kernels < 5.14: fall through to touching */
    }
#endif
    volatile unsigned char *b = (volatile unsigned char *)p;
    for (size_t i = 0; i < n; i += 4096) b[i] = b[i];
    b[n - 1] = b[n - 1];
}
