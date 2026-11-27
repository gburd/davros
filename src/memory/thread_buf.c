/*
 * memory/thread_buf.c — see memory/thread_buf.h.
 */
#include "memory/thread_buf.h"
#include "memory/aligned_alloc.h"

/* What the thread-exit hook frees: one record per registered buffer, on a
 * heap list whose head is the thread's value for g_key. The hook never
 * reads a TnThreadBuf: on macOS a _Thread_local lives in storage dyld
 * frees in its own key destructor, which can run before this one. NB: a
 * thread's buffers dangle once it has run the hook, so nothing may call
 * tn_thread_buf() from a thread-exit destructor. */
struct TnThreadBufNode {
    void                   *p;
    struct TnThreadBufNode *next;
};

#if TN_POSIX
#include <pthread.h>
#include <stdlib.h>

static pthread_key_t  g_key;
static pthread_once_t g_key_once = PTHREAD_ONCE_INIT;
static int            g_key_ok;

static void free_thread_bufs(void *head) {
    for (struct TnThreadBufNode *n = (struct TnThreadBufNode *)head; n; ) {
        struct TnThreadBufNode *next = n->next;
        tn_aligned_free(n->p);
        free(n);
        n = next;
    }
}

static void make_key(void) {
    g_key_ok = pthread_key_create(&g_key, free_thread_bufs) == 0;
}

/* Puts b on this thread's list. Without a key or a record the buffer is
 * not freed at thread exit, as a static's never was, and the next growth
 * tries again. */
static void register_buf(TnThreadBuf *b) {
    (void)pthread_once(&g_key_once, make_key);
    if (!g_key_ok) return;
    struct TnThreadBufNode *n = (struct TnThreadBufNode *)malloc(sizeof(*n));
    if (!n) return;
    n->p = b->p;
    n->next = (struct TnThreadBufNode *)pthread_getspecific(g_key);
    if (pthread_setspecific(g_key, n) != 0) {
        free(n);
        return;
    }
    b->node = n;
}
#else
/* shortcut: no thread-exit hook off POSIX (the thread pool is POSIX-only
 * too), so an exiting thread's buffers are not freed. Add a FlsAlloc
 * callback when a Windows build runs device threads. */
static void register_buf(TnThreadBuf *b) { (void)b; }
#endif

void *tn_thread_buf(TnThreadBuf *b, size_t bytes) {
    if (bytes == 0) return NULL;
    if (b->cap >= bytes) return b->p;
    void *p = tn_aligned_alloc(bytes, TN_SIMD_ALIGN);
    if (!p) return NULL;
    tn_aligned_free(b->p);
    b->p = p;
    b->cap = bytes;
    if (b->node) b->node->p = p;
    else register_buf(b);
    return p;
}
