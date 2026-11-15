/*
 * memory/thread_buf.c — see memory/thread_buf.h.
 */
#include "memory/thread_buf.h"
#include "memory/aligned_alloc.h"

#if TN_POSIX
#include <pthread.h>

/* Each thread's registered buffers form a list whose head is this thread's
 * value for g_key; the key's destructor frees them at thread exit. The
 * buffers live in the exiting thread's own TLS, which is still mapped while
 * key destructors run. */
static pthread_key_t  g_key;
static pthread_once_t g_key_once = PTHREAD_ONCE_INIT;
static int            g_key_ok;
static TN_THREAD_LOCAL TnThreadBuf *t_head;

static void free_thread_bufs(void *head) {
    for (TnThreadBuf *b = (TnThreadBuf *)head; b; ) {
        TnThreadBuf *next = b->next;
        tn_aligned_free(b->p);
        b->p = NULL;
        b->cap = 0;
        b->next = NULL;
        b->registered = 0;
        b = next;
    }
    t_head = NULL;
}

static void make_key(void) {
    g_key_ok = pthread_key_create(&g_key, free_thread_bufs) == 0;
}

/* Puts b on this thread's list. Without a key (pthread_key_create failed)
 * the buffer is never freed, as a static's never was. */
static void register_buf(TnThreadBuf *b) {
    (void)pthread_once(&g_key_once, make_key);
    if (!g_key_ok) return;
    b->next = t_head;
    t_head = b;
    b->registered = 1;
    (void)pthread_setspecific(g_key, t_head);
}
#else
/* shortcut: no thread-exit hook off POSIX (the thread pool is POSIX-only
 * too), so an exiting thread's buffers are not freed. Add a FlsAlloc
 * callback when a Windows build runs device threads. */
static void register_buf(TnThreadBuf *b) { b->registered = 1; }
#endif

void *tn_thread_buf(TnThreadBuf *b, size_t bytes) {
    if (bytes == 0) return NULL;
    if (b->cap >= bytes) return b->p;
    void *p = tn_aligned_alloc(bytes, TN_SIMD_ALIGN);
    if (!p) return NULL;
    tn_aligned_free(b->p);
    b->p = p;
    b->cap = bytes;
    if (!b->registered) register_buf(b);
    return p;
}
