/* mremap (mapped_file_make_resident) is a GNU extension, declared only
 * under _GNU_SOURCE, which must come before the first system header. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "memory/mapped_file.h"
#include "core/log.h"
#include "core/platform.h"
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#include <stdint.h>
#include <xtc.h>

/* The state mapped_file_resident and mapped_file_hints_wanted read: no
 * mapping opened yet, every mapping read in whole at open and all of them
 * fit (resident), or one might page from disk (for good). */
enum { HINTS_NO_MAPPING, HINTS_RESIDENT, HINTS_PAGING };
static atomic_int g_hints = HINTS_NO_MAPPING;
#if TN_POSIX
/* ru_majflt at the last mapped_file_fault_check; -1 before the first. */
static atomic_llong g_majflt = -1;
/* Hints come back on after FAULT_PASSES forward passes in a row with
 * FAULT_PAGES_PER_PASS or more major faults each. A model that stays
 * evicted takes thousands a pass, pass after pass. A server start took 2 (pages of
 * shared libraries read in late), and an RTX split's start 822 in its
 * first pass and 6 in the next 16 (host experts' pages evicted while the
 * GPU part loaded, read back once): neither must count. */
#define FAULT_PAGES_PER_PASS 64
#define FAULT_PASSES 2
/* Passes in a row with FAULT_PAGES_PER_PASS or more major faults. */
static atomic_int g_heavy;
#endif
/* The bytes of the mappings open now, and the memory the process could
 * take at the first open (-1: unknown, -2: not measured yet). One figure
 * for all of them: under a cgroup a populated file's pages count against
 * the room measured after it, outside one MemAvailable still counts them
 * free, so a later measurement means a different thing. */
static atomic_llong g_mapped;
static atomic_llong g_room = -2;

#if defined(__linux__)
#include <fcntl.h>
#include <pthread.h>
/* The open mappings' bases, sizes and descriptors, so mapped_file_release
 * can find the file range behind a pointer. A model opens a handful of
 * files (a split GGUF one per shard); one past MAP_SLOTS is simply not
 * found, and its released pages keep their cache, as before. */
#define MAP_SLOTS 64
static struct { const char *base; size_t size; int fd; } g_maps[MAP_SLOTS];
static pthread_mutex_t g_maps_mu = PTHREAD_MUTEX_INITIALIZER;

static void maps_set(const void *base, size_t size, int fd) {
    pthread_mutex_lock(&g_maps_mu);
    for (int i = 0; i < MAP_SLOTS; i++)
        if (!g_maps[i].base) {
            g_maps[i].base = (const char *)base;
            g_maps[i].size = size;
            g_maps[i].fd = fd;
            break;
        }
    pthread_mutex_unlock(&g_maps_mu);
}

static void maps_clear(const void *base) {
    pthread_mutex_lock(&g_maps_mu);
    for (int i = 0; i < MAP_SLOTS; i++)
        if (g_maps[i].base == (const char *)base) {
            g_maps[i].base = NULL;
            break;
        }
    pthread_mutex_unlock(&g_maps_mu);
}

/* Drops the page cache of [lo, hi) of the mapping that holds it: whole
 * clean folios no process maps, so a page someone still maps (another
 * process's mapping of the same file, a neighbouring tensor's large folio)
 * stays. */
static void maps_drop_cache(uintptr_t lo, uintptr_t hi) {
    pthread_mutex_lock(&g_maps_mu);
    for (int i = 0; i < MAP_SLOTS; i++) {
        uintptr_t b = (uintptr_t)g_maps[i].base;
        if (!b || lo < b || hi > b + g_maps[i].size) continue;
        (void)posix_fadvise(g_maps[i].fd, (off_t)(lo - b), (off_t)(hi - lo),
                            POSIX_FADV_DONTNEED);
        break;
    }
    pthread_mutex_unlock(&g_maps_mu);
}
#endif

long long mapped_file_offset(const void *p) {
    long long off = -1;
#if defined(__linux__)
    const uintptr_t a = (uintptr_t)p;
    pthread_mutex_lock(&g_maps_mu);
    for (int i = 0; i < MAP_SLOTS; i++) {
        const uintptr_t b = (uintptr_t)g_maps[i].base;
        if (b && a >= b && a < b + g_maps[i].size) {
            off = (long long)(a - b);
            break;
        }
    }
    pthread_mutex_unlock(&g_maps_mu);
#else
    (void)p;
#endif
    return off;
}

/* The memory the process could take now; -1 when the platform cannot say.
 * DAVROS_TEST_FREE_RAM (bytes) stands in for it in tests. */
static long long mem_avail(void) {
    const char *fake = getenv("DAVROS_TEST_FREE_RAM");
    if (fake && *fake) return atoll(fake);
    int64_t v = 0;
    return xtc_mem_avail(&v) == XTC_OK ? (long long)v : -1;
}

/* Before a mapping is made: the room, measured at the first open only. */
static void hints_before_mapping(void) {
    long long unset = -2;
    if (atomic_load(&g_room) == -2)
        (void)atomic_compare_exchange_strong(&g_room, &unset, mem_avail());
}

/* Counts a mapping of `bytes` that was just made; whether the open mappings
 * now fit in 90% of the room. */
static int hints_fits(size_t bytes) {
    long long total = atomic_fetch_add(&g_mapped, (long long)bytes) + (long long)bytes;
    long long room = atomic_load(&g_room);
    return room >= 0 && (double)total <= 0.9 * (double)room;
}

/* After a mapping was made: the state stays resident when the mapping was
 * read in whole (populated) and the open mappings fit; anything else makes
 * it paging for good. */
static void hints_note_mapping(int fits, int populated) {
    if (!populated || !fits) {
        atomic_store(&g_hints, HINTS_PAGING);
        return;
    }
    int expected = HINTS_NO_MAPPING;
    (void)atomic_compare_exchange_strong(&g_hints, &expected, HINTS_RESIDENT);
}

#if !defined(__linux__)
#include <pthread.h>
#if TN_WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif
#if defined(__FreeBSD__)
#include <sys/types.h>
#include <sys/sysctl.h>
#include <sys/user.h>
#endif
/* The mappings mapped_file_read_in has still to read in (the platforms
 * without MAP_POPULATE). The open reads nothing itself: reading a file in
 * takes its pages off these systems' free counts, and start-up sizes the
 * KV cache and the server's pools from that count after the open. skip
 * marks the 64 KiB chunks mapped_file_release gave back (a tensor the
 * loader converted): reading those in again would undo the release.
 *
 * The table grows; a mapping it cannot hold (no memory) is not pending, and
 * the open then counts it as not read in, so the hints stay on for it.
 * g_pend_mu covers the table and the bitmaps, never the read itself: the
 * read-in marks an entry busy and reads it with the mutex released, taking
 * it once for each megabyte's skip bits. A close of a busy entry asks the
 * read to stop (closing) and waits on g_pend_cv until it has: no page of a
 * mapping is touched after its unmap, and no other open, close or release
 * waits for a read. */
#define PEND_CHUNK 65536
typedef struct {
    const char    *base;      /* NULL: a free entry */
    size_t         size;
    unsigned char *skip;      /* a bit a chunk: released, not to be read in */
    int            busy;      /* a mapped_file_read_in is reading it */
    int            closing;   /* its close waits: the read stops at the next chunk */
    long long      in;        /* bytes in memory when first asked; -1 not asked, -2 no answer */
} Pend;
static Pend *g_pend;
static int g_pend_cap;        /* entries in g_pend */
static pthread_mutex_t g_pend_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_pend_cv = PTHREAD_COND_INITIALIZER;
static atomic_int g_pending;   /* entries in use */

/* Makes the mapping at base pending. 0 when it cannot be tracked. */
static int pend_add(const void *base, size_t size) {
    unsigned char *skip = (unsigned char *)calloc(size / PEND_CHUNK / 8 + 1, 1);
    if (!skip) return 0;
    pthread_mutex_lock(&g_pend_mu);
    int i = 0;
    while (i < g_pend_cap && g_pend[i].base) i++;
    if (i == g_pend_cap) {
        const int cap = g_pend_cap ? 2 * g_pend_cap : 16;
        Pend *t = (Pend *)realloc(g_pend, (size_t)cap * sizeof(*t));
        if (t) {
            memset(t + g_pend_cap, 0, (size_t)(cap - g_pend_cap) * sizeof(*t));
            g_pend = t;
            g_pend_cap = cap;
        }
    }
    const int ok = i < g_pend_cap;
    if (ok) {
        g_pend[i] = (Pend){ (const char *)base, size, skip, 0, 0, -1 };
        atomic_fetch_add(&g_pending, 1);
    }
    pthread_mutex_unlock(&g_pend_mu);
    if (!ok) free(skip);
    return ok;
}

/* Frees entry i. Under g_pend_mu. */
static void pend_free(int i) {
    free(g_pend[i].skip);
    memset(&g_pend[i], 0, sizeof(g_pend[i]));
    atomic_fetch_sub(&g_pending, 1);
}

/* Drops the pending entry of the mapping at base (a close), once no read-in
 * is reading it. */
static void pend_remove(const void *base) {
    pthread_mutex_lock(&g_pend_mu);
    for (int i = 0; i < g_pend_cap; i++) {
        if (g_pend[i].base != (const char *)base) continue;
        g_pend[i].closing = 1;
        /* The read frees the entry when it stops, and wakes us. */
        while (g_pend[i].base == (const char *)base && g_pend[i].busy)
            pthread_cond_wait(&g_pend_cv, &g_pend_mu);
        if (g_pend[i].base == (const char *)base) pend_free(i);
        break;
    }
    pthread_mutex_unlock(&g_pend_mu);
}

/* Marks the whole chunks inside [lo, hi) of a pending mapping as released. */
static void pend_skip(uintptr_t lo, uintptr_t hi) {
    pthread_mutex_lock(&g_pend_mu);
    for (int i = 0; i < g_pend_cap; i++) {
        const uintptr_t b = (uintptr_t)g_pend[i].base;
        if (!b || lo < b || hi > b + g_pend[i].size) continue;
        for (size_t c = (lo - b + PEND_CHUNK - 1) / PEND_CHUNK; (c + 1) * PEND_CHUNK <= hi - b; c++)
            g_pend[i].skip[c / 8] |= (unsigned char)(1u << (c % 8));
        break;
    }
    pthread_mutex_unlock(&g_pend_mu);
}

/* Takes the next pending entry no read-in has (busy from here on): its
 * index, or -1 when there is none. */
static int pend_take(const char **base, size_t *size) {
    int i = 0;
    pthread_mutex_lock(&g_pend_mu);
    while (i < g_pend_cap && (!g_pend[i].base || g_pend[i].busy)) i++;
    if (i < g_pend_cap) {
        g_pend[i].busy = 1;
        *base = g_pend[i].base;
        *size = g_pend[i].size;
    }
    pthread_mutex_unlock(&g_pend_mu);
    return i < g_pend_cap ? i : -1;
}

/* The next chunks the read of busy entry i takes, from chunk c of nc on:
 * *first is the first one not released and the result how many follow it
 * unreleased, PEND_RUN at most; 0 when none is left or a close waits for
 * the entry. */
#if TN_WIN32
/* 256 MiB: the read-in asks PrefetchVirtualMemory once a run, and one
 * request a megabyte made a cold start of a 1.7 GiB file 0.4 s later. A
 * close of the mapping waits for one run's read at most. */
#define PEND_RUN 4096
#else
#define PEND_RUN 16
#endif
static size_t pend_run(int i, size_t c, size_t nc, size_t *first) {
    size_t run = 0;
    pthread_mutex_lock(&g_pend_mu);
    const unsigned char *skip = g_pend[i].skip;
    if (!g_pend[i].closing) {
        while (c < nc && ((skip[c / 8] >> (c % 8)) & 1)) c++;
        while (run < PEND_RUN && c + run < nc && !((skip[(c + run) / 8] >> ((c + run) % 8)) & 1))
            run++;
    }
    pthread_mutex_unlock(&g_pend_mu);
    *first = c;
    return run;
}

#if TN_WIN32
static atomic_llong g_prefetches;

long long mapped_file_prefetch_calls(void) { return atomic_load(&g_prefetches); }
#endif

long long mapped_file_pending_bytes(void) {
    long long sum = 0;
    if (atomic_load(&g_pending) == 0) return 0;
    pthread_mutex_lock(&g_pend_mu);
    for (int i = 0; i < g_pend_cap; i++) {
        if (!g_pend[i].base) continue;
        const size_t nc = (g_pend[i].size + PEND_CHUNK - 1) / PEND_CHUNK;
        size_t gone = 0;   /* released chunks: pend_skip marks whole ones only */
        for (size_t c = 0; c < nc; c++) gone += (g_pend[i].skip[c / 8] >> (c % 8)) & 1u;
        sum += (long long)(g_pend[i].size - gone * PEND_CHUNK);
    }
    pthread_mutex_unlock(&g_pend_mu);
    return sum;
}

#if defined(__FreeBSD__)
/* kern.proc.vmmap of this process: a malloc'd run of kinfo_vmentry records
 * and its length, or NULL. An entry's resident count is its file's pages
 * in memory, whoever read them (mincore() answers for this process's own
 * page table only). The kernel counts every mapping's pages at each call,
 * 4 ms a GiB in memory, so the buffer is not sized by a first call.
 * DAVROS_TEST_VMMAP_FAIL makes it fail, in tests. */
static char *vmmap_read(size_t *len) {
    int mib[4] = { CTL_KERN, KERN_PROC, KERN_PROC_VMMAP, (int)getpid() };
    const char *fail = getenv("DAVROS_TEST_VMMAP_FAIL");
    if (fail && *fail) return NULL;
    for (size_t cap = (size_t)1 << 18; cap <= ((size_t)1 << 24); cap *= 8) {
        char *buf = (char *)malloc(cap);
        *len = cap;
        if (!buf) return NULL;
        if (sysctl(mib, 4, buf, len, NULL, 0) == 0) return buf;
        free(buf);
    }
    return NULL;
}

/* Sets in for each pending entry that has none: its mapping's pages in
 * memory by buf, or -2 without a buf. Under g_pend_mu. */
static void pend_measure(const char *buf, size_t len) {
    const long long pg = (long long)sysconf(_SC_PAGESIZE);
    for (int i = 0; i < g_pend_cap; i++) {
        if (!g_pend[i].base || g_pend[i].in != -1) continue;
        const uint64_t lo = (uint64_t)(uintptr_t)g_pend[i].base, hi = lo + g_pend[i].size;
        long long in = buf ? 0 : -2;
        for (const char *q = buf; q && q < buf + len;) {
            const struct kinfo_vmentry *kv = (const struct kinfo_vmentry *)(const void *)q;
            if (kv->kve_structsize <= 0) break;
            if (kv->kve_start < hi && kv->kve_end > lo) in += (long long)kv->kve_resident * pg;
            q += kv->kve_structsize;
        }
        g_pend[i].in = in;
    }
}
#endif

#if defined(__FreeBSD__)
#include <sys/mman.h>
#include <sys/stat.h>
/* The bytes of the mapped files that this process's opens took out of the
 * kernel's free count. A file's pages left in memory by an earlier run are
 * inactive, and when start-up's writes take free memory under the page
 * daemon's target it frees the unreferenced ones among them: a model whose
 * earlier server was killed was read from disk again, whole (57 s for
 * 7.7 GiB, 2026-12-29). WILLNEED at the open makes the pages in memory
 * active, which the daemon does not free, but an active page is in no part
 * of free + inactive + laundry: the count would lose the file, and the KV
 * sizer its room (a 512-token pool). So each chunk's pages in memory are
 * kept here, and tn_get_host_free_ram() and kv_mapped_cap() add them back
 * until the range is released or the mapping closed. The daemon makes an
 * idle server's active pages inactive again in time, and then they are in
 * the kernel's count too: a model loaded later was sized from a count over
 * by the first model's size (a 7.7 GiB model, a second model loaded after
 * it: 48% more KV positions than fit). So the model loader has the
 * mappings already read in advised and counted again before it sizes a
 * model (mapped_file_recount_held). A file mapped twice has its pages in
 * memory once: its first mapping counts them, and the next one takes the
 * count over when that one is closed. mincore() reports the pages in
 * memory under either value of vm.mincore_mapped: 1 (the default) answers
 * for this process's page table, which the advice has just filled; 0 for
 * any page of the file in memory, and the advice made all of those active.
 * Under g_pend_mu. */
typedef struct {
    const char    *base;    /* NULL: a free entry */
    size_t         size;
    dev_t          dev;     /* the file, with ino */
    ino_t          ino;
    unsigned char *pages;   /* a chunk's pages in memory when last counted; NULL: being counted,
                             * or another mapping of the file counts them */
    long long      bytes;   /* their sum */
} Held;
static Held *g_held;
static int g_held_cap;
static atomic_llong g_held_bytes;

long long mapped_file_held_bytes(void) { return atomic_load(&g_held_bytes); }

/* The entry of the mapping that holds [lo, hi), or NULL. Under g_pend_mu. */
static Held *held_find(uintptr_t lo, uintptr_t hi) {
    for (int i = 0; i < g_held_cap; i++) {
        const uintptr_t b = (uintptr_t)g_held[i].base;
        if (b && lo >= b && lo < b + g_held[i].size && hi <= b + g_held[i].size) return &g_held[i];
    }
    return NULL;
}

/* Another mapping of m's file, the one that counts its pages if one does;
 * NULL: none. Under g_pend_mu. */
static Held *held_twin(const Held *m) {
    Held *twin = NULL;
    for (int i = 0; i < g_held_cap; i++) {
        Held *t = &g_held[i];
        if (t == m || !t->base || t->dev != m->dev || t->ino != m->ino || t->size != m->size)
            continue;
        if (!twin || t->pages) twin = t;
    }
    return twin;
}

/* Gives the advice for [base, base + size) and counts its pages in memory
 * into pages, a chunk each; returns their bytes. A walk that stops early
 * holds what it counted (the count is short by the rest, the safe side).
 * A released chunk's pages are out of memory, so it counts none. */
static long long held_walk(const char *base, size_t size, unsigned char *pages, size_t pg) {
    char vec[4096];
    long long bytes = 0;
    (void)posix_madvise((void *)(uintptr_t)base, size, POSIX_MADV_WILLNEED);
    memset(pages, 0, size / PEND_CHUNK + 1);
    for (size_t o = 0; o < size; o += sizeof(vec) * pg) {
        const size_t len = size - o < sizeof(vec) * pg ? size - o : sizeof(vec) * pg;
        if (mincore(base + o, len, vec) != 0) break;
        for (size_t k = 0; k * pg < len; k++) {
            if (!(vec[k] & MINCORE_INCORE)) continue;
            pages[(o + k * pg) / PEND_CHUNK]++;
            bytes += (long long)pg;
        }
    }
    return bytes;
}

/* A mapping still waiting for the read-in is left out: its open counted it
 * and start-up is sizing. Under g_pend_mu throughout, so no close unmaps
 * one meanwhile (0.2 to 0.9 s for 7.7 GiB). */
void mapped_file_recount_held(void) {
    const long spg = sysconf(_SC_PAGESIZE);
    const size_t pg = spg > 0 ? (size_t)spg : 4096;
    pthread_mutex_lock(&g_pend_mu);
    for (int k = 0; k < g_held_cap; k++) {
        Held *h = &g_held[k];
        int waiting = 0;
        for (int i = 0; h->base && i < g_pend_cap; i++) waiting |= g_pend[i].base == h->base;
        if (!h->base || !h->pages || waiting) continue;
        const long long bytes = held_walk(h->base, h->size, h->pages, pg);
        atomic_fetch_add(&g_held_bytes, bytes - h->bytes);
        h->bytes = bytes;
    }
    pthread_mutex_unlock(&g_pend_mu);
}

/* Gives the advice for a mapping just made pending and records what it
 * holds; a file another mapping counts already is not counted twice. NB: no
 * advice is given without memory for the record or where mincore() does
 * not answer (asked for the first page before the advice): the open is
 * then as it was, the pages stay inactive and in the count.
 * DAVROS_TEST_MINCORE_FAIL makes it fail, in tests. */
static void held_add(const char *base, size_t size, const struct stat *sb) {
    const long spg = sysconf(_SC_PAGESIZE);
    const size_t pg = spg > 0 ? (size_t)spg : 4096;
    const char *fail = getenv("DAVROS_TEST_MINCORE_FAIL");
    char vec[4096];
    if ((fail && *fail) || mincore(base, pg < size ? pg : size, vec) != 0) return;
    unsigned char *pages = (unsigned char *)calloc(size / PEND_CHUNK + 1, 1);
    if (!pages) return;
    pthread_mutex_lock(&g_pend_mu);
    int i = 0;
    while (i < g_held_cap && g_held[i].base) i++;
    if (i == g_held_cap) {
        const int cap = g_held_cap ? 2 * g_held_cap : 8;
        Held *t = (Held *)realloc(g_held, (size_t)cap * sizeof(*t));
        if (t) {
            memset(t + g_held_cap, 0, (size_t)(cap - g_held_cap) * sizeof(*t));
            g_held = t;
            g_held_cap = cap;
        }
    }
    const int ok = i < g_held_cap;
    if (ok) g_held[i] = (Held){ base, size, sb->st_dev, sb->st_ino, NULL, 0 };   /* no map yet */
    const int counted = ok && held_twin(&g_held[i]);
    pthread_mutex_unlock(&g_pend_mu);
    if (!ok || counted) { free(pages); return; }

    /* The advice and the walk run with the mutex released, as a read-in
     * does: nothing else knows this mapping until the open returns. */
    const long long bytes = held_walk(base, size, pages, pg);
    pthread_mutex_lock(&g_pend_mu);
    g_held[i].pages = pages;
    g_held[i].bytes = bytes;
    atomic_fetch_add(&g_held_bytes, bytes);
    pthread_mutex_unlock(&g_pend_mu);
}

/* The whole chunks inside [lo, hi) were released: their pages are no
 * longer held (the chunks pend_skip marks), whichever mapping of the file
 * counts them. */
static void held_skip(uintptr_t lo, uintptr_t hi) {
    const long spg = sysconf(_SC_PAGESIZE);
    const long long pg = spg > 0 ? (long long)spg : 4096;
    pthread_mutex_lock(&g_pend_mu);
    Held *m = held_find(lo, hi);
    Held *h = m && !m->pages ? held_twin(m) : m;
    if (h && h->pages) {
        const uintptr_t b = (uintptr_t)m->base;
        long long gone = 0;
        size_t c = (lo - b + PEND_CHUNK - 1) / PEND_CHUNK;
        for (; (c + 1) * PEND_CHUNK <= hi - b; c++) {
            gone += (long long)h->pages[c] * pg;
            h->pages[c] = 0;
        }
        h->bytes -= gone;
        atomic_fetch_sub(&g_held_bytes, gone);
    }
    pthread_mutex_unlock(&g_pend_mu);
}

/* The mapping at base is closed: nothing of it is held, unless another
 * mapping of the file is open, which counts its pages from here on. */
static void held_remove(const void *base) {
    pthread_mutex_lock(&g_pend_mu);
    Held *h = held_find((uintptr_t)base, (uintptr_t)base);
    if (h && h->base == (const char *)base) {
        Held *twin = h->pages ? held_twin(h) : NULL;
        if (twin) {
            twin->pages = h->pages;
            twin->bytes = h->bytes;
        } else {
            atomic_fetch_sub(&g_held_bytes, h->bytes);
            free(h->pages);
        }
        memset(h, 0, sizeof(*h));
    }
    pthread_mutex_unlock(&g_pend_mu);
}
#endif

/* NB: an answer that has gone stale (the load read pages in since) can
 * only over-count the absent bytes, and never past the bytes still to
 * read: the context comes out smaller, not larger. */
long long mapped_file_absent_bytes(void) {
    long long sum = 0;
#if defined(__FreeBSD__)
    if (atomic_load(&g_pending) == 0) return 0;
    int asked = 1;
    pthread_mutex_lock(&g_pend_mu);
    for (int i = 0; i < g_pend_cap; i++)
        if (g_pend[i].base && g_pend[i].in == -1) asked = 0;
    pthread_mutex_unlock(&g_pend_mu);
    /* The walk runs with the mutex released, as a read-in does. */
    size_t len = 0;
    char *buf = asked ? NULL : vmmap_read(&len);
    pthread_mutex_lock(&g_pend_mu);
    if (!asked) pend_measure(buf, len);
    for (int i = 0; i < g_pend_cap && sum >= 0; i++) {
        if (!g_pend[i].base) continue;
        if (g_pend[i].in < 0) { sum = -1; break; }
        const size_t nc = (g_pend[i].size + PEND_CHUNK - 1) / PEND_CHUNK;
        size_t gone = 0;   /* released chunks, as mapped_file_pending_bytes */
        for (size_t c = 0; c < nc; c++) gone += (g_pend[i].skip[c / 8] >> (c % 8)) & 1u;
        /* Which chunks were in memory is not known: a released chunk may
         * have been one of them or not, so the bytes still to read and the
         * bytes that were absent each bound the answer; the smaller is
         * never under the truth by more than the chunks read in since. */
        const long long wait = (long long)(g_pend[i].size - gone * PEND_CHUNK);
        const long long out = (long long)g_pend[i].size - g_pend[i].in;
        const long long left = wait < out ? wait : out;
        if (left > 0) sum += left;
    }
    pthread_mutex_unlock(&g_pend_mu);
    free(buf);
#endif
    return sum;
}

/* Reads one byte of each page of every pending mapping's chunks that were
 * not released: the OS reads the file in and enters the pages in the page
 * table, which is what Linux's MAP_POPULATE does inside mmap. Windows is
 * asked for each run of chunks first (PrefetchVirtualMemory: one read per
 * run instead of one a page), never for a released chunk. */
void mapped_file_read_in(void) {
    if (atomic_load(&g_pending) == 0) return;
#if TN_WIN32
    const size_t pg = 4096;
#else
    const long spg = sysconf(_SC_PAGESIZE);
    const size_t pg = spg > 0 ? (size_t)spg : 4096;
#endif
    const char *base = NULL;
    size_t n = 0;
    for (int i; (i = pend_take(&base, &n)) >= 0;) {
        volatile const unsigned char *p = (const unsigned char *)base;
        const size_t nc = (n + PEND_CHUNK - 1) / PEND_CHUNK;
        unsigned sum = 0;
        for (size_t c = 0, run; (run = pend_run(i, c, nc, &c)) > 0; c += run) {
            const size_t lo = c * PEND_CHUNK;
            const size_t hi = (c + run) * PEND_CHUNK < n ? (c + run) * PEND_CHUNK : n;
#if TN_WIN32
            WIN32_MEMORY_RANGE_ENTRY r = { (PVOID)(base + lo), hi - lo };
            (void)PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0);
            atomic_fetch_add(&g_prefetches, 1);
#endif
            for (size_t o = lo; o < hi; o += pg) sum += p[o];
        }
        (void)sum;
        pthread_mutex_lock(&g_pend_mu);
        pend_free(i);
        pthread_cond_broadcast(&g_pend_cv);
        pthread_mutex_unlock(&g_pend_mu);
    }
}
#endif

/* mapped_file_set_populate: 1 (the default) reads the whole file in at
 * open; 0 leaves it to the first touch (--expert-stream). */
static int g_populate = 1;

void mapped_file_set_populate(int on) { g_populate = on ? 1 : 0; }

int mapped_file_resident(void) {
    return atomic_load_explicit(&g_hints, memory_order_relaxed) == HINTS_RESIDENT;
}

int mapped_file_hints_wanted(void) {
#if !defined(__linux__)
    /* Not read in yet: the hints are all that reads ahead. */
    if (atomic_load_explicit(&g_pending, memory_order_relaxed) > 0) return 1;
#endif
    return !mapped_file_resident();
}

#if TN_POSIX

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

TernaryError mapped_file_open(MappedFile *mf, const char *path) {
    memset(mf, 0, sizeof(*mf));
    mf->fd = -1;

    int fd = open(path, O_RDONLY);
    TN_CHECK(fd != -1, TN_ERR_FILE_OPEN);

    /* Enforce an OS-level shared read lock to prevent another process
     * from truncating or modifying the weights file while mmapped,
     * which would otherwise cause a fatal SIGBUS crash. */
    if (flock(fd, LOCK_SH | LOCK_NB) != 0) {
        close(fd);
        return TN_ERR_FILE_OPEN;
    }

    struct stat sb;
    if (fstat(fd, &sb) == -1) {
        flock(fd, LOCK_UN);
        close(fd);
        return TN_ERR_FILE_STAT;
    }

    /* Validate size before casting: negative off_t would become a huge
     * size_t, and zero-size files cannot be mmapped. Also must close fd
     * and release flock on failure (TN_CHECK does a bare return). */
    if (sb.st_size <= 0) {
        flock(fd, LOCK_UN);
        close(fd);
        return TN_ERR_FILE_STAT;
    }
    size_t file_size = (size_t)sb.st_size;
    hints_before_mapping();

    /* MAP_POPULATE pre-faults all pages at mmap time, eliminating minor page
     * faults during inference.  Without it, MoE random expert access causes
     * a page fault on every 4KB page (5–10 µs each), adding ~30 ms per MoE
     * layer and reducing effective bandwidth from 16 GB/s to ~2 GB/s.
     *
     * MAP_POPULATE trades ~2–5 seconds of startup I/O for sustained inference
     * at near-peak DRAM bandwidth.  On systems with insufficient RAM the kernel
     * silently ignores the flag, so it is always safe to set. */
    /* MAP_POPULATE is Linux-only; on macOS/BSD we fall back to MAP_PRIVATE and
     * rely on POSIX_MADV_WILLNEED below to trigger prefaulting. */
#ifndef MAP_POPULATE
#define MAP_POPULATE 0
#endif
    void *data = mmap(NULL, file_size, PROT_READ,
                      MAP_PRIVATE | (g_populate ? MAP_POPULATE : 0), fd, 0);
    if (data == MAP_FAILED) {
        flock(fd, LOCK_UN);
        close(fd);
        return TN_ERR_MMAP_FAILED;
    }

    /* Without MAP_POPULATE (FreeBSD, illumos, macOS) nothing has read the
     * file yet: a file that fits is left for mapped_file_read_in. One that
     * does not fit stays lazy, as its first pages would be evicted before
     * the last is read. */
    const int fits = hints_fits(file_size);
    int populated = g_populate && MAP_POPULATE != 0;
    int pending = 0;
#if !defined(__linux__)
    if (g_populate && !populated && fits && pend_add(data, file_size)) populated = pending = 1;
#endif
#if defined(__FreeBSD__)
    if (pending) held_add((const char *)data, file_size, &sb);
#endif
    hints_note_mapping(fits, populated);

    /* RANDOM, on a lazy mapping only (--expert-stream): MoE routing reads
     * expert weights in arbitrary order, so read-ahead would pre-load unused
     * pages. A populated mapping is read in whole and meant to stay
     * resident, and RANDOM there makes Linux's reclaim ignore its pages'
     * accessed bits (vma_has_recency() is false for VM_RAND_READ), so the
     * weights every token reads age out like cold cache (row 5-177: Gemma 4
     * 31B on a 30 GB host decoded at 0.03 tok/s with 10 GB still
     * "available").
     * WILLNEED: belt-and-suspenders for kernels that ignore MAP_POPULATE.
     * Not here for a mapping left for mapped_file_read_in: the advice alone
     * maps the pages a file already has in memory (a model's second run),
     * which takes them off FreeBSD's free count before start-up has sized.
     * FreeBSD gives it above and keeps the bytes it took (held_add). */
    if (!g_populate) posix_madvise(data, file_size, POSIX_MADV_RANDOM);
    else if (!pending) posix_madvise(data, file_size, POSIX_MADV_WILLNEED);

    /*
     * K-3 RAM optimization: request Transparent Huge Pages (THP) backing.
     *
     * For the 1.18 GB weight file, this reduces TLB misses significantly —
     * each 2 MB huge page covers 512× more address space than a 4 KB base
     * page, so the TLB can hold the entire hot working set for all 24+ layers.
     *
     * Linux: MADV_HUGEPAGE asks the kernel THP daemon to back this mapping
     *   with 2 MB pages when they become available.  No-op if THP is disabled
     *   (transparent — never fails the open).
     * macOS: no madvise hint for this (superpages need VM_FLAGS_SUPERPAGE_SIZE_2MB
     *   at mmap time). 2026-11-10: MADV_ZERO_WIRED_PAGES was used here; it is a
     *   private flag about zeroing wired pages on unmap, not huge pages.
     * Windows: Handled separately in the Win32 branch below.
     */
#if defined(__linux__)
    madvise(data, file_size, MADV_HUGEPAGE);
#endif

#if defined(__linux__)
    maps_set(data, file_size, fd);
#endif
    mf->data = data;
    mf->size = file_size;
    mf->fd   = fd;
    return TN_OK;
}

void mapped_file_close(MappedFile *mf) {
    /* mf->data and mf->fd are only ever set together, on mapped_file_open()'s
     * single success path (both NULL/-1 on any of its failure paths and on a
     * struct that was simply zero-initialized and never opened at all) — so
     * gating the fd teardown on mf->data is what actually delivers this
     * function's "safe to call on a zeroed MappedFile" doc promise. Without
     * it, a zeroed struct has fd == 0, and `close(0)` would silently close
     * stdin instead of being the no-op callers rely on (2026-09-22: found
     * while adding a caller — loaded_model_free() in cli/model_load.c — that
     * is documented to make exactly this zeroed-struct call). */
    if (mf->data) {
        atomic_fetch_sub(&g_mapped, (long long)mf->size);
#if defined(__linux__)
        maps_clear(mf->data);
#else
        pend_remove(mf->data);
#if defined(__FreeBSD__)
        held_remove(mf->data);
#endif
#endif
        munmap(mf->data, mf->size);
        if (mf->fd >= 0) {
            flock(mf->fd, LOCK_UN);
            close(mf->fd);
        }
    }
    memset(mf, 0, sizeof(*mf));
    mf->fd = -1;
}

#elif TN_WIN32

#include <windows.h>

TernaryError mapped_file_open(MappedFile *mf, const char *path) {
    memset(mf, 0, sizeof(*mf));

    HANDLE hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ,
                               NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    TN_CHECK(hFile != INVALID_HANDLE_VALUE, TN_ERR_FILE_OPEN);

    LARGE_INTEGER file_size;
    if (!GetFileSizeEx(hFile, &file_size)) {
        CloseHandle(hFile);
        return TN_ERR_FILE_STAT;
    }

    hints_before_mapping();

    HANDLE hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMapping) {
        CloseHandle(hFile);
        return TN_ERR_MMAP_FAILED;
    }

    void *data = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(hMapping);
    if (!data) {
        CloseHandle(hFile);
        return TN_ERR_MMAP_FAILED;
    }

    /* A file that fits is left for mapped_file_read_in, as on POSIX. */
    const int fits = hints_fits((size_t)file_size.QuadPart);
    const int populated = g_populate && fits && pend_add(data, (size_t)file_size.QuadPart);
    hints_note_mapping(fits, populated);
    mf->data   = data;
    mf->size   = (size_t)file_size.QuadPart;
    mf->handle = hFile;  /* store native HANDLE without truncation (QA-BUG-003) */
    return TN_OK;
}

void mapped_file_close(MappedFile *mf) {
    if (mf->data) {
        atomic_fetch_sub(&g_mapped, (long long)mf->size);
        pend_remove(mf->data);
        UnmapViewOfFile(mf->data);
    }
    if (mf->handle) {
        CloseHandle(mf->handle);
    }
    memset(mf, 0, sizeof(*mf));
}

#endif

void mapped_file_willneed(const void *p, size_t n) {
    if (!p || n == 0 || !mapped_file_hints_wanted()) return;
#if TN_WIN32
    /* PrefetchVirtualMemory (Windows 8+) takes whole pages itself. */
    WIN32_MEMORY_RANGE_ENTRY r = { (PVOID)p, n };
    (void)PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0);
#else
    long pg = sysconf(_SC_PAGESIZE);
    if (pg <= 0) return;
    uintptr_t a = (uintptr_t)p & ~((uintptr_t)pg - 1);
    (void)posix_madvise((void *)a, n + ((uintptr_t)p - a), POSIX_MADV_WILLNEED);
#endif
}

int mapped_file_make_resident(const void *p, size_t n) {
#if defined(__linux__) && defined(MREMAP_FIXED)
    long pg = sysconf(_SC_PAGESIZE);
    if (!p || n == 0 || pg <= 0) return 0;
    uintptr_t lo = (uintptr_t)p & ~((uintptr_t)pg - 1);
    uintptr_t hi = ((uintptr_t)p + n + (uintptr_t)pg - 1) & ~((uintptr_t)pg - 1);
    size_t len = hi - lo;
    /* Copy the pages into fresh anonymous memory, then move that over the
     * file's pages at the same address: every pointer into the range stays
     * valid and reads the same bytes, which the kernel can no longer drop
     * and refault (only swap them). */
    void *a = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (a == MAP_FAILED) return 0;
    /* The copy reads the file through the mapping: start the whole range's
     * reads first, or a lazily mapped file under MADV_RANDOM is read 4 KiB
     * per fault. */
    (void)posix_madvise((void *)lo, len, POSIX_MADV_WILLNEED);
    memcpy(a, (const void *)lo, len);
    if (mprotect(a, len, PROT_READ) != 0 ||
        mremap(a, len, len, MREMAP_MAYMOVE | MREMAP_FIXED, (void *)lo) == MAP_FAILED) {
        (void)munmap(a, len);
        return 0;
    }
    return 1;
#else
    (void)p; (void)n;
    return 0;
#endif
}

int mapped_file_release_drops(void) {
#if defined(__linux__) || defined(__FreeBSD__) || defined(__sun) || TN_WIN32
    return 1;
#else
    return 0;
#endif
}

/* Every mapping mapped_file_open makes is PROT_READ and nothing in davros
 * makes one writable, so a released page holds no change of the process's
 * own: MS_INVALIDATE, which discards a MAP_PRIVATE page's changes, loses
 * nothing, and the next read refaults the file's bytes. */
void mapped_file_release(const void *p, size_t n) {
#if defined(__linux__) || defined(__FreeBSD__) || defined(__sun)
    long pg = sysconf(_SC_PAGESIZE);
    if (!p || pg <= 0) return;
    uintptr_t a = (uintptr_t)p, e = a + n;
    uintptr_t lo = (a + (uintptr_t)pg - 1) & ~((uintptr_t)pg - 1);
    uintptr_t hi = e & ~((uintptr_t)pg - 1);
    if (hi <= lo) return;
#if defined(__linux__)
    /* MADV_DONTNEED unmaps the pages; the next access refaults them from
     * the file, never zero-fills. The page cache still holds them, and a
     * converted tensor's pages are read again only by a reload: drop them
     * too, or reclaim weighs gigabytes of them (an x8 repack's sources)
     * against the weights every token reads (row 5-177). */
    (void)madvise((void *)lo, hi - lo, MADV_DONTNEED);
    maps_drop_cache(lo, hi);
#else
    /* FreeBSD's MADV_DONTNEED keeps the pages mapped (RSS unchanged on
     * FreeBSD 15.1); msync MS_INVALIDATE drops them, here and on illumos
     * (2026-12-06: a 64 MiB mapping 69 to 3.5 MB on FreeBSD, 68 to 2.4 MB on
     * illumos, bytes unchanged; on anonymous memory it changes nothing). */
    (void)msync((void *)lo, hi - lo, MS_INVALIDATE);
    pend_skip(lo, hi);
#if defined(__FreeBSD__)
    held_skip(lo, hi);
#endif
#endif
#elif TN_WIN32
    /* A mapping not read in yet does not read the range in later, and the
     * pages already read leave the working set: VirtualUnlock on pages that
     * are not locked removes them from it (and then fails with
     * ERROR_NOT_LOCKED, as documented). They stay in the system's file
     * cache, counted as available, and read back the file's bytes. Partial
     * pages at either end are kept. */
    if (!p || !n) return;
    const uintptr_t a = (uintptr_t)p;
    const uintptr_t lo = (a + 4095) & ~(uintptr_t)4095, hi = (a + n) & ~(uintptr_t)4095;
    pend_skip(a, a + n);
    if (hi > lo) (void)VirtualUnlock((LPVOID)lo, hi - lo);
#else
    /* shortcut: macOS, OpenBSD and NetBSD keep the pages, as no host of ours
     * runs them to measure the call that drops them without changing the
     * bytes; measure it there before adding it. A mapping not read in yet
     * does not read the range in later (the loader converted it). */
    if (p && n) pend_skip((uintptr_t)p, (uintptr_t)p + n);
#endif
}

size_t mapped_file_granule(void) {
    /* DAVROS_TEST_GRANULE (bytes) stands in for it in tests. */
    const char *fake = getenv("DAVROS_TEST_GRANULE");
    if (fake && *fake && atoll(fake) > 0) return (size_t)atoll(fake);
#if defined(__linux__)
    return (size_t)2 << 20;
#elif TN_POSIX
    long pg = sysconf(_SC_PAGESIZE);
    return pg > 0 ? (size_t)pg : 4096;
#else
    return 4096;
#endif
}

/* shortcut: nothing on Windows, and nothing that can fire on illumos, so a
 * resident model whose pages are evicted later gets no hints there. illumos
 * counts no fault of a file mapped from ZFS, in getrusage or in
 * /proc/self/usage (lixi, 2026-12-27: 512 MiB read from the disk, both
 * counters unchanged; on tmpfs both count). Add a hard-fault count when a
 * Windows host shows that case; illumos needs another signal (mincore over
 * the mapping costs what the hint does). */
void mapped_file_fault_check(void) {
#if TN_POSIX
    if (mapped_file_hints_wanted()) return;
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return;
    long long now = (long long)ru.ru_majflt;
    long long last = atomic_exchange(&g_majflt, now);
    if (last < 0) return;
    if (now - last < FAULT_PAGES_PER_PASS) {
        atomic_store(&g_heavy, 0);
        return;
    }
    if (atomic_fetch_add(&g_heavy, 1) + 1 < FAULT_PASSES) return;
    if (atomic_exchange(&g_hints, HINTS_PAGING) == HINTS_PAGING) return;
    DLOG_WARN("[mmap] {} pages of mapped files were read from disk in the last forward pass, "
              "and {} or more in each of the {} before it: the model no longer stays in memory, "
              "so MoE layers ask the OS to read their experts in from now on", now - last,
              FAULT_PAGES_PER_PASS, FAULT_PASSES - 1);
#endif
}
