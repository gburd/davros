/*
 * memory/expert_cache.c: see memory/expert_cache.h.
 *
 * State and locking. One mutex guards the slot table and the index from
 * (layer, expert) to slot. A read fiber copies the file into a slot outside
 * the mutex: the slot is LOADING and pinned by its requester (or, for a
 * read-ahead, LOADING alone), so nobody else writes it or reuses it
 * meanwhile. The fiber that finishes a slot's last read sets its state
 * under the mutex and then leaves the slot's gate.
 *
 * Each slot has one xtc_gate, made with the slot and reused for every
 * fill: start_read enters it once, under the mutex, before the first read
 * fiber is spawned (an enter after the fiber could have left would leave
 * the count stuck at 1), and the fiber that ends the fill leaves it. A
 * forward pass waits by draining the gate with the mutex dropped, then
 * reads the state under the mutex: the gate says only that the reads are
 * over, the state says whether they worked. The waiter's pin is what keeps
 * the slot from being refilled while it drains (pick_victim skips pinned
 * and LOADING slots). xtc_gate_drain parks a fiber or blocks a plain
 * thread, so the forward pass may run on either. A gate is never shut
 * down: a closed gate refuses every later enter.
 */
/* O_DIRECT (expert_cache_fd_direct) is declared by glibc only under
 * _GNU_SOURCE, which must come before the first system header. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "memory/expert_cache.h"
#include "core/platform.h"
#include "memory/aligned_alloc.h"
#include "memory/mapped_file.h"

#include <xtc.h>
#include <xtc_aio.h>
#include <xtc_fs.h>
#include <xtc_inject.h>
#include <xtc_loop.h>
#include <xtc_proc.h>
#include <xtc_runtime.h>
#include <xtc_sync.h>

#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Bytes per xtc_aio op: its length is 32 bits, and 64 MiB keeps one op's
 * latency in the range of a layer's compute. */
#define EC_IO_CHUNK ((size_t)64 << 20)
/* Saturating use count of a slot: CLOCK takes one off per sweep, so an
 * expert used EC_USES_MAX times since its last eviction check survives that
 * many sweeps. */
#define EC_USES_MAX 3

enum { SLOT_FREE = 0, SLOT_LOADING, SLOT_READY, SLOT_FAILED };

typedef struct {
    int      layer, expert;   /* what the slot holds (-1: nothing) */
    int      state;
    int      pending;         /* LOADING: 1 while its reads are in flight */
    int      failed;          /* LOADING: a read failed */
    int64_t  t_start;         /* LOADING: when the reads were handed to the loop */
    int      pins;            /* acquires using it now */
    int      uses;            /* CLOCK's count */
    xtc_gate_t *gate;         /* entered while a fill is in flight */
    uint8_t *mem;             /* slot_bytes, aligned for direct I/O */
    size_t   at[3];           /* offsets of gate, up and down inside mem */
} Slot;

/* One expert's reads: its three matrices, each into its place in a slot.
 * Owned by the fiber that runs it. */
typedef struct {
    ExpertCache *c;
    int          slot;
    int          fd[3];      /* the file each matrix is read from */
    uint64_t     lo[3];      /* aligned file offset each matrix's read starts at */
    size_t       span[3];    /* aligned length */
    size_t       need[3];    /* bytes from lo the matrix needs (the rest is padding) */
    size_t       pos[3];     /* where the read lands inside the slot */
} ReadJob;

struct ExpertCache {
    ExpertCacheOpts opts;
    int            *fds;            /* [opts.n_paths]: -1 when not open */
    int             direct;
    size_t          align;          /* direct I/O alignment (1 when buffered) */
    size_t          io_chunk;       /* bytes per read request (opts.io_chunk, aligned) */
    size_t          slot_cap;       /* bytes of each slot's buffer */
    int             n_slots;
    Slot           *slots;
    int            *index;          /* [n_layers][n_experts]: slot or -1 */
    uint64_t       *picks;          /* [n_layers][n_experts]: acquires (expert_cache_picks) */
    int             hand;           /* CLOCK */
    pthread_mutex_t mu;
    /* The read loop: one OS thread runs it; a keeper fiber parks on `stop`
     * so the loop does not end while no read is in flight. */
    xtc_loop_t     *loop;
    pthread_t       thread;
    xtc_notify_t   *stop;
    int             thread_ok;
    ExpertCacheStats st;            /* under mu */
};

static int64_t now_ns(void) { return xtc_clock_mono(); }

int expert_cache_slots_for(size_t budget_bytes, size_t slot_bytes) {
    if (slot_bytes == 0) return 0;
    size_t n = budget_bytes / slot_bytes;
    return n > (size_t)1 << 24 ? 1 << 24 : (int)n;
}

/* ── the read loop ──────────────────────────────────────────────────── */

/* The chunks of one read, at most EC_IO_CHUNK each (a uint32 length). */
#define EC_REQS_MAX 16

/* Reads the expert's three matrices into the slot with one xtc_aio_preadn,
 * so they are in flight together from one fiber; a matrix larger than
 * io_chunk is several requests. A read that ends at the end of the file
 * comes back short: that is fine once the `need` bytes the matrix uses are
 * in. Returns 0, or -1 on an error, a matrix larger than the requests
 * allow, or a short read before `need`. */
static int read_expert(ExpertCache *c, const ReadJob *j) {
    uint8_t *mem = c->slots[j->slot].mem;
    xtc_aio_req_t req[EC_REQS_MAX];
    int mat[EC_REQS_MAX], n = 0;
    for (int m = 0; m < 3; m++) {
        for (size_t done = 0; done < j->span[m]; done += c->io_chunk) {
            if (n == EC_REQS_MAX) return -1;
            const size_t left = j->span[m] - done;
            req[n] = (xtc_aio_req_t)XTC_AIO_REQ_INIT;
            req[n].fd = j->fd[m];
            req[n].len = (uint32_t)(left < c->io_chunk ? left : c->io_chunk);
            req[n].buf = mem + j->pos[m] + done;
            req[n].off = (int64_t)(j->lo[m] + done);
            mat[n++] = m;
        }
    }
    if (xtc_aio_preadn(req, n) != XTC_OK) return -1;
    /* Each matrix's bytes, counted up to its first short or failed chunk. */
    size_t got[3] = { 0, 0, 0 };
    int stopped[3] = { 0, 0, 0 };
    for (int i = 0; i < n; i++) {
        const int m = mat[i];
        if (stopped[m]) continue;
        if (req[i].res < 0) return -1;
        got[m] += (size_t)req[i].res;
        if (req[i].res < (int64_t)req[i].len) stopped[m] = 1;
    }
    for (int m = 0; m < 3; m++)
        if (got[m] < j->need[m]) return -1;
    return 0;
}

/* The slot layout of an expert: each matrix's read, widened to the
 * alignment, lands at a multiple of the alignment inside the slot, and
 * at[m] says where the matrix's first byte is. Returns the slot bytes the
 * expert needs. */
static size_t slot_layout(const ExpertCache *c, const ExpertSrc *s, size_t at[3], uint64_t lo[3],
                          size_t span[3], size_t pos_out[3]) {
    const size_t a = c->align;
    size_t pos = 0;
    for (int m = 0; m < 3; m++) {
        lo[m] = s->off[m] / a * a;
        uint64_t hi = (s->off[m] + s->bytes[m] + a - 1) / a * a;
        span[m] = (size_t)(hi - lo[m]);
        pos_out[m] = pos;
        at[m] = pos + (size_t)(s->off[m] - lo[m]);
        pos += span[m];
    }
    return pos;
}

static void read_fiber(void *arg) {
    ReadJob *j = (ReadJob *)arg;
    ExpertCache *c = j->c;
    Slot *sl = &c->slots[j->slot];
    int ok = read_expert(c, j) == 0;
    /* tests: an expert's reads just finished (an attached test fails them) */
    XTC_INJECTION_POINT("davros.expert_cache.read_done");
    if (ok && xtc_inject_has_attachment("davros.expert_cache.fail_read")) ok = 0;
    pthread_mutex_lock(&c->mu);
    if (!ok) sl->failed = 1;
    else c->st.read_bytes += j->span[0] + j->span[1] + j->span[2];
    const int last = --sl->pending == 0;
    if (last) {
        sl->state = sl->failed ? SLOT_FAILED : SLOT_READY;
        c->st.read_ns += now_ns() - sl->t_start;
    }
    pthread_mutex_unlock(&c->mu);
    /* After the state is set: a waiter whose drain returns reads it. */
    if (last) (void)xtc_gate_leave(sl->gate);
    free(j);
}

/* Parks until expert_cache_destroy signals `stop`, so the loop stays up
 * between reads. */
static void keeper_fiber(void *arg) {
    ExpertCache *c = (ExpertCache *)arg;
    (void)xtc_notify_wait(c->stop, -1);
}

static void *loop_main(void *arg) {
    ExpertCache *c = (ExpertCache *)arg;
    (void)xtc_loop_run(c->loop);
    return NULL;
}

/* Hands the reads of slot `slot` to the loop: one fiber per expert,
 * issuing its three matrices together (xtc_aio_preadn), so a layer's picks
 * are all in flight at once. Under mu. Returns 0, or -1 when the expert
 * does not fit a slot, names no file of the cache's, or no fiber could
 * start (the caller then serves the expert from the mapping). */
static int start_read(ExpertCache *c, int slot, const ExpertSrc *src) {
    Slot *sl = &c->slots[slot];
    uint64_t lo[3];
    size_t span[3], pos[3];
    if (slot_layout(c, src, sl->at, lo, span, pos) > c->slot_cap) return -1;
    for (int m = 0; m < 3; m++)
        if (src->file[m] < 0 || src->file[m] >= c->opts.n_paths) return -1;
    ReadJob *j = (ReadJob *)malloc(sizeof(*j));
    if (!j) return -1;
    j->c = c;
    j->slot = slot;
    for (int m = 0; m < 3; m++) {
        j->fd[m] = c->fds[src->file[m]];
        j->lo[m] = lo[m];
        j->span[m] = span[m];
        j->need[m] = (size_t)(src->off[m] + src->bytes[m] - lo[m]);
        j->pos[m] = pos[m];
    }
    /* Before the fiber can run (see the top of the file). A gate that is
     * never shut down always admits. */
    (void)xtc_gate_enter(sl->gate);
    sl->pending = 1;
    sl->failed = 0;
    sl->t_start = now_ns();
    xtc_proc_opts_t po = XTC_PROC_OPTS_INIT;
    po.name = "expert-read";
    xtc_pid_t pid;
    if (xtc_proc_spawn(c->loop, read_fiber, j, &po, &pid) != XTC_OK) {
        free(j);
        sl->pending = 0;
        (void)xtc_gate_leave(sl->gate);
        return -1;
    }
    return 0;
}

/* ── slots ──────────────────────────────────────────────────────────── */

static int *index_at(ExpertCache *c, int layer, int expert) {
    return &c->index[(size_t)layer * (size_t)c->opts.n_experts + (size_t)expert];
}

/* A slot to reuse, by CLOCK over the unpinned ones: a free slot at once, a
 * used one once its count reaches 0. With `gentle`, a slot whose count is
 * not 0 is never taken (a prefetch must not push out what the forward pass
 * uses). Returns -1 when every slot is pinned or loading. Under mu. */
static int pick_victim(ExpertCache *c, int gentle) {
    for (int pass = 0; pass < 2 * (EC_USES_MAX + 1) * c->n_slots; pass++) {
        int i = c->hand;
        c->hand = (c->hand + 1) % c->n_slots;
        Slot *s = &c->slots[i];
        if (s->pins > 0 || s->state == SLOT_LOADING) continue;
        if (s->state == SLOT_FREE || s->state == SLOT_FAILED) return i;
        if (s->uses == 0) return i;
        if (gentle) {
            if (pass >= c->n_slots) return -1;
            continue;
        }
        s->uses--;
    }
    return -1;
}

/* Gives slot i to (layer, expert): drops the slot's previous owner from the
 * index. Under mu. */
static void claim(ExpertCache *c, int i, int layer, int expert) {
    Slot *s = &c->slots[i];
    if (s->layer >= 0) {
        *index_at(c, s->layer, s->expert) = -1;
        if (s->state == SLOT_READY) c->st.evictions++;
    }
    s->layer = layer;
    s->expert = expert;
    s->state = SLOT_LOADING;
    s->uses = 1;
    *index_at(c, layer, expert) = i;
}

/* Unclaims a slot whose read never started. Under mu. */
static void unclaim(ExpertCache *c, int i) {
    Slot *s = &c->slots[i];
    *index_at(c, s->layer, s->expert) = -1;
    s->layer = s->expert = -1;
    s->state = SLOT_FREE;
}

/* ── public ─────────────────────────────────────────────────────────── */

int expert_cache_fd_direct(int fd) {
#if defined(O_DIRECT)
    const int fl = fcntl(fd, F_GETFL);
    return fl >= 0 && (fl & O_DIRECT) != 0;
#elif defined(_WIN32)
    /* libxtc ignores XTC_FS_DIRECT on Windows: its open is buffered. */
    (void)fd;
    return 0;
#else
    /* shortcut: macOS (F_NOCACHE) and illumos (directio) cannot report an
     * fd's mode back, so the open is trusted there; check it when libxtc
     * can say. */
    (void)fd;
    return 1;
#endif
}

/* Set once the "buffered reads" line has been printed (one per process). */
static atomic_int g_said_buffered;

/* Opens one file of the model into *fd: for direct I/O when asked, with
 * *direct and *align what that fd allows (0 and 1 when buffered). Returns 0,
 * or -1 when it cannot be opened. */
static int open_one(const char *path, int want_direct, int *fd, int *direct, size_t *align) {
    *direct = 0;
    *align = 1;
    if (want_direct && xtc_fs_open(path, XTC_FS_READ | XTC_FS_DIRECT, fd) == XTC_OK) {
        /* libxtc v2026.11.29 opens the fd buffered on Linux with glibc and
         * says nothing (libxtc report 30): the fd's own flags decide. */
        if (!expert_cache_fd_direct(*fd)) return 0;
        size_t mem = 0, off = 0, len = 0;
        (void)xtc_fs_dio_align(*fd, &mem, &off, &len);
        size_t a = mem > off ? mem : off;
        *align = a > len ? a : len;
        *direct = 1;
        return 0;
    }
    return xtc_fs_open(path, XTC_FS_READ, fd) == XTC_OK ? 0 : -1;
}

/* Opens every file of the model. The reads take direct I/O's alignment only
 * when every fd reads past the page cache: one file system that refuses it
 * makes them all buffered (an aligned read on a buffered fd is fine, an
 * unaligned one on a direct fd fails). Returns 0, or -1 when a file cannot
 * be opened (with the reason). */
static int open_files(ExpertCache *c) {
    int all_direct = c->opts.direct;
    size_t align = 1;
    for (int i = 0; i < c->opts.n_paths; i++) {
        int d = 0;
        size_t a = 1;
        if (open_one(c->opts.paths[i], c->opts.direct, &c->fds[i], &d, &a) != 0) {
            c->fds[i] = -1;
            fprintf(stderr, "[expert-stream] cannot open %s\n", c->opts.paths[i]);
            return -1;
        }
        all_direct &= d;
        if (a > align) align = a;
    }
    c->direct = all_direct;
    c->align = all_direct ? align : 1;
    if (c->opts.direct && !all_direct && !atomic_exchange(&g_said_buffered, 1))
#if defined(_WIN32)
        fprintf(stderr, "[expert-stream] buffered reads: libxtc opens no file for direct I/O on "
                        "Windows, so each expert read also stays in the page cache\n");
#else
        fprintf(stderr, "[expert-stream] buffered reads (libxtc report 30): the file was "
                        "opened for direct I/O, but the fd reads through the page cache\n");
#endif
    return 0;
}

/* io_uring workers for the read loop's ring. libxtc caps each ring's
 * bounded io-wq pool at 4 by default (for carrier rings that mostly poll
 * sockets); a direct read the kernel cannot run inline (btrfs over dm-crypt
 * punts them all) waits for one of those 4, while a layer has top-k x 3
 * reads to start at once. The cap is read when a ring is created, so it is
 * raised for this loop's ring only and put back. Other backends ignore it. */
#define EC_IOWQ_WORKERS 32u

static int start_loop(ExpertCache *c) {
    unsigned bound = 0, unbound = 0;
    xtc_runtime_get_iowq_workers(&bound, &unbound);
    xtc_runtime_set_iowq_workers(EC_IOWQ_WORKERS, unbound);
    const int lrc = xtc_loop_create(&c->loop);
    xtc_runtime_set_iowq_workers(bound, unbound);
    if (lrc != XTC_OK) return -1;
    if (xtc_notify_create(NULL, &c->stop) != XTC_OK) return -1;
    xtc_proc_opts_t po = XTC_PROC_OPTS_INIT;
    po.name = "expert-io";
    xtc_pid_t pid;
    if (xtc_proc_spawn(c->loop, keeper_fiber, c, &po, &pid) != XTC_OK) return -1;
    if (pthread_create(&c->thread, NULL, loop_main, c) != 0) return -1;
    c->thread_ok = 1;
    return 0;
}

ExpertCache *expert_cache_create(const ExpertCacheOpts *o) {
    if (!o || !o->paths || o->n_paths < 1 || o->n_paths > EXPERT_CACHE_MAX_FILES || !o->src ||
        o->n_layers <= 0 || o->n_experts <= 0 || o->slot_bytes == 0 || o->min_slots <= 0)
        return NULL;
    ExpertCache *c = (ExpertCache *)calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->opts = *o;
    c->fds = (int *)malloc((size_t)o->n_paths * sizeof(int));
    if (!c->fds) {
        free(c);
        return NULL;
    }
    for (int i = 0; i < o->n_paths; i++) c->fds[i] = -1;
    c->io_chunk = o->io_chunk && o->io_chunk < EC_IO_CHUNK ? o->io_chunk : EC_IO_CHUNK;
    pthread_mutex_init(&c->mu, NULL);
    if (open_files(c) != 0) {
        expert_cache_destroy(c);
        return NULL;
    }
    /* A direct read's requests start on the alignment. */
    c->io_chunk = (c->io_chunk + c->align - 1) / c->align * c->align;
    /* Each matrix's read is widened to the alignment on both ends. */
    const size_t per_slot = o->slot_bytes + 3 * 2 * c->align;
    c->slot_cap = per_slot;
    c->n_slots = expert_cache_slots_for(o->budget_bytes, per_slot);
    size_t n_index;
    if (c->n_slots < o->min_slots ||
        tn_size_mul_overflow((size_t)o->n_layers, (size_t)o->n_experts, &n_index)) {
        fprintf(stderr, "[expert-stream] a cache of %zu MiB holds %d experts of %zu KiB; it needs "
                        "at least %d (one layer's picks and one more)\n",
                o->budget_bytes >> 20, c->n_slots, per_slot >> 10, o->min_slots);
        expert_cache_destroy(c);
        return NULL;
    }
    c->slots = (Slot *)calloc((size_t)c->n_slots, sizeof(Slot));
    c->index = (int *)malloc(n_index * sizeof(int));
    c->picks = (uint64_t *)calloc(n_index, sizeof(uint64_t));
    if (!c->slots || !c->index || !c->picks) {
        expert_cache_destroy(c);
        return NULL;
    }
    for (size_t i = 0; i < n_index; i++) c->index[i] = -1;
    const size_t mem_align = c->align > 64 ? c->align : 64;
    for (int i = 0; i < c->n_slots; i++) {
        c->slots[i].layer = c->slots[i].expert = -1;
        c->slots[i].mem = (uint8_t *)tn_aligned_alloc(per_slot, mem_align);
        if (!c->slots[i].mem || xtc_gate_create(&c->slots[i].gate) != XTC_OK) {
            fprintf(stderr, "[expert-stream] out of memory for slot %d of %d\n", i, c->n_slots);
            expert_cache_destroy(c);
            return NULL;
        }
    }
    if (start_loop(c) != 0) {
        fprintf(stderr, "[expert-stream] cannot start the read loop\n");
        expert_cache_destroy(c);
        return NULL;
    }
    c->st.n_slots = c->n_slots;
    c->st.direct = c->direct;
    return c;
}

void expert_cache_destroy(ExpertCache *c) {
    if (!c) return;
    if (c->thread_ok) {
        /* Reads in flight finish first: their fibers keep the loop alive
         * after the keeper returns. */
        (void)xtc_notify_signal(c->stop);
        (void)pthread_join(c->thread, NULL);
    }
    if (c->loop) xtc_loop_destroy(c->loop);
    if (c->stop) xtc_notify_destroy(c->stop);
    if (c->slots)
        for (int i = 0; i < c->n_slots; i++) {
            tn_aligned_free(c->slots[i].mem);
            xtc_gate_destroy(c->slots[i].gate);
        }
    free(c->slots);
    free(c->index);
    free(c->picks);
    for (int i = 0; c->fds && i < c->opts.n_paths; i++)
        if (c->fds[i] >= 0) (void)xtc_fs_close(c->fds[i]);
    free(c->fds);
    pthread_mutex_destroy(&c->mu);
    free(c);
}

/* Pins (layer, e) and starts its read when it is not cached. Returns the
 * slot, or -1 when it will be served from the mapping. Under mu. */
static int pin_one(ExpertCache *c, int layer, int e) {
    int *ix = index_at(c, layer, e);
    c->picks[ix - c->index]++;
    /* A read that failed with nobody waiting on it (a read-ahead) is tried
     * again. */
    if (*ix >= 0 && c->slots[*ix].state == SLOT_FAILED && c->slots[*ix].pins == 0)
        unclaim(c, *ix);
    if (*ix >= 0) {
        Slot *s = &c->slots[*ix];
        s->pins++;
        if (s->uses < EC_USES_MAX) s->uses++;
        if (s->state == SLOT_READY) c->st.hits++;
        else c->st.waits++;
        return *ix;
    }
    int v = pick_victim(c, 0);
    if (v < 0) {
        c->st.fallbacks++;
        return -1;
    }
    ExpertSrc src;
    if (c->opts.src(c->opts.src_user, layer, e, &src) != 0) {
        c->st.fallbacks++;
        return -1;
    }
    claim(c, v, layer, e);
    c->slots[v].pins = 1;
    if (start_read(c, v, &src) != 0) {
        unclaim(c, v);
        c->slots[v].pins = 0;
        c->st.fallbacks++;
        return -1;
    }
    c->st.misses++;
    return v;
}

int expert_cache_acquire(ExpertCache *c, int layer, const int *experts, int n, ExpertRef *refs) {
    if (!c || !experts || !refs || n < 0 || layer < 0 || layer >= c->opts.n_layers) return -1;
    pthread_mutex_lock(&c->mu);
    for (int i = 0; i < n; i++) {
        const int e = experts[i];
        memset(&refs[i], 0, sizeof(refs[i]));
        refs[i].slot = -1;
        if (e < 0 || e >= c->opts.n_experts) continue;
        refs[i].slot = pin_one(c, layer, e);
    }
    pthread_mutex_unlock(&c->mu);
    return 0;
}

/* The mapping's pointers for expert e of layer (NULL ones when the table has
 * no such expert). */
static void mapped_ptrs(ExpertCache *c, int layer, int e, ExpertRef *r) {
    ExpertSrc src;
    if (c->opts.src(c->opts.src_user, layer, e, &src) != 0) return;
    /* The model maps lazily under MADV_RANDOM in this mode: without the hint
     * the kernels would fault the expert in 4 KiB at a time. */
    for (int m = 0; m < 3; m++) {
        r->p[m] = src.mapped[m];
        mapped_file_willneed(src.mapped[m], src.bytes[m]);
    }
}

/* Set once the "read did not finish" line has been printed. */
static atomic_int g_said_slow;

void expert_cache_wait(ExpertCache *c, int layer, const int *experts, int n, ExpertRef *refs) {
    int64_t t0 = 0, deadline = 0;
    pthread_mutex_lock(&c->mu);
    for (int i = 0; i < n; i++) {
        const int e = experts[i];
        if (e < 0 || e >= c->opts.n_experts) continue;
        ExpertRef *r = &refs[i];
        if (r->slot < 0) {
            pthread_mutex_unlock(&c->mu);
            mapped_ptrs(c, layer, e, r);
            pthread_mutex_lock(&c->mu);
            continue;
        }
        Slot *s = &c->slots[r->slot];
        if (s->state == SLOT_LOADING) {
            /* One deadline for the whole call: a layer waits at most
             * EXPERT_CACHE_WAIT_NS however many of its reads hang. */
            if (!t0) {
                t0 = now_ns();
                deadline = t0 + EXPERT_CACHE_WAIT_NS;
            }
            pthread_mutex_unlock(&c->mu);
            const int64_t left = deadline - now_ns();
            (void)xtc_gate_drain(s->gate, left > 0 ? left : 0);
            pthread_mutex_lock(&c->mu);
        }
        if (s->state == SLOT_READY) {
            for (int m = 0; m < 3; m++) r->p[m] = s->mem + s->at[m];
            continue;
        }
        /* A failed read, or one still running at the deadline: the expert
         * comes from the mapping. A failed slot goes back to the pool once
         * unpinned (nobody can be waiting for READY on it then); a slot
         * still LOADING stays claimed, and pick_victim skips it until its
         * read ends. */
        if (s->state == SLOT_LOADING && !atomic_exchange(&g_said_slow, 1))
            fprintf(stderr, "[expert-stream] an expert read did not finish in %.0f s; served "
                            "from the mapping\n", (double)EXPERT_CACHE_WAIT_NS / 1e9);
        c->st.fallbacks++;
        s->pins--;
        if (s->state == SLOT_FAILED && s->pins == 0) unclaim(c, r->slot);
        r->slot = -1;
        pthread_mutex_unlock(&c->mu);
        mapped_ptrs(c, layer, e, r);
        pthread_mutex_lock(&c->mu);
    }
    if (t0) c->st.wait_ns += now_ns() - t0;
    pthread_mutex_unlock(&c->mu);
}

void expert_cache_release(ExpertCache *c, const ExpertRef *refs, int n) {
    if (!c || !refs) return;
    pthread_mutex_lock(&c->mu);
    for (int i = 0; i < n; i++)
        if (refs[i].slot >= 0 && c->slots[refs[i].slot].pins > 0) c->slots[refs[i].slot].pins--;
    pthread_mutex_unlock(&c->mu);
}

void expert_cache_prefetch(ExpertCache *c, int layer, const int *experts, int n) {
    if (!c || !experts || layer < 0 || layer >= c->opts.n_layers) return;
    pthread_mutex_lock(&c->mu);
    for (int i = 0; i < n; i++) {
        const int e = experts[i];
        if (e < 0 || e >= c->opts.n_experts || *index_at(c, layer, e) >= 0) continue;
        int v = pick_victim(c, 1);
        if (v < 0) break;
        ExpertSrc src;
        if (c->opts.src(c->opts.src_user, layer, e, &src) != 0) continue;
        claim(c, v, layer, e);
        c->slots[v].uses = 0;   /* a guess: the first sweep may take it back */
        if (start_read(c, v, &src) != 0) unclaim(c, v);
        else c->st.prefetched++;
    }
    pthread_mutex_unlock(&c->mu);
}

void expert_cache_stats(const ExpertCache *c, ExpertCacheStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!c) return;
    pthread_mutex_lock((pthread_mutex_t *)&c->mu);
    *out = c->st;
    pthread_mutex_unlock((pthread_mutex_t *)&c->mu);
}

void expert_cache_picks(const ExpertCache *c, uint64_t *out) {
    if (!c || !out) return;
    pthread_mutex_lock((pthread_mutex_t *)&c->mu);
    memcpy(out, c->picks, (size_t)c->opts.n_layers * (size_t)c->opts.n_experts * sizeof(*out));
    pthread_mutex_unlock((pthread_mutex_t *)&c->mu);
}

/* Experts expert_cache_preload reads before it waits for them: enough to
 * keep the disk busy. Each batch waits at most EC_PRELOAD_WAIT_NS: at start
 * no forward pass is waiting, so the bound is only for a read that hangs. */
#define EC_PRELOAD_BATCH 64
#define EC_PRELOAD_WAIT_NS ((int64_t)30000000000)

/* The next free, unpinned slot at or after *from (advancing it), or -1.
 * Under mu. */
static int next_free_slot(ExpertCache *c, int *from) {
    for (; *from < c->n_slots; ++*from) {
        const Slot *s = &c->slots[*from];
        if (s->state == SLOT_FREE && s->pins == 0) return (*from)++;
    }
    return -1;
}

/* One batch of expert_cache_preload: claims a free slot for each expert not
 * cached yet, from *next on, pins it and starts its read, until the batch
 * is full, the list ends or no slot is free (*full set). The slots go into
 * got[] (at most EC_PRELOAD_BATCH). Under mu. Returns how many. */
static int preload_start(ExpertCache *c, const int *layers, const int *experts, int n, int *next,
                         int *cursor, int *full, int *got) {
    int k = 0;
    for (; *next < n && k < EC_PRELOAD_BATCH; ++*next) {
        const int l = layers[*next], e = experts[*next];
        if (l < 0 || l >= c->opts.n_layers || e < 0 || e >= c->opts.n_experts) continue;
        if (*index_at(c, l, e) >= 0) continue;
        ExpertSrc src;
        if (c->opts.src(c->opts.src_user, l, e, &src) != 0) continue;
        const int v = next_free_slot(c, cursor);
        if (v < 0) {
            *full = 1;
            break;
        }
        claim(c, v, l, e);
        c->slots[v].pins = 1;
        if (start_read(c, v, &src) != 0) {
            unclaim(c, v);
            c->slots[v].pins = 0;
            continue;
        }
        got[k++] = v;
    }
    return k;
}

int expert_cache_preload(ExpertCache *c, const int *layers, const int *experts, int n) {
    if (!c || !layers || !experts || n <= 0) return 0;
    int next = 0, cursor = 0, full = 0, done = 0;
    int got[EC_PRELOAD_BATCH];
    while (next < n && !full) {
        /* Start a batch, then wait for it with the mutex dropped: each slot
         * is pinned and LOADING, so nobody else takes it meanwhile. */
        pthread_mutex_lock(&c->mu);
        const int k = preload_start(c, layers, experts, n, &next, &cursor, &full, got);
        pthread_mutex_unlock(&c->mu);
        const int64_t deadline = now_ns() + EC_PRELOAD_WAIT_NS;
        for (int i = 0; i < k; i++) {
            const int64_t left = deadline - now_ns();
            (void)xtc_gate_drain(c->slots[got[i]].gate, left > 0 ? left : 0);
        }
        /* A read still running at the bound keeps its slot and lands later
         * (it is not counted); a failed one gives the slot back. */
        pthread_mutex_lock(&c->mu);
        for (int i = 0; i < k; i++) {
            Slot *s = &c->slots[got[i]];
            s->pins--;
            if (s->state == SLOT_FAILED && s->pins == 0) unclaim(c, got[i]);
            if (s->state == SLOT_READY) {
                c->st.preloaded++;
                done++;
            }
        }
        pthread_mutex_unlock(&c->mu);
    }
    return done;
}
