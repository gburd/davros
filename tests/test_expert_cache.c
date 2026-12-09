/*
 * tests/test_expert_cache.c: --expert-stream (memory/expert_cache.c,
 * transformer/moe_stream.c).
 *
 *   - the cache alone, over a file of known bytes: a miss reads the expert's
 *     three matrices to the right place (unaligned offsets, direct and
 *     buffered), a second acquire hits, CLOCK evicts an unpinned slot and
 *     never a pinned one, every slot pinned serves from the mapping, a failed
 *     read (fault injection) serves from the mapping, a read that does not
 *     finish is waited for only so long, and the counters add up;
 *   - a qwen3moe model written to a GGUF (Q8_0 experts), loaded the way the
 *     CLI loads it: the logits of a one-row decode and of a batched prefill
 *     with the experts streamed through a 3-expert cache are the same bits
 *     as from the mapping, with and without the next layer read ahead, and
 *     with every read failed.
 */
/* O_DIRECT (the direct-read checks) is declared by glibc only under
 * _GNU_SOURCE, before the first system header. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "test_harness.h"

#include "cli/model_load.h"
#include "core/gguf_reader.h"
#include "kv_cache/sliding_window.h"
#include "math/simd_dispatch.h"
#include "memory/expert_cache.h"
#include "memory/mapped_file.h"
#include "quant/gguf_write.h"
#include "quant/kquant.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"
#include "transformer/forward.h"
#include "transformer/moe_stream.h"

#include <xtc_aio.h>
#include <xtc_fs.h>
#include <xtc_inject.h>
#include <xtc_inspect.h>
#include <xtc_loop.h>
#include <xtc_proc.h>

#include <pthread.h>
#include <stdatomic.h>

#include <fcntl.h>
#if TN_POSIX
#include <unistd.h>
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* _GNU_SOURCE (above) lets glibc 2.43 define strstr as a C23 _Generic
 * macro, which clang -std=c99 -Wpedantic reports as a C11 extension; the
 * plain function is what this file means (as in isolate.c). */
#undef strstr

/* libxtc report 45: on Windows, xtc_aio_preadn parks for good when IOCP
 * finishes its reads inline (a cached ReadFile posts no completion), and
 * every expert read hangs with it. preadn_parks() reads a just-written file
 * that way from a fiber on a loop of its own and gives it 5 s: 1 when the
 * read did not finish (the bug is there), 0 when it did. The loop thread of
 * a hung read is left behind, parked. */
typedef struct {
    const char *path;
    xtc_loop_t *loop;
    atomic_int  done;
} PreadnProbe;

static void preadn_probe_fiber(void *arg) {
    PreadnProbe *p = (PreadnProbe *)arg;
    static uint8_t buf[2][4096];
    int fd = -1;
    if (xtc_fs_open(p->path, XTC_FS_READ, &fd) == XTC_OK) {
        xtc_aio_req_t r[2] = { XTC_AIO_REQ_INIT, XTC_AIO_REQ_INIT };
        for (int i = 0; i < 2; i++) {
            r[i].fd = fd;
            r[i].buf = buf[i];
            r[i].len = (uint32_t)sizeof(buf[i]);
            r[i].off = (int64_t)i * (int64_t)sizeof(buf[i]);
        }
        (void)xtc_aio_preadn(r, 2);
        (void)xtc_fs_close(fd);
    }
    atomic_store(&p->done, 1);
}

static void *preadn_probe_loop(void *arg) {
    PreadnProbe *p = (PreadnProbe *)arg;
    (void)xtc_loop_run(p->loop);
    return NULL;
}

static int preadn_parks(void) {
    static PreadnProbe p;   /* static: a hung probe's thread keeps using it */
    static uint8_t data[8192];
    p.path = tn_test_tmp("expert_cache_preadn_probe.bin");
    FILE *f = fopen(p.path, "wb");
    if (!f || fwrite(data, 1, sizeof(data), f) != sizeof(data)) {
        if (f) fclose(f);
        return 0;   /* no probe: run the test, which reports what fails */
    }
    fclose(f);
    xtc_proc_opts_t po = XTC_PROC_OPTS_INIT;
    xtc_pid_t pid;
    pthread_t th;
    if (xtc_loop_create(&p.loop) != XTC_OK ||
        xtc_proc_spawn(p.loop, preadn_probe_fiber, &p, &po, &pid) != XTC_OK ||
        pthread_create(&th, NULL, preadn_probe_loop, &p) != 0)
        return 0;
    for (int i = 0; i < 500 && !atomic_load(&p.done); i++) (void)xtc_thrd_sleep_ns(10000000);
    if (!atomic_load(&p.done)) return 1;
    (void)pthread_join(th, NULL);
    xtc_loop_destroy(p.loop);
    remove(p.path);
    return 0;
}

/* ── the cache alone ───────────────────────────────────────────────────── */

#define FC_LAYERS 2
#define FC_EXPERTS 6
#define FC_MAT 5000   /* bytes of each matrix: not a multiple of any alignment */
#define FC_GAP 123    /* bytes between matrices in the file */

typedef struct {
    const uint8_t *file;   /* the file's bytes, as the mapping would hold them */
} FileSrc;

static uint64_t fc_off(int layer, int e, int m) {
    return 777 + (((uint64_t)layer * FC_EXPERTS + (uint64_t)e) * 3 + (uint64_t)m) *
                     (FC_MAT + FC_GAP);
}

static int fc_src(void *user, int layer, int e, ExpertSrc *out) {
    const FileSrc *f = (const FileSrc *)user;
    if (layer < 0 || layer >= FC_LAYERS || e < 0 || e >= FC_EXPERTS) return -1;
    for (int m = 0; m < 3; m++) {
        out->file[m] = 0;
        out->off[m] = fc_off(layer, e, m);
        out->bytes[m] = FC_MAT;
        out->mapped[m] = f->file + out->off[m];
    }
    return 0;
}

static uint8_t *write_file(const char *path, size_t *len) {
    *len = (size_t)fc_off(FC_LAYERS, 0, 0) + 4096;
    uint8_t *b = (uint8_t *)malloc(*len);
    uint32_t x = 99;
    for (size_t i = 0; i < *len; i++) {
        x = x * 1664525u + 1013904223u;
        b[i] = (uint8_t)(x >> 24);
    }
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(b, 1, *len, f) != *len) {
        if (f) fclose(f);
        free(b);
        return NULL;
    }
    fclose(f);
    return b;
}

/* 1 when ref's three pointers hold expert (layer, e)'s bytes. */
static int holds(const ExpertRef *r, const uint8_t *file, int layer, int e) {
    for (int m = 0; m < 3; m++)
        if (!r->p[m] || memcmp(r->p[m], file + fc_off(layer, e, m), FC_MAT) != 0) return 0;
    return 1;
}

/* Attached to davros.expert_cache.fail_read: its presence fails every read. */
static void fail_reads(const char *name, void *user) {
    (void)name;
    (void)user;
}

/* 1 when xtc_fs_open(XTC_FS_DIRECT) gives path an fd that bypasses the page
 * cache, as the fd's own flags say (O_DIRECT); 1 where the platform has no
 * O_DIRECT to report. */
static int xtc_direct_open_works(const char *path) {
    int fd = -1;
    if (xtc_fs_open(path, XTC_FS_READ | XTC_FS_DIRECT, &fd) != XTC_OK) return 0;
#if defined(O_DIRECT)
    const int fl = fcntl(fd, F_GETFL);
    const int on = fl >= 0 && (fl & O_DIRECT) != 0;
#else
    const int on = 1;
#endif
    (void)xtc_fs_close(fd);
    return on;
}

/* expert_cache_fd_direct reads the fd's flags: an fd opened with O_DIRECT
 * (where the file system takes it) is direct, a plain one is not. */
static void test_fd_direct(void) {
#if defined(O_DIRECT) && TN_POSIX
    const char *path = tn_test_tmp("expert_cache_fd.bin");
    size_t len = 0;
    uint8_t *file = write_file(path, &len);
    TEST_ASSERT(file != NULL, "test file written");
    if (!file) return;
    int fd = open(path, O_RDONLY);
    TEST_ASSERT(fd >= 0 && expert_cache_fd_direct(fd) == 0, "a plain fd is buffered");
    if (fd >= 0) close(fd);
    fd = open(path, O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        TEST_ASSERT(expert_cache_fd_direct(fd) == 1, "an O_DIRECT fd is direct");
        close(fd);
    } else {
        printf("  (the file system refuses O_DIRECT: the direct case is skipped)\n");
    }
    remove(path);
    free(file);
#endif
}

static void cache_case(int direct) {
    const char *path = tn_test_tmp("expert_cache.bin");
    size_t len = 0;
    uint8_t *file = write_file(path, &len);
    TEST_ASSERT(file != NULL, "test file written");
    if (!file) return;
    FileSrc fs = { file };
    /* Room for 3 slots, whatever the alignment padding. */
    ExpertCacheOpts o = { &path, 1, FC_LAYERS, FC_EXPERTS, 0, 3 * FC_MAT, 2, fc_src, &fs, direct,
                          0 };
    o.budget_bytes = 3 * (3 * FC_MAT + 6 * 4096) + 100;
    ExpertCache *c = expert_cache_create(&o);
    TEST_ASSERT(c != NULL, "cache created");
    if (!c) { free(file); return; }
    ExpertCacheStats st;
    expert_cache_stats(c, &st);
    /* Three with direct reads (4 KiB padding per matrix end); more when
     * buffered (no padding). */
    const int ns = st.n_slots;
    TEST_ASSERT(ns >= 3 && ns < FC_LAYERS * FC_EXPERTS, "slots for the budget");

    /* A miss reads; the same expert again hits. */
    int picks[2] = { 4, 1 };
    ExpertRef r[FC_LAYERS * FC_EXPERTS];
    TEST_ASSERT_EQ(expert_cache_acquire(c, 1, picks, 2, r), 0, "acquire");
    expert_cache_wait(c, 1, picks, 2, r);
    TEST_ASSERT(holds(&r[0], file, 1, 4) && holds(&r[1], file, 1, 1), "misses read the bytes");
    TEST_ASSERT(r[0].slot >= 0 && r[1].slot >= 0, "both in slots");
    TEST_ASSERT(r[0].p[0] != file + fc_off(1, 4, 0), "a slot, not the mapping");
    expert_cache_release(c, r, 2);
    TEST_ASSERT_EQ(expert_cache_acquire(c, 1, picks, 1, r), 0, "acquire again");
    expert_cache_wait(c, 1, picks, 1, r);
    TEST_ASSERT(holds(&r[0], file, 1, 4), "the hit has the bytes");
    expert_cache_release(c, r, 1);
    expert_cache_stats(c, &st);
    TEST_ASSERT(st.misses == 2 && st.hits == 1, "two misses, one hit");
    /* The cache reads direct exactly when an fd libxtc opens for direct
     * I/O on this file reads past the page cache: not where the file
     * system refuses O_DIRECT. */
    TEST_ASSERT_EQ(st.direct, direct ? xtc_direct_open_works(path) : 0,
                   "direct only when the fd is direct");

    /* Pin every slot (experts of layer 0 first, then layer 1): one more
     * comes from the mapping, and the pinned ones keep their bytes. */
    int lay[FC_LAYERS * FC_EXPERTS], exp_[FC_LAYERS * FC_EXPERTS];
    for (int i = 0; i < ns; i++) {
        lay[i] = i / FC_EXPERTS;
        exp_[i] = i % FC_EXPERTS;
        (void)expert_cache_acquire(c, lay[i], &exp_[i], 1, &r[i]);
        expert_cache_wait(c, lay[i], &exp_[i], 1, &r[i]);
    }
    const int xl = ns / FC_EXPERTS, xe = ns % FC_EXPERTS;
    ExpertRef r4;
    (void)expert_cache_acquire(c, xl, &xe, 1, &r4);
    expert_cache_wait(c, xl, &xe, 1, &r4);
    TEST_ASSERT(r4.slot < 0 && r4.p[0] == file + fc_off(xl, xe, 0), "all pinned: the mapping");
    int kept = 1;
    for (int i = 0; i < ns; i++) kept &= r[i].slot >= 0 && holds(&r[i], file, lay[i], exp_[i]);
    TEST_ASSERT(kept, "pinned slots keep their experts");
    for (int i = 0; i < ns; i++) expert_cache_release(c, &r[i], 1);
    expert_cache_release(c, &r4, 1);

    /* A failed read: the mapping, and the slot is free again. */
    TEST_ASSERT_EQ(xtc_inject_attach("davros.expert_cache.fail_read", fail_reads, NULL), XTC_OK,
                   "attach the read failure");
    int bad = 5;
    ExpertRef rb;
    (void)expert_cache_acquire(c, 1, &bad, 1, &rb);
    expert_cache_wait(c, 1, &bad, 1, &rb);
    TEST_ASSERT(rb.slot < 0 && rb.p[2] == file + fc_off(1, 5, 2), "failed read: the mapping");
    expert_cache_release(c, &rb, 1);
    (void)xtc_inject_detach("davros.expert_cache.fail_read");
    (void)expert_cache_acquire(c, 1, &bad, 1, &rb);
    expert_cache_wait(c, 1, &bad, 1, &rb);
    TEST_ASSERT(rb.slot >= 0 && holds(&rb, file, 1, 5), "read again once reads work");
    expert_cache_release(c, &rb, 1);

    /* A read-ahead fills a free or cold slot without pinning it. */
    int ahead[1] = { 3 };
    expert_cache_prefetch(c, 1, ahead, 1);
    ExpertRef ra;
    (void)expert_cache_acquire(c, 1, ahead, 1, &ra);
    expert_cache_wait(c, 1, ahead, 1, &ra);
    TEST_ASSERT(holds(&ra, file, 1, 3), "read-ahead bytes");
    expert_cache_release(c, &ra, 1);
    expert_cache_stats(c, &st);
    TEST_ASSERT(st.prefetched <= 1, "at most one read ahead");
    TEST_ASSERT(st.fallbacks == 2, "two from the mapping (all pinned, the failed read)");

    expert_cache_destroy(c);
    remove(path);
    free(file);
}

/* xtc_inspect_procs callback: counts the live "expert-read" fibers. */
static int count_readers(const xtc_proc_info_t *info, void *user) {
    if (info->alive && strcmp(info->name, "expert-read") == 0) ++*(int *)user;
    return 0;
}

/* A read that does not finish: the wait gives up after EXPERT_CACHE_WAIT_NS
 * and serves the expert from the mapping; the read, once let go, fills the
 * slot for the next acquire. The read fibers are held at the
 * davros.expert_cache.read_done injection point (a wait attachment blocks
 * the read loop's thread until it is detached). */
static void hung_read_case(void) {
    const char *path = tn_test_tmp("expert_cache_hung.bin");
    size_t len = 0;
    uint8_t *file = write_file(path, &len);
    TEST_ASSERT(file != NULL, "test file written");
    if (!file) return;
    FileSrc fs = { file };
    ExpertCacheOpts o = { &path, 1, FC_LAYERS, FC_EXPERTS, 4 * 3 * FC_MAT, 3 * FC_MAT, 2, fc_src,
                          &fs, 0, 0 };
    ExpertCache *c = expert_cache_create(&o);
    TEST_ASSERT(c != NULL, "cache created");
    if (!c) { free(file); return; }
    TEST_ASSERT_EQ(xtc_inject_attach_wait("davros.expert_cache.read_done"), XTC_OK,
                   "hold the reads");
    int e = 2;
    ExpertRef r;
    const int64_t t0 = xtc_clock_mono();
    (void)expert_cache_acquire(c, 0, &e, 1, &r);
    expert_cache_wait(c, 0, &e, 1, &r);
    const int64_t waited = xtc_clock_mono() - t0;
    /* One fiber reads the expert's three matrices (xtc_aio_preadn). */
    int readers = 0;
    (void)xtc_inspect_procs(count_readers, &readers);
    TEST_ASSERT_EQ(readers, 1, "one read fiber for the expert");
    TEST_ASSERT(r.slot < 0 && r.p[1] == file + fc_off(0, 2, 1), "hung read: the mapping");
    TEST_ASSERT(waited >= EXPERT_CACHE_WAIT_NS / 2 && waited < 4 * EXPERT_CACHE_WAIT_NS,
                "the wait is bounded");
    expert_cache_release(c, &r, 1);
    (void)xtc_inject_detach("davros.expert_cache.read_done");
    (void)expert_cache_acquire(c, 0, &e, 1, &r);
    expert_cache_wait(c, 0, &e, 1, &r);
    TEST_ASSERT(r.slot >= 0 && holds(&r, file, 0, 2), "the read, let go, fills the slot");
    expert_cache_release(c, &r, 1);
    /* A read that is not held ends the wait as soon as it is in, not at the
     * bound: the fiber that finishes the fill leaves the slot's gate. */
    e = 3;
    const int64_t t1 = xtc_clock_mono();
    (void)expert_cache_acquire(c, 0, &e, 1, &r);
    expert_cache_wait(c, 0, &e, 1, &r);
    const int64_t took = xtc_clock_mono() - t1;
    TEST_ASSERT(r.slot >= 0 && holds(&r, file, 0, 3) && took < EXPERT_CACHE_WAIT_NS / 2,
                "a miss is waited for, not timed out");
    expert_cache_release(c, &r, 1);
    ExpertCacheStats st;
    expert_cache_stats(c, &st);
    TEST_ASSERT(st.fallbacks == 1 && st.misses == 2, "one from the mapping, two read");
    expert_cache_destroy(c);
    remove(path);
    free(file);
}

/* Reads in requests of 4096 bytes (opts.io_chunk), so each 5000-byte
 * matrix spans two or three, of a file cut at `end` (0: not cut) inside
 * the last matrix of expert (1, 5), the file's last. A cut after the bytes
 * the matrix needs leaves only padding short (a direct read's last
 * request): the expert comes from a slot. A cut before them is a short
 * read the expert cannot use: it comes from the mapping. */
static void chunk_case(int direct, uint64_t end) {
    const char *path = tn_test_tmp("expert_cache_chunk.bin");
    size_t len = 0;
    uint8_t *file = write_file(path, &len);
    TEST_ASSERT(file != NULL, "test file written");
    if (!file) return;
    if (end) {
        int fd = -1;
        int cut = xtc_fs_open(path, XTC_FS_WRITE, &fd) == XTC_OK &&
                  xtc_fs_ftruncate(fd, (int64_t)end) == XTC_OK;
        if (fd >= 0) (void)xtc_fs_close(fd);
        TEST_ASSERT(cut, "test file cut");
    }
    FileSrc fs = { file };
    ExpertCacheOpts o = { &path, 1, FC_LAYERS, FC_EXPERTS, 0, 3 * FC_MAT, 2, fc_src, &fs, direct,
                          4096 };
    o.budget_bytes = 3 * (3 * FC_MAT + 6 * 4096) + 100;
    ExpertCache *c = expert_cache_create(&o);
    TEST_ASSERT(c != NULL, "cache created");
    if (!c) { free(file); return; }
    int picks[2] = { 5, 4 };
    ExpertRef r[2];
    (void)expert_cache_acquire(c, 1, picks, 2, r);
    expert_cache_wait(c, 1, picks, 2, r);
    TEST_ASSERT(r[1].slot >= 0 && holds(&r[1], file, 1, 4), "matrices of several requests");
    if (end == 0 || end >= fc_off(1, 5, 2) + FC_MAT)
        TEST_ASSERT(r[0].slot >= 0 && holds(&r[0], file, 1, 5),
                    "the file's last expert, cut after its bytes: a slot");
    else
        TEST_ASSERT(r[0].slot < 0 && r[0].p[2] == file + fc_off(1, 5, 2),
                    "cut inside the bytes the expert needs: the mapping");
    expert_cache_release(c, r, 2);
    expert_cache_destroy(c);
    remove(path);
    free(file);
}

/* expert_cache_preload fills free slots in the list's order and stops when
 * none is free, without evicting; the preloaded experts then hit. The
 * picks count every acquire. A hotlist written from counts reads back
 * most picked first, and a file for another shape, or a malformed line,
 * is refused with a reason. */
static void preload_case(void) {
    const char *path = tn_test_tmp("expert_cache_preload.bin");
    size_t len = 0;
    uint8_t *file = write_file(path, &len);
    TEST_ASSERT(file != NULL, "test file written");
    if (!file) return;
    FileSrc fs = { file };
    ExpertCacheOpts o = { &path, 1, FC_LAYERS, FC_EXPERTS, 0, 3 * FC_MAT, 2, fc_src, &fs, 0, 0 };
    o.budget_bytes = 4 * (3 * FC_MAT) + 100;   /* 4 slots, buffered */
    ExpertCache *c = expert_cache_create(&o);
    TEST_ASSERT(c != NULL, "cache created");
    if (!c) { free(file); return; }
    const int ls[6] = { 1, 0, 1, 1, 0, 0 }, es[6] = { 5, 2, 0, 5, 4, 1 };
    /* (1, 5) twice: the second is skipped, so the four are (1,5) (0,2) (1,0) (0,4). */
    TEST_ASSERT_EQ(expert_cache_preload(c, ls, es, 6), 4, "four slots: the list's first four");
    ExpertRef r[2];
    const int pa[2] = { 5, 0 };
    (void)expert_cache_acquire(c, 1, pa, 2, r);
    expert_cache_wait(c, 1, pa, 2, r);
    TEST_ASSERT(holds(&r[0], file, 1, 5) && holds(&r[1], file, 1, 0), "preloaded bytes");
    expert_cache_release(c, r, 2);
    const int pb[1] = { 1 };
    (void)expert_cache_acquire(c, 0, pb, 1, r);
    expert_cache_wait(c, 0, pb, 1, r);
    TEST_ASSERT(holds(&r[0], file, 0, 1), "the one past the four is read");
    expert_cache_release(c, r, 1);
    ExpertCacheStats st;
    expert_cache_stats(c, &st);
    TEST_ASSERT(st.preloaded == 4 && st.hits == 2 && st.misses == 1 && st.evictions == 1,
                "preloaded four; two hits; the one past them a miss that evicts");
    uint64_t picks[FC_LAYERS * FC_EXPERTS];
    expert_cache_picks(c, picks);
    TEST_ASSERT(picks[1 * FC_EXPERTS + 5] == 1 && picks[0 * FC_EXPERTS + 1] == 1 &&
                picks[0 * FC_EXPERTS + 2] == 0, "picks count the acquires, not the preload");
    expert_cache_destroy(c);
    remove(path);
    free(file);

    const char *hl = tn_test_tmp("expert_cache.hotlist");
    uint64_t counts[FC_LAYERS * FC_EXPERTS] = { 0 };
    counts[0 * FC_EXPERTS + 3] = 7;
    counts[1 * FC_EXPERTS + 1] = 9;
    counts[1 * FC_EXPERTS + 4] = 7;
    TEST_ASSERT_EQ(moe_stream_hotlist_write(hl, FC_LAYERS, FC_EXPERTS, counts), 0, "written");
    int *hl_l = NULL, *hl_e = NULL;
    char err[160] = "";
    const int n = moe_stream_hotlist_read(hl, FC_LAYERS, FC_EXPERTS, &hl_l, &hl_e, err,
                                          sizeof(err));
    TEST_ASSERT(n == 3 && hl_l[0] == 1 && hl_e[0] == 1 && hl_l[1] == 0 && hl_e[1] == 3 &&
                hl_l[2] == 1 && hl_e[2] == 4, "read back most picked first, ties by layer");
    free(hl_l);
    free(hl_e);
    TEST_ASSERT(moe_stream_hotlist_read(hl, FC_LAYERS, FC_EXPERTS + 1, &hl_l, &hl_e, err,
                                        sizeof(err)) == -1 && strstr(err, "made for 2 layers"),
                "another model's shape is refused");
    FILE *f = fopen(hl, "w");
    if (f) {
        fputs("davros-hotlist 1 2 6\n1 1 9\n1 6 2\n", f);
        fclose(f);
    }
    TEST_ASSERT(moe_stream_hotlist_read(hl, FC_LAYERS, FC_EXPERTS, &hl_l, &hl_e, err,
                                        sizeof(err)) == -1 && strstr(err, "line 3"),
                "an expert out of range is refused with its line");
    remove(hl);
    TEST_ASSERT(moe_stream_hotlist_read(hl, FC_LAYERS, FC_EXPERTS, &hl_l, &hl_e, err,
                                        sizeof(err)) == -1 && strstr(err, "no such file"),
                "a missing file");
}

static void test_cache(void) {
    test_fd_direct();
    hung_read_case();
    cache_case(1);
    cache_case(0);
    preload_case();
    for (int direct = 1; direct >= 0; direct--) {
        chunk_case(direct, 0);
        chunk_case(direct, fc_off(1, 5, 2) + FC_MAT + 10);
        chunk_case(direct, fc_off(1, 5, 2) + FC_MAT - 100);
    }
    TEST_ASSERT(expert_cache_slots_for(100, 30) == 3 && expert_cache_slots_for(1, 0) == 0,
                "slots_for");
}

/* ── a model ───────────────────────────────────────────────────────────── */

#define M_DIM 64
#define M_LAYERS 3
#define M_HEADS 2
#define M_KV 1
#define M_HD 32
#define M_EXP 8
#define M_TOPK 2
#define M_EHID 64
#define M_VOCAB 40

static uint32_t g_rng = 4242;
static float frand(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return ((float)(g_rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
}

static void f32_tensor(GgufWriter *w, const char *name, uint64_t d0, uint64_t d1) {
    uint64_t d[2] = { d0, d1 };
    gw_tensor(w, name, d1 ? 2 : 1, d, GGUF_TYPE_F32, 0);
}

/* The model's tensors, in file order: name, dims, type. */
typedef struct {
    char     name[64];
    uint32_t nd;
    uint64_t d[3];
    int      type;
    float    scale;   /* 0: a norm (all 1) */
} TDef;

static int model_tensors(TDef *t) {
    int n = 0;
#define ADD(nm, n_d, a, b, c, ty, sc)                                                           \
    do {                                                                                        \
        snprintf(t[n].name, sizeof(t[n].name), "%s", nm);                                       \
        t[n].nd = n_d; t[n].d[0] = a; t[n].d[1] = b; t[n].d[2] = c;                             \
        t[n].type = ty; t[n].scale = sc; n++;                                                   \
    } while (0)
    ADD("token_embd.weight", 2, M_DIM, M_VOCAB, 0, GGUF_TYPE_F32, 0.5f);
    ADD("output_norm.weight", 1, M_DIM, 0, 0, GGUF_TYPE_F32, 0.0f);
    ADD("output.weight", 2, M_DIM, M_VOCAB, 0, GGUF_TYPE_F32, 0.3f);
    for (int l = 0; l < M_LAYERS; l++) {
        char nm[64];
#define BLK(suffix) (snprintf(nm, sizeof(nm), "blk.%d.%s", l, suffix), nm)
        ADD(BLK("attn_norm.weight"), 1, M_DIM, 0, 0, GGUF_TYPE_F32, 0.0f);
        ADD(BLK("ffn_norm.weight"), 1, M_DIM, 0, 0, GGUF_TYPE_F32, 0.0f);
        ADD(BLK("attn_q_norm.weight"), 1, M_HD, 0, 0, GGUF_TYPE_F32, 0.0f);
        ADD(BLK("attn_k_norm.weight"), 1, M_HD, 0, 0, GGUF_TYPE_F32, 0.0f);
        ADD(BLK("attn_q.weight"), 2, M_DIM, M_HEADS * M_HD, 0, GGUF_TYPE_F32, 0.2f);
        ADD(BLK("attn_k.weight"), 2, M_DIM, M_KV * M_HD, 0, GGUF_TYPE_F32, 0.2f);
        ADD(BLK("attn_v.weight"), 2, M_DIM, M_KV * M_HD, 0, GGUF_TYPE_F32, 0.2f);
        ADD(BLK("attn_output.weight"), 2, M_HEADS * M_HD, M_DIM, 0, GGUF_TYPE_F32, 0.2f);
        ADD(BLK("ffn_gate_inp.weight"), 2, M_DIM, M_EXP, 0, GGUF_TYPE_F32, 1.0f);
        ADD(BLK("ffn_gate_exps.weight"), 3, M_DIM, M_EHID, M_EXP, GGUF_TYPE_Q8_0, 0.3f);
        ADD(BLK("ffn_up_exps.weight"), 3, M_DIM, M_EHID, M_EXP, GGUF_TYPE_Q8_0, 0.3f);
        ADD(BLK("ffn_down_exps.weight"), 3, M_EHID, M_DIM, M_EXP, GGUF_TYPE_Q8_0, 0.3f);
#undef BLK
    }
#undef ADD
    return n;
}

/* The model's metadata into w, and the split keys when it is file k of a
 * 2-file gguf-split model (split.no and split.count as u16, as gguf-split
 * writes them; the metadata in the first file only). */
static void model_kv(GgufWriter *w, int k, int n_tensors) {
    if (k <= 0) {
        gw_kv_str(w, "general.architecture", "qwen3moe");
        gw_kv_u32(w, "qwen3moe.block_count", M_LAYERS);
        gw_kv_u32(w, "qwen3moe.embedding_length", M_DIM);
        gw_kv_u32(w, "qwen3moe.feed_forward_length", M_EHID);
        gw_kv_u32(w, "qwen3moe.attention.head_count", M_HEADS);
        gw_kv_u32(w, "qwen3moe.attention.head_count_kv", M_KV);
        gw_kv_u32(w, "qwen3moe.attention.key_length", M_HD);
        gw_kv_u32(w, "qwen3moe.attention.value_length", M_HD);
        gw_kv_u32(w, "qwen3moe.context_length", 64);
        gw_kv_u32(w, "qwen3moe.expert_count", M_EXP);
        gw_kv_u32(w, "qwen3moe.expert_used_count", M_TOPK);
        gw_kv_u32(w, "qwen3moe.expert_feed_forward_length", M_EHID);
        gw_kv_f32(w, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
        gw_kv_f32(w, "qwen3moe.rope.freq_base", 10000.0f);
    }
    if (k < 0) return;
    GGUFMeta m;
    memset(&m, 0, sizeof(m));
    m.val_type = GGUF_VAL_UINT16;
    snprintf(m.key, sizeof(m.key), "split.no");
    m.val.u16 = (uint16_t)k;
    gw_kv_copy(w, &m);
    snprintf(m.key, sizeof(m.key), "split.count");
    m.val.u16 = 2;
    gw_kv_copy(w, &m);
    gw_kv_i32(w, "split.tensors.count", n_tensors);
}

/* Writes the model at path (k -1), or tensors [t0, t1) of it as split k of
 * 2. The values come from one stream in tensor order, so every form holds
 * the same model. */
static int write_part(const char *path, int k, const TDef *t, int n, int t0, int t1) {
    GgufWriter w;
    if (gw_init(&w, path) != 0) return -1;
    model_kv(&w, k, n);
    for (int i = t0; i < t1; i++) {
        if (t[i].nd == 1) f32_tensor(&w, t[i].name, t[i].d[0], 0);
        else gw_tensor(&w, t[i].name, t[i].nd, t[i].d, t[i].type, 0);
    }
    gw_begin(&w);
    for (int i = 0; i < t1; i++) {
        size_t el = (size_t)t[i].d[0] * (t[i].nd > 1 ? (size_t)t[i].d[1] : 1) *
                    (t[i].nd > 2 ? (size_t)t[i].d[2] : 1);
        float *f = (float *)malloc(el * sizeof(float));
        for (size_t q = 0; q < el; q++) f[q] = t[i].scale > 0 ? t[i].scale * frand() : 1.0f;
        if (i < t0) {   /* an earlier split's tensor: only its values are drawn */
            free(f);
            continue;
        }
        if (t[i].type == GGUF_TYPE_F32) {
            gw_tensor_data(&w, f, el * sizeof(float));
        } else {
            size_t bytes = gw_tensor_bytes(t[i].type, t[i].nd, t[i].d);
            void *q = malloc(bytes);
            (void)kq_quantize_rows(t[i].type, f, q, (int64_t)(el / t[i].d[0]), (int64_t)t[i].d[0],
                                   NULL);
            gw_tensor_data(&w, q, bytes);
            free(q);
        }
        free(f);
    }
    return gw_finish(&w);
}

/* The model in one file, or (split 1) in two gguf-split files, the first
 * ending after layer 0's experts: its path (the first file's). */
static const char *write_model(int split) {
    static TDef t[64];
    const int n = model_tensors(t);
    if (!split) {
        const char *path = tn_test_tmp("expert_stream_model.gguf");
        g_rng = 4242;
        return write_part(path, -1, t, n, 0, n) == 0 ? path : NULL;
    }
    static char p1[512], p2[512];
    snprintf(p1, sizeof(p1), "%s", tn_test_tmp("expert_stream_split-00001-of-00002.gguf"));
    snprintf(p2, sizeof(p2), "%s", tn_test_tmp("expert_stream_split-00002-of-00002.gguf"));
    int cut = 0;
    while (cut < n && strcmp(t[cut].name, "blk.0.ffn_down_exps.weight") != 0) cut++;
    g_rng = 4242;
    if (write_part(p1, 0, t, n, 0, cut + 1) != 0) return NULL;
    g_rng = 4242;
    return write_part(p2, 1, t, n, cut + 1, n) == 0 ? p1 : NULL;
}

#define N_PROMPT 5
#define N_DEC 4
static const int k_prompt[N_PROMPT] = { 3, 17, 9, 30, 1 };

/* The logits of a batched prefill of k_prompt, then of N_DEC one-row decode
 * steps (argmax fed back), into out ([N_PROMPT + N_DEC][vocab]). */
static int run(LoadedModel *m, ThreadPool *tp, float *out) {
    RunState *s = m->state;
    const int V = m->config.vocab_size;
    s->current_pos = 0;
    sw_init(&s->sw, s->max_seq_len, 0);
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    if (spec_batch_scratch_alloc(&sb, &m->config, N_PROMPT) != TN_OK) return -1;
    TernaryError e = transformer_forward_batch(k_prompt, 0, N_PROMPT, &m->config, &m->weights, s,
                                               &sb, &m->moe_config, tp, out);
    spec_batch_scratch_free(&sb);
    if (e != TN_OK) return -1;
    int tok = 0;
    const float *last = out + (size_t)(N_PROMPT - 1) * V;
    for (int i = 0; i < N_DEC; i++) {
        for (int v = 1; v < V; v++) if (last[v] > last[tok]) tok = v;
        const float *l = transformer_forward(tok, N_PROMPT + i, &m->config, &m->weights, s,
                                             &m->moe_config, tp);
        if (!l) return -1;
        memcpy(out + (size_t)(N_PROMPT + i) * V, l, (size_t)V * sizeof(float));
        last = out + (size_t)(N_PROMPT + i) * V;
        tok = 0;
    }
    return 0;
}

static void test_model(void) {
    const char *path = write_model(0);
    TEST_ASSERT(path != NULL, "model written");
    if (!path) return;
    ThreadPool *tp = threadpool_create(3);
    static LoadedModel m;
    TEST_ASSERT(load_gguf_model(&m, path, false, 32, tp, false) == TN_OK, "model loads");
    const size_t n = (size_t)(N_PROMPT + N_DEC) * (size_t)m.config.vocab_size;
    float *ref = (float *)calloc(n, sizeof(float)), *got = (float *)calloc(n, sizeof(float));
    TEST_ASSERT(run(&m, tp, ref) == 0, "mapped run");
    TEST_ASSERT(moe_stream_unsupported(&m.weights, &m.config, &m.moe_config, &m.gguf_hdr) == NULL,
                "Q8_0 experts can stream");
    /* What streaming keeps resident: the attention and the router, not the
     * routed experts, and not the token embedding the qwen3moe loader
     * decoded into F32 and BF16 buffers of its own. */
    const GGUFTensor *emb = gguf_find_tensor(&m.gguf_hdr, "token_embd.weight");
    const GGUFTensor *aq = gguf_find_tensor(&m.gguf_hdr, "blk.0.attn_q.weight");
    const GGUFTensor *ex = gguf_find_tensor(&m.gguf_hdr, "blk.0.ffn_up_exps.weight");
    TEST_ASSERT(emb && aq && ex && moe_stream_keeps(&m.weights, aq) &&
                !moe_stream_keeps(&m.weights, ex) && !moe_stream_keeps(&m.weights, emb),
                "kept: attention; not: experts, the decoded embedding");
    /* A projection the loader repacked into a buffer of its own (the Q8_0
     * 16-row form, Q4_K x8) is read from that buffer, not the mapping: it is
     * not kept, nor budgeted (2026-12-02, review w8-cpuk-1 F2). Stand-in:
     * layer 0's q slot typed as the repack leaves it. Another reader of
     * the name (MLA's mla_wq, review w8-cpuk-2 F6) keeps it: a q slot that
     * does not read the tensor at all is not a reason to drop it. */
    if (aq) {
        const size_t kept = moe_stream_kept_bytes(&m.weights, &m.gguf_hdr, 0);
        const int was_type = m.weights.wq_type[0];
        tn_i8 *const was = m.weights.wq[0];
        m.weights.wq_type[0] = WEIGHT_TYPE_Q8_0_R16;
        TEST_ASSERT(!moe_stream_keeps(&m.weights, aq) &&
                    moe_stream_kept_bytes(&m.weights, &m.gguf_hdr, 0) == kept - aq->size_bytes,
                    "a repacked projection is not kept: kept bytes less its tensor");
        m.weights.wq_type[0] = was_type;
        m.weights.wq[0] = NULL;
        TEST_ASSERT(moe_stream_keeps(&m.weights, aq),
                    "a projection its dense slot does not read (an MLA attn_q) is kept");
        m.weights.wq[0] = was;
    }
    /* Beside a GPU only the host's FFN tensors: less, but the FFN norm. */
    const GGUFTensor *fn = gguf_find_tensor(&m.gguf_hdr, "blk.0.ffn_norm.weight");
    const size_t kept_all = moe_stream_kept_bytes(&m.weights, &m.gguf_hdr, 0);
    const size_t kept_ffn = moe_stream_kept_bytes(&m.weights, &m.gguf_hdr, 1);
    TEST_ASSERT(fn && aq && kept_ffn >= fn->size_bytes && kept_ffn + aq->size_bytes <= kept_all,
                "beside a GPU: the FFN norm kept, attention not");

    size_t one = 0;
    (void)moe_stream_routed_bytes(&m.gguf_hdr, m.config.n_layers, &one);
    /* An explicit budget larger than the memory the process may take is
     * refused at attach (DAVROS_TEST_FREE_RAM stands in for that memory),
     * and the same budget is taken when there is room. */
    {
        MoeStreamOpts big = { (M_TOPK + 1) * (one + 6 * 4096) + 1, 0, 0, 1, 1, NULL, 0 };
        setenv("DAVROS_TEST_FREE_RAM", "4096", 1);
        TEST_ASSERT(moe_stream_attach(&m.weights, &m.config, &m.moe_config, &m.gguf_hdr, m.src,
                                      &big) != 0 &&
                        moe_stream_cache(&m.weights) == NULL,
                    "a budget past the free memory is refused");
        setenv("DAVROS_TEST_FREE_RAM", "1099511627776", 1);
        TEST_ASSERT(moe_stream_attach(&m.weights, &m.config, &m.moe_config, &m.gguf_hdr, m.src,
                                      &big) == 0,
                    "the same budget with room is taken");
        moe_stream_detach(&m.weights);
        unsetenv("DAVROS_TEST_FREE_RAM");
    }
    /* top-k + 1 slots: the least the cache accepts; every layer evicts. */
    const MoeStreamOpts cases[3] = { { 0, 1, 0, 1, 1, NULL, 0 }, { 0, 1, 1, 1, 1, NULL, 0 },
                                     { 0, 0, 0, 1, 1, NULL, 0 } };
    const char *what[3] = { "streamed, direct", "streamed, read ahead", "streamed, buffered" };
    for (int k = 0; k < 4; k++) {
        MoeStreamOpts o = cases[k < 3 ? k : 0];
        o.cache_bytes = (M_TOPK + 1) * (one + 6 * 4096) + 1;
        const int fail = k == 3;
        if (fail) (void)xtc_inject_attach("davros.expert_cache.fail_read", fail_reads, NULL);
        int ok = moe_stream_attach(&m.weights, &m.config, &m.moe_config, &m.gguf_hdr, m.src,
                                   &o) == 0;
        TEST_ASSERT(ok, "stream attached");
        if (!ok) break;
        ExpertCacheStats st;
        expert_cache_stats(moe_stream_cache(&m.weights), &st);
        TEST_ASSERT(st.n_slots >= M_TOPK + 1 && st.n_slots < M_LAYERS * M_EXP,
                    "fewer slots than experts");
        memset(got, 0, n * sizeof(float));
        TEST_ASSERT(run(&m, tp, got) == 0, "streamed run");
        TEST_ASSERT(memcmp(ref, got, n * sizeof(float)) == 0,
                    fail ? "every read failed: the mapping's logits" : what[k]);
        expert_cache_stats(moe_stream_cache(&m.weights), &st);
        if (fail) TEST_ASSERT(st.fallbacks > 0 && st.hits == 0, "failed reads fall back");
        else TEST_ASSERT(st.misses > (uint64_t)M_LAYERS && st.evictions > 0, "it streamed");
        moe_stream_detach(&m.weights);
        if (fail) (void)xtc_inject_detach("davros.expert_cache.fail_read");
    }
    free(ref);
    free(got);
    loaded_model_free(&m);
    threadpool_destroy(tp);
    remove(path);
}

/* A model in two gguf-split files (row 5-175), the second holding layers 1
 * and 2's experts: its experts stream from the file each lies in, and a
 * small cache's runs (direct and buffered) give the logits of the mapping
 * and of the same model in one file. Reading the second file's experts
 * from the first file at their offset in the second (one file's reads)
 * gives other bytes, and other logits. */
static void test_split_model(void) {
    const char *one = write_model(0);
    static char p1[512];
    const char *sp = write_model(1);
    TEST_ASSERT(one && sp, "one-file and split models written");
    if (!one || !sp) return;
    snprintf(p1, sizeof(p1), "%s", sp);
    ThreadPool *tp = threadpool_create(3);
    static LoadedModel a, b;
    TEST_ASSERT(load_gguf_model(&a, one, false, 32, tp, false) == TN_OK &&
                    load_gguf_model(&b, p1, false, 32, tp, false) == TN_OK &&
                    src_model_n_files(b.src) == 2,
                "both load, the split one from two files");
    const size_t n = (size_t)(N_PROMPT + N_DEC) * (size_t)a.config.vocab_size;
    float *ref = (float *)calloc(n, sizeof(float)), *got = (float *)calloc(n, sizeof(float));
    TEST_ASSERT(run(&a, tp, ref) == 0 && run(&b, tp, got) == 0 &&
                    memcmp(ref, got, n * sizeof(float)) == 0,
                "the split model's mapped logits are the one-file model's");
    size_t one_exp = 0;
    (void)moe_stream_routed_bytes(&b.gguf_hdr, b.config.n_layers, &one_exp);
    for (int k = 0; k < 2; k++) {
        MoeStreamOpts o = { (M_TOPK + 1) * (one_exp + 6 * 4096) + 1, k == 0, 0, 1, 1, NULL, 0 };
        const int ok = moe_stream_attach(&b.weights, &b.config, &b.moe_config, &b.gguf_hdr, b.src,
                                         &o) == 0;
        TEST_ASSERT(ok, "a split model's experts stream");
        if (!ok) break;
        memset(got, 0, n * sizeof(float));
        TEST_ASSERT(run(&b, tp, got) == 0 && memcmp(ref, got, n * sizeof(float)) == 0,
                    k == 0 ? "split, direct: the one-file logits" : "split, buffered: the same");
        ExpertCacheStats st;
        expert_cache_stats(moe_stream_cache(&b.weights), &st);
        printf("  split %s: %llu misses, %llu from the mapping\n", k == 0 ? "direct" : "buffered",
               (unsigned long long)st.misses, (unsigned long long)st.fallbacks);
        TEST_ASSERT(st.misses > (uint64_t)M_LAYERS && st.evictions > 0, "it streamed");
        moe_stream_detach(&b.weights);
    }
    free(ref);
    free(got);
    loaded_model_free(&a);
    loaded_model_free(&b);
    threadpool_destroy(tp);
    remove(one);
    remove(p1);
    remove(tn_test_tmp("expert_stream_split-00002-of-00002.gguf"));
}

int main(void) {
    tn_simd_init();
    if (preadn_parks()) {
        printf("  [KNOWN] libxtc report 45: xtc_aio_preadn parks for good when its reads complete "
               "inline (Windows IOCP), so every expert read hangs: skipped\n");
        TEST_SUMMARY();
    }
    RUN_TEST(test_cache);
    RUN_TEST(test_model);
    RUN_TEST(test_split_model);
    TEST_SUMMARY();
}
