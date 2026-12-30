/*
 * tests/test_startup_paths.c — the startup-cost and stop-token fixes found by
 * the 2026-10-19 head-to-head sweep:
 *  - core/bw_cache: host key, save/load round trip, stale / other-host /
 *    future / malformed entries rejected, default path from DAVROS_CACHE_DIR;
 *  - core/text_file: size limit is inclusive, empty and missing files fail;
 *  - tn_aligned_calloc: large (lazily zeroed) buffers read back as zero even
 *    when the allocator hands back dirty memory, at odd sizes/alignments, and
 *    cost no resident memory until they are written; 65 of them at once
 *    (the table of mappings off Linux grows past 64), freed by two threads;
 *  - tn_mem_commit / mapped_file_release keep contents, and a release drops
 *    the pages from the resident set; run_state_kv_reserve
 *    commits rows once without touching cached K/V;
 *  - tokenizer_collect_eog: declared ids first, end-of-turn names, special-only
 *    filter, duplicates dropped.
 */
/* mincore() is a BSD/GNU extension, declared only under _DEFAULT_SOURCE,
 * which must come before the first system header. */
#if defined(__linux__) && !defined(_DEFAULT_SOURCE)
#define _DEFAULT_SOURCE
#endif
#include "test_harness.h"
#include "core/bw_cache.h"
#include "core/text_file.h"
#include "memory/aligned_alloc.h"
#include "memory/mapped_file.h"
#include "core/run_state.h"
#include "tokenizer/tokenizer.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>
#include <stdatomic.h>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/vfs.h>
#endif
#include "test_rss.h"

static char g_dir[512];

static void path_in_dir(char *buf, size_t n, const char *name) {
    snprintf(buf, n, "%s/%s", g_dir, name);
}

static void test_bw_cache(void) {
    char key[256], other[256], path[256];
    TEST_ASSERT_EQ(tn_bw_cache_key(key, sizeof(key), "Xeon\t@ 2.8", 4, 4, 33u << 20,
                                   (size_t)16 << 30), 0, "key built");
    TEST_ASSERT(strchr(key, '\t') == NULL, "tabs in the CPU name are neutralised");
    TEST_ASSERT(strstr(key, "ram=16384MB") != NULL, "key carries total RAM");
    TEST_ASSERT_EQ(tn_bw_cache_key(key, 8, "Xeon", 4, 4, 0, 0), -1, "short buffer -> -1");
    tn_bw_cache_key(key, sizeof(key), "Xeon", 4, 4, 33u << 20, (size_t)16 << 30);
    tn_bw_cache_key(other, sizeof(other), "Xeon", 8, 8, 33u << 20, (size_t)16 << 30);

    path_in_dir(path, sizeof(path), "sub/membw");             /* parent created on save */
    double g = 0.0;
    TEST_ASSERT_EQ(tn_bw_cache_load(path, key, 1000, 100, &g), 0, "missing file -> miss");
    TEST_ASSERT_EQ(tn_bw_cache_save(path, key, 33.47, 1000), 0, "save");
    TEST_ASSERT_EQ(tn_bw_cache_load(path, key, 1050, 100, &g), 1, "fresh entry -> hit");
    TEST_ASSERT_FLOAT_EQ(g, 33.47, 1e-3, "value round-trips");
    TEST_ASSERT_EQ(tn_bw_cache_load(path, key, 1101, 100, &g), 0, "older than max age -> miss");
    TEST_ASSERT_EQ(tn_bw_cache_load(path, key, 999, 100, &g), 0, "entry from the future -> miss");
    TEST_ASSERT_EQ(tn_bw_cache_load(path, other, 1050, 100, &g), 0, "other host -> miss");
    TEST_ASSERT_EQ(tn_bw_cache_save(path, key, 0.0, 1000), -1, "non-positive value refused");
    TEST_ASSERT_EQ(tn_bw_cache_save(path, "a\tb", 1.0, 1000), -1, "tab in key refused");

    FILE *f = fopen(path, "w");
    fputs("davros-membw 1\tgarbage\n", f);
    fclose(f);
    TEST_ASSERT_EQ(tn_bw_cache_load(path, key, 1050, 100, &g), 0, "malformed -> miss");

    char def[256];
    setenv("DAVROS_CACHE_DIR", g_dir, 1);
    TEST_ASSERT_EQ(tn_bw_cache_path(def, sizeof(def)), 0, "default path");
    path_in_dir(path, sizeof(path), "membw");
    TEST_ASSERT(strcmp(def, path) == 0, "DAVROS_CACHE_DIR/membw");
    unsetenv("DAVROS_CACHE_DIR");
}

static void write_n(const char *path, size_t n) {
    FILE *f = fopen(path, "wb");
    for (size_t i = 0; i < n; i++) fputc('a' + (int)(i % 26), f);
    fclose(f);
}

static void test_text_file(void) {
    char path[256];
    size_t len = 0;
    path_in_dir(path, sizeof(path), "t.txt");
    write_n(path, 10000);
    char *s = tn_read_text_file(path, 10000, &len);
    TEST_ASSERT(s != NULL && len == 10000 && s[10000] == '\0', "exactly max_bytes accepted");
    TEST_ASSERT(s && s[9999] == 'a' + (9999 % 26), "content intact across buffer growth");
    free(s);
    TEST_ASSERT(tn_read_text_file(path, 9999, &len) == NULL, "max_bytes + 1 refused");
    TEST_ASSERT(tn_read_text_file(path, 100, &len) == NULL, "far over limit refused");
    write_n(path, 0);
    TEST_ASSERT(tn_read_text_file(path, 100, &len) == NULL, "empty file refused");
    path_in_dir(path, sizeof(path), "nope.txt");
    TEST_ASSERT(tn_read_text_file(path, 100, &len) == NULL && len == 0, "missing file -> NULL");
}

static void test_aligned_calloc_zero(void) {
    /* Dirty a block, free it, and ask again: the allocator likely reuses it,
     * so a skipped zeroing would show. Sizes straddle partial pages, and the
     * size from which a buffer off Linux is a mapping of its own. */
    const size_t sizes[] = { 64 * 4096 + 123, 1u << 20, 3 * 4096 - 8, 17, (3u << 20) + 123 };
    int ok = 1;
    for (size_t k = 0; k < sizeof(sizes) / sizeof(sizes[0]); k++) {
        unsigned char *p = (unsigned char *)tn_aligned_alloc(sizes[k], 64);
        if (!p) { ok = 0; break; }
        memset(p, 0xAB, sizes[k]);
        tn_aligned_free(p);
        unsigned char *q = (unsigned char *)tn_aligned_calloc(sizes[k], 1, 64);
        if (!q || ((uintptr_t)q & 63) != 0) { ok = 0; tn_aligned_free(q); break; }
        for (size_t i = 0; i < sizes[k]; i++) if (q[i]) { ok = 0; break; }
        /* A zeroed buffer dirtied and freed: the next one is zero too. */
        memset(q, 0xCD, sizes[k]);
        tn_aligned_free(q);
        q = (unsigned char *)tn_aligned_calloc(sizes[k], 1, 64);
        if (!q) { ok = 0; break; }
        for (size_t i = 0; i < sizes[k]; i++) if (q[i]) { ok = 0; break; }
        tn_aligned_free(q);
    }
    TEST_ASSERT(ok, "tn_aligned_calloc returns zeroed, 64-byte aligned memory at all sizes");
    TEST_ASSERT(tn_aligned_calloc((size_t)-1, 16, 64) == NULL, "overflowing count*size -> NULL");

    /* An alignment above a page: the heap's block, zeroed and aligned.
     * Four at once: one mapping may land on a 16 MiB boundary by chance. */
    const size_t big = (size_t)2 << 20, al = (size_t)16 << 20;
    unsigned char *w[4];
    int wide = 1;
    for (int k = 0; k < 4; k++) {
        w[k] = (unsigned char *)tn_aligned_calloc(big, 1, al);
        if (!w[k] || ((uintptr_t)w[k] & (al - 1)) != 0) wide = 0;
        for (size_t i = 0; wide && i < big; i++) if (w[k][i]) wide = 0;
    }
    for (int k = 0; k < 4; k++) tn_aligned_free(w[k]);
    TEST_ASSERT(wide, "a 16 MiB alignment is honoured and the buffers are zero");
}

/* A large zeroed buffer costs no memory until it is written. */
static void test_aligned_calloc_lazy(void) {
    const size_t n = (size_t)64 << 20;
    const long r0 = tn_test_rss_kib();
    if (r0 < 0) {
        printf("  (no resident size on this platform) skipped\n");
        return;
    }
    unsigned char *p = (unsigned char *)tn_aligned_calloc(n, 1, 64);
    TEST_ASSERT(p != NULL, "a 64 MiB zeroed buffer");
    if (!p) return;
    const long r1 = tn_test_rss_kib();
    TEST_ASSERT(r1 - r0 < (long)(n / 1024 / 2), "zeroing it commits less than half of it");
    memset(p, 1, n);
    const long r2 = tn_test_rss_kib();
    TEST_ASSERT(r2 - r1 > (long)(n / 1024 / 2), "writing it commits it");
    tn_aligned_free(p);
#if !defined(__linux__)
    /* The mapping is tn_aligned_free's to unmap; on Linux the block is the
     * heap's, which may keep it. */
    TEST_ASSERT(tn_test_rss_kib() - r2 < -(long)(n / 1024 / 2), "freeing it gives the memory back");
#endif
}

/* Off Linux a zeroed buffer of 1 MiB or more is a mapping of its own, in a
 * table that starts at 64 entries and that any thread may free from.
 * TABLE_BUFS at once: the last, a large one, is past the table's first
 * size and still costs nothing until it is written. Two threads then free
 * them at the same moment, round after round: in one round the two are
 * seldom inside the table together. */
#define TABLE_BUFS 65
#define TABLE_ROUNDS 200
#define TABLE_SMALL ((size_t)1 << 20)
#define TABLE_LARGE ((size_t)64 << 20)

typedef struct { unsigned char **p; int from, to; } TableFree;
static atomic_int g_table_go;

static void *table_free(void *arg) {
    TableFree *f = (TableFree *)arg;
    while (!atomic_load(&g_table_go)) { }
    for (int i = f->from; i < f->to; i++) tn_aligned_free(f->p[i]);
    return NULL;
}

static void test_aligned_calloc_table(void) {
    const int rss = tn_test_rss_kib() >= 0;
    unsigned char *p[TABLE_BUFS];
    int got = 1, zero = 1, lazy = 1, two = 1;
    long back = 0;   /* KiB the last round's frees gave back */
    for (int r = 0; r < TABLE_ROUNDS && got && two; r++) {
        long r0 = 0;
        for (int i = 0; i < TABLE_BUFS; i++) {
            const size_t n = i == TABLE_BUFS - 1 ? TABLE_LARGE : TABLE_SMALL;
            if (n == TABLE_LARGE) r0 = tn_test_rss_kib();
            p[i] = (unsigned char *)tn_aligned_calloc(n, 1, 64);
            if (!p[i]) { got = 0; continue; }
            if (p[i][0] || p[i][n - 1]) zero = 0;
            if (n == TABLE_LARGE && tn_test_rss_kib() - r0 >= (long)(n / 1024 / 2)) lazy = 0;
        }
        /* The last round's buffers are written: freeing them must show. */
        const int last = r == TABLE_ROUNDS - 1 && got;
        for (int i = 0; last && i < TABLE_BUFS; i++)
            memset(p[i], 1, i == TABLE_BUFS - 1 ? TABLE_LARGE : TABLE_SMALL);
        const long written = last ? tn_test_rss_kib() : 0;
        atomic_store(&g_table_go, 0);
        TableFree f = { p, TABLE_BUFS / 2, TABLE_BUFS };
        pthread_t th;
        two = pthread_create(&th, NULL, table_free, &f) == 0;
        atomic_store(&g_table_go, 1);
        for (int i = 0; i < (two ? f.from : TABLE_BUFS); i++) tn_aligned_free(p[i]);
        if (two) pthread_join(th, NULL);
        if (last) back = written - tn_test_rss_kib();
    }
    TEST_ASSERT(got && two, "65 zeroed buffers at once, freed by two threads, round after round");
    TEST_ASSERT(zero, "each of the 65 reads as zero");
    if (!rss) {
        printf("  (no resident size on this platform) the 65th's cost and the frees: skipped\n");
        return;
    }
    TEST_ASSERT(lazy, "the 65th, past the table's first size, costs nothing until written");
#if !defined(__linux__)
    /* As test_aligned_calloc_lazy: on Linux the blocks are the heap's. */
    const size_t total = (TABLE_BUFS - 1) * TABLE_SMALL + TABLE_LARGE;
    TEST_ASSERT(back > (long)(total / 1024 / 2), "two threads' frees give the memory back");
#else
    (void)back;
#endif
}

static void test_commit_and_release(void) {
    size_t n = 64 * 4096 + 77;
    unsigned char *p = (unsigned char *)tn_aligned_calloc(n, 1, 64);
    TEST_ASSERT(p != NULL, "lazy buffer");
    if (!p) return;
    p[5] = 7; p[n - 1] = 9;
    tn_mem_commit(p, n);
    int zero = 1;
    for (size_t i = 0; i < n; i++) if (i != 5 && i != n - 1 && p[i]) zero = 0;
    TEST_ASSERT(p[5] == 7 && p[n - 1] == 9 && zero, "commit preserves contents");
    tn_aligned_free(p);

    char path[256];
    path_in_dir(path, sizeof(path), "map.bin");
    write_n(path, 3 * 4096 + 100);
    MappedFile mf;
    TEST_ASSERT_EQ(mapped_file_open(&mf, path), TN_OK, "map test file");
    const unsigned char *d = (const unsigned char *)mf.data;
    unsigned before = 0, after = 0;
    for (size_t i = 0; i < mf.size; i++) before += d[i] * (unsigned)(i % 7 + 1);
    mapped_file_release(d + 10, mf.size - 10);
    for (size_t i = 0; i < mf.size; i++) after += d[i] * (unsigned)(i % 7 + 1);
    TEST_ASSERT(before == after && d[4096] == 'a' + (4096 % 26), "released pages refault from the file");
    mapped_file_close(&mf);
}

#if defined(__linux__)
/* KiB of path's pages in the page cache (mincore on a fresh mapping of it),
 * or -1. */
static long cached_kib(const char *path, size_t n) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    void *m = mmap(NULL, n, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return -1;
    const long pg = sysconf(_SC_PAGESIZE);
    const size_t pages = (n + (size_t)pg - 1) / (size_t)pg;
    unsigned char *v = (unsigned char *)malloc(pages);
    long in = -1;
    if (v && mincore(m, n, v) == 0) {
        in = 0;
        for (size_t i = 0; i < pages; i++) in += v[i] & 1;
        in *= pg / 1024;
    }
    free(v);
    munmap(m, n);
    return in;
}

/* Whether path is on a tmpfs, whose pages are the file and cannot be
 * dropped from the cache. */
static int on_tmpfs(const char *path) {
    struct statfs sf;
    return statfs(path, &sf) == 0 && sf.f_type == 0x01021994;   /* TMPFS_MAGIC */
}
#endif

/* Where mapped_file_release drops pages (Linux, FreeBSD, illumos, Windows),
 * a released 8 MiB range leaves the resident set (Windows: the working
 * set): the pages read in before it are gone after it, and the bytes read
 * the same. */
static void test_release_drops_rss(void) {
#if defined(__linux__) || defined(__FreeBSD__) || defined(__sun) || defined(_WIN32)
    const size_t n = (size_t)8 << 20;
    char path[256];
    path_in_dir(path, sizeof(path), "rss.bin");
    write_n(path, n);
#if defined(__linux__)
    {   /* written back, as a model file is: a dirty page stays in the cache */
        int fd = open(path, O_RDONLY);
        TEST_ASSERT(fd >= 0 && fdatasync(fd) == 0, "write the file back");
        if (fd >= 0) close(fd);
    }
#endif
    MappedFile mf;
    TEST_ASSERT_EQ(mapped_file_open(&mf, path), TN_OK, "map the 8 MiB file");
    const volatile unsigned char *d = (const volatile unsigned char *)mf.data;
    unsigned sum0 = 0, sum1 = 0;
    for (size_t i = 0; i < n; i += 4096) sum0 += d[i];
    const long in = tn_test_rss_kib();
    mapped_file_release(mf.data, mf.size);
    const long out = tn_test_rss_kib();
#if defined(__linux__)
    /* Before the reads below bring the pages back: the release drops the
     * file's page cache too, not only this process's mapping of it. */
    const long cached = cached_kib(path, n);
#endif
    for (size_t i = 0; i < n; i += 4096) sum1 += d[i];
    printf("  resident %ld KiB with the file read in, %ld KiB after the release\n", in, out);
    TEST_ASSERT(in > 0 && out >= 0 && in - out >= 6 * 1024,
                "a released mapping's pages leave the resident set");
    TEST_ASSERT(mapped_file_release_drops(), "and the loader is told so");
#if defined(__linux__)
    printf("  %ld KiB of the file in the page cache after the release\n", cached);
    if (on_tmpfs(path))
        printf("  (the page cache check skipped: a tmpfs file is its pages)\n");
    else
        TEST_ASSERT(cached >= 0 && cached <= 2 * 1024,
                    "and the page cache, where a converted tensor's pages would sit unread");
#endif
    TEST_ASSERT(sum0 == sum1, "and read back the file's bytes");
    mapped_file_close(&mf);
#else
    printf("  (mapped_file_release keeps the pages on this platform) skipped\n");
#endif
}

static void test_kv_reserve(void) {
    Config c;
    memset(&c, 0, sizeof(c));
    c.dim = 64; c.hidden_dim = 128; c.n_layers = 3; c.n_heads = 4; c.n_kv_heads = 2;
    c.vocab_size = 32; c.seq_len = 4096; c.rope_theta = 10000.0f;
    RunState s;
    memset(&s, 0, sizeof(s));
    TEST_ASSERT_EQ(run_state_alloc(&s, &c, 4096), TN_OK, "alloc");
    if (!s.key_cache) { run_state_free(&s); return; }
    int hd = c.dim / c.n_heads;
    size_t last = (((size_t)2 * c.n_kv_heads + 1) * 4096 + 10) * (size_t)hd;   /* layer 2, head 1, pos 10 */
    s.key_cache[last] = 1.5f;
    s.value_cache[0] = -2.0f;
    run_state_kv_reserve(&s, &c, 100);
    TEST_ASSERT_EQ(s.kv_committed, 100, "rows [0,100) committed");
    TEST_ASSERT(s.key_cache[last] == 1.5f && s.value_cache[0] == -2.0f, "existing K/V untouched");
    run_state_kv_reserve(&s, &c, 50);
    TEST_ASSERT_EQ(s.kv_committed, 100, "smaller request is a no-op");
    run_state_kv_reserve(&s, &c, 1 << 20);
    TEST_ASSERT_EQ(s.kv_committed, 4096, "capped at max_seq_len");
    TEST_ASSERT(s.key_cache[last + 1] == 0.0f, "fresh rows read as zero");
    run_state_free(&s);

    /* Absorbed MLA (no generic K/V cache): the latent rows are committed,
     * counted and released like the generic ones, so the batch core's
     * budget sees them. */
    MoEConfig mc;
    memset(&mc, 0, sizeof(mc));
    mc.is_moe = true;
    mc.has_mla = 1;
    mc.mla_absorbed = 1;
    mc.kv_lora_rank = 32;
    mc.qk_rope_head_dim = 8;
    memset(&s, 0, sizeof(s));
    TEST_ASSERT_EQ(mla_run_state_alloc(&s, &c, &mc, 4096), TN_OK, "MLA latent alloc");
    if (!s.mla_kv_cache) return;
    s.max_seq_len = 4096;
    size_t lat = ((size_t)2 * 4096 + 10) * (32 + 8);   /* layer 2, pos 10 */
    s.mla_kv_cache[lat] = 0.75f;
    run_state_kv_reserve(&s, &c, 100);
    TEST_ASSERT_EQ(s.kv_committed, 100, "latent rows [0,100) committed");
    TEST_ASSERT(s.mla_kv_cache[lat] == 0.75f, "existing latent rows untouched");
    int released = run_state_kv_release(&s, &c);
#if defined(__linux__)
    TEST_ASSERT(released == 100 && s.kv_committed == 0, "latent rows released");
    TEST_ASSERT(s.mla_kv_cache[lat] == 0.0f, "released latent rows read as zero");
#else
    (void)released;
#endif
    mla_run_state_free(&s, c.n_layers);
}

static char **g_vocab;
static int cmp_idx(const void *a, const void *b) {
    return strcmp(g_vocab[*(const int *)a], g_vocab[*(const int *)b]);
}

static void test_collect_eog(void) {
    char *vocab[] = { "a", "<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "b", "<end_of_turn>",
                      "<turn|>", "<|tool_response>" };
    int sorted[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    int special[] = { 1, 2, 5, 6, 7 };                   /* <|im_end|> is a NORMAL token here */
    g_vocab = vocab;
    qsort(sorted, 8, sizeof(int), cmp_idx);
    Tokenizer t;
    memset(&t, 0, sizeof(t));
    t.vocab = vocab;
    t.vocab_size = 8;
    t.sorted_vocab_indices = sorted;
    t.sorted = 1;
    t.special_token_ids = special;
    t.n_special = 5;

    int ids[3] = { 2, -1, 99 };                          /* eos, absent eot, out of range */
    tokenizer_collect_eog(&t, ids, 3, 1);
    TEST_ASSERT_EQ(t.n_eos, 5, "eos + <|eot_id|> + <end_of_turn> + <turn|> + <|tool_response>");
    TEST_ASSERT_EQ(t.eos_list[0], 2, "declared EOS first");
    int has1 = 0, has3 = 0, has5 = 0, has6 = 0, has7 = 0;
    for (int i = 0; i < t.n_eos; i++) {
        has1 |= t.eos_list[i] == 1; has3 |= t.eos_list[i] == 3; has5 |= t.eos_list[i] == 5;
        has6 |= t.eos_list[i] == 6; has7 |= t.eos_list[i] == 7;
    }
    TEST_ASSERT(has1 && has5, "end-of-turn control tokens stop generation");
    TEST_ASSERT(has6 && has7, "Gemma 4's <turn|> and <|tool_response> stop generation (llama.cpp's "
                "EOG list)");
    TEST_ASSERT(!has3, "a NORMAL token spelled like a marker does not (require_special)");

    tokenizer_collect_eog(&t, NULL, 0, 0);
    TEST_ASSERT_EQ(t.n_eos, 6, "without require_special: names only, no duplicates");
}

static int eog_has(const Tokenizer *t, int id) {
    for (int i = 0; i < t->n_eos; i++) if (t->eos_list[i] == id) return 1;
    return 0;
}

/* Harmony's <|end|> closes one message, not the reply; Phi-3's closes the turn. */
static void test_collect_eog_harmony(void) {
    char *vocab[] = { "a", "<|end|>", "<|return|>", "<|call|>", "<|start|>" };
    int sorted[5] = { 0, 1, 2, 3, 4 };
    int special[] = { 1, 2, 3, 4 };
    g_vocab = vocab;
    qsort(sorted, 5, sizeof(int), cmp_idx);
    Tokenizer t;
    memset(&t, 0, sizeof(t));
    t.vocab = vocab;
    t.vocab_size = 5;
    t.sorted_vocab_indices = sorted;
    t.sorted = 1;
    t.special_token_ids = special;
    t.n_special = 4;

    int ids[3] = { 2, -1, -1 };                          /* gpt-oss: eos is <|return|> */
    tokenizer_collect_eog(&t, ids, 3, 1);
    TEST_ASSERT(eog_has(&t, 2) && eog_has(&t, 3), "<|return|> and <|call|> end a harmony reply");
    TEST_ASSERT(!eog_has(&t, 1), "<|end|> does not when the vocab has <|return|> and <|call|>");
    TEST_ASSERT_EQ(t.n_eos, 2, "nothing else stops");

    char *phi_vocab[] = { "a", "<|end|>", "<|return|>" };   /* no <|call|>: Phi-3-like */
    int phi_sorted[3] = { 0, 1, 2 };
    g_vocab = phi_vocab;
    qsort(phi_sorted, 3, sizeof(int), cmp_idx);
    t.vocab = phi_vocab;
    t.vocab_size = 3;
    t.sorted_vocab_indices = phi_sorted;
    t.n_special = 2;
    int ids_phi[3] = { 1, -1, -1 };
    tokenizer_collect_eog(&t, ids_phi, 3, 1);
    TEST_ASSERT(eog_has(&t, 1), "<|end|> still stops a vocab without <|call|>");
}

int main(void) {
    printf("=== Startup paths (bw cache, text file, lazy calloc, EOG) ===\n");
    snprintf(g_dir, sizeof(g_dir), "%s", tn_test_tmp("davros_startup_test_XXXXXX"));
    if (!mkdtemp(g_dir)) { printf("mkdtemp failed\n"); return 1; }
    RUN_TEST(test_bw_cache);
    RUN_TEST(test_text_file);
    RUN_TEST(test_aligned_calloc_zero);
    RUN_TEST(test_aligned_calloc_lazy);
    RUN_TEST(test_aligned_calloc_table);
    RUN_TEST(test_commit_and_release);
    RUN_TEST(test_release_drops_rss);
    RUN_TEST(test_kv_reserve);
    RUN_TEST(test_collect_eog);
    RUN_TEST(test_collect_eog_harmony);
    if (tn_test_rmtree(g_dir) != 0) printf("(cleanup of %s failed)\n", g_dir);
    TEST_SUMMARY();
}
