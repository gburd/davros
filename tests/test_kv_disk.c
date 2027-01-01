/*
 * tests/test_kv_disk.c — the disk KV checkpoint store (kv_cache/kv_disk.h):
 *   - put, then a token-prefix match and a load give the same rows back,
 *     and a reopened store (a restarted server) finds them too;
 *   - a checkpoint that extends an older one replaces it;
 *   - the byte budget evicts the lowest decayed hit count first;
 *   - a store in a device's KV type (F16, the 8-bit form) writes its
 *     payload in that type under a format of its own, which an F32 store
 *     neither matches nor removes;
 *   - a corrupt header, a wrong ABI and a corrupt payload are ignored and
 *     the files removed; so are files under this model's key with another
 *     shape, a token id outside the vocabulary or a payload offset other
 *     than the end of the metadata, and headers whose shape would wrap the
 *     size arithmetic;
 *   - a FIFO, a directory, a symlink (to a checkpoint outside, or a loop)
 *     named *.dvkv are skipped, never opened through (a FIFO would block
 *     the scan for good) and never written through on a hit;
 *   - a temp file older than an hour (a crashed writer's) is removed at
 *     scan; a younger one counts toward the budget;
 *   - two stores on one directory: each sees the other's checkpoints, and
 *     the budget covers both, also when both write at once;
 *   - a checkpoint matches only under its request key (adapter, salt), and
 *     only a model of the same file identity and RoPE settings; steered KV
 *     has no disk key;
 *   - puts waiting for the disk are capped in bytes (kvstore_reserve), and
 *     so are the batch core's read buffers (kvstore_read_reserve);
 *   - a lookup is answered while puts wait for a slow disk (the writer proc);
 *     a writer killed in a write finishes it, the puts queued behind it are
 *     drops, and its supervisor restarts it for the next put; an extension
 *     being written leaves the checkpoint it extends readable; a 'D' not
 *     from the writer frees nothing; a pending write counts as held.
 *   - a put built in pieces loads back whole, a cancelled one is not
 *     counted, and a written put's buffer serves the next put;
 *   - a store whose server was cut short names, in one WARN line, the
 *     writes it had prepared whose file is not on disk.
 */
#include "test_harness.h"
#include "core/log.h"
#include "kv_cache/kv_disk.h"
#include "kv_cache/kvstore.h"
#include "runtime/xtc_rt.h"

#include <xtc_inject.h>
#include "core/platform.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_fs.h>
#include <xtc_orc.h>
#include <xtc_proc.h>
#include <xtc_svr.h>

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if TN_WIN32
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#define L 2
#define H 2
#define HD 4
#define MAXSEQ 256

static char g_dir[512];
static uint64_t g_put_key;   /* KvDiskCkpt.kv_key of put() */
static float g_k[L * H * MAXSEQ * HD], g_v[L * H * MAXSEQ * HD];

static KvDiskModel model(uint64_t key) {
    KvDiskModel m = { key, L, H, HD, 1 << 20, KV_DISK_F32 };
    return m;
}

static RunState state(float *k, float *v) {
    RunState s;
    memset(&s, 0, sizeof(s));
    s.key_cache = k; s.value_cache = v; s.max_seq_len = MAXSEQ;
    return s;
}

static float val(int tag, int l, int h, int p, int d) { return (float)(tag * 100000 + l * 10000 + h * 1000 + p * 10 + d); }

static void fill(int tag, int n) {
    for (int p = 0; p < n; p++)
        for (int l = 0; l < L; l++) for (int h = 0; h < H; h++) for (int d = 0; d < HD; d++) {
            size_t i = KV_CACHE_IDX(l, h, p, d, H, MAXSEQ, HD);
            g_k[i] = val(tag, l, h, p, d); g_v[i] = -val(tag, l, h, p, d);
        }
}

/* A checkpoint of positions [0, n) of the cache, tokens base+i. */
static int put(KvDisk *d, const KvDiskModel *m, int base, int n, int64_t now) {
    RunState s = state(g_k, g_v);
    int toks[MAXSEQ];
    for (int i = 0; i < n; i++) toks[i] = base + i;
    float *kv = (float *)malloc((size_t)n * kv_disk_bytes_per_pos(m));
    kv_disk_gather(m, &s, 0, n, kv);
    KvDiskCkpt c = { toks, n, kv, KV_DISK_COLD, g_put_key, 0 };
    int rc = kv_disk_put(d, &c, now);
    free(kv);
    return rc;
}

/* Loads checkpoint matching tokens base.. into a zeroed cache; 1 when the
 * first `want` positions hold tag's values. */
static int loads(KvDisk *d, const KvDiskModel *m, int base, int n, int want, int tag) {
    int toks[MAXSEQ], id = -1;
    for (int i = 0; i < n; i++) toks[i] = base + i;
    int got = kv_disk_match_tokens(d, 0, toks, n, MAXSEQ, &id);
    if (got != want) return 0;
    void *kv = NULL;
    if (kv_disk_load(d, id, got, &kv, 1000) != 0) return 0;
    static float k[L * H * MAXSEQ * HD], v[L * H * MAXSEQ * HD];
    memset(k, 0, sizeof(k)); memset(v, 0, sizeof(v));
    RunState s = state(k, v);
    kv_disk_scatter(m, &s, 0, got, kv);
    free(kv);
    for (int p = 0; p < got; p++)
        for (int l = 0; l < L; l++) for (int h = 0; h < H; h++) for (int dd = 0; dd < HD; dd++) {
            size_t i = KV_CACHE_IDX(l, h, p, dd, H, MAXSEQ, HD);
            if (k[i] != val(tag, l, h, p, dd) || v[i] != -val(tag, l, h, p, dd)) return 0;
        }
    return 1;
}

static void nap(void) {   /* a coarse directory mtime must move */
    (void)xtc_thrd_sleep_ns(20LL * 1000000LL);
}


static int files(void) {
    xtc_fs_dir_t *dd = NULL;
    const char *e = NULL;
    int n = 0;
    if (xtc_fs_dir_open(g_dir, &dd) != XTC_OK) return 0;
    while (xtc_fs_dir_next(dd, &e) == XTC_OK && e) n += e[0] != '.';
    xtc_fs_dir_close(dd);
    return n;
}

/* Bytes of every file in the directory, temp files included. */
static long long dir_bytes(void) {
    xtc_fs_dir_t *dd = NULL;
    const char *e = NULL;
    long long t = 0;
    if (xtc_fs_dir_open(g_dir, &dd) != XTC_OK) return 0;
    while (xtc_fs_dir_next(dd, &e) == XTC_OK && e) {
        char path[1100];
        snprintf(path, sizeof(path), "%s/%s", g_dir, e);
        xtc_fs_stat_t st = XTC_FS_STAT_INIT;
        if (xtc_fs_stat(path, &st) == XTC_OK && !st.is_dir) t += (long long)st.bytes;
    }
    xtc_fs_dir_close(dd);
    return t;
}

static void only_file(char *out, size_t cap) {
    xtc_fs_dir_t *dd = NULL;
    const char *e = NULL;
    out[0] = '\0';
    if (xtc_fs_dir_open(g_dir, &dd) != XTC_OK) return;
    while (xtc_fs_dir_next(dd, &e) == XTC_OK && e)
        if (e[0] != '.') snprintf(out, cap, "%s/%s", g_dir, e);
    xtc_fs_dir_close(dd);
}

static void clear_dir(void) {
    xtc_fs_dir_t *dd = NULL;
    const char *e = NULL;
    char p[1100];
    if (xtc_fs_dir_open(g_dir, &dd) != XTC_OK) return;
    while (xtc_fs_dir_next(dd, &e) == XTC_OK && e)
        if (e[0] != '.' || strncmp(e, ".tmp-", 5) == 0) {
            snprintf(p, sizeof(p), "%s/%s", g_dir, e);
            remove(p);
        }
    xtc_fs_dir_close(dd);
}

/* Overwrites bytes of the only file at off. */
static void poke(long off, const void *b, size_t n) {
    char p[1100];
    only_file(p, sizeof(p));
    FILE *f = fopen(p, "r+b");
    if (!f) return;
    fseek(f, off, SEEK_SET);
    fwrite(b, 1, n, f);
    fclose(f);
}

static void test_roundtrip_and_reopen(void) {
    KvDiskModel m = model(7);
    KvDisk *d = NULL;
    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &m) == 0, "open");
    fill(1, 100);
    TEST_ASSERT(put(d, &m, 500, 100, 10) == 0, "put 100 positions");
    TEST_ASSERT(loads(d, &m, 500, 120, 100, 1), "a longer prompt matches all 100 positions, rows intact");
    TEST_ASSERT(loads(d, &m, 500, 30, 30, 1), "a shorter prompt matches its 30");
    int toks[3] = { 1, 2, 3 }, id;
    TEST_ASSERT(kv_disk_match_tokens(d, 0, toks, 3, MAXSEQ, &id) == 0, "a foreign prompt misses");
    kv_disk_close(d);

    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &m) == 0, "reopen (a restarted server)");
    TEST_ASSERT(loads(d, &m, 500, 100, 100, 1), "the reopened store loads the checkpoint");
    KvDiskModel other = model(8);
    KvDisk *d2 = NULL;
    TEST_ASSERT(kv_disk_open(&d2, g_dir, 1 << 20, &other) == 0, "another model's store");
    TEST_ASSERT(kv_disk_match_tokens(d2, 0, (int[]){ 500, 501 }, 2, MAXSEQ, &id) == 0,
                "another model never matches");
    kv_disk_close(d2);

    fill(2, 150);
    TEST_ASSERT(put(d, &m, 500, 150, 20) == 0, "put an extension");
    TEST_ASSERT_EQ(files(), 1, "the extension replaced the older checkpoint");
    fill(2, 200);
    TEST_ASSERT(put(d, &m, 500, 200, 30) == 0 && files() == 1, "a longer one replaces it too");
    TEST_ASSERT(loads(d, &m, 500, 150, 150, 2), "the extension's rows");
    kv_disk_close(d);
    clear_dir();
}

#if TN_POSIX
/* davros.file.dir_synced: one per directory fsync after a rename. */
static int g_dir_syncs;
static void count_dir_sync(const char *name, void *user) {
    (void)name;
    (void)user;
    g_dir_syncs++;
}
#endif

/* A put syncs the directory after the rename, so a checkpoint whose put
 * returned 0 survives a crash (libcmc 2.3.1 evaluation, F2). */
static void test_dir_synced(void) {
#if TN_POSIX
    KvDiskModel m = model(9);
    KvDisk *d = NULL;
    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &m) == 0, "open");
    TEST_ASSERT(xtc_inject_attach("davros.file.dir_synced", count_dir_sync, NULL) == XTC_OK,
                "attach the directory-sync counter");
    g_dir_syncs = 0;
    fill(3, 40);
    TEST_ASSERT(put(d, &m, 700, 40, 10) == 0, "put");
    TEST_ASSERT(g_dir_syncs >= 1, "the put synced the directory after its rename");
    (void)xtc_inject_detach("davros.file.dir_synced");
    kv_disk_close(d);
    clear_dir();
#endif
}

static void test_budget(void) {
    KvDiskModel m = model(7);
    size_t one = 64 * kv_disk_bytes_per_pos(&m) + 512;   /* a 64-position file is 64 rows + 384 */
    KvDisk *d = NULL;
    TEST_ASSERT(kv_disk_open(&d, g_dir, 3 * one, &m) == 0, "open with room for 3");
    fill(3, 64);
    TEST_ASSERT(put(d, &m, 1000, 64, 100) == 0 && put(d, &m, 2000, 64, 101) == 0 &&
                put(d, &m, 3000, 64, 102) == 0, "three checkpoints");
    TEST_ASSERT(loads(d, &m, 1000, 64, 64, 3) && loads(d, &m, 1000, 64, 64, 3) &&
                loads(d, &m, 3000, 64, 64, 3), "hits: 1000 twice, 3000 once, 2000 never");
    TEST_ASSERT(put(d, &m, 4000, 64, 103) == 0, "a fourth");
    TEST_ASSERT_EQ(files(), 3, "the budget holds three");
    int id;
    TEST_ASSERT(kv_disk_match_tokens(d, 0, (int[]){ 2000 }, 1, MAXSEQ, &id) == 0, "the never-hit one went");
    TEST_ASSERT(kv_disk_match_tokens(d, 0, (int[]){ 1000 }, 1, MAXSEQ, &id) == 1, "the hit ones stay");
    KvDiskStats st;
    kv_disk_stats(d, &st);
    TEST_ASSERT(st.evictions == 1 && st.entries == 3 && st.bytes <= 3 * one, "stats");
    /* Decay: 1000 has the most hits, but they are 100 half-lives old; 3000
     * and 4000 are hit now, so 1000 is the one to go. */
    int64_t later = 1000 + 100LL * KV_DISK_HALF_LIFE_S;
    int t3[64], t4[64];
    for (int i = 0; i < 64; i++) { t3[i] = 3000 + i; t4[i] = 4000 + i; }
    void *kv = NULL;
    int i3 = -1, i4 = -1;
    (void)kv_disk_match_tokens(d, 0, t3, 64, MAXSEQ, &i3);
    TEST_ASSERT(kv_disk_load(d, i3, 64, &kv, later) == 0, "hit 3000 now");
    free(kv);
    (void)kv_disk_match_tokens(d, 0, t4, 64, MAXSEQ, &i4);
    TEST_ASSERT(kv_disk_load(d, i4, 64, &kv, later) == 0, "hit 4000 now");
    free(kv);
    TEST_ASSERT(put(d, &m, 5000, 64, later) == 0, "a fifth, much later");
    TEST_ASSERT(kv_disk_match_tokens(d, 0, (int[]){ 1000 }, 1, MAXSEQ, &id) == 0,
                "old hits decayed: the most-hit checkpoint went");
    TEST_ASSERT(kv_disk_match_tokens(d, 0, (int[]){ 3000 }, 1, MAXSEQ, &id) == 1 &&
                kv_disk_match_tokens(d, 0, (int[]){ 4000 }, 1, MAXSEQ, &id) == 1, "the fresh hits stay");
    TEST_ASSERT(put(d, &m, 6000, 64 * 4, later) != 0, "bigger than the budget: refused");
    kv_disk_close(d);
    clear_dir();
}

static void test_corrupt(void) {
    KvDiskModel m = model(7);
    KvDisk *d = NULL;
    fill(4, 100);
    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &m) == 0 && put(d, &m, 1, 100, 1) == 0, "put");
    kv_disk_close(d);
    uint32_t abi = 999;
    poke(8, &abi, sizeof(abi));   /* KvDiskHeader.abi */
    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &m) == 0, "open over a wrong-ABI file");
    TEST_ASSERT_EQ(files(), 0, "the wrong-ABI file was removed");
    TEST_ASSERT(put(d, &m, 1, 100, 1) == 0, "put again");
    kv_disk_close(d);
    poke(104, "zz", 2);   /* the tokens, right after the 104-byte header */
    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &m) == 0, "open over corrupt tokens");
    TEST_ASSERT_EQ(files(), 0, "the file whose meta hash fails was removed");
    TEST_ASSERT(put(d, &m, 1, 100, 1) == 0, "put again");
    char p[1100];
    only_file(p, sizeof(p));
    FILE *f = fopen(p, "rb");
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fclose(f);
    float junk = 12345.0f;
    poke(size - 4, &junk, sizeof(junk));   /* the last V value */
    int toks[100], id;
    for (int i = 0; i < 100; i++) toks[i] = 1 + i;
    void *kv = NULL;
    TEST_ASSERT(kv_disk_match_tokens(d, 0, toks, 100, MAXSEQ, &id) == 100, "the payload-corrupt file matches");
    TEST_ASSERT(kv_disk_load(d, id, 30, &kv, 2) == 0 && kv, "its intact first chunk loads");
    free(kv);
    kv = NULL;
    TEST_ASSERT(kv_disk_load(d, id, 100, &kv, 2) != 0 && !kv, "the corrupt last chunk fails the load");
    TEST_ASSERT_EQ(files(), 0, "and the file is removed");
    TEST_ASSERT(kv_disk_match_tokens(d, 0, toks, 100, MAXSEQ, &id) == 0, "and forgotten");
    KvDiskStats st;
    kv_disk_stats(d, &st);
    TEST_ASSERT_EQ((int)st.corrupt, 2, "this store removed two corrupt files (tokens, payload)");
    kv_disk_close(d);
    clear_dir();
}

/* Reads bytes of the only file at off (zeros when it is missing). */
static void peek(long off, void *b, size_t n) {
    char p[1100];
    memset(b, 0, n);
    only_file(p, sizeof(p));
    FILE *f = fopen(p, "rb");
    if (!f) return;
    fseek(f, off, SEEK_SET);
    if (fread(b, 1, n, f) != n) memset(b, 0, n);
    fclose(f);
}

/* The only file's size. */
static long file_size(void) {
    char p[1100];
    only_file(p, sizeof(p));
    FILE *f = fopen(p, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fclose(f);
    return size;
}

/* Rewrites the only file, a format 5 checkpoint, as format abi (3 or 4):
 * the 96-byte header without header_hash, the tokens and chunk table
 * right after it, and the payload moved to its aligned offset there. */
static void to_old_format(uint32_t abi) {
    char p[1100];
    only_file(p, sizeof(p));
    const long size = file_size();
    unsigned char *b = (unsigned char *)malloc((size_t)size);
    unsigned char *o = (unsigned char *)calloc(1, (size_t)size);
    FILE *f = fopen(p, "rb");
    TEST_ASSERT(b && o && f && fread(b, 1, (size_t)size, f) == (size_t)size, "read the checkpoint");
    if (f) fclose(f);
    int32_t n = 0;
    uint64_t off = 0;
    memcpy(&n, b + 44, 4);     /* n_tokens */
    memcpy(&off, b + 64, 8);   /* payload_off */
    const size_t meta = (size_t)n * 4 + (size_t)(n + KV_DISK_CHUNK - 1) / KV_DISK_CHUNK * 8;
    const uint64_t off_old = (96 + meta + 63) / 64 * 64;
    const uint32_t hb = 96;
    memcpy(o, b, 96);
    memcpy(o + 8, &abi, 4);
    memcpy(o + 12, &hb, 4);
    memcpy(o + 64, &off_old, 8);
    memcpy(o + 96, b + 104, meta);
    memcpy(o + off_old, b + off, (size_t)(size - (long)off));
    f = fopen(p, "wb");
    TEST_ASSERT(f && fwrite(o, 1, (size_t)(size - (long)(off - off_old)), f) ==
                (size_t)(size - (long)(off - off_old)), "write it back in the old format");
    if (f) fclose(f);
    free(b);
    free(o);
}

/* Format 5's header hash (row 3-100): a bit flipped in a field the scan
 * trusts gets the file removed, not indexed as another model's or under
 * another request key (the size checks already catch n_tokens and
 * payload_off); formats 3 and 4, which have no hash, still load, and a
 * hit on one leaves it loadable. */
static void test_header_hash(void) {
    KvDiskModel m = model(7), f16 = model(7);
    kv_disk_model_kv_type(&f16, KV_DISK_F16);
    KvDisk *d = NULL;
    fill(5, 100);
    static const struct { long off; unsigned char bit; const char *what; } flips[] = {
        { 16, 0x40, "a model_key bit" },
        { 24, 0x01, "a kv_key bit" },
        { 44, 0x01, "an n_tokens bit" },
        { 64, 0x40, "a payload_off bit" },
    };
    for (size_t i = 0; i < sizeof(flips) / sizeof(flips[0]); i++) {
        TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &m) == 0 && put(d, &m, 1, 100, 1) == 0, "put");
        kv_disk_close(d);
        unsigned char c = 0;
        peek(flips[i].off, &c, 1);
        c ^= flips[i].bit;
        poke(flips[i].off, &c, 1);
        TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &m) == 0, "open over the flipped header");
        TEST_ASSERT_EQ(files(), 0, flips[i].what);
        KvDiskStats st;
        kv_disk_stats(d, &st);
        TEST_ASSERT(st.entries == 0 && st.bytes == 0, "and it is not in the index");
        kv_disk_close(d);
        clear_dir();
    }
    for (int k = 0; k < 2; k++) {
        const KvDiskModel *mm = k ? &f16 : &m;
        const size_t bytes = 100 * kv_disk_bytes_per_pos(mm);
        unsigned char *raw = (unsigned char *)malloc(bytes);
        int toks[100], id = -1;
        for (size_t j = 0; raw && j < bytes; j++) raw[j] = (unsigned char)(j * 5 + k);
        for (int j = 0; j < 100; j++) toks[j] = 1 + j;
        KvDiskCkpt c = { toks, 100, raw, KV_DISK_COLD, 0, 0 };
        TEST_ASSERT(raw && kv_disk_open(&d, g_dir, 1 << 20, mm) == 0 && kv_disk_put(d, &c, 1) == 0,
                    "put");
        kv_disk_close(d);
        to_old_format(k ? KV_DISK_ABI_TYPED : KV_DISK_ABI_F32);
        TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, mm) == 0, "open over an old format");
        void *kv = NULL;
        TEST_ASSERT(kv_disk_match_tokens(d, 0, toks, 100, MAXSEQ, &id) == 100 &&
                    kv_disk_load(d, id, 100, &kv, 2) == 0 && kv && memcmp(kv, raw, bytes) == 0,
                    "a format 3 or 4 checkpoint loads, its bytes intact");
        free(kv);
        kv_disk_close(d);
        TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, mm) == 0 &&
                    kv_disk_match_tokens(d, 0, toks, 100, MAXSEQ, &id) == 100 && files() == 1,
                    "and still matches after its hit was counted");
        kv_disk_close(d);
        free(raw);
        clear_dir();
    }
}

/* A store in the device parts' own KV type (row 3-66): an F16 payload is
 * half an F32 one, with its type in the header, and loads back as the
 * same bytes; an F32 store on the directory takes it for another model's
 * (no match, not removed), and an old header whose format and type
 * disagree is removed. */
static void test_kv_types(void) {
    KvDiskModel f32 = model(7), f16 = model(7);
    kv_disk_model_kv_type(&f16, KV_DISK_F16);
    KvDiskModel q8 = { 7, 2, 2, 32, 100, KV_DISK_F32 };
    const size_t q8_f32 = kv_disk_bytes_per_pos(&q8);
    kv_disk_model_kv_type(&q8, KV_DISK_Q8);
    TEST_ASSERT(kv_disk_bytes_per_pos(&f16) * 2 == kv_disk_bytes_per_pos(&f32) &&
                q8_f32 == 1024 && kv_disk_bytes_per_pos(&q8) == 272 && f16.key != f32.key,
                "a payload's bytes follow its type; a typed store has a key of its own");
    KvDisk *d = NULL;
    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &f16) == 0, "an F16 store");
    const int n = 70;
    const size_t bytes = (size_t)n * kv_disk_bytes_per_pos(&f16);
    unsigned char *kv = (unsigned char *)malloc(bytes);
    int toks[70];
    for (size_t i = 0; kv && i < bytes; i++) kv[i] = (unsigned char)(i * 7 + 3);
    for (int i = 0; i < n; i++) toks[i] = 900 + i;
    KvDiskCkpt c = { toks, n, kv, KV_DISK_COLD, 0, 0 };
    TEST_ASSERT(kv && kv_disk_put(d, &c, 1) == 0, "put an F16 checkpoint");
    uint32_t abi = 0;
    int32_t type = -1;
    peek(8, &abi, sizeof(abi));
    peek(52, &type, sizeof(type));   /* KvDiskHeader.kv_type */
    TEST_ASSERT(abi == KV_DISK_ABI && type == KV_DISK_F16 &&
                file_size() == (long)((104 + 70 * 4 + 2 * 8 + 63) / 64 * 64 + bytes),
                "format 5, its type in the header, half an F32 file's payload");
    int id = -1;
    void *got = NULL;
    TEST_ASSERT(kv_disk_match_tokens(d, 0, toks, n, MAXSEQ, &id) == n &&
                kv_disk_load(d, id, n, &got, 2) == 0 && got && memcmp(got, kv, bytes) == 0,
                "it loads back as the same bytes");
    free(got);
    kv_disk_close(d);

    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &f32) == 0, "an F32 store on the directory");
    TEST_ASSERT(kv_disk_match_tokens(d, 0, toks, n, MAXSEQ, &id) == 0 && files() == 1,
                "it never matches the F16 file and leaves it");
    kv_disk_close(d);
    clear_dir();
    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &f32) == 0 && put(d, &f32, 1, 64, 1) == 0,
                "an F32 put");
    peek(8, &abi, sizeof(abi));
    peek(52, &type, sizeof(type));
    TEST_ASSERT(abi == KV_DISK_ABI && type == KV_DISK_F32, "an F32 checkpoint is format 5 too");
    kv_disk_close(d);
    to_old_format(KV_DISK_ABI_F32);
    abi = KV_DISK_ABI_TYPED;
    poke(8, &abi, sizeof(abi));   /* format 4 claiming an F32 payload */
    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &f32) == 0 && files() == 0,
                "a format that disagrees with its type is removed");
    kv_disk_close(d);
    free(kv);
    clear_dir();
}

static void resize(long n) {
    char p[1100];
    only_file(p, sizeof(p));
    int fd = -1;
    TEST_ASSERT(xtc_fs_open(p, XTC_FS_READ | XTC_FS_WRITE, &fd) == XTC_OK &&
                xtc_fs_ftruncate(fd, n) == XTC_OK, "resize the file");
    if (fd >= 0) (void)xtc_fs_close(fd);
}

/* Files that pass the hashes but not this model: each is removed at the
 * next scan (shared directories are untrusted). */
static void test_hostile(void) {
    KvDiskModel m = model(7), thin = model(7), small = model(7);
    thin.n_kv_heads = 1;   /* this model's key, another shape */
    small.vocab = 100;     /* put() writes ids 1000.., outside it */
    KvDisk *d = NULL;
    fill(8, 64);
    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &thin) == 0 && put(d, &thin, 1000, 64, 1) == 0,
                "a file under this key with one KV head");
    kv_disk_close(d);
    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &m) == 0, "open with two KV heads");
    TEST_ASSERT_EQ(files(), 0, "the wrong-shape file was removed");
    TEST_ASSERT(put(d, &m, 1000, 64, 1) == 0, "put");
    kv_disk_close(d);
    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &small) == 0, "open with a 100-token vocabulary");
    TEST_ASSERT_EQ(files(), 0, "the file with token ids >= vocab was removed");
    kv_disk_close(d);

    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &m) == 0 && put(d, &m, 1000, 64, 1) == 0, "put");
    kv_disk_close(d);
    long size = file_size();
    uint64_t off = 0;
    char p[1100];
    only_file(p, sizeof(p));
    FILE *f = fopen(p, "rb");
    fseek(f, 64, SEEK_SET);   /* KvDiskHeader.payload_off */
    TEST_ASSERT(fread(&off, sizeof(off), 1, f) == 1, "read payload_off");
    fclose(f);
    off += 64;
    poke(64, &off, sizeof(off));
    resize(size + 64);   /* the size still adds up */
    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &m) == 0, "open over a moved payload");
    TEST_ASSERT_EQ(files(), 0, "a payload offset past the metadata's end was removed");
    clear_dir();
    TEST_ASSERT(put(d, &m, 1000, 64, 1) == 0, "put");
    kv_disk_close(d);
    /* 2 * 4 * 2^21^3 bytes per position is 2^66: 0 in 64 bits, so the
     * file "fits" with no payload at all. */
    int32_t huge[3] = { 1 << 21, 1 << 21, 1 << 21 };
    poke(32, huge, sizeof(huge));   /* n_layers, n_kv_heads, head_dim */
    off -= 64;
    resize((long)off);
    KvDiskModel other = model(9);
    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &other) == 0, "open over a wrapping shape");
    TEST_ASSERT_EQ(files(), 0, "a shape whose size wraps was removed");
    kv_disk_close(d);
    clear_dir();
}

/* Not regular files: each is skipped, left alone, and the scan does not
 * block. */
static void test_not_files(void) {
    KvDiskModel m = model(7);
    KvDisk *d = NULL;
    char p[1100], out[1100], outdir[600];
    snprintf(outdir, sizeof(outdir), "%s.out", g_dir);
    TEST_ASSERT(xtc_fs_mkdir(outdir) == XTC_OK, "a directory outside the store");
    fill(9, 64);
    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &m) == 0 && put(d, &m, 1000, 64, 1) == 0, "put");
    kv_disk_close(d);
    /* The checkpoint moves outside; a link to it takes its name. */
    only_file(p, sizeof(p));
    snprintf(out, sizeof(out), "%s/moved.dvkv", outdir);
#if TN_WIN32
    /* Symlinks need a privilege on Windows and FIFOs do not exist: only
     * the directory case runs. */
    TEST_ASSERT(rename(p, out) == 0, "the checkpoint moved outside");
    snprintf(p, sizeof(p), "%s/dir.dvkv", g_dir);
    TEST_ASSERT(xtc_fs_mkdir(p) == XTC_OK, "a directory");
    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &m) == 0, "open over it");
    TEST_ASSERT_EQ(files(), 1, "and nothing was removed");
    kv_disk_close(d);
    (void)xtc_fs_rmdir(p);
    remove(out);
    (void)xtc_fs_rmdir(outdir);
#else
    TEST_ASSERT(rename(p, out) == 0 && symlink(out, p) == 0, "a symlink to a checkpoint outside");
    snprintf(p, sizeof(p), "%s/fifo.dvkv", g_dir);
    TEST_ASSERT(mkfifo(p, 0600) == 0, "a FIFO");
    snprintf(p, sizeof(p), "%s/loop.dvkv", g_dir);
    TEST_ASSERT(symlink(p, p) == 0, "a symlink loop");
    snprintf(p, sizeof(p), "%s/dir.dvkv", g_dir);
    TEST_ASSERT(mkdir(p, 0700) == 0, "a directory");
    alarm(30);   /* a FIFO open that blocks fails the test instead of hanging it */
    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &m) == 0, "open over them");
    int toks[64], id;
    for (int i = 0; i < 64; i++) toks[i] = 1000 + i;
    TEST_ASSERT(kv_disk_match_tokens(d, 0, toks, 64, MAXSEQ, &id) == 0,
                "the linked checkpoint is not indexed");
    TEST_ASSERT_EQ(files(), 4, "and nothing was removed");
    kv_disk_close(d);
    /* Indexed as a file, then swapped for a link before the load: the
     * load refuses it and the target's header (hit count) is unchanged. */
    clear_dir();
    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &m) == 0 && put(d, &m, 1000, 64, 1) == 0, "put");
    TEST_ASSERT(kv_disk_match_tokens(d, 0, toks, 64, MAXSEQ, &id) == 64, "indexed");
    only_file(p, sizeof(p));
    TEST_ASSERT(rename(p, out) == 0 && symlink(out, p) == 0, "swapped for a link");
    char before[104] = { 0 }, after[104] = { 1 };
    FILE *f = fopen(out, "rb");
    TEST_ASSERT(f && fread(before, 1, 104, f) == 104, "read the target's header");
    if (f) fclose(f);
    void *kv = NULL;
    TEST_ASSERT(kv_disk_load(d, id, 64, &kv, 5000) != 0 && !kv, "the load refuses the link");
    f = fopen(out, "rb");
    TEST_ASSERT(f && fread(after, 1, 104, f) == 104 && memcmp(before, after, 104) == 0,
                "the target's header was not written");
    if (f) fclose(f);
    alarm(0);
    kv_disk_close(d);
    clear_dir();
    remove(out);
    rmdir(outdir);
#endif
}

/* Writes n bytes to <dir>/name, its mtime age_s seconds ago. */
static void plant(const char *name, size_t n, long age_s) {
    char p[1100];
    snprintf(p, sizeof(p), "%s/%s", g_dir, name);
    FILE *f = fopen(p, "wb");
    static char zero[4096];
    for (size_t w = 0; f && w < n; w += sizeof(zero))
        fwrite(zero, 1, n - w < sizeof(zero) ? n - w : sizeof(zero), f);
    if (f) fclose(f);
#if TN_WIN32
    /* FILETIME: 100 ns ticks. */
    HANDLE h = CreateFileA(p, FILE_WRITE_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    FILETIME now;
    GetSystemTimeAsFileTime(&now);
    ULARGE_INTEGER t;
    t.LowPart = now.dwLowDateTime;
    t.HighPart = now.dwHighDateTime;
    t.QuadPart -= (ULONGLONG)age_s * 10000000ULL;
    FILETIME then = { t.LowPart, t.HighPart };
    TEST_ASSERT(h != INVALID_HANDLE_VALUE && SetFileTime(h, NULL, &then, &then), "set the planted file's mtime");
    if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
#else
    struct timespec ts[2];
    clock_gettime(CLOCK_REALTIME, &ts[0]);
    ts[0].tv_sec -= age_s;
    ts[1] = ts[0];
    TEST_ASSERT(utimensat(AT_FDCWD, p, ts, 0) == 0, "set the planted file's mtime");
#endif
}

static int exists(const char *name) {
    char p[1100];
    snprintf(p, sizeof(p), "%s/%s", g_dir, name);
    return xtc_fs_exists(p);
}

static void test_temp_files(void) {
    /* Outside a simulation the store's clock is the wall clock the file
     * system stamps mtimes with: the ages below are wall ages. */
    const int64_t r0 = xtc_clock_real(), now = kv_disk_now_ns(), r1 = xtc_clock_real();
    TEST_ASSERT(now >= r0 && now <= r1, "the store's clock reads the wall clock");
    KvDiskModel m = model(7);
    size_t one = 64 * kv_disk_bytes_per_pos(&m) + 512;
    plant(".tmp-STALE1", 1000, 2 * 3600);
    plant(".tmp-FRESH1", one, 60);
    KvDisk *d = NULL;
    TEST_ASSERT(kv_disk_open(&d, g_dir, 2 * one, &m) == 0, "open over two temp files");
    TEST_ASSERT(!exists(".tmp-STALE1"), "the two-hour-old temp file was removed");
    TEST_ASSERT(exists(".tmp-FRESH1"), "the minute-old one is left (a write may be in flight)");
    KvDiskStats st;
    kv_disk_stats(d, &st);
    TEST_ASSERT(st.bytes == one, "the fresh temp file counts toward the budget");
    fill(10, 64);
    TEST_ASSERT(put(d, &m, 100, 64, 1) == 0, "one checkpoint fits beside it");
    TEST_ASSERT(put(d, &m, 200, 64, 2) == 0 && files() == 1,
                "a second evicts the first: the temp file holds the other share");
    kv_disk_close(d);
    clear_dir();
}

static void test_two_stores(void) {
    KvDiskModel m = model(7);
    size_t one = 64 * kv_disk_bytes_per_pos(&m) + 512;
    KvDisk *a = NULL, *b = NULL;
    TEST_ASSERT(kv_disk_open(&a, g_dir, 2 * one, &m) == 0 && kv_disk_open(&b, g_dir, 2 * one, &m) == 0,
                "two stores on one directory");
    fill(5, 64);
    TEST_ASSERT(put(a, &m, 100, 64, 1) == 0, "a writes");
    nap();
    TEST_ASSERT(loads(b, &m, 100, 64, 64, 5), "b loads a's checkpoint");
    nap();
    TEST_ASSERT(put(b, &m, 200, 64, 2) == 0, "b writes");
    nap();
    TEST_ASSERT(put(a, &m, 300, 64, 3) == 0, "a writes a third");
    TEST_ASSERT_EQ(files(), 2, "the shared budget holds two files across both stores");
    nap();
    int id;
    TEST_ASSERT(kv_disk_match_tokens(b, 0, (int[]){ 300 }, 1, MAXSEQ, &id) == 1, "b sees a's newest");
    TEST_ASSERT(kv_disk_match_tokens(a, 0, (int[]){ 100 }, 1, MAXSEQ, &id) == 1, "a hit one survives");
    kv_disk_close(a);
    kv_disk_close(b);
    clear_dir();
}

/* Store b scans the directory, then a writes at once, often within the
 * same tick of the directory's mtime clock (15.6 ms on Windows): b still
 * sees the new file.  Sixteen rounds, since a write lands in the same tick
 * only some of the time. */
static void test_write_in_the_same_tick(void) {
    KvDiskModel m = model(7);
    KvDisk *a = NULL;
    TEST_ASSERT(kv_disk_open(&a, g_dir, 1 << 24, &m) == 0, "a opens");
    int seen = 0;
    for (int r = 0; r < 16; r++) {
        KvDisk *b = NULL;
        fill(5, 64);
        if (kv_disk_open(&b, g_dir, 1 << 24, &m) != 0) break;
        seen += put(a, &m, 1000 * (r + 1), 64, 1) == 0 && loads(b, &m, 1000 * (r + 1), 64, 64, 5);
        kv_disk_close(b);
    }
    TEST_ASSERT_EQ(seen, 16, "b sees a's write right after its own scan, every round");
    kv_disk_close(a);
    clear_dir();
}

/* The davros.kv_disk.put hook: store g_racer writes its own checkpoint
 * while the hooked store is between its budget check and its write. */
static KvDisk *g_racer;
static void race_put(const char *name, void *ud) {
    (void)name;
    KvDisk *b = g_racer;
    g_racer = NULL;   /* b's own put passes the same point */
    if (b) TEST_ASSERT(put(b, (const KvDiskModel *)ud, 300, 64, 3) == 0, "b writes meanwhile");
}

static void test_concurrent_writers(void) {
    KvDiskModel m = model(7);
    size_t one = 64 * kv_disk_bytes_per_pos(&m) + 512;
    KvDisk *a = NULL, *b = NULL;
    TEST_ASSERT(kv_disk_open(&a, g_dir, 2 * one, &m) == 0 &&
                kv_disk_open(&b, g_dir, 2 * one, &m) == 0, "two stores, room for two files");
    fill(11, 64);
    TEST_ASSERT(put(a, &m, 100, 64, 1) == 0, "a writes one");
    nap();
    g_racer = b;
    TEST_ASSERT(xtc_inject_attach("davros.kv_disk.put", race_put, &m) == XTC_OK, "attach");
    TEST_ASSERT(put(a, &m, 200, 64, 2) == 0, "a writes a second, b a third at the same time");
    (void)xtc_inject_detach("davros.kv_disk.put");
    TEST_ASSERT_EQ(files(), 2, "the directory is back within the budget after both writes");
    int id;
    TEST_ASSERT(kv_disk_match_tokens(a, 0, (int[]){ 200 }, 1, MAXSEQ, &id) == 1,
                "the writer kept the file it just wrote");
    kv_disk_close(a);
    kv_disk_close(b);
    clear_dir();
}

static void test_keys(void) {
    Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.dim = 8; cfg.n_layers = L; cfg.n_heads = H; cfg.n_kv_heads = H; cfg.vocab_size = 1024;
    cfg.rope_theta = 10000.0f;
    KvDiskModel m, m2;
    static char file_a[3 * 4096 * 70], file_b[sizeof(file_a)];
    memset(file_a, 1, sizeof(file_a));
    memcpy(file_b, file_a, sizeof(file_a));
    file_b[4096 + 100] = 2;   /* one byte of a sampled weights page differs */
    TEST_ASSERT(kv_disk_file_id(file_a, sizeof(file_a), 4096) !=
                kv_disk_file_id(file_b, sizeof(file_b), 4096), "a weights byte changes the file id");
    kv_disk_model(&m, &cfg, 11, 0);
    cfg.rope_layout = 2;
    kv_disk_model(&m2, &cfg, 11, 0);
    TEST_ASSERT(m.key != m2.key, "--rope-layout changes the model key");
    cfg.rope_layout = 0; cfg.rope_freq_scale = 0.5f;
    kv_disk_model(&m2, &cfg, 11, 0);
    TEST_ASSERT(m.key != m2.key, "the RoPE scaling changes the model key");
    cfg.rope_freq_scale = 0; cfg.swa_window = 4096;
    kv_disk_model(&m2, &cfg, 11, 0);
    TEST_ASSERT(m.key != m2.key, "a sliding window changes the model key");
    cfg.swa_window = 0;
    kv_disk_model(&m2, &cfg, 12, 0);
    TEST_ASSERT(m.key != m2.key, "another file id changes the model key");

    KvDisk *d = NULL;
    TEST_ASSERT(kv_disk_open(&d, g_dir, 1 << 20, &m) == 0, "open");
    fill(6, 64);
    g_put_key = 0xabc;
    TEST_ASSERT(put(d, &m, 700, 64, 1) == 0, "put under one request key");
    g_put_key = 0;
    int toks[64], id;
    for (int i = 0; i < 64; i++) toks[i] = 700 + i;
    TEST_ASSERT(kv_disk_match_tokens(d, 0, toks, 64, MAXSEQ, &id) == 0 &&
                kv_disk_match_tokens(d, 0xabd, toks, 64, MAXSEQ, &id) == 0,
                "another request key (none, or another adapter or salt) never matches its tokens");
    TEST_ASSERT(kv_disk_match_tokens(d, 0xabc, toks, 64, MAXSEQ, &id) == 64, "its own key does");
    fill(7, 64);
    TEST_ASSERT(put(d, &m, 700, 64, 2) == 0 && files() == 2,
                "the same tokens unkeyed are another checkpoint, not a replacement");
    kv_disk_close(d);
    clear_dir();

    KvKey base = { 0, 0, 0, 0 }, ad = { 5, 0, 0, 0 }, sa = { 0, 5, 0, 0 }, st = { 0, 0, 9, 0 };
    KvKey dv = { 0, 0, 0, 5 }, dva = { 5, 0, 0, 5 };
    uint64_t kb = 1, ka = 0, ks = 0, kst = 0, kd = 0, kda = 0;
    TEST_ASSERT(kvstore_key(base, &kb) == 0 && kb == 0, "the base model, unsalted: disk key 0");
    TEST_ASSERT(kvstore_key(ad, &ka) == 0 && kvstore_key(sa, &ks) == 0 && ka && ks && ka != ks,
                "an adapter and a salt of the same value get different nonzero disk keys");
    TEST_ASSERT(kvstore_key(dv, &kd) == 0 && kvstore_key(dva, &kda) == 0 && kd && kd != ka && kd != ks &&
                kda != ka && kda != kd,
                "a prefill device's KV gets a disk key of its own (a CPU-only server never reads it)");
    TEST_ASSERT(kvstore_key(st, &kst) != 0, "steered KV has no disk key (not persisted)");
}

static void test_inflight_cap(void) {
    KvStore k;
    KvDiskModel m = model(7);
    kvstore_init(&k, g_dir, 1 << 20, &m, 1);
    TEST_ASSERT(k.inflight_cap == KVSTORE_INFLIGHT_CAP, "the default cap");
    k.inflight_cap = 100;
    TEST_ASSERT(kvstore_reserve(&k, 500) == 0, "with nothing waiting one put is taken, whatever its size");
    TEST_ASSERT(kvstore_reserve(&k, 10) != 0 && atomic_load(&k.put_drops) == 1,
                "beyond the cap a put is dropped and counted");
    kvstore_release(&k, 500);
    TEST_ASSERT(kvstore_reserve(&k, 60) == 0 && kvstore_reserve(&k, 40) == 0, "up to the cap");
    TEST_ASSERT(kvstore_reserve(&k, 1) != 0 && atomic_load(&k.put_drops) == 2, "one byte over");
    kvstore_release(&k, 60);
    TEST_ASSERT(kvstore_reserve(&k, 60) == 0, "a written put makes room");
    TEST_ASSERT_EQ((int)atomic_load(&k.inflight), 100, "the bytes waiting");
    kvstore_fini(&k);
}

static void test_read_cap(void) {
    KvStore k;
    KvDiskModel m = model(7);
    kvstore_init(&k, g_dir, 1 << 20, &m, 1);
    TEST_ASSERT(k.read_cap == KVSTORE_READ_CAP, "the default read cap");
    const uint64_t chunk = (uint64_t)KV_DISK_CHUNK * kv_disk_bytes_per_pos(&m);
    TEST_ASSERT(kvstore_read_bytes(&k, 1) == chunk && kvstore_read_bytes(&k, KV_DISK_CHUNK + 1) ==
                2 * chunk && kvstore_read_bytes(&k, 0) == 0, "a read's bound is its whole chunks");
    k.read_cap = 100;
    TEST_ASSERT(kvstore_read_reserve(&k, 500) == 0,
                "with none held one read is taken, whatever its size");
    TEST_ASSERT(kvstore_read_reserve(&k, 10) != 0, "beyond the cap a read waits");
    kvstore_read_release(&k, 500);
    TEST_ASSERT(kvstore_read_reserve(&k, 60) == 0 && kvstore_read_reserve(&k, 40) == 0,
                "up to the cap");
    TEST_ASSERT(kvstore_read_reserve(&k, 1) != 0, "one byte over");
    kvstore_read_release(&k, 60);
    TEST_ASSERT(kvstore_read_reserve(&k, 60) == 0, "a freed read makes room");
    TEST_ASSERT(atomic_load(&k.put_drops) == 0 && atomic_load(&k.inflight) == 0,
                "reads count no put drops and no puts' bytes");
    kvstore_fini(&k);
}

/* What --kv-events reads (kvstore_events): kv_disk_each lists this
 * model's checkpoints, and the generation moves whenever that list may
 * change (a put, an eviction, a rescan), not on a load. */
typedef struct { int n, first[8]; } Each;
static void each_one(void *ud, const int *tokens, int n, uint64_t kv_key) {
    Each *e = (Each *)ud;
    (void)kv_key;
    if (e->n < 8 && n > 0) e->first[e->n] = tokens[0];
    e->n++;
}

static void test_each_and_generation(void) {
    KvDiskModel m = model(7), other = model(8);
    size_t one = 64 * kv_disk_bytes_per_pos(&m) + 512;
    KvDisk *d = NULL, *d2 = NULL;
    TEST_ASSERT(kv_disk_open(&d, g_dir, 2 * one, &m) == 0, "open with room for 2");
    TEST_ASSERT(kv_disk_open(&d2, g_dir, 4 * one, &other) == 0, "another model's store, same dir");
    fill(5, 64);
    unsigned long long g0 = kv_disk_generation(d);
    TEST_ASSERT(put(d, &m, 1000, 64, 10) == 0 && kv_disk_generation(d) != g0, "a put moves it");
    TEST_ASSERT(put(d2, &other, 9000, 64, 10) == 0, "the other model writes one");
    Each e = { 0, { 0 } };
    int id;
    (void)kv_disk_match_tokens(d, 0, (int[]){ 1000 }, 1, MAXSEQ, &id);   /* rescans */
    kv_disk_each(d, each_one, &e);
    TEST_ASSERT(e.n == 1 && e.first[0] == 1000, "each lists this model's checkpoint only");
    unsigned long long g1 = kv_disk_generation(d);
    void *kv = NULL;
    TEST_ASSERT(kv_disk_load(d, id, 64, &kv, 11) == 0 && kv_disk_generation(d) == g1,
                "a load leaves it");
    free(kv);
    TEST_ASSERT(put(d, &m, 2000, 64, 12) == 0 && put(d, &m, 3000, 64, 13) == 0,
                "two more: the budget evicts one");
    memset(&e, 0, sizeof(e));
    kv_disk_each(d, each_one, &e);
    TEST_ASSERT(kv_disk_generation(d) != g1 && e.n == 2, "the eviction moved it; two remain");
    kv_disk_close(d2);
    kv_disk_close(d);
    clear_dir();
}

/* A store opened on a directory over its budget (row 3-81): kv_disk_settle
 * on the open's own scan evicts the oldest, least hit checkpoints only
 * until the directory fits, never below: four files, a budget of two and
 * a half, two left, the two written last. */
static void test_settle_over_budget(void) {
    KvDiskModel m = model(10);
    const size_t one = 64 * kv_disk_bytes_per_pos(&m) + 512;
    KvDisk *d = NULL;
    clear_dir();
    TEST_ASSERT(kv_disk_open(&d, g_dir, 8 * one, &m) == 0, "open with room for 8");
    fill(7, 64);
    for (int i = 0; i < 4; i++) (void)put(d, &m, 1000 * (i + 1), 64, 100 + i);
    kv_disk_close(d);
    TEST_ASSERT_EQ(files(), 4, "four checkpoints");
    TEST_ASSERT(kv_disk_open(&d, g_dir, 5 * one / 2, &m) == 0, "reopened with room for 2.5");
    TEST_ASSERT_EQ(files(), 4, "the open itself evicts nothing");
    kv_disk_settle(d, 0, 200);
    TEST_ASSERT_EQ(files(), 2, "settling evicts down to the budget, not below");
    int id;
    TEST_ASSERT(kv_disk_match_tokens(d, 0, (int[]){ 3000 }, 1, MAXSEQ, &id) == 1 &&
                kv_disk_match_tokens(d, 0, (int[]){ 4000 }, 1, MAXSEQ, &id) == 1,
                "the two written last stay");
    kv_disk_settle(d, 1, 200);
    TEST_ASSERT_EQ(files(), 2, "within the budget, a settle evicts nothing");
    kv_disk_close(d);
    clear_dir();
}

/* The index scans a directory's checkpoints in file-name order, whatever
 * order the directory lists them in (ZFS's changes from one listing to the
 * next), so every choice made over it is a function of the files alone.
 * Seen through an eviction tie: four checkpoints with the same creation
 * time and no hits, then a fifth beyond the budget, which evicts the
 * first of the four in the index; the same files, three times in fresh
 * directories, evict the same one each time. */
static int tie_victim(int k) {
    KvDiskModel m = model(9);
    size_t one = 64 * kv_disk_bytes_per_pos(&m) + 512;
    KvDisk *d = NULL;
    char dir[600];
    snprintf(dir, sizeof(dir), "%s/tie%d", g_dir, k);   /* a fresh directory each time */
    if (kv_disk_open(&d, dir, 4 * one, &m) != 0) return -1;
    fill(6, 64);
    const int bases[4] = { 5000, 3000, 1000, 4000 };
    for (int i = 0; i < 4; i++) (void)put(d, &m, bases[i], 64, 10);
    (void)put(d, &m, 2000, 64, 10);   /* evicts one of the four */
    int gone = -1, id;
    for (int i = 0; i < 4; i++)
        if (kv_disk_match_tokens(d, 0, (int[]){ bases[i] }, 1, MAXSEQ, &id) == 0) gone = bases[i];
    kv_disk_close(d);
    xtc_fs_dir_t *dd = NULL;
    const char *e = NULL;
    char p[1100];
    if (xtc_fs_dir_open(dir, &dd) == XTC_OK) {
        while (xtc_fs_dir_next(dd, &e) == XTC_OK && e)
            if (strcmp(e, ".") != 0 && strcmp(e, "..") != 0) {
                snprintf(p, sizeof(p), "%s/%s", dir, e);
                remove(p);
            }
        xtc_fs_dir_close(dd);
    }
    (void)xtc_fs_rmdir(dir);
    return gone;
}

static void test_index_order(void) {
    const int v0 = tie_victim(0);
    int same = v0 > 0;
    for (int k = 1; k < 8; k++) same &= tie_victim(k) == v0;
    TEST_ASSERT(v0 > 0, "a tie evicts one of the four");
    TEST_ASSERT(same, "the same one in each of 8 fresh directories: the index is in name order");
}

/* test_lookup_behind_writes's store and app, and the driver's result. */
static KvStore g_ls;
static xtc_app_t *g_lapp;
static atomic_int g_ldone;
static atomic_int g_unwritten_max;   /* the most another thread read (ThreadSanitizer) */
static uint64_t g_lbudget;   /* run_store_app's --kv-disk-mb; 0: 1 MiB */
static size_t g_lcap;        /* run_store_app's server mailbox cap; 0: libxtc's default */
static int g_lno_writer;      /* run_store_app starts the server without its writer */
static double g_lookup_ms;

static void slow_write(const char *name, void *ud) {   /* a slow disk: 300 ms a write */
    (void)name; (void)ud;
    (void)xtc_proc_sleep(300LL * 1000000LL);
}

/* The driver proc: four puts queue behind a slow disk; a lookup asked
 * meanwhile is answered from the index at once, not after the writes. */
static void lookup_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(3, 64);
    RunState s = state(g_k, g_v);
    int toks[4][64];
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 64; i++) toks[j][i] = 1000 * (j + 1) + i;
        TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, toks[j], 64, KV_DISK_COLD), 0,
                       "a put is handed over");
    }
    int other[64];
    for (int i = 0; i < 64; i++) other[i] = 9000 + i;
    const int64_t t0 = xtc_clock_mono();
    static float lk[L * H * MAXSEQ * HD], lv[L * H * MAXSEQ * HD];
    RunState ls = state(lk, lv);
    (void)kvstore_load(&g_ls, key0, &ls, other, 64, 0, 64);
    g_lookup_ms = (double)(xtc_clock_mono() - t0) / 1e6;
    for (int i = 0; i < 400 && atomic_load(&g_ls.puts) + atomic_load(&g_ls.put_drops) < 4; i++)
        (void)xtc_proc_sleep(10LL * 1000000LL);
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.puts), 4, "the four are written after it");
    TEST_ASSERT_EQ(atomic_load(&g_unwritten_max), 4, "another thread counted the four waiting");
    int busy = 1;
    for (int i = 0; i < 100 && busy; i++) {
        (void)xtc_proc_sleep(10LL * 1000000LL);
        (void)kvstore_unwritten(&g_ls, &busy);
    }
    TEST_ASSERT(!busy && kvstore_unwritten(&g_ls, NULL) == 0, "and none once they are on disk");
    atomic_store(&g_ldone, 1);
}

static void *lookup_stopper(void *arg) {
    (void)arg;
    for (int i = 0; i < 1200 && !atomic_load(&g_ldone); i++) {
        const int n = kvstore_unwritten(&g_ls, NULL);
        if (n > atomic_load(&g_unwritten_max)) atomic_store(&g_unwritten_max, n);
        (void)xtc_thrd_sleep_ns(10000000LL);
    }
    xtc_app_drain_report_t rep = XTC_APP_DRAIN_REPORT_INIT;
    (void)xtc_app_shutdown(g_lapp, 5LL * 1000000000LL, 2LL * 1000000000LL, &rep);
    return NULL;
}

/* Runs the store's server and writer as the app's children 0 and 1 (as
 * the server and the CLI do) beside a driver proc, under a 300 ms a write
 * disk, until the driver sets g_ldone and the app drains. */
static int g_lkeep;   /* run_store_app keeps the directory's files (an over-budget start) */
static void run_store_app(xtc_proc_fn driver) {
    if (!g_lkeep) clear_dir();
    atomic_store(&g_ldone, 0);
    KvDiskModel m = model(13);
    kvstore_init(&g_ls, g_dir, g_lbudget ? g_lbudget : 1 << 20, &m, 1);
    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    ao.no_tuning_check = 1;
    TEST_ASSERT(xtc_app_create(&ao, &g_lapp) == XTC_OK, "app");
    kvstore_prepare(&g_ls, xtc_app_registry(g_lapp));
    /* At the fsync, with the temp file whole on disk (as a real write
     * spends its time), so a scan meanwhile sees it (row 3-71 F2). */
    TEST_ASSERT(xtc_inject_attach("davros.kv_disk.synced", slow_write, NULL) == XTC_OK,
                "attach the slow disk");
    xtc_child_spec_t kids[3];
    (void)kvstore_child_specs(&g_ls, NULL, kids);
    kids[0].mailbox_cap = g_lcap;
    const xtc_child_spec_t init = XTC_CHILD_SPEC_INIT;
    kids[2] = init;
    kids[2].name = "driver";
    kids[2].fn = driver;
    kids[2].policy = XTC_RESTART_TEMPORARY;
    /* g_lno_writer: the server alone, as a harness that forgets the writer. */
    if (g_lno_writer) kids[1] = kids[2];
    const int n_kids = g_lno_writer ? 2 : 3;
    TEST_ASSERT(xtc_app_start(g_lapp, kids, n_kids) == XTC_OK, "start");
    pthread_t st;
    pthread_create(&st, NULL, lookup_stopper, NULL);
    (void)xtc_app_run(g_lapp);
    pthread_join(st, NULL);
    (void)xtc_inject_detach("davros.kv_disk.synced");
    TEST_ASSERT(atomic_load(&g_ldone), "the driver finished");
    xtc_app_destroy(g_lapp);
    kvstore_fini(&g_ls);
    clear_dir();
}

/* A lookup does not wait behind queued writes (row 3-68): the store's
 * server keeps the index and a writer proc does the writes. */
static void test_lookup_behind_writes(void) {
    run_store_app(lookup_driver);
    TEST_ASSERT(g_lookup_ms < 150.0, "a lookup behind 1.2 s of queued writes answers at once");
    if (g_lookup_ms >= 150.0) printf("  lookup took %.0f ms\n", g_lookup_ms);
}

/* The writer is the app's child (row 3-68): killed in a write, it finishes
 * that write (masked), the one queued behind it counts as a drop, the
 * supervisor restarts it, and the next put reaches the new one. */
static void kill_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(4, 64);
    RunState s = state(g_k, g_v);
    int toks[3][64];
    for (int j = 0; j < 3; j++)
        for (int i = 0; i < 64; i++) toks[j][i] = 2000 * (j + 1) + i;
    for (int j = 0; j < 2; j++)
        (void)kvstore_put_state(&g_ls, key0, &s, toks[j], 64, KV_DISK_COLD);
    (void)xtc_proc_sleep(100LL * 1000000LL);   /* the first write is under way */
    xtc_pid_t w = XTC_PID_NONE, w2 = XTC_PID_NONE;
    TEST_ASSERT(xtc_reg_get(g_ls.reg, KVSTORE_WRITER, &w) == XTC_OK, "the writer is named");
    TEST_ASSERT(xtc_exit_pid(w, 9) == XTC_OK, "kill the writer in its write");
    for (int i = 0; i < 400 && atomic_load(&g_ls.puts) + atomic_load(&g_ls.put_drops) < 2; i++)
        (void)xtc_proc_sleep(10LL * 1000000LL);
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.puts), 1, "the write in progress finishes");
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.put_drops), 1, "the one queued behind it is a drop");
    TEST_ASSERT(xtc_reg_whereis_wait(g_ls.reg, KVSTORE_WRITER, w, 2000000000LL, &w2) == XTC_OK,
                "the supervisor restarts the writer");
    (void)kvstore_put_state(&g_ls, key0, &s, toks[2], 64, KV_DISK_COLD);
    for (int i = 0; i < 400 && atomic_load(&g_ls.puts) < 2; i++)
        (void)xtc_proc_sleep(10LL * 1000000LL);
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.puts), 2, "a later put is written by the new writer");
    int restarts = -1;
    (void)xtc_sup_child_restarts(xtc_app_supervisor(g_lapp), 1, &restarts);
    TEST_ASSERT_EQ(restarts, 1, "the restart is the supervisor's");
    atomic_store(&g_ldone, 1);
}

static void test_writer_killed(void) { run_store_app(kill_driver); }

/* A lookup of the store's server app: the longest prefix of tokens on
 * disk (m) and held (held), as the engine's fetch sees them. */
static void fetch_prefix(const int *toks, int n, int *m, int *held) {
    const KvKey key0 = { 0, 0, 0, 0 };
    KvFetch f = { key0, toks, n, 0, n, NULL, 0, -1, NULL, NULL };
    kvstore_fetch(&g_ls, &f);
    *m = f.m;
    *held = f.held;
    free(f.kv);
}

static void wait_puts(long long n) {
    for (int i = 0; i < 200 && atomic_load(&g_ls.puts) + atomic_load(&g_ls.put_drops) < n; i++)
        (void)xtc_proc_sleep(10LL * 1000000LL);
}

/* An extension's write leaves the checkpoint it extends readable until it
 * lands (review w8-batch2-5 F2): a lookup meanwhile loads the old prefix,
 * and once the extension is written the old file is gone. */
static void extend_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(5, 128);
    RunState s = state(g_k, g_v);
    int a[128];
    for (int i = 0; i < 128; i++) a[i] = 7000 + i;
    TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, a, 64, KV_DISK_COLD), 0, "put A");
    wait_puts(1);
    TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, a, 128, KV_DISK_COLD), 0, "put A extended");
    (void)xtc_proc_sleep(50LL * 1000000LL);   /* inside the extension's 300 ms write */
    int m = -1, held = -1;
    fetch_prefix(a, 64, &m, &held);
    TEST_ASSERT_EQ(m, 64, "while the extension is written, a lookup still loads A");
    TEST_ASSERT_EQ(files(), 1, "and A's file is still there");
    wait_puts(2);
    fetch_prefix(a, 128, &m, &held);
    TEST_ASSERT_EQ(m, 128, "once written, the extension loads whole");
    TEST_ASSERT_EQ(files(), 1, "and it replaced A");
    atomic_store(&g_ldone, 1);
}

/* A 'D' that does not come from the writer names no write the server
 * frees (review w8-batch2-5 F6, the reviewer's P3, and libxtc report 39):
 * the write stays pending until the writer's own word, and is counted
 * once. Both 'D's name the write the server has just numbered first.
 * NB: StrayDone is kvstore.c's KvDoneMsg layout, built by hand; the server
 * tells it from the writer's by the envelope's sender. ClaimedDone is the
 * earlier layout, whose payload named its sender, here the writer's pid:
 * a server that trusted that field took it and freed the record under the
 * writer, while this one refuses it by its size. */
typedef struct { char kind; uint64_t seq; int ok; void *p; } StrayDone;
typedef struct { char kind; uint64_t seq; int ok; xtc_pid_t from; void *p; } ClaimedDone;

static void stray_done_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(6, 64);
    RunState s = state(g_k, g_v);
    int a[64];
    for (int i = 0; i < 64; i++) a[i] = 8000 + i;
    TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, a, 64, KV_DISK_COLD), 0, "put");
    (void)xtc_proc_sleep(50LL * 1000000LL);
    xtc_pid_t srv = XTC_PID_NONE, wr = XTC_PID_NONE;
    TEST_ASSERT(xtc_reg_get(g_ls.reg, "kvstore", &srv) == XTC_OK, "the server is named");
    TEST_ASSERT(xtc_reg_get(g_ls.reg, KVSTORE_WRITER, &wr) == XTC_OK, "the writer is named");
    const StrayDone mine = { 'D', 1, 1, NULL };            /* the right number, not the writer */
    const ClaimedDone claimed = { 'D', 1, 1, wr, NULL };   /* the same, naming the writer */
    TEST_ASSERT(xtc_svr_cast(srv, &mine, sizeof(mine)) == XTC_OK, "cast a 'D' from elsewhere");
    TEST_ASSERT(xtc_svr_cast(srv, &claimed, sizeof(claimed)) == XTC_OK,
                "cast a 'D' that claims the writer's pid");
    (void)xtc_proc_sleep(30LL * 1000000LL);
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.puts), 0, "a 'D' not from the writer is ignored");
    wait_puts(1);
    (void)xtc_proc_sleep(50LL * 1000000LL);
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.puts), 1, "the real write is counted once");
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.put_drops), 0, "and nothing is dropped");
    atomic_store(&g_ldone, 1);
}

/* A write still pending counts as held (review w8-batch2-5 F5, the
 * reviewer's P4): the same prompt put again meanwhile is not written
 * twice, and that second put is no drop. */
static void pending_held_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(7, 64);
    RunState s = state(g_k, g_v);
    int a[64];
    for (int i = 0; i < 64; i++) a[i] = 9500 + i;
    TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, a, 64, KV_DISK_COLD), 0, "put A");
    TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, a, 64, KV_DISK_COLD), 0, "put A again");
    wait_puts(1);
    (void)xtc_proc_sleep(700LL * 1000000LL);   /* room for a second 300 ms write */
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.puts), 1, "a prompt pending is not written twice");
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.put_drops), 0, "and the second put is no drop");
    atomic_store(&g_ldone, 1);
}

/* A lookup's held counts a pending write too (row 3-72, review
 * w8-batch2-5 F4, the reviewer's P1): a fetch of a prompt whose write
 * waits for the disk loads nothing, but says it is held, so the engine's
 * kvstore_worth skips copying the same checkpoint again. */
static void pending_lookup_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(7, 64);
    RunState s = state(g_k, g_v);
    int a[64];
    for (int i = 0; i < 64; i++) a[i] = 9700 + i;
    TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, a, 64, KV_DISK_COLD), 0, "put A");
    KvFetch f = { key0, a, 64, 0, 64, NULL, 0, -1, NULL, NULL };
    kvstore_fetch(&g_ls, &f);
    TEST_ASSERT(f.kv == NULL && f.m == 0, "A loads nothing while its write is pending");
    TEST_ASSERT_EQ(f.held, 64, "but reads as held");
    TEST_ASSERT(!kvstore_worth(&g_ls, 64, f.held, KV_DISK_COLD), "so it is not worth a put");
    wait_puts(1);
    atomic_store(&g_ldone, 1);
}

/* Puts queued behind the writer make room for each other (row 3-71,
 * review w8-batch2-5 F3, after the reviewer's P5): two 64-position files
 * written, then three more handed over at once under the 300 ms write,
 * into a budget of three. Each prepare counts the writes still pending,
 * so it evicts a written file for them: the directory never holds more
 * than the budget, the three are written, and the two old ones are gone.
 * Counting only the files on disk, every prepare saw room for itself and
 * the directory reached five. */
static void pending_room_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(8, 64);
    RunState s = state(g_k, g_v);
    int a[5][64];
    for (int j = 0; j < 5; j++)
        for (int i = 0; i < 64; i++) a[j][i] = 11000 + 100 * j + i;
    for (int j = 0; j < 2; j++) {
        TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, a[j], 64, KV_DISK_COLD), 0, "a put");
        wait_puts(j + 1);
    }
    for (int j = 2; j < 5; j++)
        TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, a[j], 64, KV_DISK_COLD), 0, "a put");
    long long peak = 0;
    for (int i = 0; i < 300 && atomic_load(&g_ls.puts) + atomic_load(&g_ls.put_drops) < 5; i++) {
        const long long b = dir_bytes();
        if (b > peak) peak = b;
        (void)xtc_proc_sleep(10LL * 1000000LL);
    }
    printf("  budget %llu, peak %lld bytes\n", (unsigned long long)g_ls.budget, peak);
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.puts), 5, "every put is written");
    TEST_ASSERT(peak <= (long long)g_ls.budget, "the directory never exceeds the budget");
    static float lk[L * H * MAXSEQ * HD], lv[L * H * MAXSEQ * HD];
    RunState ls = state(lk, lv);
    TEST_ASSERT_EQ(kvstore_load(&g_ls, key0, &ls, a[4], 64, 0, 64), 64, "the newest loads");
    TEST_ASSERT_EQ(kvstore_load(&g_ls, key0, &ls, a[0], 64, 0, 64), 0,
                   "the oldest made room for the writes in flight");
    atomic_store(&g_ldone, 1);
}

/* Every prepared write is counted once (row 3-71 review F2, the
 * reviewer's P1 and P2): put A, then B 100 ms later, while A's temp file
 * sits whole on disk; a rescan for B sees A's temp file, which counts as
 * A's pending write, not again. g_pre files are written first, and the
 * budget holds g_pre + 2: nothing is dropped and nothing evicted. */
static int g_pre;
static void temp_once_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(5, 64);
    RunState s = state(g_k, g_v);
    static int a[3][64];
    for (int j = 0; j < 3; j++)
        for (int i = 0; i < 64; i++) a[j][i] = 13000 + 100 * j + i;
    for (int j = 0; j < g_pre; j++) {
        (void)kvstore_put_state(&g_ls, key0, &s, a[j], 64, KV_DISK_COLD);
        wait_puts(j + 1);
    }
    (void)kvstore_put_state(&g_ls, key0, &s, a[g_pre], 64, KV_DISK_COLD);
    (void)xtc_proc_sleep(100LL * 1000000LL);
    (void)kvstore_put_state(&g_ls, key0, &s, a[g_pre + 1], 64, KV_DISK_COLD);
    wait_puts(g_pre + 2);
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.put_drops), 0, "a pending write's temp file: no drop");
    TEST_ASSERT_EQ(files(), g_pre + 2, "and nothing evicted: every file fits");
    atomic_store(&g_ldone, 1);
}

/* A pending extension and the checkpoint it extends count once (row 3-71
 * review F1, the reviewer's P3): X and E (64 positions) written, then E+
 * (128, extends E) and F (64) queued at once, into a budget of X + E +
 * E+ with a little to spare. X, E+ and F fit once E goes, so X is kept;
 * and E, which E+ replaces, is no victim for F: it loads while E+ is
 * pending. */
static void extension_once_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(3, 128);
    RunState s = state(g_k, g_v);
    static int x[64], e[128], f[64];
    for (int i = 0; i < 64; i++) { x[i] = 15000 + i; f[i] = 16000 + i; }
    for (int i = 0; i < 128; i++) e[i] = 17000 + i;
    (void)kvstore_put_state(&g_ls, key0, &s, x, 64, KV_DISK_COLD);
    wait_puts(1);
    (void)kvstore_put_state(&g_ls, key0, &s, e, 64, KV_DISK_COLD);
    wait_puts(2);
    (void)kvstore_put_state(&g_ls, key0, &s, e, 128, KV_DISK_COLD);
    (void)kvstore_put_state(&g_ls, key0, &s, f, 64, KV_DISK_COLD);
    (void)xtc_proc_sleep(400LL * 1000000LL);   /* E+ written, F pending */
    int m = -1, held = -1;
    fetch_prefix(x, 64, &m, &held);
    TEST_ASSERT_EQ(m, 64, "X is kept while F is pending: X, E+ and F fit");
    wait_puts(4);
    fetch_prefix(x, 64, &m, &held);
    TEST_ASSERT_EQ(m, 64, "and after");
    fetch_prefix(e, 128, &m, &held);
    TEST_ASSERT_EQ(m, 128, "E+ is written");
    fetch_prefix(f, 64, &m, &held);
    TEST_ASSERT_EQ(m, 64, "and F");
    TEST_ASSERT_EQ(files(), 3, "E is gone, replaced by E+");
    atomic_store(&g_ldone, 1);
}

/* E stays loadable while its extension E+ is pending, though a later put
 * needs room (row 3-71 review F1): E (64) written, then E+ (128) and F
 * (64) queued at once into a budget of E + E+ + F. A lookup during E+'s
 * write loads E: F's prepare did not evict it, as it goes when E+ lands. */
static void extension_kept_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(3, 128);
    RunState s = state(g_k, g_v);
    static int e[128], f[64];
    for (int i = 0; i < 64; i++) f[i] = 16500 + i;
    for (int i = 0; i < 128; i++) e[i] = 17500 + i;
    (void)kvstore_put_state(&g_ls, key0, &s, e, 64, KV_DISK_COLD);
    wait_puts(1);
    (void)kvstore_put_state(&g_ls, key0, &s, e, 128, KV_DISK_COLD);
    (void)kvstore_put_state(&g_ls, key0, &s, f, 64, KV_DISK_COLD);
    (void)xtc_proc_sleep(100LL * 1000000LL);   /* E+ pending */
    int m = -1, held = -1;
    fetch_prefix(e, 128, &m, &held);
    TEST_ASSERT_EQ(m, 64, "E loads while its extension is pending");
    wait_puts(3);
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.put_drops), 0, "nothing is dropped");
    atomic_store(&g_ldone, 1);
}

/* A put that cannot fit beside the writes pending evicts nothing (row
 * 3-71 review F3, the reviewer's P5): X on disk, then A and B (64) and
 * L (128) queued at once into a budget of three 64-position files. L
 * cannot fit beside A and B whatever is evicted: it is dropped, and X
 * stays. */
static void no_evict_for_drop_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(4, 128);
    RunState s = state(g_k, g_v);
    static int x[64], a[64], b[64], l[128];
    for (int i = 0; i < 64; i++) { x[i] = 21000 + i; a[i] = 22000 + i; b[i] = 23000 + i; }
    for (int i = 0; i < 128; i++) l[i] = 24000 + i;
    (void)kvstore_put_state(&g_ls, key0, &s, x, 64, KV_DISK_COLD);
    wait_puts(1);
    (void)kvstore_put_state(&g_ls, key0, &s, a, 64, KV_DISK_COLD);
    (void)kvstore_put_state(&g_ls, key0, &s, b, 64, KV_DISK_COLD);
    (void)kvstore_put_state(&g_ls, key0, &s, l, 128, KV_DISK_COLD);
    wait_puts(4);
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.drops[KV_DROP_WRITE]), 1, "L is dropped");
    int m = -1, held = -1;
    fetch_prefix(x, 64, &m, &held);
    TEST_ASSERT_EQ(m, 64, "and X was not evicted for it");
    atomic_store(&g_ldone, 1);
}

/* A slow store: 500 ms a lookup, while the driver fills the mailbox. */
static void slow_load(const char *name, void *ud) {
    (void)name; (void)ud;
    (void)xtc_proc_sleep(500LL * 1000000LL);
}

/* A lookup's thread: asks the server for a prompt it holds nothing of,
 * then sets g_lookup_done. */
static atomic_int g_lookup_done;
static void *full_lookup(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    int other[64];
    for (int i = 0; i < 64; i++) other[i] = 9900 + i;
    KvFetch f = { key0, other, 64, 0, 64, NULL, 0, -1, NULL, NULL };
    kvstore_fetch(&g_ls, &f);
    free(f.kv);
    atomic_store(&g_lookup_done, 1);
    return NULL;
}

/* The writer's word comes back to a full server mailbox (row 3-73, review
 * w8-batch2-5 F7): with an 8-message cap, a put's write finishes while the
 * server sits in a 500 ms lookup and the driver's no-op casts fill its
 * mailbox. The writer waits for room instead of exiting: the write
 * counts as written, nothing is dropped, and the writer was never
 * restarted. */
static void full_mailbox_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(9, 64);
    RunState s = state(g_k, g_v);
    int a[64];
    for (int i = 0; i < 64; i++) a[i] = 9800 + i;
    xtc_pid_t srv = XTC_PID_NONE;
    TEST_ASSERT(xtc_reg_get(g_ls.reg, "kvstore", &srv) == XTC_OK, "the server is named");
    TEST_ASSERT(xtc_inject_attach("davros.kvstore.load", slow_load, NULL) == XTC_OK,
                "attach the slow lookup");
    TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, a, 64, KV_DISK_COLD), 0, "a put");
    (void)xtc_proc_sleep(50LL * 1000000LL);   /* the server handed it to the writer */
    atomic_store(&g_lookup_done, 0);
    pthread_t th;
    pthread_create(&th, NULL, full_lookup, NULL);
    (void)xtc_proc_sleep(50LL * 1000000LL);   /* the server is in the lookup */
    int full = 0;
    for (int i = 0; i < 64 && !full; i++) full = xtc_svr_cast(srv, "N", 1) == XTC_E_AGAIN;
    TEST_ASSERT(full, "the server's mailbox is full");
    /* NB: never pthread_join on a proc: the server sleeps on this loop. */
    for (int i = 0; i < 400 && !atomic_load(&g_lookup_done); i++)
        (void)xtc_proc_sleep(10LL * 1000000LL);
    pthread_join(th, NULL);
    (void)xtc_inject_detach("davros.kvstore.load");
    wait_puts(1);
    (void)xtc_proc_sleep(100LL * 1000000LL);
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.puts), 1, "the write is counted written");
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.put_drops), 0, "and nothing is dropped");
    int restarts = -1;
    (void)xtc_sup_child_restarts(xtc_app_supervisor(g_lapp), 1, &restarts);
    TEST_ASSERT_EQ(restarts, 0, "the writer was not restarted");
    atomic_store(&g_ldone, 1);
}

/* A put refused by a full server mailbox counts as busy, not as a gone
 * server (row 3-74 review w8-batch2-9 F4, the reviewer's P7): the server
 * sits in a 500 ms lookup while the driver fills its 8-message mailbox,
 * then one put. */
static void busy_put_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(9, 64);
    RunState s = state(g_k, g_v);
    int a[64];
    for (int i = 0; i < 64; i++) a[i] = 25000 + i;
    xtc_pid_t srv = XTC_PID_NONE;
    TEST_ASSERT(xtc_reg_get(g_ls.reg, "kvstore", &srv) == XTC_OK, "the server is named");
    TEST_ASSERT(xtc_inject_attach("davros.kvstore.load", slow_load, NULL) == XTC_OK,
                "attach the slow lookup");
    atomic_store(&g_lookup_done, 0);
    pthread_t th;
    pthread_create(&th, NULL, full_lookup, NULL);
    (void)xtc_proc_sleep(50LL * 1000000LL);   /* the server is in the lookup */
    int full = 0;
    for (int i = 0; i < 64 && !full; i++) full = xtc_svr_cast(srv, "N", 1) == XTC_E_AGAIN;
    TEST_ASSERT(full, "the server's mailbox is full");
    (void)kvstore_put_state(&g_ls, key0, &s, a, 64, KV_DISK_COLD);
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.drops[KV_DROP_BUSY]), 1, "the put counts as busy");
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.drops[KV_DROP_SERVER]), 0, "not as a gone server");
    /* The busy count has a slot of its own (row 3-97): with drops[4] it
     * landed on no_writer_warned, which a server with its writer leaves 0. */
    TEST_ASSERT_EQ(g_ls.no_writer_warned, 0, "the field after the counters is untouched");
    /* NB: never pthread_join on a proc: the server sleeps on this loop. */
    for (int i = 0; i < 400 && !atomic_load(&g_lookup_done); i++)
        (void)xtc_proc_sleep(10LL * 1000000LL);
    pthread_join(th, NULL);
    (void)xtc_inject_detach("davros.kvstore.load");
    atomic_store(&g_ldone, 1);
}

/* The drain with the server's mailbox full at the engine's DOWN (row
 * 3-99): after one put is written (the server now monitors the writer),
 * the server (8-message cap) monitors a stand-in "engine" from the app's
 * drain and sits in a lookup the driver holds open; the engine exits, a
 * second put and no-op casts fill the mailbox behind its DOWN, and the
 * writer is killed, whose DOWN passes the cap. So once the server takes
 * the engine's DOWN its mailbox is still full. It must handle the put
 * (dropped: its writer is gone) and everything behind it before it stops.
 *
 * Each step waits for its event, never for a fixed time (row 1-108). The
 * lookup comes from a new thread, and a busy host can take seconds to run
 * one; a server that meets the engine's DOWN outside the lookup has an
 * empty mailbox and stops at once, as it should, and the put after it
 * then fails. */
static atomic_int g_eng_go;
static void stand_in_engine(void *arg) {
    (void)arg;
    while (!atomic_load(&g_eng_go)) (void)xtc_proc_sleep(5LL * 1000000LL);
}

/* A held store: the server stays in the lookup until the driver clears
 * g_hold. */
static atomic_int g_hold, g_in_lookup;
static void held_load(const char *name, void *ud) {
    (void)name; (void)ud;
    atomic_store(&g_in_lookup, 1);
    while (atomic_load(&g_hold)) (void)xtc_proc_sleep(5LL * 1000000LL);
}

/* Messages waiting in the server's mailbox, queued or saved. */
static size_t server_depth(xtc_pid_t srv) {
    xtc_mailbox_stats_t mb = XTC_MAILBOX_STATS_INIT;
    (void)xtc_proc_mailbox_stats(srv, &mb);
    return mb.depth + mb.saved;
}

static void full_drain_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(9, 64);
    RunState s = state(g_k, g_v);
    int a[64];
    for (int i = 0; i < 64; i++) a[i] = 26000 + i;
    int b[64];
    for (int i = 0; i < 64; i++) b[i] = 27000 + i;
    xtc_pid_t srv = XTC_PID_NONE, eng = XTC_PID_NONE, wr = XTC_PID_NONE;
    uint64_t sref = 0;
    TEST_ASSERT(xtc_reg_get(g_ls.reg, "kvstore", &srv) == XTC_OK, "the server is named");
    TEST_ASSERT(xtc_reg_get(g_ls.reg, KVSTORE_WRITER, &wr) == XTC_OK, "the writer is named");
    TEST_ASSERT(xtc_monitor(srv, &sref) == XTC_OK, "monitor the server");
    TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, b, 64, KV_DISK_COLD), 0, "a first put");
    wait_puts(1);
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.puts), 1, "written: the server monitors the writer");
    atomic_store(&g_eng_go, 0);
    TEST_ASSERT(xtc_proc_spawn(xtc_app_loop(g_lapp), stand_in_engine, NULL, NULL, &eng) == XTC_OK,
                "the stand-in engine");
    TEST_ASSERT(xtc_reg_put(g_ls.reg, "engine", eng, NULL, 0) == XTC_OK, "named engine");
    TEST_ASSERT(xtc_send(srv, XTC_APP_SHUTDOWN_MSG, sizeof XTC_APP_SHUTDOWN_MSG) == XTC_OK,
                "the drain reaches the server");
    /* One deadline for the steps up to the release, short of lookup_stopper's
     * 12 s: a step that never comes fails here, and the release still runs. */
    const int64_t give_up = xtc_clock_mono() + 8LL * 1000000000LL;
    /* g_ls.engine_ref is the server's own field: it runs on this loop's
     * thread, so the driver reads it between the server's callbacks. */
    while (!g_ls.engine_ref && xtc_clock_mono() < give_up) (void)xtc_proc_sleep(5LL * 1000000LL);
    TEST_ASSERT(g_ls.engine_ref != 0, "it monitors the engine");
    TEST_ASSERT(xtc_inject_attach("davros.kvstore.load", held_load, NULL) == XTC_OK,
                "attach the held lookup");
    atomic_store(&g_lookup_done, 0);
    atomic_store(&g_in_lookup, 0);
    atomic_store(&g_hold, 1);
    pthread_t th;
    pthread_create(&th, NULL, full_lookup, NULL);
    while (!atomic_load(&g_in_lookup) && xtc_clock_mono() < give_up)
        (void)xtc_proc_sleep(5LL * 1000000LL);
    TEST_ASSERT(atomic_load(&g_in_lookup), "the server is in the lookup");
    size_t depth = server_depth(srv);
    atomic_store(&g_eng_go, 1);
    while (server_depth(srv) == depth && xtc_clock_mono() < give_up)
        (void)xtc_proc_sleep(5LL * 1000000LL);
    TEST_ASSERT(server_depth(srv) > depth, "the engine's DOWN is queued");
    TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, a, 64, KV_DISK_COLD), 0, "a put");
    int full = 0;
    for (int i = 0; i < 64 && !full; i++) full = xtc_svr_cast(srv, "N", 1) == XTC_E_AGAIN;
    TEST_ASSERT(full, "the server's mailbox is full behind the DOWN");
    depth = server_depth(srv);
    TEST_ASSERT(xtc_exit_pid(wr, 9) == XTC_OK, "kill the writer: its DOWN passes the cap");
    while (server_depth(srv) == depth && xtc_clock_mono() < give_up)
        (void)xtc_proc_sleep(5LL * 1000000LL);
    TEST_ASSERT(server_depth(srv) > depth, "the writer's DOWN is queued past the cap");
    atomic_store(&g_hold, 0);
    for (int i = 0; i < 400 && !atomic_load(&g_lookup_done); i++)
        (void)xtc_proc_sleep(10LL * 1000000LL);
    pthread_join(th, NULL);
    (void)xtc_inject_detach("davros.kvstore.load");
    int down = 0;
    for (int i = 0; i < 300 && !down; i++) {
        void *m = NULL;
        size_t sz = 0;
        if (xtc_recv(&m, &sz, 10LL * 1000000LL) != XTC_OK) continue;
        xtc_down_info_t di = XTC_DOWN_INFO_INIT;
        down = xtc_down_info(m, sz, &di) == XTC_OK && di.ref == sref;
        xtc_free(m);
    }
    TEST_ASSERT(down, "the server stops once drained");
    TEST_ASSERT_EQ((int)(atomic_load(&g_ls.puts) + atomic_load(&g_ls.put_drops)), 2,
                   "after handling the put queued at the DOWN");
    /* Handled, not lost: a put the server never read is counted too, by the
     * cast's destructor, as KV_DROP_SERVER. */
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.drops[KV_DROP_SERVER]), 0,
                   "the server handled that put itself");
    TEST_ASSERT_EQ((long long)atomic_load(&g_ls.inflight), 0LL, "and releasing its bytes");
    atomic_store(&g_ldone, 1);
}

/* A server started without its writer (row 3-74): a put into a full
 * budget is dropped, counted by its cause, and evicts nothing for a
 * write that never happens. The two files put first (written by
 * kv_disk_put on this proc, as a second store sharing the directory
 * would) stay. */
static void no_writer_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(6, 64);
    RunState s = state(g_k, g_v);
    int a[3][64];
    for (int j = 0; j < 3; j++)
        for (int i = 0; i < 64; i++) a[j][i] = 12000 + 100 * j + i;
    KvDisk *d = NULL;
    TEST_ASSERT(kv_disk_open(&d, g_dir, g_ls.budget, &g_ls.model) == 0, "open");
    for (int j = 0; d && j < 2; j++) {
        KvDiskCkpt c = { 0 };
        c.n_tokens = 64;
        c.tokens = a[j];
        c.reason = KV_DISK_COLD;
        c.kv = (float *)malloc(64 * kv_disk_bytes_per_pos(&g_ls.model));
        kv_disk_gather(&g_ls.model, &s, 0, 64, c.kv);
        TEST_ASSERT_EQ(kv_disk_put(d, &c, (int64_t)time(NULL)), 0, "a file on disk");
        free(c.kv);
    }
    kv_disk_close(d);
    TEST_ASSERT_EQ(files(), 2, "the budget is full");
    TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, a[2], 64, KV_DISK_COLD), 0, "a put");
    for (int i = 0; i < 200 && atomic_load(&g_ls.put_drops) < 1; i++)
        (void)xtc_proc_sleep(5LL * 1000000LL);
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.put_drops), 1, "with no writer it is dropped");
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.drops[KV_DROP_WRITER]), 1, "counted as no writer");
    TEST_ASSERT_EQ(files(), 2, "and nothing was evicted for it");
    TEST_ASSERT_EQ((long long)atomic_load(&g_ls.inflight), 0LL, "its bytes are released");
    atomic_store(&g_ldone, 1);
}

/* Kills the store's server and waits for the supervisor's next one. */
static void restart_server(void) {
    xtc_pid_t srv = XTC_PID_NONE, srv2 = XTC_PID_NONE;
    TEST_ASSERT(xtc_reg_get(g_ls.reg, "kvstore", &srv) == XTC_OK, "the server is named");
    TEST_ASSERT(xtc_exit_pid(srv, 9) == XTC_OK, "kill the server");
    TEST_ASSERT(xtc_reg_whereis_wait(g_ls.reg, "kvstore", srv, 2000000000LL, &srv2) == XTC_OK,
                "the supervisor restarts the server");
}

/* A server restart between a put's begin and its end (row 3-78): the put
 * stays its caller's, so its end releases it once and the in-flight
 * count ends at 0, not below. */
static void restart_open_put_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(8, 64);
    RunState s = state(g_k, g_v);
    int a[64];
    for (int i = 0; i < 64; i++) a[i] = 9700 + i;
    KvDiskCkpt *c = NULL;
    TEST_ASSERT_EQ(kvstore_put_begin(&g_ls, key0, a, 64, KV_DISK_EVICT, &c), 0, "begin a put");
    TEST_ASSERT(c != NULL, "the store takes it");
    restart_server();
    kvstore_put_gather(&g_ls, c, &s, 0, 64);
    TEST_ASSERT_EQ(kvstore_put_end(&g_ls, c, key0), 0, "end it at the new server");
    wait_puts(1);
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.puts), 1, "the new server writes it");
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.inflight), 0, "and the put is released once");
    atomic_store(&g_ldone, 1);
}

/* A server killed with a write pending (row 3-78): the writer finishes
 * it, its 'D' finds the server gone and the writer frees the write
 * without a release; the next server gives the dead one's bytes back
 * once. A later put is written by the same writer, and every byte is
 * back at the end. */
static void restart_pending_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(9, 64);
    RunState s = state(g_k, g_v);
    int a[64], b[64];
    for (int i = 0; i < 64; i++) { a[i] = 9800 + i; b[i] = 9900 + i; }
    TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, a, 64, KV_DISK_COLD), 0, "put A");
    (void)xtc_proc_sleep(100LL * 1000000LL);   /* the writer is in A's 300 ms write */
    TEST_ASSERT_EQ(g_ls.n_pending, 1, "A is pending");
    restart_server();
    (void)xtc_proc_sleep(400LL * 1000000LL);   /* A's write ends and finds the server gone */
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.inflight), 0,
                   "the dead server's write is given back once");
    TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, b, 64, KV_DISK_COLD), 0, "put B");
    wait_puts(1);
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.puts), 1, "B is written by the same writer");
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.inflight), 0, "and nothing is in flight at the end");
    atomic_store(&g_ldone, 1);
}

/* A write that lands after its server died (row 3-81): with room for two
 * files, X and Y are on disk and Z, which evicts one of them, is in its
 * slow write when the server is killed. The next server scans X or Y and
 * Z's temp file (counted as another store's); Z then lands, its 'D' finds
 * its server gone, and the writer asks the new server to settle, which
 * evicts the old file: the directory ends within the budget and the new
 * server's index lists what is on disk. */
static void late_landing_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(12, 64);
    RunState s = state(g_k, g_v);
    int x[64], y[64], z[64];
    for (int i = 0; i < 64; i++) { x[i] = 9100 + i; y[i] = 9200 + i; z[i] = 9300 + i; }
    TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, x, 64, KV_DISK_COLD), 0, "put X");
    wait_puts(1);
    TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, y, 64, KV_DISK_COLD), 0, "put Y");
    wait_puts(2);
    TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, z, 64, KV_DISK_COLD), 0, "put Z");
    (void)xtc_proc_sleep(100LL * 1000000LL);   /* the writer is in Z's 300 ms write */
    TEST_ASSERT_EQ(g_ls.n_pending, 1, "Z is pending");
    restart_server();
    /* Z lands, its 'D' finds the server gone, and the settle follows.  All three together hold
     * only after it: dir_bytes() counts Z's temp file, and the index lists Z only then. */
    for (int i = 0; i < 1000 && (files() != 2 || dir_bytes() > (long long)g_ls.budget ||
                                 atomic_load(&g_ls.entries) != 2); i++)
        (void)xtc_proc_sleep(10LL * 1000000LL);
    TEST_ASSERT_EQ(files(), 2, "the late write's settle leaves two files");
    TEST_ASSERT(dir_bytes() <= (long long)g_ls.budget, "within the budget");
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.entries), 2, "and the new server's index lists both");
    atomic_store(&g_ldone, 1);
}

/* As above, and the writer is killed in that write too: the kill waits
 * for the write and its 'D' (masked), and the writer frees the dead
 * server's write before it unwinds (LeakSanitizer reports it otherwise). */
static void restart_pending_kill_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(11, 64);
    RunState s = state(g_k, g_v);
    int a[64];
    for (int i = 0; i < 64; i++) a[i] = 9300 + i;
    TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, a, 64, KV_DISK_COLD), 0, "put A");
    (void)xtc_proc_sleep(100LL * 1000000LL);   /* the writer is in A's 300 ms write */
    TEST_ASSERT_EQ(g_ls.n_pending, 1, "A is pending");
    restart_server();
    xtc_pid_t wr = XTC_PID_NONE;
    TEST_ASSERT(xtc_reg_get(g_ls.reg, KVSTORE_WRITER, &wr) == XTC_OK, "the writer is named");
    TEST_ASSERT(xtc_exit_pid(wr, 9) == XTC_OK, "kill the writer in the write");
    (void)xtc_proc_sleep(400LL * 1000000LL);   /* A's write ends, finds the server gone */
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.inflight), 0,
                   "the dead server's write is given back once");
    atomic_store(&g_ldone, 1);
}

/* A shutdown put's ask, deferred behind a pending write, when the server
 * is killed: the asker's call ends with the server, and the next server
 * frees the saved ask (LeakSanitizer reports it otherwise) and still
 * answers asks. */
static atomic_int g_asked;
static void restart_asker(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    RunState s = state(g_k, g_v);
    int c[64];
    for (int i = 0; i < 64; i++) c[i] = 9600 + i;
    (void)kvstore_put_state(&g_ls, key0, &s, c, 64, KV_DISK_SHUTDOWN);   /* parks in its ask */
    atomic_store(&g_asked, 1);
}

static void restart_ask_driver(void *arg) {
    (void)arg;
    const KvKey key0 = { 0, 0, 0, 0 };
    fill(10, 64);
    RunState s = state(g_k, g_v);
    int a[64], b[64];
    for (int i = 0; i < 64; i++) { a[i] = 9400 + i; b[i] = 9500 + i; }
    atomic_store(&g_asked, 0);
    TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, a, 64, KV_DISK_COLD), 0, "put A");
    (void)xtc_proc_sleep(50LL * 1000000LL);   /* the writer is in A's 300 ms write */
    (void)xtc_proc_spawn(xtc_app_loop(g_lapp), restart_asker, NULL, NULL, NULL);
    (void)xtc_proc_sleep(50LL * 1000000LL);
    TEST_ASSERT(g_ls.asks != NULL && !atomic_load(&g_asked), "the ask waits behind A");
    restart_server();
    for (int i = 0; i < 100 && !atomic_load(&g_asked); i++) (void)xtc_proc_sleep(10LL * 1000000LL);
    TEST_ASSERT(atomic_load(&g_asked), "the asker's call ends with the server");
    (void)xtc_proc_sleep(400LL * 1000000LL);   /* A's write ends and finds the server gone */
    TEST_ASSERT_EQ(kvstore_put_state(&g_ls, key0, &s, b, 64, KV_DISK_SHUTDOWN), 0,
                   "the next server answers a shutdown put's ask");
    wait_puts(1);
    TEST_ASSERT(g_ls.asks == NULL, "and keeps no ask");
    atomic_store(&g_ldone, 1);
}

/* A server started on a directory over its budget (row 3-81): its init
 * evicts to the budget on the scan it opened with, before any put: four
 * checkpoints left by a store with room for eight, a server with room for
 * two and a half, two left once it is up. */
static void over_budget_start_driver(void *arg) {
    (void)arg;
    /* The server's init may run after this proc's first step: wait for it
     * to publish its index (a few ms). */
    for (int i = 0; i < 200 && atomic_load(&g_ls.entries) == 0; i++)
        (void)xtc_proc_sleep(10LL * 1000000LL);
    TEST_ASSERT_EQ(files(), 2, "the server's start evicted down to its budget");
    TEST_ASSERT_EQ((int)atomic_load(&g_ls.entries), 2, "and its index lists the two");
    TEST_ASSERT(dir_bytes() <= (long long)g_ls.budget, "within the budget");
    atomic_store(&g_ldone, 1);
}

static void test_over_budget_start(void) {
    KvDiskModel m = model(13);   /* run_store_app's */
    const size_t one = 64 * kv_disk_bytes_per_pos(&m) + 512;
    KvDisk *d = NULL;
    clear_dir();
    TEST_ASSERT(kv_disk_open(&d, g_dir, 8 * one, &m) == 0, "a store with room for 8");
    fill(7, 64);
    for (int i = 0; i < 4; i++) (void)put(d, &m, 1000 * (i + 1), 64, 100 + i);
    kv_disk_close(d);
    TEST_ASSERT_EQ(files(), 4, "four checkpoints");
    g_lbudget = 5 * one / 2;
    g_lkeep = 1;
    run_store_app(over_budget_start_driver);
    g_lkeep = 0;
    g_lbudget = 0;
}

static void test_writer_protocol(void) {
    run_store_app(extend_driver);
    run_store_app(stray_done_driver);
    run_store_app(pending_held_driver);
    run_store_app(pending_lookup_driver);
    g_lcap = 8;
    run_store_app(full_mailbox_driver);
    run_store_app(busy_put_driver);
    run_store_app(full_drain_driver);
    g_lcap = 0;
    /* Three 64-position files: kv_disk.c's payload offset is at most 512
     * bytes for 64 positions. */
    KvDiskModel m = model(13);
    g_lbudget = 3 * (64 * kv_disk_bytes_per_pos(&m) + 512);
    run_store_app(pending_room_driver);
    /* Row 3-71's review (F1-F3): a 64-position file is at most f64 bytes,
     * a 128-position one at most f128. */
    const uint64_t f64 = 64 * kv_disk_bytes_per_pos(&m) + 512;
    const uint64_t f128 = 128 * kv_disk_bytes_per_pos(&m) + 512;
    g_pre = 0; g_lbudget = 2 * f64; run_store_app(temp_once_driver);
    g_pre = 1; g_lbudget = 3 * f64; run_store_app(temp_once_driver);
    g_lbudget = 2 * f64 + f128; run_store_app(extension_once_driver);
    g_lbudget = f64 + f128; run_store_app(extension_kept_driver);
    g_lbudget = 3 * f64; run_store_app(no_evict_for_drop_driver);
    g_lbudget = 2 * (64 * kv_disk_bytes_per_pos(&m) + 512);
    g_lno_writer = 1;
    run_store_app(no_writer_driver);
    g_lno_writer = 0;
    g_lbudget = 0;
    run_store_app(restart_open_put_driver);
    run_store_app(restart_pending_driver);
    g_lbudget = 2 * (64 * kv_disk_bytes_per_pos(&m) + 512);
    run_store_app(late_landing_driver);
    g_lbudget = 0;
    run_store_app(restart_pending_kill_driver);
    run_store_app(restart_ask_driver);
}

/* test_put_pieces's store and app, and the driver's result. */
static KvStore g_ps;
static xtc_app_t *g_papp;
static atomic_int g_pdone;

/* Waits on this proc until the store's puts are written. */
static void wait_written(long long n) {
    for (int i = 0; i < 2000 && atomic_load(&g_ps.puts) + atomic_load(&g_ps.put_drops) < n; i++)
        (void)xtc_proc_sleep(2LL * 1000000LL);
}

/* The driver proc: a put in pieces (two, out of order) loads back as the
 * cache it was copied from; a cancelled one is neither written nor
 * dropped; a later put takes a written put's buffer instead of a new one,
 * and a buffer larger than inflight_cap is not kept. */
static void pieces_driver(void *arg) {
    (void)arg;
    KvStore *k = &g_ps;
    const KvKey key0 = { 0, 0, 0, 0 };
    int toks[MAXSEQ];
    for (int i = 0; i < 128; i++) toks[i] = 7000 + i;
    fill(5, 128);
    RunState s = state(g_k, g_v);
    KvDiskCkpt *p = NULL;
    TEST_ASSERT(kvstore_put_begin(k, key0, toks, 128, KV_DISK_COLD, &p) == 0 && p,
                "a put begins");
    kvstore_put_gather(k, p, &s, 64, 128);
    kvstore_put_gather(k, p, &s, 0, 64);
    TEST_ASSERT_EQ(kvstore_put_end(k, p, key0), 0, "and is handed over once whole");
    wait_written(1);
    TEST_ASSERT_EQ((int)atomic_load(&k->puts), 1, "written");
    static float lk[L * H * MAXSEQ * HD], lv[L * H * MAXSEQ * HD];
    RunState ls = state(lk, lv);
    TEST_ASSERT_EQ(kvstore_load(k, key0, &ls, toks, 128, 0, 128), 128, "it loads back whole");
    int same = 1;
    for (int p2 = 0; p2 < 128; p2++)
        for (int l = 0; l < L; l++) for (int h = 0; h < H; h++) for (int d = 0; d < HD; d++) {
            size_t i = KV_CACHE_IDX(l, h, p2, d, H, MAXSEQ, HD);
            same &= lk[i] == val(5, l, h, p2, d) && lv[i] == -val(5, l, h, p2, d);
        }
    TEST_ASSERT(same, "with the rows of both pieces");
    TEST_ASSERT(atomic_load(&k->inflight) == 0 && k->stage_bytes > 0,
                "its bytes released and its buffer kept");

    for (int i = 0; i < 128; i++) toks[i] = 8000 + i;
    (void)kvstore_put_begin(k, key0, toks, 100, KV_DISK_COLD, &p);
    TEST_ASSERT(p != NULL && atomic_load(&k->stage_hits) == 1, "the next put takes it");
    TEST_ASSERT_EQ((int)k->stage_bytes, 0, "and none is kept while it holds it");
    kvstore_put_abort(k, p);
    TEST_ASSERT_EQ((long long)k->stage_bytes, (long long)(128 * kv_disk_bytes_per_pos(&k->model)),
                   "it comes back at its own size, not the shorter put's");
    TEST_ASSERT(atomic_load(&k->inflight) == 0 && atomic_load(&k->put_drops) == 0 &&
                k->stage_bytes > 0, "a cancel gives back its bytes and its buffer, uncounted");

    k->inflight_cap = 64 * kv_disk_bytes_per_pos(&k->model);
    for (int i = 0; i < KVSTORE_STAGE_MAX; i++) {   /* start with none kept */
        free(k->stage[i]);
        k->stage[i] = NULL;
    }
    k->stage_bytes = 0;
    for (int i = 0; i < 128; i++) toks[i] = 9000 + i;
    (void)kvstore_put_begin(k, key0, toks, 128, KV_DISK_COLD, &p);
    TEST_ASSERT(p != NULL, "one put over the cap is taken when none waits");
    kvstore_put_gather(k, p, &s, 0, 128);
    (void)kvstore_put_end(k, p, key0);
    wait_written(2);
    TEST_ASSERT_EQ((int)k->stage_bytes, 0, "but a buffer over the cap is not kept");

    /* Row 3-77: a kept buffer is freed once the disk has been idle
     * stage_idle_ns (2 s here, set before the app started). */
    for (int i = 0; i < 32; i++) toks[i] = 9700 + i;
    (void)kvstore_put_begin(k, key0, toks, 32, KV_DISK_COLD, &p);
    TEST_ASSERT(p != NULL, "a put under the cap");
    kvstore_put_gather(k, p, &s, 0, 32);
    (void)kvstore_put_end(k, p, key0);
    wait_written(3);
    TEST_ASSERT(k->stage_bytes > 0, "its buffer is kept once written");
    (void)xtc_proc_sleep(2 * k->stage_idle_ns + 1000000000LL);
    TEST_ASSERT_EQ((long long)k->stage_bytes, 0LL, "and freed after the disk was idle");
    atomic_store(&g_pdone, 1);
}

static void *pieces_stopper(void *arg) {
    (void)arg;
    for (int i = 0; i < 1200 && !atomic_load(&g_pdone); i++) (void)xtc_thrd_sleep_ns(10000000LL);
    xtc_app_drain_report_t rep = XTC_APP_DRAIN_REPORT_INIT;
    (void)xtc_app_shutdown(g_papp, 5LL * 1000000000LL, 2LL * 1000000000LL, &rep);
    return NULL;
}

/* kvstore_put_begin/gather/end/abort and the kept put buffers (row
 * 3-62), through a running kvstore server. */
static void test_put_pieces(void) {
    clear_dir();
    KvDiskModel m = model(11);
    kvstore_init(&g_ps, g_dir, 1 << 20, &m, 1);
    g_ps.stage_idle_ns = 2000000000LL;
    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    ao.no_tuning_check = 1;
    TEST_ASSERT(xtc_app_create(&ao, &g_papp) == XTC_OK, "app");
    kvstore_prepare(&g_ps, xtc_app_registry(g_papp));
    xtc_child_spec_t kids[3];
    (void)kvstore_child_specs(&g_ps, NULL, kids);
    const xtc_child_spec_t init = XTC_CHILD_SPEC_INIT;
    kids[2] = init;
    kids[2].name = "driver";
    kids[2].fn = pieces_driver;
    kids[2].policy = XTC_RESTART_TEMPORARY;
    TEST_ASSERT(xtc_app_start(g_papp, kids, 3) == XTC_OK, "start");
    pthread_t st;
    pthread_create(&st, NULL, pieces_stopper, NULL);
    (void)xtc_app_run(g_papp);
    pthread_join(st, NULL);
    TEST_ASSERT(atomic_load(&g_pdone), "the driver finished");
    xtc_app_destroy(g_papp);
    kvstore_fini(&g_ps);
    clear_dir();
}

/* Runs kvstore_fini(k) with stderr sent to a temporary file and returns how
 * often `needle` stands in what the log printed there (-1: no temporary
 * file), with the last line that holds it in line. */
static int fini_stderr_count(KvStore *k, const char *needle, char *line, size_t cap) {
    static char buf[4096];
    FILE *t = tmpfile();
    if (!t) return -1;
    davros_log_flush();   /* what earlier tests logged goes to the real stderr */
    fflush(stderr);
#if TN_WIN32
    const int saved = _dup(2);
    _dup2(_fileno(t), 2);
#else
    const int saved = dup(2);
    dup2(fileno(t), 2);
#endif
    kvstore_fini(k);
    davros_log_flush();
#if TN_WIN32
    _dup2(saved, 2);
    _close(saved);
#else
    dup2(saved, 2);
    close(saved);
#endif
    rewind(t);
    const size_t n = fread(buf, 1, sizeof(buf) - 1, t);
    fclose(t);
    buf[n] = '\0';
    int hits = 0;
    for (const char *q = buf; (q = strstr(q, needle)) != NULL; q += strlen(needle)) {
        snprintf(line, cap, "%s", q);
        hits++;
    }
    return hits;
}

/* A stop that cut the store's server short (row 2-65): the index it left
 * open still lists the writes it had prepared, and kvstore_fini() names
 * the ones whose file is not on disk in one WARN line. A write that landed
 * with no finish is not one of them, and a store with no index left (its
 * server ended by itself) prints nothing. */
static void test_stop_unwritten(void) {
    clear_dir();
    KvDiskModel m = model(7);
    KvStore k;
    kvstore_init(&k, g_dir, 1 << 20, &m, 1);
    TEST_ASSERT(kv_disk_open(&k.disk, g_dir, 1 << 20, &m) == 0, "the index a cut server leaves");
    fill(11, 64);
    RunState s = state(g_k, g_v);
    int ta[64], tb[64];
    for (int i = 0; i < 64; i++) { ta[i] = 100 + i; tb[i] = 300 + i; }
    float *kv = (float *)malloc(64 * kv_disk_bytes_per_pos(&m));
    kv_disk_gather(&m, &s, 0, 64, kv);
    KvDiskCkpt a = { ta, 64, kv, KV_DISK_COLD, 0, 0 }, b = { tb, 64, kv, KV_DISK_COLD, 0, 0 };
    KvDiskWrite wa, wb;
    TEST_ASSERT(kv_disk_put_prepare(k.disk, &a, 1, &wa) == 0 &&
                kv_disk_put_prepare(k.disk, &b, 1, &wb) == 0, "two writes prepared");
    TEST_ASSERT_EQ(kv_disk_unwritten(k.disk), 2, "neither file is on disk");
    TEST_ASSERT_EQ(kv_disk_write(&wa, &a, 1), 0, "the first lands, with no finish");
    TEST_ASSERT_EQ(kv_disk_unwritten(k.disk), 1, "a write that landed is not counted");
    char line[256] = "";
    TEST_ASSERT_EQ(fini_stderr_count(&k, "not written before the stop", line, sizeof(line)), 1,
                   "one WARN line for the store that was cut");
    TEST_ASSERT(strncmp(line, "not written before the stop: 1 (in ", 35) == 0,
                "it names the one write that is not on disk");
    kvstore_init(&k, g_dir, 1 << 20, &m, 1);
    TEST_ASSERT_EQ(fini_stderr_count(&k, "not written before the stop", line, sizeof(line)), 0,
                   "a store with no index left prints nothing");
    free(kv);
    clear_dir();
}

int main(void) {
    snprintf(g_dir, sizeof(g_dir), "%s", tn_test_tmp("kvdisk-XXXXXX"));
    if (!mkdtemp(g_dir)) { printf("mkdtemp failed\n"); return 1; }
    davros_rt_init();
    test_roundtrip_and_reopen();
    test_budget();
    test_corrupt();
    test_kv_types();
    test_header_hash();
    test_hostile();
    test_not_files();
    test_temp_files();
    test_two_stores();
    test_write_in_the_same_tick();
    test_concurrent_writers();
    test_keys();
    test_inflight_cap();
    test_read_cap();
    test_dir_synced();
    test_each_and_generation();
    test_index_order();
    test_settle_over_budget();
    test_over_budget_start();
    test_lookup_behind_writes();
    test_writer_killed();
    test_writer_protocol();
    test_put_pieces();
    test_stop_unwritten();
    (void)xtc_fs_rmdir(g_dir);
    TEST_SUMMARY();
}
