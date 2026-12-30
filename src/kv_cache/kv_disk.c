/*
 * kv_cache/kv_disk.c — see kv_cache/kv_disk.h.
 */
#include "kv_cache/kv_disk.h"
#include "core/log.h"
#include "core/platform.h"
#include "runtime/file_io.h"

#include <xtc.h>
#include <xtc_aio.h>
#include <xtc_fs.h>
#include <xtc_inject.h>
#include <xtc_sim.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Planted bugs for the store's deterministic-simulation test
 * (tests/dst/kvstore.c, `make check-dst-bugs`): a build with
 * -DDAVROS_DST_INJECT_BUG=n turns on bug n, which the sweep must catch.
 * In every other build each test below is the constant 0. */
#if defined(DAVROS_DST_INJECT_BUG)
#  define DAVROS_DST_BUG(n) ((DAVROS_DST_INJECT_BUG) == (n))
#else
#  define DAVROS_DST_BUG(n) 0
#endif
#define DST_BUG_OVER_BUDGET     20   /* a put ignores the budget, at prepare and finish (S5) */
#define DST_BUG_NO_HEADER_HASH  23   /* header_ok skips the format 5 header hash (S6) */
#define DST_BUG_NO_CHUNK_CHECK  19   /* kv_disk_load skips the chunk hashes (S3) */

#if TN_WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#define KV_DISK_MAGIC   "DVKVCKP1"
#define KV_DISK_SUFFIX  ".dvkv"
#define KV_DISK_IO      ((size_t)1 << 26)   /* bytes per xtc_aio op */
#define KV_DISK_ALIGN   64
#define KV_DISK_MAX_DIM 4096                /* cap on each shape field of a header */
#define KV_DISK_TMP     ".tmp-"
#define KV_DISK_TMP_AGE_S 3600              /* a temp file this old has no live writer */
#define KV_DISK_MTIME_TICK_NS 16000000LL    /* the coarsest sub-second mtime clock (Windows) */

/* The fixed-size header at offset 0. hit_score and hit_s are rewritten in
 * place on a hit; neither hash covers them. Formats 3 and 4 end at
 * header_hash (KV_DISK_OLD_HEADER bytes, no hash of their own). */
typedef struct {
    char     magic[8];
    uint32_t abi;
    uint32_t header_bytes;
    uint64_t model_key;
    uint64_t kv_key;         /* KvDiskCkpt.kv_key */
    int32_t  n_layers, n_kv_heads, head_dim, n_tokens;
    int32_t  reason, kv_type;   /* kv_type: KvDiskKvType, 0 in format 3 */
    int64_t  created_s;
    uint64_t payload_off;
    uint64_t meta_hash;      /* tokens and chunk table */
    double   hit_score;      /* decayed hit count as of hit_s */
    int64_t  hit_s;
    uint64_t header_hash;    /* format 5: the bytes before hit_score */
} KvDiskHeader;

#define KV_DISK_OLD_HEADER offsetof(KvDiskHeader, header_hash)

/* tests/test_kv_disk.c pokes the tokens at offset 104. */
typedef char kv_disk_header_is_104_bytes[sizeof(KvDiskHeader) == 104 ? 1 : -1];

typedef struct {
    char     name[32];       /* file name in the directory */
    uint64_t model_key;
    uint64_t kv_key;
    uint64_t bytes;          /* file size */
    int      n_tokens;
    int     *tokens;         /* this model's entries only, else NULL */
    uint64_t payload_off;
    uint64_t *chunks;        /* this model's entries only */
    double   hit_score;
    int64_t  hit_s, created_s;
} KvDiskEntry;

/* A write prepared and not yet finished (kv_disk_put_prepare to
 * kv_disk_put_finish). */
typedef struct {
    const KvDiskCkpt *c;     /* borrowed: the caller keeps it until the finish */
    char     tmp[32];        /* its temp file's name (KvDiskWrite.tmp) */
    char     name[32];       /* its file's name once written (KvDiskWrite.name) */
    uint64_t bytes;          /* its file's size */
} KvDiskPend;

struct KvDisk {
    char        dir[1024];
    uint64_t    budget;
    KvDiskModel m;
    KvDiskEntry *e;
    int         n, cap;
    uint64_t    tmp_bytes;   /* other temp files of the last scan: other stores' writes, orphans */
    KvDiskPend  *pend;       /* the writes prepared and not finished */
    int         n_pend, cap_pend;
    int64_t     dir_mtime;   /* when the index was scanned; -1: never */
    KvDiskStats st;
    unsigned long long gen;  /* bumped whenever the index changes (kv_disk_generation) */
};

/* ── hashing ─────────────────────────────────────────────────────────── */

/* FNV-1a over 64-bit words (bytes for the tail), then a splitmix64 finish
 * in kv_disk_fin: fast enough for the payload, and not a security hash
 * (the directory is the user's). */
static uint64_t hash_bytes(uint64_t h, const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, b + i, 8);
        h = (h ^ w) * 0x100000001b3ULL;
    }
    for (; i < n; i++) h = (h ^ b[i]) * 0x100000001b3ULL;
    return h;
}

static uint64_t hash_fin(uint64_t h) {
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27; h *= 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

#define HASH_SEED 0xcbf29ce484222325ULL

#define KV_DISK_ID_SAMPLES 64
#define KV_DISK_ID_PAGE    4096

uint64_t kv_disk_file_id(const void *data, size_t size, size_t head_bytes) {
    const char *b = (const char *)data;
    uint64_t sz = size;
    uint64_t h = hash_bytes(HASH_SEED, &sz, sizeof(sz));
    if (!b) return hash_fin(h);
    if (head_bytes > size) head_bytes = size;
    h = hash_bytes(h, b, head_bytes);
    /* The weights themselves, sampled: a fine-tune can keep every header
     * byte (names, shapes, offsets) and change only tensor data.
     * shortcut: an edit confined to bytes between the sampled pages keeps
     * the id (a fine-tune or requant changes every tensor, so it does
     * not); upgrade to a full-file hash cached beside the model if partial
     * edits of weights in place ever matter. */
    size_t rest = size - head_bytes;
    for (int i = 0; rest > 0 && i < KV_DISK_ID_SAMPLES; i++) {
        size_t off = head_bytes + rest / KV_DISK_ID_SAMPLES * (size_t)i;
        size_t n = size - off < KV_DISK_ID_PAGE ? size - off : KV_DISK_ID_PAGE;
        h = hash_bytes(h, b + off, n);
    }
    return hash_fin(h);
}

/* Hashes n floats of p (NULL: none) with their count. */
static uint64_t hash_floats(uint64_t h, const float *p, int n) {
    int k = p ? n : 0;
    h = hash_bytes(h, &k, sizeof(k));
    return k > 0 ? hash_bytes(h, p, (size_t)k * sizeof(float)) : h;
}

void kv_disk_model(KvDiskModel *m, const Config *cfg, uint64_t weights_id, uint64_t extra) {
    memset(m, 0, sizeof(*m));
    m->n_layers = cfg->n_layers;
    m->n_kv_heads = cfg->n_kv_heads > 0 ? cfg->n_kv_heads : cfg->n_heads;
    m->head_dim = config_head_dim(cfg);
    m->vocab = cfg->vocab_size;
    uint64_t h = hash_bytes(HASH_SEED, &weights_id, sizeof(weights_id));
    int32_t shape[5] = { cfg->dim, m->n_layers, m->n_kv_heads, m->head_dim, cfg->vocab_size };
    h = hash_bytes(h, shape, sizeof(shape));
    /* What rotates a K row: flags (--rope-layout) or metadata can change
     * any of these for the same file. LongRoPE picks its factor set by the
     * context length, so that choice goes in too. */
    const float rf[9] = { cfg->rope_theta, cfg->rope_freq_scale, cfg->rope_yarn_ext_factor,
                          cfg->rope_yarn_attn_factor, cfg->rope_yarn_beta_fast,
                          cfg->rope_yarn_beta_slow, cfg->rope_yarn_log_mul, cfg->rope_theta_swa,
                          cfg->attn_scale };
    const int32_t ri[5] = { cfg->rope_layout, cfg->rope_orig_ctx_len, cfg->rope_dim,
                            cfg->swa_pattern,
                            cfg->rope_factors_long && cfg->seq_len > cfg->rope_orig_ctx_len };
    h = hash_bytes(h, rf, sizeof(rf));
    h = hash_bytes(h, ri, sizeof(ri));
    /* A window changes every later layer's K and V past it (a Mistral
     * directory read before the window was applied kept its file id).
     * Hashed only when set: the keys of models without one stay. */
    if (cfg->swa_window > 0) h = hash_bytes(h, &cfg->swa_window, sizeof(cfg->swa_window));
    h = hash_floats(h, cfg->rope_freq_factors, cfg->rope_n_freq_factors);
    h = hash_bytes(h, &extra, sizeof(extra));
    m->key = hash_fin(h);
}

size_t kv_disk_bytes_per_pos(const KvDiskModel *m) {
    const size_t row = (size_t)m->n_kv_heads * (size_t)m->head_dim;   /* one layer's K */
    const size_t row_bytes = m->kv_type == KV_DISK_F16  ? row * 2
                             : m->kv_type == KV_DISK_Q8 ? row / 32 * 34
                                                        : row * sizeof(float);
    return 2u * (size_t)m->n_layers * row_bytes;
}

void kv_disk_model_kv_type(KvDiskModel *m, int kv_type) {
    m->kv_type = kv_type;
    if (kv_type != KV_DISK_F32) m->key = hash_fin(hash_bytes(m->key, &kv_type, sizeof(kv_type)));
}

/* Not the monotonic clock plus an epoch taken once: the monotonic clock
 * stops in a suspend and ignores an NTP step, so such a clock drifts from
 * the wall time the file system stamps mtimes with. Under the virtual clock
 * no file time means anything (the host's file system stamps them, not the
 * seed), and an offset sampled from real time would carry it into the run
 * (xtc_sim.h, xtc_sim_clock_is_active). */
int64_t kv_disk_now_ns(void) {
    return xtc_sim_clock_is_active() ? xtc_clock_mono() : xtc_clock_real();
}

static int n_chunks(int n_tokens) { return (n_tokens + KV_DISK_CHUNK - 1) / KV_DISK_CHUNK; }

static uint64_t meta_hash(const int *tokens, int n, const uint64_t *chunks) {
    uint64_t h = hash_bytes(HASH_SEED, tokens, (size_t)n * sizeof(int32_t));
    h = hash_bytes(h, chunks, (size_t)n_chunks(n) * sizeof(uint64_t));
    return hash_fin(h);
}

/* Format 5's header_hash: every field a scan trusts (all but the hit
 * count, which a hit rewrites in place). The sim's corrupt reads flipped
 * a bit of model_key, and the scan took our own file for another
 * model's (row 3-100). */
static uint64_t header_hash(const KvDiskHeader *h) {
    return hash_fin(hash_bytes(HASH_SEED, h, offsetof(KvDiskHeader, hit_score)));
}

/* ── file I/O (xtc_aio: parks a proc, inline off a loop) ─────────────── */

static int io_read(int fd, void *buf, size_t n, uint64_t off) {
    size_t done = 0;
    while (done < n) {
        size_t want = n - done < KV_DISK_IO ? n - done : KV_DISK_IO;
        char *p = (char *)buf + done;
        size_t r = 0;
        if (xtc_aio_pread(fd, p, want, (int64_t)(off + done), &r) != XTC_OK || r == 0) return -1;
        done += r;
    }
    return 0;
}

static int io_write(int fd, const void *buf, size_t n, uint64_t off) {
    size_t done = 0;
    while (done < n) {
        size_t want = n - done < KV_DISK_IO ? n - done : KV_DISK_IO;
        const char *p = (const char *)buf + done;
        size_t r = 0;
        if (xtc_aio_pwrite(fd, p, want, (int64_t)(off + done), &r) != XTC_OK || r == 0) return -1;
        done += r;
    }
    return 0;
}

/* dir is under 1024 bytes (kv_disk_open) and a name under 32, so the
 * callers' 1100-byte buffers hold every path; a longer one is cut to "". */
static void entry_path(const KvDisk *d, const char *name, char *out, size_t cap) {
    int w = snprintf(out, cap, "%s/%s", d->dir, name);
    if (w < 0 || (size_t)w >= cap) out[0] = '\0';
}

/* Opens path, for reading (and writing when rw), only when it is a regular
 * file of the directory itself: a FIFO would block the open forever, and
 * a symlink would let a hit rewrite another file's header. Returns 0 with
 * *fd, or -1 (skip the name).
 * shortcut: raw open(2)/lstat(2) with O_CLOEXEC: libxtc 2026.11.29 has
 * XTC_FS_NOFOLLOW, XTC_FS_NONBLOCK and xtc_fs_lstat (report 21.12), but
 * its opens are not close-on-exec, so the update check's curl would hold
 * the checkpoint open; move to xtc_aio_open_fd once they are. */
static int open_regular(const char *path, int rw, int *fd) {
    *fd = -1;
#if TN_WIN32
    DWORD a = GetFileAttributesA(path);
    if (a == INVALID_FILE_ATTRIBUTES ||
        (a & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DEVICE)))
        return -1;
    return xtc_fs_open(path, rw ? XTC_FS_READ | XTC_FS_WRITE : XTC_FS_READ, fd) == XTC_OK ? 0 : -1;
#else
    struct stat ls, fs;
    if (lstat(path, &ls) != 0 || !S_ISREG(ls.st_mode)) return -1;
    /* Between the lstat and the open the name can be swapped: O_NOFOLLOW
     * refuses a link, O_NONBLOCK a FIFO, and the fstat that it is still
     * the file the lstat saw. */
    int f = open(path, (rw ? O_RDWR : O_RDONLY) | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (f < 0) return -1;
    if (fstat(f, &fs) != 0 || !S_ISREG(fs.st_mode) || fs.st_ino != ls.st_ino ||
        fs.st_dev != ls.st_dev || fs.st_size != ls.st_size) {
        (void)close(f);
        return -1;
    }
    *fd = f;
    return 0;
#endif
}

/* ── the index ───────────────────────────────────────────────────────── */

static void entry_free(KvDiskEntry *e) {
    free(e->tokens);
    free(e->chunks);
    memset(e, 0, sizeof(*e));
}

static void index_clear(KvDisk *d) {
    for (int i = 0; i < d->n; i++) entry_free(&d->e[i]);
    d->n = 0;
    d->gen++;
}

static int index_push(KvDisk *d, const KvDiskEntry *e) {
    if (d->n == d->cap) {
        int nc = d->cap ? d->cap * 2 : 16;
        KvDiskEntry *ne = (KvDiskEntry *)realloc(d->e, (size_t)nc * sizeof(*ne));
        if (!ne) return -1;
        d->e = ne;
        d->cap = nc;
    }
    d->e[d->n++] = *e;
    d->gen++;
    return 0;
}

static int has_suffix(const char *s, const char *suf) {
    size_t n = strlen(s), k = strlen(suf);
    return n > k && strcmp(s + n - k, suf) == 0;
}

static void drop_file(KvDisk *d, const char *name, const char *why) {
    char path[1100];
    entry_path(d, name, path, sizeof(path));
    if (xtc_fs_unlink(path) == XTC_OK) {
        DLOG_WARN("[kv-disk] removed {}: {}", name, why);
        d->st.corrupt++;
    }
}

/* The bytes of format abi's header: a format 3 or 4 header has no
 * header_hash. */
static uint32_t header_size(uint32_t abi) {
    return abi == KV_DISK_ABI ? (uint32_t)sizeof(KvDiskHeader) : (uint32_t)KV_DISK_OLD_HEADER;
}

/* The payload's offset in a file of n_tokens positions under a header of
 * header_bytes: the end of the header, tokens and chunk table, aligned
 * up. */
static uint64_t payload_offset(uint32_t header_bytes, int n_tokens) {
    uint64_t meta = header_bytes + (uint64_t)n_tokens * sizeof(int32_t) +
                    (uint64_t)n_chunks(n_tokens) * sizeof(uint64_t);
    return (meta + KV_DISK_ALIGN - 1) / KV_DISK_ALIGN * KV_DISK_ALIGN;
}

/* Checks a header against the file size. Returns 1 when the file is a
 * checkpoint at all (any model), 0 when it is not. The directory may be
 * shared, so every field is untrusted: the shape is capped and the size
 * arithmetic checked, so no crafted header can wrap it. A format 5
 * header must match its hash; format 4 holds a typed payload and format
 * 3 an F32 one. */
static int header_ok(const KvDiskHeader *h, uint64_t file_bytes) {
    const int abi_ok = h->abi == KV_DISK_ABI ||
                       h->abi == (h->kv_type == KV_DISK_F32 ? KV_DISK_ABI_F32 : KV_DISK_ABI_TYPED);
    if (memcmp(h->magic, KV_DISK_MAGIC, 8) != 0 || h->kv_type < KV_DISK_F32 ||
        h->kv_type > KV_DISK_Q8 || !abi_ok ||
        h->header_bytes != header_size(h->abi) || h->n_tokens < 1 ||
        h->n_layers < 1 || h->n_layers > KV_DISK_MAX_DIM || h->n_kv_heads < 1 ||
        h->n_kv_heads > KV_DISK_MAX_DIM || h->head_dim < 1 || h->head_dim > KV_DISK_MAX_DIM ||
        (h->kv_type == KV_DISK_Q8 && h->head_dim % 32 != 0) ||
        (h->abi == KV_DISK_ABI && h->header_hash != header_hash(h) &&
         !DAVROS_DST_BUG(DST_BUG_NO_HEADER_HASH)))
        return 0;
    KvDiskModel m = { 0, h->n_layers, h->n_kv_heads, h->head_dim, 0, h->kv_type };
    const uint64_t bpp = kv_disk_bytes_per_pos(&m);   /* at most 2^39 with the caps */
    if (h->payload_off != payload_offset(h->header_bytes, h->n_tokens) ||
        h->payload_off > file_bytes ||
        (uint64_t)h->n_tokens > (file_bytes - h->payload_off) / bpp)
        return 0;
    return h->payload_off + (uint64_t)h->n_tokens * bpp == file_bytes;
}

/* 1 when entry e, written under this store's model key, also has its
 * shape and only token ids of its vocabulary: a file can carry the key
 * and still be forged or written by a build that keyed differently. */
static int entry_fits_model(const KvDisk *d, const KvDiskHeader *h, const int *tokens) {
    if (h->n_layers != d->m.n_layers || h->n_kv_heads != d->m.n_kv_heads ||
        h->head_dim != d->m.head_dim || h->kv_type != d->m.kv_type)
        return 0;
    for (int i = 0; i < h->n_tokens; i++)
        if (tokens[i] < 0 || tokens[i] >= d->m.vocab) return 0;
    return 1;
}

/* Reads one file into e. Returns 1 (indexed), 0 (not ours to index: a
 * temp file or foreign name) or -1 (bad: the caller removes it). */
static int scan_one(KvDisk *d, const char *name, KvDiskEntry *e) {
    if (!has_suffix(name, KV_DISK_SUFFIX) || strlen(name) >= sizeof(e->name)) return 0;
    char path[1100];
    entry_path(d, name, path, sizeof(path));
    int fd = -1;
    if (open_regular(path, 0, &fd) != 0) return 0;   /* gone meanwhile, or not a file */
    int64_t size = 0;
    KvDiskHeader h;
    int rc = -1;
    memset(e, 0, sizeof(*e));
    if (xtc_fs_fsize(fd, &size) == XTC_OK && size >= (int64_t)sizeof(h) &&
        io_read(fd, &h, sizeof(h), 0) == 0 && header_ok(&h, (uint64_t)size)) {
        snprintf(e->name, sizeof(e->name), "%s", name);
        e->model_key = h.model_key;
        e->kv_key = h.kv_key;
        e->bytes = (uint64_t)size;
        e->n_tokens = h.n_tokens;
        e->payload_off = h.payload_off;
        e->hit_score = h.hit_score;
        e->hit_s = h.hit_s;
        e->created_s = h.created_s;
        rc = 1;
        if (h.model_key == d->m.key) {
            /* Ours: keep the tokens and chunk table, verified. */
            int nc = n_chunks(h.n_tokens);
            e->tokens = (int *)malloc((size_t)h.n_tokens * sizeof(int));
            e->chunks = (uint64_t *)malloc((size_t)nc * sizeof(uint64_t));
            uint64_t off = h.header_bytes;
            if (!e->tokens || !e->chunks ||
                io_read(fd, e->tokens, (size_t)h.n_tokens * sizeof(int), off) != 0 ||
                io_read(fd, e->chunks, (size_t)nc * sizeof(uint64_t),
                        off + (uint64_t)h.n_tokens * sizeof(int)) != 0 ||
                meta_hash(e->tokens, e->n_tokens, e->chunks) != h.meta_hash ||
                !entry_fits_model(d, &h, e->tokens)) {
                entry_free(e);
                rc = -1;
            }
        }
    }
    (void)xtc_fs_close(fd);
    return rc;
}

/* A temp file of a write (this store's or another's). A crash between
 * the temp file's creation and its rename leaves it for good, so one
 * older than KV_DISK_TMP_AGE_S is removed; a younger one may be a write
 * in flight and counts toward the budget until then. A pending write's
 * own temp file is neither: its bytes count as the pending write's. */
static void temp_file(KvDisk *d, const char *name, int64_t now_ns) {
    for (int i = 0; i < d->n_pend; i++)
        if (strcmp(d->pend[i].tmp, name) == 0) return;
    char path[1100];
    entry_path(d, name, path, sizeof(path));
    xtc_fs_stat_t st = XTC_FS_STAT_INIT;
    if (!path[0] || xtc_fs_stat(path, &st) != XTC_OK || st.is_dir) return;
    if (now_ns - st.mtime_ns > (int64_t)KV_DISK_TMP_AGE_S * 1000000000LL) {
        if (xtc_fs_unlink(path) == XTC_OK)
            DLOG_WARN("[kv-disk] removed {}: an orphaned temp file", name);
        return;
    }
    d->tmp_bytes += st.bytes > 0 ? (uint64_t)st.bytes : 0;
}

/* The names in dir (those that fit a checkpoint's or a temp file's name;
 * longer ones are neither) into *out, sorted, for the caller to free.
 * The scan reads in this order, not the directory's: ZFS lists one
 * directory's names in an order that differs from one directory to the
 * next, and every choice made over the index (an eviction's victim on a
 * tie, which of two equal matches loads) and the order the files are
 * read in are then a function of the names alone. Returns the count, or
 * -1 when out of memory. */
static int name_cmp(const void *a, const void *b) {
    return strcmp((const char *)a, (const char *)b);
}

static int dir_names(xtc_fs_dir_t *dir, char (**out)[32]) {
    char (*v)[32] = NULL;
    int n = 0, cap = 0;
    const char *name = NULL;
    while (xtc_fs_dir_next(dir, &name) == XTC_OK && name) {
        if (strlen(name) >= sizeof(v[0])) continue;
        if (n == cap) {
            const int nc = cap ? cap * 2 : 64;
            char (*nv)[32] = (char (*)[32])realloc(v, (size_t)nc * sizeof(v[0]));
            if (!nv) { free(v); return -1; }
            v = nv;
            cap = nc;
        }
        snprintf(v[n++], sizeof(v[0]), "%s", name);
    }
    if (n > 1) qsort(v, (size_t)n, sizeof(v[0]), name_cmp);
    *out = v;
    return n;
}

/* Rescans the directory when its mtime moved (a write or removal, by this
 * store or another sharing the directory). Returns 0 or -1. */
static int refresh(KvDisk *d) {
    xtc_fs_stat_t st = XTC_FS_STAT_INIT;
    if (xtc_fs_stat(d->dir, &st) != XTC_OK || !st.is_dir) return -1;
    if (st.mtime_ns == d->dir_mtime) return 0;
    index_clear(d);
    xtc_fs_dir_t *dir = NULL;
    if (xtc_fs_dir_open(d->dir, &dir) != XTC_OK) return -1;
    char (*names)[32] = NULL;
    int n_names = dir_names(dir, &names);
    xtc_fs_dir_close(dir);
    if (n_names < 0) return -1;
    char bad[64][32];
    int n_bad = 0;
    d->tmp_bytes = 0;
    const int64_t now_ns = kv_disk_now_ns();
    for (int i = 0; i < n_names; i++) {
        const char *name = names[i];
        if (strncmp(name, KV_DISK_TMP, strlen(KV_DISK_TMP)) == 0) {
            temp_file(d, name, now_ns);
            continue;
        }
        KvDiskEntry e;
        int r = scan_one(d, name, &e);
        if (r > 0 && index_push(d, &e) != 0) entry_free(&e);
        if (r < 0 && n_bad < 64) snprintf(bad[n_bad++], sizeof(bad[0]), "%s", name);
    }
    free(names);
    for (int i = 0; i < n_bad; i++) drop_file(d, bad[i], "not a valid checkpoint (corrupt or another ABI)");
    /* The removals moved the mtime again: take it now, so they do not
     * cost a second scan. An mtime is not trusted until it is two of its
     * clock's ticks old: another store's write later in the same tick
     * would leave it unchanged, and this store would miss it. A whole-
     * second mtime ticks in seconds, a finer one in at most the 15.6 ms
     * of the Windows clock that NTFS stamps with. */
    if (xtc_fs_stat(d->dir, &st) == XTC_OK) {
        const int64_t s_ns = 1000000000LL;
        const int64_t tick = st.mtime_ns % s_ns == 0 ? s_ns : KV_DISK_MTIME_TICK_NS;
        int racy = kv_disk_now_ns() - st.mtime_ns < 2 * tick;
        d->dir_mtime = racy ? -1 : st.mtime_ns;
    }
    return 0;
}

int kv_disk_open(KvDisk **out, const char *dir, uint64_t budget_bytes, const KvDiskModel *m) {
    *out = NULL;
    if (!dir || !*dir || strlen(dir) >= sizeof(((KvDisk *)0)->dir) || !m) return -1;
    (void)xtc_fs_mkdir(dir);
    KvDisk *d = (KvDisk *)calloc(1, sizeof(*d));
    if (!d) return -1;
    snprintf(d->dir, sizeof(d->dir), "%s", dir);
    d->budget = budget_bytes;
    d->m = *m;
    d->dir_mtime = -1;
    if (refresh(d) != 0) { kv_disk_close(d); return -1; }
    *out = d;
    return 0;
}

void kv_disk_close(KvDisk *d) {
    if (!d) return;
    index_clear(d);
    free(d->e);
    free(d->pend);
    free(d);
}

static double decayed(const KvDiskEntry *e, int64_t now_s) {
    double age = (double)(now_s - e->hit_s);
    if (age <= 0) return e->hit_score;
    return e->hit_score * pow(0.5, age / (double)KV_DISK_HALF_LIFE_S);
}

static uint64_t total_bytes(const KvDisk *d) {
    uint64_t t = d->tmp_bytes;
    for (int i = 0; i < d->n; i++) t += d->e[i].bytes;
    return t;
}

static void remove_at(KvDisk *d, int i) {
    char path[1100];
    entry_path(d, d->e[i].name, path, sizeof(path));
    (void)xtc_fs_unlink(path);   /* another store may have taken it first */
    entry_free(&d->e[i]);
    d->e[i] = d->e[d->n - 1];
    d->n--;
    d->gen++;
}

/* 1 when a write being made replaces entry e when it lands: e is a
 * shorter prefix of c (the put being prepared, NULL: none) or of a pending
 * write's checkpoint. */
static int extends_entry(const KvDisk *d, const KvDiskEntry *e, const KvDiskCkpt *ext);

static int replaced_soon(const KvDisk *d, const KvDiskEntry *e, const KvDiskCkpt *c) {
    if (c && extends_entry(d, e, c)) return 1;
    for (int i = 0; i < d->n_pend; i++)
        if (extends_entry(d, e, d->pend[i].c)) return 1;
    return 0;
}

/* The entry to evict other than the file named keep (NULL: none) and the
 * checkpoints that c or a pending write extends (they go when that write
 * lands, and stay readable until then): the lowest decayed hit score, the
 * oldest on a tie. */
static int eviction_victim(const KvDisk *d, int64_t now_s, const char *keep,
                           const KvDiskCkpt *c) {
    int v = -1;
    double vs = 0;
    for (int i = 0; i < d->n; i++) {
        if (keep && strcmp(d->e[i].name, keep) == 0) continue;
        if (replaced_soon(d, &d->e[i], c)) continue;
        double s = decayed(&d->e[i], now_s);
        if (v < 0 || s < vs || (s == vs && d->e[i].created_s < d->e[v].created_s)) { v = i; vs = s; }
    }
    return v;
}

static int lcp(const int *a, int na, const int *b, int nb) {
    int lim = na < nb ? na : nb, i = 0;
    while (i < lim && a[i] == b[i]) i++;
    return i;
}

/* 1 when c holds every position of e (the same model and key, e's tokens
 * a prefix of c's): writing c makes e redundant. */
static int extends_entry(const KvDisk *d, const KvDiskEntry *e, const KvDiskCkpt *c) {
    return e->model_key == d->m.key && e->kv_key == c->kv_key && e->n_tokens < c->n_tokens &&
           lcp(e->tokens, e->n_tokens, c->tokens, c->n_tokens) == e->n_tokens;
}

/* Makes room for `bytes` more: returns 1 when an existing checkpoint
 * already covers c (nothing to write), 0 when it fits now, -1 when it
 * cannot, having evicted nothing. The directory's bytes, those of the
 * writes prepared before this one and not finished, and c's must fit the
 * budget, where an entry that c or a pending write replaces when it lands
 * counts as free (each such entry once): it stays readable until then
 * (kv_disk_put_finish removes it), so a lookup meanwhile still finds the
 * shorter prefix, and it is never a victim. */
static int make_room(KvDisk *d, const KvDiskCkpt *c, uint64_t bytes, int64_t now_s) {
    uint64_t need = bytes, replaced = 0;
    for (int i = 0; i < d->n; i++) {
        KvDiskEntry *e = &d->e[i];
        if (e->model_key == d->m.key && e->kv_key == c->kv_key && e->n_tokens >= c->n_tokens &&
            lcp(e->tokens, e->n_tokens, c->tokens, c->n_tokens) == c->n_tokens)
            return 1;
        if (replaced_soon(d, e, c)) replaced += e->bytes;
    }
    for (int i = 0; i < d->n_pend; i++) need += d->pend[i].bytes;
    /* Even with every evictable entry gone it would not fit (what is left
     * is other stores' temp files): evict none, as an eviction cannot be
     * undone. */
    if (d->tmp_bytes + need > d->budget) return -1;
    while (total_bytes(d) - replaced + need > d->budget && !DAVROS_DST_BUG(DST_BUG_OVER_BUDGET)) {
        int v = eviction_victim(d, now_s, NULL, c);
        if (v < 0) return -1;
        remove_at(d, v);
        d->st.evictions++;
    }
    return 0;
}

/* The file name: a hash of the model, the request key and the tokens. */
static void ckpt_name(const KvDisk *d, const KvDiskCkpt *c, char *out, size_t cap) {
    uint64_t h = hash_bytes(HASH_SEED, &d->m.key, sizeof(d->m.key));
    h = hash_bytes(h, &c->kv_key, sizeof(c->kv_key));
    h = hash_bytes(h, c->tokens, (size_t)c->n_tokens * sizeof(int32_t));
    snprintf(out, cap, "%016llx" KV_DISK_SUFFIX, (unsigned long long)hash_fin(h));
}

/* Writes c to a temp file of its own in d's directory and renames it to
 * d's name. Touches no index (kv_disk_put_prepare). Returns 0, or -1 with
 * the temp file removed. */
int kv_disk_write(const KvDiskWrite *d, const KvDiskCkpt *c, int64_t now_s) {
    const char *name = d->name;
    const size_t bpp = kv_disk_bytes_per_pos(&d->m);
    const int nc = n_chunks(c->n_tokens);
    uint64_t *chunks = (uint64_t *)malloc((size_t)nc * sizeof(uint64_t));
    if (!chunks) return -1;
    for (int k = 0; k < nc; k++) {
        int p0 = k * KV_DISK_CHUNK, p1 = p0 + KV_DISK_CHUNK < c->n_tokens ? p0 + KV_DISK_CHUNK : c->n_tokens;
        chunks[k] = hash_fin(hash_bytes(HASH_SEED, (const char *)c->kv + (size_t)p0 * bpp,
                                        (size_t)(p1 - p0) * bpp));
    }
    KvDiskHeader h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, KV_DISK_MAGIC, 8);
    h.abi = KV_DISK_ABI;
    h.kv_type = d->m.kv_type;
    h.header_bytes = sizeof(h);
    h.model_key = d->m.key;
    h.kv_key = c->kv_key;
    h.n_layers = d->m.n_layers; h.n_kv_heads = d->m.n_kv_heads; h.head_dim = d->m.head_dim;
    h.n_tokens = c->n_tokens;
    h.reason = c->reason;
    h.created_s = now_s;
    h.hit_s = now_s;
    h.payload_off = payload_offset(sizeof(h), c->n_tokens);
    h.meta_hash = meta_hash(c->tokens, c->n_tokens, chunks);
    h.header_hash = header_hash(&h);

    char tmp[1100], path[1100];
    /* The temp file's name is the one prepare chose (unique to this write,
     * so a scan meanwhile counts it as the pending write it is). */
    snprintf(tmp, sizeof(tmp), "%s/%s", d->dir, d->tmp);
    int pw = snprintf(path, sizeof(path), "%s/%s", d->dir, name);
    if (pw < 0 || (size_t)pw >= sizeof(path)) { free(chunks); return -1; }
    int fd = -1;
    if (xtc_fs_open(tmp, XTC_FS_READ | XTC_FS_WRITE | XTC_FS_CREATE | XTC_FS_EXCL, &fd) != XTC_OK) {
        free(chunks);
        return -1;
    }
    uint64_t off = sizeof(h);
    int ok = io_write(fd, &h, sizeof(h), 0) == 0 &&
             io_write(fd, c->tokens, (size_t)c->n_tokens * sizeof(int32_t), off) == 0 &&
             io_write(fd, chunks, (size_t)nc * sizeof(uint64_t),
                      off + (uint64_t)c->n_tokens * sizeof(int32_t)) == 0 &&
             io_write(fd, c->kv, (size_t)c->n_tokens * bpp, h.payload_off) == 0 &&
             xtc_aio_fdatasync(fd) == 0;
    XTC_INJECTION_POINT("davros.kv_disk.synced");   /* tests: the temp file whole, not renamed */
    ok = xtc_fs_close(fd) == XTC_OK && ok;
    free(chunks);
    if (!ok || xtc_fs_rename(tmp, path) != XTC_OK) { (void)xtc_fs_unlink(tmp); return -1; }
    /* Without the directory sync a checkpoint whose put returned 0 can be
     * gone after a crash (found by the libcmc 2.3.1 evaluation, F2). */
    (void)davros_sync_parent(path);
    return 0;
}

int kv_disk_put_prepare(KvDisk *d, const KvDiskCkpt *c, int64_t now_s, KvDiskWrite *w) {
    if (!d || !c || !c->tokens || c->n_tokens < 1 || !c->kv) return -1;
    if (refresh(d) != 0) return -1;
    if (d->n_pend == d->cap_pend) {   /* before make_room, so a failure evicts nothing */
        const int cap = d->cap_pend ? 2 * d->cap_pend : 8;
        KvDiskPend *p = (KvDiskPend *)realloc(d->pend, (size_t)cap * sizeof(*p));
        if (!p) return -1;
        d->pend = p;
        d->cap_pend = cap;
    }
    uint64_t bytes = payload_offset(sizeof(KvDiskHeader), c->n_tokens) +
                     (uint64_t)c->n_tokens * kv_disk_bytes_per_pos(&d->m);
    int room = make_room(d, c, bytes, now_s);
    if (room != 0) return room > 0 ? 1 : -1;
    memset(w, 0, sizeof(*w));
    snprintf(w->dir, sizeof(w->dir), "%s", d->dir);
    w->m = d->m;
    ckpt_name(d, c, w->name, sizeof(w->name));
    /* A name no other write uses, so a scan meanwhile knows this write's
     * temp file (another store's are counted as temp files). */
    snprintf(w->tmp, sizeof(w->tmp), KV_DISK_TMP "%016llx", (unsigned long long)xtc_rand_u64());
    w->bytes = bytes;
    KvDiskPend *pd = &d->pend[d->n_pend++];   /* make_room's caller grew the array */
    pd->c = c;
    pd->bytes = bytes;
    snprintf(pd->tmp, sizeof(pd->tmp), "%s", w->tmp);
    snprintf(pd->name, sizeof(pd->name), "%s", w->name);
    for (int i = 0; i < d->n; i++)   /* the same key: replaced by the rename */
        if (strcmp(d->e[i].name, w->name) == 0) {
            entry_free(&d->e[i]);
            d->e[i] = d->e[--d->n];
            d->gen++;
            break;
        }
    return 0;
}

/* Evicts until the directory fits the budget: the index's checkpoints
 * only (another store's temp files count but are never removed), never
 * the file named keep (NULL: none) nor one a pending write replaces. */
static void evict_to_budget(KvDisk *d, const char *keep, int64_t now_s) {
    while (total_bytes(d) > d->budget && !DAVROS_DST_BUG(DST_BUG_OVER_BUDGET)) {
        int v = eviction_victim(d, now_s, keep, NULL);
        if (v < 0) break;
        remove_at(d, v);
        d->st.evictions++;
    }
}

void kv_disk_put_finish(KvDisk *d, const KvDiskWrite *w, const KvDiskCkpt *c, int ok,
                        int64_t now_s) {
    if (!d) return;
    for (int i = 0; i < d->n_pend; i++)
        if (strcmp(d->pend[i].tmp, w->tmp) == 0) {
            d->pend[i] = d->pend[--d->n_pend];
            break;
        }
    if (ok) d->st.writes++;
    /* Another store sharing the directory may have written while this one
     * did, each having seen room for its own file only: rescan and evict
     * (never the file just written) until the directory fits again. The
     * rescan reads headers and token lists, small next to the payload
     * just written. A write that landed makes the checkpoints it extends
     * redundant; a failed one leaves them. */
    d->dir_mtime = -1;
    if (refresh(d) != 0) return;
    for (int i = 0; ok && c && i < d->n;) {
        if (strcmp(d->e[i].name, w->name) != 0 && extends_entry(d, &d->e[i], c)) remove_at(d, i);
        else i++;
    }
    evict_to_budget(d, ok ? w->name : NULL, now_s);
}

int kv_disk_unwritten(const KvDisk *d) {
    int n = 0;
    for (int i = 0; d && i < d->n_pend; i++) {
        char path[1100];
        entry_path(d, d->pend[i].name, path, sizeof(path));
        xtc_fs_stat_t st = XTC_FS_STAT_INIT;
        if (!path[0] || xtc_fs_stat(path, &st) != XTC_OK) n++;
    }
    return n;
}

void kv_disk_settle(KvDisk *d, int rescan, int64_t now_s) {
    if (!d) return;
    if (rescan) {
        d->dir_mtime = -1;
        if (refresh(d) != 0) return;
    }
    evict_to_budget(d, NULL, now_s);
}

int kv_disk_put(KvDisk *d, const KvDiskCkpt *c, int64_t now_s) {
    KvDiskWrite w;
    const int prep = kv_disk_put_prepare(d, c, now_s, &w);
    if (prep != 0) return prep > 0 ? 0 : -1;
    XTC_INJECTION_POINT("davros.kv_disk.put");   /* tests: another store writes meanwhile */
    const int ok = kv_disk_write(&w, c, now_s) == 0;
    kv_disk_put_finish(d, &w, c, ok, now_s);
    return ok ? 0 : -1;
}

int kv_disk_match_tokens(KvDisk *d, uint64_t kv_key, const int *tokens, int n, int max, int *id) {
    *id = -1;
    if (!d || !tokens || n < 1 || refresh(d) != 0) return 0;
    int best = 0;
    for (int i = 0; i < d->n; i++) {
        const KvDiskEntry *e = &d->e[i];
        if (e->model_key != d->m.key || e->kv_key != kv_key) continue;
        int m = lcp(e->tokens, e->n_tokens, tokens, n);
        if (m > max) m = max;
        if (m > best) { best = m; *id = i; }
    }
    if (!best) d->st.misses++;
    return best;
}

/* Counts a hit in entry e's header (best effort: another store may have
 * removed the file). Only the hit fields are written: they sit at the
 * same offset in every format, and nothing read is written back. */
static void record_hit(KvDisk *d, KvDiskEntry *e, int fd, int64_t now_s) {
    e->hit_score = decayed(e, now_s) + 1.0;
    e->hit_s = now_s;
    KvDiskHeader h;
    h.hit_score = e->hit_score;
    h.hit_s = e->hit_s;
    const size_t at = offsetof(KvDiskHeader, hit_score);
    (void)io_write(fd, (const char *)&h + at, KV_DISK_OLD_HEADER - at, at);
    d->st.hits++;
}

int kv_disk_load(KvDisk *d, int id, int n, void **kv, int64_t now_s) {
    *kv = NULL;
    if (!d || id < 0 || id >= d->n || n < 1 || n > d->e[id].n_tokens) return -1;
    KvDiskEntry *e = &d->e[id];
    const size_t bpp = kv_disk_bytes_per_pos(&d->m);
    /* Whole chunks, so each one read can be checked against its hash. */
    int upto = (n + KV_DISK_CHUNK - 1) / KV_DISK_CHUNK * KV_DISK_CHUNK;
    if (upto > e->n_tokens) upto = e->n_tokens;
    char path[1100];
    entry_path(d, e->name, path, sizeof(path));
    int fd = -1;
    if (open_regular(path, 1, &fd) != 0) {
        entry_free(e);
        d->e[id] = d->e[--d->n];
        d->gen++;
        return -1;
    }
    void *buf = malloc((size_t)upto * bpp);
    int ok = buf && io_read(fd, buf, (size_t)upto * bpp, e->payload_off) == 0;
    for (int k = 0; ok && k < n_chunks(upto); k++) {
        int p0 = k * KV_DISK_CHUNK, p1 = p0 + KV_DISK_CHUNK < upto ? p0 + KV_DISK_CHUNK : upto;
        ok = hash_fin(hash_bytes(HASH_SEED, (const char *)buf + (size_t)p0 * bpp,
                                 (size_t)(p1 - p0) * bpp)) == e->chunks[k] ||
             DAVROS_DST_BUG(DST_BUG_NO_CHUNK_CHECK);
    }
    if (ok) record_hit(d, e, fd, now_s);
    (void)xtc_fs_close(fd);
    if (!ok) {
        free(buf);
        char name[32];
        snprintf(name, sizeof(name), "%s", e->name);
        entry_free(e);
        d->e[id] = d->e[--d->n];
        d->gen++;
        drop_file(d, name, "its KV does not match its checksum");
        return -1;
    }
    *kv = buf;
    return 0;
}

unsigned long long kv_disk_generation(const KvDisk *d) { return d ? d->gen : 0; }

void kv_disk_each(const KvDisk *d, KvDiskEntryFn fn, void *ud) {
    for (int i = 0; d && i < d->n; i++)
        if (d->e[i].model_key == d->m.key && d->e[i].tokens)
            fn(ud, d->e[i].tokens, d->e[i].n_tokens, d->e[i].kv_key);
}

void kv_disk_stats(const KvDisk *d, KvDiskStats *st) {
    memset(st, 0, sizeof(*st));
    if (!d) return;
    *st = d->st;
    st->entries = 0;
    for (int i = 0; i < d->n; i++) {
        if (d->e[i].model_key == d->m.key) st->entries++;
        if (replaced_soon(d, &d->e[i], NULL)) st->replaced += d->e[i].bytes;
    }
    st->bytes = total_bytes(d);
}

void kv_disk_gather(const KvDiskModel *m, const RunState *s, int from, int to, float *kv) {
    const int nh = m->n_kv_heads, hd = m->head_dim;
    const size_t half = (size_t)m->n_layers * nh * hd;
    for (int p = from; p < to; p++) {
        float *kp = kv + (size_t)(p - from) * 2 * half, *vp = kp + half;
        for (int l = 0; l < m->n_layers; l++)
            for (int h = 0; h < nh; h++) {
                size_t r = kv_row(s, l, h, p, nh) * (size_t)hd, o = ((size_t)l * nh + h) * hd;
                memcpy(kp + o, s->key_cache + r, (size_t)hd * sizeof(float));
                memcpy(vp + o, s->value_cache + r, (size_t)hd * sizeof(float));
            }
    }
}

void kv_disk_scatter(const KvDiskModel *m, RunState *s, int from, int to, const float *kv) {
    const int nh = m->n_kv_heads, hd = m->head_dim;
    const size_t half = (size_t)m->n_layers * nh * hd;
    for (int p = from; p < to; p++) {
        const float *kp = kv + (size_t)(p - from) * 2 * half, *vp = kp + half;
        for (int l = 0; l < m->n_layers; l++)
            for (int h = 0; h < nh; h++) {
                size_t r = kv_row(s, l, h, p, nh) * (size_t)hd, o = ((size_t)l * nh + h) * hd;
                memcpy(s->key_cache + r, kp + o, (size_t)hd * sizeof(float));
                memcpy(s->value_cache + r, vp + o, (size_t)hd * sizeof(float));
            }
    }
}
