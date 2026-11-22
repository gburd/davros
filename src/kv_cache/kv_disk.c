/*
 * kv_cache/kv_disk.c — see kv_cache/kv_disk.h.
 */
#include "kv_cache/kv_disk.h"
#include "core/log.h"

#include <xtc.h>
#include <xtc_aio.h>
#include <xtc_fs.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KV_DISK_MAGIC   "DVKVCKP1"
#define KV_DISK_SUFFIX  ".dvkv"
#define KV_DISK_IO      ((size_t)1 << 26)   /* bytes per xtc_aio op (its length is 32 bits) */
#define KV_DISK_ALIGN   64

/* The fixed-size header at offset 0. hit_score and hit_s are rewritten in
 * place on a hit; meta_hash does not cover them. */
typedef struct {
    char     magic[8];
    uint32_t abi;
    uint32_t header_bytes;
    uint64_t model_key;
    uint64_t kv_key;         /* KvDiskCkpt.kv_key */
    int32_t  n_layers, n_kv_heads, head_dim, n_tokens;
    uint64_t text_len;
    int32_t  reason, text_tokens;   /* text_tokens: leading tokens the text encodes */
    int64_t  created_s;
    uint64_t payload_off;
    uint64_t meta_hash;      /* text, tokens and chunk table */
    double   hit_score;      /* decayed hit count as of hit_s */
    int64_t  hit_s;
} KvDiskHeader;

/* tests/test_kv_disk.c pokes the text at offset 104. */
typedef char kv_disk_header_is_104_bytes[sizeof(KvDiskHeader) == 104 ? 1 : -1];

typedef struct {
    char     name[32];       /* file name in the directory */
    uint64_t model_key;
    uint64_t kv_key;
    uint64_t bytes;          /* file size */
    int      n_tokens;
    int     *tokens;         /* this model's entries only, else NULL */
    char    *text;           /* this model's entries only (NULL: none) */
    size_t   text_len;
    int      text_tokens;
    uint64_t payload_off;
    uint64_t *chunks;        /* this model's entries only */
    double   hit_score;
    int64_t  hit_s, created_s;
} KvDiskEntry;

struct KvDisk {
    char        dir[1024];
    uint64_t    budget;
    KvDiskModel m;
    KvDiskEntry *e;
    int         n, cap;
    int64_t     dir_mtime;   /* when the index was scanned; -1: never */
    KvDiskStats st;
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
    h = hash_floats(h, cfg->rope_freq_factors, cfg->rope_n_freq_factors);
    h = hash_bytes(h, &extra, sizeof(extra));
    m->key = hash_fin(h);
}

size_t kv_disk_bytes_per_pos(const KvDiskModel *m) {
    return 2u * (size_t)m->n_layers * (size_t)m->n_kv_heads * (size_t)m->head_dim * sizeof(float);
}

static int n_chunks(int n_tokens) { return (n_tokens + KV_DISK_CHUNK - 1) / KV_DISK_CHUNK; }

static uint64_t meta_hash(const char *text, size_t text_len, int text_tokens, const int *tokens,
                          int n, const uint64_t *chunks) {
    uint64_t h = hash_bytes(HASH_SEED, text ? text : "", text ? text_len : 0);
    h = hash_bytes(h, &text_tokens, sizeof(text_tokens));
    h = hash_bytes(h, tokens, (size_t)n * sizeof(int32_t));
    h = hash_bytes(h, chunks, (size_t)n_chunks(n) * sizeof(uint64_t));
    return hash_fin(h);
}

/* ── file I/O (xtc_aio: parks a proc, inline off a loop) ─────────────── */

static int io_read(int fd, void *buf, size_t n, uint64_t off) {
    size_t done = 0;
    while (done < n) {
        size_t want = n - done < KV_DISK_IO ? n - done : KV_DISK_IO;
        int r = xtc_aio_pread(fd, (char *)buf + done, (uint32_t)want, (int64_t)(off + done));
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static int io_write(int fd, const void *buf, size_t n, uint64_t off) {
    size_t done = 0;
    while (done < n) {
        size_t want = n - done < KV_DISK_IO ? n - done : KV_DISK_IO;
        int r = xtc_aio_pwrite(fd, (const char *)buf + done, (uint32_t)want, (int64_t)(off + done));
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

/* dir is under 1024 bytes (kv_disk_open) and a name under 32, so the
 * callers' 1100-byte buffers hold every path; a longer one is cut to "". */
static void entry_path(const KvDisk *d, const char *name, char *out, size_t cap) {
    int w = snprintf(out, cap, "%s/%s", d->dir, name);
    if (w < 0 || (size_t)w >= cap) out[0] = '\0';
}

/* ── the index ───────────────────────────────────────────────────────── */

static void entry_free(KvDiskEntry *e) {
    free(e->tokens);
    free(e->text);
    free(e->chunks);
    memset(e, 0, sizeof(*e));
}

static void index_clear(KvDisk *d) {
    for (int i = 0; i < d->n; i++) entry_free(&d->e[i]);
    d->n = 0;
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

/* Checks a header against the file size and the store's model. Returns 1
 * when the file is a checkpoint at all (any model), 0 when it is not. */
static int header_ok(const KvDiskHeader *h, uint64_t file_bytes) {
    if (memcmp(h->magic, KV_DISK_MAGIC, 8) != 0 || h->abi != KV_DISK_ABI ||
        h->header_bytes != sizeof(KvDiskHeader) || h->n_tokens < 1 || h->n_layers < 1 ||
        h->n_kv_heads < 1 || h->head_dim < 1 || h->text_len > ((uint64_t)1 << 30) ||
        h->text_tokens < 0 || h->text_tokens > h->n_tokens || (h->text_len == 0) != (h->text_tokens == 0))
        return 0;
    KvDiskModel m = { 0, h->n_layers, h->n_kv_heads, h->head_dim };
    uint64_t need = h->payload_off + (uint64_t)h->n_tokens * kv_disk_bytes_per_pos(&m);
    return h->payload_off >= sizeof(*h) && need == file_bytes;
}

/* Reads one file into e. Returns 1 (indexed), 0 (not ours to index: a
 * temp file or foreign name) or -1 (bad: the caller removes it). */
static int scan_one(KvDisk *d, const char *name, KvDiskEntry *e) {
    if (!has_suffix(name, KV_DISK_SUFFIX) || strlen(name) >= sizeof(e->name)) return 0;
    char path[1100];
    entry_path(d, name, path, sizeof(path));
    int fd = -1;
    if (xtc_fs_open(path, XTC_FS_READ, &fd) != XTC_OK) return 0;   /* gone meanwhile */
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
        e->text_tokens = h.text_tokens;
        e->payload_off = h.payload_off;
        e->hit_score = h.hit_score;
        e->hit_s = h.hit_s;
        e->created_s = h.created_s;
        rc = 1;
        if (h.model_key == d->m.key) {
            /* Ours: keep the text, tokens and chunk table, verified. */
            int nc = n_chunks(h.n_tokens);
            e->text_len = (size_t)h.text_len;
            e->text = (char *)malloc(e->text_len + 1);
            e->tokens = (int *)malloc((size_t)h.n_tokens * sizeof(int));
            e->chunks = (uint64_t *)malloc((size_t)nc * sizeof(uint64_t));
            uint64_t off = sizeof(h);
            if (!e->text || !e->tokens || !e->chunks ||
                io_read(fd, e->text, e->text_len, off) != 0 ||
                io_read(fd, e->tokens, (size_t)h.n_tokens * sizeof(int), off + e->text_len) != 0 ||
                io_read(fd, e->chunks, (size_t)nc * sizeof(uint64_t),
                        off + e->text_len + (uint64_t)h.n_tokens * sizeof(int)) != 0 ||
                meta_hash(e->text, e->text_len, e->text_tokens, e->tokens, e->n_tokens, e->chunks) != h.meta_hash) {
                entry_free(e);
                rc = -1;
            } else {
                e->text[e->text_len] = '\0';
            }
        }
    }
    (void)xtc_fs_close(fd);
    return rc;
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
    const char *name = NULL;
    char bad[64][32];
    int n_bad = 0;
    while (xtc_fs_dir_next(dir, &name) == XTC_OK && name) {
        KvDiskEntry e;
        int r = scan_one(d, name, &e);
        if (r > 0 && index_push(d, &e) != 0) entry_free(&e);
        if (r < 0 && n_bad < 64) snprintf(bad[n_bad++], sizeof(bad[0]), "%s", name);
    }
    xtc_fs_dir_close(dir);
    for (int i = 0; i < n_bad; i++) drop_file(d, bad[i], "not a valid checkpoint (corrupt or another ABI)");
    /* The removals moved the mtime again: take it now, so they do not
     * cost a second scan. */
    if (xtc_fs_stat(d->dir, &st) == XTC_OK) d->dir_mtime = st.mtime_ns;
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
    free(d);
}

static double decayed(const KvDiskEntry *e, int64_t now_s) {
    double age = (double)(now_s - e->hit_s);
    if (age <= 0) return e->hit_score;
    return e->hit_score * pow(0.5, age / (double)KV_DISK_HALF_LIFE_S);
}

static uint64_t total_bytes(const KvDisk *d) {
    uint64_t t = 0;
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
}

/* The entry to evict: the lowest decayed hit score, the oldest on a tie. */
static int eviction_victim(const KvDisk *d, int64_t now_s) {
    int v = -1;
    double vs = 0;
    for (int i = 0; i < d->n; i++) {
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

/* Makes room for `bytes` more: drops checkpoints of this model that c
 * extends (a c without text takes the text of the longest of them: its
 * tokens begin with the ones that text encodes); returns 1 when an
 * existing one already covers c (nothing to write), 0 when it fits now,
 * -1 when it cannot. */
static int make_room(KvDisk *d, KvDiskCkpt *c, uint64_t bytes, int64_t now_s) {
    for (int i = 0; i < d->n;) {
        KvDiskEntry *e = &d->e[i];
        if (e->model_key != d->m.key || e->kv_key != c->kv_key) { i++; continue; }
        int m = lcp(e->tokens, e->n_tokens, c->tokens, c->n_tokens);
        if (m == c->n_tokens && e->n_tokens >= c->n_tokens) return 1;
        if (m == e->n_tokens) {
            if (e->text_len && (!c->text || !c->text_len || c->text_tokens < e->text_tokens)) {
                free(c->text);
                c->text = e->text;   /* the entry's, about to be freed: moved */
                c->text_len = e->text_len;
                c->text_tokens = e->text_tokens;
                e->text = NULL;
                e->text_len = 0;
            }
            remove_at(d, i);
            continue;
        }
        i++;
    }
    if (bytes > d->budget) return -1;
    while (total_bytes(d) + bytes > d->budget) {
        int v = eviction_victim(d, now_s);
        if (v < 0) return -1;
        remove_at(d, v);
        d->st.evictions++;
    }
    return 0;
}

/* The file name: a hash of the model, the request key and the text (or
 * the tokens). */
static void ckpt_name(const KvDisk *d, const KvDiskCkpt *c, char *out, size_t cap) {
    uint64_t h = hash_bytes(HASH_SEED, &d->m.key, sizeof(d->m.key));
    h = hash_bytes(h, &c->kv_key, sizeof(c->kv_key));
    if (c->text && c->text_len) h = hash_bytes(h, c->text, c->text_len);
    else h = hash_bytes(h, c->tokens, (size_t)c->n_tokens * sizeof(int32_t));
    snprintf(out, cap, "%016llx" KV_DISK_SUFFIX, (unsigned long long)hash_fin(h));
}

/* Writes c to a temp file of its own in the directory and renames it to
 * name. Returns 0, or -1 with the temp file removed. */
static int write_file(KvDisk *d, const KvDiskCkpt *c, const char *name, int64_t now_s) {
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
    h.header_bytes = sizeof(h);
    h.model_key = d->m.key;
    h.kv_key = c->kv_key;
    h.n_layers = d->m.n_layers; h.n_kv_heads = d->m.n_kv_heads; h.head_dim = d->m.head_dim;
    h.n_tokens = c->n_tokens;
    h.text_len = c->text ? c->text_len : 0;
    h.reason = c->reason;
    h.text_tokens = c->text && c->text_len ? c->text_tokens : 0;
    h.created_s = now_s;
    h.hit_s = now_s;
    uint64_t meta = sizeof(h) + h.text_len + (uint64_t)c->n_tokens * sizeof(int32_t) +
                    (uint64_t)nc * sizeof(uint64_t);
    h.payload_off = (meta + KV_DISK_ALIGN - 1) / KV_DISK_ALIGN * KV_DISK_ALIGN;
    h.meta_hash = meta_hash(c->text, h.text_len, h.text_tokens, c->tokens, c->n_tokens, chunks);

    char tmp[1100], path[1100];
    snprintf(tmp, sizeof(tmp), "%s/.tmp-XXXXXX", d->dir);
    entry_path(d, name, path, sizeof(path));
    int fd = -1;
    if (xtc_fs_mkstemp(tmp, &fd) != XTC_OK) { free(chunks); return -1; }
    uint64_t off = sizeof(h);
    int ok = io_write(fd, &h, sizeof(h), 0) == 0 &&
             io_write(fd, c->text ? c->text : "", h.text_len, off) == 0 &&
             io_write(fd, c->tokens, (size_t)c->n_tokens * sizeof(int32_t), off + h.text_len) == 0 &&
             io_write(fd, chunks, (size_t)nc * sizeof(uint64_t),
                      off + h.text_len + (uint64_t)c->n_tokens * sizeof(int32_t)) == 0 &&
             io_write(fd, c->kv, (size_t)c->n_tokens * bpp, h.payload_off) == 0 &&
             xtc_aio_fdatasync(fd) == 0;
    ok = xtc_fs_close(fd) == XTC_OK && ok;
    free(chunks);
    if (!ok || xtc_fs_rename(tmp, path) != XTC_OK) { (void)xtc_fs_unlink(tmp); return -1; }
    return 0;
}

int kv_disk_put(KvDisk *d, KvDiskCkpt *c, int64_t now_s) {
    if (!d || !c || !c->tokens || c->n_tokens < 1 || !c->kv) return -1;
    if (c->text && c->text_len && (c->text_tokens < 1 || c->text_tokens > c->n_tokens)) return -1;
    if (refresh(d) != 0) return -1;
    const int nc = n_chunks(c->n_tokens);
    uint64_t meta = sizeof(KvDiskHeader) + (c->text ? c->text_len : 0) +
                    (uint64_t)c->n_tokens * sizeof(int32_t) + (uint64_t)nc * sizeof(uint64_t);
    uint64_t bytes = (meta + KV_DISK_ALIGN - 1) / KV_DISK_ALIGN * KV_DISK_ALIGN +
                     (uint64_t)c->n_tokens * kv_disk_bytes_per_pos(&d->m);
    int room = make_room(d, c, bytes, now_s);
    if (room != 0) return room > 0 ? 0 : -1;
    char name[32];
    ckpt_name(d, c, name, sizeof(name));
    for (int i = 0; i < d->n; i++)   /* the same key: replaced by the rename */
        if (strcmp(d->e[i].name, name) == 0) { entry_free(&d->e[i]); d->e[i] = d->e[--d->n]; break; }
    if (write_file(d, c, name, now_s) != 0) return -1;
    d->st.writes++;
    /* Index the new file here and take the directory's mtime, so this
     * store's own writes and evictions cost no rescan (another store's
     * still do: they move the mtime again).
     * shortcut: a file another store renames in between these two steps is
     * not seen until the directory changes again; upgrade to a rescan
     * counter in the directory if stores sharing one get busy. */
    KvDiskEntry e;
    if (scan_one(d, name, &e) > 0 && index_push(d, &e) != 0) entry_free(&e);
    xtc_fs_stat_t st = XTC_FS_STAT_INIT;
    d->dir_mtime = xtc_fs_stat(d->dir, &st) == XTC_OK ? st.mtime_ns : -1;
    return 0;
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

int kv_disk_match_text(KvDisk *d, uint64_t kv_key, const char *text, size_t len, int **tokens,
                       size_t *text_len) {
    *tokens = NULL;
    *text_len = 0;
    if (!d || !text || refresh(d) != 0) return 0;
    int best = -1;
    for (int i = 0; i < d->n; i++) {
        const KvDiskEntry *e = &d->e[i];
        if (e->model_key != d->m.key || e->kv_key != kv_key || !e->text_len || e->text_len > len ||
            memcmp(e->text, text, e->text_len) != 0)
            continue;
        if (best < 0 || e->text_len > d->e[best].text_len) best = i;
    }
    if (best < 0) return 0;
    const KvDiskEntry *e = &d->e[best];
    *tokens = (int *)malloc((size_t)e->text_tokens * sizeof(int));
    if (!*tokens) return 0;
    memcpy(*tokens, e->tokens, (size_t)e->text_tokens * sizeof(int));
    *text_len = e->text_len;
    return e->text_tokens;
}

/* Counts a hit in entry e's header (best effort: another store may have
 * removed the file). */
static void record_hit(KvDisk *d, KvDiskEntry *e, int fd, int64_t now_s) {
    e->hit_score = decayed(e, now_s) + 1.0;
    e->hit_s = now_s;
    KvDiskHeader h;
    if (io_read(fd, &h, sizeof(h), 0) != 0) return;
    h.hit_score = e->hit_score;
    h.hit_s = e->hit_s;
    (void)io_write(fd, &h, sizeof(h), 0);
    d->st.hits++;
}

int kv_disk_load(KvDisk *d, int id, int n, float **kv, int64_t now_s) {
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
    if (xtc_fs_open(path, XTC_FS_READ | XTC_FS_WRITE, &fd) != XTC_OK) {
        entry_free(e);
        d->e[id] = d->e[--d->n];
        return -1;
    }
    float *buf = (float *)malloc((size_t)upto * bpp);
    int ok = buf && io_read(fd, buf, (size_t)upto * bpp, e->payload_off) == 0;
    for (int k = 0; ok && k < n_chunks(upto); k++) {
        int p0 = k * KV_DISK_CHUNK, p1 = p0 + KV_DISK_CHUNK < upto ? p0 + KV_DISK_CHUNK : upto;
        ok = hash_fin(hash_bytes(HASH_SEED, (const char *)buf + (size_t)p0 * bpp,
                                 (size_t)(p1 - p0) * bpp)) == e->chunks[k];
    }
    if (ok) record_hit(d, e, fd, now_s);
    (void)xtc_fs_close(fd);
    if (!ok) {
        free(buf);
        char name[32];
        snprintf(name, sizeof(name), "%s", e->name);
        entry_free(e);
        d->e[id] = d->e[--d->n];
        drop_file(d, name, "its KV does not match its checksum");
        return -1;
    }
    *kv = buf;
    return 0;
}

void kv_disk_stats(const KvDisk *d, KvDiskStats *st) {
    memset(st, 0, sizeof(*st));
    if (!d) return;
    *st = d->st;
    st->entries = 0;
    for (int i = 0; i < d->n; i++) if (d->e[i].model_key == d->m.key) st->entries++;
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
