/*
 * core/src_model.c: SrcModel (core/src_tensor.h), the GGUF backend and the
 * plumbing the Hugging Face backend (core/hf_config.c,
 * tokenizer/hf_tokenizer.c) builds on.
 *
 * Both backends hand out a GGUFHeader. For a GGUF file it is the file's own;
 * for a Hugging Face directory it is built here: metadata entries under the
 * keys convert_hf_to_gguf.py writes, tensors under GGUF names whose data
 * points into the mapped safetensors shards, or (for the few tensors the
 * GGUF holds in another layout: permuted attn_q/attn_k, rope_freqs) into
 * buffers this SrcModel owns.
 *
 * NB: the loader calls mapped_file_release() (MADV_DONTNEED) on token_embd
 * and output once it has converted them. On a file mapping the pages refault
 * from the file; on a heap buffer they would read back as zeros. Some of
 * these tensors are buffers this SrcModel owns (an FP8 embed_tokens or
 * lm_head as F16, a GPTQModel lm_head=True head as Q4_0/Q5_0/Q8_0, a
 * misaligned shard tensor's copy), so src_tensor_add marks every tensor whose
 * data lies outside the shards GGUFTensor.owned, and the loader releases no
 * pages of those.
 */
#include "core/src_model_build.h"
#include "core/platform.h"
#include "kv_cache/kv_disk.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xtc.h>
#include <xtc_fs.h>
#if TN_POSIX
#include <sys/stat.h>
#endif

/* ── Ownership and metadata ──────────────────────────────────────────────── */

void *src_own(SrcModel *m, void *buf) {
    if (!buf) return NULL;
    if (m->n_owned == m->cap_owned) {
        size_t cap = m->cap_owned ? m->cap_owned * 2 : 64;
        void **n = (void **)realloc(m->owned, cap * sizeof(void *));
        if (!n) {
            free(buf);
            return NULL;
        }
        m->owned = n;
        m->cap_owned = cap;
    }
    m->owned[m->n_owned++] = buf;
    return buf;
}

/* The next free metadata entry with key set, or NULL (with a message). */
static GGUFMeta *meta_new(SrcModel *m, const char *key, GGUFValType t) {
    GGUFHeader *h = m->hdr;
    if (h->n_meta >= GGUF_MAX_META_KEYS || strlen(key) >= GGUF_MAX_KEY_LEN) {
        fprintf(stderr, "[src] metadata table full (or key too long) at '%s'\n", key);
        return NULL;
    }
    GGUFMeta *e = &h->meta[h->n_meta++];
    memset(e, 0, sizeof(*e));
    snprintf(e->key, sizeof(e->key), "%s", key);
    e->val_type = t;
    return e;
}

int src_meta_u32(SrcModel *m, const char *key, uint32_t v) {
    GGUFMeta *e = meta_new(m, key, GGUF_VAL_UINT32);
    if (!e) return -1;
    e->val.u32 = v;
    return 0;
}

int src_meta_f32(SrcModel *m, const char *key, float v) {
    GGUFMeta *e = meta_new(m, key, GGUF_VAL_FLOAT32);
    if (!e) return -1;
    e->val.f32 = v;
    return 0;
}

int src_meta_bool(SrcModel *m, const char *key, int v) {
    GGUFMeta *e = meta_new(m, key, GGUF_VAL_BOOL);
    if (!e) return -1;
    e->val.boolean = (uint8_t)(v != 0);
    return 0;
}

int src_meta_str(SrcModel *m, const char *key, const char *s) {
    size_t n = strlen(s);
    char *c = (char *)malloc(n + 1);
    if (!c) return -1;
    memcpy(c, s, n + 1);
    GGUFMeta *e = meta_new(m, key, GGUF_VAL_STRING);
    if (!e) {
        free(c);
        return -1;
    }
    /* Freed by gguf_header_free, as the reader's own copies are. */
    e->val.string.str = c;
    e->val.string.len = n;
    if (strcmp(key, "general.architecture") == 0)
        snprintf(m->hdr->arch, sizeof(m->hdr->arch), "%s", s);
    return 0;
}

int src_meta_array(SrcModel *m, const char *key, GGUFValType elem_type, const void *data,
                   uint64_t count) {
    GGUFMeta *e = meta_new(m, key, GGUF_VAL_ARRAY);
    if (!e) return -1;
    e->val.array.elem_type = elem_type;
    e->val.array.count = count;
    e->val.array.data = data;
    return 0;
}

int src_strarr_push(SrcStrArray *a, const char *s, size_t len) {
    if (a->n + 8 + len > a->cap) {
        size_t cap = (a->n + 8 + len) * 2 + 4096;
        uint8_t *n = (uint8_t *)realloc(a->b, cap);
        if (!n) return -1;
        a->b = n;
        a->cap = cap;
    }
    uint64_t l = len;
    memcpy(a->b + a->n, &l, 8); /* little-endian host (gguf_reader refuses others) */
    memcpy(a->b + a->n + 8, s, len);
    a->n += 8 + len;
    a->count++;
    return 0;
}

/* 1 when data points into one of m's mapped shards. */
static int in_shard(const SrcModel *m, const void *data) {
    const uintptr_t p = (uintptr_t)data;
    for (int i = 0; i < m->n_shards; i++) {
        const uintptr_t b = (uintptr_t)m->shards[i].mf.data;
        if (p >= b && p - b < m->shards[i].mf.size) return 1;
    }
    return 0;
}

int src_tensor_add(SrcModel *m, const char *name, int dtype, int n_dims, const uint64_t *dims,
                   const void *data, size_t size_bytes) {
    GGUFHeader *h = m->hdr;
    if (h->n_tensors >= GGUF_MAX_TENSORS || strlen(name) >= GGUF_MAX_KEY_LEN || n_dims < 1 ||
        n_dims > 4) {
        fprintf(stderr, "[src] cannot add tensor '%s' (table full, name too long or bad dims)\n",
                name);
        return -1;
    }
    GGUFTensor *t = &h->tensors[h->n_tensors++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->n_dims = (uint32_t)n_dims;
    for (int i = 0; i < 4; i++) t->dims[i] = i < n_dims ? dims[i] : 1;
    t->type = (GGUFType)dtype;
    t->data = data;
    t->size_bytes = size_bytes;
    t->owned = !in_shard(m, data);
    return 0;
}

/* ── Files ───────────────────────────────────────────────────────────────── */

int src_regular_file(const char *path) {
#if TN_POSIX
    struct stat st;
    if (stat(path, &st) != 0) return 0;
    if (S_ISREG(st.st_mode)) return 1;
#else
    xtc_fs_stat_t st = XTC_FS_STAT_INIT;
    if (xtc_fs_stat(path, &st) != XTC_OK) {
        errno = ENOENT;
        return 0;
    }
    if (!st.is_dir) return 1;
#endif
    fprintf(stderr, "[src] %s is not a regular file\n", path);
    errno = EINVAL;
    return 0;
}

char *src_read_file(const char *path, size_t max, size_t *len) {
    if (!src_regular_file(path)) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *buf = NULL;
    long sz = -1;
    if (fseek(f, 0, SEEK_END) == 0) sz = ftell(f);
    if (sz >= 0 && (size_t)sz <= max && fseek(f, 0, SEEK_SET) == 0) {
        buf = (char *)malloc((size_t)sz + 1);
        if (buf && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
            free(buf);
            buf = NULL;
        }
        if (buf) {
            buf[sz] = '\0';
            *len = (size_t)sz;
        }
    } else if (sz >= 0) {
        fprintf(stderr, "[src] %s is larger than %zu bytes\n", path, max);
    }
    fclose(f);
    return buf;
}

JsonValue *src_read_json(const char *path, int quiet_missing) {
    size_t len = 0;
    char *text = src_read_file(path, 512u * 1024u * 1024u, &len);
    if (!text) {
        if (!quiet_missing || errno != ENOENT) fprintf(stderr, "[src] cannot read %s\n", path);
        return NULL;
    }
    char err[160] = "";
    JsonValue *v = json_value_parse(text, len, NULL, err, sizeof(err));
    free(text);
    if (!v) fprintf(stderr, "[src] %s is not valid JSON: %s\n", path, err);
    return v;
}

int src_path_is_dir(const char *path) {
    xtc_fs_stat_t st = XTC_FS_STAT_INIT;
    return path && xtc_fs_stat(path, &st) == XTC_OK && st.is_dir;
}

int src_hf_shards(const char *dir, SrcShardFn fn, void *ud) {
    char p[4096];
    snprintf(p, sizeof(p), "%s/model.safetensors.index.json", dir);
    JsonValue *idx = src_read_json(p, 1);
    const JsonValue *wm = idx ? json_value_get(idx, "weight_map") : NULL;
    if (idx && (!wm || wm->type != JV_OBJ)) {
        fprintf(stderr, "[hf] %s has no weight_map object\n", p);
        json_value_free(idx);
        return -1;
    }
    int want = wm ? wm->n : 1, count = 0, bad = 0;
    for (int i = 0; i < want && !bad; i++) {
        const char *file = "model.safetensors";
        if (wm) {
            const JsonValue *v = &wm->v[i];
            if (v->type != JV_STR || strchr(v->s, '/') || strchr(v->s, '\\') || v->s[0] == '.') {
                fprintf(stderr, "[hf] weight_map entry '%s' is not a file name in %s\n",
                        wm->keys[i], dir);
                bad = 1;
                break;
            }
            file = v->s;
            int seen = 0;
            for (int k = 0; k < i && !seen; k++)
                seen = wm->v[k].type == JV_STR && strcmp(wm->v[k].s, file) == 0;
            if (seen) continue;
        }
        snprintf(p, sizeof(p), "%s/%s", dir, file);
        if (fn && fn(ud, p) != TN_OK) bad = 1;
        count++;
    }
    json_value_free(idx);
    return bad ? -1 : count;
}

/* src_hf_shards callback: adds the shard's size to *(size_t *)ud. */
static TernaryError add_file_size(void *ud, const char *path) {
    xtc_fs_stat_t st = XTC_FS_STAT_INIT;
    if (xtc_fs_stat(path, &st) == XTC_OK) *(size_t *)ud += (size_t)st.bytes;
    return TN_OK;
}

static int split_path(char *out, size_t cap, const char *path, int k, int n);

/* The split count in a gguf-split first file's name (<prefix>-00001-of-
 * NNNNN.gguf, the only name open_splits() opens a split model at), or 1
 * for any other name. */
static int split_count_of_name(const char *path) {
    const size_t lp = strlen(path), lt = strlen("-00001-of-00000.gguf");
    if (lp <= lt || strncmp(path + lp - lt, "-00001-of-", 10) != 0 ||
        strcmp(path + lp - 5, ".gguf") != 0)
        return 1;
    int n = 0;
    for (const char *c = path + lp - lt + 10; c < path + lp - 5; c++) {
        if (*c < '0' || *c > '9') return 1;
        n = n * 10 + (*c - '0');
    }
    return n > 1 && n <= 512 ? n : 1;
}

size_t src_path_bytes(const char *path) {
    xtc_fs_stat_t st = XTC_FS_STAT_INIT;
    if (!path || xtc_fs_stat(path, &st) != XTC_OK) return 0;
    if (!st.is_dir) {
        /* A split model's first file: every split beside it, as
         * open_splits() maps them. */
        size_t total = (size_t)st.bytes;
        const int n = split_count_of_name(path);
        char p[4096];
        for (int k = 1; k < n; k++)
            if (split_path(p, sizeof(p), path, k, n)) (void)add_file_size(&total, p);
        return total;
    }
    size_t total = 0;
    (void)src_hf_shards(path, add_file_size, &total);
    return total;
}

/* ── Open / close ────────────────────────────────────────────────────────── */

/* An integer metadata value of any of GGUF's integer types (gguf-split
 * writes split.no and split.count as u16, split.tensors.count as i32), or
 * def when the key is absent or another type. */
static long meta_int(const GGUFHeader *h, const char *key, long def) {
    const GGUFMeta *m = gguf_meta_find(h, key);
    if (!m) return def;
    switch (m->val_type) {
    case GGUF_VAL_UINT8:  return m->val.u8;
    case GGUF_VAL_INT8:   return m->val.i8;
    case GGUF_VAL_UINT16: return m->val.u16;
    case GGUF_VAL_INT16:  return m->val.i16;
    case GGUF_VAL_UINT32: return (long)m->val.u32;
    case GGUF_VAL_INT32:  return m->val.i32;
    default:              return def;
    }
}

/* The name of split k (0-based) of n beside path, a -00001-of-0000N.gguf
 * (llama.cpp's gguf-split names); 0 when path is not such a name. */
static int split_path(char *out, size_t cap, const char *path, int k, int n) {
    char tail[32];
    snprintf(tail, sizeof(tail), "-%05d-of-%05d.gguf", 1, n);
    const size_t lp = strlen(path), lt = strlen(tail);
    if (lp <= lt || strcmp(path + lp - lt, tail) != 0) return 0;
    snprintf(out, cap, "%.*s-%05d-of-%05d.gguf", (int)(lp - lt), path, k + 1, n);
    return 1;
}

/* A split GGUF (llama.cpp's gguf-split: split.count files, each a GGUF of
 * its own tensors, the first with the model's metadata): maps files 2..N
 * and adds their tensors, whose data points into their own mappings, to
 * m->hdr after the first file's. Checks each file's split.no, that no
 * tensor name repeats and that the total is split.tensors.count. */
static TernaryError open_splits(SrcModel *m, const char *path, int n) {
    const long want = meta_int(m->hdr, "split.tensors.count", -1);
    if (n > 512 || meta_int(m->hdr, "split.no", 0) != 0) {
        fprintf(stderr, "[src] %s: a split GGUF must be opened at its first file "
                        "(-00001-of-%05d.gguf)\n", path, n);
        return TN_ERR_INVALID_CONFIG;
    }
    m->splits = (MappedFile *)calloc((size_t)n - 1, sizeof(MappedFile));
    char **paths = (char **)realloc(m->paths, (size_t)n * sizeof(char *));
    if (paths) {
        m->paths = paths;
        memset(paths + 1, 0, (size_t)(n - 1) * sizeof(char *));
    }
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    if (!m->splits || !paths || !h) {
        free(h);
        return TN_ERR_OOM;
    }
    TernaryError e = TN_OK;
    char p[4096];
    if (!split_path(p, sizeof(p), path, 0, n)) {
        fprintf(stderr, "[src] %s: split.count is %d, but the name is not "
                        "<prefix>-00001-of-%05d.gguf\n", path, n, n);
        e = TN_ERR_INVALID_CONFIG;
    }
    for (int k = 1; e == TN_OK && k < n; k++) {
        split_path(p, sizeof(p), path, k, n);
        if ((e = mapped_file_open(&m->splits[k - 1], p)) != TN_OK) {
            fprintf(stderr, "[src] cannot map split %d of %d: %s\n", k + 1, n, p);
            break;
        }
        m->n_splits = k;
        if (!(m->paths[k] = strdup(p))) {
            e = TN_ERR_OOM;
            break;
        }
        m->bytes += m->splits[k - 1].size;
        memset(h, 0, sizeof(*h));
        if ((e = gguf_read_header(h, m->splits[k - 1].data, m->splits[k - 1].size)) != TN_OK) {
            fprintf(stderr, "[src] %s: not a GGUF\n", p);
            break;
        }
        if (meta_int(h, "split.no", -1) != k || meta_int(h, "split.count", -1) != n) {
            fprintf(stderr, "[src] %s: split.no / split.count say it is not split %d of %d\n",
                    p, k + 1, n);
            e = TN_ERR_INVALID_CONFIG;
        }
        for (uint64_t i = 0; e == TN_OK && i < h->n_tensors; i++) {
            if (gguf_find_tensor(m->hdr, h->tensors[i].name)) {
                fprintf(stderr, "[src] %s: tensor '%s' is also in an earlier split\n", p,
                        h->tensors[i].name);
                e = TN_ERR_INVALID_WEIGHTS;
            } else if (m->hdr->n_tensors >= GGUF_MAX_TENSORS) {
                fprintf(stderr, "[src] %s: more than %d tensors\n", p, GGUF_MAX_TENSORS);
                e = TN_ERR_INVALID_WEIGHTS;
            } else {
                m->hdr->tensors[m->hdr->n_tensors++] = h->tensors[i];
            }
        }
        gguf_header_free(h);
    }
    free(h);
    if (e == TN_OK && want >= 0 && (uint64_t)want != m->hdr->n_tensors) {
        fprintf(stderr, "[src] %s: the %d splits hold %llu tensors, split.tensors.count says "
                        "%ld\n", path, n, (unsigned long long)m->hdr->n_tensors, want);
        e = TN_ERR_INVALID_WEIGHTS;
    }
    return e;
}

static TernaryError open_gguf(SrcModel *m, const char *path) {
    TernaryError e = mapped_file_open(&m->mf, path);
    if (e != TN_OK) {
        fprintf(stderr, "Failed to map model file: %s\n", path);
        return e;
    }
    m->paths = (char **)calloc(1, sizeof(char *));
    if (!m->paths || !(m->paths[0] = strdup(path))) return TN_ERR_OOM;
    m->bytes = m->mf.size;
    e = gguf_read_header(m->hdr, m->mf.data, m->mf.size);
    if (e != TN_OK) return e;
    const long n_split = meta_int(m->hdr, "split.count", 1);
    if (n_split > 1 && (e = open_splits(m, path, (int)n_split)) != TN_OK) return e;
    size_t head = m->hdr->data_region
                ? (size_t)((const char *)m->hdr->data_region - (const char *)m->mf.data) : 4096;
    m->id = kv_disk_file_id(m->mf.data, m->mf.size, head);
    /* Every split's sampled pages change the identity. */
    for (int k = 0; k < m->n_splits; k++)
        m->id = m->id * 1099511628211ull ^
                kv_disk_file_id(m->splits[k].data, m->splits[k].size, 4096);
    return TN_OK;
}

/* The files of an HF directory besides the shards that change what the
 * model computes or how text becomes tokens. */
static const char *const k_id_files[] = {
    "config.json", "tokenizer.json", "tokenizer_config.json", "tokenizer.model",
    "chat_template.jinja", "added_tokens.json",
};

/* The directory's identity: every shard's kv_disk_file_id (its size,
 * safetensors header and sampled pages) and the whole of each k_id_files
 * file, hashed together in a fixed order. */
static TernaryError hf_model_id(SrcModel *m, const char *dir) {
    enum { N_FILES = sizeof(k_id_files) / sizeof(k_id_files[0]) };
    uint64_t *ids = (uint64_t *)calloc((size_t)m->n_shards + N_FILES, sizeof(uint64_t));
    if (!ids) return TN_ERR_OOM;
    for (int i = 0; i < m->n_shards; i++) {
        const MappedFile *f = &m->shards[i].mf;
        uint64_t hl = 0;
        if (f->size >= 8) memcpy(&hl, f->data, 8); /* st_parse checked it fits */
        ids[i] = kv_disk_file_id(f->data, f->size, (size_t)(8 + hl));
    }
    for (int i = 0; i < N_FILES; i++) {
        char p[4096];
        size_t len = 0;
        snprintf(p, sizeof(p), "%s/%s", dir, k_id_files[i]);
        char *text = src_read_file(p, 512u * 1024u * 1024u, &len);
        ids[m->n_shards + i] = text ? kv_disk_file_id(text, len, len) : 0;
        free(text);
    }
    size_t n = ((size_t)m->n_shards + N_FILES) * sizeof(uint64_t);
    m->id = kv_disk_file_id(ids, n, n);
    free(ids);
    return TN_OK;
}

static TernaryError open_hf(SrcModel *m, const char *dir) {
    char p[4096];
    snprintf(p, sizeof(p), "%s/config.json", dir);
    JsonValue *cfg = src_read_json(p, 0);
    if (!cfg || cfg->type != JV_OBJ) {
        fprintf(stderr, "[src] %s: a Hugging Face model directory needs a config.json object\n",
                dir);
        json_value_free(cfg);
        return TN_ERR_INVALID_CONFIG;
    }
    m->hdr->version = 3;
    m->hdr->alignment = GGUF_DEFAULT_ALIGNMENT;
    TernaryError e = hf_config_build(m, dir, cfg);
    if (e == TN_OK) {
        /* read_shape (hf_config.c) checked it: 0 < vocab_size <= HF_MAX_VOCAB. */
        const JsonValue *vs = json_value_get(cfg, "vocab_size");
        int vocab = (int)strtol(vs->s, NULL, 10);
        e = hf_tokenizer_build(m, dir, cfg, vocab, m->hdr->arch);
    }
    if (e == TN_OK) e = hf_model_id(m, dir);
    json_value_free(cfg);
    return e;
}

TernaryError src_model_open(SrcModel **out, const char *path) {
    *out = NULL;
    SrcModel *m = (SrcModel *)calloc(1, sizeof(*m));
    if (!m) return TN_ERR_OOM;
    m->hdr = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    if (!m->hdr) {
        free(m);
        return TN_ERR_OOM;
    }
    m->kind = src_path_is_dir(path) ? SRC_KIND_SAFETENSORS : SRC_KIND_GGUF;
    TernaryError e = m->kind == SRC_KIND_GGUF ? open_gguf(m, path) : open_hf(m, path);
    if (e != TN_OK) {
        src_model_close(m);
        return e;
    }
    /* The caller sizes this model from the free memory next. Once for all
     * of its files, which wait for the read-in and are not counted again. */
    mapped_file_recount_held();
    *out = m;
    return TN_OK;
}

void src_model_close(SrcModel *m) {
    if (!m) return;
    if (m->hdr && !m->hdr_taken) gguf_header_free(m->hdr);
    free(m->hdr);
    for (int i = 0; i < m->n_shards; i++) st_close(&m->shards[i]);
    free(m->shards);
    for (size_t i = 0; i < m->n_owned; i++) free(m->owned[i]);
    free(m->owned);
    for (int k = 0; k < m->n_splits; k++) mapped_file_close(&m->splits[k]);
    free(m->splits);
    for (int k = 0; m->paths && k <= m->n_splits; k++) free(m->paths[k]);
    free(m->paths);
    mapped_file_close(&m->mf);
    free(m);
}

/* ── Accessors ───────────────────────────────────────────────────────────── */

SrcKind src_model_kind(const SrcModel *m) { return m->kind; }

const char *src_kind_name(SrcKind k) { return k == SRC_KIND_SAFETENSORS ? "safetensors" : "gguf"; }

const GGUFHeader *src_model_header(const SrcModel *m) { return m->hdr; }

size_t src_model_bytes(const SrcModel *m) { return m->bytes; }

int src_model_gguf_file(const SrcModel *m, int k, const char **path, const uint8_t **data,
                        size_t *size) {
    if (m->kind != SRC_KIND_GGUF || !m->paths || k < 0 || k > m->n_splits || !m->paths[k])
        return -1;
    const MappedFile *f = k == 0 ? &m->mf : &m->splits[k - 1];
    *path = m->paths[k];
    *data = (const uint8_t *)f->data;
    *size = f->size;
    return 0;
}

uint64_t src_model_id(const SrcModel *m) { return m->id; }

int src_model_n_files(const SrcModel *m) { return 1 + m->n_splits; }

size_t src_model_n_tensors(const SrcModel *m) { return (size_t)m->hdr->n_tensors; }

int src_model_tensor(const SrcModel *m, size_t i, SrcTensor *out) {
    if (i >= (size_t)m->hdr->n_tensors) return -1;
    const GGUFTensor *t = &m->hdr->tensors[i];
    out->name = t->name;
    out->dtype = (int)t->type;
    out->n_dims = (int)t->n_dims;
    for (int k = 0; k < 4; k++) out->dims[k] = k < (int)t->n_dims ? t->dims[k] : 1;
    out->data = t->data;
    out->size_bytes = t->size_bytes;
    return 0;
}

void src_model_take_header(SrcModel *m, GGUFHeader *out) {
    memcpy(out, m->hdr, sizeof(*out));
    m->hdr_taken = 1;
}
