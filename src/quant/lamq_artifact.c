/*
 * quant/lamq_artifact.c: see quant/lamq_artifact.h.  The checks follow
 * LookAtMyQuant's compiler_artifact.py validate_artifact_layout and
 * read_artifact (MIT, Copyright (c) 2026 Shin Megami Boson; see NOTICE).
 */
#include "quant/lamq_artifact.h"
#include "api/json_value.h"
#include "core/sha256.h"
#include "core/text_file.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* A tensor of the manifest, resolved into the blob. */
typedef struct {
    const unsigned char *p;
    size_t nbytes;
    const char *dtype;
    long long shape[2];
    int ndim;
} LTensor;

static int fail(const char *what, const char *name) {
    fprintf(stderr, "[lamq] %s%s%s\n", what, name ? ": " : "", name ? name : "");
    return -1;
}

static long long num(const JsonValue *v) {
    return v && v->type == JV_NUM ? strtoll(v->s, NULL, 10) : -1;
}

/* The descriptor `name` of the manifest's tensors, checked against the blob
 * (inside it, 4-byte aligned for 4-byte dtypes, nbytes = shape x size) and,
 * with verify, its sha256 (an alias's bytes are its owner's; they are
 * hashed again, which is redundant but harmless). */
static int tensor(const JsonValue *tensors, const char *name, const MappedFile *blob, int verify,
                  LTensor *out) {
    const JsonValue *t = json_value_get(tensors, name);
    const JsonValue *dt = json_value_get(t, "dtype"), *sh = json_value_get(t, "shape");
    const JsonValue *sha = json_value_get(t, "sha256");
    const long long off = num(json_value_get(t, "offset")), nb = num(json_value_get(t, "nbytes"));
    if (!t || !dt || dt->type != JV_STR || !sh || sh->type != JV_ARR || sh->n < 1 || sh->n > 2 ||
        !sha || sha->type != JV_STR || off < 0 || nb < 0)
        return fail("missing or malformed tensor descriptor", name);
    out->dtype = dt->s;
    out->ndim = sh->n;
    long long elems = 1;
    for (int i = 0; i < sh->n; i++) {
        out->shape[i] = num(&sh->v[i]);
        if (out->shape[i] < 0 || out->shape[i] > (1LL << 31)) return fail("bad shape", name);
        elems *= out->shape[i];
    }
    const int es = !strcmp(dt->s, "U32") || !strcmp(dt->s, "F32") || !strcmp(dt->s, "I32") ? 4
                 : !strcmp(dt->s, "I8") || !strcmp(dt->s, "U8") ? 1 : 0;
    if (!es) return fail("unexpected dtype", name);
    if (elems * es != nb) return fail("nbytes disagrees with dtype and shape", name);
    if ((unsigned long long)off > blob->size || (unsigned long long)nb > blob->size - (size_t)off)
        return fail("tensor runs past weights.bin", name);
    if (off % es) return fail("tensor not aligned to its dtype", name);
    out->p = (const unsigned char *)blob->data + off;
    out->nbytes = (size_t)nb;
    if (verify) {
        Sha256 s;
        unsigned char d[32];
        char hex[65];
        sha256_init(&s);
        sha256_update(&s, out->p, out->nbytes);
        sha256_final(&s, d);
        sha256_to_hex(d, hex);
        if (strcmp(hex, sha->s) != 0) return fail("tensor checksum mismatch", name);
    }
    return 0;
}

static int want(const LTensor *t, const char *dtype, long long d0, long long d1) {
    return !strcmp(t->dtype, dtype) && t->shape[0] == d0 && (d1 < 0 ? t->ndim == 1 : t->ndim == 2 && t->shape[1] == d1);
}

/* The groups of one grouped matrix (rows already checked to sum to d):
 * their tensors into m->g and their row maps into grown at offset at.
 * seen[d] marks rows already placed. 0, or -1 on error. */
static int group_rows(const JsonValue *groups, const char *name, const JsonValue *tensors,
                      const MappedFile *blob, int verify, TrMatrix *m, unsigned char *grown,
                      size_t at, long long d, long long n, unsigned char *seen) {
    for (int g = 0; g < groups->n; g++) {
        const JsonValue *gv = &groups->v[g];
        const JsonValue *key = json_value_get(gv, "key");
        const long long k = num(json_value_get(gv, "bits")), rows = num(json_value_get(gv, "rows"));
        if (!key || key->type != JV_STR || k < 1 || k > TR_MAX_K || rows <= 0 ||
            num(json_value_get(gv, "state_bits")) != TR_STATE_BITS ||
            num(json_value_get(gv, "start_state")) != 0 || num(json_value_get(gv, "columns")) != n)
            return fail("unsupported trellis group (k 1..4, 12-bit states from 0)", name);
        char tn[600];
        LTensor rt, ct, sct, tt;
        snprintf(tn, sizeof(tn), "%s.rows", key->s);
        if (tensor(tensors, tn, blob, verify, &rt) || !want(&rt, "U32", rows, -1)) return fail("bad rows tensor", tn);
        snprintf(tn, sizeof(tn), "%s.codes", key->s);
        if (tensor(tensors, tn, blob, verify, &ct) || !want(&ct, "U32", rows, (long long)tr_row_words((int)n, (int)k)))
            return fail("bad codes tensor", tn);
        snprintf(tn, sizeof(tn), "%s.scales", key->s);
        if (tensor(tensors, tn, blob, verify, &sct) || !want(&sct, "F32", rows, -1)) return fail("bad scales tensor", tn);
        snprintf(tn, sizeof(tn), "%s.table", key->s);
        if (tensor(tensors, tn, blob, verify, &tt) || !want(&tt, "F32", TR_STATES, -1)) return fail("bad table tensor", tn);
        int32_t *map = (int32_t *)(grown + at);
        const uint32_t *src = (const uint32_t *)rt.p;
        for (long long i = 0; i < rows; i++) {
            if (src[i] >= (uint32_t)d) return fail("row index outside the matrix", name);
            if (seen[src[i]]) return fail("a row is in two groups", name);
            seen[src[i]] = 1;
            map[i] = (int32_t)src[i];
        }
        TrGroup *gr = &m->g[g];
        gr->k = (int)k;
        gr->rows = (int)rows;
        gr->codes = (const uint32_t *)ct.p;
        gr->scales = (const float *)sct.p;
        gr->table = (const float *)tt.p;
        gr->row_map = (const int32_t *)(uintptr_t)at;
        at += sizeof(int32_t) * (size_t)rows;
    }
    return 0;
}

/* One grouped matrix into m; the converted sign bits and row maps go to
 * *own (grown).  0, 1 when it is not all trellis (skipped), -1 on error. */
static int grouped(const JsonValue *mat, const char *name, const JsonValue *tensors,
                   const MappedFile *blob, int verify, TrMatrix *m, unsigned char **own,
                   size_t *own_len) {
    const JsonValue *shape = json_value_get(mat, "shape"), *groups = json_value_get(mat, "groups");
    const JsonValue *sname = json_value_get(mat, "signs");
    if (!shape || shape->type != JV_ARR || shape->n != 2 || !groups || groups->type != JV_ARR ||
        !sname || sname->type != JV_STR)
        return fail("malformed grouped matrix", name);
    const long long d = num(&shape->v[0]), n = num(&shape->v[1]);
    /* d rows of n columns index int32 row maps and int columns: bound both
     * before any size below is computed from them. */
    if (d <= 0 || n <= 0 || d > INT32_MAX || n > INT32_MAX || groups->n < 1 ||
        groups->n > TR_MAX_GROUPS)
        return fail("bad matrix shape or group count", name);
    for (int g = 0; g < groups->n; g++)
        if (!json_value_is_str(json_value_get(&groups->v[g], "kind"), "trellis")) return 1;
    memset(m, 0, sizeof(*m));
    m->n = (int)n;
    m->d = (int)d;
    m->n_groups = groups->n;
    /* What this matrix adds to *own: sign bits, then each group's row map.
     * Every group's rows are checked here, before they size the buffer the
     * loop below writes: 1..d each, d in all. */
    size_t add = sizeof(uint32_t) * (size_t)((n + 31) / 32);
    long long sum_rows = 0;
    for (int g = 0; g < groups->n; g++) {
        const long long r = num(json_value_get(&groups->v[g], "rows"));
        if (r <= 0 || r > d) return fail("a group's row count is outside the matrix", name);
        sum_rows += r;
        add += sizeof(int32_t) * (size_t)r;
    }
    if (sum_rows != d) return fail("groups do not cover the matrix rows", name);
    unsigned char *grown = realloc(*own, *own_len + add);
    if (!grown) return fail("out of memory", name);
    *own = grown;
    /* Offsets, not pointers: *own may move again; lamq_open fixes them up. */
    const size_t base = *own_len;
    *own_len += add;
    LTensor st;
    if (tensor(tensors, sname->s, blob, verify, &st) != 0) return -1;
    if (!want(&st, "I8", n, -1)) return fail("signs must be I8 [columns]", name);
    uint32_t *sb = (uint32_t *)(grown + base);
    memset(sb, 0, sizeof(uint32_t) * (size_t)((n + 31) / 32));
    for (long long j = 0; j < n; j++) {
        const signed char s = (signed char)st.p[j];
        if (s != 1 && s != -1) return fail("a sign is not +-1", name);
        if (s < 0) sb[j >> 5] |= 1u << (j & 31);
    }
    m->sign_bits = (const uint32_t *)(uintptr_t)base;
    size_t at = base + sizeof(uint32_t) * (size_t)((n + 31) / 32);
    /* Each row in exactly one group (the sum is checked above, duplicates
     * in group_rows). */
    unsigned char *seen = calloc((size_t)d, 1);
    if (!seen) return fail("out of memory", name);
    const int rc = group_rows(groups, name, tensors, blob, verify, m, grown, at, d, n, seen);
    free(seen);
    return rc;
}

void lamq_close(LamqArtifact *a) {
    free(a->mat);
    free(a->own);
    if (a->blob.data) mapped_file_close(&a->blob);
    memset(a, 0, sizeof(*a));
}

TernaryError lamq_open(LamqArtifact *a, const char *dir, int verify) {
    memset(a, 0, sizeof(*a));
    char path[4096];
    snprintf(path, sizeof(path), "%s/artifact.json", dir);
    size_t len = 0;
    char *text = tn_read_text_file(path, (size_t)256 << 20, &len);
    if (!text) { fprintf(stderr, "[lamq] cannot read %s\n", path); return TN_ERR_FILE_OPEN; }
    char err[128];
    JsonValue *root = json_value_parse(text, len, NULL, err, sizeof(err));
    free(text);
    if (!root) { fprintf(stderr, "[lamq] %s: %s\n", path, err); return TN_ERR_INVALID_WEIGHTS; }
    TernaryError rc = TN_ERR_INVALID_WEIGHTS;
    const JsonValue *tensors = json_value_get(root, "tensors"), *mats = json_value_get(root, "matrices");
    const JsonValue *src = json_value_get(root, "source_model");
    if (!json_value_is_str(json_value_get(root, "format"), "opgraph-packed-1") ||
        !json_value_is_str(json_value_get(root, "blob"), "weights.bin") || !tensors ||
        tensors->type != JV_OBJ || !mats || mats->type != JV_OBJ) {
        fail("not an opgraph-packed-1 manifest", path);
        goto done;
    }
    if (src && src->type == JV_STR) snprintf(a->source_model, sizeof(a->source_model), "%s", src->s);
    snprintf(path, sizeof(path), "%s/weights.bin", dir);
    if (mapped_file_open(&a->blob, path) != TN_OK) {
        fail("cannot map", path);
        rc = TN_ERR_FILE_OPEN;
        goto done;
    }
    if (num(json_value_get(root, "blob_bytes")) != (long long)a->blob.size) {
        fail("weights.bin size disagrees with blob_bytes", path);
        goto done;
    }
    a->mat = calloc((size_t)mats->n, sizeof(LamqMatrix));
    if (!a->mat) { rc = TN_ERR_OOM; goto done; }
    size_t own_len = 0;
    unsigned char *own = NULL;
    for (int i = 0; i < mats->n; i++) {
        const JsonValue *mv = &mats->v[i];
        if (!json_value_is_str(json_value_get(mv, "kind"), "grouped")) { a->n_unsupported++; continue; }
        LamqMatrix *lm = &a->mat[a->n_matrices];
        snprintf(lm->name, sizeof(lm->name), "%s", mats->keys[i]);
        const int r = grouped(mv, mats->keys[i], tensors, &a->blob, verify, &lm->m, &own, &own_len);
        if (r < 0) { free(own); goto done; }
        if (r > 0) { a->n_unsupported++; continue; }
        a->n_matrices++;
    }
    /* The sign bits and row maps were stored as offsets into own. */
    for (int i = 0; i < a->n_matrices; i++) {
        TrMatrix *m = &a->mat[i].m;
        m->sign_bits = (const uint32_t *)(own + (uintptr_t)m->sign_bits);
        for (int g = 0; g < m->n_groups; g++)
            m->g[g].row_map = (const int32_t *)(own + (uintptr_t)m->g[g].row_map);
    }
    a->own = own;
    rc = TN_OK;
done:
    json_value_free(root);
    if (rc != TN_OK) lamq_close(a);
    return rc;
}
