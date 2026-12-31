/*
 * api/json_value.c — see api/json_value.h.
 */
#include "api/json_value.h"
#include "api/json_write.h"
#include "core/platform.h"
#include "core/sort.h"
#include "tokenizer/unicode.h"
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *s, *p, *e;
    char       *err;
    size_t      err_size;
    int         failed;
} JvParser;

static int jv_fail(JvParser *P, const char *fmt, ...) {
    if (P->failed) return 0;
    P->failed = 1;
    if (P->err && P->err_size) {
        int n = snprintf(P->err, P->err_size, "at byte %ld: ", (long)(P->p - P->s));
        if (n >= 0 && (size_t)n < P->err_size) {
            va_list ap;
            va_start(ap, fmt);
            vsnprintf(P->err + n, P->err_size - (size_t)n, fmt, ap);
            va_end(ap);
        }
    }
    return 0;
}

static void jv_ws(JvParser *P) {
    while (P->p < P->e && (*P->p == ' ' || *P->p == '\t' || *P->p == '\n' || *P->p == '\r')) P->p++;
}

static int jv_lit(JvParser *P, const char *w) {
    size_t n = strlen(w);
    if ((size_t)(P->e - P->p) < n || memcmp(P->p, w, n) != 0) return jv_fail(P, "invalid literal");
    P->p += n;
    return 1;
}

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int jv_hex4(JvParser *P, unsigned *out) {
    if (P->e - P->p < 4) return jv_fail(P, "short \\u escape");
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        int h = hexval(P->p[i]);
        if (h < 0) return jv_fail(P, "bad \\u escape");
        v = v << 4 | (unsigned)h;
    }
    P->p += 4;
    *out = v;
    return 1;
}

static size_t utf8_put(unsigned cp, char *o) {
    if (cp < 0x80) { o[0] = (char)cp; return 1; }
    if (cp < 0x800) { o[0] = (char)(0xC0 | cp >> 6); o[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    if (cp < 0x10000) {
        o[0] = (char)(0xE0 | cp >> 12); o[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        o[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    o[0] = (char)(0xF0 | cp >> 18); o[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    o[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); o[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

/* A string at P->p (the opening quote). The decoded text is never longer
 * than its source (an escape of 6 bytes gives at most 4). */
static int jv_string(JvParser *P, char **out, size_t *out_len) {
    P->p++;
    const char *start = P->p;
    while (P->p < P->e && *P->p != '"') P->p += *P->p == '\\' ? 2 : 1;
    if (P->p >= P->e) return jv_fail(P, "unterminated string");
    char *buf = (char *)malloc((size_t)(P->p - start) + 1);
    if (!buf) return jv_fail(P, "out of memory");
    const char *end = P->p;
    size_t o = 0;
    for (P->p = start; P->p < end;) {
        unsigned char c = (unsigned char)*P->p;
        if (c < 0x20) { free(buf); return jv_fail(P, "control character in a string"); }
        if (c != '\\') { buf[o++] = (char)c; P->p++; continue; }
        char esc = P->p[1];
        P->p += 2;
        const char *simple = strchr("\"\\/bfnrt", esc);
        if (esc && simple) {
            static const char map[] = "\"\\/\b\f\n\r\t";
            buf[o++] = map[simple - "\"\\/bfnrt"];
            continue;
        }
        unsigned cp = 0;
        if (esc != 'u' || !jv_hex4(P, &cp)) { free(buf); return jv_fail(P, "bad escape"); }
        if (cp >= 0xD800 && cp <= 0xDBFF && end - P->p >= 6 && P->p[0] == '\\' && P->p[1] == 'u') {
            unsigned lo = 0;
            int ok = 1;
            for (int i = 2; i < 6 && ok; i++) {
                int h = hexval(P->p[i]);
                ok = h >= 0;
                lo = lo << 4 | (unsigned)(ok ? h : 0);
            }
            if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                P->p += 6;
            }
        }
        if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0xFFFD;
        o += utf8_put(cp, buf + o);
    }
    P->p = end + 1;
    buf[o] = '\0';
    *out = buf;
    *out_len = o;
    return 1;
}

/* -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)? */
static int jv_number(JvParser *P, JsonValue *v) {
    const char *start = P->p;
    if (P->p < P->e && *P->p == '-') P->p++;
    if (P->p >= P->e || *P->p < '0' || *P->p > '9') return jv_fail(P, "invalid number");
    if (*P->p == '0') P->p++;
    else while (P->p < P->e && *P->p >= '0' && *P->p <= '9') P->p++;
    if (P->p < P->e && *P->p == '.') {
        P->p++;
        if (P->p >= P->e || *P->p < '0' || *P->p > '9') return jv_fail(P, "invalid number");
        while (P->p < P->e && *P->p >= '0' && *P->p <= '9') P->p++;
    }
    if (P->p < P->e && (*P->p == 'e' || *P->p == 'E')) {
        P->p++;
        if (P->p < P->e && (*P->p == '+' || *P->p == '-')) P->p++;
        if (P->p >= P->e || *P->p < '0' || *P->p > '9') return jv_fail(P, "invalid number");
        while (P->p < P->e && *P->p >= '0' && *P->p <= '9') P->p++;
    }
    v->type = JV_NUM;
    v->len = (size_t)(P->p - start);
    v->s = (char *)malloc(v->len + 1);
    if (!v->s) return jv_fail(P, "out of memory");
    memcpy(v->s, start, v->len);
    v->s[v->len] = '\0';
    return 1;
}

static void jv_clear(JsonValue *v);

/* Appends a zeroed entry to an array or object; NULL out of memory. */
static JsonValue *jv_push(JvParser *P, JsonValue *v, int *cap) {
    if (v->n == *cap) {
        int nc = *cap ? *cap * 2 : 4;
        JsonValue *nv = (JsonValue *)realloc(v->v, (size_t)nc * sizeof(JsonValue));
        if (nv) v->v = nv;
        if (v->type == JV_OBJ) {
            char **nk = (char **)realloc(v->keys, (size_t)nc * sizeof(char *));
            if (nk) v->keys = nk;
            if (!nk) nv = NULL;
        }
        if (!nv) { jv_fail(P, "out of memory"); return NULL; }
        *cap = nc;
    }
    memset(&v->v[v->n], 0, sizeof(JsonValue));
    if (v->type == JV_OBJ) v->keys[v->n] = NULL;
    return &v->v[v->n++];
}

static int jv_value(JvParser *P, JsonValue *v, int depth);

/* An array or object at P->p ('[' or '{'). */
static int jv_container(JvParser *P, JsonValue *v, int depth) {
    char close = *P->p == '[' ? ']' : '}';
    v->type = close == ']' ? JV_ARR : JV_OBJ;
    if (depth >= JSON_VALUE_MAX_DEPTH) return jv_fail(P, "nested more than %d deep", JSON_VALUE_MAX_DEPTH);
    P->p++;
    jv_ws(P);
    if (P->p < P->e && *P->p == close) { P->p++; return 1; }
    int cap = 0;
    for (;;) {
        char *key = NULL;
        if (v->type == JV_OBJ) {
            size_t klen;
            if (P->p >= P->e || *P->p != '"') return jv_fail(P, "expecting a key");
            if (!jv_string(P, &key, &klen)) return 0;
            if (strlen(key) != klen) { free(key); return jv_fail(P, "NUL in a key"); }
            jv_ws(P);
            if (P->p >= P->e || *P->p != ':') { free(key); return jv_fail(P, "expecting ':'"); }
            P->p++;
            jv_ws(P);
        }
        JsonValue *item = jv_push(P, v, &cap);
        if (!item) { free(key); return 0; }
        if (v->type == JV_OBJ) v->keys[v->n - 1] = key;
        if (!jv_value(P, item, depth + 1)) return 0;
        jv_ws(P);
        if (P->p < P->e && *P->p == ',') { P->p++; jv_ws(P); continue; }
        if (P->p < P->e && *P->p == close) { P->p++; return 1; }
        return jv_fail(P, "expecting ',' or '%c'", close);
    }
}

static int jv_value(JvParser *P, JsonValue *v, int depth) {
    if (P->p >= P->e) return jv_fail(P, "unexpected end");
    switch (*P->p) {
    case '{': case '[': return jv_container(P, v, depth);
    case '"': v->type = JV_STR; return jv_string(P, &v->s, &v->len);
    case 't': v->type = JV_BOOL; v->b = 1; return jv_lit(P, "true");
    case 'f': v->type = JV_BOOL; return jv_lit(P, "false");
    case 'n': v->type = JV_NULL; return jv_lit(P, "null");
    default:  return jv_number(P, v);
    }
}

JsonValue *json_value_parse(const char *text, size_t len, const char **end, char *err, size_t err_size) {
    JvParser P = { text, text, text + len, err, err_size, 0 };
    if (err && err_size) err[0] = '\0';
    JsonValue *v = (JsonValue *)calloc(1, sizeof(*v));
    if (!v || !text) { free(v); return NULL; }
    jv_ws(&P);
    int ok = jv_value(&P, v, 0);
    if (ok) jv_ws(&P);
    if (ok && !end && P.p != P.e) ok = jv_fail(&P, "text after the value");
    if (!ok) { json_value_free(v); return NULL; }
    if (end) *end = P.p;
    return v;
}

static void jv_clear(JsonValue *v) {
    for (int i = 0; i < v->n; i++) {
        jv_clear(&v->v[i]);
        if (v->keys) free(v->keys[i]);
    }
    free(v->v);
    free(v->keys);
    free(v->s);
}

void json_value_free(JsonValue *v) {
    if (!v) return;
    jv_clear(v);
    free(v);
}

/* Sort context for json_value_keep_last: one object's keys. */
static TN_THREAD_LOCAL char **s_sort_keys;

/* By key, then by position, so each key's members are adjacent and in order. */
static int by_key_then_pos(const void *a, const void *b) {
    const int i = *(const int *)a, j = *(const int *)b;
    const int c = strcmp(s_sort_keys[i], s_sort_keys[j]);
    return c ? c : (i > j) - (i < j);
}

/* json_value_keep_last on v's own members only. */
static void keep_last_here(JsonValue *v) {
    if (v->n < 2) return;
    int *ord = (int *)malloc((size_t)v->n * sizeof(int));
    char *dead = (char *)calloc((size_t)v->n, 1);
    if (!ord || !dead) { free(ord); free(dead); return; }   /* shortcut: out of memory keeps the duplicates */
    for (int i = 0; i < v->n; i++) ord[i] = i;
    s_sort_keys = v->keys;
    tn_sort(ord, (size_t)v->n, sizeof(int), by_key_then_pos);
    s_sort_keys = NULL;
    /* Step 1: in each run of one key, the first member takes the last
     * value; the others are freed and marked. */
    for (int a = 0; a < v->n;) {
        int b = a + 1;
        while (b < v->n && strcmp(v->keys[ord[a]], v->keys[ord[b]]) == 0) b++;
        if (b - a > 1) {
            const int first = ord[a], last = ord[b - 1];
            jv_clear(&v->v[first]);
            v->v[first] = v->v[last];
            free(v->keys[last]);
            dead[last] = 1;
            for (int k = a + 1; k < b - 1; k++) {
                jv_clear(&v->v[ord[k]]);
                free(v->keys[ord[k]]);
                dead[ord[k]] = 1;
            }
        }
        a = b;
    }
    /* Step 2: close the gaps, keeping the order. */
    int o = 0;
    for (int i = 0; i < v->n; i++) {
        if (dead[i]) continue;
        v->v[o] = v->v[i];
        v->keys[o] = v->keys[i];
        o++;
    }
    v->n = o;
    free(ord);
    free(dead);
}

void json_value_keep_last(JsonValue *v) {
    if (!v || (v->type != JV_OBJ && v->type != JV_ARR)) return;
    if (v->type == JV_OBJ) keep_last_here(v);
    for (int i = 0; i < v->n; i++) json_value_keep_last(&v->v[i]);
}

const JsonValue *json_value_get(const JsonValue *v, const char *key) {
    if (!v || v->type != JV_OBJ) return NULL;
    for (int i = 0; i < v->n; i++)
        if (strcmp(v->keys[i], key) == 0) return &v->v[i];
    return NULL;
}

int json_value_is_str(const JsonValue *v, const char *s) {
    return v && v->type == JV_STR && strlen(s) == v->len && memcmp(v->s, s, v->len) == 0;
}

/* Length of the well-formed UTF-8 character at s[0..n), or 0 when it is
 * not one. tn_utf8_decode() refuses overlong forms and code points above
 * U+10FFFF with a 1-byte U+FFFD; an encoded U+FFFD is 3 bytes. */
static size_t utf8_char(const char *s, size_t n) {
    size_t adv = 1;
    const uint32_t cp = tn_utf8_decode(s, n, &adv);
    if ((cp == TN_UNI_REPLACEMENT && adv == 1) || (cp >= 0xD800 && cp <= 0xDFFF)) return 0;
    return adv;
}

static int utf8_ok(const char *s, size_t n) {
    for (size_t i = 0, k; i < n; i += k)
        if ((k = utf8_char(s + i, n - i)) == 0) return 0;
    return 1;
}

/* Appends "/" and a key to path, each byte that is not UTF-8 as \xHH. */
static void path_key(char *path, size_t size, const char *s, size_t n) {
    size_t o = strlen(path);
    if (o + 1 < size) path[o++] = '/';
    for (size_t i = 0; i < n && o + 4 < size;) {
        size_t k = utf8_char(s + i, n - i);
        if (k == 0) {
            snprintf(path + o, size - o, "\\x%02X", (unsigned char)s[i]);
            o += 4;
            i++;
            continue;
        }
        if (o + k >= size) break;
        memcpy(path + o, s + i, k);
        o += k;
        i += k;
    }
    path[o < size ? o : size - 1] = '\0';
}

/* The recursion is bounded by JSON_VALUE_MAX_DEPTH, the parser's limit. */
static int bad_utf8_at(const JsonValue *v, char *path, size_t size) {
    if (v->type == JV_STR) return !utf8_ok(v->s, v->len);
    if (v->type != JV_ARR && v->type != JV_OBJ) return 0;
    const size_t here = strlen(path);
    for (int i = 0; i < v->n; i++) {
        if (v->type == JV_OBJ) {
            path_key(path, size, v->keys[i], strlen(v->keys[i]));
            if (!utf8_ok(v->keys[i], strlen(v->keys[i]))) return 1;
        } else {
            snprintf(path + here, size - here, "/%d", i);
        }
        if (bad_utf8_at(&v->v[i], path, size)) return 1;
        path[here] = '\0';
    }
    return 0;
}

int json_value_bad_utf8(const JsonValue *v, char *path, size_t path_size) {
    path[0] = '\0';
    return v && bad_utf8_at(v, path, path_size);
}

static void dump_str(JsonBuf *jb, const char *s, size_t n) {
    jb_raw(jb, "\"");
    char chunk[64];
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        const char *esc = c == '"' ? "\\\"" : c == '\\' ? "\\\\" : c == '\n' ? "\\n" : c == '\r' ? "\\r"
                        : c == '\t' ? "\\t" : c == '\b' ? "\\b" : c == '\f' ? "\\f" : NULL;
        char u[8];
        if (!esc && c < 0x20) { snprintf(u, sizeof(u), "\\u%04x", c); esc = u; }
        if (esc || k + 1 >= sizeof(chunk)) {
            chunk[k] = '\0';
            jb_raw(jb, chunk);
            k = 0;
        }
        if (esc) jb_raw(jb, esc);
        else chunk[k++] = (char)c;
    }
    chunk[k] = '\0';
    jb_raw(jb, chunk);
    jb_raw(jb, "\"");
}

static void dump(JsonBuf *jb, const JsonValue *v, int spaced) {
    switch (v->type) {
    case JV_NULL: jb_raw(jb, "null"); break;
    case JV_BOOL: jb_raw(jb, v->b ? "true" : "false"); break;
    case JV_NUM:  jb_raw(jb, v->s); break;
    case JV_STR:  dump_str(jb, v->s, v->len); break;
    case JV_ARR:
    case JV_OBJ:
        jb_raw(jb, v->type == JV_ARR ? "[" : "{");
        for (int i = 0; i < v->n; i++) {
            if (i) jb_raw(jb, spaced ? ", " : ",");
            if (v->type == JV_OBJ) {
                dump_str(jb, v->keys[i], strlen(v->keys[i]));
                jb_raw(jb, spaced ? ": " : ":");
            }
            dump(jb, &v->v[i], spaced);
        }
        jb_raw(jb, v->type == JV_ARR ? "]" : "}");
        break;
    }
}

char *json_value_dump(const JsonValue *v) {
    JsonBuf jb;
    jb_init(&jb);
    if (v) dump(&jb, v, 0);
    return jb_finish(&jb);
}

char *json_value_dump_spaced(const JsonValue *v) {
    JsonBuf jb;
    jb_init(&jb);
    if (v) dump(&jb, v, 1);
    return jb_finish(&jb);
}
