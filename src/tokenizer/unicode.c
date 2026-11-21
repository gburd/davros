#include "tokenizer/unicode.h"

#include <stdlib.h>
#include <string.h>

typedef struct { uint32_t start; uint16_t flags; } TnUniRange;

#include "unicode_tables.inc"

#define N_FLAGS (sizeof(TN_UNI_FLAGS) / sizeof(TN_UNI_FLAGS[0]))
#define N_LOWER (sizeof(TN_UNI_LOWER) / sizeof(TN_UNI_LOWER[0]))
#define N_NFD   (sizeof(TN_UNI_NFD) / sizeof(TN_UNI_NFD[0]))

unsigned tn_uni_flags(uint32_t cp) {
    if (cp > 0x10FFFF) return 0;
    /* last range whose start <= cp */
    size_t lo = 0, hi = N_FLAGS;
    while (hi - lo > 1) {
        size_t mid = lo + (hi - lo) / 2;
        if (TN_UNI_FLAGS[mid].start <= cp) lo = mid; else hi = mid;
    }
    return TN_UNI_FLAGS[lo].flags;
}

uint32_t tn_uni_tolower(uint32_t cp) {
    if (cp < 0x80) return (cp >= 'A' && cp <= 'Z') ? cp + 32 : cp;
    size_t lo = 0, hi = N_LOWER;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (TN_UNI_LOWER[mid][0] < cp) lo = mid + 1; else hi = mid;
    }
    return (lo < N_LOWER && TN_UNI_LOWER[lo][0] == cp) ? TN_UNI_LOWER[lo][1] : cp;
}

uint32_t tn_uni_nfd_first(uint32_t cp) {
    if (cp < 0xC0) return cp;
    size_t lo = 0, hi = N_NFD;   /* first range with start > cp */
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (TN_UNI_NFD[mid][0] <= cp) lo = mid + 1; else hi = mid;
    }
    if (lo == 0) return cp;
    const uint32_t *r = TN_UNI_NFD[lo - 1];
    return cp <= r[1] ? r[2] : cp;
}

static int cont(unsigned char c) { return (c & 0xC0) == 0x80; }

uint32_t tn_utf8_decode(const char *s, size_t len, size_t *adv) {
    const unsigned char *u = (const unsigned char *)s;
    *adv = 1;
    if (!(u[0] & 0x80)) return u[0];
    if (!(u[0] & 0x40)) return TN_UNI_REPLACEMENT;
    if (!(u[0] & 0x20)) {
        if (len < 2 || !cont(u[1])) return TN_UNI_REPLACEMENT;
        uint32_t c = ((uint32_t)(u[0] & 0x1F) << 6) | (u[1] & 0x3Fu);
        if (c < 0x80) return TN_UNI_REPLACEMENT;
        *adv = 2;
        return c;
    }
    if (!(u[0] & 0x10)) {
        if (len < 3 || !cont(u[1]) || !cont(u[2])) return TN_UNI_REPLACEMENT;
        uint32_t c = ((uint32_t)(u[0] & 0x0F) << 12) | ((uint32_t)(u[1] & 0x3F) << 6) | (u[2] & 0x3Fu);
        if (c < 0x800) return TN_UNI_REPLACEMENT;
        *adv = 3;
        return c;
    }
    if (!(u[0] & 0x08)) {
        if (len < 4 || !cont(u[1]) || !cont(u[2]) || !cont(u[3])) return TN_UNI_REPLACEMENT;
        uint32_t c = ((uint32_t)(u[0] & 0x07) << 18) | ((uint32_t)(u[1] & 0x3F) << 12) |
                     ((uint32_t)(u[2] & 0x3F) << 6) | (u[3] & 0x3Fu);
        if (c < 0x10000 || c > 0x10FFFF) return TN_UNI_REPLACEMENT;
        *adv = 4;
        return c;
    }
    return TN_UNI_REPLACEMENT;
}

int tn_utf8_encode(uint32_t cp, char *out) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    if (cp <= 0x10FFFF) {
        out[0] = (char)(0xF0 | (cp >> 18));
        out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[3] = (char)(0x80 | (cp & 0x3F));
        return 4;
    }
    return 0;
}

size_t tn_utf8_len(unsigned char lead) {
    static const unsigned char len[16] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4 };
    return len[lead >> 4];
}

size_t tn_utf8_next(const char *s, size_t n, uint32_t *cp) {
    size_t adv = 1;
    *cp = tn_utf8_decode(s, n, &adv);
    /* A cut-off sequence is one U+FFFD with its continuation bytes, as
     * Python's decode(errors="replace") gives it. */
    if (*cp == TN_UNI_REPLACEMENT && adv == 1)
        for (size_t want = tn_utf8_len((unsigned char)s[0]);
             adv < want && adv < n && cont((unsigned char)s[adv]); adv++) {}
    return adv;
}

size_t tn_utf8_sanitize(const char *s, size_t n, char *out) {
    size_t o = 0;
    for (size_t i = 0; i < n;) {
        if (!((unsigned char)s[i] & 0x80)) { out[o++] = s[i++]; continue; }
        uint32_t cp;
        i += tn_utf8_next(s + i, n - i, &cp);
        o += (size_t)tn_utf8_encode(cp, out + o);
    }
    out[o] = '\0';
    return o;
}

size_t tn_utf8_partial_tail(const char *s, size_t n) {
    const unsigned char *u = (const unsigned char *)s;
    for (size_t k = 1; k <= 3 && k <= n; k++) {
        unsigned char c = u[n - k];
        if (cont(c)) continue;
        /* The lead of the last sequence: held when it is a real lead
         * (C2..F4) still short of its length. */
        return c >= 0xC2 && c <= 0xF4 && tn_utf8_len(c) > k ? k : 0;
    }
    return 0;
}

size_t tn_utf8_hold_feed(TnUtf8Hold *h, const char *s, size_t n, int final, char *out) {
    size_t o = 0, i = 0;
    out[0] = '\0';
    /* The held character first, completed by the continuation bytes s
     * starts with; it stays held while s is too short to finish it. */
    if (h->n > 0) {
        size_t want = tn_utf8_len((unsigned char)h->b[0]);
        while (h->n < want && h->n < sizeof(h->b) && i < n && cont((unsigned char)s[i])) h->b[h->n++] = s[i++];
        if (h->n < want && i == n && !final) return 0;
        o = tn_utf8_sanitize(h->b, h->n, out);
        h->n = 0;
    }
    /* Then s, less an incomplete character at its end, which is held. */
    size_t k = final ? 0 : tn_utf8_partial_tail(s + i, n - i);
    o += tn_utf8_sanitize(s + i, n - i - k, out + o);
    memcpy(h->b, s + n - k, k);
    h->n = k;
    return o;
}

int tn_utf8_hold_emit(TnUtf8Hold *h, const char *s, int final, TnUtf8EmitFn emit, void *ud) {
    size_t n = s ? strlen(s) : 0;
    char stack_buf[1024];
    size_t need = 3 * (n + 4) + 1;
    char *out = need <= sizeof(stack_buf) ? stack_buf : (char *)malloc(need);
    if (!out) return 1;   /* out of memory: stop rather than drop text */
    size_t o = tn_utf8_hold_feed(h, s ? s : "", n, final, out);
    int rc = o > 0 && emit ? emit(out, ud) : 0;
    if (out != stack_buf) free(out);
    return rc;
}
