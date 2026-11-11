#include "tokenizer/unicode.h"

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
