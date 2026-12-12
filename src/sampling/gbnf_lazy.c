/*
 * sampling/gbnf_lazy.c — the trigger watcher of a lazy grammar
 * (sampling/gbnf_lazy.h).
 *
 * The watcher keeps in buf only the reply's last bytes that may still be
 * the start of a tag it looks for (the trigger word, or a skipped span's
 * open or close tag), so each token costs a copy of its text and a search
 * of at most 2 * GBNF_LAZY_HOLD bytes.
 */
#include "sampling/gbnf_lazy.h"

#include <stdio.h>
#include <string.h>

enum {
    LZ_START = 0,   /* at the reply's start, or right after its leading span */
    LZ_SKIP,        /* inside a skipped span */
    LZ_TEXT,        /* free text: watching for the word */
    LZ_ARMED,       /* the grammar applies (*st is set) */
    LZ_OFF          /* at_start and the reply did not start with the word */
};

enum { TAG_NONE = 0, TAG_PART, TAG_FULL };

static int is_ws(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }

/* TAG_FULL when s starts with tag, TAG_PART when s is a proper prefix of
 * it, else TAG_NONE. */
static int tag_prefix(const char *s, size_t len, const char *tag) {
    size_t t = strlen(tag);
    size_t k = len < t ? len : t;
    if (memcmp(s, tag, k) != 0) return TAG_NONE;
    return len < t ? TAG_PART : TAG_FULL;
}

/* The first tag in s[0..len), or NULL (tag NULL: NULL). */
static const char *find(const char *s, size_t len, const char *tag) {
    if (!tag) return NULL;
    size_t t = strlen(tag);
    for (size_t i = 0; i + t <= len; i++)
        if (memcmp(s + i, tag, t) == 0) return s + i;
    return NULL;
}

/* The longest end of s that is a proper prefix of tag: bytes to keep. */
static size_t partial_tail(const char *s, size_t len, const char *tag) {
    if (!tag) return 0;
    size_t t = strlen(tag);
    for (size_t k = t - 1; k > 0; k--)
        if (k <= len && memcmp(s + len - k, tag, k) == 0) return k;
    return 0;
}

void gbnf_lazy_init(GbnfLazy *lz, const GbnfTrigger *trig, int in_skip) {
    memset(lz, 0, sizeof(*lz));
    lz->trig = trig;
    lz->mode = in_skip && trig->skip_open && !trig->skip_anywhere ? LZ_SKIP : LZ_START;
    lz->skipped = lz->mode == LZ_SKIP;
}

static int is_name(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '_' || c == '.' || c == '-';
}

/* b[0..k) is a word: TAG_FULL when a run of name characters and end
 * follow it, TAG_PART while they may still, else TAG_NONE. */
static int name_then(const char *b, size_t len, size_t k, char end) {
    size_t n = k;
    while (n < len && is_name(b[n])) n++;
    if (n == len) return n - k < GBNF_LAZY_SPAN ? TAG_PART : TAG_NONE;
    return n > k && b[n] == end ? TAG_FULL : TAG_NONE;
}

/* at_start, from b (len bytes, whitespace skipped): the lead, then the
 * word, then with arm_at a name and that byte. TAG_FULL when b starts the
 * call, TAG_PART while it may still, else TAG_NONE. *skip: the bytes of a
 * whole lead, to drop (they are not the grammar's); TAG_PART then. */
static int start_match(GbnfLazy *lz, const char *b, size_t len, size_t *skip) {
    const GbnfTrigger *t = lz->trig;
    *skip = 0;
    if (t->lead && !lz->led) {
        int pre = tag_prefix(b, len, t->lead);
        if (pre == TAG_PART) return TAG_PART;
        if (pre == TAG_FULL) { *skip = strlen(t->lead); return TAG_PART; }
    }
    int pre = tag_prefix(b, len, t->word);
    if (pre != TAG_FULL || !t->arm_at) return pre;
    return name_then(b, len, strlen(t->word), t->arm_at);
}

/* The first alt in b that a name and arm_at follow (*pre TAG_FULL) or
 * may still (TAG_PART), or NULL. */
static const char *find_alt(const GbnfTrigger *t, const char *b, size_t len, int *pre) {
    if (!t->alt) return NULL;
    size_t k = strlen(t->alt);
    for (const char *s = find(b, len, t->alt); s;) {
        *pre = name_then(s, len - (size_t)(s - b), k, t->arm_at);
        if (*pre != TAG_NONE) return s;
        s = find(s + 1, len - (size_t)(s + 1 - b), t->alt);
    }
    return NULL;
}

/* At the reply's start (mode LZ_START), from buf + *p: the leading span
 * opens, the word comes (at_start), or free text begins. Returns 1 with
 * *at at the word, else 0; *p moves past what is decided and *wait is set
 * when the rest must wait for more text. */
static int scan_start(GbnfLazy *lz, size_t *p, size_t *at, int *wait) {
    const GbnfTrigger *t = lz->trig;
    const char *b = lz->buf + *p;
    size_t len = lz->len - *p, ws = 0;
    while (ws < len && is_ws(b[ws])) ws++;
    if (t->skip_open && !t->skip_anywhere && !lz->skipped && ws < len) {
        int pre = tag_prefix(b + ws, len - ws, t->skip_open);
        if (pre == TAG_PART) { *p += ws; *wait = 1; return 0; }
        if (pre == TAG_FULL) {
            *p += ws + strlen(t->skip_open);
            lz->mode = LZ_SKIP;
            lz->skipped = 1;
            return 0;
        }
    }
    if (t->at_start) {
        size_t skip = 0;
        int pre = ws < len ? start_match(lz, b + ws, len - ws, &skip) : TAG_PART;
        if (pre == TAG_FULL) { *at = *p + ws; return 1; }
        if (skip) { lz->led = 1; *p += ws + skip; return 0; }
        if (pre == TAG_PART) { *p += ws; *wait = 1; return 0; }
        lz->mode = LZ_OFF;
        return 0;
    }
    /* Only whitespace so far: the span may still open after it. */
    if (ws == len && t->skip_open && !t->skip_anywhere && !lz->skipped) {
        *p += len - partial_tail(b, len, t->word);
        *wait = 1;
        return 0;
    }
    lz->mode = LZ_TEXT;
    return 0;
}

/* Free text from buf + *p: the word or alt (returns 1 with *at at it),
 * or with skip_anywhere a span opening first. */
static int scan_text(GbnfLazy *lz, size_t *p, size_t *at, int *wait) {
    const GbnfTrigger *t = lz->trig;
    const char *b = lz->buf + *p;
    size_t len = lz->len - *p;
    const char *w = find(b, len, t->word);
    int alt_pre = TAG_NONE;
    const char *a = find_alt(t, b, len, &alt_pre);
    if (a && w && w < a) a = NULL;
    if (a) w = NULL;
    const char *first = w ? w : a;
    const char *o = t->skip_anywhere ? find(b, len, t->skip_open) : NULL;
    if (o && (!first || o < first)) {
        *p += (size_t)(o - b) + strlen(t->skip_open);
        lz->mode = LZ_SKIP;
        return 0;
    }
    if (w || alt_pre == TAG_FULL) { *at = *p + (size_t)(first - b); return 1; }
    if (a) { *p += (size_t)(a - b); *wait = 1; return 0; }   /* its name is still coming */
    size_t keep = partial_tail(b, len, t->word);
    size_t keep_a = partial_tail(b, len, t->alt);
    if (keep_a > keep) keep = keep_a;
    size_t keep_o = t->skip_anywhere ? partial_tail(b, len, t->skip_open) : 0;
    *p += len - (keep > keep_o ? keep : keep_o);
    *wait = 1;
    return 0;
}

/* Walks buf by mode. Returns 1 with *at at the word, else 0, keeping in
 * buf only what may still begin a tag. */
static int scan(GbnfLazy *lz, size_t *at) {
    const GbnfTrigger *t = lz->trig;
    size_t p = 0;
    int wait = 0;
    while (!wait && lz->mode != LZ_OFF) {
        if (lz->mode == LZ_START) {
            if (scan_start(lz, &p, at, &wait)) return 1;
        } else if (lz->mode == LZ_SKIP) {
            const char *b = lz->buf + p;
            size_t len = lz->len - p;
            const char *c = find(b, len, t->skip_close);
            if (c) {
                p += (size_t)(c - b) + strlen(t->skip_close);
                lz->mode = t->skip_anywhere ? LZ_TEXT : LZ_START;
            } else {
                p += len - partial_tail(b, len, t->skip_close);
                wait = 1;
            }
        } else if (scan_text(lz, &p, at, &wait)) {
            return 1;
        }
    }
    if (lz->mode == LZ_OFF) p = lz->len;
    memmove(lz->buf, lz->buf + p, lz->len - p);
    lz->len -= p;
    return 0;
}

/* The call closed: free text again (or for good, at_start). */
static void disarm(GbnfLazy *lz, GbnfState **st) {
    gbnf_state_free(*st);
    *st = NULL;
    lz->mode = lz->trig->at_start ? LZ_OFF : LZ_TEXT;
    lz->len = 0;
}

/* The word is at buf + at: a new state fed buf from there and the rest of
 * the token's text. */
static int arm(GbnfLazy *lz, const GbnfGrammar *g, GbnfState **st, size_t at, const char *rest,
               size_t n, char *err, size_t err_size) {
    GbnfState *s = gbnf_state_new(g, err, err_size);
    if (!s) { disarm(lz, st); return -1; }
    *st = s;
    lz->mode = LZ_ARMED;
    if (gbnf_state_accept(s, lz->buf + at, lz->len - at) != 0 ||
        (n && gbnf_state_accept(s, rest, n) != 0)) {
        const char *why = gbnf_state_error(s);
        int failed = why[0] != '\0';
        if (failed && err && err_size) snprintf(err, err_size, "%s", why);
        disarm(lz, st);
        return failed ? -1 : 1;
    }
    lz->len = 0;
    if (gbnf_state_can_end(s)) disarm(lz, st);   /* the whole call came in one token */
    return 0;
}

int gbnf_lazy_feed(GbnfLazy *lz, const GbnfGrammar *g, GbnfState **st, const char *text, size_t n,
                   char *err, size_t err_size) {
    if (err && err_size) err[0] = '\0';
    if (*st) return 0;   /* armed: the sampler feeds the state */
    /* At most GBNF_LAZY_HOLD bytes at a time, so buf (which keeps less
     * than that) never overflows. */
    while (n > 0 && lz->mode != LZ_OFF) {
        size_t k = n < GBNF_LAZY_HOLD ? n : GBNF_LAZY_HOLD;
        memcpy(lz->buf + lz->len, text, k);
        lz->len += k;
        text += k;
        n -= k;
        size_t at = 0;
        if (scan(lz, &at)) return arm(lz, g, st, at, text, n, err, err_size);
    }
    return 0;
}

void gbnf_lazy_poll(GbnfLazy *lz, GbnfState **st) {
    if (*st && gbnf_state_can_end(*st)) disarm(lz, st);
}
