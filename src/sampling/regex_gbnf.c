/*
 * sampling/regex_gbnf.c — regular expressions and choice lists as GBNF
 * (see sampling/regex_gbnf.h).
 *
 * A recursive-descent parser over the pattern that writes the grammar as
 * it goes: an alternation becomes a parenthesized GBNF alternation, a
 * group a parenthesized one, a class a GBNF class, a quantifier the same
 * GBNF quantifier after the item. GBNF has the same operators, so the
 * output is the pattern with each atom rewritten in GBNF's spelling; the
 * grammar engine's own limits (gbnf.h) bound what the result may expand
 * to. Every refusal names what was refused and where.
 */
#include "sampling/regex_gbnf.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char  *buf;
    size_t len, cap;
    int    oom;
} Out;

static void out_add(Out *o, const char *s, size_t n) {
    if (o->oom) return;
    if (o->len + n + 1 > o->cap) {
        size_t cap = o->cap ? o->cap * 2 : 256;
        while (cap < o->len + n + 1) cap *= 2;
        char *nb = (char *)realloc(o->buf, cap);
        if (!nb) { o->oom = 1; return; }
        o->buf = nb;
        o->cap = cap;
    }
    memcpy(o->buf + o->len, s, n);
    o->len += n;
    o->buf[o->len] = '\0';
}

static void out_cat(Out *o, const char *s) { out_add(o, s, strlen(s)); }

/* A code point as a GBNF character inside "..." or [...]: printable ASCII
 * other than the characters GBNF escapes goes as it is, everything else as
 * \xHH, \uHHHH or \UHHHHHHHH. */
static void out_char(Out *o, unsigned cp) {
    char t[16];
    if (cp >= 0x20 && cp < 0x7F && !strchr("\"\\[]-^", (int)cp)) {
        t[0] = (char)cp;
        t[1] = '\0';
    } else if (cp < 0x80) {
        snprintf(t, sizeof(t), "\\x%02X", cp);
    } else if (cp < 0x10000) {
        snprintf(t, sizeof(t), "\\u%04X", cp);
    } else {
        snprintf(t, sizeof(t), "\\U%08X", cp);
    }
    out_cat(o, t);
}

typedef struct {
    const char *s, *p, *end;
    Out        *o;
    char       *err;
    size_t      err_size;
    int         failed;
} Rx;

static int rx_fail(Rx *r, const char *fmt, ...) {
    if (r->failed) return 0;
    r->failed = 1;
    if (r->err && r->err_size) {
        char msg[200];
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(msg, sizeof(msg), fmt, ap);
        va_end(ap);
        snprintf(r->err, r->err_size, "%s at offset %d", msg, (int)(r->p - r->s));
    }
    return 0;
}

/* One UTF-8 character at r->p into *cp. Returns 0 on bad UTF-8. */
static int rx_utf8(Rx *r, unsigned *cp) {
    const unsigned char *u = (const unsigned char *)r->p;
    int len = u[0] < 0x80 ? 1 : (u[0] & 0xE0) == 0xC0 ? 2 : (u[0] & 0xF0) == 0xE0 ? 3
            : (u[0] & 0xF8) == 0xF0 ? 4 : 0;
    if (!len || r->p + len > r->end) return rx_fail(r, "invalid UTF-8");
    unsigned v = len == 1 ? u[0] : (unsigned)(u[0] & (0x7F >> len));
    for (int i = 1; i < len; i++) {
        if ((u[i] & 0xC0) != 0x80) return rx_fail(r, "invalid UTF-8");
        v = (v << 6) | (u[i] & 0x3F);
    }
    /* Overlong forms, surrogates and code points above U+10FFFF are not
     * UTF-8 either (RFC 3629), so they are refused as the schema's are. */
    static const unsigned least[5] = { 0, 0, 0x80, 0x800, 0x10000 };
    if (v < least[len] || (v >= 0xD800 && v <= 0xDFFF) || v > 0x10FFFF)
        return rx_fail(r, "invalid UTF-8");
    *cp = v;
    r->p += len;
    return 1;
}

/* Up to n more octal digits after the first one, d0 (Python's \0, \01 and
 * \012; a three-digit \NNN). Fails above \377, as Python does. */
static int octal_digits(Rx *r, unsigned d0, int n, unsigned *cp) {
    unsigned v = d0;
    for (int i = 0; i < n && r->p < r->end && *r->p >= '0' && *r->p <= '7'; i++)
        v = v * 8 + (unsigned)(*r->p++ - '0');
    if (v > 0377) return rx_fail(r, "an octal escape above \\377");
    *cp = v;
    return 1;
}

static int hex_digits(Rx *r, int n, unsigned *cp) {
    unsigned v = 0;
    for (int i = 0; i < n; i++) {
        char c = r->p < r->end ? *r->p : '\0';
        int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10
              : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
        if (d < 0) return rx_fail(r, "expecting %d hex digits", n);
        v = v * 16 + (unsigned)d;
        r->p++;
    }
    *cp = v;
    return 1;
}

/* The class body (no brackets) of a shorthand escape: \d \w \s and their
 * negations, ASCII as Python's re.ASCII. */
static const char *shorthand_class(char c, int *negated) {
    *negated = c == 'D' || c == 'W' || c == 'S';
    switch (c) {
    case 'd': case 'D': return "0-9";
    case 'w': case 'W': return "a-zA-Z0-9_";
    case 's': case 'S': return " \\t\\n\\r\\x0B\\x0C";
    default: return NULL;
    }
}

/* An escape after the backslash (r->p at the character after it) that
 * stands for one code point. Returns 1 with *cp, 0 after a failure, or -1
 * when it is not a single character (a shorthand class: the caller
 * handles it). */
static int rx_escape_char(Rx *r, unsigned *cp) {
    if (r->p >= r->end) return rx_fail(r, "a trailing backslash");
    char c = *r->p;
    int neg;
    if (shorthand_class(c, &neg)) return -1;
    r->p++;
    switch (c) {
    case 't': *cp = '\t'; return 1;
    case 'n': *cp = '\n'; return 1;
    case 'r': *cp = '\r'; return 1;
    case 'f': *cp = '\f'; return 1;
    case 'v': *cp = '\v'; return 1;
    case '0': return octal_digits(r, 0, 2, cp);
    case 'x': return hex_digits(r, 2, cp);
    case 'u': return hex_digits(r, 4, cp);
    case 'b': case 'B': r->p--; return rx_fail(r, "unsupported: word boundary \\%c", c);
    case 'A': case 'Z': case 'z': case 'G':
        r->p--;
        return rx_fail(r, "unsupported: anchor \\%c", c);
    case 'p': case 'P': r->p--; return rx_fail(r, "unsupported: Unicode property \\%c", c);
    default: break;
    }
    /* Three octal digits are a character, as in Python; anything shorter
     * after 1-9 is a group reference. */
    if (c >= '1' && c <= '7' && r->p + 1 < r->end && r->p[0] >= '0' && r->p[0] <= '7' &&
        r->p[1] >= '0' && r->p[1] <= '7')
        return octal_digits(r, (unsigned)(c - '0'), 2, cp);
    if (c >= '1' && c <= '9') { r->p--; return rx_fail(r, "unsupported: backreference \\%c", c); }
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
        r->p--;
        return rx_fail(r, "unsupported: escape \\%c", c);
    }
    r->p--;
    return rx_utf8(r, cp);   /* an escaped punctuation or other character: itself */
}

/* [...] or [^...]; r->p after the '['. */
static int rx_class(Rx *r) {
    Out *o = r->o;
    out_cat(o, "[");
    if (r->p < r->end && *r->p == '^') { out_cat(o, "^"); r->p++; }
    int first = 1;
    while (r->p < r->end && (*r->p != ']' || first)) {
        first = 0;
        if (*r->p == '[' && r->p + 1 < r->end && strchr(":=.", r->p[1]))
            return rx_fail(r, "unsupported: a class inside a class ([%c...%c])", r->p[1], r->p[1]);
        unsigned lo;
        if (*r->p == '\\') {
            r->p++;
            int k = rx_escape_char(r, &lo);
            if (k == 0) return 0;
            if (k < 0) {
                int neg;
                const char *body = shorthand_class(*r->p, &neg);
                if (neg) return rx_fail(r, "unsupported: \\%c inside a class", *r->p);
                out_cat(o, body);
                r->p++;
                continue;
            }
        } else if (!rx_utf8(r, &lo)) {
            return 0;
        }
        out_char(o, lo);
        if (r->p + 1 < r->end && *r->p == '-' && r->p[1] != ']') {
            r->p++;
            unsigned hi;
            if (*r->p == '\\') {
                r->p++;
                int k = rx_escape_char(r, &hi);
                if (k <= 0) return k == 0 ? 0 : rx_fail(r, "a class range ends in a class");
            } else if (!rx_utf8(r, &hi)) {
                return 0;
            }
            if (hi < lo) return rx_fail(r, "a class range out of order");
            out_cat(o, "-");
            out_char(o, hi);
        }
    }
    if (r->p >= r->end) return rx_fail(r, "an unterminated character class");
    r->p++;
    out_cat(o, "]");
    return 1;
}

/* {m}, {m,}, {m,n}, and {,n} and {,} with m 0: r->p at '{'. Returns 1
 * after writing it, 0 on a failure, -1 when the braces are not a count
 * (then they are literal, as in Python's re: {}, {x}, {1, 3}). */
static int rx_braces(Rx *r) {
    const char *q = r->p + 1;
    long m = -1, n = -1;
    int comma = 0;
    char *e = NULL;
    if (q < r->end && *q >= '0' && *q <= '9') { m = strtol(q, &e, 10); q = e; }
    if (q < r->end && *q == ',') {
        comma = 1;
        q++;
        if (q < r->end && *q >= '0' && *q <= '9') { n = strtol(q, &e, 10); q = e; }
    }
    if (q >= r->end || *q != '}' || (m < 0 && !comma)) return -1;
    if (m < 0) m = 0;
    if (!comma) n = m;
    if (m > 2000 || n > 2000) return rx_fail(r, "a count above 2000");
    if (comma && n >= 0 && n < m) return rx_fail(r, "{m,n} with n < m");
    char t[48];
    if (!comma || n >= 0) snprintf(t, sizeof(t), "{%ld,%ld}", m, n);
    else snprintf(t, sizeof(t), "{%ld,}", m);
    out_cat(r->o, t);
    r->p = q + 1;
    return 1;
}

static int rx_alternation(Rx *r, int depth);

/* Quantifiers after an item; refuses lazy and possessive ones. */
static int rx_quantifiers(Rx *r) {
    int n = 0;
    while (r->p < r->end) {
        char c = *r->p;
        if (c == '*' || c == '+' || c == '?') {
            out_add(r->o, &c, 1);
            r->p++;
        } else if (c == '{') {
            int k = rx_braces(r);
            if (k == 0) return 0;
            if (k < 0) break;
        } else {
            break;
        }
        if (n++ > 0) return rx_fail(r, "unsupported: a quantifier on a quantifier");
        if (r->p < r->end && (*r->p == '?' || *r->p == '+'))
            return rx_fail(r, "unsupported: %s quantifier %c%c",
                           *r->p == '?' ? "lazy" : "possessive", r->p[-1], *r->p);
    }
    return 1;
}

/* One item (an atom and its quantifiers). Returns 1 written, 0 failed. */
static int rx_item(Rx *r, int depth) {
    Out *o = r->o;
    char c = *r->p;
    if (c == '(') {
        r->p++;
        if (r->p < r->end && *r->p == '?') {
            if (r->p + 1 < r->end && r->p[1] == ':') {
                r->p += 2;
            } else {
                char c1 = r->p + 1 < r->end ? r->p[1] : '\0';
                char c2 = r->p + 2 < r->end ? r->p[2] : '\0';
                const char *what = "inline flags";
                if (c1 == '=' || c1 == '!') what = "lookahead";
                else if (c1 == '<' && (c2 == '=' || c2 == '!')) what = "lookbehind";
                else if (c1 == 'P' || c1 == '<') what = "named group";
                return rx_fail(r, "unsupported: %s (?...)", what);
            }
        }
        if (depth >= REGEX_MAX_DEPTH)
            return rx_fail(r, "groups nested more than %d deep", REGEX_MAX_DEPTH);
        out_cat(o, "(");
        if (!rx_alternation(r, depth + 1)) return 0;
        if (r->p >= r->end || *r->p != ')') return rx_fail(r, "unbalanced parentheses");
        r->p++;
        out_cat(o, ")");
    } else if (c == '[') {
        r->p++;
        if (!rx_class(r)) return 0;
    } else if (c == '.') {
        r->p++;
        out_cat(o, "[^\\n]");
    } else if (c == '\\') {
        r->p++;
        unsigned cp;
        int k = rx_escape_char(r, &cp);
        if (k == 0) return 0;
        if (k < 0) {
            int neg;
            const char *body = shorthand_class(*r->p, &neg);
            out_cat(o, neg ? "[^" : "[");
            out_cat(o, body);
            out_cat(o, "]");
            r->p++;
        } else {
            out_cat(o, "\"");
            out_char(o, cp);
            out_cat(o, "\"");
        }
    } else if (c == '^' || c == '$') {
        return rx_fail(r, "unsupported: anchor %c inside the pattern", c);
    } else if (c == '*' || c == '+' || c == '?') {
        return rx_fail(r, "nothing to repeat before %c", c);
    } else if (c == ')') {
        return rx_fail(r, "unbalanced parentheses");
    } else {
        unsigned cp;
        if (!rx_utf8(r, &cp)) return 0;
        out_cat(o, "\"");
        out_char(o, cp);
        out_cat(o, "\"");
    }
    return rx_quantifiers(r);
}

/* A sequence of items up to '|', ')' or the end. An empty one is "". */
static int rx_sequence(Rx *r, int depth) {
    int any = 0;
    while (r->p < r->end && *r->p != '|' && *r->p != ')') {
        if (any) out_cat(r->o, " ");
        if (!rx_item(r, depth)) return 0;
        any = 1;
    }
    if (!any) out_cat(r->o, "\"\"");
    return 1;
}

static int rx_alternation(Rx *r, int depth) {
    if (!rx_sequence(r, depth)) return 0;
    while (r->p < r->end && *r->p == '|') {
        r->p++;
        out_cat(r->o, " | ");
        if (!rx_sequence(r, depth)) return 0;
    }
    return 1;
}

char *regex_to_gbnf(const char *pattern, char *err, size_t err_size) {
    if (err && err_size) err[0] = '\0';
    size_t n = pattern ? strlen(pattern) : 0;
    if (!pattern) {
        if (err && err_size) snprintf(err, err_size, "no pattern");
        return NULL;
    }
    if (n > REGEX_MAX_LEN) {
        if (err && err_size)
            snprintf(err, err_size, "the pattern is longer than %d bytes", REGEX_MAX_LEN);
        return NULL;
    }
    Out o = { NULL, 0, 0, 0 };
    Rx r = { pattern, pattern, pattern + n, &o, err, err_size, 0 };
    /* ^ at the start and an unescaped $ at the end say what full matching
     * means anyway. */
    if (r.p < r.end && *r.p == '^') r.p++;
    if (r.end > r.p && r.end[-1] == '$') {
        int bs = 0;
        for (const char *q = r.end - 2; q >= r.p && *q == '\\'; q--) bs++;
        if (bs % 2 == 0) r.end--;
    }
    out_cat(&o, "root ::= ");
    int ok = rx_alternation(&r, 0);
    if (ok && r.p < r.end) ok = rx_fail(&r, "unbalanced parentheses");
    out_cat(&o, "\n");
    if (!ok || o.oom) {
        if (o.oom && err && err_size) snprintf(err, err_size, "out of memory");
        free(o.buf);
        return NULL;
    }
    return o.buf;
}

char *choice_to_gbnf(const char *const *choices, int n, char *err, size_t err_size) {
    if (err && err_size) err[0] = '\0';
    if (n < 1 || n > CHOICE_MAX) {
        if (err && err_size) snprintf(err, err_size, "choice needs 1 to %d strings", CHOICE_MAX);
        return NULL;
    }
    Out o = { NULL, 0, 0, 0 };
    out_cat(&o, "root ::= ");
    for (int i = 0; i < n; i++) {
        if (i) out_cat(&o, " | ");
        out_cat(&o, "\"");
        Rx r = { choices[i], choices[i], choices[i] + strlen(choices[i]), &o, err, err_size, 0 };
        while (r.p < r.end) {
            unsigned cp;
            if (!rx_utf8(&r, &cp)) { free(o.buf); return NULL; }
            out_char(&o, cp);
        }
        out_cat(&o, "\"");
    }
    out_cat(&o, "\n");
    if (o.oom) {
        if (err && err_size) snprintf(err, err_size, "out of memory");
        free(o.buf);
        return NULL;
    }
    return o.buf;
}
