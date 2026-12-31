/*
 * sampling/gbnf_parse.c — GBNF text to rules (see sampling/gbnf.h).
 *
 * A port of llama.cpp's llama_grammar_parser (src/llama-grammar.cpp at
 * 7d7f028) to C, with every input bounded: the text, the rule and element
 * counts, parenthesis nesting and repetition counts. Token references are
 * refused (davros matches grammar text against token text only).
 */
#include "sampling/gbnf.h"
#include "core/sort.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GBNF_MAX_REPETITION 2000   /* llama.cpp MAX_REPETITION_THRESHOLD */

typedef struct {
    GbElem  *e;
    uint32_t n, cap;
} ElemVec;

/* A repetition of a rule reference, S{m,n}, whose rules are written after
 * the parse (resolve_repeats): rule w holds it, item is S's rule. */
typedef struct {
    uint32_t w, item;
    uint64_t min, max;
    int      no_max;
} RepDefer;

typedef struct {
    const char *src;
    char      **names;     /* per rule id; NULL for generated rules */
    ElemVec    *rules;
    uint8_t    *defined;
    uint32_t    n_rules, cap_rules;
    uint32_t   *rep_index; /* per rule id: GbnfGrammar.rep_index */
    int         has_rep;
    uint32_t   *hash;      /* name -> rule id + 1; 0 = empty slot */
    uint32_t    hash_cap;
    uint64_t    n_elems;   /* elements in all rules so far */
    RepDefer   *defer;     /* repetitions of rule references, resolved after the parse */
    uint32_t    n_defer, cap_defer;
    int64_t     rep_extra; /* rules the deferred repetitions will add, less their own rule */
    char       *err;
    size_t      err_size;
    int         failed;
} Parser;

/* Records the first error ("line N: msg") and returns NULL. */
static const char *fail(Parser *P, const char *at, const char *fmt, ...) {
    if (P->failed) return NULL;
    P->failed = 1;
    if (!P->err || !P->err_size) return NULL;
    int line = 1;
    for (const char *q = P->src; at && q < at && *q; q++) line += *q == '\n';
    int n = snprintf(P->err, P->err_size, "line %d: ", line);
    if (n < 0 || (size_t)n >= P->err_size) return NULL;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(P->err + n, P->err_size - (size_t)n, fmt, ap);
    va_end(ap);
    return NULL;
}

static int push(Parser *P, ElemVec *v, GbType type, uint32_t value) {
    if (P->n_elems >= GBNF_MAX_ELEMS) {
        fail(P, NULL, "grammar has more than %u elements", GBNF_MAX_ELEMS);
        return 0;
    }
    if (v->n == v->cap) {
        uint32_t cap = v->cap ? v->cap * 2 : 16;
        GbElem *ne = (GbElem *)realloc(v->e, cap * sizeof(GbElem));
        if (!ne) { fail(P, NULL, "out of memory"); return 0; }
        v->e = ne;
        v->cap = cap;
    }
    v->e[v->n].type = (uint32_t)type;
    v->e[v->n].len = 1;   /* flatten() sets a class's */
    v->e[v->n].value = value;
    v->n++;
    P->n_elems++;
    return 1;
}

/* A new rule id (no name, not defined yet), or UINT32_MAX on failure. */
static uint32_t new_rule(Parser *P, char *name) {
    if (P->n_rules >= GBNF_MAX_RULES) {
        fail(P, NULL, "grammar has more than %u rules", GBNF_MAX_RULES);
        return UINT32_MAX;
    }
    if (P->n_rules == P->cap_rules) {
        uint32_t cap = P->cap_rules ? P->cap_rules * 2 : 64;
        char **nn = (char **)realloc(P->names, cap * sizeof(char *));
        if (nn) P->names = nn;
        ElemVec *nr = (ElemVec *)realloc(P->rules, cap * sizeof(ElemVec));
        if (nr) P->rules = nr;
        uint8_t *nd = (uint8_t *)realloc(P->defined, cap);
        if (nd) P->defined = nd;
        uint32_t *ni = (uint32_t *)realloc(P->rep_index, cap * sizeof(uint32_t));
        if (ni) P->rep_index = ni;
        if (!nn || !nr || !nd || !ni) { fail(P, NULL, "out of memory"); return UINT32_MAX; }
        P->cap_rules = cap;
    }
    uint32_t id = P->n_rules++;
    P->names[id] = name;
    memset(&P->rules[id], 0, sizeof(ElemVec));
    P->defined[id] = 0;
    P->rep_index[id] = 0;
    return id;
}

static uint32_t name_hash(const char *s, size_t len) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) h = (h ^ (unsigned char)s[i]) * 16777619u;
    return h;
}

static int hash_grow(Parser *P) {
    uint32_t cap = P->hash_cap ? P->hash_cap * 2 : 256;
    uint32_t *nh = (uint32_t *)calloc(cap, sizeof(uint32_t));
    if (!nh) return 0;
    for (uint32_t id = 0; id < P->n_rules; id++) {
        if (!P->names[id]) continue;
        uint32_t i = name_hash(P->names[id], strlen(P->names[id])) & (cap - 1);
        while (nh[i]) i = (i + 1) & (cap - 1);
        nh[i] = id + 1;
    }
    free(P->hash);
    P->hash = nh;
    P->hash_cap = cap;
    return 1;
}

/* The rule id of a name, created (undefined) on first sight. */
static uint32_t symbol_id(Parser *P, const char *s, size_t len) {
    if ((P->n_rules + 1) * 2 > P->hash_cap && !hash_grow(P)) {
        fail(P, s, "out of memory");
        return UINT32_MAX;
    }
    uint32_t i = name_hash(s, len) & (P->hash_cap - 1);
    for (; P->hash[i]; i = (i + 1) & (P->hash_cap - 1)) {
        const char *nm = P->names[P->hash[i] - 1];
        if (strlen(nm) == len && memcmp(nm, s, len) == 0) return P->hash[i] - 1;
    }
    char *name = (char *)malloc(len + 1);
    if (!name) { fail(P, s, "out of memory"); return UINT32_MAX; }
    memcpy(name, s, len);
    name[len] = '\0';
    uint32_t id = new_rule(P, name);
    if (id == UINT32_MAX) { free(name); return id; }
    P->hash[i] = id + 1;
    return id;
}

/* Gives rule id the elements of v (which is emptied). */
static void set_rule(Parser *P, uint32_t id, ElemVec *v) {
    P->n_elems -= P->rules[id].n;
    free(P->rules[id].e);
    P->rules[id] = *v;
    P->defined[id] = 1;
    memset(v, 0, sizeof(*v));
}

static int is_word_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '-' || (c >= '0' && c <= '9');
}

static const char *parse_space(const char *pos, int newline_ok) {
    while (*pos == ' ' || *pos == '\t' || *pos == '#' ||
           (newline_ok && (*pos == '\r' || *pos == '\n'))) {
        if (*pos == '#') {
            while (*pos && *pos != '\r' && *pos != '\n') pos++;
        } else {
            pos++;
        }
    }
    return pos;
}

static const char *parse_hex(Parser *P, const char *pos, int size, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < size; i++) {
        char c = pos[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        else return fail(P, pos, "expecting %d hex digits", size);
    }
    *out = v;
    return pos + size;
}

/* One UTF-8 character of the grammar text (checked, unlike llama.cpp). */
static const char *parse_utf8(Parser *P, const char *pos, uint32_t *out) {
    const unsigned char *s = (const unsigned char *)pos;
    int len = s[0] < 0x80 ? 1 : (s[0] & 0xE0) == 0xC0 ? 2 : (s[0] & 0xF0) == 0xE0 ? 3
            : (s[0] & 0xF8) == 0xF0 ? 4 : 0;
    if (!len) return fail(P, pos, "invalid UTF-8");
    uint32_t v = len == 1 ? s[0] : (uint32_t)(s[0] & (0x7F >> len));
    for (int i = 1; i < len; i++) {
        if ((s[i] & 0xC0) != 0x80) return fail(P, pos, "invalid UTF-8");
        v = (v << 6) | (s[i] & 0x3F);
    }
    *out = v;
    return pos + len;
}

static const char *parse_char(Parser *P, const char *pos, uint32_t *out) {
    if (*pos != '\\') return parse_utf8(P, pos, out);
    switch (pos[1]) {
    case 'x': return parse_hex(P, pos + 2, 2, out);
    case 'u': return parse_hex(P, pos + 2, 4, out);
    case 'U': return parse_hex(P, pos + 2, 8, out);
    case 't': *out = '\t'; return pos + 2;
    case 'r': *out = '\r'; return pos + 2;
    case 'n': *out = '\n'; return pos + 2;
    case '\\': case '"': case '[': case ']': case '-':
        *out = (unsigned char)pos[1];
        return pos + 2;
    default:
        return fail(P, pos, "unknown escape");
    }
}

/* The sequence being parsed: its rule, where its last item starts, and how
 * many rules that item expands to (llama.cpp's n_prev_rules). */
typedef struct {
    ElemVec *rule;
    uint32_t last;
    uint64_t n_prev;
} Seq;

static const char *parse_alternates(Parser *P, const char *pos, uint32_t rule_id,
                                    int is_nested, int depth);

/* Appends item (plen elements) repeated as llama.cpp rewrites S{m,n}: S x
 * m, then n - m nested optional rules; S{m,} -> S x m, then
 * S' ::= S S' | (empty). Returns 1, or 0 after fail(). */
static int expand_repeat(Parser *P, ElemVec *rule, const GbElem *item, uint32_t plen, uint64_t min,
                         uint64_t max, int no_max) {
    int ok = 1;
    for (uint64_t i = 0; ok && i < min; i++)
        for (uint32_t k = 0; ok && k < plen; k++)
            ok = push(P, rule, (GbType)item[k].type, item[k].value);
    uint32_t last_rec = 0;
    uint64_t n_opt = no_max ? 1 : max - min;
    for (uint64_t i = 0; ok && i < n_opt; i++) {
        uint32_t id = new_rule(P, NULL);
        ElemVec rec = {0};
        ok = id != UINT32_MAX;
        for (uint32_t k = 0; ok && k < plen; k++)
            ok = push(P, &rec, (GbType)item[k].type, item[k].value);
        if (ok && (i > 0 || no_max)) ok = push(P, &rec, GB_RULE_REF, no_max ? id : last_rec);
        if (ok) ok = push(P, &rec, GB_ALT, 0) && push(P, &rec, GB_END, 0);
        if (ok) set_rule(P, id, &rec);
        /* A bounded chain: r_i holds room for i more items (gbnf.h). */
        if (ok && !no_max && n_opt >= 2 && i > 0) { P->rep_index[id] = (uint32_t)i; P->has_rep = 1; }
        P->n_elems -= rec.n;
        free(rec.e);
        last_rec = id;
    }
    if (ok && n_opt > 0) ok = push(P, rule, GB_RULE_REF, last_rec);
    return ok;
}

/* A repetition of rule reference `item` into a rule of its own (pushed onto
 * `rule` as a reference), written after the parse: whether S can match the
 * empty string, which decides its shape, is known only once every rule is.
 * Until then the rule says only what that needs: S when it may repeat at
 * least once, and the empty string when m is 0. Returns 1 or 0. */
static int defer_repeat(Parser *P, ElemVec *rule, uint32_t item, uint64_t min, uint64_t max,
                        int no_max) {
    if (P->n_defer == P->cap_defer) {
        uint32_t cap = P->cap_defer ? P->cap_defer * 2 : 16;
        RepDefer *nd = (RepDefer *)realloc(P->defer, cap * sizeof(RepDefer));
        if (!nd) { fail(P, NULL, "out of memory"); return 0; }
        P->defer = nd;
        P->cap_defer = cap;
    }
    uint32_t w = new_rule(P, NULL);
    ElemVec body = {0};
    int ok = w != UINT32_MAX;
    if (ok && (no_max || max > 0)) ok = push(P, &body, GB_RULE_REF, item);
    if (ok && min == 0 && body.n) ok = push(P, &body, GB_ALT, 0);
    if (ok) ok = push(P, &body, GB_END, 0);
    if (ok) set_rule(P, w, &body);
    P->n_elems -= body.n;
    free(body.e);
    if (!ok || !push(P, rule, GB_RULE_REF, w)) return 0;
    P->defer[P->n_defer++] = (RepDefer){ w, item, min, max, no_max };
    /* The parse-time size guard counts the chain rules it will write. */
    P->rep_extra += (int64_t)(no_max ? 1 : max - min) - 1;
    return 1;
}

/* Rewrites the last item S of the sequence as S{min,max} (expand_repeat),
 * or, for a rule reference, defers it (defer_repeat). */
static int repeat(Parser *P, Seq *s, const char *at, uint64_t min, uint64_t max, int no_max) {
    ElemVec *rule = s->rule;
    if (s->last == rule->n) { fail(P, at, "expecting an item before */+/?/{"); return 0; }
    uint32_t plen = rule->n - s->last;
    uint64_t total = (!no_max && max > 0) ? max : min > 0 ? min : 1;
    if (s->n_prev * total > GBNF_MAX_REPETITION) {
        fail(P, at, "repetition expands to more than %d rules", GBNF_MAX_REPETITION);
        return 0;
    }
    GbElem *prev = (GbElem *)malloc(plen * sizeof(GbElem));
    if (!prev) { fail(P, at, "out of memory"); return 0; }
    memcpy(prev, rule->e + s->last, plen * sizeof(GbElem));
    P->n_elems -= plen;
    rule->n = s->last;
    int ok = plen == 1 && prev[0].type == GB_RULE_REF
           ? defer_repeat(P, rule, prev[0].value, min, max, no_max)
           : expand_repeat(P, rule, prev, plen, min, max, no_max);
    s->n_prev *= total;
    free(prev);
    return ok;
}

/* "{m}", "{m,}" or "{m,n}" after an item; pos is at '{'. Counts saturate
 * at 10^9 (anything above GBNF_MAX_REPETITION is refused or unbounded). */
static const char *parse_count(Parser *P, const char *pos, uint64_t *out) {
    if (!(*pos >= '0' && *pos <= '9')) return fail(P, pos, "expecting an integer");
    uint64_t v = 0;
    for (; *pos >= '0' && *pos <= '9'; pos++)
        if (v < 1000000000u) v = v * 10 + (uint64_t)(*pos - '0');
    *out = v;
    return pos;
}

static const char *parse_braces(Parser *P, const char *pos, Seq *s, int is_nested) {
    const char *at = pos;
    uint64_t min = 0, max = 0;
    int no_max = 0;
    if (!(pos = parse_count(P, parse_space(pos + 1, is_nested), &min))) return NULL;
    pos = parse_space(pos, is_nested);
    if (*pos == '}') {
        max = min;
    } else if (*pos == ',') {
        pos = parse_space(pos + 1, is_nested);
        if (*pos >= '0' && *pos <= '9') {
            if (!(pos = parse_count(P, pos, &max))) return NULL;
            pos = parse_space(pos, is_nested);
        } else {
            no_max = 1;
        }
        if (*pos != '}') return fail(P, pos, "expecting '}'");
    } else {
        return fail(P, pos, "expecting ',' or '}'");
    }
    if (min > GBNF_MAX_REPETITION) return fail(P, at, "more than %d repetitions", GBNF_MAX_REPETITION);
    if (!no_max && max < min) return fail(P, at, "{m,n} needs n >= m");
    if (!no_max && max > GBNF_MAX_REPETITION) no_max = 1;   /* as llama.cpp */
    if (!repeat(P, s, at, min, max, no_max)) return NULL;
    return parse_space(pos + 1, is_nested);
}

typedef struct { uint32_t lo, hi; } CharRange;

/* By low end, the longer range first. */
static int cmp_range(const void *a, const void *b) {
    const CharRange *x = (const CharRange *)a, *y = (const CharRange *)b;
    if (x->lo != y->lo) return x->lo < y->lo ? -1 : 1;
    return x->hi > y->hi ? -1 : x->hi < y->hi;
}

/* Puts the n elements of a class in GbElem's order and returns how many are
 * left, or 0 out of memory. What the class matches stays the same, for a
 * whole character and for the span a partial one can still become. A
 * reversed range ([z-a]) is kept: it matches no character, but it does
 * match a span that holds both its ends. */
static uint32_t sort_class(GbElem *e, uint32_t n) {
    const uint32_t start = e[0].type;
    CharRange *r = (CharRange *)malloc(n * sizeof(CharRange));
    if (!r) return 0;
    uint32_t n_ranges = 0, last = 0, w = 0;
    for (uint32_t i = 0; i < n; i++, n_ranges++) {
        r[n_ranges].lo = r[n_ranges].hi = e[i].value;
        if (i + 1 < n && e[i + 1].type == GB_CHAR_RNG_UPPER) r[n_ranges].hi = e[++i].value;
    }
    tn_sort(r, n_ranges, sizeof(CharRange), cmp_range);
    for (uint32_t i = 1; i < n_ranges; i++) {
        if (r[i].hi <= r[last].hi) continue;   /* an earlier range covers it */
        if (r[i].lo <= r[last].hi || r[i].lo - r[last].hi == 1) r[last].hi = r[i].hi;
        else r[++last] = r[i];
    }
    for (uint32_t i = 0; i <= last; i++) {
        e[w].type = i ? (uint32_t)GB_CHAR_ALT : start;
        e[w++].value = r[i].lo;
        if (r[i].hi == r[i].lo) continue;
        e[w].type = GB_CHAR_RNG_UPPER;
        e[w++].value = r[i].hi;
    }
    free(r);
    return w;
}

/* "[...]" or "[^...]"; pos is at '['. */
static const char *parse_class(Parser *P, const char *pos, Seq *s, int is_nested) {
    pos++;
    GbType start = GB_CHAR;
    if (*pos == '^') { pos++; start = GB_CHAR_NOT; }
    s->last = s->rule->n;
    s->n_prev = 1;
    while (*pos != ']') {
        if (!*pos) return fail(P, pos, "unexpected end of input in [...]");
        uint32_t cp;
        if (!(pos = parse_char(P, pos, &cp))) return NULL;
        if (!push(P, s->rule, s->last < s->rule->n ? GB_CHAR_ALT : start, cp)) return NULL;
        if (pos[0] == '-' && pos[1] != ']') {
            if (!pos[1]) return fail(P, pos, "unexpected end of input in [...]");
            if (!(pos = parse_char(P, pos + 1, &cp))) return NULL;
            if (!push(P, s->rule, GB_CHAR_RNG_UPPER, cp)) return NULL;
        }
    }
    const uint32_t n = s->rule->n - s->last;
    if (n > 1) {
        const uint32_t left = sort_class(s->rule->e + s->last, n);
        if (!left) return fail(P, NULL, "out of memory");
        s->rule->n -= n - left;
        P->n_elems -= n - left;
    }
    return parse_space(pos + 1, is_nested);
}

/* "(...)": a generated rule for the alternatives inside; pos is at '('. */
static const char *parse_group(Parser *P, const char *pos, Seq *s, int is_nested, int depth) {
    if (depth >= GBNF_MAX_NESTING)
        return fail(P, pos, "parentheses nested more than %d deep", GBNF_MAX_NESTING);
    pos = parse_space(pos + 1, 1);
    const int64_t before = (int64_t)P->n_rules + P->rep_extra;
    uint32_t sub = new_rule(P, NULL);
    if (sub == UINT32_MAX) return NULL;
    if (!(pos = parse_alternates(P, pos, sub, 1, depth + 1))) return NULL;
    const int64_t made = (int64_t)P->n_rules + P->rep_extra - before;
    s->n_prev = made > 1 ? (uint64_t)made : 1;
    s->last = s->rule->n;
    if (!push(P, s->rule, GB_RULE_REF, sub)) return NULL;
    if (*pos != ')') return fail(P, pos, "expecting ')'");
    return parse_space(pos + 1, is_nested);
}

static const char *parse_sequence(Parser *P, const char *pos, ElemVec *rule, int is_nested, int depth) {
    Seq s = { rule, rule->n, 1 };
    while (pos && *pos && !P->failed) {
        char c = *pos;
        if (c == '"') {
            s.last = rule->n;
            s.n_prev = 1;
            for (pos++; *pos != '"';) {
                uint32_t cp;
                if (!*pos) return fail(P, pos, "unexpected end of input in a string");
                if (!(pos = parse_char(P, pos, &cp)) || !push(P, rule, GB_CHAR, cp)) return NULL;
            }
            pos = parse_space(pos + 1, is_nested);
        } else if (c == '[') {
            pos = parse_class(P, pos, &s, is_nested);
        } else if (c == '<' || c == '!') {
            return fail(P, pos, "token references (<...>) are not supported");
        } else if (is_word_char(c)) {
            const char *end = pos;
            while (is_word_char(*end)) end++;
            uint32_t id = symbol_id(P, pos, (size_t)(end - pos));
            if (id == UINT32_MAX) return NULL;
            s.last = rule->n;
            s.n_prev = 1;
            if (!push(P, rule, GB_RULE_REF, id)) return NULL;
            pos = parse_space(end, is_nested);
        } else if (c == '(') {
            pos = parse_group(P, pos, &s, is_nested, depth);
        } else if (c == '.') {
            s.last = rule->n;
            s.n_prev = 1;
            if (!push(P, rule, GB_CHAR_ANY, 0)) return NULL;
            pos = parse_space(pos + 1, is_nested);
        } else if (c == '*' || c == '+' || c == '?') {
            if (!repeat(P, &s, pos, c == '+' ? 1 : 0, c == '?' ? 1 : 0, c != '?')) return NULL;
            pos = parse_space(pos + 1, is_nested);
        } else if (c == '{') {
            pos = parse_braces(P, pos, &s, is_nested);
        } else {
            break;
        }
    }
    return P->failed ? NULL : pos;
}

static const char *parse_alternates(Parser *P, const char *pos, uint32_t rule_id,
                                    int is_nested, int depth) {
    ElemVec rule = {0};
    pos = parse_sequence(P, pos, &rule, is_nested, depth);
    while (pos && *pos == '|') {
        if (!push(P, &rule, GB_ALT, 0)) { pos = NULL; break; }
        pos = parse_sequence(P, parse_space(pos + 1, 1), &rule, is_nested, depth);
    }
    if (pos && push(P, &rule, GB_END, 0)) set_rule(P, rule_id, &rule);
    P->n_elems -= rule.n;   /* only non-zero when set_rule did not take it */
    free(rule.e);
    return P->failed ? NULL : pos;
}

static const char *parse_rule(Parser *P, const char *pos) {
    const char *end = pos;
    while (is_word_char(*end)) end++;
    if (end == pos) return fail(P, pos, "expecting a rule name");
    uint32_t id = symbol_id(P, pos, (size_t)(end - pos));
    if (id == UINT32_MAX) return NULL;
    pos = parse_space(end, 0);
    if (!(pos[0] == ':' && pos[1] == ':' && pos[2] == '=')) return fail(P, pos, "expecting ::=");
    if (!(pos = parse_alternates(P, parse_space(pos + 3, 1), id, 0, 0))) return NULL;
    if (*pos == '\r') pos += pos[1] == '\n' ? 2 : 1;
    else if (*pos == '\n') pos++;
    else if (*pos) return fail(P, pos, "expecting a newline or the end");
    return parse_space(pos, 1);
}

/* Which rules can match the empty string, exactly (the usual worklist:
 * an alternative waits on the references it still needs; a rule becomes
 * nullable when one of its alternatives waits on nothing). Linear in the
 * grammar's size. Returns 0, or -1 out of memory. */
static int compute_nullable(Parser *P, uint8_t *nullable) {
    uint32_t nr = P->n_rules;
    uint64_t n_alts = 0, n_refs = 0;
    for (uint32_t r = 0; r < nr; r++)
        for (uint32_t i = 0; i < P->rules[r].n; i++) {
            uint32_t t = P->rules[r].e[i].type;
            n_alts += t == GB_END || t == GB_ALT;
            n_refs += t == GB_RULE_REF;
        }
    uint32_t *alt_rule = (uint32_t *)malloc((n_alts + 1) * sizeof(uint32_t));
    uint32_t *waiting = (uint32_t *)calloc(n_alts + 1, sizeof(uint32_t));
    uint32_t *ref_head = (uint32_t *)malloc((size_t)nr * sizeof(uint32_t));
    uint32_t *ref_next = (uint32_t *)malloc((n_refs + 1) * sizeof(uint32_t));
    uint32_t *ref_alt = (uint32_t *)malloc((n_refs + 1) * sizeof(uint32_t));
    uint32_t *queue = (uint32_t *)malloc((size_t)(nr ? nr : 1) * sizeof(uint32_t));
    int rc = -1;
    if (!alt_rule || !waiting || !ref_head || !ref_next || !ref_alt || !queue) goto out;
    for (uint32_t r = 0; r < nr; r++) ref_head[r] = UINT32_MAX;
    /* Each alternative's waiting count; a terminal blocks it for good. */
    uint32_t a = 0, k = 0, nq = 0;
    for (uint32_t r = 0; r < nr; r++) {
        int blocked = 0;
        for (uint32_t i = 0; i < P->rules[r].n; i++) {
            const GbElem *el = &P->rules[r].e[i];
            if (el->type == GB_END || el->type == GB_ALT) {
                alt_rule[a] = r;
                if (blocked) waiting[a] = UINT32_MAX;
                else if (waiting[a] == 0 && !nullable[r]) { nullable[r] = 1; queue[nq++] = r; }
                a++;
                blocked = 0;
            } else if (el->type == GB_RULE_REF) {
                ref_alt[k] = a;
                ref_next[k] = ref_head[el->value];
                ref_head[el->value] = k++;
                waiting[a]++;
            } else {
                blocked = 1;
            }
        }
    }
    for (uint32_t q = 0; q < nq; q++)
        for (uint32_t ref = ref_head[queue[q]]; ref != UINT32_MAX; ref = ref_next[ref]) {
            uint32_t alt = ref_alt[ref];
            if (waiting[alt] == UINT32_MAX || --waiting[alt] != 0) continue;
            uint32_t r = alt_rule[alt];
            if (!nullable[r]) { nullable[r] = 1; queue[nq++] = r; }
        }
    rc = 0;
out:
    free(alt_rule); free(waiting); free(ref_head); free(ref_next); free(ref_alt); free(queue);
    return rc;
}

/* The next left reference of rule r from element *i on: a reference
 * reached without consuming a character (the leftmost one of an
 * alternative, and the next while the ones before can be empty). Returns 1
 * with its rule in *q and in *pushes whether elements follow it in its
 * alternative (the run time pushes them when it expands the reference), or
 * 0 at the rule's end. *i and *descend start at 0 and 1. */
static int left_ref_next(const Parser *P, const uint8_t *nullable, uint32_t r, uint32_t *i,
                         int *descend, uint32_t *q, int *pushes) {
    const ElemVec *v = &P->rules[r];
    while (*i < v->n) {
        const GbElem *el = &v->e[(*i)++];
        if (el->type == GB_END || el->type == GB_ALT) {
            *descend = 1;
        } else if (el->type == GB_RULE_REF && *descend) {
            *q = el->value;
            /* el[1] exists: every rule ends in GB_END. */
            *pushes = el[1].type != GB_END && el[1].type != GB_ALT;
            *descend = nullable[el->value];
            return 1;
        } else if (el->type != GB_RULE_REF) {
            *descend = 0;
        }
    }
    return 0;
}

/* Tarjan's strongly connected components of the left references, with an
 * explicit stack of frames instead of recursion: a chain of left
 * references is as long as a repeat of a nullable item has copies
 * (`(a?){0,200}`: r_i ::= A r_(i-1) | "", every r_(i-1) a left reference),
 * so its depth is bounded only by the rule count. */
typedef struct {
    uint32_t r, i;       /* the rule and where left_ref_next resumes in it */
    int      descend;
    uint32_t child;      /* the reference being visited, UINT32_MAX none */
} SccFrame;

typedef struct {
    Parser        *P;
    const uint8_t *nullable;
    uint32_t      *index, *low, *comp, *stack;   /* index 0: not visited yet */
    uint8_t       *on_stack;
    SccFrame      *frames;                       /* at most one per rule */
    uint32_t       next, sp, n_comp;
} LeftScc;

/* Enters rule r: numbers it and pushes it and its frame. */
static void scc_enter(LeftScc *s, SccFrame *f, uint32_t r) {
    s->index[r] = s->low[r] = ++s->next;
    s->stack[s->sp++] = r;
    s->on_stack[r] = 1;
    *f = (SccFrame){ r, 0, 1, UINT32_MAX };
}

/* Pops r's component when r is its root. */
static void scc_close(LeftScc *s, uint32_t r) {
    if (s->low[r] != s->index[r]) return;
    uint32_t w;
    do {
        w = s->stack[--s->sp];
        s->on_stack[w] = 0;
        s->comp[w] = s->n_comp;
    } while (w != r);
    s->n_comp++;
}

static void scc_visit(LeftScc *s, uint32_t root) {
    uint32_t n = 0;
    scc_enter(s, &s->frames[n++], root);
    while (n > 0) {
        SccFrame *f = &s->frames[n - 1];
        /* A child just finished: fold its low link into this rule's. */
        if (f->child != UINT32_MAX && s->low[f->child] < s->low[f->r])
            s->low[f->r] = s->low[f->child];
        f->child = UINT32_MAX;
        uint32_t q = 0;
        int pushes = 0, more = 0;
        while (left_ref_next(s->P, s->nullable, f->r, &f->i, &f->descend, &q, &pushes)) {
            if (!s->index[q]) { more = 1; break; }
            if (s->on_stack[q] && s->index[q] < s->low[f->r]) s->low[f->r] = s->index[q];
        }
        if (more) {
            f->child = q;
            scc_enter(s, &s->frames[n++], q);   /* n <= rules: each is entered once */
            continue;
        }
        scc_close(s, f->r);
        n--;
    }
}

/* Left recursion the run time cannot expand. It expands a left reference
 * by pushing what follows it in its alternative, so a cycle of left
 * references that pushes something on the way grows the stack without end:
 * refused, as llama.cpp refuses left recursion. A cycle whose references
 * each end their alternative pushes nothing, and the run time meets the
 * same interned stack again and stops: accepted. A repeat of something
 * that can be empty makes one (`(a*)*` is R ::= A R | "" with A nullable),
 * which llama.cpp refuses too. A left reference that pushes lies on such a
 * cycle exactly when both its ends are in one component. Returns 1 when
 * the grammar passes, 0 after fail(). */
static int check_left_recursion(Parser *P, const uint8_t *nullable) {
    const uint32_t nr = P->n_rules ? P->n_rules : 1;
    LeftScc s = { P, nullable, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, 0 };
    s.index = (uint32_t *)calloc(nr, sizeof(uint32_t));
    s.low = (uint32_t *)calloc(nr, sizeof(uint32_t));
    s.comp = (uint32_t *)calloc(nr, sizeof(uint32_t));
    s.stack = (uint32_t *)calloc(nr, sizeof(uint32_t));
    s.on_stack = (uint8_t *)calloc(nr, 1);
    s.frames = (SccFrame *)malloc(nr * sizeof(SccFrame));
    int ok = s.index && s.low && s.comp && s.stack && s.on_stack && s.frames;
    if (!ok) fail(P, NULL, "out of memory");
    for (uint32_t r = 0; ok && r < P->n_rules; r++)
        if (!s.index[r]) scc_visit(&s, r);
    for (uint32_t r = 0; ok && r < P->n_rules; r++) {
        uint32_t i = 0, q = 0;
        int descend = 1, pushes = 0;
        while (ok && left_ref_next(P, nullable, r, &i, &descend, &q, &pushes)) {
            if (!pushes || s.comp[q] != s.comp[r]) continue;
            const char *name = P->names[r] ? P->names[r]
                             : P->names[q] ? P->names[q] : "(generated)";
            fail(P, NULL, "left recursion in rule '%s'", name);
            ok = 0;
        }
    }
    free(s.index); free(s.low); free(s.comp); free(s.stack); free(s.on_stack); free(s.frames);
    return ok;
}

/* ── Repeats of rules that can match the empty string ───────────────────
 * S{m,n} with S nullable is S'{0,n}, S' being S without the empty string:
 * a repeat of S itself is ambiguous (each copy may match nothing), and the
 * run time then carries one stack per way of splitting the text, which
 * made (.?){100} cost 47 ms of mask per position and (.?){1000} fail on
 * the work limit. S' is a rule of its own: each alternative X1 .. Xk of S
 * gives one alternative per item that can be the first non-empty one,
 * Xi' X(i+1) .. Xk with X1 .. X(i-1) all nullable and dropped (the
 * empty-free copy of a nullable rule reference, a terminal or a
 * non-nullable reference as it is). Every non-empty string of S has one
 * such split, so S' adds no ambiguity of its own. resolve_repeats applies
 * it only where S is one character or nothing, so each alternative has at
 * most one item and no suffix is copied. */

/* The nullable flags and the empty-free copies being written. */
typedef struct {
    Parser   *P;
    uint8_t  *nullable;   /* per rule id; a copy is never nullable */
    uint32_t *prime;      /* per rule id: its copy's id + 1, 0 none yet */
    uint32_t *todo;       /* rules whose copy's body is still to write */
    uint32_t  cap, n_todo;
} Primes;

/* Grows the per-rule arrays to the rule count (new entries 0). */
static int primes_fit(Primes *pr) {
    Parser *P = pr->P;
    if (P->n_rules <= pr->cap) return 1;
    uint32_t cap = P->n_rules * 2;
    uint8_t *nn = (uint8_t *)realloc(pr->nullable, cap);
    if (nn) { memset(nn + pr->cap, 0, cap - pr->cap); pr->nullable = nn; }
    uint32_t *np = (uint32_t *)realloc(pr->prime, cap * sizeof(uint32_t));
    if (np) { memset(np + pr->cap, 0, (cap - pr->cap) * sizeof(uint32_t)); pr->prime = np; }
    uint32_t *nt = (uint32_t *)realloc(pr->todo, cap * sizeof(uint32_t));
    if (nt) pr->todo = nt;
    if (!nn || !np || !nt) { fail(P, NULL, "out of memory"); return 0; }
    pr->cap = cap;
    return 1;
}

/* The rule to use for r without the empty string: r itself when it is not
 * nullable, else its copy (made now, body written later). UINT32_MAX on
 * failure. */
static uint32_t prime_of(Primes *pr, uint32_t r) {
    if (!pr->nullable[r]) return r;
    if (pr->prime[r]) return pr->prime[r] - 1;
    uint32_t id = new_rule(pr->P, NULL);
    if (id == UINT32_MAX || !primes_fit(pr)) return UINT32_MAX;
    pr->prime[r] = id + 1;
    pr->todo[pr->n_todo++] = r;
    return id;
}

/* One past the item at e[i]: a rule reference, or a character class (its
 * first element and the ranges and alternatives after it). */
static uint32_t item_end(const GbElem *e, uint32_t i) {
    if (e[i].type == GB_RULE_REF) return i + 1;
    for (i++; e[i].type == GB_CHAR_ALT || e[i].type == GB_CHAR_RNG_UPPER; i++) {}
    return i;
}

/* Writes the body of r's empty-free copy (Primes, above). A rule that
 * matches only the empty string gets a class no character matches. */
static int write_prime(Primes *pr, uint32_t r) {
    Parser *P = pr->P;
    const GbElem *e = P->rules[r].e;   /* stays valid: no element is added to r */
    const uint32_t n = P->rules[r].n;
    ElemVec body = {0};
    int ok = 1, any = 0;
    for (uint32_t a = 0; ok && a < n;) {
        uint32_t end = a;
        while (e[end].type != GB_END && e[end].type != GB_ALT) end++;
        /* Step 1: one alternative per item that may be the first non-empty one. */
        for (uint32_t i = a; ok && i < end;) {
            const uint32_t j = item_end(e, i);
            const int nullable = e[i].type == GB_RULE_REF && pr->nullable[e[i].value];
            if (any) ok = push(P, &body, GB_ALT, 0);
            any = 1;
            if (ok && e[i].type == GB_RULE_REF) {
                const uint32_t q = prime_of(pr, e[i].value);
                ok = q != UINT32_MAX && push(P, &body, GB_RULE_REF, q);
            }
            for (uint32_t k = e[i].type == GB_RULE_REF ? j : i; ok && k < end; k++)
                ok = push(P, &body, (GbType)e[k].type, e[k].value);
            if (!nullable) break;
            i = j;
        }
        if (e[end].type == GB_END) break;
        a = end + 1;
    }
    /* Step 2: no non-empty string at all: [^\x00-\U0010FFFF]. */
    if (ok && !any)
        ok = push(P, &body, GB_CHAR_NOT, 0) && push(P, &body, GB_CHAR_RNG_UPPER, 0x10FFFF);
    if (ok) ok = push(P, &body, GB_END, 0);
    if (ok) set_rule(P, pr->prime[r] - 1, &body);
    P->n_elems -= body.n;
    free(body.e);
    return ok;
}

/* 1 when rule r is one character or nothing: each alternative is empty, a
 * single character class, or a reference to such a rule (`x?` is a rule
 * of its own, so `(.?)` is a reference to `[^\n] |`), depth levels deep at
 * most: `(.?)`, `([a-z]?)`, `(a|b|)`. A reference to another repeat of a
 * rule (rep[] set) is never one character: its body may still be the
 * placeholder, which does not show the repeat's length; nor is a rule made
 * after rep[] was (an empty-free copy, its body not written yet). Its
 * empty-free copy is one class and a repeat of it splits a text one way.
 * Only those repeats are rewritten (review w8-api8-2, F1): when S' still
 * splits a text several ways (`(\w*\s?)`), its repeat holds a different
 * set of chain positions after every character, the mask cache misses at
 * each one, and masks cost 10 to 150 times what the llama.cpp form costs,
 * whose clamped state stays the same along the text. */
static int one_char_or_nothing(const Parser *P, const uint8_t *rep, uint32_t n_rep, uint32_t r,
                               int depth) {
    const GbElem *e = P->rules[r].e;
    for (uint32_t a = 0;; ) {
        uint32_t end = a;
        while (e[end].type != GB_END && e[end].type != GB_ALT) end++;
        if (end > a && item_end(e, a) != end) return 0;   /* more than one item */
        if (end > a && e[a].type == GB_RULE_REF &&
            (depth == 0 || e[a].value >= n_rep || rep[e[a].value] ||
             !one_char_or_nothing(P, rep, n_rep, e[a].value, depth - 1)))
            return 0;
        if (e[end].type == GB_END) return 1;
        a = end + 1;
    }
}

/* Writes the rules of the repeats of rule references (defer_repeat): S as
 * llama.cpp repeats it, unless S is one character or nothing
 * (one_char_or_nothing): then S'{0,n} (or S'*). The placeholder bodies
 * match the empty string exactly when the final ones do, so the nullable
 * flags read from them hold for the final grammar. Returns 1, or 0 after fail(). */
static int resolve_repeats(Parser *P) {
    if (!P->n_defer) return 1;
    Primes pr = { P, NULL, NULL, NULL, 0, 0 };
    pr.cap = P->n_rules;
    pr.nullable = (uint8_t *)calloc(pr.cap ? pr.cap : 1, 1);
    pr.prime = (uint32_t *)calloc(pr.cap ? pr.cap : 1, sizeof(uint32_t));
    pr.todo = (uint32_t *)malloc((pr.cap ? pr.cap : 1) * sizeof(uint32_t));
    const uint32_t n_rep = P->n_rules;
    uint8_t *rep = (uint8_t *)calloc(n_rep ? n_rep : 1, 1);   /* the repeats' own rules */
    int ok = pr.nullable && pr.prime && pr.todo && rep && compute_nullable(P, pr.nullable) == 0;
    if (!ok) fail(P, NULL, "out of memory");
    for (uint32_t d = 0; ok && d < P->n_defer; d++) rep[P->defer[d].w] = 1;
    /* Step 1: each repeat's rule, with the copies it names left for step 2. */
    for (uint32_t d = 0; ok && d < P->n_defer; d++) {
        const RepDefer *rd = &P->defer[d];
        const int empty_free = pr.nullable[rd->item] && (rd->no_max || rd->max > 0) &&
                               one_char_or_nothing(P, rep, n_rep, rd->item, 4);
        const uint32_t item = empty_free ? prime_of(&pr, rd->item) : rd->item;
        const GbElem it = { .type = GB_RULE_REF, .len = 1, .value = item };
        ElemVec body = {0};
        ok = item != UINT32_MAX &&
             expand_repeat(P, &body, &it, 1, empty_free ? 0 : rd->min, rd->max, rd->no_max) &&
             push(P, &body, GB_END, 0);
        if (ok) set_rule(P, rd->w, &body);
        P->n_elems -= body.n;
        free(body.e);
    }
    /* Step 2: the copies, from the final rules (the repeat chains added in
     * step 1 match the empty string; recount every rule's flag). */
    if (ok && (ok = primes_fit(&pr))) {
        memset(pr.nullable, 0, pr.cap);
        if (compute_nullable(P, pr.nullable) != 0) ok = 0, fail(P, NULL, "out of memory");
    }
    while (ok && pr.n_todo > 0) ok = write_prime(&pr, pr.todo[--pr.n_todo]);
    free(rep);
    free(pr.nullable);
    free(pr.prime);
    free(pr.todo);
    return ok;
}

static int check_rules(Parser *P) {
    for (uint32_t r = 0; r < P->n_rules; r++) {
        if (P->defined[r]) continue;
        fail(P, NULL, "undefined rule '%s'", P->names[r] ? P->names[r] : "?");
        return 0;
    }
    if (!resolve_repeats(P)) return 0;
    uint8_t *nullable = (uint8_t *)calloc(P->n_rules ? P->n_rules : 1, 1);
    if (!nullable || compute_nullable(P, nullable) != 0) {
        free(nullable);
        fail(P, NULL, "out of memory");
        return 0;
    }
    int ok = check_left_recursion(P, nullable);
    free(nullable);
    return ok;
}

static GbnfGrammar *flatten(Parser *P, uint32_t root) {
    GbnfGrammar *g = (GbnfGrammar *)calloc(1, sizeof(*g));
    if (!g) return NULL;
    g->elems = (GbElem *)malloc((P->n_elems ? P->n_elems : 1) * sizeof(GbElem));
    g->rule_start = (uint32_t *)malloc(P->n_rules * sizeof(uint32_t));
    if (!g->elems || !g->rule_start) { gbnf_free(g); return NULL; }
    uint32_t n = 0;
    for (uint32_t r = 0; r < P->n_rules; r++) {
        g->rule_start[r] = n;
        memcpy(g->elems + n, P->rules[r].e, P->rules[r].n * sizeof(GbElem));
        for (uint32_t i = 0, end; i < P->rules[r].n; i = end) {
            end = P->rules[r].e[i].type == GB_END ? i + 1 : item_end(P->rules[r].e, i);
            g->elems[n + i].len = end - i;
        }
        n += P->rules[r].n;
    }
    g->n_elems = n;
    g->n_rules = P->n_rules;
    g->root = root;
    /* Each rule's alternatives: the first element, then the one after
     * each GB_ALT. */
    uint32_t n_alts = P->n_rules;
    for (uint32_t i = 0; i < n; i++) n_alts += g->elems[i].type == GB_ALT;
    g->alt_start = (uint32_t *)malloc(((size_t)P->n_rules + 1) * sizeof(uint32_t));
    g->alts = (uint32_t *)malloc((n_alts ? n_alts : 1) * sizeof(uint32_t));
    if (!g->alt_start || !g->alts) { gbnf_free(g); return NULL; }
    uint32_t a = 0;
    for (uint32_t r = 0; r < P->n_rules; r++) {
        g->alt_start[r] = a;
        g->alts[a++] = g->rule_start[r];
        for (uint32_t k = 0; k < P->rules[r].n; k++)
            if (P->rules[r].e[k].type == GB_ALT) g->alts[a++] = g->rule_start[r] + k + 1;
    }
    g->alt_start[P->n_rules] = a;
    if (!P->has_rep) return g;
    g->rep_index = (uint32_t *)malloc(P->n_rules * sizeof(uint32_t));
    g->elem_rule = (uint32_t *)malloc((n ? n : 1) * sizeof(uint32_t));
    if (!g->rep_index || !g->elem_rule) { gbnf_free(g); return NULL; }
    memcpy(g->rep_index, P->rep_index, P->n_rules * sizeof(uint32_t));
    for (uint32_t r = 0; r < P->n_rules; r++)
        for (uint32_t k = 0; k < P->rules[r].n; k++) g->elem_rule[g->rule_start[r] + k] = r;
    return g;
}

static void parser_free(Parser *P) {
    for (uint32_t r = 0; r < P->n_rules; r++) {
        free(P->names[r]);
        free(P->rules[r].e);
    }
    free(P->names);
    free(P->rules);
    free(P->defined);
    free(P->rep_index);
    free(P->hash);
    free(P->defer);
}

GbnfGrammar *gbnf_compile(const char *text, char *err, size_t err_size) {
    Parser P;
    memset(&P, 0, sizeof(P));
    P.src = text;
    P.err = err;
    P.err_size = err_size;
    if (err && err_size) err[0] = '\0';
    if (!text) { fail(&P, NULL, "no grammar"); return NULL; }
    if (strlen(text) > GBNF_MAX_TEXT) {
        fail(&P, NULL, "grammar is longer than %u bytes", GBNF_MAX_TEXT);
        return NULL;
    }
    const char *pos = parse_space(text, 1);
    while (pos && *pos) pos = parse_rule(&P, pos);
    GbnfGrammar *g = NULL;
    if (!P.failed && check_rules(&P)) {
        uint32_t root = UINT32_MAX;
        for (uint32_t r = 0; r < P.n_rules; r++)
            if (P.names[r] && strcmp(P.names[r], "root") == 0) root = r;
        if (root == UINT32_MAX) fail(&P, NULL, "grammar has no 'root' rule");
        else if (!(g = flatten(&P, root))) fail(&P, NULL, "out of memory");
    }
    parser_free(&P);
    return g;
}

void gbnf_free(GbnfGrammar *g) {
    if (!g) return;
    free(g->elems);
    free(g->rule_start);
    free(g->alt_start);
    free(g->alts);
    free(g->rep_index);
    free(g->elem_rule);
    free(g);
}
