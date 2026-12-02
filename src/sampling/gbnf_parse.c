/*
 * sampling/gbnf_parse.c — GBNF text to rules (see sampling/gbnf.h).
 *
 * A port of llama.cpp's llama_grammar_parser (src/llama-grammar.cpp at
 * 7d7f028) to C, with every input bounded: the text, the rule and element
 * counts, parenthesis nesting and repetition counts. Token references are
 * refused (davros matches grammar text against token text only).
 */
#include "sampling/gbnf.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GBNF_MAX_REPETITION 2000   /* llama.cpp MAX_REPETITION_THRESHOLD */

typedef struct {
    GbElem  *e;
    uint32_t n, cap;
} ElemVec;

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

/* Rewrites the last item S of the sequence as llama.cpp does:
 * S{m,n} -> S x m, then n - m nested optional rules; S{m,} -> S x m, then
 * S' ::= S S' | (empty). */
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
    int ok = 1;
    if (min == 0) {
        P->n_elems -= plen;
        rule->n = s->last;
    }
    for (uint64_t i = 1; ok && i < min; i++)
        for (uint32_t k = 0; ok && k < plen; k++) ok = push(P, rule, (GbType)prev[k].type, prev[k].value);
    uint32_t last_rec = 0;
    uint64_t n_opt = no_max ? 1 : max - min;
    for (uint64_t i = 0; ok && i < n_opt; i++) {
        uint32_t id = new_rule(P, NULL);
        ElemVec rec = {0};
        ok = id != UINT32_MAX;
        for (uint32_t k = 0; ok && k < plen; k++) ok = push(P, &rec, (GbType)prev[k].type, prev[k].value);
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
    return parse_space(pos + 1, is_nested);
}

/* "(...)": a generated rule for the alternatives inside; pos is at '('. */
static const char *parse_group(Parser *P, const char *pos, Seq *s, int is_nested, int depth) {
    if (depth >= GBNF_MAX_NESTING)
        return fail(P, pos, "parentheses nested more than %d deep", GBNF_MAX_NESTING);
    pos = parse_space(pos + 1, 1);
    uint32_t before = P->n_rules;
    uint32_t sub = new_rule(P, NULL);
    if (sub == UINT32_MAX) return NULL;
    if (!(pos = parse_alternates(P, pos, sub, 1, depth + 1))) return NULL;
    s->n_prev = P->n_rules - before > 1 ? P->n_rules - before : 1;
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

static int check_rules(Parser *P) {
    for (uint32_t r = 0; r < P->n_rules; r++) {
        if (P->defined[r]) continue;
        fail(P, NULL, "undefined rule '%s'", P->names[r] ? P->names[r] : "?");
        return 0;
    }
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
        n += P->rules[r].n;
    }
    g->n_elems = n;
    g->n_rules = P->n_rules;
    g->root = root;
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
    free(g->rep_index);
    free(g->elem_rule);
    free(g);
}
