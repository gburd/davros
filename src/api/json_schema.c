/*
 * api/json_schema.c — JSON Schema to GBNF (see api/json_schema.h).
 *
 * Rule shapes follow llama.cpp's common/json-schema-to-grammar.cpp at
 * 7d7f028 (PRIMITIVE_RULES, SPACE_RULE, build_repetition, the object rule
 * with its optional-property chains), so a schema constrains davros's
 * output the way it constrains llama-server's.
 */
#include "api/json_schema.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SG_MAX_RULES  4096
#define SG_MAX_TEXT   (1u << 20)
#define SG_MAX_DEPTH  64
#define SG_MAX_ITEMS  1000         /* minItems/maxItems/minLength/maxLength honoured up to this */

typedef struct {
    char *name;
    char *body;
    char *ref;               /* the $ref string this rule resolves, or NULL */
} SgRule;

struct SchemaGbnf {
    SgRule  *rules;
    int      n, cap;
    size_t   text;           /* bytes of all bodies */
    int      depth;
    char     error[256];
    int      failed;
};

/* Growable string. */
typedef struct {
    char  *s;
    size_t n, cap;
    int    oom;
} Str;

static void str_add(Str *b, const char *t, size_t n) {
    if (b->oom) return;
    if (b->n + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap * 2 : 128;
        while (cap < b->n + n + 1) cap *= 2;
        char *ns = (char *)realloc(b->s, cap);
        if (!ns) { b->oom = 1; return; }
        b->s = ns;
        b->cap = cap;
    }
    memcpy(b->s + b->n, t, n);
    b->n += n;
    b->s[b->n] = '\0';
}

static void str_cat(Str *b, const char *t) { str_add(b, t, strlen(t)); }

static void str_fmt(Str *b, const char *fmt, ...) {
    char tmp[256];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n > 0) str_add(b, tmp, (size_t)n < sizeof(tmp) ? (size_t)n : sizeof(tmp) - 1);
}

/* Takes the string out of b (NULL when it ran out of memory). */
static char *str_take(Str *b) {
    if (b->oom) { free(b->s); return NULL; }
    if (!b->s) return strdup("");
    return b->s;
}

static const char *sg_fail(SchemaGbnf *sg, const char *fmt, ...) {
    if (!sg->failed) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(sg->error, sizeof(sg->error), fmt, ap);
        va_end(ap);
        sg->failed = 1;
    }
    return NULL;
}

/* ── Rules ──────────────────────────────────────────────────────────────── */

static const char *find_rule(const SchemaGbnf *sg, const char *name) {
    for (int i = 0; i < sg->n; i++)
        if (strcmp(sg->rules[i].name, name) == 0) return sg->rules[i].body;
    return NULL;
}

/* Rule names: [a-zA-Z0-9-] with any other run of bytes as one '-'
 * (llama.cpp gbnf_format_rule_name). */
static char *rule_name(const char *name) {
    Str b = {0};
    int in_bad = 0;
    for (const char *p = name; *p && b.n < 96; p++) {
        char c = *p;
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-') {
            str_add(&b, p, 1);
            in_bad = 0;
        } else if (!in_bad) {
            str_cat(&b, "-");
            in_bad = 1;
        }
    }
    if (b.n == 0) str_cat(&b, "r");
    return str_take(&b);
}

/* Adds rule `name` := body (both taken). An existing rule of that name with
 * a different body gets a numbered name instead (llama.cpp _add_rule).
 * Returns the name used (owned by sg). */
static const char *add_rule(SchemaGbnf *sg, char *name, char *body) {
    if (!name || !body) { free(name); free(body); return sg_fail(sg, "out of memory"); }
    const char *old = find_rule(sg, name);
    if (old && strcmp(old, body) == 0) {
        free(body);
        for (int i = 0; i < sg->n; i++)
            if (strcmp(sg->rules[i].name, name) == 0) { free(name); return sg->rules[i].name; }
    }
    if (old) {
        size_t len = strlen(name);
        char *alt = (char *)malloc(len + 16);
        if (!alt) { free(name); free(body); return sg_fail(sg, "out of memory"); }
        for (int k = 0;; k++) {
            snprintf(alt, len + 16, "%s%d", name, k);
            const char *b = find_rule(sg, alt);
            if (!b) break;
            if (strcmp(b, body) == 0) {
                free(name); free(body);
                for (int i = 0; i < sg->n; i++)
                    if (strcmp(sg->rules[i].name, alt) == 0) { free(alt); return sg->rules[i].name; }
            }
        }
        free(name);
        name = alt;
    }
    if (sg->n >= SG_MAX_RULES || sg->text + strlen(body) > SG_MAX_TEXT) {
        free(name); free(body);
        return sg_fail(sg, "schema is too large (more than %d rules or %u bytes of grammar)",
                       SG_MAX_RULES, SG_MAX_TEXT);
    }
    if (sg->n == sg->cap) {
        int cap = sg->cap ? sg->cap * 2 : 32;
        SgRule *nr = (SgRule *)realloc(sg->rules, (size_t)cap * sizeof(SgRule));
        if (!nr) { free(name); free(body); return sg_fail(sg, "out of memory"); }
        sg->rules = nr;
        sg->cap = cap;
    }
    sg->text += strlen(body);
    sg->rules[sg->n].name = name;
    sg->rules[sg->n].body = body;
    sg->rules[sg->n].ref = NULL;
    return sg->rules[sg->n++].name;
}

static const char *add_rule_s(SchemaGbnf *sg, const char *name, const char *body) {
    char *nm = rule_name(name);
    char *bd = strdup(body);
    return add_rule(sg, nm, bd);
}

/* llama.cpp's PRIMITIVE_RULES and STRING_FORMAT_RULES, with their deps. */
typedef struct { const char *name, *body, *deps[6]; } Builtin;

static const Builtin BUILTINS[] = {
    { "boolean", "(\"true\" | \"false\")", {0} },
    { "decimal-part", "[0-9]{1,16}", {0} },
    { "integral-part", "[0] | [1-9] [0-9]{0,15}", {0} },
    { "number", "(\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)?",
      { "integral-part", "decimal-part" } },
    { "integer", "(\"-\"? integral-part)", { "integral-part" } },
    { "value", "object | array | string | number | boolean | null",
      { "object", "array", "string", "number", "boolean", "null" } },
    { "object", "\"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? space \"}\"",
      { "string", "value" } },
    { "array", "\"[\" space ( value (\",\" space value)* )? space \"]\"", { "value" } },
    { "uuid", "\"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" "
              "[0-9a-fA-F]{12} \"\\\"\"", {0} },
    { "char", "[^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})", {0} },
    { "string", "\"\\\"\" char* \"\\\"\"", { "char" } },
    { "null", "\"null\"", {0} },
    { "date", "[0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )", {0} },
    { "time", "([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? "
              "( \"Z\" | ( \"+\" | \"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )", {0} },
    { "date-time", "date \"T\" time", { "date", "time" } },
    { "date-string", "\"\\\"\" date \"\\\"\"", { "date" } },
    { "time-string", "\"\\\"\" time \"\\\"\"", { "time" } },
    { "date-time-string", "\"\\\"\" date-time \"\\\"\"", { "date-time" } },
};
#define N_BUILTINS ((int)(sizeof(BUILTINS) / sizeof(BUILTINS[0])))

static int is_builtin(const char *name) {
    if (strcmp(name, "root") == 0 || strcmp(name, "space") == 0) return 1;
    for (int i = 0; i < N_BUILTINS; i++) if (strcmp(BUILTINS[i].name, name) == 0) return 1;
    return 0;
}

static const char *add_builtin(SchemaGbnf *sg, const char *name) {
    for (int i = 0; i < N_BUILTINS; i++) {
        const Builtin *b = &BUILTINS[i];
        if (strcmp(b->name, name) != 0) continue;
        if (find_rule(sg, name)) return name;
        const char *r = add_rule_s(sg, name, b->body);
        for (int d = 0; r && d < 6 && b->deps[d]; d++) if (!add_builtin(sg, b->deps[d])) return NULL;
        return r;
    }
    return sg_fail(sg, "internal: no builtin rule %s", name);
}

/* ── Literals ───────────────────────────────────────────────────────────── */

char *schema_gbnf_literal(const char *s, size_t n) {
    Str b = {0};
    str_cat(&b, "\"");
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"') str_cat(&b, "\\\"");
        else if (c == '\\') str_cat(&b, "\\\\");
        else if (c == '\r') str_cat(&b, "\\r");
        else if (c == '\n') str_cat(&b, "\\n");
        else if (c < 0x20 || c == 0x7F) str_fmt(&b, "\\x%02X", c);
        else str_add(&b, (const char *)&c, 1);
    }
    str_cat(&b, "\"");
    return str_take(&b);
}

/* A JSON value (enum / const) as the GBNF literal of its compact text. */
static char *const_literal(const JsonValue *v) {
    char *text = json_value_dump(v);
    if (!text) return NULL;
    char *lit = schema_gbnf_literal(text, strlen(text));
    free(text);
    return lit;
}

/* item{min,max} with an optional separator (llama.cpp build_repetition). */
static void repetition(Str *out, const char *item, int min, int max, const char *sep) {
    int has_max = max >= 0;
    if (max == 0) return;
    if (min == 0 && max == 1) { str_cat(out, item); str_cat(out, "?"); return; }
    if (!sep) {
        str_cat(out, item);
        if (min == 1 && !has_max) str_cat(out, "+");
        else if (min == 0 && !has_max) str_cat(out, "*");
        else if (has_max) str_fmt(out, "{%d,%d}", min, max);
        else str_fmt(out, "{%d,}", min);
        return;
    }
    if (min == 0) str_cat(out, "(");
    str_cat(out, item);
    Str inner = {0};
    str_cat(&inner, "(");
    str_cat(&inner, sep);
    str_cat(&inner, " ");
    str_cat(&inner, item);
    str_cat(&inner, ")");
    if (!inner.oom) {
        int rmin = min == 0 ? 0 : min - 1, rmax = has_max ? max - 1 : -1;
        if (rmax != 0) {
            str_cat(out, " ");
            repetition(out, inner.s, rmin, rmax, NULL);
        }
    } else {
        out->oom = 1;
    }
    free(inner.s);
    if (min == 0) str_cat(out, ")?");
}

/* ── Keywords ───────────────────────────────────────────────────────────── */

static const char *const KNOWN[] = {
    "type", "properties", "required", "additionalProperties", "items", "minItems", "maxItems",
    "enum", "const", "anyOf", "oneOf", "minLength", "maxLength", "format", "$ref", "$defs",
    "definitions", "title", "description", "default", "examples", "$schema", "$id", "$comment",
    "deprecated", "readOnly", "writeOnly",
};

/* The first keyword of the schema object outside the subset, or NULL. */
static const char *unknown_keyword(const JsonValue *s) {
    for (int i = 0; i < s->n; i++) {
        size_t k = 0;
        while (k < sizeof(KNOWN) / sizeof(KNOWN[0]) && strcmp(KNOWN[k], s->keys[i]) != 0) k++;
        if (k == sizeof(KNOWN) / sizeof(KNOWN[0])) return s->keys[i];
    }
    return NULL;
}

/* A non-negative integer keyword (minItems ...), or -1 when absent. */
static int count_kw(SchemaGbnf *sg, const JsonValue *s, const char *kw) {
    const JsonValue *v = json_value_get(s, kw);
    if (!v) return -1;
    char *end = NULL;
    long n = v->type == JV_NUM ? strtol(v->s, &end, 10) : -1;
    if (v->type != JV_NUM || *end || n < 0) { sg_fail(sg, "%s must be a non-negative integer", kw); return -2; }
    if (n > SG_MAX_ITEMS) { sg_fail(sg, "%s above %d is not supported", kw, SG_MAX_ITEMS); return -2; }
    return (int)n;
}

static const char *visit(SchemaGbnf *sg, const JsonValue *s, const JsonValue *root, const char *name);

/* Child rule names: name + "-" + suffix. */
static char *child_name(const char *name, const char *suffix) {
    size_t ln = strlen(name), ls = strlen(suffix);
    if (ln > 96) ln = 96;          /* rule_name keeps 96 bytes; collisions get numbers */
    if (ls > 64) ls = 64;
    char *c = (char *)malloc(ln + ls + 2);
    if (!c) return NULL;
    memcpy(c, name, ln);
    size_t o = ln;
    if (ln) c[o++] = '-';
    memcpy(c + o, suffix, ls);
    c[o + ls] = '\0';
    return c;
}

static const char *visit_child(SchemaGbnf *sg, const JsonValue *s, const JsonValue *root,
                               const char *name, const char *suffix) {
    char *cn = child_name(name, suffix);
    if (!cn) return sg_fail(sg, "out of memory");
    const char *r = visit(sg, s, root, cn);
    free(cn);
    return r;
}

/* "$ref": "#/$defs/X" or "#/definitions/X" in the root document. */
static const char *visit_ref(SchemaGbnf *sg, const JsonValue *s, const JsonValue *root) {
    const JsonValue *ref = json_value_get(s, "$ref");
    if (!ref || ref->type != JV_STR) return sg_fail(sg, "$ref must be a string");
    const char *defs_kw = strncmp(ref->s, "#/$defs/", 8) == 0 ? "$defs"
                        : strncmp(ref->s, "#/definitions/", 14) == 0 ? "definitions" : NULL;
    if (!defs_kw) return sg_fail(sg, "$ref %s is not supported (only #/$defs/... and #/definitions/...)", ref->s);
    const char *key = ref->s + (defs_kw[0] == '$' ? 8 : 14);
    const JsonValue *target = json_value_get(json_value_get(root, defs_kw), key);
    if (!target) return sg_fail(sg, "$ref %s does not resolve", ref->s);
    /* Already done, or in progress (a recursive schema). Looked up by the
     * $ref string: a property path can spell the same rule name. */
    for (int i = 0; i < sg->n; i++)
        if (sg->rules[i].ref && strcmp(sg->rules[i].ref, ref->s) == 0) return sg->rules[i].name;
    char *rn = child_name("ref", key);
    if (!rn) return sg_fail(sg, "out of memory");
    char *esc = rule_name(rn);
    free(rn);
    if (!esc) return sg_fail(sg, "out of memory");
    /* Reserve a rule first so a cycle back to it stops here. Its body is
     * not GBNF and names the $ref, so add_rule never merges it with
     * another rule; it is replaced below. */
    Str ph = {0};
    str_cat(&ph, "$ref ");
    str_cat(&ph, ref->s);
    const char *slot = add_rule(sg, strdup(esc), str_take(&ph));
    if (!slot) { free(esc); return NULL; }
    int idx = sg->n - 1;
    sg->rules[idx].ref = strdup(ref->s);
    if (!sg->rules[idx].ref) { free(esc); return sg_fail(sg, "out of memory"); }
    const char *body_rule = visit(sg, target, root, esc);
    free(esc);
    if (!body_rule) return NULL;
    /* The target came back to this rule without matching anything. */
    if (strcmp(body_rule, sg->rules[idx].name) == 0)
        return sg_fail(sg, "$ref %s refers only to itself", ref->s);
    char *b = strdup(body_rule);
    if (!b) return sg_fail(sg, "out of memory");
    sg->text -= strlen(sg->rules[idx].body);
    free(sg->rules[idx].body);
    sg->rules[idx].body = b;
    sg->text += strlen(b);
    return sg->rules[idx].name;
}

/* llama.cpp _build_object_rule: required properties in order, then the
 * optional ones as chains, each optional suffix a rule of its own. */
static char *object_body(SchemaGbnf *sg, const JsonValue *s, const JsonValue *root, const char *name) {
    const JsonValue *props = json_value_get(s, "properties");
    const JsonValue *req = json_value_get(s, "required");
    if (props && props->type != JV_OBJ) { sg_fail(sg, "properties must be an object"); return NULL; }
    if (req && req->type != JV_ARR) { sg_fail(sg, "required must be an array"); return NULL; }
    int n = props ? props->n : 0;
    const char **kv = (const char **)calloc((size_t)n + 1, sizeof(char *));
    int *is_req = (int *)calloc((size_t)n + 1, sizeof(int));
    Str body = {0};
    if (!kv || !is_req) { free(kv); free(is_req); sg_fail(sg, "out of memory"); return NULL; }
    for (int i = 0; req && i < req->n; i++) {
        int found = 0;
        for (int k = 0; k < n; k++)
            if (json_value_is_str(&req->v[i], props->keys[k])) is_req[k] = found = 1;
        if (!found) { sg_fail(sg, "required names a property that properties does not define"); goto out; }
    }
    for (int k = 0; k < n; k++) {
        const char *vr = visit_child(sg, &props->v[k], root, name, props->keys[k]);
        if (!vr) goto out;
        Str b = {0};
        char *klit_src = NULL;
        JsonValue key = { JV_STR, 0, props->keys[k], strlen(props->keys[k]), 0, NULL, NULL };
        klit_src = const_literal(&key);
        if (!klit_src) { sg_fail(sg, "out of memory"); goto out; }
        str_cat(&b, klit_src);
        free(klit_src);
        str_cat(&b, " space \":\" space ");
        str_cat(&b, vr);
        char *kvn = child_name(name, props->keys[k]);
        char *kvn2 = kvn ? child_name(kvn, "kv") : NULL;
        free(kvn);
        char *bt = str_take(&b);
        kv[k] = kvn2 && bt ? add_rule(sg, rule_name(kvn2), bt) : (free(bt), sg_fail(sg, "out of memory"));
        free(kvn2);
        if (!kv[k]) goto out;
    }
    str_cat(&body, "\"{\" space ");
    int n_req = 0;
    for (int k = 0; k < n; k++) {
        if (!is_req[k]) continue;
        if (n_req++) str_cat(&body, " \",\" space ");
        str_cat(&body, kv[k]);
    }
    int n_opt = n - n_req;
    if (n_opt > 0) {
        str_cat(&body, " (");
        if (n_req) str_cat(&body, " \",\" space ( ");
        /* Optional k: "kv_k rest_k", rest_k ::= ("," kv_j)? rest_j ... for
         * the optional j after k (llama.cpp get_recursive_refs). */
        int first = 1;
        for (int k = 0; k < n; k++) {
            if (is_req[k]) continue;
            if (!first) str_cat(&body, " | ");
            first = 0;
            str_cat(&body, kv[k]);
            Str rest = {0};
            for (int j = k + 1; j < n; j++)
                if (!is_req[j]) { str_cat(&rest, "( \",\" space "); str_cat(&rest, kv[j]); str_cat(&rest, " )? "); }
            if (rest.n) {
                char *rn = child_name(name, props->keys[k]);
                char *rn2 = rn ? child_name(rn, "rest") : NULL;
                free(rn);
                char *rb = str_take(&rest);
                const char *r = rn2 && rb ? add_rule(sg, rule_name(rn2), rb) : (free(rb), sg_fail(sg, "out of memory"));
                free(rn2);
                if (!r) goto out;
                str_cat(&body, " ");
                str_cat(&body, r);
            } else {
                free(rest.s);
            }
        }
        if (n_req) str_cat(&body, " )");
        str_cat(&body, " )?");
    }
    str_cat(&body, " space \"}\"");
out:
    free(kv);
    free(is_req);
    if (sg->failed) { free(body.s); return NULL; }
    char *r = str_take(&body);
    if (!r) sg_fail(sg, "out of memory");
    return r;
}

/* A builtin rule for a schema: the builtin itself, except at the top,
 * where root names it (llama.cpp _visit_primitive). */
static const char *primitive(SchemaGbnf *sg, const char *rname, const char *type) {
    const char *b = add_builtin(sg, type);
    if (!b || strcmp(rname, "root") != 0) return b;
    return add_rule_s(sg, "root", type);
}

static int ap_allows_more(const JsonValue *s) {
    const JsonValue *ap = json_value_get(s, "additionalProperties");
    return !ap || !(ap->type == JV_BOOL && !ap->b);
}

static const char *visit_object(SchemaGbnf *sg, const JsonValue *s, const JsonValue *root,
                                const char *name, const char *rname) {
    const JsonValue *props = json_value_get(s, "properties");
    const JsonValue *ap = json_value_get(s, "additionalProperties");
    if (ap && ap->type != JV_BOOL && ap->type != JV_OBJ)
        return sg_fail(sg, "additionalProperties must be a boolean or a schema");
    if (!props || props->n == 0) {
        if (!ap_allows_more(s)) return add_rule_s(sg, rname, "\"{\" space \"}\"");
        if (!ap || ap->type == JV_BOOL || ap->n == 0) return primitive(sg, rname, "object");
        /* A map: string keys, values of the additionalProperties schema. */
        const char *vr = visit_child(sg, ap, root, name, "additional-value");
        if (!vr || !add_builtin(sg, "string")) return NULL;
        Str b = {0};
        str_cat(&b, "\"{\" space ( string \":\" space ");
        str_cat(&b, vr);
        str_cat(&b, " (\",\" space string \":\" space ");
        str_cat(&b, vr);
        str_cat(&b, ")* )? space \"}\"");
        char *bt = str_take(&b);
        return add_rule(sg, rule_name(rname), bt);
    }
    char *body = object_body(sg, s, root, name);
    if (!body) return NULL;
    return add_rule(sg, rule_name(rname), body);
}

static const char *visit_array(SchemaGbnf *sg, const JsonValue *s, const JsonValue *root,
                               const char *name, const char *rname) {
    const JsonValue *items = json_value_get(s, "items");
    int min = count_kw(sg, s, "minItems"), max = count_kw(sg, s, "maxItems");
    if (min < -1 || max < -1) return NULL;
    if (min < 0) min = 0;
    if (max >= 0 && max < min) return sg_fail(sg, "maxItems is less than minItems");
    if (items && items->type != JV_OBJ && items->type != JV_BOOL)
        return sg_fail(sg, "items must be a schema (tuple items are not supported)");
    if ((!items || items->type == JV_BOOL || items->n == 0) && min == 0 && max < 0)
        return primitive(sg, rname, "array");
    const char *ir;
    if (!items || items->type == JV_BOOL || items->n == 0) ir = add_builtin(sg, "value");
    else ir = visit_child(sg, items, root, name, "item");
    if (!ir) return NULL;
    Str b = {0};
    str_cat(&b, "\"[\" space ");
    repetition(&b, ir, min, max, "\",\" space");
    str_cat(&b, " space \"]\"");
    return add_rule(sg, rule_name(rname), str_take(&b));
}

static const char *visit_string(SchemaGbnf *sg, const JsonValue *s, const char *rname) {
    const JsonValue *fmt = json_value_get(s, "format");
    if (fmt) {
        if (fmt->type != JV_STR) return sg_fail(sg, "format must be a string");
        const char *prim = strcmp(fmt->s, "uuid") == 0 ? "uuid" : strcmp(fmt->s, "date") == 0 ? "date-string"
                         : strcmp(fmt->s, "time") == 0 ? "time-string"
                         : strcmp(fmt->s, "date-time") == 0 ? "date-time-string" : NULL;
        if (!prim) return sg_fail(sg, "format %s is not supported", fmt->s);
        return primitive(sg, rname, prim);
    }
    int min = count_kw(sg, s, "minLength"), max = count_kw(sg, s, "maxLength");
    if (min < -1 || max < -1) return NULL;
    if (min <= 0 && max < 0) return primitive(sg, rname, "string");
    if (min < 0) min = 0;
    if (max >= 0 && max < min) return sg_fail(sg, "maxLength is less than minLength");
    if (!add_builtin(sg, "char")) return NULL;
    Str b = {0};
    str_cat(&b, "\"\\\"\" ");
    repetition(&b, "char", min, max, NULL);
    str_cat(&b, " \"\\\"\"");
    return add_rule(sg, rule_name(rname), str_take(&b));
}

/* One "type" name. */
static const char *visit_type(SchemaGbnf *sg, const JsonValue *s, const JsonValue *root,
                              const char *name, const char *rname, const char *type) {
    if (strcmp(type, "object") == 0) return visit_object(sg, s, root, name, rname);
    if (strcmp(type, "array") == 0) return visit_array(sg, s, root, name, rname);
    if (strcmp(type, "string") == 0) return visit_string(sg, s, rname);
    if (strcmp(type, "number") == 0 || strcmp(type, "integer") == 0 || strcmp(type, "boolean") == 0 ||
        strcmp(type, "null") == 0)
        return primitive(sg, rname, type);
    return sg_fail(sg, "type %s is not supported", type);
}

/* anyOf / oneOf, a type list, or an enum: alternatives joined by " | ". */
static const char *visit_union(SchemaGbnf *sg, const JsonValue *s, const JsonValue *root,
                               const char *name, const char *rname, const JsonValue *alts, const char *kw) {
    if (alts->type != JV_ARR || alts->n == 0) return sg_fail(sg, "%s must be a non-empty array", kw);
    Str b = {0};
    for (int i = 0; i < alts->n && !sg->failed; i++) {
        char suffix[32];
        snprintf(suffix, sizeof(suffix), "%s%d", name[0] ? "" : "alternative-", i);
        const char *r = NULL;
        if (strcmp(kw, "type") == 0) {
            if (alts->v[i].type != JV_STR) return sg_fail(sg, "type must be a string or strings");
            char *cn = child_name(name, alts->v[i].s);
            char rn[192];
            if (cn) snprintf(rn, sizeof(rn), "%s%s", cn, is_builtin(cn) ? "-" : "");
            r = cn ? visit_type(sg, s, root, cn, rn, alts->v[i].s) : sg_fail(sg, "out of memory");
            free(cn);
        } else {
            r = visit_child(sg, &alts->v[i], root, name, suffix);
        }
        if (!r) { free(b.s); return NULL; }
        if (i) str_cat(&b, " | ");
        str_cat(&b, r);
    }
    return add_rule(sg, rule_name(rname), str_take(&b));
}

static const char *visit(SchemaGbnf *sg, const JsonValue *s, const JsonValue *root, const char *name) {
    if (sg->failed) return NULL;
    /* llama.cpp: a builtin's name (or root) for a nested schema gets "-". */
    char rname[160];
    snprintf(rname, sizeof(rname), "%s%s", name[0] ? name : "root", name[0] && is_builtin(name) ? "-" : "");
    if (s->type == JV_BOOL) {
        if (!s->b) return sg_fail(sg, "schema false matches nothing");
        return primitive(sg, rname, "value");
    }
    if (s->type != JV_OBJ) return sg_fail(sg, "a schema must be an object or a boolean");
    const char *bad = unknown_keyword(s);
    if (bad) return sg_fail(sg, "JSON schema keyword '%s' is not supported", bad);
    if (++sg->depth > SG_MAX_DEPTH) return sg_fail(sg, "schema is nested more than %d deep", SG_MAX_DEPTH);
    const char *r = NULL;
    const JsonValue *v;
    if (json_value_get(s, "$ref")) {
        r = visit_ref(sg, s, root);
    } else if ((v = json_value_get(s, "anyOf")) || (v = json_value_get(s, "oneOf"))) {
        r = visit_union(sg, s, root, name, rname, v, json_value_get(s, "anyOf") ? "anyOf" : "oneOf");
    } else if ((v = json_value_get(s, "const"))) {
        char *lit = const_literal(v);
        Str b = {0};
        if (lit) str_cat(&b, lit);
        free(lit);
        r = lit ? add_rule(sg, rule_name(rname), str_take(&b)) : sg_fail(sg, "out of memory");
    } else if ((v = json_value_get(s, "enum"))) {
        if (v->type != JV_ARR || v->n == 0) { sg->depth--; return sg_fail(sg, "enum must be a non-empty array"); }
        Str b = {0};
        str_cat(&b, "(");
        for (int i = 0; i < v->n; i++) {
            char *lit = const_literal(&v->v[i]);
            if (!lit) { b.oom = 1; break; }
            if (i) str_cat(&b, " | ");
            str_cat(&b, lit);
            free(lit);
        }
        str_cat(&b, ")");
        r = add_rule(sg, rule_name(rname), str_take(&b));
    } else if ((v = json_value_get(s, "type"))) {
        if (v->type == JV_ARR) r = visit_union(sg, s, root, name, rname, v, "type");
        else if (v->type == JV_STR) r = visit_type(sg, s, root, name, rname, v->s);
        else r = sg_fail(sg, "type must be a string or strings");
    } else if (json_value_get(s, "properties") || json_value_get(s, "additionalProperties")) {
        r = visit_object(sg, s, root, name, rname);
    } else if (json_value_get(s, "items")) {
        r = visit_array(sg, s, root, name, rname);
    } else {
        r = primitive(sg, rname, "value");
    }
    sg->depth--;
    return r;
}

/* ── Public API ─────────────────────────────────────────────────────────── */

SchemaGbnf *schema_gbnf_new(void) {
    SchemaGbnf *sg = (SchemaGbnf *)calloc(1, sizeof(*sg));
    if (sg && !add_rule_s(sg, "space", "| \" \" | \"\\n\"{1,2} [ \\t]{0,20}")) {
        schema_gbnf_free(sg);
        return NULL;
    }
    return sg;
}

void schema_gbnf_free(SchemaGbnf *sg) {
    if (!sg) return;
    for (int i = 0; i < sg->n; i++) {
        free(sg->rules[i].name);
        free(sg->rules[i].body);
        free(sg->rules[i].ref);
    }
    free(sg->rules);
    free(sg);
}

const char *schema_gbnf_add(SchemaGbnf *sg, const JsonValue *schema, const JsonValue *root, const char *name) {
    return visit(sg, schema, root ? root : schema, name ? name : "");
}

int schema_gbnf_rule(SchemaGbnf *sg, const char *name, const char *body) {
    char *nm = strdup(name), *bd = strdup(body);
    const char *r = add_rule(sg, nm, bd);
    return r && strcmp(r, name) == 0 ? 0 : (sg_fail(sg, "rule %s already exists", name), -1);
}

char *schema_gbnf_text(SchemaGbnf *sg) {
    if (sg->failed) return NULL;
    Str b = {0};
    for (int i = 0; i < sg->n; i++) {
        str_cat(&b, sg->rules[i].name);
        str_cat(&b, " ::= ");
        str_cat(&b, sg->rules[i].body);
        str_cat(&b, "\n");
    }
    char *t = str_take(&b);
    if (!t) sg_fail(sg, "out of memory");
    return t;
}

const char *schema_gbnf_error(const SchemaGbnf *sg) {
    return sg->failed ? sg->error : "";
}

char *json_schema_to_gbnf(const JsonValue *schema, char *err, size_t err_size) {
    if (err && err_size) err[0] = '\0';
    char path[160];
    if (json_value_bad_utf8(schema, path, sizeof(path))) {
        if (err && err_size)
            snprintf(err, err_size, "the schema's string at %s is not UTF-8", path[0] ? path : "/");
        return NULL;
    }
    SchemaGbnf *sg = schema_gbnf_new();
    if (!sg) { if (err && err_size) snprintf(err, err_size, "out of memory"); return NULL; }
    const char *r = schema_gbnf_add(sg, schema, schema, "");
    /* The top-level schema's rule is "root" unless it resolved to another
     * (a bare $ref): then root names it. */
    if (r && strcmp(r, "root") != 0) schema_gbnf_rule(sg, "root", r);
    char *text = r ? schema_gbnf_text(sg) : NULL;
    if (!text && err && err_size) snprintf(err, err_size, "%s", schema_gbnf_error(sg));
    schema_gbnf_free(sg);
    return text;
}
