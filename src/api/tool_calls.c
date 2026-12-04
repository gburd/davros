/*
 * api/tool_calls.c — see api/tool_calls.h.
 *
 * Formats as llama.cpp's common/chat.cpp (7d7f028) and its test-chat.cpp
 * cases parse them, and as the families' templates in
 * models/templates/ write them back.
 */
#include "api/tool_calls.h"
#include "api/json_schema.h"
#include "api/json_value.h"
#include "api/json_write.h"
#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_err(char *err, size_t err_size, const char *fmt, ...) {
    if (!err || !err_size) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_size, fmt, ap);
    va_end(ap);
}

/* ── Formats ────────────────────────────────────────────────────────────── */

ToolFormat tool_format_detect(const char *tmpl, const Tokenizer *tok) {
    if (tmpl && strstr(tmpl, "<|tool_call>")) return TOOL_FMT_GEMMA4;
    if (tmpl && strstr(tmpl, "<tool_call>")) return TOOL_FMT_HERMES;
    if (tmpl && strstr(tmpl, "[TOOL_CALLS]"))
        return strstr(tmpl, "[ARGS]") ? TOOL_FMT_MISTRAL_ARGS : TOOL_FMT_MISTRAL;
    if (tmpl && (strstr(tmpl, "<|python_tag|>") || strstr(tmpl, "\"parameters\": ") ||
                 strstr(tmpl, "<|start_header_id|>")))
        return TOOL_FMT_LLAMA3;
    if (tok && tokenizer_find_id(tok, "[TOOL_CALLS]") >= 0) return TOOL_FMT_MISTRAL;
    if (tok && tokenizer_find_id(tok, "<|python_tag|>") >= 0) return TOOL_FMT_LLAMA3;
    return TOOL_FMT_HERMES;
}

int tool_template_reads_tools(const char *tmpl) {
    for (const char *p = tmpl ? strstr(tmpl, "tools") : NULL; p; p = strstr(p + 1, "tools")) {
        int word_start = p == tmpl || !(isalnum((unsigned char)p[-1]) || p[-1] == '_');
        int word_end = !(isalnum((unsigned char)p[5]) || p[5] == '_');
        if (word_start && word_end) return 1;
    }
    return 0;
}

const char *tool_format_name(ToolFormat f) {
    switch (f) {
    case TOOL_FMT_LLAMA3:       return "llama3";
    case TOOL_FMT_MISTRAL:      return "mistral";
    case TOOL_FMT_MISTRAL_ARGS: return "mistral-args";
    case TOOL_FMT_GEMMA4:       return "gemma4";
    case TOOL_FMT_HERMES:
    default:                    return "hermes";
    }
}

/* ── Request side ───────────────────────────────────────────────────────── */

static int valid_name(const JsonValue *v) {
    if (!v || v->type != JV_STR || v->len < 1 || v->len > TOOL_MAX_NAME) return 0;
    for (size_t i = 0; i < v->len; i++) {
        char c = v->s[i];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
              c == '-' || c == '.'))
            return 0;
    }
    return 1;
}

char *tools_normalize(const char *tools_json, int legacy, char *err, size_t err_size) {
    char jerr[128];
    JsonValue *t = json_value_parse(tools_json, strlen(tools_json), NULL, jerr, sizeof(jerr));
    if (!t) { set_err(err, err_size, "tools is not valid JSON (%s)", jerr); return NULL; }
    char *out = NULL;
    JsonBuf jb;
    jb_init(&jb);
    if (t->type != JV_ARR || t->n > TOOL_MAX_TOOLS) {
        set_err(err, err_size, "%s must be an array of at most %d tools", legacy ? "functions" : "tools",
                TOOL_MAX_TOOLS);
        goto done;
    }
    jb_raw(&jb, "[");
    for (int i = 0; i < t->n; i++) {
        const JsonValue *fn = legacy ? &t->v[i] : json_value_get(&t->v[i], "function");
        if (!legacy && !json_value_is_str(json_value_get(&t->v[i], "type"), "function")) {
            set_err(err, err_size, "tools[%d].type must be \"function\"", i);
            goto done;
        }
        const JsonValue *name = json_value_get(fn, "name");
        if (!fn || fn->type != JV_OBJ || !valid_name(name)) {
            set_err(err, err_size, "tools[%d] needs a function name of 1..64 letters, digits, '_', '-' or '.'", i);
            goto done;
        }
        for (int k = 0; k < i; k++) {
            const JsonValue *fk = legacy ? &t->v[k] : json_value_get(&t->v[k], "function");
            if (json_value_is_str(json_value_get(fk, "name"), name->s)) {
                set_err(err, err_size, "two tools are called %s", name->s);
                goto done;
            }
        }
        const JsonValue *params = json_value_get(fn, "parameters");
        if (params && params->type != JV_OBJ) {
            set_err(err, err_size, "tools[%d].function.parameters must be a JSON schema object", i);
            goto done;
        }
        if (i) jb_raw(&jb, ",");
        jb_raw(&jb, "{\"type\":\"function\",\"function\":");
        char *f = json_value_dump(fn);
        if (!f) { set_err(err, err_size, "out of memory"); goto done; }
        jb_raw(&jb, f);
        free(f);
        jb_raw(&jb, "}");
    }
    jb_raw(&jb, "]");
    out = jb_finish(&jb);
    if (!out) set_err(err, err_size, "out of memory");
    jb.buf = NULL;
done:
    jb_free(&jb);
    json_value_free(t);
    return out;
}

int tools_have(const char *tools_json, const char *name) {
    JsonValue *t = json_value_parse(tools_json, strlen(tools_json), NULL, NULL, 0);
    int found = 0;
    for (int i = 0; t && t->type == JV_ARR && i < t->n && !found; i++)
        found = json_value_is_str(json_value_get(json_value_get(&t->v[i], "function"), "name"), name);
    json_value_free(t);
    return found;
}

char *tool_messages_json(const char *messages_json, const char *system_prompt, char *err, size_t err_size) {
    char jerr[128];
    JsonValue *m = json_value_parse(messages_json, strlen(messages_json), NULL, jerr, sizeof(jerr));
    if (!m || m->type != JV_ARR) {
        set_err(err, err_size, "messages must be an array (%s)", m ? "not an array" : jerr);
        json_value_free(m);
        return NULL;
    }
    /* Arguments sent as JSON text become the value (the templates tojson
     * them); text that is not JSON stays a string. A tool_calls the
     * template could not render is refused here, by name. */
    for (int i = 0; i < m->n; i++) {
        JsonValue *tc = (JsonValue *)json_value_get(&m->v[i], "tool_calls");
        if (tc && tc->type != JV_NULL && tc->type != JV_ARR) {
            set_err(err, err_size, "messages[%d].tool_calls must be an array", i);
            json_value_free(m);
            return NULL;
        }
        for (int k = 0; tc && tc->type == JV_ARR && k < tc->n; k++) {
            JsonValue *fn = (JsonValue *)json_value_get(&tc->v[k], "function");
            const JsonValue *name = json_value_get(fn, "name");
            if (!name || name->type != JV_STR || name->len == 0) {
                set_err(err, err_size, "messages[%d].tool_calls[%d] needs function.name", i, k);
                json_value_free(m);
                return NULL;
            }
            JsonValue *args = (JsonValue *)json_value_get(fn, "arguments");
            if (!args || args->type != JV_STR) continue;
            JsonValue *parsed = json_value_parse(args->s, args->len, NULL, NULL, 0);
            if (!parsed) continue;
            free(args->s);
            *args = *parsed;
            free(parsed);
        }
    }
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "[");
    int has_system = m->n > 0 && json_value_is_str(json_value_get(&m->v[0], "role"), "system");
    int first = 1;
    if (system_prompt && system_prompt[0] && !has_system) {
        jb_raw(&jb, "{\"role\":\"system\",\"content\":");
        jb_str(&jb, system_prompt);
        jb_raw(&jb, "}");
        first = 0;
    }
    for (int i = 0; i < m->n; i++) {
        char *one = json_value_dump(&m->v[i]);
        if (!one) { jb.err = 1; break; }
        if (!first) jb_raw(&jb, ",");
        first = 0;
        jb_raw(&jb, one);
        free(one);
    }
    jb_raw(&jb, "]");
    json_value_free(m);
    char *out = jb_finish(&jb);
    if (!out) set_err(err, err_size, "out of memory");
    return out;
}

/* ── Grammars for tool_choice required / named ──────────────────────────── */

/* Gemma 4's argument syntax (llama.cpp's gemma4-* rules): a dict of bare
 * keys, strings between <|"|> marks, JSON numbers, true, false, null, and
 * nested dicts and arrays. Returns 0, or -1 with the grammar's error. */
static int gemma4_value_rules(SchemaGbnf *sg) {
    static const char *const rules[][2] = {
        { "g4-string", "\"<|\\\"|>\" ([^<] | \"<\" [^|] | \"<|\" [^\\\"])* \"<|\\\"|>\"" },
        { "g4-number", "\"-\"? [0-9]+ (\".\" [0-9]+)? ([eE] [-+]? [0-9]+)?" },
        { "g4-value",
          "g4-string | g4-dict | g4-array | g4-number | \"true\" | \"false\" | \"null\"" },
        { "g4-kv", "[^:}<,]+ \":\" g4-value" },
        { "g4-dict", "\"{\" (g4-kv (\",\" g4-kv)*)? \"}\"" },
        { "g4-array", "\"[\" (g4-value (\",\" g4-value)*)? \"]\"" },
    };
    for (size_t i = 0; i < sizeof(rules) / sizeof(rules[0]); i++)
        if (schema_gbnf_rule(sg, rules[i][0], rules[i][1]) != 0) return -1;
    return 0;
}

/* A Gemma 4 call's arguments for a tool's parameters schema: a dict that
 * holds each top-level "required" key, in the sorted order the template
 * writes keys (dictsort), with any other keys around them. Returns 0, or
 * -1 for more than 32 required keys or out of memory.
 * shortcut: values are any Gemma value, not the schema's types (llama.cpp's
 * gemma4.cpp constrains none of them); map types onto g4-value when a model
 * is seen to call with wrongly typed arguments. */
static int gemma4_args(JsonBuf *body, const JsonValue *params) {
    const JsonValue *req = json_value_get(params, "required");
    const char *keys[32];
    int n = 0;
    for (int k = 0; req && req->type == JV_ARR && k < req->n; k++) {
        if (req->v[k].type != JV_STR) continue;
        if (n == 32) return -1;
        keys[n++] = req->v[k].s;
    }
    if (n == 0) {
        jb_raw(body, " g4-dict");
        return 0;
    }
    for (int a = 1; a < n; a++)
        for (int b = a; b > 0 && strcmp(keys[b - 1], keys[b]) > 0; b--) {
            const char *t = keys[b];
            keys[b] = keys[b - 1];
            keys[b - 1] = t;
        }
    jb_raw(body, " \"{\" (g4-kv \",\")*");
    for (int k = 0; k < n; k++) {
        char *lit = schema_gbnf_literal(keys[k], strlen(keys[k]));
        if (!lit) return -1;
        jb_raw(body, k ? " \",\" (g4-kv \",\")* " : " ");
        jb_raw(body, lit);
        jb_raw(body, " \":\" g4-value");
        free(lit);
    }
    jb_raw(body, " (\",\" g4-kv)* \"}\"");
    return 0;
}

/* One alternative per tool: the call in the format's JSON shape, the
 * arguments constrained by the tool's parameters schema; root repeats it
 * the way the format writes several calls. */
char *tool_grammar(ToolFormat f, const char *tools_json, const char *only, int parallel, int think,
                   char *err, size_t err_size) {
    JsonValue *t = json_value_parse(tools_json, strlen(tools_json), NULL, NULL, 0);
    SchemaGbnf *sg = t ? schema_gbnf_new() : NULL;
    char *text = NULL;
    JsonBuf alts;
    jb_init(&alts);
    if (!sg) { set_err(err, err_size, "out of memory"); goto done; }
    int n_alt = 0;
    for (int i = 0; i < t->n; i++) {
        const JsonValue *fn = json_value_get(&t->v[i], "function");
        const JsonValue *name = json_value_get(fn, "name");
        if (only && !json_value_is_str(name, only)) continue;
        const JsonValue *params = json_value_get(fn, "parameters");
        static const JsonValue any_object = { JV_OBJ, 0, NULL, 0, 0, NULL, NULL };
        char rn[96];
        snprintf(rn, sizeof(rn), "tool-%d-args", i);
        const char *args = schema_gbnf_add(sg, params ? params : &any_object, params ? params : &any_object, rn);
        if (!args) { set_err(err, err_size, "tools[%d].function.parameters: %s", i, schema_gbnf_error(sg)); goto done; }
        char *nlit = NULL;
        {
            JsonValue key = { JV_STR, 0, name->s, name->len, 0, NULL, NULL };
            char *q = json_value_dump(&key);
            nlit = q ? schema_gbnf_literal(q, strlen(q)) : NULL;
            free(q);
        }
        char *plain = nlit ? schema_gbnf_literal(name->s, name->len) : NULL;
        if (!nlit || !plain) { free(nlit); free(plain); set_err(err, err_size, "out of memory"); goto done; }
        JsonBuf body;
        jb_init(&body);
        switch (f) {
        case TOOL_FMT_LLAMA3:
            jb_raw(&body, "\"{\" space \"\\\"name\\\"\" space \":\" space "); jb_raw(&body, nlit);
            jb_raw(&body, " space \",\" space \"\\\"parameters\\\"\" space \":\" space "); jb_raw(&body, args);
            jb_raw(&body, " space \"}\"");
            break;
        case TOOL_FMT_MISTRAL_ARGS:
            jb_raw(&body, "\"[TOOL_CALLS]\" "); jb_raw(&body, plain); jb_raw(&body, " \"[ARGS]\" "); jb_raw(&body, args);
            break;
        case TOOL_FMT_GEMMA4:
            jb_raw(&body, "\"<|tool_call>call:\" "); jb_raw(&body, plain);
            if (gemma4_args(&body, params) != 0) {
                free(nlit);
                free(plain);
                jb_free(&body);
                set_err(err, err_size,
                        "tools[%d].function.parameters: over 32 required keys or no memory", i);
                goto done;
            }
            jb_raw(&body, " \"<tool_call|>\"");
            break;
        case TOOL_FMT_MISTRAL:
        case TOOL_FMT_HERMES:
        default:
            jb_raw(&body, "\"{\" space \"\\\"name\\\"\" space \":\" space "); jb_raw(&body, nlit);
            jb_raw(&body, " space \",\" space \"\\\"arguments\\\"\" space \":\" space "); jb_raw(&body, args);
            jb_raw(&body, " space \"}\"");
            break;
        }
        free(nlit);
        free(plain);
        char *b = jb_finish(&body);
        snprintf(rn, sizeof(rn), "tool-%d", i);
        if (!b || schema_gbnf_rule(sg, rn, b) != 0) {
            free(b);
            set_err(err, err_size, "%s", b ? schema_gbnf_error(sg) : "out of memory");
            goto done;
        }
        free(b);
        if (n_alt++) jb_raw(&alts, " | ");
        jb_raw(&alts, rn);
    }
    if (n_alt == 0) {
        if (only) set_err(err, err_size, "no tool called %s", only);
        else set_err(err, err_size, "no tools");
        goto done;
    }
    char *a = jb_finish(&alts);
    alts.buf = NULL;
    if (!a || schema_gbnf_rule(sg, "tool-call", a) != 0) { free(a); set_err(err, err_size, "out of memory"); goto done; }
    free(a);
    const char *root;
    switch (f) {
    case TOOL_FMT_LLAMA3:
        root = "tool-call";
        break;
    case TOOL_FMT_MISTRAL:
        root = parallel ? "\"[TOOL_CALLS]\" \"[\" space tool-call (\",\" space tool-call)* space \"]\""
                        : "\"[TOOL_CALLS]\" \"[\" space tool-call space \"]\"";
        break;
    case TOOL_FMT_MISTRAL_ARGS:
        root = parallel ? "tool-call+" : "tool-call";
        break;
    case TOOL_FMT_GEMMA4:
        root = parallel ? "tool-call+" : "tool-call";
        if (gemma4_value_rules(sg) != 0) {
            set_err(err, err_size, "%s", schema_gbnf_error(sg));
            goto done;
        }
        break;
    case TOOL_FMT_HERMES:
    default:
        root = parallel ? "hermes-call (\"\\n\" hermes-call)*" : "hermes-call";
        if (schema_gbnf_rule(sg, "hermes-call", "\"<tool_call>\\n\" tool-call \"\\n</tool_call>\"") != 0) {
            set_err(err, err_size, "out of memory");
            goto done;
        }
        break;
    }
    /* "</" inside the reasoning only as its end, so the block is unambiguous;
     * Gemma 4's block ends at its first "<channel|>". */
    char root_buf[256];
    if (think) {
        const char *block = f == TOOL_FMT_GEMMA4
            ? "\"<|channel>thought\" ([^<] | \"<\" [^c])* \"<channel|>\""
            : "\"<think>\" ([^<] | \"<\" [^/])* \"</think>\" space";
        if (schema_gbnf_rule(sg, "think", block) != 0) {
            set_err(err, err_size, "%s", schema_gbnf_error(sg));
            goto done;
        }
        snprintf(root_buf, sizeof(root_buf), "think? (%s)", root);
        root = root_buf;
    }
    if (schema_gbnf_rule(sg, "root", root) != 0) { set_err(err, err_size, "%s", schema_gbnf_error(sg)); goto done; }
    text = schema_gbnf_text(sg);
    if (!text) set_err(err, err_size, "%s", schema_gbnf_error(sg));
done:
    jb_free(&alts);
    schema_gbnf_free(sg);
    json_value_free(t);
    return text;
}

/* ── Response side: splitting the reply ─────────────────────────────────── */

/* Where the stream is. */
enum {
    TS_TEXT = 0,     /* content; watching for the start of a call */
    TS_CALL,         /* inside a call (buf holds it from its marker) */
    TS_DONE          /* Llama 3: the reply was not a call; everything is content */
};

static void put_content(ToolStream *ts, const char *s, size_t n) {
    if (ts->oom || n == 0) return;
    if (ts->clen + n + 1 > ts->ccap) {
        size_t cap = ts->ccap ? ts->ccap * 2 : 256;
        while (cap < ts->clen + n + 1) cap *= 2;
        char *nc = (char *)realloc(ts->content, cap);
        if (!nc) { ts->oom = 1; return; }
        ts->content = nc;
        ts->ccap = cap;
    }
    memcpy(ts->content + ts->clen, s, n);
    ts->clen += n;
    ts->content[ts->clen] = '\0';
}

/* Drops the first n bytes of buf. */
static void buf_drop(ToolStream *ts, size_t n) {
    memmove(ts->buf, ts->buf + n, ts->len - n);
    ts->len -= n;
    ts->buf[ts->len] = '\0';
}

/* A call id: "call" + no, 9 alphanumerics in all (Mistral's templates refuse
 * any other length; the others take any string). */
static char *new_id(ToolStream *ts) {
    static const char al[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    char id[10];
    unsigned long long x = ts->seed + 0x9E3779B97F4A7C15ull * (unsigned long long)(ts->n_calls + 1);
    for (int i = 0; i < 9; i++) {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33;
        id[i] = al[x % 62];
    }
    id[9] = '\0';
    return strdup(id);
}

static int add_call(ToolStream *ts, const char *name, size_t nlen, const JsonValue *args, const char *id) {
    if (ts->n_calls >= TOOL_MAX_CALLS) return 1;   /* shortcut: calls past 64 are dropped, raise TOOL_MAX_CALLS if seen */
    ToolCall *c = &ts->calls[ts->n_calls];
    c->name = (char *)malloc(nlen + 1);
    c->arguments = args ? json_value_dump(args) : strdup("{}");
    c->id = id && id[0] ? strdup(id) : new_id(ts);
    if (!c->name || !c->arguments || !c->id) {
        free(c->name); free(c->arguments); free(c->id);
        memset(c, 0, sizeof(*c));
        ts->oom = 1;
        return 0;
    }
    memcpy(c->name, name, nlen);
    c->name[nlen] = '\0';
    ts->n_calls++;
    return 1;
}

/* {"name": N, "arguments"|"parameters": {...}} (Llama 3's optional "type"
 * ignored); arguments sent as a JSON string are parsed. Returns 1 and adds
 * the call, 0 when obj is not a call. */
static int add_call_object(ToolStream *ts, const JsonValue *obj) {
    const JsonValue *name = json_value_get(obj, "name");
    /* Llama 3.2 1B writes {"type": "function", "function": N, "parameters":
     * ...} (seen 2026-11-16 on Llama-3.2-1B-Instruct Q8_0). */
    if (!name && ts->fmt == TOOL_FMT_LLAMA3) name = json_value_get(obj, "function");
    const JsonValue *args = json_value_get(obj, "arguments");
    if (!args) args = json_value_get(obj, "parameters");
    if (!name || name->type != JV_STR || name->len == 0 || (args && args->type != JV_OBJ && args->type != JV_STR))
        return 0;
    JsonValue *parsed = NULL;
    if (args && args->type == JV_STR) {
        parsed = json_value_parse(args->s, args->len, NULL, NULL, 0);
        if (!parsed || parsed->type != JV_OBJ) { json_value_free(parsed); return 0; }
        args = parsed;
    }
    const JsonValue *id = json_value_get(obj, "id");
    int ok = add_call(ts, name->s, name->len, args, id && id->type == JV_STR ? id->s : NULL);
    json_value_free(parsed);
    return ok;
}

/* <|python_tag|>name.call(k="v", k2=1): a Llama 3 built-in tool. */
static int add_python_call(ToolStream *ts, const char *s, size_t n) {
    const char *dot = memchr(s, '.', n);
    if (!dot || (size_t)(s + n - dot) < 6 || strncmp(dot, ".call(", 6) != 0 || s[n - 1] != ')') return 0;
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{");
    const char *p = dot + 6, *e = s + n - 1;
    int first = 1;
    while (p < e) {
        while (p < e && (*p == ' ' || *p == ',')) p++;
        const char *k = p;
        while (p < e && *p != '=') p++;
        if (p >= e) break;
        char key[64];
        size_t kl = (size_t)(p - k) < sizeof(key) - 1 ? (size_t)(p - k) : sizeof(key) - 1;
        memcpy(key, k, kl);
        key[kl] = '\0';
        p++;
        if (!first) jb_raw(&jb, ",");
        first = 0;
        jb_key(&jb, key);
        if (p < e && *p == '"') {
            const char *v = ++p;
            while (p < e && *p != '"') p++;
            char *sv = (char *)malloc((size_t)(p - v) + 1);
            if (sv) { memcpy(sv, v, (size_t)(p - v)); sv[p - v] = '\0'; jb_str(&jb, sv); free(sv); }
            if (p < e) p++;
        } else {
            const char *v = p;
            while (p < e && *p != ',') p++;
            char lit[64];
            size_t vl = (size_t)(p - v) < sizeof(lit) - 1 ? (size_t)(p - v) : sizeof(lit) - 1;
            memcpy(lit, v, vl);
            lit[vl] = '\0';
            JsonValue *num = json_value_parse(lit, vl, NULL, NULL, 0);
            if (num) jb_raw(&jb, lit); else jb_str(&jb, lit);
            json_value_free(num);
        }
    }
    jb_raw(&jb, "}");
    char *args_text = jb_finish(&jb);
    JsonValue *args = args_text ? json_value_parse(args_text, strlen(args_text), NULL, NULL, 0) : NULL;
    int ok = args && add_call(ts, s, (size_t)(dot - s), args, NULL);
    json_value_free(args);
    free(args_text);
    return ok;
}

static const char *const HERMES_OPEN = "<tool_call>";
static const char *const HERMES_CLOSE = "</tool_call>";
static const char *const PY_TAG = "<|python_tag|>";
static const char *const MS_TAG = "[TOOL_CALLS]";

/* The length of the longest tail of buf that is a proper prefix of
 * marker (content held back in case the marker is being written). */
static size_t partial_tail(const char *buf, size_t len, const char *marker) {
    size_t m = strlen(marker);
    for (size_t k = m - 1; k > 0; k--)
        if (k <= len && memcmp(buf + len - k, marker, k) == 0) return k;
    return 0;
}

static void skip_ws(const char **p, const char *e) {
    while (*p < e && (**p == ' ' || **p == '\n' || **p == '\r' || **p == '\t')) (*p)++;
}

/* Hermes: buf starts at "<tool_call>". Returns 1 when a call was taken off
 * buf, 0 when more text is needed. */
static int hermes_try(ToolStream *ts, int final) {
    const char *close = strstr(ts->buf, HERMES_CLOSE);
    if (!close && !final) return 0;
    const char *s = ts->buf + strlen(HERMES_OPEN), *e = close ? close : ts->buf + ts->len;
    JsonValue *v = json_value_parse(s, (size_t)(e - s), NULL, NULL, 0);
    int ok = v && v->type == JV_OBJ && add_call_object(ts, v);
    json_value_free(v);
    size_t used = close ? (size_t)(close - ts->buf) + strlen(HERMES_CLOSE) : ts->len;
    if (!ok) put_content(ts, ts->buf, used);   /* malformed: back as content */
    buf_drop(ts, used);
    ts->mode = TS_TEXT;
    return 1;
}

/* 1 when the bytes of the last feed still in buf hold ']' or '}'. A
 * Mistral call ends in one of them, so without one a held call that did
 * not parse before does not parse now; parsing it again on every piece
 * would be quadratic in the call's length. */
static int fed_closer(const ToolStream *ts) {
    size_t k = ts->fed < ts->len ? ts->fed : ts->len;
    for (const char *p = ts->buf + ts->len - k; p < ts->buf + ts->len; p++)
        if (*p == ']' || *p == '}') return 1;
    return 0;
}

/* Mistral: buf starts at "[TOOL_CALLS]". */
static int mistral_try(ToolStream *ts, int final) {
    if (!final && !fed_closer(ts)) return 0;
    const char *s = ts->buf + strlen(MS_TAG), *e = ts->buf + ts->len;
    const char *p = s;
    skip_ws(&p, e);
    if (ts->fmt == TOOL_FMT_MISTRAL || (p < e && *p == '[')) {
        const char *end = NULL;
        JsonValue *v = p < e ? json_value_parse(p, (size_t)(e - p), &end, NULL, 0) : NULL;
        if (!v && !final) return 0;
        int ok = v && v->type == JV_ARR && v->n > 0;
        for (int i = 0; ok && i < v->n; i++) ok = add_call_object(ts, &v->v[i]);
        size_t used = v ? (size_t)(end - ts->buf) : ts->len;
        json_value_free(v);
        if (!ok) put_content(ts, ts->buf, used);
        buf_drop(ts, used);
        ts->mode = TS_TEXT;
        return 1;
    }
    /* [TOOL_CALLS]name[CALL_ID]id[ARGS]{...} */
    const char *args = strstr(s, "[ARGS]");
    if (!args) {
        if (!final) return 0;
        put_content(ts, ts->buf, ts->len);
        buf_drop(ts, ts->len);
        ts->mode = TS_TEXT;
        return 1;
    }
    const char *a = args + 6, *end = NULL;
    JsonValue *v = json_value_parse(a, (size_t)(e - a), &end, NULL, 0);
    if (!v && !final) return 0;
    const char *cid = strstr(s, "[CALL_ID]");
    const char *name_end = cid && cid < args ? cid : args;
    char id[32] = "";
    if (cid && cid < args) {
        size_t il = (size_t)(args - cid - 9) < sizeof(id) - 1 ? (size_t)(args - cid - 9) : sizeof(id) - 1;
        memcpy(id, cid + 9, il);
        id[il] = '\0';
    }
    int ok = v && v->type == JV_OBJ && name_end > s && add_call(ts, s, (size_t)(name_end - s), v, id);
    size_t used = v ? (size_t)(end - ts->buf) : ts->len;
    json_value_free(v);
    if (!ok) put_content(ts, ts->buf, used);
    buf_drop(ts, used);
    ts->mode = TS_TEXT;
    return 1;
}

/* Llama 3: the whole reply is one call (JSON, or <|python_tag|> + call). */
static int llama3_try(ToolStream *ts, int final) {
    if (!final) return 0;
    const char *s = ts->buf, *e = ts->buf + ts->len;
    int py = strncmp(s, PY_TAG, strlen(PY_TAG)) == 0;
    if (py) s += strlen(PY_TAG);
    skip_ws(&s, e);
    int ok = 0;
    const char *end = NULL;
    JsonValue *v = json_value_parse(s, (size_t)(e - s), &end, NULL, 0);
    if (v && v->type == JV_OBJ) {
        ok = add_call_object(ts, v);
    } else if (v && v->type == JV_ARR) {
        ok = v->n > 0;
        for (int i = 0; ok && i < v->n; i++) ok = add_call_object(ts, &v->v[i]);
    } else if (py) {
        while (e > s && (e[-1] == ' ' || e[-1] == '\n')) e--;
        ok = add_python_call(ts, s, (size_t)(e - s));
    }
    json_value_free(v);
    if (!ok) put_content(ts, ts->buf, ts->len);
    buf_drop(ts, ts->len);
    ts->mode = TS_DONE;
    return 1;
}

/* Gemma 4: buf starts at "<|tool_call>", the call is "call:" N, a Gemma
 * dict, then "<tool_call|>". G4_STR marks a string's two ends. */
static const char *const G4_OPEN = "<|tool_call>";
static const char *const G4_CLOSE = "<tool_call|>";
static const char *const G4_STR = "<|\"|>";

static int g4_value(JsonBuf *jb, const char **p, const char *e, int depth);

/* s[0..n) as a NUL-terminated heap string (NULL out of memory). */
static char *dup_n(const char *s, size_t n) {
    char *d = (char *)malloc(n + 1);
    if (!d) return NULL;
    memcpy(d, s, n);
    d[n] = '\0';
    return d;
}

/* A Gemma dict at *p ("{" key ":" value, ... "}", keys bare) as a JSON
 * object into jb. Returns 1 and moves *p past it, or 0. */
static int g4_dict(JsonBuf *jb, const char **p, const char *e, int depth) {
    const char *s = *p + 1;
    jb_raw(jb, "{");
    skip_ws(&s, e);
    for (int first = 1; s < e && *s != '}'; first = 0) {
        if (!first) {
            if (*s != ',') return 0;
            s++;
            skip_ws(&s, e);
        }
        const char *k = s;
        while (s < e && *s != ':' && *s != '}' && *s != ',') s++;
        if (s == e || *s != ':' || s == k) return 0;
        char *key = dup_n(k, (size_t)(s - k));
        if (!key) return 0;
        if (!first) jb_raw(jb, ",");
        jb_key(jb, key);
        free(key);
        s++;
        skip_ws(&s, e);
        if (!g4_value(jb, &s, e, depth + 1)) return 0;
        skip_ws(&s, e);
    }
    if (s == e) return 0;
    jb_raw(jb, "}");
    *p = s + 1;
    return 1;
}

/* A Gemma array at *p as a JSON array into jb. Returns 1 and moves *p
 * past it, or 0. */
static int g4_array(JsonBuf *jb, const char **p, const char *e, int depth) {
    const char *s = *p + 1;
    jb_raw(jb, "[");
    skip_ws(&s, e);
    for (int first = 1; s < e && *s != ']'; first = 0) {
        if (!first) {
            if (*s != ',') return 0;
            s++;
            skip_ws(&s, e);
            jb_raw(jb, ",");
        }
        if (!g4_value(jb, &s, e, depth + 1)) return 0;
        skip_ws(&s, e);
    }
    if (s == e) return 0;
    jb_raw(jb, "]");
    *p = s + 1;
    return 1;
}

/* One Gemma value at *p as JSON into jb: a <|"|>string<|"|>, a dict, an
 * array, or a bare literal (number, true, false, null) checked as JSON.
 * Returns 1 and moves *p past it, or 0. */
static int g4_value(JsonBuf *jb, const char **p, const char *e, int depth) {
    const char *s = *p;
    const size_t sl = strlen(G4_STR);
    if (depth > 32 || s >= e) return 0;
    if (*s == '{') return g4_dict(jb, p, e, depth);
    if (*s == '[') return g4_array(jb, p, e, depth);
    if ((size_t)(e - s) >= sl && memcmp(s, G4_STR, sl) == 0) {
        const char *b = s + sl, *q = b;
        while ((size_t)(e - q) >= sl && memcmp(q, G4_STR, sl) != 0) q++;
        if ((size_t)(e - q) < sl) return 0;
        char *str = dup_n(b, (size_t)(q - b));
        if (!str) return 0;
        jb_str(jb, str);
        free(str);
        *p = q + sl;
        return 1;
    }
    const char *q = s;
    while (q < e && *q != ',' && *q != '}' && *q != ']' && !isspace((unsigned char)*q)) q++;
    JsonValue *v = q > s ? json_value_parse(s, (size_t)(q - s), NULL, NULL, 0) : NULL;
    int ok = v && (v->type == JV_NUM || v->type == JV_BOOL || v->type == JV_NULL);
    json_value_free(v);
    if (!ok) return 0;
    char *lit = dup_n(s, (size_t)(q - s));
    if (!lit) return 0;
    jb_raw(jb, lit);
    free(lit);
    *p = q;
    return 1;
}

/* Gemma 4: one <|tool_call>call:N{...}<tool_call|>. Returns 1 when a call
 * was taken off buf, 0 when more text is needed. A call that does not
 * parse goes back as content. */
static int gemma4_try(ToolStream *ts, int final) {
    const char *close = strstr(ts->buf, G4_CLOSE);
    if (!close && !final) return 0;
    const char *s = ts->buf + strlen(G4_OPEN), *e = close ? close : ts->buf + ts->len;
    int ok = (size_t)(e - s) > 5 && memcmp(s, "call:", 5) == 0;
    const char *name = s + 5, *brace = ok ? memchr(name, '{', (size_t)(e - name)) : NULL;
    ok = brace && brace > name;
    JsonBuf jb;
    jb_init(&jb);
    const char *p = brace;
    if (ok) ok = g4_dict(&jb, &p, e, 0) && p == e;
    char *args = jb_finish(&jb);
    JsonValue *v = ok && args ? json_value_parse(args, strlen(args), NULL, NULL, 0) : NULL;
    ok = v && add_call(ts, name, (size_t)(brace - name), v, NULL);
    json_value_free(v);
    free(args);
    size_t used = close ? (size_t)(close - ts->buf) + strlen(G4_CLOSE) : ts->len;
    if (!ok) put_content(ts, ts->buf, used);
    buf_drop(ts, used);
    ts->mode = TS_TEXT;
    return 1;
}

/* Hermes, Mistral and Gemma 4: content until a marker. */
static void scan_text(ToolStream *ts, const char *marker) {
    const char *m = strstr(ts->buf, marker);
    if (m) {
        put_content(ts, ts->buf, (size_t)(m - ts->buf));
        buf_drop(ts, (size_t)(m - ts->buf));
        ts->mode = TS_CALL;
        return;
    }
    size_t hold = partial_tail(ts->buf, ts->len, marker);
    put_content(ts, ts->buf, ts->len - hold);
    buf_drop(ts, ts->len - hold);
}

/* Llama 3: a reply that starts (after whitespace) with '{', '[' or the
 * python tag may be a call and is held to the end; anything else is
 * content from the first byte. */
static void scan_llama3(ToolStream *ts) {
    const char *p = ts->buf, *e = ts->buf + ts->len;
    skip_ws(&p, e);
    if (p == e) return;
    size_t rest = (size_t)(e - p);
    size_t tl = strlen(PY_TAG);
    if (*p == '{' || *p == '[' || (rest >= tl ? strncmp(p, PY_TAG, tl) == 0 : strncmp(p, PY_TAG, rest) == 0)) {
        if (rest < tl && *p == '<') return;   /* maybe the tag: wait */
        ts->mode = TS_CALL;
        return;
    }
    ts->mode = TS_DONE;
    put_content(ts, ts->buf, ts->len);
    buf_drop(ts, ts->len);
}

static void step(ToolStream *ts, int final) {
    for (int guard = 0; guard < TOOL_MAX_CALLS * 4 && !ts->oom; guard++) {
        if (ts->mode == TS_DONE) {
            put_content(ts, ts->buf, ts->len);
            buf_drop(ts, ts->len);
            return;
        }
        if (ts->mode == TS_TEXT) {
            if (ts->fmt == TOOL_FMT_LLAMA3) scan_llama3(ts);
            else scan_text(ts, ts->fmt == TOOL_FMT_HERMES ? HERMES_OPEN
                               : ts->fmt == TOOL_FMT_GEMMA4 ? G4_OPEN : MS_TAG);
            if (ts->mode == TS_TEXT) {
                if (final) { put_content(ts, ts->buf, ts->len); buf_drop(ts, ts->len); }
                return;
            }
        }
        /* In a call: held until complete, or past the limit (then content). */
        if (ts->len > TOOL_MAX_PENDING) {
            put_content(ts, ts->buf, ts->len);
            buf_drop(ts, ts->len);
            ts->mode = ts->fmt == TOOL_FMT_LLAMA3 ? TS_DONE : TS_TEXT;
            return;
        }
        int took = ts->fmt == TOOL_FMT_HERMES ? hermes_try(ts, final)
                 : ts->fmt == TOOL_FMT_GEMMA4 ? gemma4_try(ts, final)
                 : ts->fmt == TOOL_FMT_LLAMA3 ? llama3_try(ts, final) : mistral_try(ts, final);
        if (!took || ts->len == 0) return;
    }
}

void tool_stream_init(ToolStream *ts, ToolFormat f, unsigned long long id_seed) {
    memset(ts, 0, sizeof(*ts));
    ts->fmt = f;
    ts->seed = id_seed;
}

void tool_stream_feed(ToolStream *ts, const char *text, size_t n) {
    if (ts->oom || n == 0) return;
    if (ts->len + n + 1 > ts->cap) {
        size_t cap = ts->cap ? ts->cap * 2 : 256;
        while (cap < ts->len + n + 1) cap *= 2;
        char *nb = (char *)realloc(ts->buf, cap);
        if (!nb) { ts->oom = 1; return; }
        ts->buf = nb;
        ts->cap = cap;
    }
    memcpy(ts->buf + ts->len, text, n);
    ts->len += n;
    ts->buf[ts->len] = '\0';
    ts->fed = n;
    step(ts, 0);
}

void tool_stream_finish(ToolStream *ts) {
    if (ts->buf) step(ts, 1);
    /* Text after the last call (often "\n" between or after the markers)
     * is kept as content as the model wrote it. */
}

char *tool_stream_take_content(ToolStream *ts) {
    if (ts->clen == 0) return NULL;
    char *c = ts->content;
    ts->content = NULL;
    ts->clen = ts->ccap = 0;
    return c;
}

void tool_stream_free(ToolStream *ts) {
    for (int i = 0; i < ts->n_calls; i++) {
        free(ts->calls[i].id);
        free(ts->calls[i].name);
        free(ts->calls[i].arguments);
    }
    free(ts->buf);
    free(ts->content);
    memset(ts, 0, sizeof(*ts));
}

char *tool_calls_json(const ToolCall *calls, int from, int to, int with_index) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "[");
    for (int i = from; i < to; i++) {
        if (i > from) jb_raw(&jb, ",");
        jb_raw(&jb, "{");
        if (with_index) { jb_key(&jb, "index"); jb_int(&jb, i); jb_raw(&jb, ","); }
        jb_key(&jb, "id"); jb_str(&jb, calls[i].id);
        jb_raw(&jb, ",\"type\":\"function\",\"function\":{");
        jb_key(&jb, "name"); jb_str(&jb, calls[i].name);
        jb_raw(&jb, ","); jb_key(&jb, "arguments"); jb_str(&jb, calls[i].arguments);
        jb_raw(&jb, "}}");
    }
    jb_raw(&jb, "]");
    return jb_finish(&jb);
}
