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

/* DeepSeek V3 / R1 / V3.1's markers (TOOL_FMT_DEEPSEEK): full-width bars, U+2581 spaces. */
static const char *const DS_CALLS = "<｜tool▁calls▁begin｜>";
static const char *const DS_CALLS_END = "<｜tool▁calls▁end｜>";
static const char *const DS_CALL = "<｜tool▁call▁begin｜>";
static const char *const DS_CALL_END = "<｜tool▁call▁end｜>";
static const char *const DS_SEP = "<｜tool▁sep｜>";

/* Kimi-K2's markers (TOOL_FMT_KIMI). */
static const char *const KIMI_SECTION = "<|tool_calls_section_begin|>";
static const char *const KIMI_SECTION_END = "<|tool_calls_section_end|>";
static const char *const KIMI_CALL = "<|tool_call_begin|>";
static const char *const KIMI_ARGS = "<|tool_call_argument_begin|>";
static const char *const KIMI_CALL_END = "<|tool_call_end|>";

/* GLM-4.5/4.6/4.7's markers (TOOL_FMT_GLM; the call is in Hermes' <tool_call>). */
static const char *const GLM_KEY = "<arg_key>";
static const char *const GLM_KEY_END = "</arg_key>";
static const char *const GLM_VALUE = "<arg_value>";
static const char *const GLM_VALUE_END = "</arg_value>";

/* Command-R: "Action:" then a ```json fence around a JSON list; Command-R7B and
 * Cohere2: the list between <|START_ACTION|> and <|END_ACTION|>. */
static const char *const CR_ACTION = "Action:";
static const char *const CR_FENCE = "```json";
static const char *const C7_ACTION = "<|START_ACTION|>";
static const char *const C7_ACTION_END = "<|END_ACTION|>";

/* GigaChat3 and 3.1: their call markers. A call is the reply's last message. */
static const char *const GC3_CALL = "<|message_sep|>\n\nfunction call<|role_sep|>\n";
static const char *const GC31_CALL = "<|function_call|>";

/* LFM2's markers around its list of calls (TOOL_FMT_LFM2). */
static const char *const LF_OPEN = "<|tool_call_start|>";
static const char *const LF_CLOSE = "<|tool_call_end|>";

/* Phi-4-mini's list of calls: Granite's <|tool_call|> opens it, this closes it. */
static const char *const PH_CLOSE = "<|/tool_call|>";

/* Inkling 2's message blocks (TOOL_FMT_INKLING, llama.cpp common/parsers/inkling.cpp). */
static const char *const IK_HEAD = "<|message_model|>";
static const char *const IK_THINK = "<|content_thinking|>";
static const char *const IK_TEXT = "<|content_text|>";
static const char *const IK_CALL = "<|content_invoke_tool_json|>";
static const char *const IK_END = "<|end_message|>";
static const char *const IK_STOP = "<|content_model_end_sampling|>";

ToolFormat tool_format_detect(const char *tmpl, const Tokenizer *tok) {
    if (tmpl && strstr(tmpl, "<|channel|>") && strstr(tmpl, "<|message|>")) return TOOL_FMT_HARMONY;
    if (tmpl && strstr(tmpl, IK_CALL) && strstr(tmpl, IK_HEAD)) return TOOL_FMT_INKLING;
    if (tmpl && strstr(tmpl, DS_CALLS)) return TOOL_FMT_DEEPSEEK;
    /* V3.2 and V4 build their DSML markers from a variable (dsml_token). */
    if (tmpl && strstr(tmpl, "｜DSML｜"))
        return strstr(tmpl, "'tool_calls>") ? TOOL_FMT_DSML4 : TOOL_FMT_DSML;
    if (tmpl && strstr(tmpl, KIMI_SECTION)) return TOOL_FMT_KIMI;
    /* Both name "parameters": , so they go before Llama 3; R7B's also says Action:. */
    if (tmpl && strstr(tmpl, C7_ACTION)) return TOOL_FMT_COMMAND_R7B;
    if (tmpl && strstr(tmpl, CR_ACTION) && strstr(tmpl, "tool_name")) return TOOL_FMT_COMMAND_R;
    if (tmpl && strstr(tmpl, "<|tool_call|>")) return TOOL_FMT_GRANITE;
    /* Phi-4-mini's template shows the tools between these and names no call marker. */
    if (tmpl && strstr(tmpl, "<|tool|>") && strstr(tmpl, "<|/tool|>")) return TOOL_FMT_PHI4;
    if (tmpl && strstr(tmpl, "<minimax:tool_call>")) return TOOL_FMT_MINIMAX;
    /* GigaChat3.1 names <|function_call|>; GigaChat3 writes a "function call" role. */
    if (tmpl && strstr(tmpl, "<|role_sep|>") && strstr(tmpl, "<|message_sep|>"))
        return strstr(tmpl, GC31_CALL) ? TOOL_FMT_GIGACHAT31 : TOOL_FMT_GIGACHAT;
    /* LFM2 lists the tools between markers; LFM2.5 writes "List of tools: ["
     * bare (llama.cpp's chat.cpp:1344-1354). */
    if (tmpl && (strstr(tmpl, "<|tool_list_start|>") || strstr(tmpl, "List of tools: [")))
        return TOOL_FMT_LFM2;
    /* Llama 4's system text names its call format (no other marker). */
    if (tmpl && strstr(tmpl, "[func_name1(param1=value1")) return TOOL_FMT_LLAMA4;
    /* GLM names <tool_call> too, so it goes before Hermes. */
    if (tmpl && strstr(tmpl, "<tool_call>") && strstr(tmpl, "<arg_key>")) return TOOL_FMT_GLM;
    if (tmpl && strstr(tmpl, "<|tool_call>")) return TOOL_FMT_GEMMA4;
    if (tmpl && strstr(tmpl, "<tool_call>") && strstr(tmpl, "<function=") &&
        strstr(tmpl, "<parameter="))
        return TOOL_FMT_QWEN_XML;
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

int tool_template_bare_calls(ToolFormat f, const char *tmpl) {
    return f == TOOL_FMT_QWEN_XML && tmpl && !strstr(tmpl, "<think>");
}

const char *tool_format_name(ToolFormat f) {
    switch (f) {
    case TOOL_FMT_LLAMA3:       return "llama3";
    case TOOL_FMT_MISTRAL:      return "mistral";
    case TOOL_FMT_MISTRAL_ARGS: return "mistral-args";
    case TOOL_FMT_GEMMA4:       return "gemma4";
    case TOOL_FMT_QWEN_XML:     return "qwen-xml";
    case TOOL_FMT_HARMONY:      return "harmony";
    case TOOL_FMT_DEEPSEEK:     return "deepseek";
    case TOOL_FMT_KIMI:         return "kimi";
    case TOOL_FMT_GLM:          return "glm";
    case TOOL_FMT_COMMAND_R:    return "command-r";
    case TOOL_FMT_COMMAND_R7B:  return "command-r7b";
    case TOOL_FMT_GRANITE:      return "granite";
    case TOOL_FMT_LFM2:         return "lfm2";
    case TOOL_FMT_INKLING:      return "inkling";
    case TOOL_FMT_LLAMA4:       return "llama4";
    case TOOL_FMT_MINIMAX:      return "minimax-m2";
    case TOOL_FMT_GIGACHAT:     return "gigachat";
    case TOOL_FMT_GIGACHAT31:   return "gigachat3.1";
    case TOOL_FMT_DSML:         return "dsml";
    case TOOL_FMT_DSML4:        return "dsml-v4";
    case TOOL_FMT_PHI4:         return "phi4";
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
        char path[160];
        if (json_value_bad_utf8(params, path, sizeof(path))) {
            set_err(err, err_size, "tools[%d].function.parameters: the string at %s is not UTF-8",
                    i, path);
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

/* The tools as the JSON text Phi-4-mini's template reads on the system
 * message: its card's prompt lists the function objects, without OpenAI's
 * {"type": "function", "function": ...} wrapper, in json.dumps' spacing.
 * tools_json is tools_normalize()'s output. NULL out of memory. */
static char *system_tools_text(const char *tools_json) {
    JsonValue *t = json_value_parse(tools_json, strlen(tools_json), NULL, NULL, 0);
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "[");
    for (int i = 0; t && t->type == JV_ARR && i < t->n; i++) {
        char *f = json_value_dump_spaced(json_value_get(&t->v[i], "function"));
        if (!f) { jb.err = 1; break; }
        if (i) jb_raw(&jb, ", ");
        jb_raw(&jb, f);
        free(f);
    }
    jb_raw(&jb, "]");
    if (!t) jb.err = 1;
    json_value_free(t);
    return jb_finish(&jb);
}

char *tool_messages_json(const char *messages_json, const char *system_prompt,
                         const char *system_tools, char *err, size_t err_size) {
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
    /* The tools go on the first system message as one JSON string, unless
     * the client already put tools there. */
    char *tools_str = NULL;
    if (system_tools && !(has_system && json_value_get(&m->v[0], "tools"))) {
        char *text = system_tools_text(system_tools);
        JsonBuf sb;
        jb_init(&sb);
        jb_str(&sb, text);
        tools_str = text ? jb_finish(&sb) : NULL;
        if (!tools_str) {
            jb_free(&sb);
            jb.err = 1;
        }
        free(text);
    }
    int first = 1;
    if (!has_system && ((system_prompt && system_prompt[0]) || tools_str)) {
        jb_raw(&jb, "{\"role\":\"system\",\"content\":");
        jb_str(&jb, system_prompt ? system_prompt : "");
        if (tools_str) {
            jb_raw(&jb, ",\"tools\":");
            jb_raw(&jb, tools_str);
        }
        jb_raw(&jb, "}");
        first = 0;
    }
    for (int i = 0; i < m->n; i++) {
        char *one = json_value_dump(&m->v[i]);
        if (!one) { jb.err = 1; break; }
        if (!first) jb_raw(&jb, ",");
        first = 0;
        /* An assistant's reasoning_content goes to the template as
         * "thinking" too, which gpt-oss's reads, as llama.cpp does
         * (common/parsers/gpt-oss.cpp:7-17). Not beside content and
         * tool_calls: gpt-oss's template refuses content with thinking in
         * a call's turn (llama.cpp drops the content there instead). */
        const JsonValue *rc = json_value_get(&m->v[i], "reasoning_content");
        const JsonValue *mc = json_value_get(&m->v[i], "content");
        int busy = json_value_get(&m->v[i], "thinking") ||
                   (json_value_get(&m->v[i], "tool_calls") && mc && mc->type == JV_STR && mc->len);
        size_t ol = strlen(one);
        char *rtext = rc && rc->type == JV_STR && !busy && ol > 2 ? json_value_dump(rc) : NULL;
        const char *tools_here = i == 0 && has_system && ol > 2 ? tools_str : NULL;
        if (rtext || tools_here) {
            one[ol - 1] = '\0';   /* the object's closing brace */
            jb_raw(&jb, one);
            if (rtext) {
                jb_raw(&jb, ",\"thinking\":");
                jb_raw(&jb, rtext);
            }
            if (tools_here) {
                jb_raw(&jb, ",\"tools\":");
                jb_raw(&jb, tools_here);
            }
            jb_raw(&jb, "}");
            free(rtext);
        } else {
            jb_raw(&jb, one);
        }
        free(one);
    }
    jb_raw(&jb, "]");
    free(tools_str);
    json_value_free(m);
    char *out = jb_finish(&jb);
    if (!out) set_err(err, err_size, "out of memory");
    return out;
}

/* 1 when the word occurs in s with no letter, digit or '_' on either side. */
static int has_word(const char *s, const char *w) {
    size_t n = strlen(w);
    for (const char *p = s ? strstr(s, w) : NULL; p; p = strstr(p + 1, w)) {
        int start = p == s || !(isalnum((unsigned char)p[-1]) || p[-1] == '_');
        int end = !(isalnum((unsigned char)p[n]) || p[n] == '_');
        if (start && end) return 1;
    }
    return 0;
}

int tool_template_wants_cohere_tools(const char *tmpl) {
    return has_word(tmpl, "parameter_definitions") && !has_word(tmpl, "function");
}

/* The Python type Command-R+'s tool_use template writes for a JSON schema
 * (its json_to_python_type macro), appended to jb. depth bounds the
 * recursion on a hostile schema; past it the type is Any. */
static void python_type(JsonBuf *jb, const JsonValue *spec, int depth) {
    static const char *const basic[][2] = {
        { "string", "str" }, { "number", "float" }, { "integer", "int" }, { "boolean", "bool" },
    };
    const JsonValue *t = json_value_get(spec, "type");
    if (depth > 16) { jb_raw(jb, "Any"); return; }
    for (size_t i = 0; t && t->type == JV_STR && i < sizeof(basic) / sizeof(basic[0]); i++)
        if (json_value_is_str(t, basic[i][0])) { jb_raw(jb, basic[i][1]); return; }
    if (json_value_is_str(t, "array")) {
        jb_raw(jb, "List[");
        python_type(jb, json_value_get(spec, "items"), depth + 1);
        jb_raw(jb, "]");
    } else if (json_value_is_str(t, "object")) {
        jb_raw(jb, "Dict[str, ");
        python_type(jb, json_value_get(spec, "additionalProperties"), depth + 1);
        jb_raw(jb, "]");
    } else if (t && t->type == JV_ARR) {
        /* The macro joins the members with "," and no space. */
        jb_raw(jb, "Union[");
        for (int i = 0; i < t->n; i++) {
            JsonValue one = { JV_OBJ, 0, NULL, 0, 0, NULL, NULL };
            char *key = (char *)"type";
            one.n = 1;
            one.keys = &key;
            one.v = &t->v[i];
            if (i) jb_raw(jb, ",");
            python_type(jb, &one, depth + 1);
        }
        jb_raw(jb, "]");
    } else {
        jb_raw(jb, "Any");
    }
}

/* 1 when the schema's required list names key. */
static int schema_requires(const JsonValue *params, const char *key) {
    const JsonValue *req = json_value_get(params, "required");
    for (int i = 0; req && req->type == JV_ARR && i < req->n; i++)
        if (json_value_is_str(&req->v[i], key)) return 1;
    return 0;
}

char *tools_cohere_legacy(const char *tools_json) {
    JsonValue *t = tools_json ? json_value_parse(tools_json, strlen(tools_json), NULL, NULL, 0)
                              : NULL;
    if (!t || t->type != JV_ARR) { json_value_free(t); return NULL; }
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "[");
    for (int i = 0; i < t->n; i++) {
        /* Each tool: its name and description, then one definition per
         * property of its parameters schema. */
        const JsonValue *fn = json_value_get(&t->v[i], "function");
        const JsonValue *name = json_value_get(fn, "name");
        const JsonValue *desc = json_value_get(fn, "description");
        const JsonValue *params = json_value_get(fn, "parameters");
        const JsonValue *props = json_value_get(params, "properties");
        if (!name || name->type != JV_STR) { jb.err = 1; break; }
        if (i) jb_raw(&jb, ",");
        jb_raw(&jb, "{\"name\":");
        jb_str(&jb, name->s);
        jb_raw(&jb, ",\"description\":");
        jb_str(&jb, desc && desc->type == JV_STR ? desc->s : "");
        jb_raw(&jb, ",\"parameter_definitions\":{");
        for (int k = 0; props && props->type == JV_OBJ && k < props->n; k++) {
            const JsonValue *pd = json_value_get(&props->v[k], "description");
            if (k) jb_raw(&jb, ",");
            jb_str(&jb, props->keys[k]);
            jb_raw(&jb, ":{\"description\":");
            jb_str(&jb, pd && pd->type == JV_STR ? pd->s : "");
            jb_raw(&jb, ",\"type\":\"");
            python_type(&jb, &props->v[k], 0);
            jb_raw(&jb, "\",\"required\":");
            jb_raw(&jb, schema_requires(params, props->keys[k]) ? "true" : "false");
            jb_raw(&jb, "}");
        }
        jb_raw(&jb, "}}");
    }
    jb_raw(&jb, "]");
    json_value_free(t);
    return jb_finish(&jb);
}

/* Qwen XML's markers (TOOL_FMT_QWEN_XML). */
static const char *const QX_PARAM_CLOSE = "</parameter>";

/* Harmony's markers (TOOL_FMT_HARMONY). */
static const char *const HM_START = "<|start|>assistant";
static const char *const HM_CHANNEL = "<|channel|>";
static const char *const HM_MESSAGE = "<|message|>";
#define HM_HEAD_MAX 256   /* bytes of a message header before its <|message|> */
static const char *const HM_END = "<|end|>";
static const char *const HM_FUNCTIONS = "functions.";   /* a call's recipient prefix */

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

/* The pythonic value rules (LFM2, Llama 4): Python or JSON literals, as
 * llama.cpp's python_or_json_value (chat-peg-parser.cpp:533-550). */
static int python_value_rules(SchemaGbnf *sg) {
    static const char *const rules[][2] = {
        { "py-string", "\"\\\"\" ([^\"\\\\] | \"\\\\\" [^\\n])* \"\\\"\" | "
                       "\"'\" ([^'\\\\] | \"\\\\\" [^\\n])* \"'\"" },
        { "py-number", "\"-\"? [0-9]+ (\".\" [0-9]+)? ([eE] [-+]? [0-9]+)?" },
        { "py-value", "py-string | py-dict | py-list | py-number | \"True\" | \"False\" | "
                      "\"None\" | \"true\" | \"false\" | \"null\"" },
        { "py-kv", "py-string space \":\" space py-value" },
        { "py-dict", "\"{\" space (py-kv (\",\" space py-kv)*)? space \"}\"" },
        { "py-list", "\"[\" space (py-value (\",\" space py-value)*)? space \"]\"" },
    };
    for (size_t i = 0; i < sizeof(rules) / sizeof(rules[0]); i++)
        if (schema_gbnf_rule(sg, rules[i][0], rules[i][1]) != 0) return -1;
    return 0;
}

/* A pythonic call's arguments for a tool's parameters schema: the
 * properties as key=value in any order, a string-typed one's value quoted
 * (llama.cpp's python_style_tool_calls, chat-peg-parser.cpp:576-608).
 * Returns 0, or -1 out of memory.
 * shortcut: the required keys are not enforced and values are any Python
 * value except for strings (llama.cpp does the same); order the keys as
 * gemma4_args() does if a model leaves required ones out. */
static int python_args(JsonBuf *body, const JsonValue *params) {
    const JsonValue *props = json_value_get(params, "properties");
    if (!props || props->type != JV_OBJ || props->n == 0) return 0;
    JsonBuf kv;
    jb_init(&kv);
    jb_raw(&kv, "(");
    for (int k = 0; k < props->n; k++) {
        char *lit = schema_gbnf_literal(props->keys[k], strlen(props->keys[k]));
        if (!lit) { jb_free(&kv); return -1; }
        const JsonValue *ty = json_value_get(&props->v[k], "type");
        jb_raw(&kv, k ? " | " : "");
        jb_raw(&kv, lit);
        jb_raw(&kv, json_value_is_str(ty, "string") ? " \"=\" py-string" : " \"=\" py-value");
        free(lit);
    }
    jb_raw(&kv, ")");
    char *one = jb_finish(&kv);
    if (!one) return -1;
    jb_raw(body, " (");
    jb_raw(body, one);
    jb_raw(body, " (\",\" space ");
    jb_raw(body, one);
    jb_raw(body, ")*)?");
    free(one);
    return 0;
}

/* The JSON types a tool parameter's schema gives its value, in the schema's
 * order, as SGLang's qwen4_detector.py _schema_type() finds them (lines
 * 36-66): "type" (a name, or a list of names), else each choice of anyOf or
 * oneOf, else object for "properties", array for "items", or the one type
 * all of an "enum"'s values share. Returns how many were written to out (at
 * most max); 0 when the schema names no type. The detector keeps only the
 * first non-null type; qx_value() tries them all in order. */
static int qx_types(const JsonValue *s, const char **out, int max, int depth) {
    if (!s || s->type != JV_OBJ || depth > 4 || max <= 0) return 0;
    const JsonValue *t = json_value_get(s, "type");
    if (t && t->type == JV_STR) {
        out[0] = t->s;
        return 1;
    }
    int n = 0;
    if (t && t->type == JV_ARR) {
        for (int i = 0; i < t->n && n < max; i++)
            if (t->v[i].type == JV_STR) out[n++] = t->v[i].s;
        return n;
    }
    static const char *const unions[] = { "anyOf", "oneOf" };
    for (int k = 0; k < 2; k++) {
        const JsonValue *u = json_value_get(s, unions[k]);
        for (int i = 0; u && u->type == JV_ARR && i < u->n && n < max; i++)
            n += qx_types(&u->v[i], out + n, max - n, depth + 1);
        if (n) return n;
    }
    if (json_value_get(s, "properties")) { out[0] = "object"; return 1; }
    if (json_value_get(s, "items")) { out[0] = "array"; return 1; }
    const JsonValue *e = json_value_get(s, "enum");
    if (!e || e->type != JV_ARR) return 0;
    int n_str = 0, n_bool = 0, n_int = 0, n_num = 0, n_val = 0;
    for (int i = 0; i < e->n; i++) {
        const JsonValue *v = &e->v[i];
        if (v->type == JV_NULL) continue;
        n_val++;
        n_str += v->type == JV_STR;
        n_bool += v->type == JV_BOOL;
        n_num += v->type == JV_NUM;
        n_int += v->type == JV_NUM && !strpbrk(v->s, ".eE");
    }
    out[0] = n_val == 0 ? "null" : n_str == n_val ? "string" : n_bool == n_val ? "boolean"
           : n_int == n_val ? "integer" : n_num == n_val ? "number" : NULL;
    return out[0] != NULL;
}

/* 1 when the parameter's value may be any text: its schema names no type,
 * or string among its types (llama.cpp's qwen3-coder.cpp:117-142 keeps
 * only the raw text rule then). */
static int qx_text_typed(const JsonValue *s) {
    const char *types[8];
    int n = qx_types(s, types, 8, 0);
    for (int i = 0; i < n; i++)
        if (strcmp(types[i], "string") == 0) return 1;
    return n == 0;
}

/* Rules prefix-0 .. prefix-(m-1) for text that never holds marker (m bytes,
 * at most 32): rule k reads on after the marker's first k bytes, every
 * rule may end there, and no alternative completes the marker (the KMP
 * automaton of marker; llama.cpp builds the same exclusion from an
 * Aho-Corasick automaton, peg-parser.cpp gbnf_excluding_grammar()).
 * Returns 0, or -1 with the grammar's error. */
static int excluding_rules(SchemaGbnf *sg, const char *prefix, const char *marker) {
    int m = (int)strlen(marker), fail[32];
    if (m < 1 || m > 32) return -1;
    fail[0] = 0;
    for (int i = 1, k = 0; i < m; i++) {
        while (k > 0 && marker[i] != marker[k]) k = fail[k - 1];
        if (marker[i] == marker[k]) k++;
        fail[i] = k;
    }
    char seen[33] = "";
    size_t n_seen = 0;
    for (int i = 0; i < m; i++)
        if (!strchr(seen, marker[i])) seen[n_seen++] = marker[i];
    for (int k = 0; k < m; k++) {
        JsonBuf b;
        jb_init(&b);
        char t[96];
        for (const char *c = seen; *c; c++) {
            int next = k;
            while (next > 0 && marker[next] != *c) next = fail[next - 1];
            if (marker[next] == *c) next++;
            if (next == m) continue;
            snprintf(t, sizeof(t), " | \"\\x%02X\" %s-%d", (unsigned char)*c, prefix, next);
            jb_raw(&b, t);
        }
        jb_raw(&b, " | [^");
        for (const char *c = seen; *c; c++) {
            snprintf(t, sizeof(t), "\\x%02X", (unsigned char)*c);
            jb_raw(&b, t);
        }
        snprintf(t, sizeof(t), "] %s-0", prefix);
        jb_raw(&b, t);
        char *body = jb_finish(&b);
        snprintf(t, sizeof(t), "%s-%d", prefix, k);
        int rc = body ? schema_gbnf_rule(sg, t, body) : -1;
        free(body);
        if (rc != 0) return -1;
    }
    return 0;
}

/* One value of a Qwen XML or GLM parameter: a string enum's values, any
 * text without the format's closing tag (the rule text: qx-text-0,
 * glm-text-0) when the value may be a string, else JSON for its schema.
 * Returns the rule (heap), or NULL. */
static char *qx_value_rule(SchemaGbnf *sg, const JsonValue *prop, const JsonValue *params,
                           const char *rn, const char *text) {
    if (!qx_text_typed(prop)) {
        const char *r = schema_gbnf_add(sg, prop, params, rn);
        return r ? strdup(r) : NULL;
    }
    const JsonValue *e = json_value_get(prop, "enum");
    int all_str = e && e->type == JV_ARR && e->n > 0;
    for (int i = 0; all_str && i < e->n; i++) all_str = e->v[i].type == JV_STR;
    if (!all_str) return strdup(text);
    JsonBuf b;
    jb_init(&b);
    jb_raw(&b, "(");
    for (int i = 0; i < e->n; i++) {
        char *lit = schema_gbnf_literal(e->v[i].s, e->v[i].len);
        if (!lit) { jb_free(&b); return NULL; }
        if (i) jb_raw(&b, " | ");
        jb_raw(&b, lit);
        free(lit);
    }
    jb_raw(&b, ")");
    return jb_finish(&b);
}

/* How a format writes one parameter: GBNF before the key, between key and
 * value (mid_json: for a value that is not text, when the format marks it),
 * after the value; and the text rule a string value uses. */
typedef struct { const char *open, *mid, *close, *text, *mid_json; } ParamForm;
static const ParamForm QX_FORM = { "\"<parameter=\" ", " \">\\n\" ", " \"\\n</parameter>\\n\"",
                                   "qx-text-0", NULL };
static const ParamForm GLM_FORM = { "\"<arg_key>\" ", " \"</arg_key>\" \"\\n\"? \"<arg_value>\" ",
                                    " \"</arg_value>\" \"\\n\"?", "glm-text-0", NULL };
/* MiniMax-M2's template writes each parameter on its own line, its value bare. */
static const ParamForm MM_FORM = { "\"<parameter name=\\\"\" ", " \"\\\">\" ",
                                   " \"</parameter>\\n\"", "qx-text-0", NULL };
/* DeepSeek V3.2 / V4, as their templates write a parameter (V3.2.jinja:93-97). */
static const ParamForm DSML_FORM = {
    "\"<｜DSML｜parameter name=\\\"\" ", " \"\\\" string=\\\"true\\\">\" ",
    " \"</｜DSML｜parameter>\\n\"", "dsml-text-0", " \"\\\" string=\\\"false\\\">\" " };

/* The rules for each parameter of tool ti, then into body its arguments as
 * llama.cpp's qwen3-coder.cpp:108-163 writes them: the required ones in any
 * order (permuted when there are 2 to 6 of them, chat-peg-parser.cpp:239,
 * else in the schema's order), then any number of optional ones. A
 * parameter is written in form pf (Qwen XML's <parameter=K>\nV\n</parameter>\n,
 * or GLM's <arg_key>K</arg_key><arg_value>V</arg_value>), as the templates
 * write it. Returns 0, or -1 with the grammar's error (or out of memory). */
static int qwen_xml_args(SchemaGbnf *sg, JsonBuf *body, const JsonValue *params, int ti,
                         const ParamForm *pf) {
    const JsonValue *props = json_value_get(params, "properties");
    const JsonValue *req = json_value_get(params, "required");
    char req_rules[6][48], opt[4096] = "";
    int n_req = 0, n_all_req = 0;
    JsonBuf seq;
    jb_init(&seq);
    for (int j = 0; props && props->type == JV_OBJ && j < props->n; j++) {
        char rn[48], vn[48];
        snprintf(rn, sizeof(rn), "tool-%d-p-%d", ti, j);
        snprintf(vn, sizeof(vn), "tool-%d-p-%d-v", ti, j);
        char *v = qx_value_rule(sg, &props->v[j], params, vn, pf->text);
        char *k = schema_gbnf_literal(props->keys[j], strlen(props->keys[j]));
        JsonBuf r;
        jb_init(&r);
        jb_raw(&r, pf->open);
        jb_raw(&r, k ? k : "");
        /* DSML says whether the value is text (string="true") or JSON. */
        jb_raw(&r, pf->mid_json && !qx_text_typed(&props->v[j]) ? pf->mid_json : pf->mid);
        jb_raw(&r, v ? v : "");
        jb_raw(&r, pf->close);
        char *text = v && k ? jb_finish(&r) : (jb_free(&r), NULL);
        free(v);
        free(k);
        int rc = text ? schema_gbnf_rule(sg, rn, text) : -1;
        free(text);
        if (rc != 0) { jb_free(&seq); return -1; }
        int is_req = 0;
        for (int i = 0; req && req->type == JV_ARR && i < req->n; i++)
            is_req |= json_value_is_str(&req->v[i], props->keys[j]);
        if (is_req) {
            n_all_req++;
            jb_raw(&seq, " ");
            jb_raw(&seq, rn);
            if (n_req < 6) snprintf(req_rules[n_req++], sizeof(req_rules[0]), "%s", rn);
        } else if (strlen(opt) + strlen(rn) + 4 < sizeof(opt)) {
            if (opt[0]) strcat(opt, " | ");
            strcat(opt, rn);
        } else {
            jb_free(&seq);
            return -1;
        }
    }
    char *in_order = jb_finish(&seq);
    if (!in_order && n_all_req) return -1;
    if (n_all_req >= 2 && n_all_req <= 6) {
        /* tool-T-req-M: the required parameters of bit set M, in any order. */
        for (unsigned mask = 1; mask < (1u << n_req); mask++) {
            JsonBuf a;
            jb_init(&a);
            char t[48];
            for (int i = 0; i < n_req; i++) {
                unsigned bit = 1u << i;
                if (!(mask & bit)) continue;
                if (a.len) jb_raw(&a, " | ");
                jb_raw(&a, req_rules[i]);
                if (mask == bit) continue;
                snprintf(t, sizeof(t), " tool-%d-req-%u", ti, mask & ~bit);
                jb_raw(&a, t);
            }
            char *alts = jb_finish(&a);
            snprintf(t, sizeof(t), "tool-%d-req-%u", ti, mask);
            int rc = alts ? schema_gbnf_rule(sg, t, alts) : -1;
            free(alts);
            if (rc != 0) { free(in_order); return -1; }
        }
        char t[48];
        snprintf(t, sizeof(t), " tool-%d-req-%u", ti, (1u << n_req) - 1);
        jb_raw(body, t);
    } else if (in_order) {
        jb_raw(body, in_order);
    }
    free(in_order);
    if (opt[0]) {
        jb_raw(body, " (");
        jb_raw(body, opt);
        jb_raw(body, ")*");
    }
    return 0;
}

/* One alternative per tool: the call in the format's JSON shape, the
 * arguments constrained by the tool's parameters schema; root repeats it
 * the way the format writes several calls. */
/* A rule matching the literal text lit. Returns 0, or -1 (the grammar's error). */
static int literal_rule(SchemaGbnf *sg, const char *name, const char *lit) {
    char *l = schema_gbnf_literal(lit, strlen(lit));
    int rc = l ? schema_gbnf_rule(sg, name, l) : -1;
    free(l);
    return rc;
}

enum { GT_PARALLEL = 1, GT_THINK = 2, GT_LAZY = 4, GT_BARE = 8 };

/* tool_grammar()'s text; GT_LAZY: tool_grammar_lazy()'s. */
static char *grammar_text(ToolFormat f, const char *tools_json, const char *only, int flags,
                          char *err, size_t err_size) {
    const int lazy = (flags & GT_LAZY) != 0;
    /* Lazy: one call per arming (the watcher arms again at the next call's
     * marker), except where one marker opens a section or list of all the
     * calls. */
    const int section = f == TOOL_FMT_MISTRAL || f == TOOL_FMT_DEEPSEEK || f == TOOL_FMT_KIMI ||
                        f == TOOL_FMT_COMMAND_R || f == TOOL_FMT_COMMAND_R7B ||
                        f == TOOL_FMT_GRANITE || f == TOOL_FMT_PHI4 || f == TOOL_FMT_LFM2 ||
                        f == TOOL_FMT_LLAMA4 || f == TOOL_FMT_MINIMAX || f == TOOL_FMT_DSML ||
                        f == TOOL_FMT_DSML4;
    const int parallel = (flags & GT_PARALLEL) && (!lazy || section);
    const int think = (flags & GT_THINK) != 0;
    const int bare = (flags & GT_BARE) != 0;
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
        case TOOL_FMT_QWEN_XML:
            jb_raw(&body, bare ? "\"<function=\" " : "\"<tool_call>\\n<function=\" ");
            jb_raw(&body, plain);
            jb_raw(&body, " \">\\n\"");
            if (qwen_xml_args(sg, &body, params, i, &QX_FORM) != 0) {
                free(nlit);
                free(plain);
                jb_free(&body);
                set_err(err, err_size, "tools[%d].function.parameters: %s", i,
                        schema_gbnf_error(sg)[0] ? schema_gbnf_error(sg) : "too many parameters");
                goto done;
            }
            jb_raw(&body, bare ? " \"</function>\"" : " \"</function>\\n</tool_call>\"");
            break;
        case TOOL_FMT_HARMONY:
            /* The recipient in the role header (the form the template writes
             * back) or in the channel header, then the JSON arguments
             * (gpt-oss.cpp:110-121). Lazy: from the recipient on, the header
             * before it written freely. */
            if (lazy) {
                jb_raw(&body, "\" to=functions.\" "); jb_raw(&body, plain);
                jb_raw(&body, " hm-channel? hm-constrain \"<|message|>\" "); jb_raw(&body, args);
                break;
            }
            jb_raw(&body, "(\" to=functions.\" "); jb_raw(&body, plain);
            jb_raw(&body, " hm-channel | hm-channel \" to=functions.\" "); jb_raw(&body, plain);
            jb_raw(&body, ") hm-constrain \"<|message|>\" "); jb_raw(&body, args);
            break;
        case TOOL_FMT_DEEPSEEK:
            /* V3.1's form, or V3 and R1's (function, the name, the arguments
             * fenced as JSON), as ds_one reads them: under auto the grammar
             * arms at the section and must not push V3 or R1 off their own. */
            jb_raw(&body, "ds-call (\"function\" ds-sep "); jb_raw(&body, plain);
            jb_raw(&body, " \"\\n```json\\n\" "); jb_raw(&body, args);
            jb_raw(&body, " \"\\n```\" | "); jb_raw(&body, plain);
            jb_raw(&body, " ds-sep "); jb_raw(&body, args); jb_raw(&body, ") ds-call-end");
            break;
        case TOOL_FMT_KIMI:
            jb_raw(&body, "kimi-call \"functions.\" "); jb_raw(&body, plain);
            jb_raw(&body, " \":\" [0-9]+ kimi-args "); jb_raw(&body, args);
            jb_raw(&body, " kimi-call-end");
            break;
        case TOOL_FMT_GLM:
            jb_raw(&body, "\"<tool_call>\" "); jb_raw(&body, plain); jb_raw(&body, " \"\\n\"?");
            if (qwen_xml_args(sg, &body, params, i, &GLM_FORM) != 0) {
                free(nlit);
                free(plain);
                jb_free(&body);
                set_err(err, err_size, "tools[%d].function.parameters: %s", i,
                        schema_gbnf_error(sg)[0] ? schema_gbnf_error(sg) : "too many parameters");
                goto done;
            }
            jb_raw(&body, " \"</tool_call>\"");
            break;
        case TOOL_FMT_MINIMAX:
            jb_raw(&body, "\"<invoke name=\\\"\" "); jb_raw(&body, plain);
            jb_raw(&body, " \"\\\">\\n\"");
            if (qwen_xml_args(sg, &body, params, i, &MM_FORM) != 0) {
                free(nlit);
                free(plain);
                jb_free(&body);
                set_err(err, err_size, "tools[%d].function.parameters: %s", i,
                        schema_gbnf_error(sg)[0] ? schema_gbnf_error(sg) : "too many parameters");
                goto done;
            }
            jb_raw(&body, " \"</invoke>\\n\"");
            break;
        case TOOL_FMT_DSML:
        case TOOL_FMT_DSML4:
            jb_raw(&body, "\"<｜DSML｜invoke name=\\\"\" "); jb_raw(&body, plain);
            jb_raw(&body, " \"\\\">\\n\"");
            if (qwen_xml_args(sg, &body, params, i, &DSML_FORM) != 0) {
                free(nlit);
                free(plain);
                jb_free(&body);
                set_err(err, err_size, "tools[%d].function.parameters: %s", i,
                        schema_gbnf_error(sg)[0] ? schema_gbnf_error(sg) : "too many parameters");
                goto done;
            }
            jb_raw(&body, " \"</｜DSML｜invoke>\\n\"");
            break;
        case TOOL_FMT_COMMAND_R:
        case TOOL_FMT_COMMAND_R7B:
            /* R7B's own index first, as its template writes it (cohere2moe.cpp:110-121). */
            jb_raw(&body, f == TOOL_FMT_COMMAND_R7B
                              ? "\"{\" space (\"\\\"tool_call_id\\\"\" space \":\" space "
                                "\"\\\"\" [0-9]+ \"\\\"\" space \",\" space)? "
                              : "\"{\" space ");
            jb_raw(&body, "\"\\\"tool_name\\\"\" space \":\" space "); jb_raw(&body, nlit);
            jb_raw(&body, " space \",\" space \"\\\"parameters\\\"\" space \":\" space ");
            jb_raw(&body, args);
            jb_raw(&body, " space \"}\"");
            break;
        case TOOL_FMT_LFM2:
        case TOOL_FMT_LLAMA4:
            jb_raw(&body, plain); jb_raw(&body, " \"(\"");
            if (python_args(&body, params) != 0) {
                free(nlit);
                free(plain);
                jb_free(&body);
                set_err(err, err_size, "out of memory");
                goto done;
            }
            jb_raw(&body, " \")\"");
            break;
        case TOOL_FMT_INKLING:
            /* The name, its marker, then {"name": N, "args": {...}} and the
             * block's end (inkling.cpp:128-130, the template's compact form
             * with optional spaces). */
            jb_raw(&body, plain); jb_raw(&body, " \"<|content_invoke_tool_json|>{\" space ");
            jb_raw(&body, "\"\\\"name\\\"\" space \":\" space "); jb_raw(&body, nlit);
            jb_raw(&body, " space \",\" space \"\\\"args\\\"\" space \":\" space ");
            jb_raw(&body, args);
            jb_raw(&body, " space \"}<|end_message|>\"");
            break;
        case TOOL_FMT_MISTRAL:
        case TOOL_FMT_GRANITE:
        case TOOL_FMT_PHI4:
        case TOOL_FMT_GIGACHAT:
        case TOOL_FMT_GIGACHAT31:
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
    /* Command-R's template offers a directly-answer tool for "no tool
     * needed" (the stream drops that call): under auto the model may still
     * write it, so the lazy grammar takes it too. */
    if (lazy && f == TOOL_FMT_COMMAND_R && n_alt > 0 && !tools_have(tools_json, "directly-answer"))
        jb_raw(&alts, " | \"{\" space \"\\\"tool_name\\\"\" space \":\" space "
                      "\"\\\"directly-answer\\\"\" space \",\" space \"\\\"parameters\\\"\" space "
                      "\":\" space \"{\" space \"}\" space \"}\"");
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
    case TOOL_FMT_GRANITE:
        root = parallel ? "\"<|tool_call|>\" \"[\" space tool-call (\",\" space tool-call)* "
                          "space \"]\""
                        : "\"<|tool_call|>\" \"[\" space tool-call space \"]\"";
        break;
    case TOOL_FMT_PHI4:
        root = parallel ? "\"<|tool_call|>\" \"[\" space tool-call (\",\" space tool-call)* "
                          "space \"]\" \"<|/tool_call|>\""
                        : "\"<|tool_call|>\" \"[\" space tool-call space \"]\" \"<|/tool_call|>\"";
        break;
    case TOOL_FMT_GIGACHAT:
    case TOOL_FMT_GIGACHAT31:
        /* One call per turn (gigachat-v3.cpp:48), in the template's own marker. */
        root = f == TOOL_FMT_GIGACHAT31
            ? "\"<|function_call|>\" tool-call"
            : "\"<|message_sep|>\\n\\nfunction call<|role_sep|>\\n\" tool-call";
        break;
    case TOOL_FMT_LFM2:
    case TOOL_FMT_LLAMA4:
        /* The list, in LFM2's markers (lfm2.cpp:84-88) or bare (Llama 4). */
        root = f == TOOL_FMT_LFM2
            ? (parallel ? "\"<|tool_call_start|>\" py-calls \"<|tool_call_end|>\""
                        : "\"<|tool_call_start|>\" py-call \"<|tool_call_end|>\"")
            : (parallel ? "py-calls" : "py-call");
        if (python_value_rules(sg) != 0 ||
            schema_gbnf_rule(sg, "py-calls", "\"[\" tool-call (\",\" space tool-call)* \"]\"") ||
            schema_gbnf_rule(sg, "py-call", "\"[\" tool-call \"]\"")) {
            set_err(err, err_size, "%s", schema_gbnf_error(sg));
            goto done;
        }
        break;
    case TOOL_FMT_MISTRAL_ARGS:
        root = parallel ? "tool-call+" : "tool-call";
        break;
    case TOOL_FMT_INKLING:
        /* The reply's first header is in the prompt; each further call has
         * its own (inkling.cpp:141). Lazy: from the call's marker on. */
        root = lazy ? "\"<|message_model|>\" (tool-call | ik-block)"
             : parallel ? "\"<|message_model|>\"? tool-call (\"<|message_model|>\" tool-call)*"
                        : "\"<|message_model|>\"? tool-call";
        if (lazy && (excluding_rules(sg, "ik-text", IK_END) != 0 ||
                     schema_gbnf_rule(sg, "ik-block", "(\"<|content_thinking|>\" | "
                                      "\"<|content_text|>\") ik-text-0 "
                                      "\"<|end_message|>\"") != 0)) {
            set_err(err, err_size, "%s", schema_gbnf_error(sg));
            goto done;
        }
        break;
    case TOOL_FMT_GEMMA4:
        root = parallel ? "tool-call+" : "tool-call";
        if (gemma4_value_rules(sg) != 0) {
            set_err(err, err_size, "%s", schema_gbnf_error(sg));
            goto done;
        }
        break;
    case TOOL_FMT_QWEN_XML:
        /* Calls one per line (Qwen3.5's template) or back to back (Qwen4's). */
        root = parallel ? "tool-call (\"\\n\"? tool-call)*" : "tool-call";
        /* Qwen3-Coder (row 3-119): a call may also start at its <function=
         * line. It ends at </function>, where the watcher disarms, so the
         * </tool_call> it may write after that is free text. */
        if (bare) root = "\"<tool_call>\\n\" tool-call \"\\n</tool_call>\" | tool-call";
        if (excluding_rules(sg, "qx-text", QX_PARAM_CLOSE) != 0) {
            set_err(err, err_size, "%s", schema_gbnf_error(sg));
            goto done;
        }
        break;
    case TOOL_FMT_MINIMAX:
        /* One section around the calls, as MiniMax-M2's template writes it. */
        root = parallel ? "\"<minimax:tool_call>\\n\" tool-call+ \"</minimax:tool_call>\""
                        : "\"<minimax:tool_call>\\n\" tool-call \"</minimax:tool_call>\"";
        if (excluding_rules(sg, "qx-text", QX_PARAM_CLOSE) != 0) {
            set_err(err, err_size, "%s", schema_gbnf_error(sg));
            goto done;
        }
        break;
    case TOOL_FMT_DSML:
    case TOOL_FMT_DSML4:
        /* The section after the blank line the template writes before it. */
        root = f == TOOL_FMT_DSML
            ? (parallel ? "\"\\n\\n\"? \"<｜DSML｜function_calls>\\n\" tool-call+ "
                          "\"</｜DSML｜function_calls>\""
                        : "\"\\n\\n\"? \"<｜DSML｜function_calls>\\n\" tool-call "
                          "\"</｜DSML｜function_calls>\"")
            : (parallel ? "\"\\n\\n\"? \"<｜DSML｜tool_calls>\\n\" tool-call+ \"</｜DSML｜tool_calls>\""
                        : "\"\\n\\n\"? \"<｜DSML｜tool_calls>\\n\" tool-call "
                          "\"</｜DSML｜tool_calls>\"");
        if (excluding_rules(sg, "dsml-text", "</｜DSML｜parameter>") != 0) {
            set_err(err, err_size, "%s", schema_gbnf_error(sg));
            goto done;
        }
        break;
    case TOOL_FMT_DEEPSEEK:
        /* The section's markers around the calls, one per line or back to
         * back (the V3.1 template writes them back to back). */
        root = parallel ? "ds-calls tool-call (\"\\n\"? tool-call)* ds-calls-end"
                        : "ds-calls tool-call ds-calls-end";
        if (literal_rule(sg, "ds-calls", DS_CALLS) ||
            literal_rule(sg, "ds-calls-end", DS_CALLS_END) ||
            literal_rule(sg, "ds-call", DS_CALL) || literal_rule(sg, "ds-call-end", DS_CALL_END) ||
            literal_rule(sg, "ds-sep", DS_SEP)) {
            set_err(err, err_size, "%s", schema_gbnf_error(sg));
            goto done;
        }
        break;
    case TOOL_FMT_KIMI:
        root = parallel ? "kimi-section tool-call+ kimi-section-end"
                        : "kimi-section tool-call kimi-section-end";
        if (literal_rule(sg, "kimi-section", KIMI_SECTION) ||
            literal_rule(sg, "kimi-section-end", KIMI_SECTION_END) ||
            literal_rule(sg, "kimi-call", KIMI_CALL) || literal_rule(sg, "kimi-args", KIMI_ARGS) ||
            literal_rule(sg, "kimi-call-end", KIMI_CALL_END)) {
            set_err(err, err_size, "%s", schema_gbnf_error(sg));
            goto done;
        }
        break;
    case TOOL_FMT_GLM:
        /* GLM-4.6 writes each call on a new line, GLM-4.7 back to back. */
        root = parallel ? "\"\\n\"? tool-call (\"\\n\"? tool-call)*" : "\"\\n\"? tool-call";
        if (excluding_rules(sg, "glm-text", GLM_VALUE_END) != 0) {
            set_err(err, err_size, "%s", schema_gbnf_error(sg));
            goto done;
        }
        break;
    case TOOL_FMT_COMMAND_R:
    case TOOL_FMT_COMMAND_R7B:
        /* One JSON list, in the fence or the action markers its template
         * writes (llama.cpp's cohere2moe.cpp: array_wrapped). */
        root = f == TOOL_FMT_COMMAND_R7B
            ? (parallel ? "c7-calls" : "c7-call")
            : (parallel ? "\"Action:\\n```json\\n\" cr-list \"\\n```\""
                        : "\"Action:\\n```json\\n\" cr-one \"\\n```\"");
        if (schema_gbnf_rule(sg, "cr-list",
                             "\"[\" space tool-call (\",\" space tool-call)* space \"]\"") ||
            schema_gbnf_rule(sg, "cr-one", "\"[\" space tool-call space \"]\"") ||
            schema_gbnf_rule(sg, "c7-calls", "\"<|START_ACTION|>\" cr-list \"<|END_ACTION|>\"") ||
            schema_gbnf_rule(sg, "c7-call", "\"<|START_ACTION|>\" cr-one \"<|END_ACTION|>\"")) {
            set_err(err, err_size, "%s", schema_gbnf_error(sg));
            goto done;
        }
        break;
    case TOOL_FMT_HARMONY:
        /* Analysis or preamble messages may come first; the call's message
         * is the reply's last, as <|call|> ends the reply (gpt-oss.cpp:136-139),
         * so `parallel` cannot apply. The first header is in the prompt, so
         * the reply starts with its channel or recipient. */
        root = lazy ? "tool-call" : "hm-before tool-call";
        if (schema_gbnf_rule(sg, "hm-channel", "\"<|channel|>\" (\"commentary\" | \"analysis\")") ||
            schema_gbnf_rule(sg, "hm-constrain", "(\" \" \"<|constrain|>\"? [A-Za-z0-9_-]+)?") ||
            schema_gbnf_rule(sg, "hm-message", "(\"<|channel|>commentary\" (\" to=assistant\")?)? "
                             "\"<|channel|>\" (\"analysis\" | \"commentary\") \"<|message|>\" "
                             "hm-text-0 \"<|end|>\" \"<|start|>assistant\"") ||
            schema_gbnf_rule(sg, "hm-before", "hm-message*") ||
            excluding_rules(sg, "hm-text", HM_END) != 0) {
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
            : f == TOOL_FMT_INKLING
            ? "\"<|message_model|>\"? \"<|content_thinking|>\" ([^<] | \"<\" [^|])* "
              "\"<|end_message|>\" \"<|message_model|>\""
            : f == TOOL_FMT_COMMAND_R7B
            ? "\"<|START_THINKING|>\" ([^<] | \"<\" [^|])* \"<|END_THINKING|>\""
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

char *tool_grammar(ToolFormat f, const char *tools_json, const char *only, int parallel, int think,
                   char *err, size_t err_size) {
    int flags = (parallel ? GT_PARALLEL : 0) | (think ? GT_THINK : 0);
    return grammar_text(f, tools_json, only, flags, err, err_size);
}

char *tool_grammar_lazy(ToolFormat f, const char *tools_json, int parallel, int bare_calls,
                        char *err, size_t err_size) {
    int flags = GT_LAZY | (parallel ? GT_PARALLEL : 0) | (bare_calls ? GT_BARE : 0);
    return grammar_text(f, tools_json, NULL, flags, err, err_size);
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
static const char *const GR_TAG = "<|tool_call|>";

/* The length of the longest tail of buf that is a proper prefix of
 * marker (content held back in case the marker is being written). */
static size_t partial_tail(const char *buf, size_t len, const char *marker) {
    size_t m = strlen(marker);
    for (size_t k = m - 1; k > 0; k--)
        if (k <= len && memcmp(buf + len - k, marker, k) == 0) return k;
    return 0;
}

/* The first occurrence of lit in [p, e), or NULL. */
static const char *find_in(const char *p, const char *e, const char *lit) {
    size_t n = strlen(lit);
    for (; p + n <= e; p++)
        if (memcmp(p, lit, n) == 0) return p;
    return NULL;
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

/* Where the JSON value json_value_parse() read from s ends, without the
 * whitespace it skips after the value (a JSON value never ends in
 * whitespace): what follows a call is the reply's own text, kept as
 * content whichever piece it arrived in. */
static const char *value_end(const char *s, const char *end) {
    while (end > s && (end[-1] == ' ' || end[-1] == '\n' || end[-1] == '\r' || end[-1] == '\t'))
        end--;
    return end;
}

/* Mistral: buf starts at "[TOOL_CALLS]"; Granite 3: at "<|tool_call|>", then
 * Mistral's JSON list of {"name", "arguments"} (vLLM's parser/granite.py). */
static int mistral_try(ToolStream *ts, int final) {
    if (!final && !fed_closer(ts)) return 0;
    const char *tag = ts->fmt == TOOL_FMT_GRANITE ? GR_TAG : MS_TAG;
    const char *s = ts->buf + strlen(tag), *e = ts->buf + ts->len;
    const char *p = s;
    skip_ws(&p, e);
    /* Text up to a second tag that does not parse as a call is content:
     * the parse looks at this call's text only, so a later call that
     * arrived in the same piece cannot change how this one reads. */
    const char *next = strstr(s, tag);
    if (next) e = next;
    if (ts->fmt != TOOL_FMT_MISTRAL_ARGS || (p < e && *p == '[')) {
        const char *end = NULL;
        JsonValue *v = p < e ? json_value_parse(p, (size_t)(e - p), &end, NULL, 0) : NULL;
        if (!v && !final && !next) return 0;
        int ok = v && v->type == JV_ARR && v->n > 0;
        for (int i = 0; ok && i < v->n; i++) ok = add_call_object(ts, &v->v[i]);
        size_t used = v ? (size_t)(value_end(p, end) - ts->buf) : (size_t)(e - ts->buf);
        json_value_free(v);
        if (!ok) put_content(ts, ts->buf, used);
        buf_drop(ts, used);
        ts->mode = TS_TEXT;
        return 1;
    }
    /* [TOOL_CALLS]name[CALL_ID]id[ARGS]{...} */
    const char *args = find_in(s, e, "[ARGS]");
    if (!args) {
        if (!final && !next) return 0;
        put_content(ts, ts->buf, (size_t)(e - ts->buf));
        buf_drop(ts, (size_t)(e - ts->buf));
        ts->mode = TS_TEXT;
        return 1;
    }
    const char *a = args + 6, *end = NULL;
    JsonValue *v = json_value_parse(a, (size_t)(e - a), &end, NULL, 0);
    if (!v && !final && !next) return 0;
    const char *cid = find_in(s, args, "[CALL_ID]");
    const char *name_end = cid ? cid : args;
    char id[32] = "";
    if (cid) {
        size_t il = (size_t)(args - cid - 9) < sizeof(id) - 1 ? (size_t)(args - cid - 9) : sizeof(id) - 1;
        memcpy(id, cid + 9, il);
        id[il] = '\0';
    }
    int ok = v && v->type == JV_OBJ && name_end > s && add_call(ts, s, (size_t)(name_end - s), v, id);
    size_t used = v ? (size_t)(value_end(a, end) - ts->buf) : (size_t)(e - ts->buf);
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

/* ── Pythonic calls (LFM2, Llama 4) ──────────────────────────────────────── */

/* Llama 4 may write its call list inside <|python_start|> ... <|python_end|>
 * (vLLM's llama4_pythonic_tool_parser.py:70-74). */
static const char *const L4_PY_OPEN = "<|python_start|>";
static const char *const L4_PY_CLOSE = "<|python_end|>";

static int py_value(JsonBuf *jb, const char **p, const char *e, int depth);
static int eat(const char **p, const char *e, const char *lit);

/* A Python string literal at *p ('...' or "...", with backslash escapes) as
 * a JSON string into jb. Returns 1 and moves *p past it, or 0. */
static int py_string(JsonBuf *jb, const char **p, const char *e) {
    const char q = **p;
    JsonBuf raw;
    jb_init(&raw);
    jb_raw(&raw, "");
    const char *s = *p + 1;
    char one[2] = { 0, 0 };
    for (; s < e && *s != q; s++) {
        if (*s == '\\' && s + 1 < e) {
            s++;
            one[0] = *s == 'n' ? '\n' : *s == 't' ? '\t' : *s == 'r' ? '\r' : *s;
        } else {
            one[0] = *s;
        }
        jb_raw(&raw, one);
    }
    char *str = jb_finish(&raw);
    int ok = s < e && str;
    if (ok) jb_str(jb, str);
    free(str);
    if (ok) *p = s + 1;
    return ok;
}

/* A Python (or JSON) dict or list at *p, as JSON into jb: keys are string
 * literals. Returns 1 and moves *p past it, or 0. */
static int py_container(JsonBuf *jb, const char **p, const char *e, int depth) {
    const char open = **p, close = open == '{' ? '}' : ']';
    const char *s = *p + 1;
    jb_raw(jb, open == '{' ? "{" : "[");
    skip_ws(&s, e);
    for (int first = 1; s < e && *s != close; first = 0) {
        if (!first) {
            if (*s != ',') return 0;
            s++;
            skip_ws(&s, e);
            jb_raw(jb, ",");
        }
        if (open == '{') {
            if (s >= e || (*s != '"' && *s != '\'') || !py_string(jb, &s, e)) return 0;
            skip_ws(&s, e);
            if (s >= e || *s != ':') return 0;
            s++;
            skip_ws(&s, e);
            jb_raw(jb, ":");
        }
        if (!py_value(jb, &s, e, depth + 1)) return 0;
        skip_ws(&s, e);
    }
    if (s == e) return 0;
    jb_raw(jb, open == '{' ? "}" : "]");
    *p = s + 1;
    return 1;
}

/* One value at *p as JSON into jb: a string, a dict, a list, a number, or
 * True / False / None (and JSON's true / false / null, which LFM2 writes:
 * llama.cpp's python_or_json_value, chat-peg-parser.cpp:533-550). Returns 1
 * and moves *p past it, or 0. */
static int py_value(JsonBuf *jb, const char **p, const char *e, int depth) {
    static const struct { const char *py, *json; } lit[] = {
        { "True", "true" }, { "False", "false" }, { "None", "null" },
        { "true", "true" }, { "false", "false" }, { "null", "null" },
    };
    const char *s = *p;
    if (depth > 32 || s >= e) return 0;
    if (*s == '\'' || *s == '"') return py_string(jb, p, e);
    if (*s == '{' || *s == '[') return py_container(jb, p, e, depth);
    const char *q = s;
    while (q < e && (isalnum((unsigned char)*q) || *q == '.' || *q == '-' || *q == '+')) q++;
    for (size_t i = 0; i < sizeof(lit) / sizeof(lit[0]); i++)
        if ((size_t)(q - s) == strlen(lit[i].py) && memcmp(s, lit[i].py, (size_t)(q - s)) == 0) {
            jb_raw(jb, lit[i].json);
            *p = q;
            return 1;
        }
    JsonValue *v = q > s ? json_value_parse(s, (size_t)(q - s), NULL, NULL, 0) : NULL;
    int ok = v && v->type == JV_NUM;
    json_value_free(v);
    char *num = ok ? dup_n(s, (size_t)(q - s)) : NULL;
    if (!num) return 0;
    jb_raw(jb, num);
    free(num);
    *p = q;
    return 1;
}

/* The arguments key=value, ... at *p, up to the call's ')', as a JSON
 * object into jb. Returns 1 with *p at the ')', or 0. */
static int py_args(JsonBuf *jb, const char **p, const char *e) {
    const char *s = *p;
    jb_raw(jb, "{");
    skip_ws(&s, e);
    for (int first = 1; s < e && *s != ')'; first = 0) {
        if (!first) {
            if (*s != ',') return 0;
            s++;
            skip_ws(&s, e);
        }
        const char *k = s;
        while (s < e && (isalnum((unsigned char)*s) || *s == '_')) s++;
        char *key = s > k && s < e && *s == '=' ? dup_n(k, (size_t)(s - k)) : NULL;
        if (!key) return 0;
        if (!first) jb_raw(jb, ",");
        jb_key(jb, key);
        free(key);
        s++;
        skip_ws(&s, e);
        if (!py_value(jb, &s, e, 0)) return 0;
        skip_ws(&s, e);
    }
    if (s == e) return 0;
    jb_raw(jb, "}");
    *p = s;
    return 1;
}

/* One call at *p, name(key=value, ...), into the stream. Returns 1 and moves
 * *p past it, or 0 (nothing added). */
static int py_call(ToolStream *ts, const char **p, const char *e) {
    const char *s = *p, *name = s;
    while (s < e && (isalnum((unsigned char)*s) || *s == '_' || *s == '-' || *s == '.')) s++;
    const char *name_end = s;
    if (name_end == name || s >= e || *s != '(') return 0;
    s++;
    JsonBuf jb;
    jb_init(&jb);
    int ok = py_args(&jb, &s, e);
    char *args = jb_finish(&jb);
    JsonValue *v = ok && args ? json_value_parse(args, strlen(args), NULL, NULL, 0) : NULL;
    free(args);
    ok = v && add_call(ts, name, (size_t)(name_end - name), v, NULL);
    json_value_free(v);
    if (ok) *p = s + 1;
    return ok;
}

/* The list [call, call, ...] in [s, e) (whitespace around it allowed) into
 * the stream. Returns 1 with the calls added, or 0 with none. */
static int py_list(ToolStream *ts, const char *s, const char *e) {
    int first = ts->n_calls, ok = 1;
    skip_ws(&s, e);
    if (s >= e || *s != '[') return 0;
    s++;
    skip_ws(&s, e);
    for (int k = 0; ok && s < e && *s != ']'; k++) {
        if (k) {
            ok = *s == ',';
            s++;
            skip_ws(&s, e);
        }
        ok = ok && py_call(ts, &s, e);
        skip_ws(&s, e);
    }
    ok = ok && s < e && *s == ']' && ts->n_calls > first;
    if (ok) {
        s++;
        skip_ws(&s, e);
        ok = s == e;
    }
    if (!ok) {
        for (int i = first; i < ts->n_calls; i++) {
            free(ts->calls[i].id); free(ts->calls[i].name); free(ts->calls[i].arguments);
            memset(&ts->calls[i], 0, sizeof(ts->calls[i]));
        }
        ts->n_calls = first;
    }
    return ok;
}

/* LFM2: buf starts at <|tool_call_start|>; the list runs to <|tool_call_end|>. */
static int lfm2_try(ToolStream *ts, int final) {
    const char *end = strstr(ts->buf, LF_CLOSE);
    if (!end && !final) return 0;
    size_t used = end ? (size_t)(end - ts->buf) + strlen(LF_CLOSE) : ts->len;
    if (!end || !py_list(ts, ts->buf + strlen(LF_OPEN), end)) put_content(ts, ts->buf, used);
    buf_drop(ts, used);
    ts->mode = TS_TEXT;
    return 1;
}

/* Phi-4-mini: buf starts at <|tool_call|>; a JSON list of {"name",
 * "arguments"} runs to <|/tool_call|>, or to the reply's end when the model
 * stops without it. Anything else comes back whole as content. */
static int phi4_try(ToolStream *ts, int final) {
    const char *end = strstr(ts->buf, PH_CLOSE);
    if (!end && !final) return 0;
    const char *s = ts->buf + strlen(GR_TAG), *e = end ? end : ts->buf + ts->len;
    size_t used = end ? (size_t)(end - ts->buf) + strlen(PH_CLOSE) : ts->len;
    JsonValue *v = json_value_parse(s, (size_t)(e - s), NULL, NULL, 0);
    int first = ts->n_calls, ok = v && v->type == JV_ARR && v->n > 0;
    for (int i = 0; ok && i < v->n; i++) ok = add_call_object(ts, &v->v[i]);
    json_value_free(v);
    if (!ok) {
        for (int i = first; i < ts->n_calls; i++) {
            free(ts->calls[i].id); free(ts->calls[i].name); free(ts->calls[i].arguments);
            memset(&ts->calls[i], 0, sizeof(ts->calls[i]));
        }
        ts->n_calls = first;
        put_content(ts, ts->buf, used);
    }
    buf_drop(ts, used);
    ts->mode = TS_TEXT;
    return 1;
}

/* Llama 4: the whole reply is the list, as Llama 3's whole reply is its JSON
 * call; <|python_start|> and <|python_end|> around it are dropped. */
static int llama4_try(ToolStream *ts, int final) {
    if (!final) return 0;
    const char *s = ts->buf, *e = ts->buf + ts->len;
    skip_ws(&s, e);
    (void)eat(&s, e, L4_PY_OPEN);
    const char *pe = find_in(s, e, L4_PY_CLOSE);
    int ok = py_list(ts, s, pe ? pe : e);
    if (ok && pe) {
        const char *t = pe + strlen(L4_PY_CLOSE);
        skip_ws(&t, e);
        ok = t == e;
    }
    if (!ok) put_content(ts, ts->buf, ts->len);
    buf_drop(ts, ts->len);
    ts->mode = TS_DONE;
    return 1;
}

/* Llama 4: a reply that starts (after whitespace) with '[' or the python
 * tag may be the call list and is held to the end; anything else is
 * content from the first byte. */
static void scan_llama4(ToolStream *ts) {
    const char *p = ts->buf, *e = ts->buf + ts->len;
    skip_ws(&p, e);
    if (p == e) return;
    size_t rest = (size_t)(e - p), tl = strlen(L4_PY_OPEN);
    if (*p == '[' || memcmp(p, L4_PY_OPEN, rest < tl ? rest : tl) == 0) {
        if (rest < tl && *p == '<') return;   /* maybe the tag: wait */
        ts->mode = TS_CALL;
        return;
    }
    ts->mode = TS_DONE;
    put_content(ts, ts->buf, ts->len);
    buf_drop(ts, ts->len);
}

/* ── Qwen XML ─────────────────────────────────────────────────────────── */

/* The schema of tool name's parameter key, or NULL. */
static const JsonValue *qx_prop(const ToolStream *ts, const char *name, size_t nlen,
                                const char *key) {
    for (int i = 0; ts->tools && ts->tools->type == JV_ARR && i < ts->tools->n; i++) {
        const JsonValue *fn = json_value_get(&ts->tools->v[i], "function");
        const JsonValue *n = json_value_get(fn, "name");
        if (!n || n->type != JV_STR || n->len != nlen || memcmp(n->s, name, nlen) != 0) continue;
        return json_value_get(json_value_get(json_value_get(fn, "parameters"), "properties"), key);
    }
    return NULL;
}

/* 1 when v (JSON text v[0..n), parsed as j) is of JSON type t, as
 * qwen4_detector.py _decode_value() checks it (lines 77-92): an integer
 * also from a whole float (3.0), a number from any number. */
static int qx_fits(const char *t, const JsonValue *j) {
    if (strcmp(t, "integer") == 0) {
        if (j->type != JV_NUM) return 0;
        if (!strpbrk(j->s, ".eE")) return 1;
        double d = strtod(j->s, NULL);
        return d == (double)(long long)d && d > -9.2e18 && d < 9.2e18;
    }
    if (strcmp(t, "number") == 0) return j->type == JV_NUM;
    if (strcmp(t, "boolean") == 0) return j->type == JV_BOOL;
    if (strcmp(t, "object") == 0) return j->type == JV_OBJ;
    if (strcmp(t, "array") == 0) return j->type == JV_ARR;
    if (strcmp(t, "null") == 0) return j->type == JV_NULL;
    return 0;
}

/* Writes into jb the value of one parameter from its text v[0..n): the raw
 * text unless the tool's schema types it. Typed, each of its types is
 * tried in the schema's order and the first that fits wins; "string" fits
 * any text, and text that fits none stays the raw string (the tool can
 * then refuse it). SGLang's qwen4_detector.py _decode_value() (lines 69-93)
 * converts the same way to the first non-null type only; trying the rest
 * is vLLM's OneOf (rust/src/parser/src/tool/parameters.rs:309-311). An
 * untyped value stays text, as vLLM's qwen3_coder parser and Qwen4's
 * README-tokenizer.md (lines 128-134) keep it; encoding_qwen4.py
 * _parse_parameters() json.loads every value, which would turn a string
 * parameter "123" into a number. */
static void qx_value(JsonBuf *jb, const JsonValue *prop, const char *v, size_t n) {
    const char *types[8];
    int nt = qx_types(prop, types, 8, 0);
    JsonValue *j = NULL;
    for (int i = 0; i < nt; i++) {
        if (strcmp(types[i], "string") == 0) break;
        if (!j) j = json_value_parse(v, n, NULL, NULL, 0);
        if (!j) break;
        if (!qx_fits(types[i], j)) continue;
        if (strcmp(types[i], "integer") == 0 && strpbrk(j->s, ".eE")) {
            jb_int(jb, (long long)strtod(j->s, NULL));
        } else {
            char *d = json_value_dump(j);
            jb_raw(jb, d ? d : "null");
            if (!d) jb->err = 1;
            free(d);
        }
        json_value_free(j);
        return;
    }
    json_value_free(j);
    char *s = dup_n(v, n);
    if (!s) { jb->err = 1; return; }
    jb_str(jb, s);
    free(s);
}

/* Qwen XML: buf starts at "<tool_call>". One call,
 * <tool_call>\n<function=N>\n<parameter=K>\nV\n</parameter>\n...
 * </function>\n</tool_call>, read as SGLang's qwen4_detector.py _CALL_RE and
 * _ARG_RE (lines 20-29) and vLLM's qwen_coder.rs (lines 250-301) read it:
 * a value runs to the first "</parameter>" and loses one newline at each
 * end; whitespace between the parts is skipped. A call that does not read
 * goes back as content. Returns 1 when a call was taken off buf, 0 when
 * more text is needed. */
typedef struct {
    const char *open, *close;           /* the section's markers */
    const char *func, *func_end;        /* a call's name follows func, up to func_end */
    const char *func_close;
    const char *param, *param_end;      /* a key follows param, up to param_end */
    const char *param_close;
    int many;                           /* several calls in one section */
    int dsml;                           /* DeepSeek V3.2/V4: string="true|false" types a value */
} XmlCallFmt;

static const XmlCallFmt QX_XML = { "<tool_call>", "</tool_call>", "<function=", ">",
                                   "</function>", "<parameter=", ">", "</parameter>", 0, 0 };
/* MiniMax-M2: <minimax:tool_call>, then per call <invoke name="N"><parameter
 * name="K">V</parameter>...</invoke>, read as SGLang's minimax_m2.py
 * _parse_block() (lines 478-503): the same value rules as Qwen XML's. */
static const XmlCallFmt MM_XML = { "<minimax:tool_call>", "</minimax:tool_call>",
                                   "<invoke name=\"", "\">", "</invoke>",
                                   "<parameter name=\"", "\"", "</parameter>", 1, 0 };
/* DeepSeek V3.2 (<｜DSML｜function_calls>) and V4 (<｜DSML｜tool_calls>): per call
 * <｜DSML｜invoke name="N"><｜DSML｜parameter name="K" string="true">V
 * </｜DSML｜parameter>...</｜DSML｜invoke>, read as SGLang's deepseekv32_detector.py
 * _parse_parameters_from_xml() (lines 133-190). */
static const XmlCallFmt DS32_XML = { "<｜DSML｜function_calls>", "</｜DSML｜function_calls>",
                                     "<｜DSML｜invoke name=\"", "\">", "</｜DSML｜invoke>",
                                     "<｜DSML｜parameter name=\"", "\"", "</｜DSML｜parameter>", 1, 1 };
static const XmlCallFmt DS4_XML = { "<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>",
                                    "<｜DSML｜invoke name=\"", "\">", "</｜DSML｜invoke>",
                                    "<｜DSML｜parameter name=\"", "\"", "</｜DSML｜parameter>", 1, 1 };

/* After a parameter's key and its closing quote: DSML's ` string="true"` or
 * ` string="false"` (*text set to 1 or 0), then ">"; else just ">" (*text
 * -1: typed by the schema). Returns 1 with *p past ">", or 0. */
static int xml_param_tail(const XmlCallFmt *f, const char **p, const char *e, int *text) {
    *text = -1;
    if (f->dsml) {
        skip_ws(p, e);
        if (eat(p, e, "string=\"true\"")) *text = 1;
        else if (eat(p, e, "string=\"false\"")) *text = 0;
        else return 0;
        skip_ws(p, e);
    }
    return eat(p, e, ">");
}

/* A DSML value: string="true" is the text, stripped; string="false" is JSON,
 * or the stripped text when it is not (deepseekv32_detector.py:171-184). */
static void dsml_value(JsonBuf *jb, int text, const char *v, const char *ve) {
    skip_ws(&v, ve);
    while (ve > v && isspace((unsigned char)ve[-1])) ve--;
    JsonValue *j = text ? NULL : json_value_parse(v, (size_t)(ve - v), NULL, NULL, 0);
    char *d = j ? json_value_dump(j) : NULL;
    json_value_free(j);
    if (d) { jb_raw(jb, d); free(d); return; }
    char *s = dup_n(v, (size_t)(ve - v));
    if (!s) { jb->err = 1; return; }
    jb_str(jb, s);
    free(s);
}

/* One call at *p (after whitespace): func N func_end, its parameters, then
 * func_close. Returns 1 with the call added and *p past it, or 0. */
static int xml_call(ToolStream *ts, const XmlCallFmt *f, const char **p, const char *e) {
    skip_ws(p, e);
    const char *s = *p;
    if (!eat(&s, e, f->func)) return 0;
    const char *name = s, *fe = find_in(s, e, f->func_end);
    /* V4 writes a call without arguments as <｜DSML｜invoke name="N"/>. */
    const char *sc = f->dsml ? find_in(s, e, "\"/>") : NULL;
    if (sc && (!fe || sc < fe)) {
        static const JsonValue none = { JV_OBJ, 0, NULL, 0, 0, NULL, NULL };
        if (sc == name || !add_call(ts, name, (size_t)(sc - name), &none, NULL)) return 0;
        *p = sc + 3;
        return 1;
    }
    if (!fe || fe == name) return 0;
    s = fe + strlen(f->func_end);
    /* DeepSeek V3.2 may write the arguments as one JSON object instead of
     * parameters (deepseekv32_detector.py:142-149). */
    const char *js = s;
    skip_ws(&js, e);
    if (f->dsml && js < e && *js == '{') {
        const char *je = NULL;
        JsonValue *a = json_value_parse(js, (size_t)(e - js), &je, NULL, 0);
        int ok = a && a->type == JV_OBJ && eat(&je, e, f->func_close) &&
                 add_call(ts, name, (size_t)(fe - name), a, NULL);
        json_value_free(a);
        if (ok) *p = je;
        return ok;
    }
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{");
    int ok = 1;
    for (int k = 0;; k++) {
        skip_ws(&s, e);
        if (eat(&s, e, f->func_close)) break;
        const char *key = s, *ke = eat(&key, e, f->param) ? find_in(key, e, f->param_end) : NULL;
        char *kz = ke && ke > key ? dup_n(key, (size_t)(ke - key)) : NULL;
        const char *v = ke ? ke + strlen(f->param_end) : NULL;
        int text = -1;
        if (kz && f->param_end[0] == '"' && !xml_param_tail(f, &v, e, &text)) v = NULL;
        const char *ve = kz && v ? find_in(v, e, f->param_close) : NULL;
        if (!ve) { free(kz); ok = 0; break; }
        s = ve + strlen(f->param_close);
        if (k) jb_raw(&jb, ",");
        jb_key(&jb, kz);
        if (f->dsml) {
            free(kz);
            dsml_value(&jb, text, v, ve);
            continue;
        }
        if (v < ve && *v == '\n') v++;
        if (ve > v && ve[-1] == '\n') ve--;
        if (ve > v && ve[-1] == '\r') ve--;
        qx_value(&jb, qx_prop(ts, name, (size_t)(fe - name), kz), v, (size_t)(ve - v));
        free(kz);
    }
    jb_raw(&jb, "}");
    char *args = jb_finish(&jb);
    JsonValue *a = ok && args ? json_value_parse(args, strlen(args), NULL, NULL, 0) : NULL;
    if (ok && !args) ts->oom = 1;
    ok = a && add_call(ts, name, (size_t)(fe - name), a, NULL);
    json_value_free(a);
    free(args);
    if (ok) *p = s;
    return ok;
}

/* Qwen XML and MiniMax-M2: buf starts at the section's open marker. The
 * section is read once its close marker arrives (or at the reply's end);
 * any call in it that does not read makes the whole section content. */
static int xml_section_try(ToolStream *ts, int final, const XmlCallFmt *f) {
    const char *close = strstr(ts->buf, f->close);
    if (!close && !final) return 0;
    const char *p = ts->buf + strlen(f->open), *e = close ? close : ts->buf + ts->len;
    int first = ts->n_calls, ok = xml_call(ts, f, &p, e);
    while (ok && f->many) {
        skip_ws(&p, e);
        if (p == e) break;
        ok = xml_call(ts, f, &p, e);
    }
    skip_ws(&p, e);
    ok = ok && p == e;
    if (!ok) {
        for (int i = first; i < ts->n_calls; i++) {
            free(ts->calls[i].id); free(ts->calls[i].name); free(ts->calls[i].arguments);
            memset(&ts->calls[i], 0, sizeof(ts->calls[i]));
        }
        ts->n_calls = first;
    }
    size_t used = close ? (size_t)(close - ts->buf) + strlen(f->close) : ts->len;
    if (!ok) put_content(ts, ts->buf, used);
    buf_drop(ts, used);
    ts->mode = TS_TEXT;
    return 1;
}

/* Qwen3-Coder's call without <tool_call> (bare_calls): buf starts at
 * "<function=N>" (scan_qwen_bare). The call runs to the first "</function>"
 * after which it reads, so a parameter value holding "</function>" stays in
 * the value, as llama.cpp's qwen3-coder.cpp reads a value up to its
 * "</parameter>"; a "</tool_call>" after it (whitespace between) goes with
 * the call when the model writes one (qwen3-coder.cpp:177-181). Until one
 * reads, the call is held for a later "</function>" (step() bounds what is
 * held by TOOL_MAX_PENDING); at the reply's end, or after 8 tries, a call
 * that does not read goes back as content up to its first "</function>".
 * Returns 1 when the text was taken off buf, 0 when more is needed.
 * shortcut: at most 8 "</function>" are tried (each try parses the call
 * again, on every piece while it is held), raise it if a model writes more. */
static int qwen_bare_try(ToolStream *ts, int final) {
    const char *end = ts->buf + ts->len, *e = NULL, *p = ts->buf;
    size_t fl = strlen(QX_XML.func_close), cl = strlen(QX_XML.close);
    int ok = 0, tries = 0;
    for (const char *fc = strstr(ts->buf, QX_XML.func_close); fc && !ok && tries < 8;
         fc = strstr(fc + fl, QX_XML.func_close), tries++) {
        e = fc + fl;
        p = ts->buf;
        /* Whitespace, or the start of "</tool_call>", may still become the close. */
        const char *t = e;
        skip_ws(&t, end);
        size_t rest = (size_t)(end - t);
        if (!final && rest < cl && memcmp(t, QX_XML.close, rest) == 0) return 0;
        ok = xml_call(ts, &QX_XML, &p, e);
    }
    if (!ok && !final && tries < 8) return 0;
    if (!ok) {
        const char *fc = strstr(ts->buf, QX_XML.func_close);
        e = fc ? fc + fl : end;
    }
    const char *t = e;
    skip_ws(&t, end);
    int closed = (size_t)(end - t) >= cl && memcmp(t, QX_XML.close, cl) == 0;
    size_t used = (size_t)((ok && closed ? t + cl : e) - ts->buf);
    if (!ok) put_content(ts, ts->buf, used);
    buf_drop(ts, used);
    ts->mode = TS_TEXT;
    return 1;
}

static int qwen_xml_try(ToolStream *ts, int final) {
    if (strncmp(ts->buf, QX_XML.open, strlen(QX_XML.open)) != 0) return qwen_bare_try(ts, final);
    return xml_section_try(ts, final, &QX_XML);
}

static int minimax_try(ToolStream *ts, int final) {
    return xml_section_try(ts, final, &MM_XML);
}


/* GigaChat: buf starts at either marker, then one {"name", "arguments"}
 * object; text after it may be only whitespace and a closing <|message_sep|>.
 * Read at the reply's end (one call per turn), else back as content. */
static int gigachat_try(ToolStream *ts, int final) {
    if (!final) return 0;
    const char *s = ts->buf, *e = ts->buf + ts->len, *end = NULL;
    if (!eat(&s, e, GC31_CALL)) (void)eat(&s, e, GC3_CALL);
    JsonValue *v = json_value_parse(s, (size_t)(e - s), &end, NULL, 0);
    if (v) (void)eat(&end, e, "<|message_sep|>");
    if (v) skip_ws(&end, e);
    int ok = v && end == e && v->type == JV_OBJ && json_value_get(v, "arguments") &&
             add_call_object(ts, v);
    json_value_free(v);
    if (!ok) put_content(ts, ts->buf, ts->len);
    buf_drop(ts, ts->len);
    ts->mode = TS_TEXT;
    return 1;
}

/* GigaChat's text: content until either call marker (GigaChat3's begins
 * with the <|message_sep|> that would end the content message). */
static void scan_gigachat(ToolStream *ts) {
    const char *m3 = strstr(ts->buf, GC3_CALL), *m31 = strstr(ts->buf, GC31_CALL);
    const char *m = m3 && (!m31 || m3 < m31) ? m3 : m31;
    if (m) {
        put_content(ts, ts->buf, (size_t)(m - ts->buf));
        buf_drop(ts, (size_t)(m - ts->buf));
        ts->mode = TS_CALL;
        return;
    }
    size_t h3 = partial_tail(ts->buf, ts->len, GC3_CALL);
    size_t h31 = partial_tail(ts->buf, ts->len, GC31_CALL);
    size_t hold = h3 > h31 ? h3 : h31;
    put_content(ts, ts->buf, ts->len - hold);
    buf_drop(ts, ts->len - hold);
}

/* Harmony: the reasoning side (keep_reasoning), as put_content. */
static void put_reason(ToolStream *ts, const char *s, size_t n) {
    if (ts->oom || n == 0) return;
    if (ts->rlen + n + 1 > ts->rcap) {
        size_t cap = ts->rcap ? ts->rcap * 2 : 256;
        while (cap < ts->rlen + n + 1) cap *= 2;
        char *nr = (char *)realloc(ts->reason, cap);
        if (!nr) { ts->oom = 1; return; }
        ts->reason = nr;
        ts->rcap = cap;
    }
    memcpy(ts->reason + ts->rlen, s, n);
    ts->rlen += n;
    ts->reason[ts->rlen] = '\0';
}

/* 1 when [p, e) starts with lit; *p moves past it. */
static int eat(const char **p, const char *e, const char *lit) {
    size_t n = strlen(lit);
    if ((size_t)(e - *p) < n || memcmp(*p, lit, n) != 0) return 0;
    *p += n;
    return 1;
}

/* A harmony header, from after <|start|>assistant (or the reply's start)
 * to <|message|>: [ to=R]<|channel|>C[ to=R][ [<|constrain|>]T]. The
 * recipient may sit in either place (gpt-oss.cpp:110-121). */
typedef struct {
    const char *chan, *to;   /* channel name and recipient (NULL: none) */
    size_t chan_len, to_len;
} HmHeader;

static void hm_recipient(const char **p, const char *e, HmHeader *h) {
    if (!eat(p, e, " to=")) return;
    h->to = *p;
    while (*p < e && **p != ' ' && **p != '<') (*p)++;
    h->to_len = (size_t)(*p - h->to);
}

/* Parses the header in [p, e) (e at <|message|>). Returns 0 when it is
 * not one. */
static int hm_header(const char *p, const char *e, HmHeader *h) {
    memset(h, 0, sizeof(*h));
    hm_recipient(&p, e, h);
    if (!eat(&p, e, HM_CHANNEL)) return 0;
    h->chan = p;
    while (p < e && *p != ' ' && *p != '<') p++;
    h->chan_len = (size_t)(p - h->chan);
    if (!h->to) hm_recipient(&p, e, h);
    if (eat(&p, e, " ")) {
        (void)eat(&p, e, "<|constrain|>");
        while (p < e && (isalnum((unsigned char)*p) || *p == '_' || *p == '-')) p++;
    }
    return p == e && h->chan_len > 0;
}

static int hm_is(const char *s, size_t n, const char *lit) {
    return n == strlen(lit) && memcmp(s, lit, n) == 0;
}

/* 1 when the n bytes at s could begin lit (or begin with it). */
static int hm_prefix(const char *s, size_t n, const char *lit) {
    size_t l = strlen(lit);
    return memcmp(s, lit, n < l ? n : l) == 0;
}

/* Where a message's header starts in [b, e): past <|start|>assistant and
 * the stray <|channel|>commentary[ to=assistant] gpt-oss-20b sometimes
 * writes before the real header (gpt-oss.cpp:76-78). */
static const char *hm_start(const char *b, const char *e) {
    const char *p = b;
    (void)eat(&p, e, HM_START);
    const char *q = p;
    if (eat(&q, e, "<|channel|>commentary")) {
        (void)eat(&q, e, " to=assistant");
        const char *c = q;
        if (eat(&c, e, HM_CHANNEL)) p = q;
    }
    return p;
}

/* Harmony: the side a message's body goes to. */
enum { HM_BODY_CONTENT = 1, HM_BODY_REASON, HM_BODY_RAW };

/* Harmony, at a message's header (after any <|start|>assistant): reads
 * the header once it is whole. A call to functions.N is held to the end of
 * the reply (<|call|> ends it); any other message's body streams to its
 * side (ts->hm_body). Returns 1 when buf changed, 0 when it needs more. */
static int harmony_head(ToolStream *ts, int final) {
    const char *b = ts->buf, *e = ts->buf + ts->len, *p = hm_start(b, e), *s = b;
    (void)eat(&s, e, HM_START);
    /* A header starts with its channel or recipient and is short: its
     * <|message|> must start within HM_HEAD_MAX bytes. Text that cannot
     * be one is not harmony and need not wait. The window is fixed, not
     * what has arrived, so the verdict does not depend on how the reply
     * was split into pieces. */
    const size_t window = HM_HEAD_MAX + strlen(HM_MESSAGE);
    size_t rest = (size_t)(e - p);
    const char *msg = find_in(p, rest < window ? e : p + window, HM_MESSAGE);
    int head_like = hm_prefix(b, ts->len, HM_START) || hm_prefix(p, rest, HM_CHANNEL) ||
                    hm_prefix(p, rest, " to=");
    if (!msg && !final && head_like && rest < window) return 0;
    HmHeader h;
    if (!msg || !hm_header(p, msg, &h)) {
        /* Not harmony: the rest of the reply is content, as written. */
        ts->mode = TS_DONE;
        return 1;
    }
    const char *body = msg + strlen(HM_MESSAGE);
    int call = !ts->calls_off && h.to && h.to_len > strlen(HM_FUNCTIONS) &&
               memcmp(h.to, HM_FUNCTIONS, strlen(HM_FUNCTIONS)) == 0;
    if (call) {
        ts->mode = TS_CALL;
        return 1;
    }
    int analysis = hm_is(h.chan, h.chan_len, "analysis");
    if (analysis && !ts->keep_reasoning) {
        /* reasoning_format none: the channels stay in the content raw. */
        ts->hm_body = HM_BODY_RAW;
        put_content(ts, s, (size_t)(body - s));
    } else if (analysis) {
        ts->hm_body = HM_BODY_REASON;
    } else if (h.to) {
        /* A recipient that is not a function (a built-in tool): kept as written. */
        ts->hm_body = HM_BODY_RAW;
        put_content(ts, s, (size_t)(body - s));
    } else {
        ts->hm_body = HM_BODY_CONTENT;
    }
    buf_drop(ts, (size_t)(body - b));
    return 1;
}

/* Harmony, in a message's body: streams it to its side up to <|end|>,
 * holding a tail that may be the start of the marker. Returns 1 at the
 * message's end (the next one's header follows), 0 when it needs more. */
static int harmony_body(ToolStream *ts, int final) {
    const char *end = find_in(ts->buf, ts->buf + ts->len, HM_END);
    size_t n = end ? (size_t)(end - ts->buf)
             : final ? ts->len : ts->len - partial_tail(ts->buf, ts->len, HM_END);
    if (ts->hm_body == HM_BODY_REASON) put_reason(ts, ts->buf, n);
    else put_content(ts, ts->buf, n);
    if (end && ts->hm_body == HM_BODY_RAW) put_content(ts, end, strlen(HM_END));
    buf_drop(ts, end ? n + strlen(HM_END) : n);
    if (!end) return 0;
    ts->hm_body = 0;
    return 1;
}

/* Harmony, in a call (buf from its header): at the reply's end, the call,
 * or the message as content when its arguments are not a JSON object. */
static int harmony_call(ToolStream *ts, int final) {
    if (!final) return 0;
    const char *b = ts->buf, *e = ts->buf + ts->len, *p = hm_start(b, e);
    const char *msg = find_in(p, e, HM_MESSAGE);
    HmHeader h;
    int ok = msg && hm_header(p, msg, &h) && h.to;
    const char *body = ok ? msg + strlen(HM_MESSAGE) : e;
    JsonValue *a = ok ? json_value_parse(body, (size_t)(e - body), NULL, NULL, 0) : NULL;
    const size_t fl = strlen(HM_FUNCTIONS);
    ok = a && a->type == JV_OBJ && add_call(ts, h.to + fl, h.to_len - fl, a, NULL);
    json_value_free(a);
    if (!ok) put_content(ts, b, ts->len);
    buf_drop(ts, ts->len);
    ts->mode = TS_TEXT;
    return 1;
}

/* GLM: buf starts at "<tool_call>". One call, <tool_call>N<arg_key>K</arg_key>
 * <arg_value>V</arg_value>...</tool_call> with optional newlines between the
 * parts (GLM-4.6 writes them, GLM-4.7 does not), read as SGLang's
 * glm4_moe_detector.py func_detail_regex and func_arg_regex (lines 177-184):
 * the name runs to the first newline or <arg_key>, a key and a value to their
 * closing tags. Each value is typed by the tool's schema as Qwen XML's are. */
static int glm_try(ToolStream *ts, int final) {
    const char *close = strstr(ts->buf, HERMES_CLOSE);
    if (!close && !final) return 0;
    const char *p = ts->buf + strlen(HERMES_OPEN), *e = close ? close : ts->buf + ts->len;
    skip_ws(&p, e);
    const char *name = p;
    while (p < e && *p != '\n' && *p != '<') p++;
    const char *ne = p;
    while (ne > name && (ne[-1] == ' ' || ne[-1] == '\r')) ne--;
    int ok = ne > name;
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{");
    for (int k = 0; ok; k++) {
        skip_ws(&p, e);
        if (p == e) break;
        const char *ks = eat(&p, e, GLM_KEY) ? p : NULL;
        const char *ke = ks ? find_in(ks, e, GLM_KEY_END) : NULL;
        if (!ke) { ok = 0; break; }
        p = ke + strlen(GLM_KEY_END);
        skip_ws(&p, e);
        const char *vs = eat(&p, e, GLM_VALUE) ? p : NULL;
        const char *ve = vs ? find_in(vs, e, GLM_VALUE_END) : NULL;
        if (!ve) { ok = 0; break; }
        p = ve + strlen(GLM_VALUE_END);
        char *kz = dup_n(ks, (size_t)(ke - ks));
        if (!kz) { ts->oom = 1; ok = 0; break; }
        if (k) jb_raw(&jb, ",");
        jb_key(&jb, kz);
        qx_value(&jb, qx_prop(ts, name, (size_t)(ne - name), kz), vs, (size_t)(ve - vs));
        free(kz);
    }
    jb_raw(&jb, "}");
    char *args = jb_finish(&jb);
    JsonValue *a = ok && args ? json_value_parse(args, strlen(args), NULL, NULL, 0) : NULL;
    if (ok && !args) ts->oom = 1;
    ok = a && add_call(ts, name, (size_t)(ne - name), a, NULL);
    json_value_free(a);
    free(args);
    size_t used = close ? (size_t)(close - ts->buf) + strlen(HERMES_CLOSE) : ts->len;
    if (!ok) put_content(ts, ts->buf, used);
    buf_drop(ts, used);
    ts->mode = TS_TEXT;
    return 1;
}

/* DeepSeek and Kimi: buf starts at the section marker; the calls follow it,
 * each from its marker to its end marker, then the section's end marker.
 * Takes the whole section off buf once it is complete (or at the reply's
 * end): returns 1, 0 when more text is needed. A call that does not parse
 * makes the whole section content, as written. */
typedef struct {
    const char *section_end, *call, *call_end;
    /* Reads one call's text [s, e) into the stream; 0 when it is not one. */
    int (*one)(ToolStream *ts, const char *s, const char *e);
} SectionFmt;

static int section_try(ToolStream *ts, int final, const char *section, const SectionFmt *f) {
    const char *end = strstr(ts->buf, f->section_end);
    if (!end && !final) return 0;
    const char *p = ts->buf + strlen(section), *e = end ? end : ts->buf + ts->len;
    int first = ts->n_calls, ok = 1, any = 0;
    for (;;) {
        skip_ws(&p, e);
        if (p == e) break;
        const char *s = eat(&p, e, f->call) ? p : NULL;
        const char *ce = s ? find_in(s, e, f->call_end) : NULL;
        if (!ce || !f->one(ts, s, ce)) { ok = 0; break; }
        any = 1;
        p = ce + strlen(f->call_end);
    }
    ok = ok && any && !ts->oom;
    if (!ok) {
        /* Undo the calls this section added: it comes back whole. */
        for (int i = first; i < ts->n_calls; i++) {
            free(ts->calls[i].id); free(ts->calls[i].name); free(ts->calls[i].arguments);
            memset(&ts->calls[i], 0, sizeof(ts->calls[i]));
        }
        ts->n_calls = first;
    }
    size_t used = end ? (size_t)(end - ts->buf) + strlen(f->section_end) : ts->len;
    if (!ok) put_content(ts, ts->buf, used);
    buf_drop(ts, used);
    ts->mode = TS_TEXT;
    return 1;
}

/* DeepSeek: [function<｜tool▁sep｜>]N, then <｜tool▁sep｜>{...} (V3.1) or
 * "\n```json\n{...}\n```" (V3, R1), as SGLang's deepseekv31_detector.py and
 * deepseekv3_detector.py func_detail_regex (line 50 in each) read it. */
static int ds_one(ToolStream *ts, const char *s, const char *e) {
    const char *sep = find_in(s, e, DS_SEP);
    if (!sep) return 0;
    if (sep - s == 8 && memcmp(s, "function", 8) == 0) {
        s = sep + strlen(DS_SEP);
        sep = NULL;
    }
    const char *name = s, *ne, *a, *ae = e;
    if (sep) {                                     /* V3.1: N<｜tool▁sep｜>{...} */
        ne = sep;
        a = sep + strlen(DS_SEP);
    } else {                                       /* V3, R1: N\n```json\n{...}\n``` */
        const char *fence = find_in(s, e, "```json");
        if (!fence) return 0;
        ne = fence;
        a = fence + strlen("```json");
        while (ae > a && (ae[-1] == '\n' || ae[-1] == ' ' || ae[-1] == '\r')) ae--;
        if (ae - a < 3 || memcmp(ae - 3, "```", 3) != 0) return 0;
        ae -= 3;
    }
    while (ne > name && (ne[-1] == '\n' || ne[-1] == ' ')) ne--;
    if (ne == name) return 0;
    JsonValue *v = json_value_parse(a, (size_t)(ae - a), NULL, NULL, 0);
    int ok = v && v->type == JV_OBJ && add_call(ts, name, (size_t)(ne - name), v, NULL);
    json_value_free(v);
    return ok;
}

/* Kimi: functions.N:I<|tool_call_argument_begin|>{...}; the "functions."
 * prefix is optional and the index is the call's id, as the template
 * writes it (llama.cpp's kimi-k2.cpp:88-95, SGLang's kimik2_detector.py
 * tool_call_id_regex, line 85). */
static int kimi_one(ToolStream *ts, const char *s, const char *e) {
    const char *a = find_in(s, e, KIMI_ARGS);
    if (!a) return 0;
    const char *id = s, *ie = a;
    while (id < ie && *id == ' ') id++;
    while (ie > id && ie[-1] == ' ') ie--;
    const char *name = id;
    if (ie - name > 10 && memcmp(name, "functions.", 10) == 0) name += 10;
    const char *colon = ie;
    while (colon > name && colon[-1] != ':') colon--;
    if (colon == name || colon == ie) return 0;
    for (const char *d = colon; d < ie; d++)
        if (!isdigit((unsigned char)*d)) return 0;
    char cid[96];
    if ((size_t)(ie - id) >= sizeof(cid)) return 0;
    memcpy(cid, id, (size_t)(ie - id));
    cid[ie - id] = '\0';
    a += strlen(KIMI_ARGS);
    JsonValue *v = json_value_parse(a, (size_t)(e - a), NULL, NULL, 0);
    int ok = v && v->type == JV_OBJ && add_call(ts, name, (size_t)(colon - 1 - name), v, cid);
    json_value_free(v);
    return ok;
}

/* The section reader of TOOL_FMT_DEEPSEEK and TOOL_FMT_KIMI. */
static int deepseek_try(ToolStream *ts, int final) {
    const SectionFmt f = { DS_CALLS_END, DS_CALL, DS_CALL_END, ds_one };
    return section_try(ts, final, DS_CALLS, &f);
}

static int kimi_try(ToolStream *ts, int final) {
    const SectionFmt f = { KIMI_SECTION_END, KIMI_CALL, KIMI_CALL_END, kimi_one };
    return section_try(ts, final, KIMI_SECTION, &f);
}

/* 1 when the offered tools have one called name (none offered: no). */
static int ts_offers(const ToolStream *ts, const char *name) {
    for (int i = 0; ts->tools && ts->tools->type == JV_ARR && i < ts->tools->n; i++)
        if (json_value_is_str(json_value_get(json_value_get(&ts->tools->v[i], "function"), "name"),
                              name))
            return 1;
    return 0;
}

/* Command-R and Command-R7B: v, a JSON list of {"tool_name": N,
 * "parameters": {...}} objects (R7B's also have a "tool_call_id", its index,
 * which is not kept: R7B's template writes the index back itself, so a
 * fresh id per call serves). Command-R's template offers a
 * `directly-answer` pseudo-tool for "no tool needed"; a call to it is dropped
 * unless the client offered a tool of that name, and a list of nothing else
 * is not a call (the reply stays as written: the model chose to answer, and
 * that answer is not in this reply). Returns 1 with the calls added, 0
 * (none added) when v is not such a list. */
static int cohere_list(ToolStream *ts, const JsonValue *v) {
    int ok = v && v->type == JV_ARR && v->n > 0, real = 0;
    for (int i = 0; ok && i < v->n; i++) {
        const JsonValue *n = json_value_get(&v->v[i], "tool_name");
        const JsonValue *a = json_value_get(&v->v[i], "parameters");
        ok = n && n->type == JV_STR && n->len > 0 && (!a || a->type == JV_OBJ);
        real += ok && (!json_value_is_str(n, "directly-answer") ||
                       ts_offers(ts, "directly-answer"));
    }
    for (int i = 0; ok && real && i < v->n; i++) {
        const JsonValue *n = json_value_get(&v->v[i], "tool_name");
        if (json_value_is_str(n, "directly-answer") && !ts_offers(ts, "directly-answer")) continue;
        ok = add_call(ts, n->s, n->len, json_value_get(&v->v[i], "parameters"), NULL);
    }
    return ok && real;
}

/* Command-R: buf starts at "Action:". A ```json fence must follow (after
 * whitespace); anything else makes the marker content at once. The list is
 * read once a closing ``` follows it, or at the reply's end; a ``` inside a
 * string of the list leaves it incomplete, so it waits for the next one. */
static int command_r_try(ToolStream *ts, int final) {
    const char *p = ts->buf + strlen(CR_ACTION), *e = ts->buf + ts->len;
    /* A call's text runs to the next "Action:" at most, so a later call
     * that arrived in the same piece cannot change how this one reads (as
     * mistral_try). */
    const char *next = strstr(p, CR_ACTION);
    if (next) e = next;
    skip_ws(&p, e);
    size_t rest = (size_t)(e - p), fl = strlen(CR_FENCE);
    if (rest < fl && memcmp(p, CR_FENCE, rest) == 0 && !final && !next) return 0;
    if (rest < fl || memcmp(p, CR_FENCE, fl) != 0) {
        put_content(ts, ts->buf, strlen(CR_ACTION));
        buf_drop(ts, strlen(CR_ACTION));
        ts->mode = TS_TEXT;
        return 1;
    }
    const char *body = p + fl, *end = NULL;
    if (!final && !next && !find_in(body, e, "```")) return 0;
    JsonValue *v = json_value_parse(body, (size_t)(e - body), &end, NULL, 0);
    if (!v && !final && !next) return 0;
    int closed = v && eat(&end, e, "```");
    if (v && !closed && !final && !next && (size_t)(e - end) < 3 &&
        memcmp(end, "```", (size_t)(e - end)) == 0) {
        json_value_free(v);
        return 0;
    }
    size_t used = closed ? (size_t)(end - ts->buf) : (size_t)(e - ts->buf);
    /* Not a call, and no next marker in yet: a tail that may be the next
     * marker's first bytes stays held, or that call would go out as
     * content with them. */
    if (!closed && !next && !final) used -= partial_tail(ts->buf, used, CR_ACTION);
    if (!closed || !cohere_list(ts, v)) put_content(ts, ts->buf, used);
    json_value_free(v);
    buf_drop(ts, used);
    ts->mode = TS_TEXT;
    return 1;
}

/* Command-R7B: buf starts at <|START_ACTION|>; the list runs to <|END_ACTION|>. */
static int command_r7b_try(ToolStream *ts, int final) {
    const char *end = strstr(ts->buf, C7_ACTION_END);
    if (!end && !final) return 0;
    size_t used = end ? (size_t)(end - ts->buf) + strlen(C7_ACTION_END) : ts->len;
    const char *s = ts->buf + strlen(C7_ACTION);
    JsonValue *v = end ? json_value_parse(s, (size_t)(end - s), NULL, NULL, 0) : NULL;
    if (!v || !cohere_list(ts, v)) put_content(ts, ts->buf, used);
    json_value_free(v);
    buf_drop(ts, used);
    ts->mode = TS_TEXT;
    return 1;
}

/* Command-R7B's text: its answer comes wrapped in <|START_RESPONSE|> ...
 * <|END_RESPONSE|> (Cohere2MoE: <|START_TEXT|> ... <|END_TEXT|>), which are
 * dropped (llama.cpp's cohere2moe.cpp keeps only the body, with
 * reasoning_format none too); <|START_ACTION|> starts a call unless calls
 * are off. Content goes out up to the first marker, or up to a tail that
 * may begin one. */
static void scan_command_r7b(ToolStream *ts) {
    static const char *const wrap[] = { "<|START_RESPONSE|>", "<|END_RESPONSE|>",
                                        "<|START_TEXT|>", "<|END_TEXT|>" };
    const size_t n_wrap = sizeof(wrap) / sizeof(wrap[0]);
    size_t from = 0;
    while (from < ts->len) {
        const char *b = ts->buf, *e = b + ts->len, *p = memchr(b + from, '<', ts->len - from);
        if (!p) break;
        const char *q = p;
        if (!ts->calls_off && eat(&q, e, C7_ACTION)) {
            put_content(ts, b, (size_t)(p - b));
            buf_drop(ts, (size_t)(p - b));
            ts->mode = TS_CALL;
            return;
        }
        size_t k = 0;
        while (k < n_wrap && !eat(&q, e, wrap[k])) k++;
        if (k == n_wrap) { from = (size_t)(p - b) + 1; continue; }
        put_content(ts, b, (size_t)(p - b));
        buf_drop(ts, (size_t)(q - b));
        from = 0;
    }
    size_t hold = ts->calls_off ? 0 : partial_tail(ts->buf, ts->len, C7_ACTION);
    for (size_t k = 0; k < n_wrap; k++) {
        size_t h = partial_tail(ts->buf, ts->len, wrap[k]);
        if (h > hold) hold = h;
    }
    put_content(ts, ts->buf, ts->len - hold);
    buf_drop(ts, ts->len - hold);
}

/* Every format but Llama 3 and harmony: content until a marker. */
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

/* Qwen3-Coder (bare_calls): content until "<tool_call>" or the full
 * "<function=N>" of an offered tool N, whichever comes first. "<function"
 * alone stays content: normal text writes it (#include <functional>). */
static void scan_qwen_bare(ToolStream *ts) {
    const char *m = strstr(ts->buf, HERMES_OPEN);
    size_t hold = partial_tail(ts->buf, ts->len, HERMES_OPEN);
    for (int i = 0; ts->tools && ts->tools->type == JV_ARR && i < ts->tools->n; i++) {
        const JsonValue *n = json_value_get(json_value_get(&ts->tools->v[i], "function"), "name");
        if (!n || n->type != JV_STR || n->len > TOOL_MAX_NAME) continue;
        char op[TOOL_MAX_NAME + 16];
        snprintf(op, sizeof(op), "%s%.*s%s", QX_XML.func, (int)n->len, n->s, QX_XML.func_end);
        const char *f = strstr(ts->buf, op);
        if (f && (!m || f < m)) m = f;
        size_t h = partial_tail(ts->buf, ts->len, op);
        if (h > hold) hold = h;
    }
    if (m) {
        put_content(ts, ts->buf, (size_t)(m - ts->buf));
        buf_drop(ts, (size_t)(m - ts->buf));
        ts->mode = TS_CALL;
        return;
    }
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

/* Harmony's loop (step() for TOOL_FMT_HARMONY): header, body, header, ...
 * until the reply ends in a call or in a message that is not harmony. */
static void harmony_step(ToolStream *ts, int final) {
    for (int guard = 0; guard < TOOL_MAX_CALLS * 4 && !ts->oom; guard++) {
        if (ts->mode == TS_DONE) {
            put_content(ts, ts->buf, ts->len);
            buf_drop(ts, ts->len);
            return;
        }
        if (ts->mode == TS_CALL && ts->len > TOOL_MAX_PENDING) ts->mode = TS_DONE;
        int more = ts->mode == TS_CALL ? harmony_call(ts, final)
                 : ts->hm_body ? harmony_body(ts, final) : harmony_head(ts, final);
        if (!more || (ts->len == 0 && ts->mode != TS_DONE)) return;
    }
}

/* Inkling 2's reply (step() for TOOL_FMT_INKLING): message blocks, each
 * [<|message_model|>] then a kind marker and a body to <|end_message|>.
 * The reply's first block has its header in the prompt (llama.cpp's
 * inkling.cpp writes it), so a block may start at its kind. Thinking goes
 * to the reasoning with keep_reasoning, else into the content with its
 * markers; text to the content; a call (N<|content_invoke_tool_json|>
 * {"name": N, "args": {...}}) to the calls unless calls_off. Text outside
 * any block (a model that drops the markers) is content as it is. The
 * stream keeps its place in hm_body: 0 between blocks, an HM_BODY_* inside
 * one, TS_CALL mode inside a call. */
static int inkling_call(ToolStream *ts, int final) {
    const char *e = ts->buf + ts->len;
    const char *end = find_in(ts->buf, e, IK_END);
    if (!end && !final) return 0;
    const char *body_end = end ? end : e;
    const char *m = find_in(ts->buf, body_end, IK_CALL);
    int ok = 0;
    if (m && !ts->calls_off) {
        const char *s = m + strlen(IK_CALL);
        JsonValue *v = json_value_parse(s, (size_t)(body_end - s), NULL, NULL, 0);
        const JsonValue *name = json_value_get(v, "name");
        const JsonValue *args = json_value_get(v, "args");
        ok = v && v->type == JV_OBJ && name && name->type == JV_STR && name->len > 0 &&
             (!args || args->type == JV_OBJ) &&
             add_call(ts, name->s, name->len, args, NULL);
        json_value_free(v);
    }
    const size_t used = end ? (size_t)(end - ts->buf) + strlen(IK_END) : ts->len;
    if (!ok) put_content(ts, ts->buf, used);   /* malformed or calls off: as content */
    buf_drop(ts, used);
    ts->mode = TS_TEXT;
    return 1;
}

/* A block's body up to <|end_message|> (held back while the tail may be
 * its start), to its side; returns 1 at the block's end. */
static int inkling_body(ToolStream *ts, int final) {
    const char *e = ts->buf + ts->len;
    const char *end = find_in(ts->buf, e, IK_END);
    size_t n = end ? (size_t)(end - ts->buf)
                   : ts->len - (final ? 0 : partial_tail(ts->buf, ts->len, IK_END));
    if (ts->hm_body == HM_BODY_REASON) put_reason(ts, ts->buf, n);
    else put_content(ts, ts->buf, n);
    if (end && ts->hm_body == HM_BODY_RAW) put_content(ts, IK_END, strlen(IK_END));
    buf_drop(ts, n + (end ? strlen(IK_END) : 0));
    if (end) ts->hm_body = 0;
    return end != NULL;
}

/* Between blocks: a header (dropped), then the block's kind. Returns 1
 * when it moved on, 0 when it needs more text. */
static int inkling_head(ToolStream *ts, int final) {
    const char *p = ts->buf, *e = ts->buf + ts->len;
    if (eat(&p, e, IK_HEAD)) { buf_drop(ts, (size_t)(p - ts->buf)); return 1; }
    static const char *const marks[] = { "<|message_model|>", "<|content_thinking|>",
                                         "<|content_text|>", "<|content_model_end_sampling|>" };
    /* A tail that may still become a marker waits. */
    for (size_t k = 0; !final && k < sizeof(marks) / sizeof(marks[0]); k++) {
        const size_t m = strlen(marks[k]);
        if ((size_t)(e - p) < m && memcmp(p, marks[k], (size_t)(e - p)) == 0) return 0;
    }
    if (eat(&p, e, IK_STOP)) { buf_drop(ts, (size_t)(p - ts->buf)); return 1; }
    if (eat(&p, e, IK_THINK)) {
        /* Without reasoning extraction the block stays in the content with
         * its markers, as llama.cpp's inkling.cpp keeps it (and as a
         * <think> block stays in a Qwen reply). */
        if (ts->keep_reasoning) {
            ts->hm_body = HM_BODY_REASON;
            buf_drop(ts, (size_t)(p - ts->buf));
        } else {
            ts->hm_body = HM_BODY_RAW;
            put_content(ts, IK_THINK, strlen(IK_THINK));
            buf_drop(ts, (size_t)(p - ts->buf));
        }
        return 1;
    }
    if (eat(&p, e, IK_TEXT)) {
        ts->hm_body = HM_BODY_CONTENT;
        buf_drop(ts, (size_t)(p - ts->buf));
        return 1;
    }
    /* A call: the tool's name (name characters only), then its marker. */
    const char *q = p;
    while (q < e && (isalnum((unsigned char)*q) || *q == '_' || *q == '-' || *q == '.')) q++;
    const char *qe = q;
    if (q > p && eat(&qe, e, IK_CALL)) { ts->mode = TS_CALL; return 1; }
    if (!final && (size_t)(q - p) <= TOOL_MAX_NAME &&
        (q == e || ((size_t)(e - q) < strlen(IK_CALL) && memcmp(q, IK_CALL, (size_t)(e - q)) == 0)))
        return 0;   /* the name or its marker may still be coming */
    /* Anything else is content up to the next header (a reply that drops
     * the markers). */
    const char *h = find_in(p + 1, e, IK_HEAD);
    size_t n = h ? (size_t)(h - ts->buf)
                 : ts->len - (final ? 0 : partial_tail(ts->buf, ts->len, IK_HEAD));
    if (n == 0) return 0;
    put_content(ts, ts->buf, n);
    buf_drop(ts, n);
    return 1;
}

static void inkling_step(ToolStream *ts, int final) {
    for (int guard = 0; guard < TOOL_MAX_CALLS * 8 && !ts->oom && ts->len > 0; guard++) {
        if (ts->mode == TS_CALL && ts->len > TOOL_MAX_PENDING) {
            put_content(ts, ts->buf, ts->len);
            buf_drop(ts, ts->len);
            ts->mode = TS_TEXT;
            return;
        }
        const int more = ts->mode == TS_CALL ? inkling_call(ts, final)
                       : ts->hm_body ? inkling_body(ts, final) : inkling_head(ts, final);
        if (!more) return;
    }
}

static void step(ToolStream *ts, int final) {
    if (ts->fmt == TOOL_FMT_HARMONY) { harmony_step(ts, final); return; }
    if (ts->fmt == TOOL_FMT_INKLING) { inkling_step(ts, final); return; }
    for (int guard = 0; guard < TOOL_MAX_CALLS * 4 && !ts->oom; guard++) {
        if (ts->mode == TS_DONE) {
            put_content(ts, ts->buf, ts->len);
            buf_drop(ts, ts->len);
            return;
        }
        if (ts->mode == TS_TEXT) {
            if (ts->fmt == TOOL_FMT_LLAMA3) scan_llama3(ts);
            else if (ts->fmt == TOOL_FMT_LLAMA4) scan_llama4(ts);
            else if (ts->fmt == TOOL_FMT_GIGACHAT || ts->fmt == TOOL_FMT_GIGACHAT31)
                scan_gigachat(ts);
            else if (ts->fmt == TOOL_FMT_COMMAND_R7B) scan_command_r7b(ts);
            else if (ts->fmt == TOOL_FMT_QWEN_XML && ts->bare_calls) scan_qwen_bare(ts);
            else scan_text(ts, ts->fmt == TOOL_FMT_HERMES || ts->fmt == TOOL_FMT_QWEN_XML ||
                                       ts->fmt == TOOL_FMT_GLM
                                   ? HERMES_OPEN
                               : ts->fmt == TOOL_FMT_GEMMA4 ? G4_OPEN
                               : ts->fmt == TOOL_FMT_DEEPSEEK ? DS_CALLS
                               : ts->fmt == TOOL_FMT_KIMI ? KIMI_SECTION
                               : ts->fmt == TOOL_FMT_COMMAND_R ? CR_ACTION
                               : ts->fmt == TOOL_FMT_LFM2 ? LF_OPEN
                               : ts->fmt == TOOL_FMT_MINIMAX ? MM_XML.open
                               : ts->fmt == TOOL_FMT_DSML ? DS32_XML.open
                               : ts->fmt == TOOL_FMT_DSML4 ? DS4_XML.open
                               : ts->fmt == TOOL_FMT_GRANITE || ts->fmt == TOOL_FMT_PHI4 ? GR_TAG
                               : MS_TAG);
            if (ts->mode == TS_TEXT) {
                if (final) { put_content(ts, ts->buf, ts->len); buf_drop(ts, ts->len); }
                return;
            }
        }
        /* In a call: held until complete, or past the limit (then content). */
        if (ts->len > TOOL_MAX_PENDING) {
            put_content(ts, ts->buf, ts->len);
            buf_drop(ts, ts->len);
            ts->mode = ts->fmt == TOOL_FMT_LLAMA3 || ts->fmt == TOOL_FMT_LLAMA4 ? TS_DONE : TS_TEXT;
            return;
        }
        int took = ts->fmt == TOOL_FMT_HERMES ? hermes_try(ts, final)
                 : ts->fmt == TOOL_FMT_QWEN_XML ? qwen_xml_try(ts, final)
                 : ts->fmt == TOOL_FMT_GLM ? glm_try(ts, final)
                 : ts->fmt == TOOL_FMT_DEEPSEEK ? deepseek_try(ts, final)
                 : ts->fmt == TOOL_FMT_KIMI ? kimi_try(ts, final)
                 : ts->fmt == TOOL_FMT_COMMAND_R ? command_r_try(ts, final)
                 : ts->fmt == TOOL_FMT_COMMAND_R7B ? command_r7b_try(ts, final)
                 : ts->fmt == TOOL_FMT_LFM2 ? lfm2_try(ts, final)
                 : ts->fmt == TOOL_FMT_PHI4 ? phi4_try(ts, final)
                 : ts->fmt == TOOL_FMT_LLAMA4 ? llama4_try(ts, final)
                 : ts->fmt == TOOL_FMT_MINIMAX ? minimax_try(ts, final)
                 : ts->fmt == TOOL_FMT_DSML ? xml_section_try(ts, final, &DS32_XML)
                 : ts->fmt == TOOL_FMT_DSML4 ? xml_section_try(ts, final, &DS4_XML)
                 : ts->fmt == TOOL_FMT_GIGACHAT || ts->fmt == TOOL_FMT_GIGACHAT31
                     ? gigachat_try(ts, final)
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

int tool_stream_set_tools(ToolStream *ts, const char *tools_json) {
    json_value_free(ts->tools);
    ts->tools = tools_json ? json_value_parse(tools_json, strlen(tools_json), NULL, NULL, 0) : NULL;
    return tools_json && !ts->tools ? -1 : 0;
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

char *tool_stream_take_reasoning(ToolStream *ts) {
    if (ts->rlen == 0) return NULL;
    char *r = ts->reason;
    ts->reason = NULL;
    ts->rlen = ts->rcap = 0;
    return r;
}

void tool_stream_free(ToolStream *ts) {
    for (int i = 0; i < ts->n_calls; i++) {
        free(ts->calls[i].id);
        free(ts->calls[i].name);
        free(ts->calls[i].arguments);
    }
    free(ts->buf);
    free(ts->content);
    free(ts->reason);
    json_value_free(ts->tools);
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

/* The marker each format's call starts with, the start of its lazy
 * grammar. Most formats open a call (or the section of calls) with a
 * marker of their own; three do not, and get these:
 *   Llama 3: a bare JSON call, which its parser reads only as the whole
 *     reply (llama3_try): `{"name"` at the reply's start. llama.cpp's
 *     pattern \{\s*"name"\s*: anywhere is looser than what davros parses.
 *     A <|python_tag|> call stays free: its built-in tools are Python calls
 *     the grammar does not write.
 *   Llama 4: a bare pythonic list, also read only as the whole reply
 *     (llama4_try): `[`, a name and `(` at the reply's start, after an
 *     optional <|python_start|>. `[` alone would constrain a reply such as
 *     "[1, 2] are numbers.", which is content.
 *   Command-R: `Action:` is plain text, and a reply "Action: none needed"
 *     is content (command_r_try): the trigger is the template's whole
 *     opening, "Action:\n```json" (its tool_use template writes exactly
 *     that), so a sentence with the word never arms. */
GbnfTrigger tool_grammar_trigger(ToolFormat f, const char *tmpl) {
    GbnfTrigger t = { NULL, NULL, NULL, 0, 0, NULL, 0, NULL };
    switch (f) {
    case TOOL_FMT_LLAMA3: t.word = "{\"name\""; t.at_start = 1; break;
    case TOOL_FMT_LLAMA4:
        t.word = "[";
        t.at_start = 1;
        t.lead = L4_PY_OPEN;
        t.arm_at = '(';
        break;
    case TOOL_FMT_MISTRAL:
    case TOOL_FMT_MISTRAL_ARGS: t.word = MS_TAG; break;
    case TOOL_FMT_GEMMA4: t.word = G4_OPEN; break;
    case TOOL_FMT_HARMONY:
        /* A recipient counts in a header, never in a message's body. */
        t.word = " to=functions.";
        t.skip_open = HM_MESSAGE;
        t.skip_close = HM_END;
        t.skip_anywhere = 1;
        return t;
    case TOOL_FMT_DEEPSEEK: t.word = DS_CALLS; break;
    case TOOL_FMT_KIMI: t.word = KIMI_SECTION; break;
    case TOOL_FMT_COMMAND_R: t.word = "Action:\n```json"; break;
    case TOOL_FMT_COMMAND_R7B: t.word = C7_ACTION; break;
    case TOOL_FMT_GRANITE:
    case TOOL_FMT_PHI4: t.word = GR_TAG; break;
    case TOOL_FMT_LFM2: t.word = LF_OPEN; break;
    case TOOL_FMT_INKLING:
        /* Every block after the reply's first starts with the header, and
         * the lazy grammar takes any block there (only a call is
         * constrained). shortcut: a call in the reply's first block (its
         * header is in the prompt) samples unconstrained under auto and is
         * still parsed; arm at the reply's start too if a model needs it. */
        t.word = IK_HEAD;
        return t;
    case TOOL_FMT_MINIMAX: t.word = MM_XML.open; break;
    case TOOL_FMT_DSML: t.word = DS32_XML.open; break;
    case TOOL_FMT_DSML4: t.word = DS4_XML.open; break;
    case TOOL_FMT_GIGACHAT: t.word = GC3_CALL; break;
    case TOOL_FMT_GIGACHAT31: t.word = GC31_CALL; break;
    case TOOL_FMT_HERMES:
    case TOOL_FMT_QWEN_XML:
    case TOOL_FMT_GLM:
    default: t.word = HERMES_OPEN; break;
    }
    if (tool_template_bare_calls(f, tmpl)) {
        t.alt = QX_XML.func;
        t.arm_at = '>';
    }
    if (tmpl && strstr(tmpl, "<|channel>thought")) {
        t.skip_open = "<|channel>thought";
        t.skip_close = "<channel|>";
    } else if (tmpl && strstr(tmpl, "<|START_THINKING|>")) {
        t.skip_open = "<|START_THINKING|>";
        t.skip_close = "<|END_THINKING|>";
    } else if (tmpl && strstr(tmpl, "<think>")) {
        t.skip_open = "<think>";
        t.skip_close = "</think>";
    }
    return t;
}

int tools_strict(const char *tools_json) {
    JsonValue *t = json_value_parse(tools_json, strlen(tools_json), NULL, NULL, 0);
    int strict = 0;
    for (int i = 0; t && t->type == JV_ARR && i < t->n; i++) {
        const JsonValue *s = json_value_get(json_value_get(&t->v[i], "function"), "strict");
        strict |= s && s->type == JV_BOOL && s->b;
    }
    json_value_free(t);
    return strict;
}
