/**
 * test_chat_template_corpus.c — renders llama.cpp's reference chat templates
 * (tests/assets/chat_templates, from llama.cpp 7d7f028, MIT) and compares
 * them byte for byte with Jinja2's output for the same conversations
 * (tests/assets/chat_templates/expected, written by
 * tools/chat_template_reference.py). Also covers chat_template_render()'s
 * structured input (tools, content parts, extra variables, sanitizer,
 * errors) and the parse paths added with it, each against hostile input.
 */
#include "tokenizer/chat_template.h"
#include "test_harness.h"

#include <xtc.h>
#include <xtc_fs.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ASSETS "tests/assets/chat_templates"
#define NOW_UTC 1785067200LL     /* 2026-07-26 12:00:00 UTC, as in the reference */

/* The conversations of tools/chat_template_reference.py. */
static const char *BASIC_JSON =
    "[{\"role\":\"system\",\"content\":\"You are helpful.\"},"
    "{\"role\":\"user\",\"content\":\"Hi\"},"
    "{\"role\":\"assistant\",\"content\":\"Hello!\"},"
    "{\"role\":\"user\",\"content\":\"What is 2+2?\"}]";
static const char *PARTS_JSON =
    "[{\"role\":\"system\",\"content\":\"You are helpful.\"},"
    "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Hi\"}]},"
    "{\"role\":\"assistant\",\"content\":\"Hello!\"},"
    "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"What is 2+2?\"}]}]";
static const char *TOOLS_MSG_JSON =
    "[{\"role\":\"system\",\"content\":\"You are helpful.\"},"
    "{\"role\":\"user\",\"content\":\"What is the weather in Paris?\"},"
    "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call00001\",\"type\":\"function\","
    "\"function\":{\"name\":\"get_weather\",\"arguments\":{\"location\":\"Paris\"}}}]},"
    "{\"role\":\"tool\",\"tool_call_id\":\"call00001\",\"name\":\"get_weather\",\"content\":\"{\\\"temperature\\\": 21}\"},"
    "{\"role\":\"assistant\",\"content\":\"It is 21 degrees in Paris.\"},"
    "{\"role\":\"user\",\"content\":\"Thanks! And in Rome?\"}]";
static const char *TOOLS_JSON =
    "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get the current weather\","
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"location\":{\"type\":\"string\",\"description\":\"City name\"}},"
    "\"required\":[\"location\"]}}}]";

static char *slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n < 0) { fclose(f); return NULL; }
    rewind(f);
    char *b = malloc((size_t)n + 1);
    if (b && fread(b, 1, (size_t)n, f) != (size_t)n) { free(b); b = NULL; }
    if (b) b[n] = '\0';
    fclose(f);
    return b;
}

static char *render(const char *tmpl, const char *msgs, const char *tools, char *err, size_t err_size) {
    ChatTemplateInput in;
    memset(&in, 0, sizeof(in));
    in.messages_json = msgs;
    in.tools_json = tools;
    in.bos_token = "<s>";
    in.eos_token = "</s>";
    in.add_generation_prompt = 1;
    in.now = NOW_UTC;
    return chat_template_render(tmpl, &in, err, err_size);
}

static int cmp_names(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

/* Every template that Jinja2 renders must render identically; the rest are
 * listed with the reason. */
static void test_corpus_matches_jinja2(void) {
    xtc_fs_dir_t *d = NULL;
    TEST_ASSERT(xtc_fs_dir_open(ASSETS, &d) == XTC_OK, "corpus directory " ASSETS " exists (run from the repo root)");
    if (!d) return;
    char *names[256];
    int n = 0;
    const char *e = NULL;
    while (n < 256 && xtc_fs_dir_next(d, &e) == XTC_OK && e) {
        size_t l = strlen(e);
        if (l > 6 && strcmp(e + l - 6, ".jinja") == 0) names[n++] = strdup(e);
    }
    xtc_fs_dir_close(d);
    qsort(names, (size_t)n, sizeof(names[0]), cmp_names);
    TEST_ASSERT(n == 75, "75 reference templates");

    static const struct { const char *variant, *msgs, *tools, *expect_variant, *must_contain; } V[] = {
        { "basic", NULL, NULL, "basic", "What is 2+2?" },
        { "parts", NULL, NULL, "basic", "What is 2+2?" },
        { "tools", NULL, NULL, "tools", "Thanks! And in Rome?" },
    };
    int checked[3] = {0, 0, 0}, matched[3] = {0, 0, 0};
    for (int i = 0; i < n; i++) {
        char path[512];
        snprintf(path, sizeof(path), ASSETS "/%s", names[i]);
        char *tmpl = slurp(path);
        TEST_ASSERT(tmpl != NULL, "read template");
        if (!tmpl) continue;
        size_t bl = strlen(names[i]) - 6;
        for (int v = 0; v < 3; v++) {
            const char *msgs = v == 0 ? BASIC_JSON : v == 1 ? PARTS_JSON : TOOLS_MSG_JSON;
            const char *tools = v == 2 ? TOOLS_JSON : NULL;
            snprintf(path, sizeof(path), ASSETS "/expected/%.*s.%s.txt", (int)bl, names[i], V[v].expect_variant);
            char *expect = slurp(path);
            char err[256];
            char *out = render(tmpl, msgs, tools, err, sizeof(err));
            if (expect) {
                checked[v]++;
                if (out && strcmp(out, expect) == 0 && strstr(out, V[v].must_contain)) matched[v]++;
                else printf("  MISMATCH %.*s (%s): %s\n", (int)bl, names[i], V[v].variant, out ? "output differs" : err);
            }
            free(out);
            free(expect);
        }
        free(tmpl);
    }
    for (int v = 0; v < 3; v++) {
        printf("  %s: %d/%d templates match Jinja2 (of %d)\n", V[v].variant, matched[v], checked[v], n);
        TEST_ASSERT(checked[v] >= 69, "reference output exists for at least 69 templates");
        TEST_ASSERT(matched[v] == checked[v], "every template Jinja2 renders renders identically");
    }
    for (int i = 0; i < n; i++) free(names[i]);
}

/* The C API used for model templates and the server: plain role/content
 * arrays. It must agree with chat_template_render() on a template without
 * strftime_now. */
static void test_apply_matches_render(void) {
    char *tmpl = slurp(ASSETS "/Qwen-Qwen3-0.6B.jinja");
    char *expect = slurp(ASSETS "/expected/Qwen-Qwen3-0.6B.basic.txt");
    TEST_ASSERT(tmpl && expect, "read Qwen3 template and expected output");
    if (tmpl && expect) {
        const char *roles[4] = {"system", "user", "assistant", "user"};
        const char *contents[4] = {"You are helpful.", "Hi", "Hello!", "What is 2+2?"};
        char *out = chat_template_apply(tmpl, roles, contents, 4, "<s>", "</s>", 1);
        TEST_ASSERT(out && strcmp(out, expect) == 0, "chat_template_apply == Jinja2 for Qwen3");
        free(out);
    }
    free(tmpl);
    free(expect);
}

/* raise_exception raises; a leading system message is merged into the next
 * turn and the template is rendered again (llama.cpp's fallback). */
static void test_raise_and_system_merge(void) {
    const char *tmpl =
        "{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}"
        "{% for m in messages %}[{{ m.role }}:{{ m.content }}]{% endfor %}";
    char err[256];
    char *out = render(tmpl, BASIC_JSON, NULL, err, sizeof(err));
    TEST_ASSERT(out && strcmp(out, "[user:You are helpful.\nHi][assistant:Hello!][user:What is 2+2?]") == 0,
                "system message merged into the first user turn");
    free(out);
    out = render(tmpl, "[{\"role\":\"system\",\"content\":\"S\"}]", NULL, err, sizeof(err));
    TEST_ASSERT(out && strcmp(out, "") == 0, "a lone system message is dropped");
    free(out);
    out = render("{{ raise_exception('nope ' ~ 1) }}", "[{\"role\":\"user\",\"content\":\"x\"}]", NULL, err, sizeof(err));
    TEST_ASSERT(out == NULL && strstr(err, "nope 1") && strncmp(err, "line 1: ", 8) == 0,
                "raise_exception message reaches the error buffer with its line");
    free(out);
}

static void test_errors_have_positions(void) {
    char err[256];
    const char *msgs = "[{\"role\":\"user\",\"content\":\"x\"}]";
    static const struct { const char *tmpl, *want; } cases[] = {
        { "ok\n{{ foo(1, }}", "line 2:" },
        { "{% for x in y %}", "missing '{% endfor %}'" },
        { "{% if x %}a{% endfor %}", "endfor" },
        { "{{ 'a' - 1 }}", "unsupported operand types for -: str and int" },
        { "{{ x|nosuchfilter }}", "unknown filter 'nosuchfilter'" },
        { "{% call foo() %}{% endcall %}", "unsupported statement 'call'" },
        { "{{ '%s' % 1 }}", "string % formatting is not supported" },
        { "{{ none + 1 }}", "unsupported operand" },
        { "{{ 1 / 0 }}", "division by zero" },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        err[0] = '\0';
        char *out = render(cases[i].tmpl, msgs, NULL, err, sizeof(err));
        TEST_ASSERT(out == NULL, "bad template fails");
        if (!strstr(err, cases[i].want)) printf("  got error '%s' for '%s'\n", err, cases[i].tmpl);
        TEST_ASSERT(strstr(err, cases[i].want) != NULL, "error names the problem");
        free(out);
    }
    char small[8];
    char *out = render("{{ 1 / 0 }}", msgs, NULL, small, sizeof(small));
    TEST_ASSERT(out == NULL && strlen(small) == 7, "error is truncated to the buffer");
    out = render("{{ raise_exception('\x01\x1b[31m') }}", msgs, NULL, err, sizeof(err));
    TEST_ASSERT(out == NULL && !strchr(err, '\x1b'), "control characters are not copied into the error");
    free(out);
}

/* Jinja2/Python arithmetic, not C's. */
static void test_python_semantics(void) {
    char err[256];
    const char *msgs = "[{\"role\":\"user\",\"content\":\"x\"}]";
    static const struct { const char *tmpl, *want; } cases[] = {
        { "{{ 'abc' * 3 }}|{{ [1, 2] * 2 }}|{{ 2 * 'ab' }}", "abcabcabc|[1, 2, 1, 2]|abab" },
        { "{{ 7 // 2 }}|{{ -7 // 2 }}|{{ 2 ** 10 }}|{{ 7 % -3 }}|{{ 7 / 2 }}|{{ 4 / 2 }}", "3|-4|1024|-2|3.5|2.0" },
        { "{{ 1.5 + 1 }}|{{ 0.1 + 0.2 }}|{{ 1e20 }}|{{ 1.5e-7 }}|{{ 2 ** -1 }}", "2.5|0.30000000000000004|1e+20|1.5e-07|0.5" },
        { "{{ [1, 'a', none, true] }}|{{ {'a': 1} }}|{{ (1,) }}", "[1, 'a', None, True]|{'a': 1}|(1,)" },
        { "{{ 1 < 2 < 3 }}|{{ 3 > 2 > 2 }}|{{ 1 == 1.0 }}|{{ 'k' in {'k': 1} }}", "True|False|True|True" },
        { "{% for x in [1, 2, 3, 4] %}{% if x == 2 %}{% continue %}{% endif %}{% if x == 4 %}{% break %}{% endif %}{{ x }}{% endfor %}", "13" },
        { "{% for x in [] %}a{% else %}empty{% endfor %}|{% for x in [1, 2, 3] if x > 1 %}{{ loop.index }}/{{ loop.length }}{% endfor %}", "empty|1/22/2" },
        { "{% set x %}  hi {{ 1 }}{% endset %}[{{ x }}]|{% filter upper %}ab{% endfilter %}", "[  hi 1]|AB" },
        { "{{ {'b': 1, 'a': [1, {'c': none}]}|tojson }}|{{ {'b': 1}|tojson(indent=2) }}", "{\"b\": 1, \"a\": [1, {\"c\": null}]}|{\n  \"b\": 1\n}" },
        { "{{ 'a,b,c'.split(',', 1) }}|{{ 'a,b,c'.rsplit(',', 1) }}|{{ '{} and {}'.format(1, 'x') }}", "['a', 'b,c']|['a,b', 'c']|1 and x" },
        { "{% set ns = namespace(l=[]) %}{% for i in range(3) %}{% set _ = ns.l.append(i) %}{% endfor %}{{ ns.l }}|{{ ns.l.pop(0) }}{{ ns.l }}", "[0, 1, 2]|0[1, 2]" },
        { "{{ [3, 1, 2]|sort }}|{{ ['b', 'A', 'a']|unique|list }}|{{ [{'a': 1}, {'a': 2}]|map(attribute='a')|sum }}", "[1, 2, 3]|['b', 'A']|3" },
        { "{{ {'b': 1, 'A': 2}|dictsort }}|{{ [1, 2, 3]|select('odd')|list }}|{{ [{'t': 'a'}, {}]|selectattr('t', 'defined')|list|length }}", "[('A', 2), ('b', 1)]|[1, 3]|1" },
        { "{{ 'x'|indent(2) }}|{{ 'a\nb\n\nc'|indent(2) }}|{{ 'a\nb'|indent(2, first=true) }}", "x|a\n  b\n\n  c|  a\n  b" },
        { "{{ 'h\xc3\xa9llo'|length }}|{{ 'h\xc3\xa9llo'[1] }}|{{ 'h\xc3\xa9llo'[::-1] }}", "5|\xc3\xa9|oll\xc3\xa9h" },
        { "  {% if true %}\n    x\n  {% endif %}\nend\n", "    x\nend" },
        { "{{ 'x' if false }}|{{ x is defined }}|{{ none is none }}|{{ 4 is divisibleby 2 }}|{{ 'ab' is lower }}", "|False|True|True|True" },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        char *out = render(cases[i].tmpl, msgs, NULL, err, sizeof(err));
        int ok = out && strcmp(out, cases[i].want) == 0;
        if (!ok) printf("  '%s' -> '%s' (%s), want '%s'\n", cases[i].tmpl, out ? out : "NULL", out ? "" : err, cases[i].want);
        TEST_ASSERT(ok, "Jinja2 result");
        free(out);
    }
}

static char *upper_sanitize(const char *text, void *ud) {
    (*(int *)ud)++;
    char *r = strdup(text);
    if (r) for (char *p = r; *p; p++) if (*p == '<') *p = '_';
    return r;
}

/* Structured input: tools, tool_calls, content parts, extra variables, the
 * sanitizer, the fixed clock. */
static void test_structured_input(void) {
    char err[256];
    ChatTemplateInput in;
    memset(&in, 0, sizeof(in));
    int calls = 0;
    in.messages_json = "[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"a<b\"},{\"type\":\"text\",\"text\":\"c\"}]},"
                       "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"function\":{\"name\":\"f\",\"arguments\":{\"k\":1}}}]}]";
    in.tools_json = "[{\"type\":\"function\",\"function\":{\"name\":\"f<x\"}}]";
    in.extra_json = "{\"enable_thinking\":false,\"messages\":\"ignored\",\"who\":\"a<b\"}";
    in.now = NOW_UTC;
    in.sanitize = upper_sanitize;
    in.sanitize_ud = &calls;
    const char *tmpl =
        "{% for m in messages %}{{ m.content }}|{% if m.tool_calls %}{{ m.tool_calls[0].function.arguments|tojson }}{% endif %}{% endfor %}"
        "{{ tools[0].function.name }}|{{ enable_thinking }}|{{ strftime_now('%Y-%m-%d') }}|{{ add_generation_prompt }}"
        "|{{ who }}";
    /* The sanitizer reaches the extra variables too (chat_template_kwargs). */
    const char *want = "a_b\nc||{\"k\": 1}f_x|False|2026-07-26|False|a_b";
    char *out = chat_template_render(tmpl, &in, err, sizeof(err));
    TEST_ASSERT(out && strcmp(out, want) == 0,
                "parts joined, null tool-call content is \"\", tools/extra visible, sanitizer applied");
    if (out && strcmp(out, want) != 0) printf("  got '%s'\n", out);
    TEST_ASSERT(calls > 0, "sanitizer was called");
    free(out);
    /* tools absent → undefined; an image part keeps content as a list */
    in.tools_json = NULL;
    in.extra_json = NULL;
    in.sanitize = NULL;
    in.messages_json = "[{\"role\":\"user\",\"content\":[{\"type\":\"image\"},{\"type\":\"text\",\"text\":\"t\"}]}]";
    out = chat_template_render("{{ tools is defined }}|{{ messages[0].content is string }}|{{ messages[0].content[1].text }}",
                               &in, err, sizeof(err));
    TEST_ASSERT(out && strcmp(out, "False|False|t") == 0, "tools undefined; mixed parts stay a list");
    free(out);
    in.messages_json = "[{\"role\":\"user\",\"content\":";
    out = chat_template_render("x", &in, err, sizeof(err));
    TEST_ASSERT(out == NULL && strstr(err, "invalid JSON"), "bad messages JSON is an error");
    free(out);
}

/* Each construct added with the full parser, nested deeply, must fail closed
 * (and render when shallow). */
static char *nest(const char *open, const char *core, const char *close, int n) {
    size_t lo = strlen(open), lc = strlen(close), lk = strlen(core);
    char *t = malloc((lo + lc) * (size_t)n + lk + 1);
    if (!t) return NULL;
    char *p = t;
    for (int i = 0; i < n; i++) { memcpy(p, open, lo); p += lo; }
    memcpy(p, core, lk); p += lk;
    for (int i = 0; i < n; i++) { memcpy(p, close, lc); p += lc; }
    *p = '\0';
    return t;
}

static void test_new_constructs_fail_closed(void) {
    static const struct { const char *open, *core, *close; } C[] = {
        { "{{ [", "1", "] }}" },                   /* list literal (wrapped per level below) */
        { "{% filter upper %}", "x", "{% endfilter %}" },
        { "{% set v %}", "x", "{% endset %}" },
        { "{% for i in [1] %}", "x", "{% else %}{% endfor %}" },
        { "{% generation %}", "x", "{% endgeneration %}" },
        { "{% if true %}", "x", "{% elif false %}{% else %}{% endif %}" },
    };
    char err[256];
    const char *msgs = "[{\"role\":\"user\",\"content\":\"x\"}]";
    for (size_t i = 1; i < sizeof(C) / sizeof(C[0]); i++) {
        char *t = nest(C[i].open, C[i].core, C[i].close, 5000);
        char *out = t ? render(t, msgs, NULL, err, sizeof(err)) : NULL;
        TEST_ASSERT(out == NULL, "5000-deep block nesting -> NULL");
        free(out);
        free(t);
        t = nest(C[i].open, C[i].core, C[i].close, 10);
        out = t ? render(t, msgs, NULL, err, sizeof(err)) : NULL;
        TEST_ASSERT(out != NULL, "10-deep block nesting renders");
        free(out);
        free(t);
    }
    static const struct { const char *open, *close; } E[] = {
        { "[", "]" }, { "{'k': ", "}" }, { "(", ",)" }, { "x is sameas(", ")" }, { "f(", ")" },
        { "x|default(", ")" }, { "'a' if ", " else 'b'" }, { "-", "" }, { "not ", "" },
    };
    for (size_t i = 0; i < sizeof(E) / sizeof(E[0]); i++) {
        char *inner = nest(E[i].open, "1", E[i].close, 20000);
        size_t l = inner ? strlen(inner) : 0;
        char *t = inner ? malloc(l + 8) : NULL;
        if (t) snprintf(t, l + 8, "{{ %s }}", inner);
        char *out = t ? render(t, msgs, NULL, err, sizeof(err)) : NULL;
        TEST_ASSERT(out == NULL, "20000-deep expression nesting -> NULL");
        free(out);
        free(t);
        free(inner);
    }
    /* values: cyclic and deep containers, repetition, big tojson */
    static const char *hostile[] = {
        "{% set l = [] %}{% set _ = l.append(l) %}{{ l }}",
        "{% set a = [] %}{% set b = [a] %}{% set _ = a.append(b) %}{{ a }}",
        "{% set ns = namespace(l=[1]) %}{% for i in range(10000) %}{% set ns.l = [ns.l] %}{% endfor %}{{ ns.l|tojson }}",
        "{{ 'x' * 1000000000 }}", "{{ [1] * 1000000000 }}", "{{ 10 ** 1000000 }}",
        "{% set ns = namespace(s='ab') %}{% for i in range(40) %}{% set ns.s = ns.s ~ ns.s %}{% endfor %}x",
        "{% for a in range(65536) %}{% for b in range(65536) %}{% endfor %}{% endfor %}x",
        "{% for a in range(65536) %}{% set x = messages|tojson(indent=64) %}{% endfor %}x",
        "{{ ('a' * 60000000) ~ ('a' * 60000000) }}",
        "{{ range(70000)|list|length }}",
        "{{ '{0}{0}{0}{0}{0}{0}{0}{0}'.format('x' * 10000000) }}",
    };
    for (size_t i = 0; i < sizeof(hostile) / sizeof(hostile[0]); i++) {
        char *out = render(hostile[i], msgs, NULL, err, sizeof(err));
        if (out) printf("  rendered: %.60s\n", hostile[i]);
        TEST_ASSERT(out == NULL, "hostile value construction -> NULL");
        free(out);
    }
}

int main(void) {
    RUN_TEST(test_corpus_matches_jinja2);
    RUN_TEST(test_apply_matches_render);
    RUN_TEST(test_raise_and_system_merge);
    RUN_TEST(test_errors_have_positions);
    RUN_TEST(test_python_semantics);
    RUN_TEST(test_structured_input);
    RUN_TEST(test_new_constructs_fail_closed);
    TEST_SUMMARY();
}
