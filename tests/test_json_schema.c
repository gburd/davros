/*
 * test_json_schema.c — JSON Schema to GBNF (api/json_schema.h) and the JSON
 * tree it walks (api/json_value.h).
 *
 * Each keyword is checked by compiling the schema's grammar and matching
 * instances that the schema allows (they must match) and ones it does not
 * (they must not); keywords outside the subset must be refused by name.
 */
#include "api/json_schema.h"
#include "api/json_value.h"
#include "api/grammar_ref.h"
#include "api/chat_request.h"
#include "sampling/gbnf.h"
#include "test_harness.h"
#include "hostile_order.h"

#include <stdlib.h>
#include <string.h>

static int gbnf_matches(const GbnfGrammar *g, const char *s) {
    GbnfState *st = gbnf_state_new(g, NULL, 0);
    if (!st) return 0;
    int ok = gbnf_state_accept(st, s, strlen(s)) == 0 && gbnf_state_can_end(st);
    gbnf_state_free(st);
    return ok;
}

/* Schema text, instances that must match ("|"-free list), instances that
 * must not. */
static void check_schema(const char *schema, const char *const *good, const char *const *bad) {
    char err[256];
    GrammarRef *r = grammar_ref_from_schema(schema, err, sizeof(err));
    TEST_ASSERT(r != NULL, schema);
    if (!r) { printf("    %s: %s\n", schema, err); return; }
    for (const char *const *g = good; *g; g++) {
        int m = gbnf_matches(r->grammar, *g);
        TEST_ASSERT(m, *g);
        if (!m) printf("    schema %s should match %s; grammar:\n%s\n", schema, *g, r->text);
    }
    for (const char *const *b = bad; *b; b++) {
        int m = gbnf_matches(r->grammar, *b);
        TEST_ASSERT(!m, *b);
        if (m) printf("    schema %s should not match %s\n", schema, *b);
    }
    grammar_ref_release(r);
}

#define L(...) ((const char *const[]){ __VA_ARGS__, NULL })
#define NONE ((const char *const[]){ NULL })

static void test_json_value(void) {
    char err[128];
    const char *doc = "{\"a\": [1, -2.5e3, true, null, \"x\\u00e9\\ud83d\\ude00\\n\"], \"b\": {}}";
    JsonValue *v = json_value_parse(doc, strlen(doc), NULL, err, sizeof(err));
    TEST_ASSERT(v && v->type == JV_OBJ && v->n == 2, "object parses");
    const JsonValue *a = json_value_get(v, "a");
    TEST_ASSERT(a && a->type == JV_ARR && a->n == 5, "array member");
    TEST_ASSERT(a && strcmp(a->v[1].s, "-2.5e3") == 0, "number kept as sent");
    TEST_ASSERT(a && strcmp(a->v[4].s, "x\xc3\xa9\xf0\x9f\x98\x80\n") == 0, "escapes and surrogate pairs");
    char *d = json_value_dump(v);
    TEST_ASSERT(d && strcmp(d, "{\"a\":[1,-2.5e3,true,null,\"x\xc3\xa9\xf0\x9f\x98\x80\\n\"],\"b\":{}}") == 0,
                "dump is compact, numbers as sent");
    free(d);
    json_value_free(v);
    static const char *bad[] = { "{", "[1,]", "{\"a\" 1}", "01", "1.", "\"\x01\"", "tru", "{} x", "\"\\q\"", NULL };
    for (const char **b = bad; *b; b++) {
        JsonValue *w = json_value_parse(*b, strlen(*b), NULL, err, sizeof(err));
        TEST_ASSERT(w == NULL, *b);
        json_value_free(w);
    }
    char deep[400];
    memset(deep, '[', 200);
    memset(deep + 200, ']', 200);
    JsonValue *w = json_value_parse(deep, sizeof(deep), NULL, err, sizeof(err));
    TEST_ASSERT(w == NULL && strstr(err, "nested"), "depth limit");
    json_value_free(w);
    /* Repeated keys, as nlohmann's ordered_json: the first one's place, the
     * last one's value, in nested objects and arrays too. */
    const char *dup = "{\"b\":1,\"a\":{\"x\":1,\"x\":[{\"k\":1,\"k\":2}],\"y\":0,\"x\":3},\"b\":2,\"b\":{}}";
    w = json_value_parse(dup, strlen(dup), NULL, err, sizeof(err));
    json_value_keep_last(w);
    d = json_value_dump(w);
    TEST_ASSERT(d && strcmp(d, "{\"b\":{},\"a\":{\"x\":3,\"y\":0}}") == 0, "repeated keys keep the last");
    free(d);
    json_value_free(w);
    const char *nest = "[{\"k\":1,\"k\":2},{\"q\":{\"z\":1,\"z\":[{\"m\":0,\"m\":1}]}}]";
    w = json_value_parse(nest, strlen(nest), NULL, err, sizeof(err));
    json_value_keep_last(w);
    d = json_value_dump(w);
    TEST_ASSERT(d && strcmp(d, "[{\"k\":2},{\"q\":{\"z\":[{\"m\":1}]}}]") == 0, "inside arrays too");
    free(d);
    json_value_free(w);
}

/* An object of 40000 members whose keys come in the order that makes
 * Microsoft's qsort() quadratic (2 s there), or in a mixed one: neither
 * takes long, and every member is kept. */
static void test_keep_last_hostile_keys(void) {
    enum { N = 40000 };
    int *rank = (int *)malloc(N * sizeof(int));
    char *text = (char *)malloc(N * 10 + 2), err[128];
    hostile_order(rank, N);
    double s[2] = { 0, 0 };
    for (int mixed = 0; mixed < 2; mixed++) {
        size_t o = 0;
        for (int i = 0; i < N; i++) {
            const int r = mixed ? (int)((long long)i * 7919 % N) : rank[i];
            o += (size_t)sprintf(text + o, "%c\"%05d\":1", i ? ',' : '{', r);
        }
        text[o++] = '}';
        JsonValue *v = json_value_parse(text, o, NULL, err, sizeof(err));
        const clock_t t0 = clock();
        json_value_keep_last(v);
        s[mixed] = cpu_since(t0);
        TEST_ASSERT(v && v->n == N, "distinct keys all stay");
        json_value_free(v);
    }
    printf("    keep_last of %d keys: hostile order %.3f s, mixed %.3f s\n", N, s[0], s[1]);
    TEST_ASSERT(s[0] <= 10.0 * s[1] + 0.2, "the order of an object's keys does not make it slow");
    free(text);
    free(rank);
}

static void test_types(void) {
    check_schema("{\"type\":\"string\"}", L("\"\"", "\"ab c\"", "\"\\u00e9\\n\""), L("1", "\"a", "\"\x01\""));
    check_schema("{\"type\":\"integer\"}", L("0", "-12", "345"), L("1.5", "01", "-", "\"1\""));
    check_schema("{\"type\":\"number\"}", L("0", "-1.25", "3e10", "2.5E-3"), L("1.", ".5", "+1"));
    check_schema("{\"type\":\"boolean\"}", L("true", "false"), L("1", "null"));
    check_schema("{\"type\":\"null\"}", L("null"), L("0", "\"null\""));
    check_schema("{\"type\":[\"string\",\"null\"]}", L("\"a\"", "null"), L("1"));
    check_schema("{}", L("{\"a\":[1,{}]}", "\"x\"", "12"), L("{", "[1,]"));
    check_schema("true", L("[]", "null"), NONE);
}

static void test_objects(void) {
    const char *s = "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"},"
                    "\"age\":{\"type\":\"integer\"},\"tag\":{\"type\":\"string\"}},"
                    "\"required\":[\"name\"],\"additionalProperties\":false}";
    check_schema(s, L("{\"name\":\"a\"}", "{\"name\": \"a\", \"age\": 3}", "{\"name\":\"a\",\"tag\":\"t\"}",
                      "{ \"name\": \"a\", \"age\": 3, \"tag\": \"t\" }"),
                 L("{}", "{\"age\":3}", "{\"name\":\"a\",\"other\":1}", "{\"name\":1}",
                   "{\"age\":3,\"name\":\"a\"}"));
    check_schema("{\"type\":\"object\"}", L("{}", "{\"x\":[1]}"), L("[]"));
    check_schema("{\"type\":\"object\",\"additionalProperties\":false}", L("{}"), L("{\"x\":1}"));
    check_schema("{\"type\":\"object\",\"additionalProperties\":{\"type\":\"integer\"}}",
                 L("{}", "{\"a\":1,\"b\":2}"), L("{\"a\":\"x\"}"));
    check_schema("{\"properties\":{\"k\":{\"const\":1}},\"required\":[\"k\"]}", L("{\"k\":1}"), L("{\"k\":2}"));
}

static void test_arrays_strings(void) {
    check_schema("{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"minItems\":1,\"maxItems\":3}",
                 L("[1]", "[1, 2, 3]"), L("[]", "[1,2,3,4]", "[\"a\"]"));
    check_schema("{\"type\":\"array\",\"items\":{\"type\":\"boolean\"}}", L("[]", "[true,false]"), L("[1]"));
    check_schema("{\"type\":\"array\"}", L("[]", "[1,\"a\",{}]"), L("{}"));
    check_schema("{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}", L("\"ab\"", "\"abc\""),
                 L("\"a\"", "\"abcd\""));
    check_schema("{\"type\":\"string\",\"format\":\"date\"}", L("\"2026-11-16\""), L("\"2026-13-01\"", "\"x\""));
    check_schema("{\"type\":\"string\",\"format\":\"uuid\"}", L("\"123e4567-e89b-12d3-a456-426614174000\""),
                 L("\"123\""));
}

static void test_enum_const_unions_refs(void) {
    check_schema("{\"enum\":[\"red\",\"green\",1,null]}", L("\"red\"", "\"green\"", "1", "null"),
                 L("\"blue\"", "2"));
    check_schema("{\"const\":{\"a\":[1,\"x\"]}}", L("{\"a\":[1,\"x\"]}"), L("{\"a\":[1]}"));
    check_schema("{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"string\"}]}", L("1", "\"a\""), L("true"));
    check_schema("{\"oneOf\":[{\"type\":\"boolean\"},{\"type\":\"null\"}]}", L("true", "null"), L("1"));
    const char *ref = "{\"$defs\":{\"pt\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"number\"}},"
                      "\"required\":[\"x\"]}},\"type\":\"array\",\"items\":{\"$ref\":\"#/$defs/pt\"}}";
    check_schema(ref, L("[{\"x\":1},{\"x\":2.5}]"), L("[{\"y\":1}]"));
    /* A recursive schema through $ref. */
    const char *tree = "{\"$ref\":\"#/definitions/node\",\"definitions\":{\"node\":{\"type\":\"object\","
                       "\"properties\":{\"v\":{\"type\":\"integer\"},\"kids\":{\"type\":\"array\","
                       "\"items\":{\"$ref\":\"#/definitions/node\"}}},\"required\":[\"v\"]}}}";
    check_schema(tree, L("{\"v\":1}", "{\"v\":1,\"kids\":[{\"v\":2,\"kids\":[]}]}"), L("{\"kids\":[]}"));
    /* Property ref.foo has rule name ref-foo, as $ref #/$defs/foo would. */
    const char *clash = "{\"type\":\"object\",\"properties\":{\"ref\":{\"type\":\"object\",\"properties\":"
                        "{\"foo\":{\"type\":\"string\",\"maxLength\":3}},\"required\":[\"foo\"],"
                        "\"additionalProperties\":false},\"b\":{\"$ref\":\"#/$defs/foo\"}},"
                        "\"required\":[\"ref\",\"b\"],\"additionalProperties\":false,"
                        "\"$defs\":{\"foo\":{\"type\":\"integer\"}}}";
    check_schema(clash, L("{\"ref\":{\"foo\":\"bar\"},\"b\":7}"), L("{\"ref\":{\"foo\":\"bar\"},\"b\":\"a\"}"));
    /* Annotations are accepted and ignored. */
    check_schema("{\"type\":\"integer\",\"title\":\"t\",\"description\":\"d\",\"default\":1,\"examples\":[1]}",
                 L("5"), L("\"a\""));
}

static void test_refused(void) {
    static const char *cases[][2] = {
        { "{\"type\":\"string\",\"pattern\":\"^a+$\"}", "'pattern'" },
        { "{\"type\":\"integer\",\"minimum\":0}", "'minimum'" },
        { "{\"allOf\":[{\"type\":\"string\"}]}", "'allOf'" },
        { "{\"type\":\"object\",\"patternProperties\":{}}", "'patternProperties'" },
        { "{\"not\":{}}", "'not'" },
        { "{\"type\":\"array\",\"items\":[{\"type\":\"string\"}]}", "tuple" },
        { "{\"type\":\"string\",\"format\":\"email\"}", "format email" },
        { "{\"$ref\":\"http://example.com/s.json\"}", "$ref" },
        { "{\"$ref\":\"#/$defs/missing\"}", "does not resolve" },
        { "{\"$defs\":{\"a\":{\"$ref\":\"#/$defs/a\"}},\"$ref\":\"#/$defs/a\"}", "refers only to itself" },
        { "{\"type\":\"thing\"}", "type thing" },
        { "{\"type\":\"object\",\"properties\":{\"a\":{}},\"required\":[\"b\"]}", "required" },
        { "{\"enum\":[]}", "enum" },
        { "false", "matches nothing" },
        { "{\"type\":\"string\"", "not valid JSON" },
        { "{\"type\":\"array\",\"maxItems\":100000}", "maxItems" },
        { "{\"properties\":{\"a\x91\":{}}}", "string at /properties/a\\x91 is not UTF-8" },
        { "{\"enum\":[\"x\",\"y\xc3\"]}", "string at /enum/1 is not UTF-8" },
        { "{\"const\":\"\xed\xa0\x80\"}", "string at /const is not UTF-8" },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        char err[256];
        GrammarRef *r = grammar_ref_from_schema(cases[i][0], err, sizeof(err));
        TEST_ASSERT(r == NULL && strstr(err, cases[i][1]) != NULL, cases[i][0]);
        if (r || !strstr(err, cases[i][1])) printf("    %s -> %s\n", cases[i][0], r ? "accepted" : err);
        grammar_ref_release(r);
    }
    /* Deep nesting stops on the depth limit, not the stack. */
    char deep[4096];
    size_t o = 0;
    for (int i = 0; i < 100; i++) o += (size_t)snprintf(deep + o, sizeof(deep) - o, "{\"items\":");
    o += (size_t)snprintf(deep + o, sizeof(deep) - o, "{}");
    for (int i = 0; i < 100; i++) deep[o++] = '}';
    deep[o] = '\0';
    char err[256];
    GrammarRef *r = grammar_ref_from_schema(deep, err, sizeof(err));
    TEST_ASSERT(r == NULL && strstr(err, "nested"), "schema depth limit");
    grammar_ref_release(r);
}

/* The request parser keeps the schema and refuses what it cannot honour. */
static void test_request_parse(void) {
    ChatRequest req;
    chat_request_init(&req);
    const char *body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"response_format\":"
                       "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"x\",\"strict\":true,"
                       "\"schema\":{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}}}}}}";
    TEST_ASSERT(chat_request_parse(body, &req) == TN_OK, "json_schema request parses");
    TEST_ASSERT(req.json_schema && strstr(req.json_schema, "\"properties\"") && !req.json_mode &&
                !req.unsupported && !req.invalid, "schema kept as text");
    chat_request_free(&req);

    chat_request_init(&req);
    body = "{\"messages\":[],\"response_format\":{\"type\":\"json_schema\"}}";
    TEST_ASSERT(chat_request_parse(body, &req) == TN_OK && req.invalid &&
                strcmp(req.invalid, "response_format") == 0, "json_schema without its object is invalid");
    chat_request_free(&req);

    chat_request_init(&req);
    body = "{\"messages\":[],\"response_format\":{\"json_schema\":{\"schema\":{}},\"type\":\"json_object\"}}";
    TEST_ASSERT(chat_request_parse(body, &req) == TN_OK && req.json_mode && !req.json_schema,
                "a schema with type json_object is not used");
    chat_request_free(&req);
}

int main(void) {
    printf("=== JSON schema to GBNF ===\n");
    RUN_TEST(test_json_value);
    RUN_TEST(test_keep_last_hostile_keys);
    RUN_TEST(test_types);
    RUN_TEST(test_objects);
    RUN_TEST(test_arrays_strings);
    RUN_TEST(test_enum_const_unions_refs);
    RUN_TEST(test_refused);
    RUN_TEST(test_request_parse);
    TEST_SUMMARY();
}
