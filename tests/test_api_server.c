/*
 * tests/test_api_server.c
 *
 * Phase 21 — OpenAI-Compatible API Layer
 * Unit tests for: JSON parser, chat template compiler, response bodies.
 *
 * Does NOT test the HTTP server socket code (that requires a running process);
 * tests the pure-logic components that can be validated without a model.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

#include "api/chat_request.h"
#include "api/chat_compile.h"
#include "api/sse_stream.h"
#include "tokenizer/tokenizer.h"

/* ── Test helpers ────────────────────────────────────────────────────────── */
#define PASS(name)  printf("[PASS] %s\n", name)
#define FAIL(name, msg) do { printf("[FAIL] %s: %s\n", name, msg); g_failures++; } while(0)

static int g_failures = 0;

/* ── 1. chat_request_init / chat_request_free ────────────────────────────── */
static void test_chat_request_init(void) {
    ChatRequest req;
    chat_request_init(&req);
    assert(req.num_messages == 0);
    assert(req.temperature  == 1.0f);
    assert(req.top_p        == 1.0f);
    assert(req.max_tokens   == 512);
    assert(req.stream       == 0);
    chat_request_free(&req);
    PASS("chat_request_init");
}

/* ── 2. JSON parse: minimal request ─────────────────────────────────────── */
static void test_json_parse_basic(void) {
    const char *json =
        "{\"model\":\"gpt-test\","
         "\"messages\":[{\"role\":\"user\",\"content\":\"Hello world\"}],"
         "\"temperature\":0.7,"
         "\"max_tokens\":64,"
         "\"stream\":true}";

    ChatRequest req;
    chat_request_init(&req);
    TernaryError err = chat_request_parse(json, &req);

    if (err != TN_OK)              { FAIL("json_parse_basic", "parse returned error"); goto done; }
    if (strcmp(req.model, "gpt-test") != 0) { FAIL("json_parse_basic", "model mismatch"); goto done; }
    if (req.num_messages != 1)     { FAIL("json_parse_basic", "wrong message count"); goto done; }
    if (strcmp(req.messages[0].role, "user") != 0)
                                   { FAIL("json_parse_basic", "role mismatch"); goto done; }
    if (strcmp(req.messages[0].content, "Hello world") != 0)
                                   { FAIL("json_parse_basic", "content mismatch"); goto done; }
    if (req.temperature != 0.7f)   { FAIL("json_parse_basic", "temperature mismatch"); goto done; }
    if (req.max_tokens  != 64)     { FAIL("json_parse_basic", "max_tokens mismatch"); goto done; }
    if (!req.stream)               { FAIL("json_parse_basic", "stream flag mismatch"); goto done; }
    PASS("json_parse_basic");
done:
    chat_request_free(&req);
}

/* ── 3. JSON parse: multi-turn conversation ─────────────────────────────── */
static void test_json_parse_multiturn(void) {
    const char *json =
        "{"
          "\"messages\":["
            "{\"role\":\"system\",\"content\":\"You are helpful.\"},"
            "{\"role\":\"user\",\"content\":\"What is 2+2?\"},"
            "{\"role\":\"assistant\",\"content\":\"4.\"},"
            "{\"role\":\"user\",\"content\":\"And 3+3?\"}"
          "]"
        "}";

    ChatRequest req;
    chat_request_init(&req);
    TernaryError err = chat_request_parse(json, &req);

    if (err != TN_OK)            { FAIL("json_parse_multiturn", "parse error"); goto done; }
    if (req.num_messages != 4)   { FAIL("json_parse_multiturn", "wrong count"); goto done; }
    if (strcmp(req.messages[0].role, "system") != 0)
                                 { FAIL("json_parse_multiturn", "msg0 role"); goto done; }
    if (strcmp(req.messages[3].content, "And 3+3?") != 0)
                                 { FAIL("json_parse_multiturn", "msg3 content"); goto done; }
    PASS("json_parse_multiturn");
done:
    chat_request_free(&req);
}

/* ── 4. JSON parse: escape sequences in content ─────────────────────────── */
static void test_json_parse_escapes(void) {
    const char *json =
        "{\"messages\":[{\"role\":\"user\","
                        "\"content\":\"line1\\nline2\\ttabbed\"}]}";

    ChatRequest req;
    chat_request_init(&req);
    TernaryError err = chat_request_parse(json, &req);

    if (err != TN_OK) { FAIL("json_parse_escapes", "parse error"); goto done; }
    if (req.num_messages != 1) { FAIL("json_parse_escapes", "count"); goto done; }
    const char *c = req.messages[0].content;
    if (!c) { FAIL("json_parse_escapes", "null content"); goto done; }
    if (c[5] != '\n') { FAIL("json_parse_escapes", "\\n not decoded"); goto done; }
    if (c[11] != '\t') { FAIL("json_parse_escapes", "\\t not decoded"); goto done; }
    PASS("json_parse_escapes");
done:
    chat_request_free(&req);
}

/* ── 5. JSON parse: unknown keys are silently skipped ────────────────────── */
static void test_json_parse_unknown_keys(void) {
    const char *json =
        "{\"future_field\":\"ignored\","
         "\"messages\":[{\"role\":\"user\",\"content\":\"hi\","
                         "\"extra\":42}],"
         "\"some_list\":[1,2,3]}";

    ChatRequest req;
    chat_request_init(&req);
    TernaryError err = chat_request_parse(json, &req);

    if (err != TN_OK)          { FAIL("json_parse_unknown", "parse error"); goto done; }
    if (req.num_messages != 1) { FAIL("json_parse_unknown", "count"); goto done; }
    if (strcmp(req.messages[0].content, "hi") != 0)
                               { FAIL("json_parse_unknown", "content"); goto done; }
    PASS("json_parse_unknown_keys");
done:
    chat_request_free(&req);
}

/* ── 6. JSON parse: malformed input returns error ───────────────────────── */
static void test_json_parse_malformed(void) {
    ChatRequest req;
    chat_request_init(&req);
    TernaryError err = chat_request_parse("not json at all {{{", &req);
    if (err == TN_OK) { FAIL("json_parse_malformed", "expected error"); }
    else PASS("json_parse_malformed");
    chat_request_free(&req);
    /* A schema from guided_json, then a response_format that fails to
     * parse: the schema is still the request's to free (LeakSanitizer). */
    chat_request_init(&req);
    err = chat_request_parse("{\"guided_json\":{\"type\":\"integer\"},"
                             "\"response_format\":{\"type\":5}}", &req);
    if (err == TN_OK) FAIL("json_parse_malformed_response_format", "expected error");
    else PASS("json_parse_malformed_response_format");
    chat_request_free(&req);
}

/* ── 6b. JSON parse: OpenAI "content parts" array (image upload, Phase 22.2) */
static void test_json_parse_content_parts(void) {
    const char *json =
        "{\"messages\":[{\"role\":\"user\",\"content\":["
            "{\"type\":\"text\",\"text\":\"What is in this image?\"},"
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,QUJD\"}}"
        "]}]}";

    ChatRequest req;
    chat_request_init(&req);
    TernaryError err = chat_request_parse(json, &req);

    if (err != TN_OK) { FAIL("json_parse_content_parts", "parse error"); goto done; }
    if (req.num_messages != 1) { FAIL("json_parse_content_parts", "wrong message count"); goto done; }
    if (!req.messages[0].content || strcmp(req.messages[0].content, "What is in this image?") != 0)
                                   { FAIL("json_parse_content_parts", "text part mismatch"); goto done; }
    if (!req.messages[0].image_data_url ||
        strcmp(req.messages[0].image_data_url, "data:image/png;base64,QUJD") != 0)
                                   { FAIL("json_parse_content_parts", "image_url mismatch"); goto done; }
    PASS("json_parse_content_parts");
done:
    chat_request_free(&req);
}

/* Several text parts reach the model joined with "\n" (vLLM's rule); only the
 * last one did. */
static void test_json_parse_content_parts_joined(void) {
    const char *json =
        "{\"messages\":[{\"role\":\"user\",\"content\":["
            "{\"type\":\"text\",\"text\":\"first\"},"
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,QUJD\"}},"
            "{\"type\":\"text\",\"text\":\"second\"},"
            "{\"type\":\"text\",\"text\":\"\"}"
        "]}]}";
    ChatRequest req;
    chat_request_init(&req);
    TernaryError err = chat_request_parse(json, &req);
    if (err != TN_OK || req.num_messages != 1 || !req.messages[0].content ||
        strcmp(req.messages[0].content, "first\nsecond\n") != 0)
        FAIL("json_parse_content_parts_joined", req.num_messages == 1 && req.messages[0].content
                                                ? req.messages[0].content : "parse error");
    else PASS("json_parse_content_parts_joined");
    chat_request_free(&req);
}

/* ── 6c. JSON parse: plain string content still works alongside content-parts */
static void test_json_parse_content_parts_text_only_message_still_plain_string(void) {
    const char *json =
        "{\"messages\":["
          "{\"role\":\"user\",\"content\":["
            "{\"type\":\"text\",\"text\":\"describe it\"},"
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/jpeg;base64,Zm9v\"}}"
          "]},"
          "{\"role\":\"assistant\",\"content\":\"plain reply\"}"
        "]}";

    ChatRequest req;
    chat_request_init(&req);
    TernaryError err = chat_request_parse(json, &req);

    if (err != TN_OK) { FAIL("content_parts_mixed_with_plain_string", "parse error"); goto done; }
    if (req.num_messages != 2) { FAIL("content_parts_mixed_with_plain_string", "wrong count"); goto done; }
    if (!req.messages[0].image_data_url) { FAIL("content_parts_mixed_with_plain_string", "msg0 missing image"); goto done; }
    if (req.messages[1].image_data_url != NULL) { FAIL("content_parts_mixed_with_plain_string", "msg1 must have no image"); goto done; }
    if (strcmp(req.messages[1].content, "plain reply") != 0) { FAIL("content_parts_mixed_with_plain_string", "msg1 content mismatch"); goto done; }
    PASS("content_parts_mixed_with_plain_string");
done:
    chat_request_free(&req);
}

/* ── 7. chat_template_detect ─────────────────────────────────────────────── */
static void test_template_detect(void) {
    assert(chat_template_detect("llama-3-8b")    == CHAT_TMPL_LLAMA3);
    assert(chat_template_detect("Mistral-7B")    == CHAT_TMPL_MISTRAL);
    assert(chat_template_detect("deepseek-r1")   == CHAT_TMPL_DEEPSEEK);
    assert(chat_template_detect("SmolLM")        == CHAT_TMPL_CHATML);
    assert(chat_template_detect(NULL)            == CHAT_TMPL_CHATML);
    PASS("chat_template_detect");
}

/* ── 8. chat_compile_prompt: ChatML format ───────────────────────────────── */
static void test_compile_chatml(void) {
    ChatRequest req;
    chat_request_init(&req);
    const char *json =
        "{\"messages\":["
          "{\"role\":\"system\",\"content\":\"Be helpful.\"},"
          "{\"role\":\"user\",\"content\":\"Hello!\"}"
        "]}";
    chat_request_parse(json, &req);

    char out[4096];
    TernaryError err = chat_compile_prompt(&req, CHAT_TMPL_CHATML, out, sizeof(out));
    if (err != TN_OK) { FAIL("compile_chatml", "compile error"); goto done; }
    if (!strstr(out, "<|im_start|>system\nBe helpful."))
                       { FAIL("compile_chatml", "missing system block"); goto done; }
    if (!strstr(out, "<|im_start|>user\nHello!"))
                       { FAIL("compile_chatml", "missing user block"); goto done; }
    if (!strstr(out, "<|im_start|>assistant"))
                       { FAIL("compile_chatml", "missing assistant prompt"); goto done; }
    PASS("compile_chatml");
done:
    chat_request_free(&req);
}

/* ── 9. chat_compile_prompt: Llama-3 format ─────────────────────────────── */
static void test_compile_llama3(void) {
    ChatRequest req;
    chat_request_init(&req);
    const char *json =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"What is AI?\"}]}";
    chat_request_parse(json, &req);

    char out[4096];
    TernaryError err = chat_compile_prompt(&req, CHAT_TMPL_LLAMA3, out, sizeof(out));
    if (err != TN_OK) { FAIL("compile_llama3", "compile error"); goto done; }
    if (!strstr(out, "<|begin_of_text|>"))
                       { FAIL("compile_llama3", "missing begin_of_text"); goto done; }
    if (!strstr(out, "<|start_header_id|>user<|end_header_id|>"))
                       { FAIL("compile_llama3", "missing header"); goto done; }
    if (!strstr(out, "What is AI?"))
                       { FAIL("compile_llama3", "missing content"); goto done; }
    PASS("compile_llama3");
done:
    chat_request_free(&req);
}

/* ── 10. resp_json: chat body, chunk and usage chunk shapes ─────────────── */
static void test_resp_json_shapes(void) {
    RespChoice ch;
    memset(&ch, 0, sizeof(ch));
    ch.text = "say \"hi\"";
    ch.finish_reason = "length";
    RespDesc d;
    memset(&d, 0, sizeof(d));
    d.id = "chatcmpl-x";
    d.model = "m";
    d.created = 7;
    d.choices = &ch;
    d.n_choices = 1;
    d.with_usage = 1;
    d.prompt_tokens = 3;
    d.completion_tokens = 2;
    char *whole = resp_json(&d);
    d.chunk = d.sse = 1;
    d.with_usage = 0;
    ch.finish_reason = NULL;
    char *chunk = resp_json(&d);
    d.with_usage = 1;
    d.n_choices = 0;
    RespTimings tm = { 2, 1, 2, 50.0, 0.0 };
    d.timings = &tm;
    char *usage = resp_json(&d);
    int ok = whole && chunk && usage &&
             strcmp(whole, "{\"id\":\"chatcmpl-x\",\"object\":\"chat.completion\",\"created\":7,"
                    "\"model\":\"m\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                    "\"content\":\"say \\\"hi\\\"\"},\"logprobs\":null,\"finish_reason\":\"length\"}],"
                    "\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"total_tokens\":5,"
                    "\"prompt_tokens_details\":{\"cached_tokens\":0}}}") == 0 &&
             strncmp(chunk, "data: {", 7) == 0 && strstr(chunk, "\"chat.completion.chunk\"") &&
             strstr(chunk, "\"delta\":{\"content\":\"say") && strstr(chunk, "\"finish_reason\":null}]}\n\n") &&
             strstr(usage, "\"choices\":[],\"usage\":{\"prompt_tokens\":3") &&
             strstr(usage, "\"timings\":{\"cache_n\":1,\"prompt_n\":2,\"prompt_ms\":50,"
                           "\"prompt_per_second\":40,\"predicted_n\":2,\"predicted_ms\":0,"
                           "\"predicted_per_second\":0}}");
    if (!ok) printf("    whole=%s\n    chunk=%s    usage=%s", whole, chunk, usage);
    free(whole); free(chunk); free(usage);
    if (ok) PASS("resp_json_shapes"); else FAIL("resp_json_shapes", "see above");
}

/* ── 11. logprob records: parse, both response shapes ─────────────────── */
static void test_resp_json_logprobs(void) {
    static char *vocab[] = { "a", "b", "\xE2\x82" /* half a character */ };
    Tokenizer tok;
    memset(&tok, 0, sizeof(tok));
    tok.vocab = vocab;
    tok.vocab_size = 3;
    tok.bos_token_id = -1;
    tok.vocab_type = TN_VOCAB_SPM;   /* pieces are raw UTF-8 */
    LogprobList l;
    memset(&l, 0, sizeof(l));
    l.stride = 3;
    int ok = lp_list_add_record(&l, "1 -0.5 1 -0.5 0 -1.25") == 0 &&
             lp_list_add_record(&l, "2 -3 0 -0.1") == 0 &&
             lp_list_add_record(&l, "x") != 0 && l.n == 2;
    RespChoice ch;
    memset(&ch, 0, sizeof(ch));
    ch.text = "b";
    ch.lp = &l;
    ch.lp_to = 2;
    long off = 0;
    ch.text_offset = &off;
    RespDesc d;
    memset(&d, 0, sizeof(d));
    d.id = "x";
    d.tok = &tok;
    d.choices = &ch;
    d.n_choices = 1;
    char *chat = resp_json(&d);
    d.completions = 1;
    char *cmpl = resp_json(&d);
    ok = ok && chat && cmpl &&
         strstr(chat, "\"logprobs\":{\"content\":[{\"token\":\"b\",\"logprob\":-0.5,\"bytes\":[98],"
                      "\"top_logprobs\":[{\"token\":\"b\",\"logprob\":-0.5,\"bytes\":[98]},"
                      "{\"token\":\"a\",\"logprob\":-1.25,\"bytes\":[97]}]},"
                      "{\"token\":\"\xEF\xBF\xBD\",\"logprob\":-3,\"bytes\":[226,130],"
                      "\"top_logprobs\":[{\"token\":\"a\",\"logprob\":-0.1,\"bytes\":[97]}]}]}") &&
         strstr(cmpl, "\"logprobs\":{\"tokens\":[\"b\",\"\xEF\xBF\xBD\"],\"token_logprobs\":[-0.5,-3],"
                      "\"top_logprobs\":[{\"b\":-0.5,\"a\":-1.25},{\"\xEF\xBF\xBD\":-3,\"a\":-0.1}],"
                      "\"text_offset\":[0,1]}") && off == 2;
    if (!ok) printf("    chat=%s\n    cmpl=%s\n", chat, cmpl);
    free(chat); free(cmpl);
    lp_list_free(&l);
    if (ok) PASS("resp_json_logprobs"); else FAIL("resp_json_logprobs", "see above");
}

/* ── 12. logprobs fields are recorded as sent ──────────────────────────── */
static void test_json_parse_logprobs(void) {
    ChatRequest a, b, c;
    chat_request_init(&a); chat_request_init(&b); chat_request_init(&c);
    chat_request_parse("{\"messages\":[],\"logprobs\":true,\"top_logprobs\":5}", &a);
    chat_request_parse("{\"prompt\":\"x\",\"logprobs\":3}", &b);
    chat_request_parse("{\"prompt\":\"x\",\"logprobs\":\"yes\"}", &c);
    int ok = a.logprobs_kind == 1 && a.logprobs_value == 1 && a.top_logprobs == 5 && !a.invalid &&
             b.logprobs_kind == 2 && b.logprobs_value == 3 && !b.invalid &&
             c.invalid && strcmp(c.invalid, "logprobs") == 0;
    chat_request_free(&a); chat_request_free(&b); chat_request_free(&c);
    if (ok) PASS("json_parse_logprobs"); else FAIL("json_parse_logprobs", "fields not recorded");
}

/* ── 13. logit_bias, stop_token_ids, min_tokens ─────────────────────────── */
static void test_json_parse_bias_stops(void) {
    ChatRequest a, b, c, d;
    chat_request_init(&a); chat_request_init(&b); chat_request_init(&c); chat_request_init(&d);
    chat_request_parse("{\"logit_bias\":{\"7\":-100,\"12\":250.5},\"stop_token_ids\":[3, 4],"
                       "\"min_tokens\":5}", &a);
    chat_request_parse("{\"logit_bias\":{\"x\":1}}", &b);
    chat_request_parse("{\"stop_token_ids\":[1.5]}", &c);
    char big[8192];
    int n = snprintf(big, sizeof(big), "{\"logit_bias\":{");
    for (int i = 0; i < 301; i++) n += snprintf(big + n, sizeof(big) - (size_t)n, "%s\"%d\":1", i ? "," : "", i);
    snprintf(big + n, sizeof(big) - (size_t)n, "}}");
    chat_request_parse(big, &d);
    int ok = !a.invalid && a.n_bias == 2 && a.bias_ids[0] == 7 && a.bias_vals[0] == -100.0f &&
             a.bias_ids[1] == 12 && a.bias_vals[1] == 100.0f && a.n_stop_ids == 2 && a.stop_ids[1] == 4 &&
             a.min_tokens == 5 && (a.set_mask & CHAT_SET_MIN_TOKENS) &&
             b.invalid && strcmp(b.invalid, "logit_bias") == 0 &&
             c.invalid && strcmp(c.invalid, "stop_token_ids") == 0 &&
             d.invalid && d.n_bias == 300;
    chat_request_free(&a); chat_request_free(&b); chat_request_free(&c); chat_request_free(&d);
    if (ok) PASS("json_parse_bias_stops"); else FAIL("json_parse_bias_stops", "fields or limits wrong");
}

/* ── 14. chat_compile_prompt: buffer exactly full returns TN_OK ─────────── */
static void test_compile_tiny_buffer(void) {
    ChatRequest req;
    chat_request_init(&req);
    const char *json = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    chat_request_parse(json, &req);

    char out[1];
    /* Buffer of 1 byte is too small for any template — should return TN_ERR_OOM */
    TernaryError err = chat_compile_prompt(&req, CHAT_TMPL_CHATML, out, 1);
    if (err == TN_OK) {
        FAIL("compile_tiny_buffer_no_crash", "expected TN_ERR_OOM but got TN_OK");
    } else {
        PASS("compile_tiny_buffer_no_crash");
    }
    chat_request_free(&req);
}

/* ── main ────────────────────────────────────────────────────────────────── */
/* 2026-11-10 (ROADMAP Stage 1.6): known-but-unimplemented fields are refused
 * (the server answers 400 naming .unsupported); their default values and
 * unknown keys are accepted. */
static void test_json_parse_unsupported_fields(void) {
    static const struct { const char *extra; const char *field; } cases[] = {
        { "\"response_format\":{\"type\":\"yaml\"}", "response_format" },
        { "\"stream_options\":{\"include_usage\":true,\"continuous_usage_stats\":true}", "stream_options" },
    };
    static const char *ok_extras[] = {
        "\"n\":1", "\"logprobs\":false", "\"top_logprobs\":0", "\"tools\":[]",
        "\"tool_choice\":\"none\"", "\"tool_choice\":\"auto\"", "\"logit_bias\":{}",
        "\"response_format\":{\"type\":\"text\"}", "\"response_format\":{\"type\":\"json_object\"}",
        "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"x\",\"schema\":{}}}",
        "\"stream_options\":{\"include_usage\":true}", "\"some_future_key\":{\"a\":[1,2]}",
        "\"n\":null", "\"tools\":null",
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}]",
        "\"functions\":[{\"name\":\"f\"}]", "\"tool_choice\":\"required\"",
        "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"f\"}}",
        "\"function_call\":{\"name\":\"f\"}", "\"parallel_tool_calls\":false",
    };
    char json[512];
    int bad = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        snprintf(json, sizeof(json),
                 "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],%s,\"max_tokens\":5}",
                 cases[i].extra);
        ChatRequest req;
        chat_request_init(&req);
        TernaryError err = chat_request_parse(json, &req);
        if (err != TN_OK || !req.unsupported || strcmp(req.unsupported, cases[i].field) != 0 ||
            req.max_tokens != 5) {
            printf("    case %s: err=%d unsupported=%s\n", cases[i].extra, (int)err,
                   req.unsupported ? req.unsupported : "(none)");
            bad++;
        }
        chat_request_free(&req);
    }
    for (size_t i = 0; i < sizeof(ok_extras) / sizeof(ok_extras[0]); i++) {
        snprintf(json, sizeof(json),
                 "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],%s,\"max_tokens\":5}",
                 ok_extras[i]);
        ChatRequest req;
        chat_request_init(&req);
        TernaryError err = chat_request_parse(json, &req);
        if (err != TN_OK || req.unsupported || req.max_tokens != 5) {
            printf("    accepted case %s: err=%d unsupported=%s\n", ok_extras[i], (int)err,
                   req.unsupported ? req.unsupported : "(none)");
            bad++;
        }
        chat_request_free(&req);
    }
    if (bad) FAIL("json_parse_unsupported_fields", "see cases above");
    else PASS("json_parse_unsupported_fields");
}

/* 2026-11-29 (ROADMAP 3.23): vLLM's structured outputs. structured_outputs
 * {regex|choice|grammar|json} and the guided_* fields set guided_kind /
 * guided_text (json: json_schema) and the param an error names; two
 * constraints in one request are invalid; response_format text leaves a
 * guided constraint alone; structural_tag is refused. */
static void test_json_parse_structured_outputs(void) {
    static const struct {
        const char *extra;
        int kind;
        const char *text;
        const char *param;
        int schema;
    } ok[] = {
        { "\"guided_regex\":\"\\\\d+\"", GUIDED_REGEX, "\\d+", "guided_regex", 0 },
        { "\"guided_choice\":[\"a\",\"b\"]", GUIDED_CHOICE, "[\"a\",\"b\"]", "guided_choice", 0 },
        { "\"guided_grammar\":\"root ::= \\\"x\\\"\"", GUIDED_GRAMMAR, "root ::= \"x\"",
          "guided_grammar", 0 },
        { "\"guided_json\":{\"type\":\"integer\"}", GUIDED_NONE, NULL, "guided_json", 1 },
        { "\"structured_outputs\":{\"regex\":\"[ab]\"}", GUIDED_REGEX, "[ab]",
          "structured_outputs", 0 },
        { "\"structured_outputs\":{\"choice\":[\"x\"],\"disable_any_whitespace\":true}",
          GUIDED_CHOICE, "[\"x\"]", "structured_outputs", 0 },
        { "\"structured_outputs\":{\"json\":\"{\\\"type\\\":\\\"string\\\"}\"}", GUIDED_NONE, NULL,
          "structured_outputs", 1 },
        { "\"guided_regex\":\"a\",\"response_format\":{\"type\":\"text\"}", GUIDED_REGEX, "a",
          "guided_regex", 0 },
        { "\"guided_regex\":null", GUIDED_NONE, NULL, NULL, 0 },
        { "\"structured_outputs\":{\"json_object\":true},\"response_format\":{\"type\":\"text\"}",
          GUIDED_NONE, NULL, NULL, 0 },
    };
    static const char *two[] = {
        "\"guided_regex\":\"a\",\"guided_choice\":[\"b\"]",
        "\"structured_outputs\":{\"regex\":\"a\"},\"response_format\":{\"type\":\"json_object\"}",
        ("\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"schema\":{}}},"
         "\"guided_regex\":\"a\""),
        "\"guided_choice\":\"a\"",
        "\"guided_regex\":\"a\\u0000|b\"",
    };
    char json[512];
    int bad = 0;
    for (size_t i = 0; i < sizeof(ok) / sizeof(ok[0]); i++) {
        snprintf(json, sizeof(json), "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],%s}",
                 ok[i].extra);
        ChatRequest req;
        chat_request_init(&req);
        TernaryError err = chat_request_parse(json, &req);
        int good = err == TN_OK && !req.invalid && req.guided_kind == ok[i].kind &&
                   (!ok[i].text || (req.guided_text && strcmp(req.guided_text, ok[i].text) == 0)) &&
                   (!ok[i].param ||
                    (req.constraint_param && strcmp(req.constraint_param, ok[i].param) == 0)) &&
                   (req.json_schema != NULL) == ok[i].schema;
        if (!good) {
            printf("    case %s: err=%d kind=%d text=%s param=%s invalid=%s\n", ok[i].extra,
                   (int)err, req.guided_kind, req.guided_text ? req.guided_text : "-",
                   req.constraint_param ? req.constraint_param : "-",
                   req.invalid ? req.invalid_why : "-");
            bad++;
        }
        chat_request_free(&req);
    }
    for (size_t i = 0; i < sizeof(two) / sizeof(two[0]); i++) {
        snprintf(json, sizeof(json), "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],%s}",
                 two[i]);
        ChatRequest req;
        chat_request_init(&req);
        TernaryError err = chat_request_parse(json, &req);
        if (err != TN_OK || !req.invalid) { printf("    accepted %s\n", two[i]); bad++; }
        chat_request_free(&req);
    }
    ChatRequest req;
    chat_request_init(&req);
    (void)chat_request_parse("{\"structured_outputs\":{\"structural_tag\":\"x\"}}", &req);
    if (!req.unsupported || strcmp(req.unsupported, "structured_outputs") != 0) {
        printf("    structural_tag\n");
        bad++;
    }
    chat_request_free(&req);
    if (bad) FAIL("json_parse_structured_outputs", "see cases above");
    else PASS("json_parse_structured_outputs");
}

/* 2026-11-10: a seed is read exactly (not through a double), and integer
 * fields far out of range are clamped instead of overflowing the cast. */
static void test_json_parse_integers(void) {
    ChatRequest req;
    chat_request_init(&req);
    TernaryError err = chat_request_parse(
        "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"seed\":9007199254740993,"
        "\"max_tokens\":1e30,\"top_k\":-1e30,\"penalty_last_n\":12.7}", &req);
    int ok = err == TN_OK && req.seed == 9007199254740993LL && req.max_tokens == 2147483647 &&
             req.top_k == -2147483647 - 1 && req.penalty_last_n == 12;
    chat_request_free(&req);
    if (ok) PASS("json_parse_integers"); else FAIL("json_parse_integers", "seed/clamp mismatch");
}

int main(void) {
    printf("=== Phase 21 API Server Tests ===\n");

    test_chat_request_init();
    test_json_parse_basic();
    test_json_parse_multiturn();
    test_json_parse_escapes();
    test_json_parse_unknown_keys();
    test_json_parse_unsupported_fields();
    test_json_parse_integers();
    test_json_parse_structured_outputs();
    test_json_parse_malformed();
    test_json_parse_content_parts();
    test_json_parse_content_parts_joined();
    test_json_parse_content_parts_text_only_message_still_plain_string();
    test_template_detect();
    test_compile_chatml();
    test_compile_llama3();
    test_resp_json_shapes();
    test_resp_json_logprobs();
    test_json_parse_logprobs();
    test_json_parse_bias_stops();
    test_compile_tiny_buffer();

    printf("\n");
    if (g_failures == 0) {
        printf("=== All API tests passed ===\n");
        return 0;
    } else {
        printf("=== %d test(s) FAILED ===\n", g_failures);
        return 1;
    }
}
