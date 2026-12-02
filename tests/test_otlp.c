/*
 * tests/test_otlp.c: the OTLP exporter's pure parts (api/otlp.h): the
 * --otlp-endpoint URL, the W3C traceparent header, span ids, and the
 * OTLP/HTTP JSON a span becomes.
 */
#include "test_harness.h"
#include "api/otlp.h"
#include "runtime/tail_kinds.h"

#include <stdlib.h>
#include <string.h>

static void test_endpoint(void) {
    char host[64], path[64];
    int port = 0;
    const char *why = NULL;
    TEST_ASSERT(otlp_endpoint_parse("http://127.0.0.1:4318", host, sizeof(host), &port, path,
                                    sizeof(path), &why) == 0 &&
                strcmp(host, "127.0.0.1") == 0 && port == 4318 &&
                strcmp(path, "/v1/traces") == 0, "host:port gets /v1/traces");
    TEST_ASSERT(otlp_endpoint_parse("http://otel/", host, sizeof(host), &port, path, sizeof(path),
                                    &why) == 0 &&
                port == 4318 && strcmp(path, "/v1/traces") == 0, "no port: 4318");
    TEST_ASSERT(otlp_endpoint_parse("http://c:9000/collector/v1/traces", host, sizeof(host), &port,
                                    path, sizeof(path), &why) == 0 && port == 9000 &&
                strcmp(path, "/collector/v1/traces") == 0, "a full traces path is kept");
    TEST_ASSERT(otlp_endpoint_parse("https://c:4318", host, sizeof(host), &port, path, sizeof(path),
                                    &why) != 0 &&
                why && strstr(why, "https"), "https refused, named");
    TEST_ASSERT(otlp_endpoint_parse("c:4318", host, sizeof(host), &port, path, sizeof(path),
                                    &why) != 0,
                "no scheme refused");
    TEST_ASSERT(otlp_endpoint_parse("http://c:0", host, sizeof(host), &port, path, sizeof(path),
                                    &why) != 0 &&
                otlp_endpoint_parse("http://c:99999", host, sizeof(host), &port, path,
                                    sizeof(path), &why) != 0 &&
                otlp_endpoint_parse("http://:80", host, sizeof(host), &port, path, sizeof(path),
                                    &why) != 0,
                "bad port or no host refused");
}

static void test_traceparent(void) {
    uint8_t t[16] = { 0 }, p[8] = { 0 };
    TEST_ASSERT(otlp_traceparent_parse("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
                                       t, p) == 1 &&
                t[0] == 0x4b && t[15] == 0x36 && p[0] == 0x00 && p[7] == 0xb7,
                "the W3C example parses");
    uint8_t t2[16] = { 0 }, p2[8] = { 0 };
    TEST_ASSERT(otlp_traceparent_parse("00-00000000000000000000000000000000-00f067aa0ba902b7-01",
                                       t2, p2) == 0 &&
                t2[0] == 0, "an all-zero trace id is invalid and changes nothing");
    TEST_ASSERT(otlp_traceparent_parse("00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01",
                                       t2, p2) == 0,
                "an all-zero parent id is invalid");
    TEST_ASSERT(otlp_traceparent_parse("00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01",
                                       t2, p2) == 0,
                "uppercase hex is invalid (W3C)");
    TEST_ASSERT(otlp_traceparent_parse("ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
                                       t2, p2) == 0,
                "version ff is invalid");
    TEST_ASSERT(otlp_traceparent_parse("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7",
                                       t2, p2) == 0 &&
                otlp_traceparent_parse(NULL, t2, p2) == 0 &&
                otlp_traceparent_parse("", t2, p2) == 0,
                "short or missing is invalid");
    TEST_ASSERT(otlp_traceparent_parse("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-x",
                                       t2, p2) == 0,
                "version 00 with trailing data is invalid");
    TEST_ASSERT(otlp_traceparent_parse("01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-x",
                                       t2, p2) == 1,
                "a later version may carry more fields");
}

static void test_ids(void) {
    OtlpSpan a, b;
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    TEST_ASSERT(otlp_span_ids(&a) == 0 && otlp_span_ids(&b) == 0, "ids from the OS");
    TEST_ASSERT(memcmp(a.trace_id, b.trace_id, 16) != 0 && memcmp(a.span_id, b.span_id, 8) != 0,
                "fresh trace and span ids differ");
    uint8_t keep[16];
    memcpy(keep, a.trace_id, 16);
    uint8_t old_span[8];
    memcpy(old_span, a.span_id, 8);
    TEST_ASSERT(otlp_span_ids(&a) == 0 && memcmp(a.trace_id, keep, 16) == 0 &&
                memcmp(a.span_id, old_span, 8) != 0,
                "a joined trace keeps its trace id, with a new span id");
}

static void test_json(void) {
    OtlpSpan s;
    memset(&s, 0, sizeof(s));
    for (int i = 0; i < 16; i++) s.trace_id[i] = (uint8_t)(0x10 + i);
    for (int i = 0; i < 8; i++) s.span_id[i] = (uint8_t)(0xa0 + i);
    s.parent_id[7] = 1;
    s.start_unix_ns = 1795987000000000000LL;
    s.end_unix_ns = s.start_unix_ns + 250000000LL;
    snprintf(s.name, sizeof(s.name), "POST /v1/chat/completions");
    snprintf(s.request_id, sizeof(s.request_id), "chatcmpl-abc");
    s.status = 200;
    s.ttft_s = 0.05;
    s.queue_s = -1;
    s.prompt_tokens = 37;
    s.completion_tokens = 16;
    char *j = otlp_json(&s, NULL, 1, "davros");
    TEST_ASSERT(j != NULL, "json");
    TEST_ASSERT(j && strstr(j, "\"traceId\":\"101112131415161718191a1b1c1d1e1f\"") &&
                strstr(j, "\"spanId\":\"a0a1a2a3a4a5a6a7\"") &&
                strstr(j, "\"parentSpanId\":\"0000000000000001\""),
                "ids in lowercase hex");
    TEST_ASSERT(j && strstr(j, "\"startTimeUnixNano\":\"1795987000000000000\"") &&
                strstr(j, "\"endTimeUnixNano\":\"1795987000250000000\""),
                "times as decimal strings (OTLP/JSON)");
    TEST_ASSERT(j && strstr(j, "\"kind\":2") && strstr(j, "\"name\":\"POST /v1/chat/completions\""),
                "a SERVER span named by its route");
    TEST_ASSERT(j &&
                strstr(j, "\"key\":\"http.response.status_code\","
                          "\"value\":{\"intValue\":\"200\"}") &&
                strstr(j, "\"key\":\"gen_ai.usage.input_tokens\","
                          "\"value\":{\"intValue\":\"37\"}") &&
                strstr(j, "\"key\":\"gen_ai.response.id\","
                          "\"value\":{\"stringValue\":\"chatcmpl-abc\"}"),
                "attributes");
    TEST_ASSERT(j && strstr(j, "davros.time_to_first_token_s") && !strstr(j, "davros.queue_time_s"),
                "a figure not reached is left out");
    TEST_ASSERT(j && strstr(j, "\"key\":\"service.name\",\"value\":{\"stringValue\":\"davros\"}") &&
                !strstr(j, "\"status\""), "resource; no error status for a 200");
    free(j);
    s.status = 503;
    memset(s.parent_id, 0, sizeof(s.parent_id));
    j = otlp_json(&s, NULL, 1, "davros");
    TEST_ASSERT(j && strstr(j, "\"status\":{\"code\":2}") && !strstr(j, "parentSpanId"),
                "a 5xx is an error span; a root span has no parent");
    free(j);
}

/* Strings a span carries (a name, a request id) are JSON-escaped: a
 * quote, a backslash, a newline and a control character as escapes, and
 * invalid UTF-8 as U+FFFD, so the body stays valid JSON whatever a later
 * attribute (a model name, an error string, a client's header) holds. */
static void test_escaping(void) {
    OtlpSpan s;
    memset(&s, 0, sizeof(s));
    s.trace_id[0] = 1;
    s.span_id[0] = 1;
    s.status = 200;
    s.ttft_s = s.queue_s = -1;
    snprintf(s.name, sizeof(s.name), "P \"q\" \\b\nn\x01\xffx");
    snprintf(s.request_id, sizeof(s.request_id), "id\"\\\n\x02\xfe");
    char *j = otlp_json(&s, NULL, 1, "davros");
    TEST_ASSERT(j && strstr(j, "\"name\":\"P \\\"q\\\" \\\\b\\nn\\u0001\xEF\xBF\xBDx\""),
                "the name's quote, backslash, newline, control byte and bad UTF-8 are escaped");
    TEST_ASSERT(j && strstr(j, "{\"stringValue\":\"id\\\"\\\\\\n\\u0002\xEF\xBF\xBD\"}"),
                "so are an attribute's");
    int raw = 0;
    for (const unsigned char *p = (const unsigned char *)j; j && *p; p++)
        raw |= *p < 0x20 || *p >= 0xf8;
    TEST_ASSERT(j && !raw, "no raw control byte or invalid UTF-8 lead byte in the body");
    free(j);
}

/* With --trace-requests, a span carries its request's recorded path:
 * events at their wall-clock times (the span's start plus the monotonic
 * offset), only the first token message as an event, the counts as
 * attributes; a path the ring lost is marked. */
static void test_trace_events(void) {
    OtlpSpan s;
    memset(&s, 0, sizeof(s));
    s.trace_id[0] = 1;
    s.span_id[0] = 1;
    s.status = 200;
    s.ttft_s = s.queue_s = -1;
    s.start_unix_ns = 1795987000000000000LL;
    s.start_mono_ns = 5000;
    snprintf(s.request_id, sizeof(s.request_id), "chatcmpl-t");
    ReqTraceEvent ev[] = {
        { 5000, DV_TAIL_REQUEST, 1 }, { 6000, DV_TAIL_ADMIT, 0 }, { 7000, DV_TAIL_QUEUED, 2 },
        { 8000, DV_TAIL_STARTED, 0 }, { 9000, DV_TAIL_PIECES, 9 }, { 9500, DV_TAIL_PIECES, 5 },
        { 10000, DV_TAIL_DONE, 0 }, { 11000, DV_TAIL_END, 200 },
    };
    ReqTrace t;
    memset(&t, 0, sizeof(t));
    t.found = 1;
    t.events = ev;
    t.n_events = (int)(sizeof(ev) / sizeof(ev[0]));
    t.n_steps = 3;
    t.step_rows = 12;
    char *j = otlp_json(&s, &t, 1, "davros");
    TEST_ASSERT(j && strstr(j, "\"events\":[{\"timeUnixNano\":\"1795987000000001000\","
                               "\"name\":\"admit\""),
                "admit 1 us after the span's start");
    TEST_ASSERT(j && strstr(j, "\"name\":\"queued\",\"attributes\":"
                               "[{\"key\":\"davros.queue_position\","
                               "\"value\":{\"intValue\":\"2\"}}]"), "queued with its position");
    TEST_ASSERT(j && strstr(j, "{\"timeUnixNano\":\"1795987000000004000\","
                               "\"name\":\"first_token\"}") &&
                !strstr(j, "1795987000000004500"), "only the first token message is an event");
    TEST_ASSERT(j && strstr(j, "\"name\":\"end\",\"attributes\":"
                               "[{\"key\":\"http.response.status_code\""),
                "the end with its status");
    TEST_ASSERT(j && strstr(j, "\"key\":\"davros.trace.token_messages\","
                               "\"value\":{\"intValue\":\"2\"}") &&
                strstr(j, "\"key\":\"davros.trace.steps\",\"value\":{\"intValue\":\"3\"}") &&
                strstr(j, "\"key\":\"davros.trace.step_rows\",\"value\":{\"intValue\":\"12\"}"),
                "counts as attributes");
    free(j);
    t.found = 0;
    j = otlp_json(&s, &t, 1, "davros");
    TEST_ASSERT(j && strstr(j, "\"key\":\"davros.trace.lost\"") && !strstr(j, "\"events\""),
                "a lost path is marked, with no events");
    free(j);
    j = otlp_json(&s, NULL, 1, "davros");
    TEST_ASSERT(j && !strstr(j, "davros.trace") && !strstr(j, "\"events\""), "off: neither");
    free(j);
}

int main(void) {
    printf("=== OTLP export ===\n");
    RUN_TEST(test_endpoint);
    RUN_TEST(test_traceparent);
    RUN_TEST(test_ids);
    RUN_TEST(test_json);
    RUN_TEST(test_escaping);
    RUN_TEST(test_trace_events);
    TEST_SUMMARY();
}
