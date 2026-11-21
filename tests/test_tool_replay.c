/*
 * tests/test_tool_replay.c — exact tool-call replay (api/tool_replay.h,
 * ROADMAP 3.12): a kept turn replaces the assistant message that carries
 * exactly its calls and content, for its owner only; anything else is left
 * to the template.
 */
#include "test_harness.h"
#include "api/tool_replay.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *RAW = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

static void keep(const char *owner) {
    ToolCall c = { (char *)"abcdefghi", (char *)"get_weather", (char *)"{\"city\":\"Paris\"}" };
    tool_replay_put(owner, RAW, "", &c, 1);
}

static char *history(const char *id, const char *args, const char *content) {
    static char buf[1024];
    snprintf(buf, sizeof(buf),
             "[{\"role\":\"user\",\"content\":\"weather?\"},{\"role\":\"assistant\",\"content\":%s,"
             "\"tool_calls\":[{\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
             "\"arguments\":%s}}]},{\"role\":\"tool\",\"tool_call_id\":\"%s\",\"content\":\"18C\"}]",
             content, id, args, id);
    return buf;
}

static void test_replay(void) {
    tool_replay_clear();
    keep("owner-a");
    int n = 0;
    /* The client sends the arguments back as a string, spaced its own way. */
    char *out = tool_replay_apply(history("abcdefghi", "\"{\\\"city\\\": \\\"Paris\\\"}\"", "null"), "owner-a", &n);
    TEST_ASSERT(out && n == 1, "the matching assistant turn is replayed");
    TEST_ASSERT(out && strstr(out, "\"content\":\"<tool_call>\\n{\\\"name\\\": \\\"get_weather\\\"") &&
                !strstr(out, "\"tool_calls\""), "as the sampled text, without its tool_calls");
    TEST_ASSERT(out && strstr(out, "\"role\":\"tool\""), "the other messages stay");
    free(out);
    out = tool_replay_apply(history("abcdefghi", "{\"city\":\"Paris\"}", "\"\""), "owner-a", &n);
    TEST_ASSERT(out && n == 1, "arguments as an object and content \"\" match too");
    free(out);
    struct { const char *id, *args, *content, *owner, *why; } miss[] = {
        { "zzzzzzzzz", "{\"city\":\"Paris\"}", "null", "owner-a", "another call id" },
        { "abcdefghi", "{\"city\":\"Lyon\"}", "null", "owner-a", "other arguments" },
        { "abcdefghi", "{\"city\":\"Paris\"}", "\"I will check.\"", "owner-a", "other content" },
        { "abcdefghi", "{\"city\":\"Paris\"}", "null", "owner-b", "another owner" },
    };
    for (size_t i = 0; i < sizeof(miss) / sizeof(miss[0]); i++) {
        out = tool_replay_apply(history(miss[i].id, miss[i].args, miss[i].content), miss[i].owner, &n);
        TEST_ASSERT(!out && n == 0, miss[i].why);
        free(out);
    }
    tool_replay_clear();
    out = tool_replay_apply(history("abcdefghi", "{\"city\":\"Paris\"}", "null"), "owner-a", &n);
    TEST_ASSERT(!out, "nothing after clear");
}

/* The template, not the replay, renders a turn that reasoned first. */
static void test_reasoning_not_kept(void) {
    tool_replay_clear();
    ToolCall c = { (char *)"abcdefghi", (char *)"get_weather", (char *)"{\"city\":\"Paris\"}" };
    char raw[256];
    snprintf(raw, sizeof(raw), "<think>\nThe user wants Paris.\n</think>\n\n%s", RAW);
    tool_replay_put("owner-a", raw, "", &c, 1);
    int n = 0;
    char *out = tool_replay_apply(history("abcdefghi", "{\"city\":\"Paris\"}", "null"), "owner-a", &n);
    TEST_ASSERT(!out && n == 0, "a turn with a <think> block is not replayed");
    free(out);
    tool_replay_clear();
}

static void test_bounded(void) {
    tool_replay_clear();
    keep("");
    char id[16];
    for (int i = 0; i < TOOL_REPLAY_MAX; i++) {
        snprintf(id, sizeof(id), "id%07d", i);
        ToolCall c = { id, (char *)"f", (char *)"{}" };
        tool_replay_put("", "x", "", &c, 1);
    }
    int n = 0;
    char *out = tool_replay_apply(history("abcdefghi", "{\"city\":\"Paris\"}", "null"), "", &n);
    TEST_ASSERT(!out, "the oldest turn is dropped past TOOL_REPLAY_MAX");
    free(out);
    tool_replay_clear();
}

int main(void) {
    printf("=== tool-call replay ===\n");
    RUN_TEST(test_replay);
    RUN_TEST(test_reasoning_not_kept);
    RUN_TEST(test_bounded);
    TEST_SUMMARY();
}
