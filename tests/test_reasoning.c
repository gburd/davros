/**
 * test_reasoning.c — Unit tests for Phase 9: Hidden Reasoning Engine
 *
 * Tests:
 *  1. ThoughtFilter state machine
 *  2. Prompt injector
 *  3. Edge cases and partial tag matches
 */

#include "reasoning/prompt_inject.h"
#include "reasoning/thought_filter.h"
#include "api/reasoning_split.h"
#include "core/gguf_reader.h"
#include "memory/mapped_file.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_gguf.h"
#include "test_harness.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ================================================================
 * TEST: ThoughtFilter State Machine (Phase 9.1)
 * ================================================================ */

static void test_filter_init(void) {
  ThoughtFilter f;
  thought_filter_init(&f);
  TEST_ASSERT(f.state == FILTER_PASSTHROUGH, "initial state is passthrough");
  TEST_ASSERT_EQ(f.tag_pos, 0, "tag_pos is 0");
  TEST_ASSERT_EQ(f.think_token_count, 0, "think count is 0");
}

static void test_filter_passthrough(void) {
  ThoughtFilter f;
  thought_filter_init(&f);
  char out[256];

  bool show = thought_filter_process(&f,"hello world", out, sizeof(out));
  TEST_ASSERT(show, "passthrough returns true");
  TEST_ASSERT(strcmp(out, "hello world") == 0, "passthrough text preserved");
}

static void test_filter_full_think_block(void) {
  ThoughtFilter f;
  thought_filter_init(&f);
  char out[256];

  /* Opening tag */
  bool show = thought_filter_process(&f,"<think>", out, sizeof(out));
  TEST_ASSERT(!show, "opening tag not shown");
  TEST_ASSERT(f.state == FILTER_THINKING, "state is THINKING");

  /* Hidden thinking content */
  show = thought_filter_process(&f,"let me reason", out, sizeof(out));
  TEST_ASSERT(!show, "thinking content hidden");

  show = thought_filter_process(&f,"step 1 is...", out, sizeof(out));
  TEST_ASSERT(!show, "more thinking hidden");

  /* Closing tag */
  show = thought_filter_process(&f,"</think>", out, sizeof(out));
  TEST_ASSERT(!show, "closing tag not shown");
  TEST_ASSERT(f.state == FILTER_OUTPUT, "state is OUTPUT after close tag");

  /* Now output should pass through */
  show = thought_filter_process(&f,"The answer is 42.", out, sizeof(out));
  TEST_ASSERT(show, "post-think text shown");
  TEST_ASSERT(strcmp(out, "The answer is 42.") == 0, "output text correct");
}

static void test_filter_think_count(void) {
  ThoughtFilter f;
  thought_filter_init(&f);
  char out[256];

  thought_filter_process(&f,"<think>", out, sizeof(out));
  thought_filter_process(&f,"a", out, sizeof(out));
  thought_filter_process(&f,"b", out, sizeof(out));
  thought_filter_process(&f,"c", out, sizeof(out));
  thought_filter_process(&f,"</think>", out, sizeof(out));

  int count = thought_filter_think_count(&f);
  TEST_ASSERT(count > 0, "think count > 0 after thinking");
}

static void test_filter_no_tags_passthrough(void) {
  ThoughtFilter f;
  thought_filter_init(&f);
  char out[256];

  /* Text without any tags should all pass through */
  bool show = thought_filter_process(&f,"no tags here", out, sizeof(out));
  TEST_ASSERT(show, "no tags = passthrough");
  TEST_ASSERT(strcmp(out, "no tags here") == 0, "text preserved");

  show = thought_filter_process(&f," more text", out, sizeof(out));
  TEST_ASSERT(show, "continued passthrough");
}

static void test_filter_combined_token(void) {
  /* Full think block in a single token */
  ThoughtFilter f;
  thought_filter_init(&f);
  char out[256];

  bool show = thought_filter_process(&f,"<think>hidden</think>visible", out, sizeof(out));
  TEST_ASSERT(show, "combined token has visible output");
  TEST_ASSERT(strcmp(out, "visible") == 0, "only post-think text shown");
}

static void test_filter_multiple_think_blocks(void) {
  ThoughtFilter f;
  thought_filter_init(&f);
  char out[256];

  /* First think block */
  thought_filter_process(&f,"<think>hidden1</think>", out, sizeof(out));

  /* After first block, state is OUTPUT — everything passes through,
   * including another <think> tag (only first block is filtered) */
  bool show = thought_filter_process(&f,"answer1 ", out, sizeof(out));
  TEST_ASSERT(show, "text after first think passes through");
}

static void test_filter_empty_token(void) {
  ThoughtFilter f;
  thought_filter_init(&f);
  char out[256];

  bool show = thought_filter_process(&f,"", out, sizeof(out));
  TEST_ASSERT(!show, "empty token returns false");
}

/* ================================================================
 * TEST: Prompt Injector (Phase 9.2)
 * ================================================================ */

static void test_inject_basic(void) {
  char result[512];
  inject_reasoning_prompt(result, "What is 2+2?", 512);

  /* Should contain original prompt */
  TEST_ASSERT(strstr(result, "What is 2+2?") != NULL,
              "original prompt preserved");

  /* Should contain reasoning instruction */
  TEST_ASSERT(strstr(result, "<think>") != NULL,
              "reasoning instruction appended");
  TEST_ASSERT(strstr(result, "</think>") != NULL, "close tag in instruction");
  TEST_ASSERT(strstr(result, "step-by-step") != NULL,
              "step-by-step in instruction");
}

static void test_inject_empty_prompt(void) {
  char result[512];
  inject_reasoning_prompt(result, "", 512);

  /* Should still have the reasoning suffix */
  TEST_ASSERT(strlen(result) > 0, "non-empty output for empty prompt");
  TEST_ASSERT(strstr(result, "Think") != NULL, "reasoning instruction present");
}

static void test_inject_small_buffer(void) {
  char result[20];
  inject_reasoning_prompt(result, "Hello world", 20);

  /* Should be truncated but null-terminated */
  TEST_ASSERT(strlen(result) < 20, "result fits buffer");
  TEST_ASSERT(result[19] == '\0' || strlen(result) <= 19, "null terminated");
}

static void test_inject_exact_fit(void) {
  char result[256];
  const char *prompt = "test";
  inject_reasoning_prompt(result, prompt, 256);

  /* Result should start with the prompt */
  TEST_ASSERT(strncmp(result, prompt, strlen(prompt)) == 0,
              "starts with prompt");
}

static void test_inject_preserves_original(void) {
  const char *original = "Tell me a joke";
  char copy[256];
  strcpy(copy, original);

  char result[512];
  inject_reasoning_prompt(result, copy, 512);

  /* Original must not be modified */
  TEST_ASSERT(strcmp(copy, original) == 0, "original prompt unmodified");
}

static void test_inject_zero_buffer(void) {
  char result[4] = "abc";
  inject_reasoning_prompt(result, "test", 0);

  /* Buffer with max_len=0 should not crash, and result should be unchanged */
  TEST_ASSERT(result[0] == 'a', "zero buffer doesn't crash");
}

/* ================================================================ */

/* ================================================================
 * TEST: reasoning_content split (api/reasoning_split.h)
 * ================================================================ */

/* Feeds `reply` cut into pieces of `step` bytes (0: whole) and collects
 * both sides; checks them against the expected texts. */
static void check_split_tags(const char *tmpl, const char *reply, int open, size_t step,
                             const char *want_r, const char *want_c) {
  ReasonSplit rs;
  const char *ot = "<think>", *ct = "</think>";
  (void)reason_split_template_tags(tmpl, &ot, &ct);
  reason_split_init_tags(&rs, open, ot, ct);
  char r[512] = "", c[512] = "";
  size_t n = strlen(reply), at = 0;
  while (at < n) {
    size_t k = step && step < n - at ? step : n - at;
    reason_split_feed(&rs, reply + at, k);
    at += k;
    char *x = reason_split_take_reasoning(&rs);
    if (x) { strncat(r, x, sizeof(r) - strlen(r) - 1); free(x); }
    x = reason_split_take_content(&rs);
    if (x) { strncat(c, x, sizeof(c) - strlen(c) - 1); free(x); }
  }
  reason_split_finish(&rs);
  char *x = reason_split_take_reasoning(&rs);
  if (x) { strncat(r, x, sizeof(r) - strlen(r) - 1); free(x); }
  x = reason_split_take_content(&rs);
  if (x) { strncat(c, x, sizeof(c) - strlen(c) - 1); free(x); }
  int ok = strcmp(r, want_r) == 0 && strcmp(c, want_c) == 0 && !rs.oom;
  if (!ok) printf("    step %zu reply '%s': reasoning '%s' content '%s'\n", step, reply, r, c);
  TEST_ASSERT(ok, reply);
  reason_split_free(&rs);
}

static void check_split(const char *reply, int open, size_t step, const char *want_r,
                        const char *want_c) {
  check_split_tags(NULL, reply, open, step, want_r, want_c);
}

/* Gemma 4 thinks between <|channel>thought and <channel|>; with thinking
 * off its template writes an empty block itself. */
static void test_reason_split_gemma4(void) {
  static const char *const tmpl =
      "{{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}";
  static const struct { const char *reply; const char *r, *c; } cases[] = {
    { "<|channel>thought\nThe user wants Paris.\n<channel|>It is sunny.", "The user wants Paris.",
      "It is sunny." },
    { "It is sunny.", "", "It is sunny." },
    { "<|channel>thought\ncut off", "cut off", "" },
    { "<think>x</think>y", "", "<think>x</think>y" },
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
    for (size_t step = 0; step <= 3; step++)
      check_split_tags(tmpl, cases[i].reply, 0, step, cases[i].r, cases[i].c);
  const char *ot = NULL, *ct = NULL;
  TEST_ASSERT(!reason_split_template_tags("{{ '<think>' }}", &ot, &ct) && !ot,
              "a <think> template keeps the default tags");
  /* Command-R7B: the template opens the block itself only with thinking
   * off (an empty one), so the reply starts with it. */
  static const char *const r7b = "{%- if not enable_thinking -%}<|START_THINKING|><|END_THINKING|>";
  for (size_t step = 0; step <= 3; step++)
    check_split_tags(r7b, "<|START_THINKING|>I will check.<|END_THINKING|><|START_ACTION|>[]",
                     0, step, "I will check.", "<|START_ACTION|>[]");
}

static void test_reason_split(void) {
  static const struct { const char *reply; int open; const char *r, *c; } cases[] = {
    { "<think>\nPlan: add.\n</think>\n\n2 + 2 = 4.", 0, "Plan: add.", "2 + 2 = 4." },
    { "\n<think>a < b </thin and </think>x", 0, "a < b </thin and", "x" },
    { "No thinking here <think>x</think>", 0, "", "No thinking here <think>x</think>" },
    { "<think>\n\n</think>\n\nHi.", 0, "", "Hi." },                /* enable_thinking false */
    { "Okay, so 2+2.\n</think>\n\nFour.", 1, "Okay, so 2+2.", "Four." },   /* R1: the prompt opened it */
    { "<think>cut off mid-thought  ", 0, "cut off mid-thought", "" },
    { "<thin", 0, "", "<thin" },
    { "", 0, "", "" },
    { "<think>a\n\nb</think>c  d ", 0, "a\n\nb", "c  d " },
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
    for (size_t step = 0; step <= 3; step++)
      check_split(cases[i].reply, cases[i].open, step, cases[i].r, cases[i].c);
  TEST_ASSERT(reasoning_format_parse("deepseek") == REASONING_FORMAT_DEEPSEEK &&
              reasoning_format_parse("none") == REASONING_FORMAT_NONE &&
              reasoning_format_parse("auto") < 0, "reasoning_format names");
}

static void test_think_prompt_open(void) {
  TEST_ASSERT(think_prompt_open("<|Assistant|><think>\n"), "R1 prompt ends in an open block");
  TEST_ASSERT(!think_prompt_open("<|im_start|>assistant\n"), "Qwen3 prompt does not");
  TEST_ASSERT(!think_prompt_open("<|im_start|>assistant\n<think>\n\n</think>\n\n"), "closed block");
  TEST_ASSERT(!think_prompt_open("say <think> then more text"), "text after the tag");
  TEST_ASSERT_EQ(think_prompt_open("<|Assistant|><think>\n"), THINK_OPEN_THINK, "R1: <think>");
  TEST_ASSERT_EQ(think_prompt_open("<tool_response|><|channel>thought\n"), THINK_OPEN_CHANNEL,
                 "Gemma 4 after a tool result, thinking on: an open channel block");
  TEST_ASSERT(!think_prompt_open("<|channel>thought\nhm<channel|>\n<|turn>model\n"),
              "a closed channel block");
}

/* The reasoning budget forces the ids tokenizer_encode gives "</think>"
 * (gen_session.c reasoning_budget_prepare): they must hold no BOS (the
 * session adds BOS itself, at the prompt's start only) and decode back to
 * the tag, on the vocabularies of the models that think. The model's
 * vocabulary: DAVROS_TEST_MODEL (e.g. Qwen3-0.6B, Llama-3.2-1B); skipped
 * without one. */
static void test_budget_close_tag_ids(void) {
  const char *path = getenv("DAVROS_TEST_MODEL");
  if (!path || !*path) { printf("  (DAVROS_TEST_MODEL unset: model vocabulary skipped)\n"); return; }
  MappedFile mf;
  if (mapped_file_open(&mf, path) != TN_OK) { printf("  (cannot open %s: skipped)\n", path); return; }
  GGUFHeader hdr;
  Tokenizer t;
  memset(&t, 0, sizeof(t));
  if (gguf_read_header(&hdr, mf.data, mf.size) != TN_OK || tokenizer_load_from_gguf(&t, &hdr) != TN_OK) {
    printf("  (no tokenizer in %s: skipped)\n", path);
    mapped_file_close(&mf);
    return;
  }
  int ids[16];
  int n = tokenizer_encode(&t, "</think>", 8, ids, 16);
  char back[64] = "";
  int bos = 0;
  for (int i = 0; i < n; i++) {
    bos |= t.bos_token_id >= 0 && ids[i] == t.bos_token_id;
    strncat(back, tokenizer_decode(&t, i ? ids[i - 1] : -1, ids[i]), sizeof(back) - strlen(back) - 1);
  }
  printf("  %s: \"</think>\" -> %d id(s), bos %d\n", path, n, t.bos_token_id);
  TEST_ASSERT(n > 0 && !bos, "the forced </think> ids hold no BOS");
  TEST_ASSERT(strcmp(back, "</think>") == 0, "and decode back to </think>");
  tokenizer_free(&t);
  gguf_header_free(&hdr);
  mapped_file_close(&mf);
}

int main(void) {
  RUN_TEST(test_filter_init);
  RUN_TEST(test_filter_passthrough);
  RUN_TEST(test_filter_full_think_block);
  RUN_TEST(test_filter_think_count);
  RUN_TEST(test_filter_no_tags_passthrough);
  RUN_TEST(test_filter_combined_token);
  RUN_TEST(test_filter_multiple_think_blocks);
  RUN_TEST(test_filter_empty_token);

  RUN_TEST(test_inject_basic);
  RUN_TEST(test_inject_empty_prompt);
  RUN_TEST(test_inject_small_buffer);
  RUN_TEST(test_inject_exact_fit);
  RUN_TEST(test_inject_preserves_original);
  RUN_TEST(test_inject_zero_buffer);
  RUN_TEST(test_reason_split);
  RUN_TEST(test_reason_split_gemma4);
  RUN_TEST(test_think_prompt_open);
  RUN_TEST(test_budget_close_tag_ids);

  TEST_SUMMARY();
}
