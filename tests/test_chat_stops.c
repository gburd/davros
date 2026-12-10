/*
 * tests/test_chat_stops.c — chat-mode end of turn (2026-10-22): a generated
 * CONTROL token the active chat template never writes ends the turn
 * (Falcon3-1.58bit ends turns with ">>UNUSED_1<<" though its metadata says
 * "<|endoftext|>"); template-used control tokens and USER_DEFINED tokens stay
 * generatable; raw prompts keep only the declared EOG set.
 *
 * Synthetic tokenizer: tokenizer_chat_stops_new/tokenizer_is_eog only read
 * vocab_size, the special list, BOS/EOS ids and eos_list.
 */
#include "test_harness.h"
#include "tokenizer/tokenizer.h"
#include "transformer/gen_session.h"
#include <stdlib.h>
#include <string.h>

enum { T_HELLO, T_EOT, T_UNUSED1, T_USER, T_PYTAG, T_THINK, T_BOS, T_CONSTRAIN, T_N };

static Tokenizer make(void) {
    static char *vocab[T_N] = { "hello", "<|endoftext|>", ">>UNUSED_1<<", "<|user|>",
                                "<|python_tag|>", "<think>", "<s>", "<|constrain|>" };
    static char *spec[] = { "<|endoftext|>", ">>UNUSED_1<<", "<|user|>", "<|python_tag|>",
                            "<think>", "<s>", "<|constrain|>" };
    static int ids[] = { T_EOT, T_UNUSED1, T_USER, T_PYTAG, T_THINK, T_BOS, T_CONSTRAIN };
    static unsigned char ctrl[] = { 1, 1, 1, 1, 0 /* USER_DEFINED */, 1, 1 };
    Tokenizer t;
    memset(&t, 0, sizeof(t));
    t.vocab = vocab;
    t.vocab_size = T_N;
    t.special_tokens = spec;
    t.special_token_ids = ids;
    t.special_is_control = ctrl;
    t.n_special = 7;
    t.eos_token_id = T_EOT;
    t.bos_token_id = T_BOS;
    t.eos_list[0] = T_EOT;
    t.n_eos = 1;
    return t;
}

static void test_raw_mode_declared_only(void) {
    Tokenizer t = make();
    unsigned char *raw = tokenizer_chat_stops_new(&t, NULL);
    TEST_ASSERT(raw == NULL, "raw prompt: no chat stops");
    TEST_ASSERT(tokenizer_is_eog(&t, T_EOT, raw), "declared EOS stops");
    TEST_ASSERT(!tokenizer_is_eog(&t, T_UNUSED1, raw), "raw prompt: an undeclared control token does not stop");
    TEST_ASSERT(!tokenizer_is_eog(&t, T_HELLO, raw), "text never stops");
}

static void test_chat_mode_turn_ends(void) {
    Tokenizer t = make();
    const char *tmpl = "{% for m in messages %}<|user|>\n{{ m.content }}{% endfor %}"
                       "{% if tools %}<|python_tag|>{% endif %}";
    unsigned char *st = tokenizer_chat_stops_new(&t, tmpl);
    TEST_ASSERT(st != NULL, "chat stops built for a template");
    TEST_ASSERT(tokenizer_is_eog(&t, T_UNUSED1, st), "control token the template never writes ends the turn");
    TEST_ASSERT(tokenizer_is_eog(&t, T_BOS, st), "generating BOS (a new sequence) ends the turn");
    TEST_ASSERT(!tokenizer_is_eog(&t, T_PYTAG, st), "control token the template writes stays generatable");
    TEST_ASSERT(!tokenizer_is_eog(&t, T_USER, st), "template turn marker is not added (EOG set decides)");
    TEST_ASSERT(!tokenizer_is_eog(&t, T_THINK, st), "USER_DEFINED token (<think>) never ends the turn");
    TEST_ASSERT(!tokenizer_is_eog(&t, T_CONSTRAIN, st),
                "harmony's <|constrain|> (tool-call arguments) is generatable though unwritten");
    TEST_ASSERT(!tokenizer_is_eog(&t, T_HELLO, st), "text never stops");
    TEST_ASSERT(tokenizer_is_eog(&t, T_EOT, st), "declared EOS still stops");
    /* The set belongs to the caller: another generation (raw prompt, or a
     * different template) is unaffected and the shared tokenizer unchanged. */
    TEST_ASSERT(!tokenizer_is_eog(&t, T_UNUSED1, NULL), "a concurrent raw generation is unaffected");
    const char *other = "<|user|>>>UNUSED_1<<";
    unsigned char *st2 = tokenizer_chat_stops_new(&t, other);
    TEST_ASSERT(st2 && !tokenizer_is_eog(&t, T_UNUSED1, st2) && tokenizer_is_eog(&t, T_UNUSED1, st),
                "two templates, two independent stop sets");
    TEST_ASSERT(!tokenizer_is_eog(&t, -1, st) && !tokenizer_is_eog(&t, T_N + 5, st), "out-of-range ids are safe");
    free(st);
    free(st2);
}

/* A chat template that fails to render (here on a missing attribute, as
 * aya-23's legacy tool_use template does on OpenAI tools) ends the session
 * before any token, with the template's own message in the stats; the
 * server answers with it instead of "does not fit in the context". */
static void test_template_error_reported(void) {
    Tokenizer t = make();
    t.chat_template = (char *)"{% for k, v in messages[0].nope.items() %}{{ k }}{% endfor %}";
    Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.vocab_size = T_N;
    cfg.seq_len = 64;
    GenerationParams gp;
    gen_params_default(&gp);
    GenerationStats stats;
    memset(&stats, 0, sizeof(stats));
    gp.stats = &stats;
    gp.max_tokens = 4;
    GenSession g;
    int rc = gen_session_prepare(&g, &cfg, NULL, NULL, &t, NULL, "hi", &gp, NULL, NULL);
    gen_session_end(&g);
    TEST_ASSERT(rc == -1 && stats.prompt_tokens == 0, "a template that fails ends the session");
    TEST_ASSERT(strstr(stats.template_error, "has no method 'items'") != NULL,
                "the template's own message is in the stats");
    if (!strstr(stats.template_error, "items")) printf("    got '%s'\n", stats.template_error);
}

int main(void) {
    printf("=== chat-mode end of turn from CONTROL tokens ===\n");
    RUN_TEST(test_raw_mode_declared_only);
    RUN_TEST(test_chat_mode_turn_ends);
    RUN_TEST(test_template_error_reported);
    TEST_SUMMARY();
}
