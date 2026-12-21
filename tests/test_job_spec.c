/*
 * tests/test_job_spec.c: engine/job_spec, a job's request half as bytes
 * (docs/design/engine-process.md section 1, 2026-12-19).
 *
 *   - every field the request fills in survives a write and a read: each
 *     scalar, each string (the prompt, messages, tools, template, system
 *     prompt, stop strings, the lazy grammar's trigger words, tree search's
 *     step delimiter), each array (logit bias, stop token ids, a token-id
 *     prompt), the grammar (rebuilt from its text), the LoRA, steering and
 *     model names, the disk-store and pooled-output flags and the payload;
 *   - what crosses depends on the field: a test changes one field of a job
 *     at a time and expects the spec's bytes to change, so a field the
 *     writer leaves out fails the test that names it;
 *   - no pointer of the writer's crosses: the reader's job points only into
 *     its own copy, and the engine-owned fields come back zero;
 *   - malformed specs are refused with a reason: truncated at every length,
 *     a bad magic, sizes from another build, a string with no NUL, a count
 *     that does not match its array, bytes past the end, a grammar that
 *     does not compile;
 *   - with a model (DAVROS_TEST_MODEL or models/smollm2-q8_0.gguf, skipped
 *     when absent): generate_ex gives the same text for a round-tripped
 *     job's prompt and parameters as for the original, greedy and seeded.
 */
#include "test_harness.h"
#include "engine/job_spec.h"
#include "cli/model_load.h"
#include "math/simd_dispatch.h"
#include "runtime/xtc_rt.h"
#include "sampling/gbnf.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer_gguf.h"
#include "transformer/generate.h"
#include "transformer/steering.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const ROLES[3] = { "system", "user", "assistant" };
static const char *const CONTENTS[3] = { "Be brief.", "Name a colour.", "Blue" };
static const int BIAS_IDS[2] = { 11, 42 };
static const float BIAS_VALS[2] = { -1.5f, 2.25f };
static const int STOP_IDS[3] = { 2, 7, 9 };
static const int PROMPT_IDS[4] = { 1, 100, 200, 300 };
static const char *const GBNF = "root ::= \"yes\" | \"no\"";

typedef struct {
    EngineJob job;
    JobSpecRefs refs;
    SteerVec steer;
    char payload[24];
    /* fixture_moved(): the copies every string and array points at. */
    void *moved[48];
    int   n_moved;
} Fixture;

/* A job with every request-side field set to something other than its
 * default, so a field the round trip loses shows. */
static void fixture(Fixture *f) {
    memset(f, 0, sizeof(*f));
    EngineJob *j = &f->job;
    GenerationParams *gp = &j->gp;
    gen_params_default(gp);
    j->kind = ENGINE_JOB_BATCHED;
    snprintf(j->public_id, sizeof(j->public_id), "chatcmpl-test-1");
    j->prompt = "Blue";
    j->use_cache = 1;
    j->prompt_tokens = 33;
    j->priority = -2;
    j->best_of = 3;
    j->link_deadline_ns = 123456789;
    mcts_options_defaults(&j->mcts);
    j->mcts.simulations = 5;
    j->mcts.step_delim = "\n\n";
    gp->max_tokens = 17;
    gp->sampler.temperature = 0.7f;
    gp->sampler.top_k = 12;
    gp->seed = 1234;
    gp->json_mode = true;
    gp->grammar = (const struct GbnfGrammar *)(uintptr_t)1;   /* refs carry the text */
    gp->grammar_think = true;
    gp->grammar_trigger.word = "<tool_call>";
    gp->grammar_trigger.skip_open = "<think>";
    gp->grammar_trigger.skip_close = "</think>";
    gp->grammar_trigger.lead = "<|python_start|>";
    gp->grammar_trigger.alt = "<function=";
    gp->grammar_trigger.arm_at = '>';
    gp->ignore_eos = true;
    gp->watermark.enabled = true;
    gp->watermark.key = 77;
    gp->roles = ROLES;
    gp->contents = CONTENTS;
    gp->n_messages = 3;
    gp->messages_json = "[{\"role\":\"user\",\"content\":\"Name a colour.\"}]";
    gp->tools_json = "[{\"type\":\"function\"}]";
    gp->template_kwargs = "{\"enable_thinking\":false}";
    gp->template_now = 1700000000;
    gp->reasoning_budget = 64;
    gp->system_prompt = "You are terse.";
    gp->chat_template = "{{ messages }}";
    gp->assistant_prefix = "Step 1:";
    gp->stop[0] = "END";
    gp->stop[1] = "\n\n";
    gp->n_stop = 2;
    gp->bias_ids = BIAS_IDS;
    gp->bias_vals = BIAS_VALS;
    gp->n_bias = 2;
    gp->stop_token_ids = STOP_IDS;
    gp->n_stop_token_ids = 3;
    gp->min_tokens = 4;
    gp->cache_salt = 99;
    gp->session_id = "sess-7";
    gp->kv_dev = 5;
    snprintf(f->steer.name, sizeof(f->steer.name), "happy");
    gp->steer.v = &f->steer;
    gp->steer.scale = 0.5f;
    gp->steer.mode = STEER_PROJECT;
    gp->steer.l0 = 2;
    gp->steer.l1 = 9;
    gp->lora = (const struct LoRAWeights *)(uintptr_t)1;      /* refs carry the name */
    gp->kv_store = (struct KvStore *)(uintptr_t)1;
    gp->compute_logprobs = true;
    gp->piece_tag = 3;
    gp->token_logprobs = true;
    gp->top_logprobs = 5;
    gp->echo = true;
    gp->prompt_ids = PROMPT_IDS;
    gp->n_prompt_ids = 4;
    gp->pool_out = (float *)(uintptr_t)8;
    gp->pool_mode = 2;
    gp->spec_tokens = 3;
    f->refs.grammar_text = GBNF;
    f->refs.lora_name = "french";
    f->refs.model_id = "smol";
    snprintf(f->payload, sizeof(f->payload), "payload-bytes");
    f->refs.payload = f->payload;
    f->refs.payload_len = sizeof(f->payload);
}

/* Moves one string or array of f to a heap copy of its own. */
static const void *move(Fixture *f, const void *p, size_t n) {
    if (!p || f->n_moved >= (int)(sizeof(f->moved) / sizeof(f->moved[0]))) return p;
    void *c = malloc(n);
    memcpy(c, p, n);
    f->moved[f->n_moved++] = c;
    return c;
}
#define MOVE_STR(f, s) ((s) = (const char *)move((f), (s), strlen(s) + 1))

/* The fixture with every string and array the job points at moved to other
 * addresses: its spec must be byte for byte the fixture's, which no spec
 * holding a pointer can be. */
static void fixture_moved(Fixture *f) {
    fixture(f);
    EngineJob *j = &f->job;
    GenerationParams *gp = &j->gp;
    MOVE_STR(f, j->prompt);
    MOVE_STR(f, j->mcts.step_delim);
    MOVE_STR(f, gp->grammar_trigger.word);
    MOVE_STR(f, gp->grammar_trigger.skip_open);
    MOVE_STR(f, gp->grammar_trigger.skip_close);
    MOVE_STR(f, gp->grammar_trigger.lead);
    MOVE_STR(f, gp->grammar_trigger.alt);
    MOVE_STR(f, gp->messages_json);
    MOVE_STR(f, gp->tools_json);
    MOVE_STR(f, gp->template_kwargs);
    MOVE_STR(f, gp->system_prompt);
    MOVE_STR(f, gp->chat_template);
    MOVE_STR(f, gp->assistant_prefix);
    MOVE_STR(f, gp->session_id);
    for (int i = 0; i < gp->n_stop; i++) MOVE_STR(f, gp->stop[i]);
    const char **msg = (const char **)malloc(6 * sizeof(char *));
    f->moved[f->n_moved++] = msg;
    for (int i = 0; i < 3; i++) {
        msg[i] = ROLES[i];
        msg[3 + i] = CONTENTS[i];
        MOVE_STR(f, msg[i]);
        MOVE_STR(f, msg[3 + i]);
    }
    gp->roles = msg;
    gp->contents = msg + 3;
    gp->bias_ids = (const int *)move(f, gp->bias_ids, sizeof(BIAS_IDS));
    gp->bias_vals = (const float *)move(f, gp->bias_vals, sizeof(BIAS_VALS));
    gp->stop_token_ids = (const int *)move(f, gp->stop_token_ids, sizeof(STOP_IDS));
    gp->prompt_ids = (const int *)move(f, gp->prompt_ids, sizeof(PROMPT_IDS));
    MOVE_STR(f, f->refs.grammar_text);
    MOVE_STR(f, f->refs.lora_name);
    MOVE_STR(f, f->refs.model_id);
    gp->grammar = (const struct GbnfGrammar *)(uintptr_t)2;
    gp->lora = (const struct LoRAWeights *)(uintptr_t)2;
    gp->kv_store = (struct KvStore *)(uintptr_t)2;
    gp->pool_out = (float *)(uintptr_t)16;
    static SteerVec other;
    other = f->steer;
    gp->steer.v = &other;
}

static void fixture_free(Fixture *f) {
    for (int i = 0; i < f->n_moved; i++) free(f->moved[i]);
    f->n_moved = 0;
}

static int str_eq(const char *a, const char *b) {
    return (a == NULL && b == NULL) || (a && b && strcmp(a, b) == 0);
}

/* 1 when p lies inside the reader's copy. */
static int in_arena(const JobSpecRead *rd, size_t len, const void *p) {
    return p && (const unsigned char *)p >= rd->arena &&
           (const unsigned char *)p < rd->arena + len;
}

static void test_round_trip(void) {
    Fixture f;
    fixture(&f);
    unsigned char *buf = NULL;
    size_t len = 0;
    TEST_ASSERT(job_spec_write(&f.job, &f.refs, &buf, &len) == 0, "write");
    EngineJob j;
    JobSpecRead rd;
    memset(&rd, 0, sizeof(rd));
    char err[200] = "";
    int rc = job_spec_read(buf, len, &j, &rd, err, sizeof(err));
    TEST_ASSERT(rc == 0, err);
    if (rc != 0) { free(buf); return; }
    const GenerationParams *a = &f.job.gp, *b = &j.gp;
    TEST_ASSERT(j.kind == ENGINE_JOB_BATCHED && j.use_cache == 1 && j.prompt_tokens == 33 &&
                j.priority == -2 && j.best_of == 3 && j.link_deadline_ns == 123456789,
                "job scalars");
    TEST_ASSERT(strcmp(j.public_id, "chatcmpl-test-1") == 0, "public id");
    TEST_ASSERT(str_eq(j.prompt, "Blue") && in_arena(&rd, len, j.prompt), "prompt");
    TEST_ASSERT(j.mcts.simulations == 5 && j.mcts.expand == f.job.mcts.expand &&
                str_eq(j.mcts.step_delim, "\n\n"), "tree search");
    TEST_ASSERT(b->max_tokens == 17 && b->sampler.temperature == 0.7f &&
                b->sampler.top_k == 12 && b->seed == 1234 && b->json_mode &&
                b->grammar_think && b->ignore_eos, "sampling scalars");
    TEST_ASSERT(b->watermark.enabled && b->watermark.key == 77, "watermark");
    TEST_ASSERT(str_eq(b->grammar_trigger.word, "<tool_call>") &&
                str_eq(b->grammar_trigger.skip_open, "<think>") &&
                str_eq(b->grammar_trigger.skip_close, "</think>") &&
                str_eq(b->grammar_trigger.lead, "<|python_start|>") &&
                str_eq(b->grammar_trigger.alt, "<function=") &&
                b->grammar_trigger.arm_at == '>' &&
                in_arena(&rd, len, b->grammar_trigger.word), "lazy grammar trigger");
    TEST_ASSERT(b->grammar != NULL && b->grammar == rd.grammar &&
                b->grammar->n_rules > 0, "grammar rebuilt from its text");
    int msgs = b->n_messages == 3;
    for (int i = 0; msgs && i < 3; i++)
        msgs = str_eq(b->roles[i], ROLES[i]) && str_eq(b->contents[i], CONTENTS[i]) &&
               in_arena(&rd, len, b->contents[i]);
    TEST_ASSERT(msgs, "messages");
    TEST_ASSERT(str_eq(b->messages_json, a->messages_json) &&
                str_eq(b->tools_json, a->tools_json) &&
                str_eq(b->template_kwargs, a->template_kwargs) && b->template_now == 1700000000 &&
                b->reasoning_budget == 64, "structured template input");
    TEST_ASSERT(str_eq(b->system_prompt, a->system_prompt) &&
                str_eq(b->chat_template, a->chat_template) &&
                str_eq(b->assistant_prefix, a->assistant_prefix), "template strings");
    TEST_ASSERT(b->n_stop == 2 && str_eq(b->stop[0], "END") && str_eq(b->stop[1], "\n\n") &&
                b->stop[2] == NULL, "stop strings");
    TEST_ASSERT(b->n_bias == 2 && b->bias_ids[1] == 42 && b->bias_vals[1] == 2.25f &&
                in_arena(&rd, len, b->bias_ids), "logit bias");
    TEST_ASSERT(b->n_stop_token_ids == 3 && b->stop_token_ids[2] == 9, "stop token ids");
    TEST_ASSERT(b->n_prompt_ids == 4 && b->prompt_ids[3] == 300, "token-id prompt");
    TEST_ASSERT(b->min_tokens == 4 && b->cache_salt == 99 && str_eq(b->session_id, "sess-7") &&
                b->kv_dev == 5, "cache keys");
    TEST_ASSERT(b->steer.v == NULL && b->steer.scale == 0.5f && b->steer.mode == STEER_PROJECT &&
                b->steer.l0 == 2 && b->steer.l1 == 9 && str_eq(rd.steer_name, "happy"),
                "steering: the vector by name, the rest as it was");
    TEST_ASSERT(b->lora == NULL && str_eq(rd.lora_name, "french"), "LoRA by name");
    TEST_ASSERT(str_eq(rd.model_id, "smol"), "served model by id");
    TEST_ASSERT(b->kv_store == NULL && b->pool_out == NULL &&
                rd.want == (JOB_SPEC_WANT_KV_STORE | JOB_SPEC_WANT_POOL_OUT) &&
                b->pool_mode == 2, "disk store and pooled output by flag");
    TEST_ASSERT(b->compute_logprobs && b->piece_tag == 3 && b->token_logprobs &&
                b->top_logprobs == 5 && b->echo && b->spec_tokens == 3, "output scalars");
    TEST_ASSERT(rd.payload_len == sizeof(f.payload) &&
                memcmp(rd.payload, f.payload, sizeof(f.payload)) == 0, "payload");
    TEST_ASSERT(b->stats == NULL && b->abort == NULL && b->progress == NULL &&
                b->prefix_cache == NULL && b->prompt_store == NULL && j.requester.gen == 0 &&
                j.free_fn == NULL && j.eng == NULL, "engine-owned fields zero");
    const char *const strs[] = { b->grammar_trigger.skip_open, b->grammar_trigger.skip_close,
                                 b->grammar_trigger.lead, b->grammar_trigger.alt,
                                 b->messages_json, b->tools_json, b->template_kwargs,
                                 b->system_prompt, b->chat_template, b->assistant_prefix,
                                 b->session_id, b->stop[0], b->stop[1], b->roles[0],
                                 j.mcts.step_delim, rd.lora_name, rd.steer_name, rd.model_id };
    int all_in = in_arena(&rd, len, b->stop_token_ids) && in_arena(&rd, len, b->prompt_ids) &&
                 in_arena(&rd, len, b->bias_vals) && in_arena(&rd, len, rd.payload);
    for (size_t i = 0; i < sizeof(strs) / sizeof(strs[0]); i++)
        all_in &= in_arena(&rd, len, strs[i]);
    TEST_ASSERT(all_in, "every string and array points into the reader's copy");
    job_spec_release(&rd);
    TEST_ASSERT(rd.arena == NULL && rd.grammar == NULL, "release");
    free(buf);
}

/* A spec of a job with nothing optional set reads back with nothing set. */
static void test_minimal(void) {
    EngineJob job;
    memset(&job, 0, sizeof(job));
    gen_params_default(&job.gp);
    job.prompt = "Hi";
    JobSpecRefs refs;
    memset(&refs, 0, sizeof(refs));
    unsigned char *buf = NULL;
    size_t len = 0;
    TEST_ASSERT(job_spec_write(&job, &refs, &buf, &len) == 0, "write a minimal job");
    EngineJob j;
    JobSpecRead rd;
    memset(&rd, 0, sizeof(rd));
    TEST_ASSERT(job_spec_read(buf, len, &j, &rd, NULL, 0) == 0, "read it");
    TEST_ASSERT(str_eq(j.prompt, "Hi") && j.gp.grammar == NULL && j.gp.roles == NULL &&
                j.gp.messages_json == NULL && j.gp.bias_ids == NULL && rd.lora_name == NULL &&
                rd.steer_name == NULL && rd.model_id == NULL && rd.payload == NULL &&
                rd.want == 0 && j.gp.seed == -1 && j.gp.reasoning_budget == -1,
                "nothing optional comes back set");
    job_spec_release(&rd);
    free(buf);
    /* The refs must agree with the job. */
    job.gp.grammar = (const struct GbnfGrammar *)(uintptr_t)1;
    TEST_ASSERT(job_spec_write(&job, &refs, &buf, &len) == -1, "a grammar without its text");
    job.gp.grammar = NULL;
    job.gp.lora = (const struct LoRAWeights *)(uintptr_t)1;
    TEST_ASSERT(job_spec_write(&job, &refs, &buf, &len) == -1, "an adapter without its name");
}

/* Each change to the job must change the spec: a field the writer leaves
 * out (or writes from the wrong place) fails here, by name. */
typedef void (*Mutate)(Fixture *f);
static void m_prompt(Fixture *f) { f->job.prompt = "Red"; }
static void m_kind(Fixture *f) { f->job.kind = ENGINE_JOB_EXCLUSIVE; }
static void m_id(Fixture *f) { f->job.public_id[9] = 'X'; }
static void m_cache(Fixture *f) { f->job.use_cache = 0; }
static void m_ptok(Fixture *f) { f->job.prompt_tokens = 34; }
static void m_prio(Fixture *f) { f->job.priority = 1; }
static void m_best(Fixture *f) { f->job.best_of = 2; }
static void m_dl(Fixture *f) { f->job.link_deadline_ns = 5; }
static void m_mcts(Fixture *f) { f->job.mcts.max_depth = 99; }
static void m_delim(Fixture *f) { f->job.mcts.step_delim = "\n"; }
static void m_temp(Fixture *f) { f->job.gp.sampler.min_p = 0.25f; }
static void m_trig(Fixture *f) { f->job.gp.grammar_trigger.alt = "<call="; }
static void m_role(Fixture *f) { static const char *r[3] = { "system", "user", "tool" };
                                 f->job.gp.roles = r; }
static void m_content(Fixture *f) { static const char *c[3] = { "Be brief.", "x", "Blue" };
                                    f->job.gp.contents = c; }
static void m_msgs(Fixture *f) { f->job.gp.messages_json = "[]"; }
static void m_tools(Fixture *f) { f->job.gp.tools_json = "[]"; }
static void m_kwargs(Fixture *f) { f->job.gp.template_kwargs = "{}"; }
static void m_sys(Fixture *f) { f->job.gp.system_prompt = "Be kind."; }
static void m_tmpl(Fixture *f) { f->job.gp.chat_template = "{{ x }}"; }
static void m_pre(Fixture *f) { f->job.gp.assistant_prefix = "Step 2:"; }
static void m_stop(Fixture *f) { f->job.gp.stop[1] = "STOP"; }
static void m_bias(Fixture *f) {
    static const float v[2] = { -1.5f, 3.0f };
    f->job.gp.bias_vals = v;
}
static void m_stopid(Fixture *f) {
    static const int s[3] = { 2, 7, 10 };
    f->job.gp.stop_token_ids = s;
}
static void m_pids(Fixture *f) {
    static const int p[4] = { 1, 100, 200, 301 };
    f->job.gp.prompt_ids = p;
}
static void m_sess(Fixture *f) { f->job.gp.session_id = "sess-8"; }
static void m_steer(Fixture *f) { snprintf(f->steer.name, sizeof(f->steer.name), "sad"); }
static void m_grammar(Fixture *f) { f->refs.grammar_text = "root ::= \"maybe\""; }
static void m_lora(Fixture *f) { f->refs.lora_name = "german"; }
static void m_model(Fixture *f) { f->refs.model_id = "big"; }
static void m_payload(Fixture *f) { f->payload[0] = 'Q'; }
static void m_kvs(Fixture *f) { f->job.gp.kv_store = NULL; }
static void m_pool(Fixture *f) { f->job.gp.pool_out = NULL; }

static void test_each_field_crosses(void) {
    static const struct { const char *name; Mutate fn; } muts[] = {
        { "prompt", m_prompt }, { "kind", m_kind }, { "public_id", m_id },
        { "use_cache", m_cache }, { "prompt_tokens", m_ptok }, { "priority", m_prio },
        { "best_of", m_best }, { "link_deadline_ns", m_dl }, { "mcts", m_mcts },
        { "mcts.step_delim", m_delim },
        { "sampler", m_temp }, { "grammar_trigger", m_trig }, { "roles", m_role },
        { "contents", m_content }, { "messages_json", m_msgs }, { "tools_json", m_tools },
        { "template_kwargs", m_kwargs }, { "system_prompt", m_sys },
        { "chat_template", m_tmpl }, { "assistant_prefix", m_pre }, { "stop", m_stop },
        { "bias_vals", m_bias }, { "stop_token_ids", m_stopid }, { "prompt_ids", m_pids },
        { "session_id", m_sess }, { "steer name", m_steer }, { "grammar text", m_grammar },
        { "lora name", m_lora }, { "model id", m_model }, { "payload", m_payload },
        { "kv_store flag", m_kvs }, { "pool_out flag", m_pool },
    };
    Fixture f;
    fixture(&f);
    unsigned char *base = NULL;
    size_t base_len = 0;
    TEST_ASSERT(job_spec_write(&f.job, &f.refs, &base, &base_len) == 0, "write the fixture");
    for (size_t i = 0; i < sizeof(muts) / sizeof(muts[0]); i++) {
        fixture(&f);
        muts[i].fn(&f);
        unsigned char *buf = NULL;
        size_t len = 0;
        int ok = job_spec_write(&f.job, &f.refs, &buf, &len) == 0 &&
                 (len != base_len || memcmp(buf, base, len) != 0);
        char msg[96];
        snprintf(msg, sizeof(msg), "a change to %s changes the spec", muts[i].name);
        TEST_ASSERT(ok, msg);
        free(buf);
    }
    /* The writer's pointers do not cross: the same job built from copies
     * of every string and array at other addresses gives the same bytes. */
    fixture_moved(&f);
    unsigned char *buf = NULL;
    size_t len = 0;
    TEST_ASSERT(job_spec_write(&f.job, &f.refs, &buf, &len) == 0 && len == base_len &&
                memcmp(buf, base, len) == 0, "no address in the spec");
    fixture_free(&f);
    free(buf);
    free(base);
}

static int read_fails(const void *buf, size_t len, const char *want) {
    EngineJob j;
    JobSpecRead rd;
    memset(&rd, 0, sizeof(rd));
    char err[200] = "";
    int rc = job_spec_read(buf, len, &j, &rd, err, sizeof(err));
    int ok = rc == -1 && rd.arena == NULL && strstr(err, want) != NULL;
    if (!ok) printf("    read: rc %d, err \"%s\", want \"%s\"\n", rc, err, want);
    job_spec_release(&rd);
    return ok;
}

static void test_malformed(void) {
    Fixture f;
    fixture(&f);
    unsigned char *buf = NULL;
    size_t len = 0;
    if (job_spec_write(&f.job, &f.refs, &buf, &len) != 0) { TEST_ASSERT(0, "write"); return; }
    int cut_ok = 1;
    for (size_t n = 0; n < len && cut_ok; n++) {
        EngineJob j;
        JobSpecRead rd;
        memset(&rd, 0, sizeof(rd));
        cut_ok = job_spec_read(buf, n, &j, &rd, NULL, 0) == -1 && rd.arena == NULL;
    }
    TEST_ASSERT(cut_ok, "every truncation is refused");
    unsigned char *c = (unsigned char *)malloc(len + 8);
    memcpy(c, buf, len);
    c[0] ^= 1;
    TEST_ASSERT(read_fails(c, len, "not a job spec"), "a bad magic");
    memcpy(c, buf, len);
    c[8] ^= 4;   /* gp_size */
    TEST_ASSERT(read_fails(c, len, "another build"), "sizes from another build");
    memcpy(c, buf, len);
    memset(c + len, 0, 8);
    TEST_ASSERT(read_fails(c, len + 8, "past its last field"), "bytes past the end");
    free(c);
    free(buf);
    /* A string whose NUL is gone, a grammar that does not compile. */
    fixture(&f);
    f.job.prompt = "ABCDEFG";   /* 8 bytes with its NUL: no padding after it */
    if (job_spec_write(&f.job, &f.refs, &buf, &len) != 0) { TEST_ASSERT(0, "write"); return; }
    unsigned char *at = NULL;
    for (size_t i = 0; i + 8 <= len && !at; i++)
        if (memcmp(buf + i, "ABCDEFG", 8) == 0) at = buf + i;
    if (at) at[7] = 'H';
    TEST_ASSERT(at && read_fails(buf, len, "not terminated"), "a string with no NUL");
    free(buf);
    fixture(&f);
    f.refs.grammar_text = "root ::= (";
    if (job_spec_write(&f.job, &f.refs, &buf, &len) != 0) { TEST_ASSERT(0, "write"); return; }
    TEST_ASSERT(read_fails(buf, len, "does not compile"), "a grammar that does not compile");
    free(buf);
    /* A count that does not match its array. */
    fixture(&f);
    if (job_spec_write(&f.job, &f.refs, &buf, &len) != 0) { TEST_ASSERT(0, "write"); return; }
    GenerationParams g;
    size_t goff = 8 * ((sizeof(uint32_t) * 4 + sizeof(int32_t) * 5 + 4 + 48 + 8 + 7) / 8);
    memcpy(&g, buf + goff, sizeof(g));
    g.n_bias = 3;
    memcpy(buf + goff, &g, sizeof(g));
    TEST_ASSERT(read_fails(buf, len, "elements"), "a count that does not match its array");
    free(buf);
}

/* With a model: the round-tripped job generates the same text. */
static int collect(const char *piece, void *ud) {
    char *out = (char *)ud;
    size_t n = strlen(out), m = strlen(piece);
    if (n + m < 2048) memcpy(out + n, piece, m + 1);
    return 0;
}

static void test_generation(void) {
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path || !*path) path = "models/smollm2-q8_0.gguf";
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        printf("  (no model at %s; set DAVROS_TEST_MODEL) generation skipped\n", path);
        return;
    }
    fclose(fp);
    tn_simd_init();
    ThreadPool *tp = threadpool_create(4);
    LoadedModel m;
    Tokenizer tok;
    memset(&m, 0, sizeof(m));
    memset(&tok, 0, sizeof(tok));
    if (load_gguf_model(&m, path, true, 0, tp, false) != TN_OK ||
        tokenizer_load_from_gguf(&tok, &m.gguf_hdr) != TN_OK) {
        TEST_ASSERT(0, "load the model");
        threadpool_destroy(tp);
        return;
    }
    static const float temps[2] = { 0.0f, 0.8f };
    for (int t = 0; t < 2; t++) {
        EngineJob job;
        memset(&job, 0, sizeof(job));
        gen_params_default(&job.gp);
        job.prompt = "Name a colour.";
        job.gp.roles = ROLES;
        job.gp.contents = CONTENTS;
        job.gp.n_messages = 2;
        job.gp.max_tokens = 12;
        job.gp.sampler.temperature = temps[t];
        job.gp.seed = 77;
        job.gp.stop[0] = "\n\n";
        job.gp.n_stop = 1;
        JobSpecRefs refs;
        memset(&refs, 0, sizeof(refs));
        unsigned char *buf = NULL;
        size_t len = 0;
        EngineJob j;
        JobSpecRead rd;
        memset(&rd, 0, sizeof(rd));
        int ok = job_spec_write(&job, &refs, &buf, &len) == 0 &&
                 job_spec_read(buf, len, &j, &rd, NULL, 0) == 0;
        static char a[2048], b[2048];
        a[0] = b[0] = '\0';
        m.state->current_pos = 0;
        generate_ex(&m.config, &m.weights, m.state, &m.moe_config, &tok, tp, job.prompt,
                    &job.gp, collect, a);
        if (ok) {
            m.state->current_pos = 0;
            generate_ex(&m.config, &m.weights, m.state, &m.moe_config, &tok, tp, j.prompt,
                        &j.gp, collect, b);
        }
        TEST_ASSERT(ok && a[0] && strcmp(a, b) == 0,
                    t ? "seeded sampling: the same text" : "greedy: the same text");
        job_spec_release(&rd);
        free(buf);
    }
    tokenizer_free(&tok);
    loaded_model_free(&m);
    threadpool_destroy(tp);
}

int main(void) {
    printf("=== job_spec ===\n");
    davros_rt_init();
    RUN_TEST(test_round_trip);
    RUN_TEST(test_minimal);
    RUN_TEST(test_each_field_crosses);
    RUN_TEST(test_malformed);
    RUN_TEST(test_generation);
    davros_rt_shutdown();
    TEST_SUMMARY();
}
