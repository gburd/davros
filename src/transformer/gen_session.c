/*
 * transformer/gen_session.c — see transformer/gen_session.h.
 *
 * 2026-10-22: the body of generate_ex() split into begin / input / consume /
 * end so the API server can interleave several generations (Phase 23 stage
 * 2b) on the same code path the single-sequence loop uses. Logic is
 * unchanged from generate_ex; comments carried over.
 */
#include "transformer/gen_session.h"
#include "transformer/encoder.h"
#include "core/log.h"
#include "transformer/moe_ffn.h"
#include "sampling/sampling.h"
#include "sampling/rng.h"
#include "sampling/constrained_sample.h"
#include "sampling/sampler_chain.h"
#include "sampling/logprob.h"
#include "sampling/gbnf.h"
#include "distributed/dist_plan.h"
#include "cli/timer.h"
#include "core/step_timing.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/vocab_trie.h"
#include "reasoning/thought_filter.h"
#include "memory/safe_alloc.h"
#include "core/debug.h"
#include "kv_cache/kvstore.h"
#include "kv_cache/kv_quant_ops.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Max messages rendered through the chat template in one call (system
 * prompt + history). Bounded so the role/content pointer arrays live on the
 * stack; 64 matches the API's CHAT_MAX_MESSAGES. */
#define GEN_MAX_TEMPLATE_MESSAGES 65

/* 2026-10-22: since untrusted text is neutralised instead of rejected, the
 * tokenizer only fails when the prompt does not fit in the context. */
static void report_encode_failure(const char *what, int seq_len) {
    DLOG_ERROR("[error] the {} does not fit in the model's context of {} tokens. "
               "Nothing was generated; shorten it or raise --ctx-size.", what, seq_len);
}

static char *neutralize_cb(const char *text, void *ud) {
    return tokenizer_neutralize_control((const Tokenizer *)ud, text);
}

/* The conversation as OpenAI messages JSON (tool calls and results) with
 * the request's tools, through the template's structured input; every
 * string in them is neutralised like message text. On failure the
 * template's message goes to err. */
static char *render_structured(GenSession *g, const char *tmpl, const char *bos, const char *eos,
                               char *err, size_t err_size) {
    ChatTemplateInput in;
    memset(&in, 0, sizeof(in));
    in.messages_json = g->gp->messages_json;
    in.tools_json = g->gp->tools_json;
    in.extra_json = g->gp->template_kwargs;
    in.bos_token = bos;
    in.eos_token = eos;
    in.add_generation_prompt = 1;
    in.now = g->gp->template_now;
    in.sanitize = neutralize_cb;
    in.sanitize_ud = g->tok;
    char *out = in.messages_json ? chat_template_render(tmpl, &in, err, err_size) : NULL;
    if (!in.messages_json) snprintf(err, err_size, "no messages");
    return out;
}

/* Renders and tokenizes the prompt into g->prompt_tokens / g->n_prompt.
 * Returns 0, or -1 when there is nothing to generate. */
static int reasoning_budget_prepare(GenSession *g);
static int prompt_think_open(const GenSession *g);

static int build_prompt(GenSession *g, const char *prompt) {
    const Config *cfg = g->cfg;
    const GenerationParams *gp = g->gp;
    Tokenizer *tok = g->tok;
    int n_prompt = 0;

    /* A request's own template (API "chat_template") wins over the model's. */
    const char *chat_tmpl = (gp->chat_template && gp->chat_template[0]) ? gp->chat_template
                                                                       : tok->chat_template;
    /* Chat mode ends a turn at any CONTROL token the template never writes
     * (Falcon3's ">>UNUSED_1<<"); raw prompts keep the declared EOG set. The
     * set belongs to this session, so concurrent sessions never share it. */
    g->chat_stops = tokenizer_chat_stops_new(tok, (chat_tmpl && !gp->raw_prompt) ? chat_tmpl : NULL);
    /* With tools offered, the families' call markers are answer text: Llama
     * 3.2's template never writes <|python_tag|>, yet its model opens a
     * call with it (2026-11-16), and Phi-4-mini's never writes its
     * <|tool_call|> ... <|/tool_call|> (CONTROL tokens in its GGUF). */
    static const char *const tool_markers[] = { "<|python_tag|>", "[TOOL_CALLS]", "<tool_call>",
                                                "<|tool_call|>", "<|/tool_call|>" };
    for (size_t k = 0; gp->tools_json && g->chat_stops && k < sizeof(tool_markers) / sizeof(tool_markers[0]); k++) {
        int id = tokenizer_find_id(tok, tool_markers[k]);
        if (id >= 0 && id < tok->vocab_size) g->chat_stops[id] = 0;
    }
    g->json_fsm.chat_stops = g->chat_stops;
    if (chat_tmpl && !gp->raw_prompt) {
        /* ── GGUF path: apply the model's own Jinja2 chat template ─────────
         * The template itself renders BOS ({{ bos_token }}) so we must NOT
         * prepend it manually — that would produce a double-BOS. */
        const char *bos_str = (tok->bos_token_id >= 0 && tok->bos_token_id < tok->vocab_size)
                              ? tok->vocab[tok->bos_token_id] : "";
        const char *eos_str = (tok->eos_token_id >= 0 && tok->eos_token_id < tok->vocab_size)
                              ? tok->vocab[tok->eos_token_id] : "";

        /* Conversation to render: the caller's history when supplied,
         * else the single prompt as one user turn; an optional system
         * prompt goes first unless the history already opens with one. */
        const char *roles[GEN_MAX_TEMPLATE_MESSAGES];
        const char *contents[GEN_MAX_TEMPLATE_MESSAGES];
        int n_msg = 0;
        int history_has_system = gp->n_messages > 0 && gp->roles && gp->roles[0] &&
                                 strcmp(gp->roles[0], "system") == 0;
        if (gp->system_prompt && gp->system_prompt[0] && !history_has_system) {
            roles[n_msg] = "system";
            contents[n_msg++] = gp->system_prompt;
        }
        if (gp->n_messages > 0 && gp->roles && gp->contents) {
            for (int i = 0; i < gp->n_messages && n_msg < GEN_MAX_TEMPLATE_MESSAGES; i++) {
                roles[n_msg] = gp->roles[i] ? gp->roles[i] : "user";
                contents[n_msg++] = gp->contents[i] ? gp->contents[i] : "";
            }
        } else {
            roles[n_msg] = "user";
            contents[n_msg++] = prompt;
        }

        /* Message text is content, never chat markup: a "<|im_end|>" typed by
         * a user (or pasted from a document) must not close their turn
         * (2026-10-22, prompt-injection defence; see tokenizer.h). */
        char *safe[GEN_MAX_TEMPLATE_MESSAGES];
        int n_safe = 0;
        for (; n_safe < n_msg; n_safe++) {
            safe[n_safe] = tokenizer_neutralize_control(tok, contents[n_safe]);
            if (!safe[n_safe]) break;
            contents[n_safe] = safe[n_safe];
        }
        int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
        char terr[sizeof(((GenerationStats *)0)->template_error)] = "";
        char *formatted = n_safe < n_msg ? NULL
                        : gp->messages_json || gp->tools_json || gp->template_kwargs
                        ? render_structured(g, chat_tmpl, bos_str, eos_str, terr, sizeof(terr))
                        : chat_template_apply_err(chat_tmpl,
                                                  roles, contents, n_msg,
                                                  bos_str, eos_str,
                                                  /*add_generation_prompt=*/1,
                                                  gp->template_now, terr, sizeof(terr));
        for (int i = 0; i < n_safe; i++) free(safe[i]);
        if (t_step) {
            tn_step_timing_add(TN_STEP_2_BOS_INJECTION,
                               tn_step_timing_now_ns() - t_step);
        }
        if (!formatted) {
            /* A template that fails is the template's fault, not the
             * prompt's length: say so, in the template's own words. */
            if (terr[0]) {
                DLOG_ERROR("[chat-template] {}", terr);
                if (gp->stats)
                    snprintf(gp->stats->template_error, sizeof(gp->stats->template_error), "%s",
                             terr);
            }
            return -1;
        }

        if (g_tn_verbose)
            DLOG_DEBUG("[DBG] formatted prompt: {}", formatted);

        if (gp->assistant_prefix && gp->assistant_prefix[0]) {
            size_t fl = strlen(formatted), al = strlen(gp->assistant_prefix);
            char *joined = (char *)realloc(formatted, fl + al + 1);
            if (!joined) { free(formatted); return -1; }
            memcpy(joined + fl, gp->assistant_prefix, al + 1);
            formatted = joined;
        }

        t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
        n_prompt = tokenizer_encode(tok, formatted, strlen(formatted),
                                    g->prompt_tokens, cfg->seq_len);
        if (t_step) {
            tn_step_timing_add(TN_STEP_1_TOKENIZATION,
                               tn_step_timing_now_ns() - t_step);
        }
        free(formatted);

        if (n_prompt < 0) {
            report_encode_failure("chat-formatted prompt", cfg->seq_len);
            return -1;
        }
    } else {
        /* ── Legacy path / --raw-prompt: raw prompt + manual BOS ─────────── */
        /* 2026-10-19: honour tokenizer.ggml.add_bos_token — Qwen/SmolLM GGUFs
         * say false, and llama.cpp feeds them no BOS. */
        int bos = !tok->add_bos_token          ? -1
                : (cfg->bos_token_id > 0)      ? cfg->bos_token_id
                : (tok->bos_token_id >= 0)     ? tok->bos_token_id
                : -1;
        if (bos >= 0) {
            int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
            g->prompt_tokens[n_prompt++] = bos;
            if (t_step) {
                tn_step_timing_add(TN_STEP_2_BOS_INJECTION,
                                   tn_step_timing_now_ns() - t_step);
            }
        }

        int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
        int n_encoded = tokenizer_encode(tok, prompt, strlen(prompt),
                                         &g->prompt_tokens[n_prompt], cfg->seq_len - n_prompt);
        if (t_step) {
            tn_step_timing_add(TN_STEP_1_TOKENIZATION,
                               tn_step_timing_now_ns() - t_step);
        }
        if (n_encoded < 0) {
            report_encode_failure("prompt", cfg->seq_len);
            return -1;
        }
        n_prompt += n_encoded;
        if (gp->assistant_prefix && gp->assistant_prefix[0]) {
            int n_more = tokenizer_encode(tok, gp->assistant_prefix, strlen(gp->assistant_prefix),
                                          &g->prompt_tokens[n_prompt], cfg->seq_len - n_prompt);
            if (n_more < 0) {
                report_encode_failure("assistant prefix", cfg->seq_len);
                return -1;
            }
            n_prompt += n_more;
        }
    }
    g->n_prompt = n_prompt;
    return 0;
}

int gen_session_begin(GenSession *g, const Config *cfg, const TransformerWeights *w,
                      RunState *s, const MoEConfig *mc, Tokenizer *tok, ThreadPool *tp,
                      const char *prompt, const GenerationParams *gp,
                      TokenCallback callback, void *userdata) {
    if (gen_session_prepare(g, cfg, w, mc, tok, tp, prompt, gp, callback, userdata) != 0) return -1;
    return gen_session_start(g, s, g->gp->prefix_cache, g->gp->prompt_store);
}

static void greedy_mask_new(GenSession *g);

int gen_session_prepare(GenSession *g, const Config *cfg, const TransformerWeights *w,
                        const MoEConfig *mc, Tokenizer *tok, ThreadPool *tp,
                        const char *prompt, const GenerationParams *gp,
                        TokenCallback callback, void *userdata) {
    memset(g, 0, sizeof(*g));
    g->kv_held = -1;   /* no read asked the store yet */
    if (!prompt) prompt = "";
    if (!gp) { gen_params_default(&g->gp_default); gp = &g->gp_default; }
    g->cfg = cfg; g->w = w; g->mc = mc; g->tok = tok; g->tp = tp;
    g->gp = gp; g->callback = callback; g->userdata = userdata;
    g->prompt_text = prompt;
    g->max_tokens = gp->max_tokens;
    g->json_mode = gp->json_mode;
    g->ss = &gp->sampler;
    g->wm = gp->watermark.enabled ? &gp->watermark : NULL;
    g->finish = GEN_FINISH_LENGTH;
    g->done = 1;   /* until begin succeeds */
    tn_step_timing_reset();
    if (gp->stats) {
        gp->stats->prompt_tokens = 0;
        gp->stats->completion_tokens = 0;
        gp->stats->cached_tokens = 0;
        gp->stats->sum_logprob = 0.0;
        gp->stats->finish_reason = GEN_FINISH_ERROR; /* until generation runs */
        gp->stats->tokens_per_sec = 0.0;
        gp->stats->hit_eos = false;
        gp->stats->grammar_error[0] = '\0';
        gp->stats->template_error[0] = '\0';
    }

    stop_matcher_init(&g->stop, gp->stop, gp->n_stop);

    /* Phase 20: grammar-constrained decoding state (only touched when
     * json_mode is set). Fresh per call -- constrains this one generation. */
    if (g->json_mode) fsm_init(&g->json_fsm);
    if (gp->grammar && gp->grammar_trigger.word) {
        /* Lazy (row 3-108): no state until the reply writes the word. The
         * trie exists before the first token: building it decodes every
         * token, which would overwrite the piece the watcher is given
         * (tokenizer_decode's buffer). The server built it already. */
        g->json_mode = 0;
        g->lazy_on = 1;
        (void)tokenizer_vocab_trie(tok);
    } else if (gp->grammar) {
        char gerr[sizeof(((GenerationStats *)0)->grammar_error)];
        g->json_mode = 0;
        g->gbnf = gbnf_state_new(gp->grammar, gerr, sizeof(gerr));
        if (!g->gbnf) {
            DLOG_ERROR("[grammar] {}", gerr);
            if (gp->stats) snprintf(gp->stats->grammar_error, sizeof(gp->stats->grammar_error), "%s", gerr);
            return -1;
        }
        (void)gbnf_state_prefetch(g->gbnf, tokenizer_vocab_trie(tok));   /* ready by the first sample */
    }

    /* Reset expert hit tracking for MoE models */
    if (mc && mc->is_moe)
        moe_expert_tracking_reset(cfg->n_layers, mc->num_experts);

    /* Token buffer (required): checked sizing, traps on absurd size rather
     * than letting a required buffer come back NULL. */
    size_t tok_bytes;
    if (tn_size_mul_overflow((size_t)cfg->seq_len + 1, sizeof(int), &tok_bytes)) return -1;
    g->prompt_tokens = (int *)tn_safe_malloc(tok_bytes, "generate prompt tokens");

    if (gp->prompt_ids) {
        /* Token ids as given (vLLM feeds them unchanged, BOS included or not). */
        if (gp->n_prompt_ids < 1 || gp->n_prompt_ids > cfg->seq_len) {
            report_encode_failure("prompt", cfg->seq_len);
            return -1;
        }
        memcpy(g->prompt_tokens, gp->prompt_ids, (size_t)gp->n_prompt_ids * sizeof(int));
        g->n_prompt = gp->n_prompt_ids;
        g->chat_stops = tokenizer_chat_stops_new(tok, NULL);
        g->json_fsm.chat_stops = g->chat_stops;
    } else if (build_prompt(g, prompt) != 0) {
        return -1;
    }
    int n_prompt = g->n_prompt;
    const int open = prompt_think_open(g);
    g->think = open ? 1 : 0;
    /* The prompt opened the reply's reasoning block (Qwen3.5's and Qwen4's
     * templates do unless thinking is off): a constraint of the request's
     * own (json_schema, json_object, a regex or choice) is for the answer,
     * so it waits for the block's end, as llama.cpp's response_format
     * parser follows its reasoning parser. A tool call's grammar has the
     * block in it (grammar_think) and is not held. */
    if (open && !gp->grammar_think && (g->gbnf || g->json_mode)) {
        g->held_gbnf = g->gbnf;
        g->held_json = g->json_mode;
        g->held_close = open == THINK_OPEN_THINK ? "</think>" : "<channel|>";
        g->gbnf = NULL;
        g->json_mode = 0;
    }
    /* The prompt opened the reply's <think> block (Qwen3.5's and Qwen4's
     * templates do): a grammar that starts with the block (tool_grammar's)
     * is moved past the tag the prompt wrote, as llama.cpp feeds the
     * generation prompt to a tool-call grammar (common/sampling.cpp:298). */
    if (g->gbnf && gp->grammar_think && open == THINK_OPEN_THINK) {
        (void)gbnf_state_accept(g->gbnf, "<think>", 7);
        (void)gbnf_state_prefetch(g->gbnf, tokenizer_vocab_trie(tok));
    }
    if (g->lazy_on) gbnf_lazy_init(&g->lazy, &gp->grammar_trigger, open != 0);
    /* shortcut: --reasoning-budget writes "</think>", so a Gemma 4 channel
     * block gets no budget; give the session the template's tags when one
     * is wanted there. */
    if (gp->reasoning_budget >= 0 && open != THINK_OPEN_CHANNEL &&
        reasoning_budget_prepare(g) != 0)
        return -1;

    /* Debug: print prompt token IDs when verbose */
    if (g_tn_verbose) {
        char ids[32 * 12] = "";
        size_t at = 0;
        for (int i = 0; i < n_prompt && i < 32 && at < sizeof(ids); i++)
            at += (size_t)snprintf(ids + at, sizeof(ids) - at, " %d", g->prompt_tokens[i]);
        DLOG_DEBUG("[DBG] n_prompt={}  tokens:{}", n_prompt, ids);
    }

    /* RNG: explicit seed (--seed / API "seed") for reproducible sampling,
     * else a fresh one per session (the server always passes one). */
    rng_seed(&g->rng_state, gp->seed >= 0 ? (unsigned long long)gp->seed : rng_fresh_seed());

    /* Phase 30: raw-logit copy for log-probabilities of sampled tokens (best-of
     * scores, and the API's "logprobs", which need a tagged callback). */
    int want_lp = (gp->compute_logprobs && gp->stats) || (gp->token_logprobs && gp->piece_tag);
    /* Echo is for prompts that are text as given; a chat-rendered prompt
     * has no client-visible text to echo. */
    if (gp->echo && !gp->raw_prompt && !gp->prompt_ids) g->echoed = 1;
    g->raw_logits = want_lp ? (float *)malloc((size_t)cfg->vocab_size * sizeof(float)) : NULL;
    /* Generated-token history for repetition/presence/frequency penalties. */
    if (sampler_penalties_active(g->ss) && g->max_tokens > 0)
        g->gen_history = (int *)malloc((size_t)g->max_tokens * sizeof(int));
    greedy_mask_new(g);
    return 0;
}

/* The ids sample_logits' EOS masks set to -inf, in its order and with its
 * range checks, for gen_session_greedy_mask: the EOG ids (ignore_eos, and
 * below min_tokens), then stop_token_ids (below min_tokens only). A
 * duplicate id is harmless: it gets -inf twice. Built once, since none of
 * them changes while the session runs; without it (out of memory) the
 * session samples on the host (gen_session_greedy_ok). */
static void greedy_mask_new(GenSession *g) {
    const Config *cfg = g->cfg;
    const GenerationParams *gp = g->gp;
    const Tokenizer *tok = g->tok;
    if (!gp->ignore_eos && gp->min_tokens <= 0) return;
    int n = 0, cap = 1 + tok->n_eos + gp->n_stop_token_ids;
    if (g->chat_stops)
        for (int vi = 0; vi < cfg->vocab_size && vi < tok->vocab_size; vi++)
            cap += g->chat_stops[vi];
    g->mask_ids = (int *)malloc((size_t)cap * sizeof(int));
    if (!g->mask_ids) return;
    if (cfg->eos_token_id >= 0 && cfg->eos_token_id < cfg->vocab_size)
        g->mask_ids[n++] = cfg->eos_token_id;
    for (int ei = 0; ei < tok->n_eos; ei++)
        if (tok->eos_list[ei] >= 0 && tok->eos_list[ei] < cfg->vocab_size)
            g->mask_ids[n++] = tok->eos_list[ei];
    if (g->chat_stops)
        for (int vi = 0; vi < cfg->vocab_size && vi < tok->vocab_size; vi++)
            if (g->chat_stops[vi]) g->mask_ids[n++] = vi;
    g->mask_eog = n;
    for (int si = 0; si < gp->n_stop_token_ids; si++)
        if (gp->stop_token_ids[si] >= 0 && gp->stop_token_ids[si] < cfg->vocab_size)
            g->mask_ids[n++] = gp->stop_token_ids[si];
    g->mask_min = n;
}

int gen_session_greedy_mask(const GenSession *g, const int **ids) {
    *ids = g->mask_ids;
    if (!g->mask_ids) return 0;
    if (g->tokens_generated < g->gp->min_tokens) return g->mask_min;
    return g->gp->ignore_eos ? g->mask_eog : 0;
}

/* 1 when the disk store applies to a session on states like s with pcache:
 * the generic F32 KV in an F32 store (what its checkpoints hold), all
 * layers local; or a device session (kv_dev), whose parts move it. */
static int kv_disk_fits(const GenSession *g, const RunState *s, const PrefixCache *pcache) {
    return g->gp->kv_store && pcache && pcache->tokens && s &&
           (g->kv_dev || (s->key_cache && s->kv_type == KV_TYPE_F32 &&
                          g->gp->kv_store->model.kv_type == KV_DISK_F32)) &&
           prompt_store_supported(g->mc) && !moe_is_recurrent(g->mc) && !dist_plan_active();
}

/* ... and to this session on s itself, a fresh conversation. */
static int kv_disk_applies(const GenSession *g, const RunState *s, const PrefixCache *pcache) {
    return kv_disk_fits(g, s, pcache) && s->current_pos == 0;
}

/* The most positions a load into s and pcache may give: the last prompt
 * token is always computed (its logits seed the first sample), and
 * positions must fit the state and its prefix record. */
static int kv_load_max(const GenSession *g, const RunState *s, const PrefixCache *pcache, int max) {
    if (max > g->n_prompt - 1) max = g->n_prompt - 1;
    if (max > s->max_seq_len) max = s->max_seq_len;
    if (max > pcache->capacity) max = pcache->capacity;
    return max;
}

int gen_session_kv_wants(const GenSession *g, const RunState *s, const PrefixCache *pcache) {
    if (g->started || g->n_prompt < 2 || !kv_disk_fits(g, s, pcache)) return 0;
    return kv_load_max(g, s, pcache, s->max_seq_len);
}

int gen_session_kv_place(GenSession *g, RunState *s, PrefixCache *pcache, const float *kv, int m,
                         int have, int max, int held) {
    if (g->started) return have;
    g->kv_held = held;
    if (g->n_prompt < 2 || !kv || !kv_disk_applies(g, s, pcache)) return have;
    max = kv_load_max(g, s, pcache, max);
    if (m > max) m = max;
    if (m <= have) return have;
    if (!g->kv_dev) kvstore_place(g->gp->kv_store, s, kv, have, m);
    prefix_cache_reset(pcache);
    for (int p = 0; p < m; p++) prefix_cache_set(pcache, p, g->prompt_tokens[p]);
    g->kv_loaded = m;
    return m;
}

/* gen_session_start's load for a contiguous state: the read waits here. */
static int kv_load(GenSession *g, RunState *s, PrefixCache *pcache, int have, int max) {
    if (g->started || g->n_prompt < 2 || !kv_disk_applies(g, s, pcache)) return have;
    max = kv_load_max(g, s, pcache, max);
    KvFetch f = { gen_session_kv_key(g), g->prompt_tokens, g->n_prompt, have, max,
                  NULL, have, -1, NULL, NULL };
    kvstore_fetch(g->gp->kv_store, &f);
    const int m = gen_session_kv_place(g, s, pcache, f.kv, f.m, have, max, f.held);
    free(f.kv);
    return m;
}

int gen_session_start(GenSession *g, RunState *s, PrefixCache *pcache, PromptStore *pstore) {
    if (!g->prompt_tokens || g->started) return -1;
    const Config *cfg = g->cfg;
    const MoEConfig *mc = g->mc;
    const GenerationParams *gp = g->gp;
    int n_prompt = g->n_prompt;
    g->s = s;
    s->steer = g->gp->steer;   /* this session's rows; gen_session_end takes it off */

    /* pos_offset: skip over any vision tokens already pre-filled in the KV cache */
    g->pos_offset = s->current_pos;

    /* Initialize Sliding Window (pins the entire prompt) */
    sw_init(&s->sw, s->max_seq_len, n_prompt + g->pos_offset);

    /* Commit the KV rows this call can write, up front (no-op once resident). */
    run_state_kv_reserve(s, cfg, g->pos_offset + n_prompt + (g->max_tokens > 0 ? g->max_tokens : 0));

    /* Phase 21.5: skip prompt positions whose K/V are already cached from a
     * previous call with the same leading tokens. The last prompt token is
     * always recomputed — its logits seed the first sample. Not valid after
     * a vision prefill (pos_offset > 0) or for recurrent linear-attention
     * layers, whose state cannot be rewound to a partial prefix. */
    g->pcache = pcache;
    /* Snapshots copy F32 KV rows; with --kv-type i8 only the live prefix cache applies.
     * 2026-10-18: also off under --remote-layers — a snapshot restores only the local
     * layers' KV, while each worker still holds the KV of the last prompt it saw. */
    g->pstore = (g->pcache && prompt_store_supported(mc) && s->key_cache && !dist_plan_active())
                ? pstore : NULL;
    g->kvs = kv_disk_applies(g, s, pcache) ? gp->kv_store : NULL;
    int start_step = 0;
    g->cache_eligible = g->pcache && g->pos_offset == 0 && !moe_is_recurrent(mc);
    if (g->pcache) {
        /* KV recorded under another adapter, salt or steering is not ours. */
        const KvKey key = gen_session_kv_key(g);
        if (!kv_key_equal(g->pcache->key, key)) {
            prefix_cache_reset(g->pcache);
            g->pcache->key = key;
        }
        if (g->cache_eligible && n_prompt > 1) {
            int lcp = prefix_cache_match(g->pcache, g->prompt_tokens, n_prompt);
            /* Phase 26: a stored snapshot may share more than the live KV. */
            if (g->pstore)
                lcp = prompt_store_restore(g->pstore, cfg, s, g->pcache, g->prompt_tokens, n_prompt, lcp);
            /* ROADMAP 3.15: and a disk checkpoint more than either. A paged
             * state's caller loads before start, into blocks it holds. */
            if (g->kvs && !s->kv_table && !g->kv_dev)
                lcp = kv_load(g, s, g->pcache, lcp, s->max_seq_len);
            const int keep = n_prompt - (g->min_tail > 1 ? g->min_tail : 1);
            start_step = lcp < keep ? lcp : keep > 0 ? keep : 0;
            prefix_cache_truncate(g->pcache, start_step);
        } else {
            prefix_cache_reset(g->pcache);
        }
    }
    if (gp->stats) gp->stats->cached_tokens = start_step;

    /* prev_token at the start of step k is the token being forwarded at k
     * (for k >= 1) — see the end-of-step update in gen_session_consume. */
    g->step = g->kv_pos = start_step;
    g->prev_token = start_step > 0 ? g->prompt_tokens[start_step] : -1;
    g->next = (start_step < n_prompt - 1) ? g->prompt_tokens[start_step + 1] : 0;

    /* max_tokens generation-eligible steps: the first generated token comes
     * "free" from the last prompt-processing step (step == n_prompt - 1), so
     * only max_tokens - 1 MORE steps are needed after that -- total_steps =
     * n_prompt + max_tokens - 1 (2026-09-24 off-by-one, see mistakes.md). */
    g->total_steps = n_prompt + g->max_tokens - 1;
    if (gp->echo && g->max_tokens <= 0) g->total_steps = n_prompt;   /* the prompt rows, for the echo */
    if (gp->pool_out) g->total_steps = n_prompt;   /* prompt only: the rows' hidden states */
    g->started = 1;
    g->done = !(g->step < g->total_steps && g->step + g->pos_offset < cfg->seq_len);
    return 0;
}

int gen_session_input(const GenSession *g, int *token, int *pos) {
    if (g->done) return 0;
    *token = (g->step < g->n_prompt) ? g->prompt_tokens[g->step] : g->next;
    *pos = g->step + g->pos_offset;
    return 1;
}

int gen_session_input_rows(const GenSession *g, int *tokens, int *pos, int max_rows) {
    if (g->done || max_rows <= 0) return 0;
    if (g->kv_pos < g->step) {   /* recomputing preempted KV: known tokens only */
        int n = g->step - g->kv_pos < max_rows ? g->step - g->kv_pos : max_rows;
        for (int k = 0; k < n; k++) {
            tokens[k] = g->prompt_tokens[g->kv_pos + k];
            pos[k] = g->kv_pos + k + g->pos_offset;
        }
        return n;
    }
    /* Prompt rows up to and including the last one (whose logits seed the
     * first sample) can go in one pass; after that, one row per step. */
    int n = 1;
    if (g->step < g->n_prompt - 1) {
        n = g->n_prompt - g->step;
        int left = g->total_steps - g->step;
        int room = g->cfg->seq_len - (g->step + g->pos_offset);
        if (n > left) n = left;
        if (n > room) n = room;
        if (n > max_rows) n = max_rows;
        if (n < 1) n = 1;
    }
    for (int k = 0; k < n; k++) {
        int st = g->step + k;
        tokens[k] = (st < g->n_prompt) ? g->prompt_tokens[st] : g->next;
        pos[k] = st + g->pos_offset;
    }
    return n;
}

/* Prompt log-probabilities (echo with logprobs) need every prompt row. */
static int wants_prompt_logprobs(const GenSession *g) {
    return g->gp->echo && g->gp->token_logprobs && g->gp->piece_tag && g->raw_logits && !g->echoed;
}

int gen_session_needs_logits(const GenSession *g) {
    if (g->gp->pool_out) return 0;   /* prompt only: hidden states, no logits */
    return !g->done && g->kv_pos == g->step && (g->step >= g->n_prompt - 1 || wants_prompt_logprobs(g));
}

/* Prompt only: whether row k from the session's step is one whose hidden
 * state the pooling takes (every row for a mean, the first for CLS, the
 * last for LAST). */
int gen_session_row_pools(const GenSession *g, int k) {
    if (!g->gp->pool_out || g->kv_pos != g->step) return 0;
    const int p = g->step + k;
    switch (g->gp->pool_mode) {
    case ENC_POOL_MEAN: return 1;
    case ENC_POOL_CLS:  return p == 0;
    default:            return p == g->n_prompt - 1;
    }
}

int gen_session_row_wants(const GenSession *g, int k) {
    if (g->gp->pool_out) return 0;
    return g->kv_pos == g->step && g->step + k >= g->n_prompt - 1;
}

void gen_session_rebind(GenSession *g, RunState *s, PrefixCache *pcache, int kv_valid) {
    g->s = s;
    s->steer = g->gp->steer;
    g->pcache = pcache;
    sw_init(&s->sw, s->max_seq_len, g->n_prompt + g->pos_offset);
    /* Preempted mid-prompt with more of the prompt cached than it had
     * computed: start after the cached part, as gen_session_start does. */
    if (g->step < g->n_prompt - 1 && kv_valid > g->step) {
        const int keep = g->n_prompt - (g->min_tail > 1 ? g->min_tail : 1);
        int st = kv_valid < keep ? kv_valid : keep;
        if (st > g->step) {
            g->step = st;
            g->prev_token = g->prompt_tokens[st];
            g->next = g->prompt_tokens[st + 1];
        }
    }
    g->kv_pos = kv_valid < g->step ? kv_valid : g->step;
}

const int *gen_session_known_tokens(const GenSession *g, int *n) {
    *n = g->started && g->step >= g->n_prompt ? g->step + 1 : g->n_prompt;
    return g->prompt_tokens;
}

KvKey gen_session_kv_key(const GenSession *g) {
    KvKey k = gen_params_kv_key(g->gp);
    if (g->kv_cpu) k.dev = 0;
    return k;
}

/* StopEmitFn for a tagged session (gp->piece_tag): "T<tag>" + text to the
 * caller's callback. */
static int tagged_emit(const char *text, void *ud) {
    GenSession *g = (GenSession *)ud;
    if (!g->callback) return 0;
    char stack_buf[512];
    size_t n = strlen(text);
    char *buf = n + 3 <= sizeof(stack_buf) ? stack_buf : (char *)malloc(n + 3);
    if (!buf) return 1;   /* out of memory: stop rather than drop text */
    buf[0] = 'T';
    buf[1] = (char)g->gp->piece_tag;
    memcpy(buf + 2, text, n + 1);
    int rc = g->callback(buf, g->userdata);
    if (buf != stack_buf) free(buf);
    return rc;
}

/* Delivers a token's text, whole characters only (the session's TnUtf8Hold
 * keeps an incomplete one back): to the stop-string matcher, or straight to
 * the reader during the first min_tokens tokens, where stop strings are not
 * searched for. Returns 1 when generation must end. */
static int session_text(const char *text, void *ud) {
    GenSession *g = (GenSession *)ud;
    StopEmitFn emit = g->gp->piece_tag ? tagged_emit : g->callback;
    void *emit_ud = g->gp->piece_tag ? (void *)g : g->userdata;
    if (g->tokens_generated < g->gp->min_tokens) return emit && emit(text, emit_ud) != 0;
    return stop_matcher_feed(&g->stop, text, emit, emit_ud);
}

/* Sends the "L<tag>id lp[ id lp]..." record for token `id` under the raw
 * logits in lg (log-sum-exp lse); lg NULL: "id nan", a token with no
 * log-probability (gen_params.h). */
static int emit_logprob_record(GenSession *g, int id, const float *lg, double lse) {
    const GenerationParams *gp = g->gp;
    int vocab = g->cfg->vocab_size;
    int top[LOGPROB_TOP_MAX];
    int k = lg && gp->top_logprobs > 0 ? logprob_top_k(lg, vocab, gp->top_logprobs, top) : 0;
    char buf[2 + (LOGPROB_TOP_MAX + 1) * 40];
    size_t o = 0;
    buf[o++] = 'L';
    buf[o++] = (char)gp->piece_tag;
    if (!lg) o += (size_t)snprintf(buf + o, sizeof(buf) - o, "%d nan", id);
    for (int i = -1; lg && i < k; i++) {
        int t = i < 0 ? id : top[i];
        double lp = (double)lg[t] - lse;
        o += (size_t)snprintf(buf + o, sizeof(buf) - o, "%s%d %.9g", i < 0 ? "" : " ", t, lp);
    }
    return g->callback ? g->callback(buf, g->userdata) : 0;
}

/* Echo: the prompt's text as one "E<tag>" piece: a text prompt as it was
 * given, a token prompt decoded piece by piece, as /detokenize does. */
static int emit_echo(GenSession *g) {
    g->echoed = 1;
    if (!g->callback) return 0;
    if (!g->gp->prompt_ids) {
        size_t n = strlen(g->prompt_text);
        char *buf = (char *)malloc(n + 3);
        if (!buf) return 1;
        buf[0] = 'E';
        buf[1] = (char)g->gp->piece_tag;
        memcpy(buf + 2, g->prompt_text, n + 1);
        int rc = g->callback(buf, g->userdata);
        free(buf);
        return rc;
    }
    /* Sized from the decoded pieces (tokenizer_decode checks the id). */
    size_t cap = 3, len = 2;
    for (int i = 0; i < g->n_prompt; i++) cap += strlen(tokenizer_decode(g->tok, -1, g->prompt_tokens[i]));
    char *buf = (char *)malloc(cap);
    if (!buf) return 1;
    buf[0] = 'E';
    buf[1] = (char)g->gp->piece_tag;
    for (int i = 0; i < g->n_prompt; i++) {
        const char *piece = tokenizer_decode(g->tok, -1, g->prompt_tokens[i]);
        size_t n = strlen(piece);
        if (len + n + 1 > cap) break;
        memcpy(buf + len, piece, n);
        len += n;
    }
    buf[len] = '\0';
    int rc = g->callback(buf, g->userdata);
    free(buf);
    return rc;
}

/* think_prompt_open() of the prompt's end (DeepSeek-R1's template opens a
 * <think> block for the model, Gemma 4's a <|channel>thought one). The tag
 * and the whitespace after it fit in the last few tokens, so only those
 * are decoded. */
static int prompt_think_open(const GenSession *g) {
    char text[256];
    size_t len = 0;
    int from = g->n_prompt > 8 ? g->n_prompt - 8 : 0;
    for (int i = from; i < g->n_prompt; i++) {
        const char *piece = tokenizer_decode(g->tok, -1, g->prompt_tokens[i]);
        size_t k = strlen(piece);
        if (len + k >= sizeof(text)) return 0;
        memcpy(text + len, piece, k);
        len += k;
    }
    text[len] = '\0';
    return think_prompt_open(text);
}

/* --reasoning-budget: the "</think>" tokens the session writes once the
 * budget is spent. A reply under json_mode from its first token has no
 * budget: a forced token would bypass the FSM's state (a grammar takes the
 * tag through budget_forced_grammar_token, and a constraint held for the
 * block does not see it). Returns 0, or -1 out of memory. */
static int reasoning_budget_prepare(GenSession *g) {
    if (g->json_mode) return 0;
    int buf[16];
    int n = tokenizer_encode(g->tok, "</think>", 8, buf, 16);
    if (n <= 0) return 0;   /* no way to write it: no budget */
    g->force = (int *)malloc((size_t)n * sizeof(int));
    if (!g->force) return -1;
    memcpy(g->force, buf, (size_t)n * sizeof(int));
    g->n_force = n;
    g->i_force = -1;
    return 0;
}

/* After a sample: tracks the <think> block by the reply's text and, once
 * gp->reasoning_budget thinking tokens are spent, replaces the samples
 * with the tokens of "</think>" (llama.cpp's reasoning budget). The tags
 * are found in one decoded piece: they are single tokens in the
 * vocabularies of the models that think (Qwen3, R1 distills); a tag split
 * over several tokens is not seen, and the reply then has no budget.
 * may_replace 0: a grammar sampled this token and holds it, so it stays;
 * the block is still tracked (budget_forced_grammar_token forces the tag
 * before the next sample instead), and a tag the grammar refused partway
 * ends the budget. */
static void reasoning_budget_step(GenSession *g, int may_replace) {
    if (!g->force || g->think == 2) return;
    if (g->i_force >= 0) {
        if (!may_replace) { g->think = 2; g->i_force = -1; return; }
        g->next = g->force[g->i_force++];
        if (g->i_force == g->n_force) { g->think = 2; g->i_force = -1; }
        return;
    }
    const char *piece = tokenizer_decode(g->tok, g->prev_token, g->next);
    if (g->think == 0) {
        /* Only a reply that opens with the block thinks. */
        if (strstr(piece, "<think>")) g->think = 1;
        else if (piece[strspn(piece, " \n\r\t")]) g->think = 2;
        return;
    }
    if (strstr(piece, "</think>")) { g->think = 2; return; }
    if (g->think_tokens < g->gp->reasoning_budget) { g->think_tokens++; return; }
    if (!may_replace) return;
    /* The budget is spent: this sample becomes the first token of
     * "</think>", the next ones the rest. */
    g->next = g->force[0];
    if (g->n_force == 1) g->think = 2;
    else g->i_force = 1;
}

/* Under a grammar, the budget's "</think>" token for this step, taken in
 * place of the sample: the grammar sampler feeds its own sample to the
 * grammar, so the forced token is fed to the grammar here instead
 * (llama.cpp replays the forced end tag into its grammar). It is the token
 * reasoning_budget_step would write. -1 when this step samples: no budget,
 * not in the block, budget left, or the grammar refuses the tag here. */
static int budget_forced_grammar_token(GenSession *g) {
    if (!g->force || g->think != 1) return -1;
    int f = g->i_force >= 0 ? g->force[g->i_force]
          : g->think_tokens >= g->gp->reasoning_budget ? g->force[0] : -1;
    if (f < 0) return -1;
    const char *piece = tokenizer_decode(g->tok, -1, f);
    if (gbnf_state_accept(g->gbnf, piece, strlen(piece)) != 0) return -1;
    (void)gbnf_state_prefetch(g->gbnf, tokenizer_vocab_trie(g->tok));
    return f;
}

/* 1 when this step's sampling writes into the logits row (logit_bias, the
 * EOS masks, penalties, watermark, grammar, or any temperature above
 * greedy's, which rescales every entry): log-probabilities then need a copy
 * of the raw row taken first. Greedy sampling only reads it. */
static int sampling_writes_logits(const GenSession *g, int below_min) {
    const GenerationParams *gp = g->gp;
    return gp->n_bias > 0 || gp->ignore_eos || below_min || g->json_mode || g->gbnf || g->wm ||
           sampler_penalties_active(g->ss) || !(g->ss->temperature < 1e-6f);
}

/* Once the prompt's last row is in the KV (its logits about to be
 * sampled), the prompt's KV is offered to the disk store; the store takes
 * it when it adds enough to what it holds (kvstore_put_state). A checkpoint that extends an
 * earlier one (a later turn of a conversation) replaces it. Offered now,
 * not when the session ends, so a request cut off by an engine restart
 * finds it when retried. */
static void prompt_checkpoint(GenSession *g) {
    if (g->pcache->n != g->n_prompt) return;
    /* shortcut: kv_held is the store's index at this job's read; a checkpoint
     * evicted or removed since then is not rewritten by this request, only by
     * the next one of the prompt. Re-ask the store here if that ever matters. */
    if (g->kv_held >= 0 && !kvstore_worth(g->kvs, g->n_prompt, g->kv_held, KV_DISK_COLD)) return;
    if (g->kv_dev) {   /* the parts hold it: the core reads them once the job ends */
        g->kv_ckpt_n = g->n_prompt;
        return;
    }
    (void)kvstore_put_state(g->kvs, g->pcache->key, g->s, g->pcache->tokens, g->n_prompt,
                            KV_DISK_COLD);
}

/* A token of the reply while a constraint is held: once the reply has
 * written the end of the reasoning block the prompt opened, the request's
 * constraint applies from the next token on, from its start (the block's
 * bytes are not the answer's, so neither state was fed them). */
static void held_watch(GenSession *g, const char *piece) {
    char *tail = g->held_tail;
    const size_t cap = sizeof(g->held_tail) - 1;
    size_t n = strlen(piece), have = strlen(tail);
    if (n >= cap) {
        memcpy(tail, piece + n - cap, cap);
        have = cap;
    } else {
        if (have + n > cap) {
            memmove(tail, tail + have + n - cap, cap - n);
            have = cap - n;
        }
        memcpy(tail + have, piece, n);
        have += n;
    }
    tail[have] = '\0';
    if (!strstr(tail, g->held_close)) return;
    g->held_close = NULL;
    g->json_mode = g->held_json;
    g->gbnf = g->held_gbnf;
    g->held_gbnf = NULL;
    if (g->gbnf) (void)gbnf_state_prefetch(g->gbnf, tokenizer_vocab_trie(g->tok));
}

/* Lazy grammar (row 3-108): a token sampled in free text, given to the
 * watcher, which arms the grammar where the reply writes the call's
 * marker. Returns 0, or -1 when the state could not be made or failed a
 * limit (the session then ends with an error, as a grammar limit does). A
 * call whose text past the marker the grammar refuses stays free text. */
static int lazy_watch(GenSession *g, const char *piece) {
    char why[sizeof(((GenerationStats *)0)->grammar_error)];
    const int was = g->gbnf != NULL;
    int rc = gbnf_lazy_feed(&g->lazy, g->gp->grammar, &g->gbnf, piece, strlen(piece), why,
                            sizeof(why));
    if (rc >= 0) {
        if (!was && g->gbnf) DLOG_DEBUG("[grammar] lazy grammar armed at token {}", g->step);
        if (g->gbnf) (void)gbnf_state_prefetch(g->gbnf, tokenizer_vocab_trie(g->tok));
        return 0;
    }
    DLOG_ERROR("[grammar] {}", why);
    GenerationStats *st = g->gp->stats;
    if (st) snprintf(st->grammar_error, sizeof(st->grammar_error), "%s", why);
    g->finish = GEN_FINISH_ERROR;
    g->done = 1;
    return -1;
}

/* A step's sample from its logits: logit_bias, the EOS masks, a grammar
 * or JSON schema and the sampler chain, as configured; *raw the raw row
 * when log-probabilities are wanted. Returns 0, or -1 when the session
 * ended (a grammar with nothing it allows: g->finish says how). */
static int sample_logits(GenSession *g, float *logits, const float **raw) {
    const Config *cfg = g->cfg;
    const GenerationParams *gp = g->gp;
    Tokenizer *tok = g->tok;
    if (g->raw_logits) {
        *raw = logits;
        if (sampling_writes_logits(g, g->tokens_generated < gp->min_tokens)) {
            memcpy(g->raw_logits, logits, (size_t)cfg->vocab_size * sizeof(float));
            *raw = g->raw_logits;
        }
        g->step_lse = logprob_logsumexp(*raw, cfg->vocab_size);
    }
    for (int bi = 0; bi < gp->n_bias; bi++)
        if (gp->bias_ids[bi] >= 0 && gp->bias_ids[bi] < cfg->vocab_size)
            logits[gp->bias_ids[bi]] += gp->bias_vals[bi];
    /* ignore_eos: never sample an end-of-sequence token (llama.cpp's
     * --ignore-eos), so runs last exactly max_tokens; min_tokens does the
     * same for its first tokens, stop_token_ids included. */
    int below_min = g->tokens_generated < gp->min_tokens;
    if (gp->ignore_eos || below_min) {
        if (cfg->eos_token_id >= 0 && cfg->eos_token_id < cfg->vocab_size)
            logits[cfg->eos_token_id] = -INFINITY;
        for (int ei = 0; ei < tok->n_eos; ei++)
            if (tok->eos_list[ei] >= 0 && tok->eos_list[ei] < cfg->vocab_size)
                logits[tok->eos_list[ei]] = -INFINITY;
        if (g->chat_stops)
            for (int vi = 0; vi < cfg->vocab_size && vi < tok->vocab_size; vi++)
                if (g->chat_stops[vi]) logits[vi] = -INFINITY;
    }
    for (int si = 0; below_min && si < gp->n_stop_token_ids; si++)
        if (gp->stop_token_ids[si] >= 0 && gp->stop_token_ids[si] < cfg->vocab_size)
            logits[gp->stop_token_ids[si]] = -INFINITY;
    int forced = g->gbnf ? budget_forced_grammar_token(g) : -1;
    if (forced >= 0) {
        g->next = forced;
    } else if (g->gbnf) {
        g->next = sample_grammar_chain(logits, cfg->vocab_size, g->gbnf, tok, g->chat_stops,
                                       g->ss, g->gen_history, g->n_history, g->wm,
                                       g->prev_token, &g->rng_state);
        if (g->next < 0) {
            /* Nothing the grammar allows can be sampled: it is complete
             * and its end is masked (min_tokens, ignore_eos), or a
             * grammar limit failed the state. */
            int complete = gbnf_state_can_end(g->gbnf);
            if (!complete) {
                const char *why = gbnf_state_error(g->gbnf);
                DLOG_ERROR("[grammar] {}", why);
                if (gp->stats)
                    snprintf(gp->stats->grammar_error, sizeof(gp->stats->grammar_error), "%s",
                             why[0] ? why : "no token the grammar allows can be sampled");
            }
            g->finish = complete ? GEN_FINISH_STOP : GEN_FINISH_ERROR;
            g->done = 1;
            return -1;
        }
    } else if (g->json_mode) {
        g->next = sample_constrained_chain(logits, cfg->vocab_size, &g->json_fsm,
                                           tok, g->prev_token, g->ss,
                                           g->gen_history, g->n_history, g->wm,
                                           &g->rng_state);
    } else {
        g->next = sampler_chain_sample(logits, cfg->vocab_size, g->ss,
                                       g->gen_history, g->n_history, g->wm,
                                       g->prev_token, &g->rng_state);
    }
    reasoning_budget_step(g, !g->gbnf || forced >= 0);
    return 0;
}

/* 1 when this step's sample needs nothing but the argmax of the raw
 * logits once the EOS masks (ignore_eos, below min_tokens) set their ids
 * to -inf (gen_session_greedy_mask): sampler_chain_sample's greedy path,
 * with nothing else written into the row first and no log-probabilities
 * read from it, so a device may take the argmax itself and send only the
 * id (gen_session_consume_id). */
int gen_session_greedy_ok(const GenSession *g) {
    const GenerationParams *gp = g->gp;
    if (g->done || gp->pool_out || g->raw_logits || g_tn_verbose) return 0;
    if (g->step < g->n_prompt - 1 || g->kv_pos != g->step) return 0;
    if ((gp->ignore_eos || g->tokens_generated < gp->min_tokens) && !g->mask_ids) return 0;
    return gp->n_bias == 0 && !g->json_mode && !g->gbnf && !g->wm &&
           !sampler_penalties_active(g->ss) && g->ss->temperature < 1e-6f;
}

static int consume_row(GenSession *g, float *logits, int id);

int gen_session_consume(GenSession *g, float *logits) { return consume_row(g, logits, -1); }

int gen_session_consume_id(GenSession *g, int id) {
    return consume_row(g, NULL, id >= 0 && id < g->cfg->vocab_size ? id : -1);
}

/* gen_session_consume with the step's sample given (id >= 0: the device's
 * argmax of a gen_session_greedy_ok row, logits NULL) or taken here from
 * logits. */
static int consume_row(GenSession *g, float *logits, int id) {
    if (g->done) return 0;
    const Config *cfg = g->cfg;
    const GenerationParams *gp = g->gp;
    Tokenizer *tok = g->tok;
    int step = g->step, n_prompt = g->n_prompt;
    int abs_pos = step + g->pos_offset;
    int token = (step < n_prompt) ? g->prompt_tokens[step] : g->next;
    const float *raw = NULL;   /* this step's raw logits, when log-probabilities are wanted */

    if (g->kv_pos < step) {   /* a recomputed row: its KV is back, nothing else changes */
        if (g->pcache && g->pos_offset == 0) prefix_cache_set(g->pcache, g->kv_pos + g->pos_offset,
                                                              g->prompt_tokens[g->kv_pos]);
        g->kv_pos++;
        return 1;
    }
    /* Prompt only: the batch core took the row's hidden state; the last
     * row ends the session, with nothing sampled. */
    if (gp->pool_out) {
        g->step++;
        g->kv_pos = g->step;
        if (g->step >= n_prompt) { g->finish = GEN_FINISH_STOP; g->done = 1; }
        return 1;
    }
    if ((!logits && id < 0 && step >= n_prompt - 1) || dist_plan_failed()) {
        g->finish = GEN_FINISH_ERROR;   /* a remote layer range is unreachable */
        g->done = 1;
        return 0;
    }
    if (g->pcache && g->pos_offset == 0) prefix_cache_set(g->pcache, abs_pos, token);
    if (g->kvs && g->cache_eligible && step == n_prompt - 1 && !g->kv_saved) {
        g->kv_saved = 1;
        prompt_checkpoint(g);
    }

    /* Echo with logprobs: prompt token k's log-probability comes from row
     * k - 1's logits (the first has none); these logits are untouched. */
    if (wants_prompt_logprobs(g) && step < n_prompt) {
        int rc = 0;
        if (step == 0) rc = emit_logprob_record(g, g->prompt_tokens[0], NULL, 0.0);
        if (!rc && logits && step + 1 < n_prompt)
            rc = emit_logprob_record(g, g->prompt_tokens[step + 1], logits,
                                     logprob_logsumexp(logits, cfg->vocab_size));
        if (rc) { g->finish = GEN_FINISH_CANCELLED; g->done = 1; return 0; }
    }
    if (gp->echo && gp->piece_tag && !g->echoed && step == n_prompt - 1) {
        if (emit_echo(g)) {
            g->finish = GEN_FINISH_CANCELLED;
            g->done = 1;
            return 0;
        }
        if (g->max_tokens <= 0) {   /* echo only (max_tokens 0): nothing is sampled */
            g->done = 1;
            return 0;
        }
    }
    /* The reply starts inside a thinking block the prompt opened: the
     * reader is told before the first token ("R<tag>", gen_params.h). */
    if (gp->piece_tag && g->think == 1 && !g->think_sent && step == n_prompt - 1) {
        char mark[3] = { 'R', (char)gp->piece_tag, '\0' };
        g->think_sent = 1;
        if (g->callback && g->callback(mark, g->userdata) != 0) {
            g->finish = GEN_FINISH_CANCELLED;
            g->done = 1;
            return 0;
        }
    }

    /* Sampling */
    if (step < n_prompt - 1) {
        g->next = g->prompt_tokens[step + 1];
    } else {
        /* Full prompt processed, sample from logits */
        int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
        /* A call that closed frees the reply. */
        if (g->lazy_on) gbnf_lazy_poll(&g->lazy, &g->gbnf);
        if (id >= 0) {
            /* The device's argmax (gen_session_greedy_ok held at this step):
             * what sampler_chain_sample's greedy path returns. */
            g->next = id;
            reasoning_budget_step(g, 1);
        } else if (sample_logits(g, logits, &raw) != 0) {
            return 0;
        }
        if (t_step) {
            tn_step_timing_add(TN_STEP_20_GREEDY_SAMPLING,
                               tn_step_timing_now_ns() - t_step);
        }
        if (g_tn_verbose) {
            /* Print top-5 logit values to diagnose garbage output */
            float top5v[5] = {-1e30f,-1e30f,-1e30f,-1e30f,-1e30f};
            int   top5i[5] = {0,0,0,0,0};
            for (int i = 0; i < cfg->vocab_size; i++) {
                if (logits[i] > top5v[4]) {
                    top5v[4] = logits[i]; top5i[4] = i;
                    for (int j = 3; j >= 0 && top5v[j] < top5v[j+1]; j--) {
                        float tv = top5v[j]; top5v[j] = top5v[j+1]; top5v[j+1] = tv;
                        int   ti = top5i[j]; top5i[j] = top5i[j+1]; top5i[j+1] = ti;
                    }
                }
            }
            DLOG_DEBUG("[DBG] step={} sampled={}  top5:[{}({:.3}) {}({:.3}) {}({:.3}) {}({:.3}) {}({:.3})]",
                       step, g->next,
                       top5i[0], top5v[0], top5i[1], top5v[1], top5i[2], top5v[2],
                       top5i[3], top5v[3], top5i[4], top5v[4]);
        }
    }

    /* EOS check first — do NOT print the EOS token itself. All EOS IDs come
     * from cfg (GGUF loader), tok->eos_list and this session's chat stops. */
    if (step >= n_prompt - 1) {
        int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
        int is_eos = (cfg->eos_token_id > 0 && g->next == cfg->eos_token_id) ||
                     tokenizer_is_eog(tok, g->next, g->chat_stops);
        for (int si = 0; !is_eos && si < gp->n_stop_token_ids; si++)
            is_eos = g->next == gp->stop_token_ids[si];
        if (t_step) {
            tn_step_timing_add(TN_STEP_21_EOS_CHECK,
                               tn_step_timing_now_ns() - t_step);
        }
        if (is_eos) {
            g->finish = GEN_FINISH_STOP;
            if (gp->stats) gp->stats->hit_eos = true;
            g->done = 1;
            return 0;
        }
        /* Non-EOS token: decode and deliver to callback */
        if (g->tokens_generated == 0) g->gen_start_us = timer_now_us();
        int tagged = gp->piece_tag != 0;
        int stop_requested = 0;
        if (tagged && gp->token_logprobs && raw)
            stop_requested = emit_logprob_record(g, g->next, raw, g->step_lse);
        const char *piece = tokenizer_decode(tok, g->prev_token, g->next);
        if (g->held_close && piece) held_watch(g, piece);
        if (g->lazy_on && !g->gbnf && piece && lazy_watch(g, piece) != 0) return 0;
        if (piece && !stop_requested) stop_requested = tn_utf8_hold_emit(&g->utf8, piece, 0, session_text, g);
        if (g->gen_history && g->n_history < g->max_tokens) g->gen_history[g->n_history++] = g->next;
        if (raw) g->sum_logprob += (double)raw[g->next] - g->step_lse;
        g->tokens_generated++;
        if (stop_requested) {
            g->finish = g->stop.stopped ? GEN_FINISH_STOP : GEN_FINISH_CANCELLED;
            g->done = 1;
            return 0;
        }
    }

    g->prev_token = g->next;
    if (step < n_prompt - 1) g->next = g->prompt_tokens[step + 1];
    /* Generated tokens follow the prompt in prompt_tokens (seq_len + 1
     * entries), so a preempted session can recompute their KV. */
    else g->prompt_tokens[step + 1] = g->next;
    g->step = g->kv_pos = step + 1;
    if (!(g->step < g->total_steps && g->step + g->pos_offset < cfg->seq_len)) {
        g->done = 1;
        return 0;
    }
    return 1;
}

void gen_session_end(GenSession *g) {
    const GenerationParams *gp = g->gp;
    if (g->started) {
        (void)tn_utf8_hold_emit(&g->utf8, NULL, 1, session_text, g);
        if (gp && gp->piece_tag) stop_matcher_flush(&g->stop, tagged_emit, g);
        else stop_matcher_flush(&g->stop, g->callback, g->userdata);
        if (g->pstore && g->cache_eligible) prompt_store_save(g->pstore, g->cfg, g->s, g->pcache);
    }
    stop_matcher_free(&g->stop);
    free(g->gen_history);
    free(g->raw_logits);
    free(g->prompt_tokens);
    free(g->chat_stops);
    free(g->mask_ids);
    g->mask_ids = NULL;
    free(g->force);
    g->force = NULL;
    gbnf_state_free(g->gbnf);
    gbnf_state_free(g->held_gbnf);
    g->gen_history = NULL; g->raw_logits = NULL; g->prompt_tokens = NULL; g->chat_stops = NULL;
    g->gbnf = NULL;
    g->held_gbnf = NULL;
    if (!g->started) return;
    memset(&g->s->steer, 0, sizeof(g->s->steer));   /* the next user of the state starts unsteered */

    /* Report throughput to stderr (does not interfere with callback output) */
    double tok_per_sec = 0.0;
    if (g->tokens_generated > 1 && g->gen_start_us > 0) {
        int64_t end_us = timer_now_us();
        tok_per_sec = timer_tokens_per_sec(g->gen_start_us, end_us, g->tokens_generated);
        DLOG_INFO("\n[gen] {:.2} tok/s ({} tokens)", tok_per_sec, g->tokens_generated);
    }
    if (gp && gp->stats) {
        gp->stats->prompt_tokens = g->n_prompt;
        gp->stats->completion_tokens = g->tokens_generated;
        gp->stats->finish_reason = g->finish;
        gp->stats->tokens_per_sec = tok_per_sec;
        gp->stats->sum_logprob = g->sum_logprob;
    }

    /* Print expert utilisation for MoE models */
    if (g->mc && g->mc->is_moe)
        moe_expert_tracking_print(g->cfg->n_layers, g->mc->num_experts);
    tn_step_timing_report(stderr);
    g->started = 0;
}
