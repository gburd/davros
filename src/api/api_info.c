#include "api/config_endpoint.h"
#include "api/api_info.h"
#include "transformer/moe_stream.h"
#include "api/systemone.h"
#include "api/conn_io.h"
#include "transformer/embed.h"
#include <stdlib.h>
#include <string.h>
#include "api/json_write.h"
#include "api/chat_compile.h"
#include "reasoning/best_of.h"
#include "api/chat_request.h"
#include "api/tool_calls.h"
#include "sampling/logprob.h"
#include "sampling/watermark_text.h"
#include "sampling/gbnf.h"
#include "threading/cache_probe.h"
#include "api/engine_child.h"
#include "transformer/attn_tiled.h"
#include <xtc_accel.h>
#include "kv_cache/kv_quant_ops.h"
#include "brand/block_font.h"
#include "math/rope.h"
#include "distributed/dist_plan.h"
#include "distributed/tensor_rpc.h"
#include "core/log.h"
#include <stdio.h>
#include "math/simd_dispatch.h"
#include "math/kernel_copies.h"
#include "api/served_model.h"

int api_max_tokens_limit(const ApiContext *ctx) {
    int ctx_len = (ctx && ctx->cfg) ? ctx->cfg->seq_len : 0;
    int lim = ctx ? ctx->server_config.max_tokens_limit : 0;
    if (lim > 0 && (ctx_len <= 0 || lim < ctx_len)) return lim;
    return ctx_len > 0 ? ctx_len : 4096;
}

int api_vocab_size(const ApiContext *ctx) {
    if (!ctx || !ctx->cfg) return 0;
    int n = ctx->cfg->vocab_size;
    if (ctx->tok && ctx->tok->vocab_size < n) n = ctx->tok->vocab_size;
    return n;
}

const char *api_model_id(const ApiContext *ctx) {
    const char *id = ctx ? ctx->server_config.model_id : NULL;
    return (id && id[0]) ? id : "local-model";
}

static const char *model_id(const ApiContext *ctx) { return api_model_id(ctx); }

static int vision_enabled(const ApiContext *ctx) {
    return ctx && ctx->server_config.vision_path && ctx->server_config.proj_path;
}

static void model_meta(JsonBuf *jb, const ApiContext *ctx) {
    jb_key(jb, "id");             jb_str(jb, model_id(ctx));
    jb_raw(jb, ",");  jb_key(jb, "object");   jb_str(jb, "model");
    jb_raw(jb, ",");  jb_key(jb, "owned_by"); jb_str(jb, "davros");
    jb_raw(jb, ",");  jb_key(jb, "vision");   jb_bool(jb, vision_enabled(ctx));
    jb_raw(jb, ",");  jb_key(jb, "source");
    jb_str(jb, ctx && ctx->server_config.model_source ? ctx->server_config.model_source : "gguf");
    if (ctx && ctx->cfg) {
        const Config *c = ctx->cfg;
        jb_raw(jb, ","); jb_key(jb, "context_length"); jb_int(jb, c->seq_len);
        jb_raw(jb, ","); jb_key(jb, "vocab_size");     jb_int(jb, c->vocab_size);
        jb_raw(jb, ","); jb_key(jb, "n_layers");       jb_int(jb, c->n_layers);
        jb_raw(jb, ","); jb_key(jb, "dim");            jb_int(jb, c->dim);
        jb_raw(jb, ","); jb_key(jb, "n_heads");        jb_int(jb, c->n_heads);
        jb_raw(jb, ","); jb_key(jb, "n_kv_heads");     jb_int(jb, c->n_kv_heads);
    }
    if (ctx && ctx->moe_cfg) {
        jb_raw(jb, ","); jb_key(jb, "moe"); jb_bool(jb, ctx->moe_cfg->is_moe);
        jb_raw(jb, ","); jb_key(jb, "mla"); jb_bool(jb, ctx->moe_cfg->has_mla);
    }
    jb_raw(jb, ","); jb_key(jb, "chat_template");
    jb_bool(jb, ctx && ctx->tok && ctx->tok->chat_template != NULL);
    jb_raw(jb, ","); jb_key(jb, "chat_format");
    if (ctx && ctx->tok && ctx->tok->chat_template) jb_str(jb, "embedded");
    else if (ctx && ctx->server_config.chat_format >= 0)
        jb_str(jb, chat_template_name((ChatTemplateType)ctx->server_config.chat_format));
    else jb_str(jb, chat_template_name(chat_template_detect_vocab(ctx ? ctx->tok : NULL)));
    jb_raw(jb, ","); jb_key(jb, "recurrent"); jb_bool(jb, ctx && moe_is_recurrent(ctx->moe_cfg));
    /* llama.cpp's architecture object: a decision model outputs decisions
     * (POST /v1/systemone); without decision metadata it is ["text"]. */
    jb_raw(jb, ",\"architecture\":{\"input_modalities\":[\"text\"");
    if (vision_enabled(ctx)) jb_raw(jb, ",\"image\"");
    jb_raw(jb, api_systemone_supported(ctx) ? "],\"output_modalities\":[\"decisions\"]}"
                                           : "],\"output_modalities\":[\"text\"]}");
}

char *api_models_json(const ApiContext *ctx) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"object\":\"list\",\"data\":[{");
    model_meta(&jb, ctx);
    jb_raw(&jb, "}");
    /* Each LoRA adapter is a model a request may name (vLLM's listing). */
    LoraRegistry *lr = ctx ? (LoraRegistry *)&ctx->loras : NULL;
    char name[LORA_NAME_MAX];
    for (int i = 0; lr && lora_registry_name(lr, i, name, sizeof(name), NULL, NULL) == 0; i++) {
        jb_raw(&jb, ",{"); jb_key(&jb, "id"); jb_str(&jb, name);
        jb_raw(&jb, ","); jb_key(&jb, "object"); jb_str(&jb, "model");
        jb_raw(&jb, ","); jb_key(&jb, "owned_by"); jb_str(&jb, "davros");
        jb_raw(&jb, ","); jb_key(&jb, "parent"); jb_str(&jb, model_id(ctx));
        jb_raw(&jb, "}");
    }
    served_models_list((ApiContext *)ctx, &jb);
    jb_raw(&jb, "]}");
    return jb_finish(&jb);
}

/* A part_kernels line ("k=v k=v", backend.h) as a JSON object of its pairs,
 * or the string "unknown" when the line is empty (a module that cannot say).
 * A word without '=' is skipped. */
static void kernels_json(JsonBuf *jb, const char *line) {
    if (!line || !line[0]) {
        jb_str(jb, "unknown");
        return;
    }
    jb_raw(jb, "{");
    int first = 1;
    for (const char *p = line; *p;) {
        while (*p == ' ') p++;
        const char *e = p;
        while (*e && *e != ' ') e++;
        const char *eq = memchr(p, '=', (size_t)(e - p));
        if (eq && eq > p) {
            char key[64], val[128];
            snprintf(key, sizeof(key), "%.*s", (int)(eq - p), p);
            snprintf(val, sizeof(val), "%.*s", (int)(e - eq - 1), eq + 1);
            if (!first) jb_raw(jb, ",");
            first = 0;
            jb_key(jb, key);
            jb_str(jb, val);
        }
        p = e;
    }
    jb_raw(jb, "}");
}

static void range(JsonBuf *jb, const char *key, double lo, double hi, double step) {
    jb_key(jb, key);
    jb_raw(jb, "{\"min\":"); jb_num(jb, lo);
    jb_raw(jb, ",\"max\":"); jb_num(jb, hi);
    jb_raw(jb, ",\"step\":"); jb_num(jb, step);
    jb_raw(jb, "}");
}

static char *config_json_here(const ApiContext *ctx);

/* The isolate_engine object, which the server keeps (the engine process
 * cannot know its own restarts). */
static void isolate_json(JsonBuf *jb, const ApiContext *ctx) {
    int on = ctx && ctx->server_config.isolate_engine;
    int restarts = on ? atomic_load(&((ApiContext *)ctx)->elink.child_deaths) : 0;
    int down = on && !atomic_load(&((ApiContext *)ctx)->elink.child_up);
    jb_key(jb, "isolate_engine"); jb_raw(jb, "{");
    jb_key(jb, "on"); jb_bool(jb, on);
    jb_raw(jb, ","); jb_key(jb, "restarts"); jb_int(jb, restarts);
    jb_raw(jb, ","); jb_key(jb, "device_down"); jb_bool(jb, down);
    /* The slots the current engine process said it runs (0: none up). */
    jb_raw(jb, ","); jb_key(jb, "slots");
    jb_int(jb, on && !down ? atomic_load(&((ApiContext *)ctx)->elink.child_slots) : 0);
    jb_raw(jb, "}");
}

/* Under --isolate-engine the engine process's document (it places the
 * model and runs the batch core, so its devices, placement, parallel and
 * caches are the true ones; every setting comes from the same arguments),
 * with the server's isolate_engine object and its list of served models
 * (the engine process's is always empty: the server keeps the registry)
 * in place of the child's. Until the first engine process sent one, the
 * server's own view. Each key is found as text: inside a JSON string
 * every quote is escaped, so the key's closing quote cannot match there. */
char *api_config_json(const ApiContext *ctx) {
    char *child = ctx && ctx->server_config.isolate_engine && !engine_child_is()
                  ? engine_link_config((EngineLink *)&ctx->elink) : NULL;
    static const char served_key[] = "\"served\":[]";
    char *k = child ? strstr(child, "\"isolate_engine\":{") : NULL;
    char *e = k ? strchr(k, '}') : NULL;   /* the object holds no nested object */
    char *sv = child ? strstr(child, served_key) : NULL;
    if (!e || !sv || sv > k) { free(child); return config_json_here(ctx); }
    JsonBuf jb;
    jb_init(&jb);
    /* The copy is ours: cut it at each key. */
    *sv = '\0';
    *k = '\0';
    jb_raw(&jb, child);
    jb_key(&jb, "served");
    served_models_config((ApiContext *)ctx, &jb);
    jb_raw(&jb, sv + sizeof(served_key) - 1);
    isolate_json(&jb, ctx);
    jb_raw(&jb, e + 1);
    free(child);
    return jb_finish(&jb);
}

static char *config_json_here(const ApiContext *ctx) {
    GenerationParams def;
    if (ctx) def = ctx->server_config.gen_defaults;
    else gen_params_default(&def);
    const SamplerSettings *ss = &def.sampler;
    int lim = api_max_tokens_limit(ctx);
    int vocab = (ctx && ctx->cfg) ? ctx->cfg->vocab_size : 0;
    const char *title = ctx && ctx->server_config.ui_title && ctx->server_config.ui_title[0]
                        ? ctx->server_config.ui_title : "davros";

    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{");
    /* The block wordmark is rendered from the (customisable) title with the
     * same font as the CLI banner; titles the font can't spell fall back to
     * text, as does --ui-logo text. */
    char logo[TN_BLOCK_FONT_ROWS * 160];
    int ascii = !(ctx && ctx->server_config.ui_logo == 1) &&
                tn_block_font_render(title, logo, sizeof(logo), 0) > 0;
    jb_key(&jb, "ui"); jb_raw(&jb, "{"); jb_key(&jb, "title"); jb_str(&jb, title);
    jb_raw(&jb, ","); jb_key(&jb, "logo"); jb_str(&jb, ascii ? "ascii" : "text");
    jb_raw(&jb, ","); jb_key(&jb, "logo_ascii"); jb_str(&jb, ascii ? logo : NULL);
    jb_raw(&jb, "},");

    jb_key(&jb, "model"); jb_raw(&jb, "{"); model_meta(&jb, ctx); jb_raw(&jb, "},");

    jb_key(&jb, "defaults"); jb_raw(&jb, "{");
    jb_key(&jb, "max_tokens");         jb_int(&jb, def.max_tokens < lim ? def.max_tokens : lim);
    jb_raw(&jb, ","); jb_key(&jb, "temperature");        jb_num(&jb, ss->temperature);
    jb_raw(&jb, ","); jb_key(&jb, "top_p");              jb_num(&jb, ss->top_p);
    jb_raw(&jb, ","); jb_key(&jb, "top_k");              jb_int(&jb, ss->top_k);
    jb_raw(&jb, ","); jb_key(&jb, "min_p");              jb_num(&jb, ss->min_p);
    jb_raw(&jb, ","); jb_key(&jb, "repetition_penalty"); jb_num(&jb, ss->repetition_penalty);
    jb_raw(&jb, ","); jb_key(&jb, "presence_penalty");   jb_num(&jb, ss->presence_penalty);
    jb_raw(&jb, ","); jb_key(&jb, "frequency_penalty");  jb_num(&jb, ss->frequency_penalty);
    jb_raw(&jb, ","); jb_key(&jb, "penalty_last_n");     jb_int(&jb, ss->penalty_last_n);
    jb_raw(&jb, ","); jb_key(&jb, "seed");               jb_int(&jb, def.seed);
    jb_raw(&jb, ","); jb_key(&jb, "json_mode");          jb_bool(&jb, def.json_mode);
    jb_raw(&jb, ","); jb_key(&jb, "ignore_eos");         jb_bool(&jb, def.ignore_eos);
    jb_raw(&jb, ","); jb_key(&jb, "cache_prompt");       jb_bool(&jb, ctx && ctx->server_config.prompt_cache);
    jb_raw(&jb, ","); jb_key(&jb, "best_of");            jb_int(&jb, ctx ? ctx->server_config.best_of : 1);
    jb_raw(&jb, ","); jb_key(&jb, "reasoning_format");
    jb_str(&jb, reasoning_format_name(ctx ? ctx->server_config.reasoning_format : REASONING_FORMAT_DEEPSEEK));
    jb_raw(&jb, ","); jb_key(&jb, "reasoning_budget_tokens");
    jb_int(&jb, ctx ? ctx->server_config.reasoning_budget : -1);
    {
        MctsOptions m;
        if (ctx) m = ctx->server_config.mcts; else memset(&m, 0, sizeof(m));
        mcts_options_defaults(&m);
        jb_raw(&jb, ","); jb_key(&jb, "mcts"); jb_raw(&jb, "{");
        jb_key(&jb, "simulations"); jb_int(&jb, m.simulations);
        jb_raw(&jb, ","); jb_key(&jb, "expand");      jb_int(&jb, m.expand);
        jb_raw(&jb, ","); jb_key(&jb, "max_depth");   jb_int(&jb, m.max_depth);
        jb_raw(&jb, ","); jb_key(&jb, "step_tokens"); jb_int(&jb, m.step_tokens);
        jb_raw(&jb, ","); jb_key(&jb, "c");           jb_num(&jb, m.c_ucb);
        jb_raw(&jb, ","); jb_key(&jb, "temperature"); jb_num(&jb, m.temperature);
        jb_raw(&jb, "}");
    }
    jb_raw(&jb, ","); jb_key(&jb, "system_prompt");      jb_str(&jb, def.system_prompt ? def.system_prompt : "");
    jb_raw(&jb, ","); jb_key(&jb, "stop"); jb_raw(&jb, "[");
    for (int i = 0; i < def.n_stop; i++) { if (i) jb_raw(&jb, ","); jb_str(&jb, def.stop[i]); }
    jb_raw(&jb, "]");
    jb_raw(&jb, ","); jb_key(&jb, "watermark"); jb_raw(&jb, "{");
    jb_key(&jb, "enabled"); jb_bool(&jb, def.watermark.enabled);
    jb_raw(&jb, ","); jb_key(&jb, "gamma"); jb_num(&jb, def.watermark.gamma);
    jb_raw(&jb, ","); jb_key(&jb, "delta"); jb_num(&jb, def.watermark.delta);
    jb_raw(&jb, ","); jb_key(&jb, "server_key"); jb_bool(&jb, def.watermark.key != 0);
    jb_raw(&jb, ","); jb_key(&jb, "z_threshold"); jb_num(&jb, WATERMARK_DETECT_Z_THRESHOLD);
    jb_raw(&jb, "}");
    jb_raw(&jb, "},");

    /* Valid ranges — mirror sampler_settings_sanitize()/watermark_config_sanitize(). */
    jb_key(&jb, "limits"); jb_raw(&jb, "{");
    range(&jb, "max_tokens", 1, lim, 1);                         jb_raw(&jb, ",");
    range(&jb, "temperature", 0, 5, 0.05);                       jb_raw(&jb, ",");
    range(&jb, "top_p", 0.01, 1, 0.01);                          jb_raw(&jb, ",");
    range(&jb, "top_k", 0, vocab > 0 ? vocab : 1000, 1);         jb_raw(&jb, ",");
    range(&jb, "min_p", 0, 0.99, 0.01);                          jb_raw(&jb, ",");
    range(&jb, "repetition_penalty", 0.5, 10, 0.05);             jb_raw(&jb, ",");
    range(&jb, "presence_penalty", -2, 2, 0.05);                 jb_raw(&jb, ",");
    range(&jb, "frequency_penalty", -2, 2, 0.05);                jb_raw(&jb, ",");
    range(&jb, "penalty_last_n", -1, lim, 1);                    jb_raw(&jb, ",");
    range(&jb, "watermark_gamma", 0.01, 0.99, 0.01);             jb_raw(&jb, ",");
    range(&jb, "watermark_delta", 0, 20, 0.1);                   jb_raw(&jb, ",");
    range(&jb, "best_of", 1, ctx ? ctx->server_config.best_of_max : BEST_OF_MAX_DEFAULT, 1); jb_raw(&jb, ",");
    range(&jb, "n", 1, ctx ? ctx->server_config.max_n : CHAT_MAX_N_DEFAULT, 1); jb_raw(&jb, ",");
    range(&jb, "top_logprobs", 0, LOGPROB_TOP_MAX, 1); jb_raw(&jb, ",");
    range(&jb, "reasoning_budget_tokens", -1, REASONING_BUDGET_MAX, 1); jb_raw(&jb, ",");
    jb_key(&jb, "max_logit_bias"); jb_int(&jb, CHAT_MAX_LOGIT_BIAS); jb_raw(&jb, ",");
    jb_key(&jb, "max_stop_token_ids"); jb_int(&jb, CHAT_MAX_STOP_IDS); jb_raw(&jb, ",");
    range(&jb, "mcts_simulations", 0, ctx ? ctx->server_config.mcts_max : 0, 1); jb_raw(&jb, ",");
    range(&jb, "mcts_expand", 1, MCTS_MAX_EXPAND, 1); jb_raw(&jb, ",");
    range(&jb, "mcts_max_depth", 1, MCTS_MAX_DEPTH, 1); jb_raw(&jb, ",");
    range(&jb, "mcts_step_tokens", 1, MCTS_MAX_STEP_TOKENS, 1); jb_raw(&jb, ",");
    range(&jb, "mcts_c", 0.1, 10, 0.1); jb_raw(&jb, ",");
    range(&jb, "mcts_temperature", 0.05, 2, 0.05); jb_raw(&jb, ",");
    jb_key(&jb, "max_stop");     jb_int(&jb, CHAT_MAX_STOP);     jb_raw(&jb, ",");
    jb_key(&jb, "max_messages"); jb_int(&jb, CHAT_MAX_MESSAGES);
    jb_raw(&jb, "},");

    /* Read-only runtime facts (startup flags, not per-request settings). */
    {
        const CacheInfo *ci = tn_cache_info();
        jb_key(&jb, "runtime"); jb_raw(&jb, "{");
        jb_key(&jb, "simd"); jb_str(&jb, tn_simd_backend_name());
        jb_raw(&jb, ","); jb_key(&jb, "model_kernels"); jb_str(&jb, tn_kernel_copy_name());
        jb_raw(&jb, ","); jb_key(&jb, "threads"); jb_int(&jb, ctx && ctx->tp ? ctx->tp->num_threads : 1);
        jb_raw(&jb, ","); jb_key(&jb, "kv_type");
        jb_str(&jb, !(ctx && ctx->run_state) ? "f32" : ctx->run_state->kv_type == KV_TYPE_I8 ? "i8"
               : ctx->run_state->kv_type == KV_TYPE_I4 ? "i4" : "f32");
        /* Phase 31: whether the KV cache is disk-backed (the path stays server-side). */
        jb_raw(&jb, ","); jb_key(&jb, "kv_offload");
        jb_raw(&jb, ctx && ctx->run_state && ctx->run_state->kv_offload_base ? "true" : "false");
        /* --expert-stream: whether the routed experts come from a bounded
         * cache, its size in experts (0 when off), whether its reads
         * bypass the page cache, and how many experts a hotlist preloaded. */
        {
            ExpertCacheStats es;
            expert_cache_stats(ctx ? moe_stream_cache(ctx->weights) : NULL, &es);
            jb_raw(&jb, ","); jb_key(&jb, "expert_stream"); jb_raw(&jb, "{");
            jb_key(&jb, "on"); jb_bool(&jb, es.n_slots > 0);
            jb_raw(&jb, ","); jb_key(&jb, "slots"); jb_int(&jb, es.n_slots);
            jb_raw(&jb, ","); jb_key(&jb, "direct"); jb_bool(&jb, es.direct);
            jb_raw(&jb, ","); jb_key(&jb, "preloaded"); jb_int(&jb, (long long)es.preloaded);
            jb_raw(&jb, "}");
        }
        jb_raw(&jb, ","); jb_key(&jb, "attention_kernel"); jb_str(&jb, attn_kernel_name(attn_kernel_get()));
        jb_raw(&jb, ","); jb_key(&jb, "rope_layout");
        jb_str(&jb, rope_layout_name(ctx && ctx->cfg ? ctx->cfg->rope_layout : 0));
        jb_raw(&jb, ","); jb_key(&jb, "attention_tile"); jb_int(&jb, attn_tile_get());
        jb_raw(&jb, ","); jb_key(&jb, "attention_parallel_min_ctx"); jb_int(&jb, attn_parallel_min_ctx_get());
        jb_raw(&jb, ","); jb_key(&jb, "distributed"); jb_raw(&jb, "[");
        DistPlan *dp = dist_plan_active();
        for (int i = 0; dp && i < dp->n; i++) {
            if (i) jb_raw(&jb, ",");
            jb_raw(&jb, "{"); jb_key(&jb, "host"); jb_str(&jb, dp->nodes[i].host);
            jb_raw(&jb, ","); jb_key(&jb, "port"); jb_int(&jb, dp->nodes[i].port);
            jb_raw(&jb, ","); jb_key(&jb, "layers");
            char lr[32]; snprintf(lr, sizeof(lr), "%d-%d", dp->nodes[i].start, dp->nodes[i].end);
            jb_str(&jb, lr);
            jb_raw(&jb, ","); jb_key(&jb, "retry_s"); jb_int(&jb, dp->retry_s);
            jb_raw(&jb, ","); jb_key(&jb, "wire");
            jb_str(&jb, dp->wire == RPC_WIRE_F16 ? "f16" : dp->wire == RPC_WIRE_Q8 ? "q8" : "f32");
            jb_raw(&jb, "}");
        }
        jb_raw(&jb, "]");
        jb_raw(&jb, ","); jb_key(&jb, "cache"); jb_raw(&jb, "{");
        jb_key(&jb, "l1d_bytes"); jb_int(&jb, ci->l1d_bytes);
        jb_raw(&jb, ","); jb_key(&jb, "l2_bytes"); jb_int(&jb, ci->l2_bytes);
        jb_raw(&jb, ","); jb_key(&jb, "l3_bytes"); jb_int(&jb, ci->l3_bytes);
        jb_raw(&jb, ","); jb_key(&jb, "source"); jb_str(&jb, tn_cache_source_name(ci->source));
        jb_raw(&jb, "}}");
        jb_raw(&jb, ",");
    }

    jb_key(&jb, "features"); jb_raw(&jb, "{");
    jb_key(&jb, "json_mode"); jb_bool(&jb, 1);
    jb_raw(&jb, ","); jb_key(&jb, "json_schema"); jb_bool(&jb, 1);
    /* vLLM's structured_outputs kinds (and the guided_* fields) the grammar engine runs. */
    jb_raw(&jb, ","); jb_key(&jb, "structured_outputs");
    jb_raw(&jb, "[\"json\",\"json_object\",\"regex\",\"choice\",\"grammar\"]");
    jb_raw(&jb, ","); jb_key(&jb, "tools");
    jb_bool(&jb, ctx && ctx->tok && (tool_template_reads_tools(ctx->tok->chat_template) ||
                                     tool_template_reads_tools(ctx->tok->chat_template_tool_use)));
    jb_raw(&jb, ","); jb_key(&jb, "watermark"); jb_bool(&jb, 1);
    jb_raw(&jb, ","); jb_key(&jb, "vision"); jb_bool(&jb, vision_enabled(ctx));
    /* POST /v1/embeddings answers (an encoder, or a GGUF with a pooling type). */
    jb_raw(&jb, ","); jb_key(&jb, "embeddings");
    jb_bool(&jb, ctx && embed_supported(ctx->cfg, ctx->weights));
    jb_raw(&jb, ","); jb_key(&jb, "cancel"); jb_bool(&jb, 1);
    jb_raw(&jb, ","); jb_key(&jb, "best_of"); jb_bool(&jb, ctx && ctx->server_config.best_of_max > 1);
    jb_raw(&jb, ","); jb_key(&jb, "mcts"); jb_bool(&jb, ctx && ctx->server_config.mcts_max > 0);
    jb_raw(&jb, ","); jb_key(&jb, "prm");
    if (ctx && ctx->prm && ctx->server_config.prm_model) jb_str(&jb, ctx->server_config.prm_model);
    else jb_raw(&jb, "null");
    jb_raw(&jb, ","); jb_key(&jb, "queue_size"); jb_int(&jb, ctx ? ctx->server_config.queue_size : 0);
    jb_raw(&jb, ","); jb_key(&jb, "max_queued_tokens");   /* per engine, 0 = off */
    jb_int(&jb, ctx ? ctx->server_config.max_queued_tokens : 0);
    jb_raw(&jb, ","); jb_key(&jb, "client_timeout_s");
    jb_int(&jb, ctx ? ctx->server_config.client_timeout_s : DAVROS_CLIENT_TIMEOUT_DEFAULT);
    jb_raw(&jb, ","); jb_key(&jb, "debug_endpoints");
    jb_bool(&jb, ctx && ctx->server_config.debug_endpoints);
    jb_raw(&jb, ","); jb_key(&jb, "trace_requests");
    jb_bool(&jb, ctx && ctx->server_config.trace_requests);
    jb_raw(&jb, ","); jb_key(&jb, "log_level"); jb_str(&jb, davros_log_level_name(davros_log_level()));
    jb_raw(&jb, ","); jb_key(&jb, "encoder_max_tokens");
    jb_int(&jb, ctx ? ctx->server_config.encoder_max_tokens : DAVROS_ENCODER_MAX_TOKENS_DEFAULT);
    jb_raw(&jb, ","); jb_key(&jb, "grammar_memory_mb");
    jb_int(&jb, ctx ? ctx->server_config.grammar_memory_mb : DAVROS_GRAMMAR_MEMORY_MB_DEFAULT);
    jb_raw(&jb, ","); jb_key(&jb, "grammar_memory_used_bytes"); jb_int(&jb, (long long)gbnf_memory_used());
    jb_raw(&jb, ","); jb_key(&jb, "tls"); jb_bool(&jb, ctx && ctx->tls);
    jb_raw(&jb, ","); jb_key(&jb, "tls_session_tickets_s");
    jb_int(&jb, ctx && ctx->tls ? ctx->server_config.tls_session_tickets : 0);
    jb_raw(&jb, ","); jb_key(&jb, "host");
    jb_str(&jb, ctx && ctx->server_config.host ? ctx->server_config.host : "127.0.0.1");
    jb_raw(&jb, ","); jb_key(&jb, "tls_available"); jb_bool(&jb, conn_tls_available());
    /* --control-vector: the names a request's "steering" may pick. */
    jb_raw(&jb, ","); jb_key(&jb, "control_vectors"); jb_raw(&jb, "[");
    const SteerSet *cvs = ctx ? ctx->server_config.steer : NULL;
    for (int i = 0; cvs && i < cvs->n; i++) {
        if (i) jb_raw(&jb, ",");
        jb_str(&jb, cvs->vec[i].name);
    }
    jb_raw(&jb, "]");
    jb_raw(&jb, ","); jb_key(&jb, "max_connections");
    jb_int(&jb, ctx ? ctx->server_config.max_connections : DAVROS_MAX_CONNECTIONS_DEFAULT);
    jb_raw(&jb, ","); jb_key(&jb, "kv_events"); jb_bool(&jb, ctx && ctx->kv_events);
    jb_raw(&jb, ","); jb_key(&jb, "keep_alive_timeout_s");
    jb_int(&jb, ctx ? ctx->server_config.keepalive_timeout_s : DAVROS_KEEPALIVE_TIMEOUT_DEFAULT);
    jb_raw(&jb, ","); jb_key(&jb, "keep_alive_requests");
    jb_int(&jb, ctx ? ctx->server_config.keepalive_requests : DAVROS_KEEPALIVE_REQUESTS_DEFAULT);
    jb_raw(&jb, ","); jb_key(&jb, "lora"); jb_raw(&jb, "{");
    jb_key(&jb, "adapters"); jb_int(&jb, ctx ? lora_registry_count((LoraRegistry *)&ctx->loras) : 0);
    jb_raw(&jb, ","); jb_key(&jb, "runtime_load"); jb_bool(&jb, ctx && ctx->server_config.lora_dir);
    jb_raw(&jb, ","); jb_key(&jb, "max"); jb_int(&jb, ctx ? ctx->loras.max : 0);
    jb_raw(&jb, "}");
    /* Models served beside the primary (--serve-model, --models-dir). */
    jb_raw(&jb, ","); jb_key(&jb, "models"); jb_raw(&jb, "{");
    jb_key(&jb, "enabled"); jb_bool(&jb, ctx && ctx->models_on);
    jb_raw(&jb, ","); jb_key(&jb, "runtime_load"); jb_bool(&jb, ctx && ctx->models_dir);
    jb_raw(&jb, ","); jb_key(&jb, "keep_alive_s"); jb_int(&jb, ctx ? ctx->keep_alive_ns / 1000000000LL : 0);
    /* What a "model" the server does not serve gets: a 404 when the server
     * serves several (the client is choosing), else the primary model. */
    jb_raw(&jb, ","); jb_key(&jb, "unknown_model"); jb_str(&jb, ctx && ctx->models_on ? "404" : "primary");
    jb_raw(&jb, ","); jb_key(&jb, "memory_mb");
    jb_int(&jb, ctx && ctx->models_on ? (long long)(ctx->models.budget_bytes >> 20) : 0);
    jb_raw(&jb, ","); jb_key(&jb, "served"); served_models_config((ApiContext *)ctx, &jb);
    jb_raw(&jb, "}");
    /* --fit: the budget, the source, the plan and what its sensitivities
     * came from ("proxy": davros's estimate, labelled as such). */
    jb_raw(&jb, ","); jb_key(&jb, "fit");
    if (ctx && ctx->server_config.fit.on) {
        const struct ServerFitInfo *f = &ctx->server_config.fit;
        jb_raw(&jb, "{"); jb_key(&jb, "budget"); jb_str(&jb, f->budget);
        jb_raw(&jb, ","); jb_key(&jb, "target"); jb_str(&jb, f->target);
        jb_raw(&jb, ","); jb_key(&jb, "codes"); jb_str(&jb, f->codes);
        jb_raw(&jb, ","); jb_key(&jb, "calib"); jb_str(&jb, f->calib);
        jb_raw(&jb, ","); jb_key(&jb, "sensitivity"); jb_str(&jb, f->sensitivity);
        jb_raw(&jb, ","); jb_key(&jb, "approximate"); jb_bool(&jb, f->approximate);
        jb_raw(&jb, ","); jb_key(&jb, "source"); jb_str(&jb, f->source);
        jb_raw(&jb, ","); jb_key(&jb, "file"); jb_str(&jb, f->file);
        jb_raw(&jb, ","); jb_key(&jb, "cached"); jb_bool(&jb, f->cached);
        jb_raw(&jb, ","); jb_key(&jb, "plan"); jb_str(&jb, f->plan);
        jb_raw(&jb, ","); jb_key(&jb, "seconds"); jb_num(&jb, f->seconds);
        jb_raw(&jb, ","); jb_key(&jb, "cache_mb"); jb_int(&jb, f->cache_mb);
        jb_raw(&jb, "}");
    } else {
        jb_raw(&jb, "null");
    }
    jb_raw(&jb, ","); jb_key(&jb, "step_timeout_s");
    jb_int(&jb, ctx ? ctx->server_config.step_timeout_s : DAVROS_STEP_TIMEOUT_DEFAULT);
    jb_raw(&jb, ",");
    isolate_json(&jb, ctx);
    /* Phase 23 stage 2b: requests served at once, what was asked for, and
     * why fewer when the model or memory cannot do it. */
    jb_raw(&jb, ","); jb_key(&jb, "parallel"); jb_raw(&jb, "{");
    jb_key(&jb, "slots"); jb_int(&jb, ctx && ctx->parallel_slots > 0 ? ctx->parallel_slots : 1);
    jb_raw(&jb, ","); jb_key(&jb, "requested"); jb_int(&jb, ctx ? ctx->server_config.parallel : 1);
    jb_raw(&jb, ","); jb_key(&jb, "batch_tokens");
    jb_int(&jb, ctx ? ctx->server_config.parallel_batch : DAVROS_PARALLEL_BATCH_DEFAULT);
    jb_raw(&jb, ","); jb_key(&jb, "max_seqs"); jb_int(&jb, ctx ? ctx->server_config.max_seqs : 0);
    jb_raw(&jb, ","); jb_key(&jb, "prefill_budget");
    jb_int(&jb, ctx ? ctx->server_config.prefill_budget : 0);
    /* ROADMAP 3.7: prompt-lookup drafts, the default for requests (--spec)
     * and the tokens per step (--spec-tokens). */
    /* Why the batched engine drafts nothing whatever --spec says, or null. */
    const char *spec_no = ctx ? batch_core_spec_note(ctx->engine.core) : NULL;
    /* A hidden-state draft beside a GPU part: requests draft nothing unless
     * they ask, so spec is off and the note says how to ask. */
    static char ask[384];
    if (!spec_no && ctx && batch_core_drafts_on_request(ctx->engine.core)) {
        if (ctx->draft_on_part)
            snprintf(ask, sizeof(ask), "the DFlash draft runs on the device and drafts on "
                     "request (\"speculative\": true)");
        else
            snprintf(ask, sizeof(ask), "the %s draft drafts on request (\"speculative\": true); "
                     "it runs on the CPU, slower than no drafting beside a GPU%s%s",
                     batch_core_drafts_dflash(ctx->engine.core) ? "DFlash" : "MTP",
                     ctx->draft_why ? ": " : "", ctx->draft_why ? ctx->draft_why : "");
        spec_no = ask;
    }
    jb_raw(&jb, ","); jb_key(&jb, "spec");
    jb_str(&jb, spec_no ? "off"
                : ctx && ctx->spec_draft
                    ? (batch_core_drafts_mtp(ctx->engine.core) ? "mtp"
                       : batch_core_drafts_dflash(ctx->engine.core) ? "dflash" : "draft")
                    : ctx && ctx->server_config.spec_ngram ? "ngram" : "off");
    jb_raw(&jb, ","); jb_key(&jb, "spec_note"); jb_str(&jb, spec_no);
    jb_raw(&jb, ","); jb_key(&jb, "draft_model"); jb_str(&jb, ctx && ctx->spec_draft ? ctx->draft_name : NULL);
    jb_raw(&jb, ","); jb_key(&jb, "spec_tokens"); jb_int(&jb, ctx ? ctx->server_config.spec_tokens : 0);
    jb_raw(&jb, ","); jb_key(&jb, "draft_threads");   /* the draft's own pool, 0: none */
    jb_int(&jb, ctx && ctx->draft_tp ? ctx->draft_tp->num_threads : 0);
    jb_raw(&jb, ","); jb_key(&jb, "engines"); jb_int(&jb, ctx && ctx->xeng ? ctx->n_engines : 1);
    jb_raw(&jb, ","); jb_key(&jb, "engine_threads");   /* each engine's batch pool */
    jb_int(&jb, ctx && ctx->engine0_tp ? ctx->engine0_tp->num_threads : ctx && ctx->tp ? ctx->tp->num_threads : 1);
    jb_raw(&jb, ","); jb_key(&jb, "kv_budget_tokens"); jb_int(&jb, ctx ? ctx->parallel_kv_budget : 0);
    jb_raw(&jb, ","); jb_key(&jb, "kv_budget_tokens_total");   /* every engine's pool */
    jb_int(&jb, ctx ? ctx->parallel_kv_budget * (ctx->xeng ? ctx->n_engines : 1) : 0);
    jb_raw(&jb, ","); jb_key(&jb, "kv_block_tokens"); jb_int(&jb, ctx ? ctx->parallel_kv_block : 0);
    /* --admission in effect (ROADMAP 3.6); null without a batch core. */
    jb_raw(&jb, ","); jb_key(&jb, "admission");
    jb_str(&jb, !ctx || !ctx->engine.core ? NULL
                : batch_core_admission(ctx->engine.core) == BATCH_CORE_ADMIT_RESERVE ? "reserve"
                : "estimate");
    /* What --sliding-kv gave a sliding-window model's GPU part: "capacity" when it keeps two
     * kinds of block (no prompt is reused), "reuse" with one; null without such a part. */
    jb_raw(&jb, ","); jb_key(&jb, "sliding_kv");
    jb_str(&jb, !ctx || !ctx->cfg || ctx->cfg->swa_window <= 0 || !ctx->gpu_part ? NULL
                : dv_op_has(ctx->gpu_ops, kv_blocks_swa) &&
                  ctx->gpu_ops->kv_blocks_swa(ctx->gpu_part) > 0 ? "capacity" : "reuse");
    jb_raw(&jb, ","); jb_key(&jb, "kv_block_admit");
    jb_str(&jb, ctx && ctx->server_config.prompt_cache_admit_second ? "second" : "first");
    jb_raw(&jb, ","); jb_key(&jb, "max"); jb_int(&jb, DAVROS_PARALLEL_MAX);
    jb_raw(&jb, ","); jb_key(&jb, "batch_tokens_max"); jb_int(&jb, DAVROS_PARALLEL_BATCH_MAX);
    jb_raw(&jb, ","); jb_key(&jb, "note"); jb_str(&jb, ctx ? ctx->parallel_note : NULL);
    jb_raw(&jb, "}");
    /* --device: "cpu", or the GPU's name with the model on it. */
    /* Accelerator nodes the kernel exposes (libxtc xtc_accel_probe). */
    {
        xtc_accel_dev_t ad[16];
        int na = 0;
        (void)xtc_accel_probe(ad, 16, &na);
        jb_raw(&jb, ","); jb_key(&jb, "accel"); jb_raw(&jb, "[");
        for (int i = 0; i < na && i < 16; i++) {
            if (i) jb_raw(&jb, ",");
            jb_raw(&jb, "{"); jb_key(&jb, "kind"); jb_str(&jb, ad[i].kind == XTC_ACCEL_KIND_NPU ? "npu" : "gpu");
            jb_raw(&jb, ","); jb_key(&jb, "name"); jb_str(&jb, ad[i].name);
            jb_raw(&jb, ","); jb_key(&jb, "node"); jb_str(&jb, ad[i].node);
            jb_raw(&jb, ","); jb_key(&jb, "driver"); jb_str(&jb, ad[i].driver);
            jb_raw(&jb, "}");
        }
        jb_raw(&jb, "]");
    }
    jb_raw(&jb, ","); jb_key(&jb, "device"); jb_raw(&jb, "{");
    /* An encoder on the device has no parts (device_setup encoder_setup). */
    const int enc_gpu = ctx && ctx->enc_dev.enc;
    int gpu = ctx && (ctx->gpu_part || enc_gpu);
    jb_key(&jb, "kind"); jb_str(&jb, gpu ? ctx->gpu_ops->name : "cpu");
    jb_raw(&jb, ","); jb_key(&jb, "name"); jb_str(&jb, gpu ? ctx->gpu_name : NULL);
    jb_raw(&jb, ","); jb_key(&jb, "attention");
    jb_str(&jb, !gpu || enc_gpu ? NULL : ctx->gpu_ops->attention(ctx->gpu_part) == DV_ATTN_GQA ? "gqa" : "head");
    jb_raw(&jb, ","); jb_key(&jb, "gpu_layers"); jb_int(&jb, gpu ? ctx->gpu_layers : 0);
    /* The kernels gpu_part runs (a --device list's parts[] has each part's). */
    int gi = -1;
    for (int i = 0; ctx && ctx->gpu_part && i < ctx->n_parts; i++)
        if (ctx->parts[i] == ctx->gpu_part) gi = i;
    jb_raw(&jb, ","); jb_key(&jb, "kernels");
    if (gi >= 0) kernels_json(&jb, ctx->part_kernels[gi]);
    else jb_raw(&jb, "null");
    /* Whether every part applies a request's adapter and steering, and
     * why not (row 5-93): an object per feature, null with no parts. */
    for (int f = 0; f < 2; f++) {
        jb_raw(&jb, ","); jb_key(&jb, f ? "steering" : "lora");
        if (!ctx || ctx->n_parts == 0) {
            jb_raw(&jb, "null");
            continue;
        }
        const int on = (ctx->extras & (1u << f)) != 0;
        jb_raw(&jb, "{"); jb_key(&jb, "on"); jb_bool(&jb, on);
        jb_raw(&jb, ","); jb_key(&jb, "why"); jb_str(&jb, on ? NULL : ctx->extras_why[f]);
        jb_raw(&jb, "}");
    }
    /* The KV cache the GPU part holds (runtime.kv_type is the CPU's). */
    jb_raw(&jb, ","); jb_key(&jb, "kv_type");
    jb_str(&jb, ctx && ctx->gpu_part && ctx->n_parts > 0 ? ctx->part_kv[ctx->n_parts - 1] : NULL);
    /* --device openvino: the prefill device beside the CPU (null: none). */
    jb_raw(&jb, ","); jb_key(&jb, "prefill");
    if (ctx && ctx->prefill_part) {
        jb_raw(&jb, "{"); jb_key(&jb, "kind"); jb_str(&jb, ctx->prefill_ops->name);
        jb_raw(&jb, ","); jb_key(&jb, "name"); jb_str(&jb, ctx->prefill_name);
        jb_raw(&jb, ","); jb_key(&jb, "min_rows"); jb_int(&jb, ctx->prefill_min_rows);
        jb_raw(&jb, ","); jb_key(&jb, "max_rows"); jb_int(&jb, ctx->prefill_max_rows);
        /* The floor the batch core measured (row 5-47): min_rows until both
         * the device's chunk and the CPU's prompt step are timed. */
        jb_raw(&jb, ","); jb_key(&jb, "floor");
        jb_int(&jb, ctx->engine.core ? batch_core_prefill_floor(ctx->engine.core)
                                     : ctx->prefill_min_rows);
        /* --placement auto (row 5-48): whether the device may be turned
         * off, and whether it is (its chunk costs more than the CPU's). */
        jb_raw(&jb, ","); jb_key(&jb, "may_off"); jb_bool(&jb, ctx->prefill_may_off);
        jb_raw(&jb, ","); jb_key(&jb, "off");
        jb_bool(&jb, ctx->engine.core && batch_core_prefill_off(ctx->engine.core));
        /* --device-cache-mb as given; null: the module's default cap (32768 MiB for OpenVINO). */
        const long long cmb = dv_backend_device_cache_mb();
        jb_raw(&jb, ","); jb_key(&jb, "cache_mb");
        if (cmb >= 0) jb_int(&jb, cmb);
        else jb_raw(&jb, "null");
        jb_raw(&jb, "}");
    } else {
        jb_raw(&jb, "null");
    }
    jb_raw(&jb, "}");
    /* --placement (ROADMAP 5.4): how the devices share the model. mode
     * single (one device, or a split run one part after the other), layers
     * (the split as a two-group pipeline) or data (each device a whole
     * copy serving its own requests); devices in part order. */
    jb_raw(&jb, ","); jb_key(&jb, "placement"); jb_raw(&jb, "{");
    jb_key(&jb, "mode"); jb_str(&jb, gpu && ctx->placement ? ctx->placement : "single");
    jb_raw(&jb, ","); jb_key(&jb, "gpu_layers"); jb_int(&jb, gpu ? ctx->gpu_layers : 0);
    /* The MoE split (--cpu-moe, --n-cpu-moe, auto): the layers whose routed
     * experts run on the CPU beside the GPU part; 0 without it. */
    jb_raw(&jb, ","); jb_key(&jb, "moe_cpu_layers"); jb_int(&jb, ctx ? ctx->moe_split_n : 0);
    /* The rows from which its prompt steps stream the experts to the GPU
     * (0: never; the device's rule, which reads the GPU's host link: row
     * 5-278), and the count its default tokens a pass came from (the
     * model's, so a fast link does not shrink the pass; 0 when
     * --max-batched-tokens set it). The two differ on purpose. */
    const int split = ctx && ctx->moe_split_n > 0;
    jb_raw(&jb, ","); jb_key(&jb, "moe_stream_rows");
    jb_int(&jb, split && ctx->moe_split.stream_rows > 0 ? ctx->moe_split.stream_rows : 0);
    jb_raw(&jb, ","); jb_key(&jb, "moe_pass_basis"); jb_int(&jb, split ? ctx->moe_pass_basis : 0);
    /* Its cache of hot experts on the GPU (--moe-cache-mib), in MiB; 0: none. */
    jb_raw(&jb, ","); jb_key(&jb, "moe_cache_mib");
    jb_int(&jb, ctx ? (int)(ctx->moe_cache_bytes >> 20) : 0);
    /* What it is: "exact" (the uncached split's results), the [KNOWN]
     * departure of row 5-250 (Vulkan's), "refused (why)", or null when no
     * cache was asked. */
    jb_raw(&jb, ","); jb_key(&jb, "moe_cache");
    if (ctx && ctx->moe_cache_status) jb_str(&jb, ctx->moe_cache_status);
    else jb_raw(&jb, "null");
    jb_raw(&jb, ","); jb_key(&jb, "devices"); jb_raw(&jb, "[");
    if (!gpu) jb_str(&jb, "cpu0");
    if (enc_gpu) jb_str(&jb, "gpu0");
    for (int i = 0, k = 0; gpu && i < ctx->n_parts; i++) {
        char name[16];
        int cpu = strcmp(ctx->part_ops[i]->name, "cpu") == 0;
        if (cpu) snprintf(name, sizeof(name), "cpu0");
        else snprintf(name, sizeof(name), "gpu%d", ctx->multi_device ? k++ : 0);
        if (i) jb_raw(&jb, ",");
        jb_str(&jb, name);
    }
    jb_raw(&jb, "]");
    /* auto's decision for a model that fits (ROADMAP 3.18): the best of
     * its probe rounds, each comparison and the gain it had to beat. */
    if (ctx && ctx->auto_decided) {
        static const char *const mode[3] = { "gpu", "cpu", "data" };
        const PlacementChoice *c = &ctx->auto_choice;
        jb_raw(&jb, ","); jb_key(&jb, "auto"); jb_raw(&jb, "{");
        jb_key(&jb, "choice"); jb_str(&jb, mode[c->pick]);
        jb_raw(&jb, ","); jb_key(&jb, "cached"); jb_bool(&jb, ctx->auto_cached);
        jb_raw(&jb, ","); jb_key(&jb, "reprobe"); jb_bool(&jb, ctx->auto_reprobe);
        jb_raw(&jb, ","); jb_key(&jb, "probe_ms"); jb_num(&jb, ctx->auto_probe_ms);
        jb_raw(&jb, ","); jb_key(&jb, "rounds"); jb_int(&jb, c->rounds);
        jb_raw(&jb, ","); jb_key(&jb, "margin"); jb_num(&jb, PLACEMENT_DATA_MARGIN);
        jb_raw(&jb, ","); jb_key(&jb, "tok_per_s"); jb_raw(&jb, "{");
        for (int m = 0; m < 3; m++) {
            if (m) jb_raw(&jb, ",");
            jb_key(&jb, mode[m]); jb_num(&jb, c->tps[m]);
        }
        jb_raw(&jb, "},"); jb_key(&jb, "comparisons"); jb_raw(&jb, "[");
        /* The stable rule's two comparisons time decode steps; data's
         * second test (placement_pick_prompts) prompt rows. */
        const PlacementCmp *cmp[3] = { &c->cpu, &c->data, &c->prompt };
        static const char *const steps[3] = { "decode", "decode", "prompt" };
        int first = 1;
        for (int k = 0; k < 3; k++) {
            if (cmp[k]->a < 0) continue;
            if (!first) jb_raw(&jb, ",");
            first = 0;
            jb_raw(&jb, "{"); jb_key(&jb, "mode"); jb_str(&jb, mode[cmp[k]->a]);
            jb_raw(&jb, ","); jb_key(&jb, "steps"); jb_str(&jb, steps[k]);
            jb_raw(&jb, ","); jb_key(&jb, "against"); jb_str(&jb, mode[cmp[k]->b]);
            jb_raw(&jb, ","); jb_key(&jb, "gain"); jb_num(&jb, cmp[k]->gain);
            jb_raw(&jb, ","); jb_key(&jb, "spread"); jb_num(&jb, cmp[k]->spread);
            jb_raw(&jb, ","); jb_key(&jb, "needed"); jb_num(&jb, cmp[k]->need);
            jb_raw(&jb, ","); jb_key(&jb, "taken"); jb_bool(&jb, cmp[k]->won);
            jb_raw(&jb, ","); jb_key(&jb, "tie"); jb_bool(&jb, placement_tie(cmp[k]));
            jb_raw(&jb, "}");
        }
        jb_raw(&jb, "]}");
    }
    /* A --device list (ROADMAP 5.6): each part's device and layer range. */
    if (gpu && ctx->multi_device) {
        jb_raw(&jb, ","); jb_key(&jb, "parts"); jb_raw(&jb, "[");
        for (int i = 0; i < ctx->n_parts; i++) {
            int l1 = i == ctx->n_parts - 1 ? ctx->cfg->n_layers : ctx->part_l0[i + 1];
            if (i) jb_raw(&jb, ",");
            jb_raw(&jb, "{"); jb_key(&jb, "kind"); jb_str(&jb, ctx->part_ops[i]->name);
            jb_raw(&jb, ","); jb_key(&jb, "name");
            jb_str(&jb, ctx->part_ops[i]->device_name(ctx->part_dev[i]));
            jb_raw(&jb, ","); jb_key(&jb, "layers"); jb_int(&jb, l1 - ctx->part_l0[i]);
            jb_raw(&jb, ","); jb_key(&jb, "first_layer"); jb_int(&jb, ctx->part_l0[i]);
            jb_raw(&jb, ","); jb_key(&jb, "tensor_parallel");
            jb_int(&jb, ctx->part_tp[i] > 1 ? ctx->part_tp[i] : 1);
            jb_raw(&jb, ","); jb_key(&jb, "kv_type"); jb_str(&jb, ctx->part_kv[i]);
            jb_raw(&jb, ","); jb_key(&jb, "kernels"); kernels_json(&jb, ctx->part_kernels[i]);
            /* What the part applies of a request's adapter and steering. */
            jb_raw(&jb, ","); jb_key(&jb, "lora");
            jb_bool(&jb, (ctx->part_extras[i] & DV_STEP_LORA) != 0);
            jb_raw(&jb, ","); jb_key(&jb, "steering");
            jb_bool(&jb, (ctx->part_extras[i] & DV_STEP_STEER) != 0);
            /* Every GPU of the part, the first being "name". */
            jb_raw(&jb, ","); jb_key(&jb, "devices"); jb_raw(&jb, "[");
            for (int r = 0; r < (ctx->part_tp[i] > 1 ? ctx->part_tp[i] : 1); r++) {
                if (r) jb_raw(&jb, ",");
                jb_str(&jb, ctx->part_ops[i]->device_name(r == 0 ? ctx->part_dev[i]
                                                                 : ctx->part_tp_dev[i][r - 1]));
            }
            jb_raw(&jb, "]");
            jb_raw(&jb, "}");
        }
        jb_raw(&jb, "]");
        /* The pipeline's groups (layers mode; 1: the parts in turn). */
        int groups = ctx->engine.core ? batch_core_groups(ctx->engine.core) : 0;
        jb_raw(&jb, ","); jb_key(&jb, "groups"); jb_int(&jb, groups);
    }
    jb_raw(&jb, "}");
    /* Recurrent linear-attention state cannot resume from a partial prefix. */
    jb_raw(&jb, ","); jb_key(&jb, "prompt_cache");
    jb_bool(&jb, !(ctx && moe_is_recurrent(ctx->moe_cfg)));
    jb_raw(&jb, ","); jb_key(&jb, "prompt_store");
    jb_bool(&jb, ctx && ctx->server_config.prompt_cache_mb > 0 &&
                 (!ctx->moe_cfg || prompt_store_supported(ctx->moe_cfg)) &&
                 !(ctx->run_state && ctx->run_state->kv_type != KV_TYPE_F32));
    /* --kv-disk-dir / --kv-disk-mb: checkpoints on disk (the path stays server-side). */
    jb_raw(&jb, ","); jb_key(&jb, "kv_disk"); jb_bool(&jb, ctx && kvstore_enabled(&ctx->kv_store));
    jb_raw(&jb, ","); jb_key(&jb, "kv_disk_mb");
    jb_int(&jb, ctx && kvstore_enabled(&ctx->kv_store) ? (long long)(ctx->kv_store.budget >> 20) : 0);
    jb_raw(&jb, ","); jb_key(&jb, "metrics"); jb_bool(&jb, ctx && ctx->server_config.metrics.enabled);
    jb_raw(&jb, ","); jb_key(&jb, "otlp_endpoint");
    jb_str(&jb, ctx ? ctx->server_config.otlp_endpoint : NULL);
    jb_raw(&jb, ","); jb_key(&jb, "system_prompt"); jb_bool(&jb, ctx && ctx->tok && ctx->tok->chat_template != NULL);
    jb_raw(&jb, ","); jb_key(&jb, "request_chat_template");
    jb_bool(&jb, ctx && ctx->server_config.allow_request_template);
    jb_raw(&jb, "}");
    /* The active chat template, so the web UI can show it and offer an
     * edited copy as a per-request "chat_template" override. */
    jb_raw(&jb, ","); jb_key(&jb, "chat_template"); jb_raw(&jb, "{");
    jb_key(&jb, "source");
    jb_str(&jb, ctx && ctx->server_config.chat_template_source ? ctx->server_config.chat_template_source
                : (ctx && ctx->tok && ctx->tok->chat_template ? "gguf" : "none"));
    jb_raw(&jb, ","); jb_key(&jb, "text");
    jb_str(&jb, ctx && ctx->tok && ctx->tok->chat_template ? ctx->tok->chat_template : "");
    jb_raw(&jb, ","); jb_key(&jb, "request_override");
    jb_bool(&jb, ctx && ctx->server_config.allow_request_template);
    jb_raw(&jb, ","); jb_key(&jb, "max_bytes"); jb_int(&jb, CHAT_MAX_TEMPLATE);
    jb_raw(&jb, "}");
    /* Phase 40.3: where each default came from, and whether the UI may save. */
    jb_raw(&jb, ","); api_config_sources_json(&jb, ctx);
    jb_raw(&jb, "}");
    return jb_finish(&jb);
}

char *api_prompt_cache_json(const ApiContext *ctx) {
    const PromptStore *ps = ctx ? &ctx->prompt_store : NULL;
    /* Snapshots copy F32 KV rows: unavailable for SSM/MLA/hybrid models and
     * with --kv-type i8 (the live prefix cache still applies). */
    int supported = (!(ctx && ctx->moe_cfg) || prompt_store_supported(ctx->moe_cfg)) &&
                    !(ctx && ctx->run_state && ctx->run_state->kv_type != KV_TYPE_F32);
    size_t budget = ctx ? (size_t)(ctx->server_config.prompt_cache_mb > 0
                                   ? ctx->server_config.prompt_cache_mb : 0) * 1024u * 1024u : 0;
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{"); jb_key(&jb, "enabled");   jb_bool(&jb, budget > 0 && supported);
    jb_raw(&jb, ","); jb_key(&jb, "supported"); jb_bool(&jb, supported);
    jb_raw(&jb, ","); jb_key(&jb, "entries");   jb_int(&jb, ps ? ps->n : 0);
    jb_raw(&jb, ","); jb_key(&jb, "bytes_used"); jb_int(&jb, ps ? (long long)ps->bytes_used : 0);
    jb_raw(&jb, ","); jb_key(&jb, "budget_bytes"); jb_int(&jb, (long long)budget);
    jb_raw(&jb, ","); jb_key(&jb, "hits");      jb_int(&jb, ps ? (long long)ps->hits : 0);
    jb_raw(&jb, ","); jb_key(&jb, "misses");    jb_int(&jb, ps ? (long long)ps->misses : 0);
    jb_raw(&jb, ","); jb_key(&jb, "evictions"); jb_int(&jb, ps ? (long long)ps->evictions : 0);
    jb_raw(&jb, ","); jb_key(&jb, "live_tokens"); jb_int(&jb, ctx ? ctx->prefix_cache.n : 0);
    /* ROADMAP 3.15: the disk KV checkpoints (--kv-disk-dir). */
    const KvStore *k = ctx ? &ctx->kv_store : NULL;
    int on = k && kvstore_enabled(k);
    jb_raw(&jb, ","); jb_key(&jb, "disk"); jb_raw(&jb, "{");
    jb_key(&jb, "enabled"); jb_bool(&jb, on);
    jb_raw(&jb, ","); jb_key(&jb, "entries"); jb_int(&jb, on ? atomic_load(&k->entries) : 0);
    jb_raw(&jb, ","); jb_key(&jb, "bytes_used"); jb_int(&jb, on ? atomic_load(&k->bytes) : 0);
    jb_raw(&jb, ","); jb_key(&jb, "budget_bytes"); jb_int(&jb, on ? (long long)k->budget : 0);
    jb_raw(&jb, ","); jb_key(&jb, "writes"); jb_int(&jb, on ? atomic_load(&k->puts) : 0);
    jb_raw(&jb, ","); jb_key(&jb, "write_drops"); jb_int(&jb, on ? atomic_load(&k->put_drops) : 0);
    jb_raw(&jb, ","); jb_key(&jb, "demote_missed");
    jb_int(&jb, on ? atomic_load(&k->demote_missed) : 0);
    jb_raw(&jb, ","); jb_key(&jb, "loads"); jb_int(&jb, on ? atomic_load(&k->loads) : 0);
    jb_raw(&jb, ","); jb_key(&jb, "loaded_tokens"); jb_int(&jb, on ? atomic_load(&k->load_tokens) : 0);
    jb_raw(&jb, ","); jb_key(&jb, "evictions"); jb_int(&jb, on ? atomic_load(&k->evictions) : 0);
    jb_raw(&jb, ","); jb_key(&jb, "corrupt_removed"); jb_int(&jb, on ? atomic_load(&k->corrupt) : 0);
    jb_raw(&jb, "}}");
    return jb_finish(&jb);
}
