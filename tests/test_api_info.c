/*
 * tests/test_api_info.c — GET /v1/models + GET /v1/config bodies and the
 * watermark detect endpoint, built from an ApiContext without sockets.
 */
#include "test_harness.h"
#include "api/api_info.h"
#include "api/watermark_endpoint.h"
#include "api/server_config.h"
#include "api/api_server.h"
#include "backend/backend.h"

#include <stdio.h>

static void make_ctx(ApiContext *ctx, Config *cfg) {
    memset(ctx, 0, sizeof(*ctx));
    memset(cfg, 0, sizeof(*cfg));
    cfg->seq_len = 2048;
    cfg->vocab_size = 32000;
    cfg->n_layers = 4;
    ctx->cfg = cfg;
    server_config_init(&ctx->server_config);
}

/* The FNV-1a parts_kv_key hashed on master before the CPU part's kv_read
 * order changed: the old KvKey.dev of a CPU part's checkpoint. */
static unsigned long long old_parts_key(const ApiContext *ctx) {
    unsigned long long h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < ctx->n_parts; i++) {
        char drv[256] = "", id[640];
        dv_device_driver(ctx->part_ops[i], ctx->part_dev[i], drv, sizeof(drv));
        snprintf(id, sizeof(id), "%s|%s|%s|%d|%s;", ctx->part_ops[i]->name,
                 ctx->part_ops[i]->device_name(ctx->part_dev[i]), drv, ctx->part_l0[i],
                 ctx->part_kv[i]);
        for (const char *c = id; *c; c++) h = (h ^ (unsigned char)*c) * 0x100000001b3ULL;
    }
    return h ? h : 1;
}

static const char *fake_name(const DvDevice *d) { (void)d; return "Fake GPU"; }
static DvAttention fake_attention(const DvPart *p) { (void)p; return DV_ATTN_HEAD; }

/* A CPU part's KvKey.dev changed with its kv_read order (2026-12-10), so a
 * --kv-disk-dir checkpoint it wrote before is never matched, and so did a
 * CUDA part's when its checkpoints stopped holding the prompt's last row; a
 * Vulkan part and a MoE split's keep their key and their checkpoints. */
static void test_parts_kv_key(void) {
    ApiContext ctx; Config cfg;
    make_ctx(&ctx, &cfg);
    const DvBackendOps *cpu = dv_backend_cpu();
    static DvBackendOps gpu;
    gpu.size = sizeof(gpu);
    gpu.abi = DV_BACKEND_ABI;
    gpu.name = "vulkan";
    gpu.device_name = fake_name;
    char err[128];
    DvDevice *d = cpu->open(0, err, sizeof(err));
    ctx.n_parts = 2;
    ctx.part_ops[0] = cpu; ctx.part_dev[0] = d; ctx.part_l0[0] = 0; ctx.part_kv[0] = "f32";
    ctx.part_ops[1] = &gpu; ctx.part_dev[1] = NULL; ctx.part_l0[1] = 2; ctx.part_kv[1] = "f16";
    TEST_ASSERT(d && api_parts_kv_key(&ctx) != old_parts_key(&ctx),
                "a CPU part's KV key is not the one its old-order checkpoints carry");
    ctx.n_parts = 1;
    ctx.part_ops[0] = &gpu; ctx.part_dev[0] = NULL; ctx.part_kv[0] = "f16";
    TEST_ASSERT(api_parts_kv_key(&ctx) == old_parts_key(&ctx),
                "a Vulkan part keeps its KV key (its checkpoints still load)");
    gpu.name = "cuda";
    TEST_ASSERT(api_parts_kv_key(&ctx) != old_parts_key(&ctx),
                "a CUDA part's KV key is not the one its checkpoints with a last row carry");
    ctx.moe_split_n = 1;
    TEST_ASSERT(api_parts_kv_key(&ctx) == old_parts_key(&ctx),
                "a MoE split's CUDA part keeps its KV key, apart from the whole model's");
    if (d) cpu->close(d);
    server_config_free(&ctx.server_config);
}

static void test_models_reports_metadata(void) {
    ApiContext ctx; Config cfg;
    make_ctx(&ctx, &cfg);
    ctx.server_config.model_id = strdup("tiny.gguf");
    char *j = api_models_json(&ctx);
    TEST_ASSERT(j != NULL, "json built");
    TEST_ASSERT(strstr(j, "\"id\":\"tiny.gguf\"") != NULL, "model id from server config");
    TEST_ASSERT(strstr(j, "\"vision\":false") != NULL, "vision flag present");
    TEST_ASSERT(strstr(j, "\"context_length\":2048") != NULL, "context length");
    TEST_ASSERT(strstr(j, "\"chat_format\":\"chatml\"") != NULL, "no tokenizer -> chatml format");
    TEST_ASSERT(strstr(j, "\"recurrent\":false") != NULL, "dense is not recurrent");
    free(j);
    ctx.server_config.vision_path = strdup("v.bin");
    ctx.server_config.proj_path = strdup("p.bin");
    j = api_models_json(&ctx);
    TEST_ASSERT(strstr(j, "\"vision\":true") != NULL, "vision true when configured");
    free(j);
    server_config_free(&ctx.server_config);
}

static void test_config_reflects_defaults_and_limits(void) {
    ApiContext ctx; Config cfg;
    make_ctx(&ctx, &cfg);
    ctx.server_config.gen_defaults.max_tokens = 4096;           /* > limit: clamped */
    ctx.server_config.gen_defaults.sampler.temperature = 0.25f;
    ctx.server_config.gen_defaults.sampler.top_k = 33;
    ctx.server_config.gen_defaults.system_prompt = "Say \"hi\"";
    ctx.server_config.gen_defaults.stop[0] = "###";
    ctx.server_config.gen_defaults.n_stop = 1;
    ctx.server_config.max_tokens_limit = 1000;
    ctx.server_config.ui_title = strdup("acme-zero");
    char *j = api_config_json(&ctx);
    TEST_ASSERT(j != NULL, "json built");
    TEST_ASSERT(strstr(j, "\"title\":\"acme-zero\"") != NULL, "ui title");
    /* "acme" has letters the block font lacks -> text fallback, no ascii art. */
    TEST_ASSERT(strstr(j, "\"logo\":\"text\"") != NULL && strstr(j, "\"logo_ascii\":null") != NULL,
                "unspellable title falls back to text logo");
    TEST_ASSERT(strstr(j, "\"max_tokens\":1000") != NULL, "default clamped to limit");
    TEST_ASSERT(strstr(j, "\"temperature\":0.25") != NULL, "temperature default");
    TEST_ASSERT(strstr(j, "\"top_k\":33") != NULL, "top_k default");
    TEST_ASSERT(strstr(j, "\"system_prompt\":\"Say \\\"hi\\\"\"") != NULL, "escaped system prompt");
    TEST_ASSERT(strstr(j, "\"stop\":[\"###\"]") != NULL, "stop list");
    TEST_ASSERT(strstr(j, "\"cache_prompt\":true") != NULL, "prompt cache on by default");
    TEST_ASSERT(strstr(j, "\"max_tokens\":{\"min\":1,\"max\":1000") != NULL, "max_tokens range");
    TEST_ASSERT(strstr(j, "\"top_k\":{\"min\":0,\"max\":32000") != NULL, "top_k range = vocab");
    TEST_ASSERT_EQ(api_max_tokens_limit(&ctx), 1000, "explicit limit");
    TEST_ASSERT(strstr(j, "\"parallel\":{\"slots\":1,\"requested\":1,\"batch_tokens\":128") != NULL,
                "parallel: sequential by default, batch size published");
    TEST_ASSERT(strstr(j, "\"device\":{\"kind\":\"cpu\",\"name\":null,\"attention\":null,"
                          "\"gpu_layers\":0,\"kernels\":null,\"lora\":null,\"steering\":null,"
                          "\"kv_type\":null,\"prefill\":null}") != NULL,
                "device: cpu by default");
    TEST_ASSERT(strstr(j, "\"placement\":{\"mode\":\"single\",\"gpu_layers\":0,"
                          "\"moe_cpu_layers\":0,\"moe_stream_rows\":0,\"moe_pass_basis\":0,"
                          "\"moe_cache_mib\":0,\"moe_cache\":null,"
                          "\"devices\":[\"cpu0\"]}") != NULL,
                "placement: single on cpu0 by default");
    TEST_ASSERT(strstr(j, "\"accel\":[") != NULL, "accel: libxtc's accelerator nodes listed");
    ctx.server_config.parallel = 4;
    ctx.parallel_slots = 1;
    ctx.parallel_note = "this model architecture runs one request at a time";
    char *jp = api_config_json(&ctx);
    TEST_ASSERT(jp && strstr(jp, "\"slots\":1,\"requested\":4") &&
                strstr(jp, "\"note\":\"this model architecture runs one request at a time\""),
                "parallel fallback: requested vs actual slots and the reason");
    free(jp);
    /* auto's decision (ROADMAP 3.18): the choice, cache state, medians and
     * each comparison with the gain it needed. */
    ctx.auto_decided = 1;
    ctx.auto_cached = 1;
    ctx.auto_choice.pick = PLACEMENT_CPU;
    ctx.auto_choice.rounds = 3;
    ctx.auto_choice.tps[PLACEMENT_GPU] = 62; ctx.auto_choice.tps[PLACEMENT_CPU] = 138;
    ctx.auto_choice.tps[PLACEMENT_DATA] = 120;
    PlacementCmp cpu = { PLACEMENT_CPU, PLACEMENT_GPU, 1.25, 0.5, 0.6, 1 }, none = { -1, -1, 0, 0, 0, 0 };
    ctx.auto_choice.cpu = cpu;
    ctx.auto_choice.data = none;
    ctx.auto_choice.prompt = none;
    char *ja = api_config_json(&ctx);
    TEST_ASSERT(ja && strstr(ja, "\"auto\":{\"choice\":\"cpu\",\"cached\":true,\"reprobe\":false,\"probe_ms\":0,\"rounds\":3,"
                                 "\"margin\":0.1,\"tok_per_s\":{\"gpu\":62,\"cpu\":138,\"data\":120},"
                                 "\"comparisons\":[{\"mode\":\"cpu\",\"steps\":\"decode\","
                                 "\"against\":\"gpu\",\"gain\":1.25,"
                                 "\"spread\":0.5,\"needed\":0.6,\"taken\":true,\"tie\":false}]}"),
                "placement.auto: the decision, its medians and the comparison made");
    free(ja);
    free(ctx.server_config.ui_title);
    ctx.server_config.ui_title = strdup("davros");
    char *jl = api_config_json(&ctx);
    TEST_ASSERT(jl && strstr(jl, "\"logo\":\"ascii\"") && strstr(jl, "\"logo_ascii\":\"####   ###  #   #"),
                "default title -> ascii wordmark");
    free(jl);
    ctx.server_config.ui_logo = 1;
    jl = api_config_json(&ctx);
    TEST_ASSERT(jl && strstr(jl, "\"logo\":\"text\""), "--ui-logo text");
    free(jl);
    ctx.server_config.ui_logo = 0;
    ctx.server_config.max_tokens_limit = 0;
    TEST_ASSERT_EQ(api_max_tokens_limit(&ctx), 2048, "falls back to context length");
    free(j);
    server_config_free(&ctx.server_config);
}

static void test_prompt_cache_json(void) {
    ApiContext ctx; Config cfg;
    make_ctx(&ctx, &cfg);
    ctx.server_config.prompt_cache_mb = 8;
    char *j = api_prompt_cache_json(&ctx);
    TEST_ASSERT(j && strstr(j, "\"enabled\":true") && strstr(j, "\"budget_bytes\":8388608"), "budget reported");
    TEST_ASSERT(strstr(j, "\"entries\":0") != NULL, "empty store");
    free(j);
    ctx.server_config.prompt_cache_mb = 0;
    j = api_prompt_cache_json(&ctx);
    TEST_ASSERT(strstr(j, "\"enabled\":false") != NULL, "0 MB = disabled");
    free(j);
    server_config_free(&ctx.server_config);
}

static void test_config_mcts(void) {
    ApiContext ctx; Config cfg;
    make_ctx(&ctx, &cfg);
    char *j = api_config_json(&ctx);
    TEST_ASSERT(j && strstr(j, "\"mcts\":{\"simulations\":0,\"expand\":3") != NULL, "defaults.mcts published");
    TEST_ASSERT(strstr(j, "\"mcts_simulations\":{\"min\":0,\"max\":64") != NULL, "simulations range = --mcts-max");
    TEST_ASSERT(strstr(j, "\"mcts\":true") != NULL && strstr(j, "\"prm\":null") != NULL,
                "feature on, no judge");
    free(j);
    ctx.server_config.mcts_max = 0;
    j = api_config_json(&ctx);
    TEST_ASSERT(j && strstr(j, "\"mcts\":false") != NULL, "--mcts-max 0 -> feature off");
    free(j);
    server_config_free(&ctx.server_config);
}

static void test_config_chat_template(void) {
    ApiContext ctx; Config cfg;
    make_ctx(&ctx, &cfg);
    Tokenizer tok; memset(&tok, 0, sizeof(tok));
    tok.chat_template = (char *)"{{ bos_token }}User: \"q\"";
    ctx.tok = &tok;
    ctx.server_config.chat_template_source = "file";
    char *j = api_config_json(&ctx);
    TEST_ASSERT(j && strstr(j, "\"request_chat_template\":true") != NULL, "override allowed by default");
    TEST_ASSERT(strstr(j, "\"source\":\"file\"") != NULL, "template source published");
    TEST_ASSERT(strstr(j, "\"text\":\"{{ bos_token }}User: \\\"q\\\"\"") != NULL, "template text JSON-escaped");
    TEST_ASSERT(strstr(j, "\"max_bytes\":65536") != NULL, "size cap published");
    free(j);
    ctx.server_config.allow_request_template = 0;
    j = api_config_json(&ctx);
    TEST_ASSERT(j && strstr(j, "\"request_override\":false") != NULL, "--no-request-template published");
    free(j);
    server_config_free(&ctx.server_config);
}

static void test_watermark_endpoint_errors(void) {
    ApiContext ctx; Config cfg;
    make_ctx(&ctx, &cfg);
    int status = 0;
    char *j = api_watermark_detect(&ctx, "{\"text\":\"x\"}", &status);
    TEST_ASSERT_EQ(status, 500, "no tokenizer -> 500");
    free(j);
    Tokenizer tok; memset(&tok, 0, sizeof(tok));
    ctx.tok = &tok;
    j = api_watermark_detect(&ctx, "{\"nope\":1}", &status);
    TEST_ASSERT_EQ(status, 400, "missing text -> 400");
    TEST_ASSERT(j && strstr(j, "error") != NULL, "error body");
    free(j);
    server_config_free(&ctx.server_config);
}

/* Row 3-131: /v1/config says which kernels each part runs, as the module's
 * part_kernels line made a JSON object (device.kernels for the GPU part,
 * parts[i].kernels in a list), and "unknown" for a module without the op. */
static void fake_kernels(const DvPart *p, char *buf, size_t cap) {
    (void)p;
    snprintf(buf, cap, "coopmat=off:DAVROS_VK_NO_COOPMAT prompt_q8_0=q8_cm+q8mm");
}

/* A part that keeps sliding-window layers in blocks of their own (row 5-274). */
static int fake_blocks_swa(const DvPart *p) {
    (void)p;
    return 228;
}

static unsigned fake_extras(const DvPart *p, const char *why[2]) {
    (void)p;
    (void)why;
    return DV_STEP_LORA | DV_STEP_STEER;
}

static void test_config_part_kernels(void) {
    ApiContext ctx; Config cfg;
    make_ctx(&ctx, &cfg);
    static DvBackendOps gpu, old;
    gpu.size = sizeof(gpu);
    gpu.abi = DV_BACKEND_ABI;
    gpu.name = "vulkan";
    gpu.device_name = fake_name;
    gpu.attention = fake_attention;
    gpu.part_kernels = fake_kernels;
    gpu.step_extras = fake_extras;
    old = gpu;
    old.size = (uint32_t)offsetof(DvBackendOps, part_kernels);   /* a module of ABI 26 */
    old.abi = DV_ABI_HOST_FFN_ROUTE;
    static int part_a, part_b;
    ctx.n_parts = 2;
    ctx.multi_device = 1;
    ctx.part_ops[0] = &old; ctx.parts[0] = (DvPart *)(void *)&part_a; ctx.part_l0[0] = 0;
    ctx.part_ops[1] = &gpu; ctx.parts[1] = (DvPart *)(void *)&part_b; ctx.part_l0[1] = 2;
    ctx.part_tp[0] = ctx.part_tp[1] = 1;
    ctx.gpu_ops = &gpu;
    ctx.gpu_part = ctx.parts[1];
    for (int i = 0; i < 2; i++)
        dv_part_kernels(ctx.part_ops[i], ctx.parts[i], ctx.part_kernels[i],
                        sizeof(ctx.part_kernels[i]));
    TEST_ASSERT(ctx.part_kernels[0][0] == '\0', "a module of ABI 26 has no part_kernels: empty");
    /* Row 5-93: what each part applies of a request's adapter and steering (device_setup's
     * extras check); the older module applies neither, so the model takes neither. */
    const char *why[2];
    ctx.extras = DV_STEP_LORA | DV_STEP_STEER;
    for (int i = 0; i < 2; i++) {
        ctx.part_extras[i] = dv_part_step_extras(ctx.part_ops[i], ctx.parts[i], why);
        if (!(ctx.part_extras[i] & DV_STEP_LORA)) ctx.extras_why[0] = why[0];
        if (!(ctx.part_extras[i] & DV_STEP_STEER)) ctx.extras_why[1] = why[1];
        ctx.extras &= ctx.part_extras[i];
    }
    TEST_ASSERT(ctx.part_extras[0] == 0 && ctx.part_extras[1] == (DV_STEP_LORA | DV_STEP_STEER),
                "step_extras: none for a module without the op, both for the GPU part");
    char *j = api_config_json(&ctx);
    TEST_ASSERT(j != NULL, "json built");
    const char *obj = "\"kernels\":{\"coopmat\":\"off:DAVROS_VK_NO_COOPMAT\","
                      "\"prompt_q8_0\":\"q8_cm+q8mm\"}";
    const char *dev = j ? strstr(j, "\"device\":{\"kind\":\"vulkan\"") : NULL;
    const char *dk = dev ? strstr(dev, obj) : NULL;
    TEST_ASSERT(dk && dk < strstr(dev, "\"placement\""),
                "device.kernels is the GPU part's line as an object");
    const char *parts = j ? strstr(j, "\"parts\":[") : NULL;
    const char *unk = parts ? strstr(parts, "\"kernels\":\"unknown\"") : NULL;
    TEST_ASSERT(unk != NULL, "parts[0].kernels: unknown for the older module");
    TEST_ASSERT(unk && strstr(unk, obj) != NULL, "parts[1].kernels: its line as an object");
    TEST_ASSERT(dev && strstr(dev, "\"lora\":{\"on\":false,\"why\":\"LoRA adapters do not run on "
                                   "this backend's parts\"}") != NULL,
                "device.lora: off, with the reason of the part that lacks it");
    TEST_ASSERT(dev && strstr(dev, "\"steering\":{\"on\":false,") != NULL, "device.steering: off");
    TEST_ASSERT(unk && strstr(unk, "\"lora\":false,\"steering\":false") != NULL &&
                    strstr(unk, "\"lora\":true,\"steering\":true") != NULL,
                "parts[i].lora and steering: what each part applies");
    TEST_ASSERT(j && strstr(j, "\"sliding_kv\":null") != NULL,
                "parallel.sliding_kv: null for a model without sliding-window layers");
    free(j);
    /* --sliding-kv as it is in force: reuse with one kind of block, capacity with two. */
    cfg.swa_window = 1024;
    j = api_config_json(&ctx);
    TEST_ASSERT(j && strstr(j, "\"sliding_kv\":\"reuse\"") != NULL,
                "parallel.sliding_kv: reuse for a part with one kind of block");
    free(j);
    gpu.kv_blocks_swa = fake_blocks_swa;
    j = api_config_json(&ctx);
    TEST_ASSERT(j && strstr(j, "\"sliding_kv\":\"capacity\"") != NULL,
                "parallel.sliding_kv: capacity for a part with sliding blocks");
    free(j);
    gpu.kv_blocks_swa = NULL;
    server_config_free(&ctx.server_config);
}

int main(void) {
    printf("=== API Info Tests ===\n");
    RUN_TEST(test_models_reports_metadata);
    RUN_TEST(test_config_reflects_defaults_and_limits);
    RUN_TEST(test_prompt_cache_json);
    RUN_TEST(test_watermark_endpoint_errors);
    RUN_TEST(test_config_chat_template);
    RUN_TEST(test_config_mcts);
    RUN_TEST(test_parts_kv_key);
    RUN_TEST(test_config_part_kernels);
    TEST_SUMMARY();
}
