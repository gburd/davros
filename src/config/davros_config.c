/*
 * config/davros_config.c — see config/davros_config.h.
 */
#include "config/davros_config.h"
#include "core/platform.h"
#include "reasoning/best_of.h"     /* BEST_OF_N_MAX, shared with parse_args */
#include "api/server_config.h"   /* DAVROS_PARALLEL_* bounds shared with parse_args */
#include "distributed/dist_plan.h" /* DIST_RETRY_S_MAX */
#include "backend/backend.h"       /* DV_TP_MAX */
#include "runtime/file_io.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ── schema ───────────────────────────────────────────────────────────────
 * Settings worth persisting; each key is the CLI flag without "--", so the
 * value is validated again by parse_args at startup. Per-run inputs
 * (--prompt, --image, --perplexity ...) are deliberately absent. Keep this
 * table in sync with args.c (engineering-rules DoD #6). */
static const DavrosCfgKey g_schema[] = {
    /* model */
    { "model",           DAVROS_CFG_STRING, "model", "Default model file (.gguf)", NULL, 0, 0, 0 },
    { "tokenizer",       DAVROS_CFG_STRING, "model", "Tokenizer file for non-GGUF models", NULL, 0, 0, 0 },
    { "chat-template-file", DAVROS_CFG_STRING, "model", "Jinja chat template that replaces the model's own", NULL, 0, 0, 0 },
    { "chat-format",     DAVROS_CFG_STRING, "model", "Prompt format for models without a chat template", NULL, 0, 0, 0 },
    { "control-vector",  DAVROS_CFG_LIST,   "model", "Control vector GGUF files added after their layers (scale 1)", NULL, 0, 0, 0 },
    { "control-vector-scaled", DAVROS_CFG_LIST, "model", "Control vectors as FILE:SCALE", NULL, 0, 0, 0 },
    { "lora",            DAVROS_CFG_LIST,   "model", "LoRA adapters: a path every request runs, or name=path (the server loads each; requests pick one)", NULL, 0, 0, 0 },
    { "serve-model",     DAVROS_CFG_LIST,   "model",
      "Models served beside model, as name=path[,draft=path][,device=D][,ngl=N][,placement=M]"
      "[,ctx_size=N] (a request's model field picks one; device=: its own --device, default "
      "the CPU; ctx_size=: its context, default ctx-size, else auto)",
      NULL, 0, 0, 0 },
    { "models-dir",      DAVROS_CFG_STRING, "model", "Directory of GGUF models and Hugging Face model directories loaded by name on first request and by POST /v1/models/load", NULL, 0, 0, 0 },
    { "keep-alive",      DAVROS_CFG_INT,    "model", "Seconds an idle run-time model stays loaded (0 = never unload)", NULL, 0, 100000000, 0 },
    { "models-memory-mb", DAVROS_CFG_INT,   "model", "Memory for served models together, MiB (0 = free RAM at start)", NULL, 0, 100000000, 0 },
    { "lora-dir",        DAVROS_CFG_STRING, "model", "Directory POST /v1/lora/load reads adapters from (unset: run-time loads refused)", NULL, 0, 0, 0 },
    { "lora-max",        DAVROS_CFG_INT,    "model", "LoRA adapters loaded at once, startup and run time together (default 32)", NULL, 1, 1024, 0 },
    { "fit",             DAVROS_CFG_STRING, "model", "Quantize a high-precision model at load to fit: auto or a size (6GB)", NULL, 0, 0, 0 },
    { "fit-target",      DAVROS_CFG_STRING, "model", "What the fit budget counts", "ram|vram|disk", 0, 0, 0 },
    { "fit-cache",       DAVROS_CFG_STRING, "model", "Directory for fitted models", NULL, 0, 0, 0 },
    { "fit-cache-mb",    DAVROS_CFG_INT,    "model", "MiB the fitted files may take (default 4x the source)", NULL, 1, 16777216, 0 },
    { "fit-sens",        DAVROS_CFG_STRING, "model", "LookAtMyQuant measurement file(s) for the fit", NULL, 0, 0, 0 },
    { "fit-imatrix",     DAVROS_CFG_STRING, "model", "Importance matrix for the fit", NULL, 0, 0, 0 },
    { "fit-codes",       DAVROS_CFG_STRING, "model", "Types the fit chooses from", "kquant|trellis|all", 0, 0, 0 },
    { "fit-calib",       DAVROS_CFG_STRING, "model", "Text the fit's trellis tensors are encoded on (block LDLQ)", NULL, 0, 0, 0 },
    { "draft-model",     DAVROS_CFG_STRING, "model",
      "Draft model for speculative decoding (for Qwen4 also its MTP block file, mtp-*.gguf)", NULL,
      0, 0, 0 },
    { "draft-threads",   DAVROS_CFG_INT,    "model",
      "Threads of the draft model's own pool beside a CPU part (0: no draft there)", NULL, 0, 256,
      0 },
    { "spec-length",     DAVROS_CFG_INT,    "model", "Draft tokens per speculative step", NULL, 1, SPEC_TOKENS_MAX, 0 },
    /* hardware */
    { "threads",         DAVROS_CFG_INT,    "hardware", "Worker threads (0 = auto)", NULL, 0, 1024, 0 },
    { "simd",            DAVROS_CFG_STRING, "hardware", "SIMD backend", "auto|avx2|avx512f|vnni|scalar", 0, 0, 0 },
    { "classifier",      DAVROS_CFG_STRING, "hardware", "LM-head precision", "auto|bf16|int8|int4|auto-fast", 0, 0, 0 },
    { "device",          DAVROS_CFG_STRING, "hardware", "Where the model runs: cpu, vulkan, vulkan:N, cuda, cuda:N, hip or hip:N, or a comma list of them (layers over the devices in list order), or openvino[:NPU|GPU|CPU|N] (prompt chunks on an NPU)", NULL, 0, 0, 0 },
    { "device-cache-mb", DAVROS_CFG_INT,    "hardware",
      "MiB the compiled device graphs in the cache may take (--device openvino; default 32768, "
      "0 = no cap)", NULL, 0, 1099511627776.0, 0 },
    { "gpu-layers",      DAVROS_CFG_STRING, "hardware",
      "Layers on the GPU with a GPU --device (a number, all, or auto; with a --device list, one "
      "count per device: n1,n2,...; the flag is also --n-gpu-layers and -ngl)", NULL, 0, 0, 0 },
    { "gpu-attention",   DAVROS_CFG_STRING, "hardware", "GPU attention kernel", "head|gqa", 0, 0, 0 },
    { "moe-cache-mib",   DAVROS_CFG_STRING, "hardware",
      "With the MoE split on CUDA or Vulkan: MiB of the GPU for its most used routed experts (a "
      "number, or auto: what is left after the weights and the KV); 0, the default: none. On "
      "CUDA the results are the uncached split's (Q4_K and Q6_K experts; MXFP4 gets none yet); "
      "on Vulkan they depend on which experts were cached ([KNOWN] row 5-250)", NULL, 0, 0, 0 },
    { "override-tensor", DAVROS_CFG_LIST,   "hardware",
      "With a GPU --device and a MoE model: PATTERN=TARGET,... (llama.cpp's -ot): GGUF tensors "
      "matching the regular expression go to CPU or the device; CPU takes whole layers' routed "
      "experts (the MoE split)", NULL, 0, 0, 0 },
    { "placement",       DAVROS_CFG_STRING, "hardware", "How the devices share the model with a GPU --device or a device list; with --device openvino, auto may run prompts on the CPU while that is faster, single never", "auto|single|data|layers", 0, 0, 0 },
    { "tensor-parallel", DAVROS_CFG_INT,    "hardware",
      "GPUs per tensor-parallel group with a --device list of CUDA GPUs (1 = layers only)", NULL,
      1, DV_TP_MAX, 0 },
    { "placement-reprobe", DAVROS_CFG_BOOL, "hardware", "Measure the devices again, not auto's cached choice", NULL, 0, 0, 0 },
    { "cpu-moe",         DAVROS_CFG_BOOL,   "hardware",
      "With a GPU --device and a MoE model: every layer's routed experts on the CPU, the rest on "
      "the GPU (unset: --placement auto splits a MoE model the GPU cannot hold whole)", NULL, 0,
      0, 0 },
    { "n-cpu-moe",       DAVROS_CFG_INT,    "hardware",
      "With a GPU --device and a MoE model: the routed experts of the first n layers on the CPU "
      "(0: no split; with cpu-moe set too, the later flag wins: a command-line flag over the "
      "file's, and in the file n-cpu-moe)",
      NULL, 0, 1000000, 0 },
    /* memory / context */
    { "ctx-size",        DAVROS_CFG_INT,    "memory", "Context length in tokens (0 = sized from RAM)", NULL, 0, 16777216, 0 },
    { "kv-type",         DAVROS_CFG_STRING, "memory", "KV cache storage", "f32|i8|i4", 0, 0, 0 },
    { "kv-ram-fraction", DAVROS_CFG_FLOAT,  "memory", "Share of free RAM the KV cache may use (0 = default)", NULL, 0, 1, 0 },
    { "kv-offload",      DAVROS_CFG_STRING, "memory", "Directory for a disk-backed KV cache", NULL, 0, 0, 0 },
    { "expert-stream",   DAVROS_CFG_BOOL,   "memory",
      "MoE models: read routed experts from disk into a bounded cache", NULL, 0, 0, 0 },
    { "expert-cache-mb", DAVROS_CFG_INT,    "memory",
      "RAM for the expert cache in MiB (0 = auto)", NULL, 0, 16777216, 0 },
    { "expert-prefetch", DAVROS_CFG_STRING, "memory",
      "Read the next layer's predicted experts ahead", "on|off", 0, 0, 0 },
    { "expert-hotlist",  DAVROS_CFG_STRING, "memory",
      "Expert hotlist file: preload the cache from it, or write it at exit", NULL, 0, 0, 0 },
    { "prompt-cache-mb", DAVROS_CFG_INT,    "memory", "Prompt snapshot cache budget in MiB", NULL, 0, 1048576, 0 },
    { "prompt-cache-admit", DAVROS_CFG_STRING, "memory",
      "Idle KV blocks dropped first with --parallel: least recently used, or not yet reused",
      "first|second", 0, 0, 0 },
    { "kv-disk-dir",     DAVROS_CFG_STRING, "memory", "Directory for prompt KV checkpoints that survive restarts", NULL, 0, 0, 0 },
    { "kv-disk-mb",      DAVROS_CFG_INT,    "memory", "Disk budget for kv-disk-dir in MiB", NULL, 1, 16777216, 0 },
    /* generation defaults */
    { "max-tokens",      DAVROS_CFG_INT,    "generation", "Default tokens to generate", NULL, 1, 16777216, 0 },
    { "temperature",     DAVROS_CFG_FLOAT,  "generation", "Sampling temperature", NULL, 0, 10, 0 },
    { "top-p",           DAVROS_CFG_FLOAT,  "generation", "Nucleus sampling threshold", NULL, 0, 1, 0 },
    { "top-k",           DAVROS_CFG_INT,    "generation", "Top-k sampling (0 = off)", NULL, 0, 1000000, 0 },
    { "min-p",           DAVROS_CFG_FLOAT,  "generation", "Min-p sampling threshold", NULL, 0, 1, 0 },
    { "repeat-penalty",  DAVROS_CFG_FLOAT,  "generation", "Repetition penalty (1 = off)", NULL, 0, 10, 0 },
    { "presence-penalty", DAVROS_CFG_FLOAT, "generation", "Presence penalty", NULL, -10, 10, 0 },
    { "frequency-penalty", DAVROS_CFG_FLOAT,"generation", "Frequency penalty", NULL, -10, 10, 0 },
    { "repeat-last-n",   DAVROS_CFG_INT,    "generation", "Tokens considered by the penalties (-1 = all)", NULL, -1, 1048576, 0 },
    { "seed",            DAVROS_CFG_INT,    "generation", "Sampling seed (-1 = random)", NULL, -1, 9.2e18, 0 },
    { "system-prompt",   DAVROS_CFG_STRING, "generation", "Default system prompt", NULL, 0, 0, 0 },
    { "repl-single-turn", DAVROS_CFG_BOOL,  "generation", "REPL: answer each line on its own, without earlier turns", NULL, 0, 0, 0 },
    { "stop",            DAVROS_CFG_LIST,   "generation", "Stop sequences", NULL, 0, 0, 0 },
    { "color",           DAVROS_CFG_STRING, "generation", "Terminal colour", "auto|always|never", 0, 0, 0 },
    { "log-level",       DAVROS_CFG_STRING, "generation", "Diagnostics on stderr at this level and above", "error|warn|info|debug", 0, 0, 0 },
    /* server */
    { "port",            DAVROS_CFG_INT,    "server", "HTTP port for --server", NULL, 1, 65535, 0 },
    { "host",            DAVROS_CFG_STRING, "server",
      "Address the server listens on (off loopback needs api-key)", NULL, 0, 0, 0 },
    { "web-ui",          DAVROS_CFG_STRING, "server", "Web chat UI", "auto|on|off", 0, 0, 0 },
    { "ui-title",        DAVROS_CFG_STRING, "server", "Web UI title (also renders the wordmark)", NULL, 0, 0, 0 },
    { "cors",            DAVROS_CFG_BOOL,   "server", "Allow cross-origin requests", NULL, 0, 0, 0 },
    { "cors-origin",     DAVROS_CFG_LIST,   "server", "Allowed CORS origins", NULL, 0, 0, 0 },
    { "api-key",         DAVROS_CFG_STRING, "server", "Require this bearer token", NULL, 0, 0, 1 },
    { "metrics",         DAVROS_CFG_BOOL,   "server", "Expose /metrics", NULL, 0, 0, 0 },
    { "otlp-endpoint",   DAVROS_CFG_STRING, "server",
      "Send a span per generation request to this OpenTelemetry collector (http://host:4318)",
      NULL, 0, 0, 0 },
    { "tls-cert",        DAVROS_CFG_STRING, "server", "Serve HTTPS with this PEM certificate chain (with tls-key)", NULL, 0, 0, 0 },
    { "tls-key",         DAVROS_CFG_STRING, "server", "PEM private key of tls-cert", NULL, 0, 0, 0 },
    { "tls-session-tickets", DAVROS_CFG_INT, "server",
      "Seconds a reconnecting HTTPS client may resume its TLS session (0 = off)", NULL,
      0, DAVROS_TLS_SESSION_TICKETS_MAX, 0 },
    { "debug-endpoints", DAVROS_CFG_BOOL,   "server", "Expose /debug/{procs,loops,trace,runtime,tail,dump} (libxtc runtime state)", NULL, 0, 0, 0 },
    { "trace-requests",  DAVROS_CFG_BOOL,   "server",
      "Record each generation request's path; GET /debug/trace?id=<request id> serves it",
      NULL, 0, 0, 0 },
    { "queue-size",      DAVROS_CFG_INT,    "server", "Requests that may wait for the generation slot", NULL, 0, 1048576, 0 },
    { "max-queued-tokens", DAVROS_CFG_INT,  "server",
      "Answer 503 with Retry-After while an engine's unrun prompts hold this many tokens (0 = off)",
      NULL, 0, 1e12, 0 },
    { "queue-timeout",   DAVROS_CFG_INT,    "server", "Seconds a queued request waits", NULL, 0, 86400, 0 },
    { "client-timeout",  DAVROS_CFG_INT,    "server", "Seconds a client may send or accept nothing", NULL, 1, DAVROS_CLIENT_TIMEOUT_MAX, 0 },
    { "max-connections", DAVROS_CFG_INT,    "server", "Client connections served at once", NULL, 1, DAVROS_MAX_CONNECTIONS_MAX, 0 },
    { "timeout-keep-alive", DAVROS_CFG_INT, "server",
      "Seconds a connection stays open for the next request (0 = close after each reply)", NULL,
      0, DAVROS_CLIENT_TIMEOUT_MAX, 0 },
    { "keep-alive-requests", DAVROS_CFG_INT, "server", "Requests one connection may carry", NULL,
      1, DAVROS_KEEPALIVE_REQUESTS_MAX, 0 },
    { "kv-events",       DAVROS_CFG_BOOL,   "server",
      "Publish KV block events (/v1/kv_events, /v1/kv_blocks) for a KV-cache router", NULL,
      0, 0, 0 },
    { "isolate-engine",  DAVROS_CFG_BOOL,   "server",
      "Run the GPU device module in a child process the server restarts after a crash or hang",
      NULL, 0, 0, 0 },
    { "step-timeout",    DAVROS_CFG_INT,    "server", "Seconds one generation step may run before the server exits (0 = never)", NULL, 0, DAVROS_STEP_TIMEOUT_MAX, 0 },
    { "parallel",        DAVROS_CFG_INT,    "server", "Chat requests served at once (1 = one at a time)", NULL, 1, DAVROS_PARALLEL_MAX, 0 },
    { "parallel-batch",  DAVROS_CFG_INT,    "server", "Tokens per batched forward pass with --parallel", NULL, 1, DAVROS_PARALLEL_BATCH_MAX, 0 },
    { "max-batched-tokens", DAVROS_CFG_INT, "server", "Tokens per batched forward pass (same as parallel-batch)", NULL, 1, DAVROS_PARALLEL_BATCH_MAX, 0 },
    { "max-seqs",        DAVROS_CFG_INT,    "server", "Requests that get tokens in one batched pass (0 = all)", NULL, 0, DAVROS_PARALLEL_MAX, 0 },
    { "prefill-budget",  DAVROS_CFG_INT,    "server",
      "Rows of a batched pass with a reply's next token (64 on the CPU, 0 on a GPU)", NULL,
      0, DAVROS_PARALLEL_BATCH_MAX, 0 },
    { "admission",       DAVROS_CFG_STRING, "server",
      "When a --parallel request starts: once its prompt fits (estimate) or once its "
      "max_tokens fit too (reserve)", "estimate|reserve", 0, 0, 0 },
    { "sliding-kv",      DAVROS_CFG_STRING, "server",
      "A sliding-window model whole on one GPU: keep the prompt prefix cache (reuse) or hold "
      "more KV positions by keeping sliding layers to their window (capacity)",
      "reuse|capacity", 0, 0, 0 },
    { "spec",            DAVROS_CFG_STRING, "server", "Speculative decoding by prompt lookup for every request (--parallel; auto: with a GPU)", "auto|ngram|off", 0, 0, 0 },
    { "spec-tokens",     DAVROS_CFG_INT,    "server", "Draft tokens per step (same as spec-length; the server uses at most 8)", NULL, 1, SPEC_TOKENS_MAX, 0 },
    { "engines",         DAVROS_CFG_INT,    "server",
      "Engines, each with its own device thread, SIMD pool, cores and 1/N of the KV "
      "(CPU, --parallel >= 2)",
      NULL, 1, DAVROS_ENGINES_MAX, 0 },
    { "engine-threads",  DAVROS_CFG_INT,    "server", "SIMD pool threads per engine (0 = threads / engines)", NULL, 0, 1024, 0 },
    { "max-tokens-limit", DAVROS_CFG_INT,   "server", "Per-request max_tokens cap (0 = context)", NULL, 0, 16777216, 0 },
    { "best-of-max",     DAVROS_CFG_INT,    "server", "Largest best_of a request may ask for", NULL, 1, BEST_OF_N_MAX, 0 },
    { "max-n",           DAVROS_CFG_INT,    "server", "Most choices (n) one request may ask for", NULL, 1, CHAT_MAX_N, 0 },
    { "reasoning-format", DAVROS_CFG_STRING, "server", "Where a <think> block goes: deepseek (reasoning_content) or none (content)", "none|deepseek", 0, 0, 0 },
    { "reasoning-budget", DAVROS_CFG_INT,   "server", "Thinking tokens before </think> is forced (-1 = no limit)", NULL, -1, REASONING_BUDGET_MAX, 0 },
    { "encoder-max-tokens", DAVROS_CFG_INT, "server", "Tokens one /v1/systemone, /v1/rerank or encoder /v1/embeddings request may run (0 = no limit)", NULL, 0, DAVROS_ENCODER_MAX_TOKENS_MAX, 0 },
    { "grammar-memory-mb", DAVROS_CFG_INT,  "server", "Memory all requests' grammars may hold together, MB (0 = no limit)", NULL, 0, DAVROS_GRAMMAR_MEMORY_MB_MAX, 0 },
    { "no-config-write", DAVROS_CFG_BOOL,   "server", "Web UI may not save server defaults to this file", NULL, 0, 0, 0 },
    { "mcts-max",        DAVROS_CFG_INT,    "server", "Largest tree-search budget a request may ask for", NULL, 0, 1048576, 0 },
    /* distributed layers */
    { "remote-retry-s",  DAVROS_CFG_INT,    "distributed", "Seconds a --remote-layers coordinator reconnects a lost worker, or waits at start-up for one that is down or busy (unset: 30, and 35 at start-up; 0 = stop at once)", NULL, 0, DIST_RETRY_S_MAX, 0 },
    { "remote-wire",     DAVROS_CFG_STRING, "distributed", "Activations' format on the --remote-layers wire, both ways (unset: f32)", "f32|f16|q8", 0, 0, 0 },
    /* updates */
    { "no-update-check", DAVROS_CFG_BOOL,   "updates", "Never check for new releases", NULL, 0, 0, 0 },
    { "update-channel",  DAVROS_CFG_STRING, "updates", "Release channel", "auto|stable|prerelease", 0, 0, 0 },
    { "update-interval", DAVROS_CFG_INT,    "updates", "Hours between update checks (0 = off)", NULL, 0, 8760, 0 },
};

#define N_SCHEMA ((int)(sizeof(g_schema) / sizeof(g_schema[0])))

const DavrosCfgKey *davros_config_schema(int *n) { if (n) *n = N_SCHEMA; return g_schema; }

const DavrosCfgKey *davros_config_find_key(const char *key) {
    if (!key) return NULL;
    for (int i = 0; i < N_SCHEMA; i++)
        if (strcmp(g_schema[i].key, key) == 0) return &g_schema[i];
    return NULL;
}

int davros_config_path(char *buf, size_t n) {
    const char *d;
    int w;
    if ((d = getenv("DAVROS_CONFIG")) && *d) w = snprintf(buf, n, "%s", d);
    else if ((d = getenv("XDG_CONFIG_HOME")) && *d) w = snprintf(buf, n, "%s/davros/config.toml", d);
    else if ((d = getenv("HOME")) && *d) w = snprintf(buf, n, "%s/.config/davros/config.toml", d);
#if defined(_WIN32)
    else if ((d = getenv("APPDATA")) && *d) w = snprintf(buf, n, "%s/davros/config.toml", d);
#endif
    else return -1;
    return (w < 0 || (size_t)w >= n) ? -1 : 0;
}

/* ── entries ──────────────────────────────────────────────────────────── */

static void entry_clear(DavrosCfgEntry *e) {
    for (int i = 0; i < e->n; i++) { free(e->v[i]); e->v[i] = NULL; }
    e->n = 0;
    e->set = 0;
    e->src = DAVROS_SRC_DEFAULT;
}

int davros_config_init(DavrosConfig *c) {
    if (!c) return -1;
    c->entries = (DavrosCfgEntry *)calloc((size_t)N_SCHEMA, sizeof(DavrosCfgEntry));
    if (!c->entries) { c->n = 0; return -1; }
    c->n = N_SCHEMA;
    for (int i = 0; i < N_SCHEMA; i++) c->entries[i].key = &g_schema[i];
    return 0;
}

void davros_config_free(DavrosConfig *c) {
    if (!c || !c->entries) return;
    for (int i = 0; i < c->n; i++) entry_clear(&c->entries[i]);
    free(c->entries);
    c->entries = NULL;
    c->n = 0;
}

static DavrosCfgEntry *entry_for(DavrosConfig *c, const char *key) {
    if (!c || !c->entries) return NULL;
    for (int i = 0; i < c->n; i++)
        if (strcmp(c->entries[i].key->key, key) == 0) return &c->entries[i];
    return NULL;
}

const DavrosCfgEntry *davros_config_get(const DavrosConfig *c, const char *key) {
    DavrosCfgEntry *e = entry_for((DavrosConfig *)c, key);
    return (e && e->set) ? e : NULL;
}

int davros_config_validate(const DavrosCfgKey *k, const char *value, char *err, size_t errn) {
    if (!k || !value) { snprintf(err, errn, "missing value"); return -1; }
    if (strlen(value) >= DAVROS_CFG_MAX_VALUE) { snprintf(err, errn, "%s: value too long", k->key); return -1; }
    if (strchr(value, '\n') && k->type != DAVROS_CFG_STRING && k->type != DAVROS_CFG_LIST) {
        snprintf(err, errn, "%s: value may not contain a newline", k->key);
        return -1;
    }
    if (k->type == DAVROS_CFG_INT || k->type == DAVROS_CFG_FLOAT) {
        char *end = NULL;
        errno = 0;
        double d = k->type == DAVROS_CFG_INT ? (double)strtoll(value, &end, 10) : strtod(value, &end);
        if (end == value || *end != '\0' || errno == ERANGE || !isfinite(d)) {
            snprintf(err, errn, "%s: expected %s, got \"%s\"", k->key,
                     k->type == DAVROS_CFG_INT ? "an integer" : "a number", value);
            return -1;
        }
        if (k->min < k->max && (d < k->min || d > k->max)) {
            snprintf(err, errn, "%s: %s is outside %g..%g", k->key, value, k->min, k->max);
            return -1;
        }
    } else if (k->type == DAVROS_CFG_BOOL) {
        if (strcmp(value, "true") != 0 && strcmp(value, "false") != 0) {
            snprintf(err, errn, "%s: expected true or false", k->key);
            return -1;
        }
    }
    if (k->choices) {
        size_t vl = strlen(value);
        for (const char *p = k->choices; *p;) {
            const char *bar = strchr(p, '|');
            size_t l = bar ? (size_t)(bar - p) : strlen(p);
            if (l == vl && strncmp(p, value, l) == 0) return 0;
            if (!bar) break;
            p = bar + 1;
        }
        snprintf(err, errn, "%s: \"%s\" is not one of %s", k->key, value, k->choices);
        return -1;
    }
    return 0;
}

static int store(DavrosConfig *c, const char *key, const char *value, int append, char *err, size_t errn) {
    const DavrosCfgKey *k = davros_config_find_key(key);
    if (!k) { snprintf(err, errn, "unknown setting \"%s\" (see `davros config list --all`)", key); return -1; }
    if (davros_config_validate(k, value, err, errn) != 0) return -1;
    DavrosCfgEntry *e = entry_for(c, key);
    if (!e) { snprintf(err, errn, "config not initialised"); return -1; }
    if (!(append && k->type == DAVROS_CFG_LIST)) entry_clear(e);
    if (e->n >= DAVROS_CFG_MAX_ITEMS) { snprintf(err, errn, "%s: at most %d items", key, DAVROS_CFG_MAX_ITEMS); return -1; }
    char *dup = (char *)malloc(strlen(value) + 1);
    if (!dup) { snprintf(err, errn, "out of memory"); return -1; }
    strcpy(dup, value);
    e->v[e->n++] = dup;
    e->set = 1;
    e->src = DAVROS_SRC_FILE;   /* set/add/parse hold file values; apply_env re-marks */
    return 0;
}

int davros_config_set(DavrosConfig *c, const char *key, const char *value, char *err, size_t errn) {
    return store(c, key, value, 0, err, errn);
}

int davros_config_add(DavrosConfig *c, const char *key, const char *value, char *err, size_t errn) {
    return store(c, key, value, 1, err, errn);
}

int davros_config_unset(DavrosConfig *c, const char *key) {
    DavrosCfgEntry *e = entry_for(c, key);
    if (!e) return -1;
    entry_clear(e);
    return 0;
}

/* ── parsing ──────────────────────────────────────────────────────────── */

static void warnf(void (*warn)(const char *), int line, const char *what) {
    if (!warn) return;
    char m[320];
    snprintf(m, sizeof(m), "config line %d: %s", line, what);
    warn(m);
}

/* Parses a TOML basic string at *p (after the opening quote) into out. */
static int parse_string(const char **pp, char *out, size_t outn) {
    const char *p = *pp;
    size_t o = 0;
    while (*p && *p != '"') {
        char ch = *p++;
        if (ch == '\\') {
            char e = *p++;
            switch (e) {
            case 'n': ch = '\n'; break;
            case 't': ch = '\t'; break;
            case '"': ch = '"'; break;
            case '\\': ch = '\\'; break;
            default: return -1;
            }
        }
        if (o + 1 >= outn) return -1;
        out[o++] = ch;
    }
    if (*p != '"') return -1;
    out[o] = '\0';
    *pp = p + 1;
    return 0;
}

/* Parses one scalar (string, number, bool) at *pp into out. */
static int parse_scalar(const char **pp, char *out, size_t outn) {
    const char *p = *pp;
    if (*p == '"') {
        p++;
        if (parse_string(&p, out, outn) != 0) return -1;
    } else {
        size_t o = 0;
        while (*p && *p != ',' && *p != ']' && *p != '#' && !isspace((unsigned char)*p)) {
            if (o + 1 >= outn) return -1;
            out[o++] = *p++;
        }
        if (o == 0) return -1;
        out[o] = '\0';
    }
    *pp = p;
    return 0;
}

static const char *skip_ws(const char *p) { while (*p == ' ' || *p == '\t') p++; return p; }

int davros_config_parse(DavrosConfig *c, const char *text, void (*warn)(const char *)) {
    if (!c || !text) return 0;
    int loaded = 0, lineno = 0;
    char *val = (char *)malloc(DAVROS_CFG_MAX_VALUE);
    if (!val) return 0;
    const char *p = text;
    while (*p) {
        const char *eol = strchr(p, '\n');
        size_t len = eol ? (size_t)(eol - p) : strlen(p);
        char *line = (char *)malloc(len + 1);
        if (!line) break;
        memcpy(line, p, len);
        line[len] = '\0';
        if (len && line[len - 1] == '\r') line[len - 1] = '\0';
        p = eol ? eol + 1 : p + len;
        lineno++;

        const char *q = skip_ws(line);
        if (*q == '\0' || *q == '#') { free(line); continue; }
        if (*q == '[') { warnf(warn, lineno, "tables are not supported; keys are flat"); free(line); continue; }
        char key[64];
        size_t kl = 0;
        while (*q && (isalnum((unsigned char)*q) || *q == '-' || *q == '_') && kl + 1 < sizeof(key))
            key[kl++] = *q++;
        key[kl] = '\0';
        for (size_t i = 0; i < kl; i++) if (key[i] == '_') key[i] = '-';
        q = skip_ws(q);
        if (kl == 0 || *q != '=') { warnf(warn, lineno, "expected key = value"); free(line); continue; }
        q = skip_ws(q + 1);
        const DavrosCfgKey *k = davros_config_find_key(key);
        if (!k) {
            char m[128];
            snprintf(m, sizeof(m), "unknown setting \"%s\" ignored", key);
            warnf(warn, lineno, m);
            free(line);
            continue;
        }
        char err[256];
        int ok = 1;
        if (*q == '[') {
            if (k->type != DAVROS_CFG_LIST) { warnf(warn, lineno, "a list is only valid for list settings"); free(line); continue; }
            davros_config_unset(c, key);
            q = skip_ws(q + 1);
            while (ok && *q && *q != ']') {
                if (parse_scalar(&q, val, DAVROS_CFG_MAX_VALUE) != 0 || davros_config_add(c, key, val, err, sizeof(err)) != 0) ok = 0;
                q = skip_ws(q);
                if (*q == ',') q = skip_ws(q + 1);
            }
            if (ok && *q != ']') ok = 0;
            if (ok) q = skip_ws(q + 1);
        } else {
            if (parse_scalar(&q, val, DAVROS_CFG_MAX_VALUE) != 0) ok = 0;
            else {
                q = skip_ws(q);
                if (k->type == DAVROS_CFG_LIST) ok = davros_config_set(c, key, val, err, sizeof(err)) == 0;
                else ok = davros_config_set(c, key, val, err, sizeof(err)) == 0;
                if (!ok) { warnf(warn, lineno, err); free(line); continue; }
            }
        }
        if (ok && *q != '\0' && *q != '#') ok = 0;
        if (!ok) { warnf(warn, lineno, "malformed value"); davros_config_unset(c, key); }
        else loaded++;
        free(line);
    }
    free(val);
    return loaded;
}

int davros_config_load(DavrosConfig *c, const char *path, void (*warn)(const char *)) {
    if (!c || !path) return -1;
    /* Through xtc_fs_open, not fopen: on Windows a CRT reader holds off a
     * save's rename over the file (it opens without FILE_SHARE_DELETE). */
    char *buf = NULL;
    int rd = davros_file_read(path, (size_t)4 << 20, &buf, NULL);   /* 4 MiB sanity cap */
    if (rd != 0) return rd == 1 ? 0 : -1;
    int n = davros_config_parse(c, buf, warn);
    free(buf);
    return n;
}

/* ── output ───────────────────────────────────────────────────────────── */

static int append(char **buf, size_t *len, size_t *cap, const char *s) {
    size_t l = strlen(s);
    if (*len + l + 1 > *cap) {
        size_t nc = (*cap ? *cap : 1024);
        while (*len + l + 1 > nc) nc *= 2;
        char *nb = (char *)realloc(*buf, nc);
        if (!nb) return -1;
        *buf = nb;
        *cap = nc;
    }
    memcpy(*buf + *len, s, l + 1);
    *len += l;
    return 0;
}

static int append_quoted(char **buf, size_t *len, size_t *cap, const char *v) {
    if (append(buf, len, cap, "\"")) return -1;
    char t[3] = { 0, 0, 0 };
    for (const char *p = v; *p; p++) {
        const char *s = NULL;
        if (*p == '"') s = "\\\"";
        else if (*p == '\\') s = "\\\\";
        else if (*p == '\n') s = "\\n";
        else if (*p == '\t') s = "\\t";
        else { t[0] = *p; t[1] = 0; s = t; }
        if (append(buf, len, cap, s)) return -1;
    }
    return append(buf, len, cap, "\"");
}

char *davros_config_format(const DavrosConfig *c) {
    char *buf = NULL;
    size_t len = 0, cap = 0;
    if (append(&buf, &len, &cap, "# davros configuration — edit with `davros config` or by hand.\n"
                                  "# Precedence: command-line flag > DAVROS_* environment > this file > default.\n")) {
        free(buf);
        return NULL;
    }
    const char *group = NULL;
    for (int i = 0; c && i < c->n; i++) {
        const DavrosCfgEntry *e = &c->entries[i];
        if (!e->set) continue;
        if (!group || strcmp(group, e->key->group) != 0) {
            group = e->key->group;
            if (append(&buf, &len, &cap, "\n# ") || append(&buf, &len, &cap, group) || append(&buf, &len, &cap, "\n")) goto fail;
        }
        if (append(&buf, &len, &cap, e->key->key) || append(&buf, &len, &cap, " = ")) goto fail;
        DavrosCfgType t = e->key->type;
        if (t == DAVROS_CFG_LIST) {
            if (append(&buf, &len, &cap, "[")) goto fail;
            for (int j = 0; j < e->n; j++) {
                if (j && append(&buf, &len, &cap, ", ")) goto fail;
                if (append_quoted(&buf, &len, &cap, e->v[j])) goto fail;
            }
            if (append(&buf, &len, &cap, "]")) goto fail;
        } else if (t == DAVROS_CFG_STRING) {
            if (append_quoted(&buf, &len, &cap, e->v[0])) goto fail;
        } else if (append(&buf, &len, &cap, e->v[0])) goto fail;
        if (append(&buf, &len, &cap, "\n")) goto fail;
    }
    return buf;
fail:
    free(buf);
    return NULL;
}

void davros_config_mkdir_parents(const char *path) {
    davros_mkdir_parents(path);
}

int davros_config_save(const DavrosConfig *c, const char *path) {
    if (!c || !path) return -1;
    char *text = davros_config_format(c);
    if (!text) return -1;
    davros_mkdir_parents(path);
    /* A temp file of its own renamed over path (davros_file_replace): with a
     * fixed "<path>.tmp", two writers (the server and `davros config set`,
     * or two servers on one file) wrote the same temp file and one could
     * rename the other's half-written one into place (2026-11-12). The temp
     * file is 0600 on POSIX (it may hold an API key). */
    int rc = davros_file_replace(path, text, strlen(text));
    free(text);
    return rc;
}

/* ── environment + argv ───────────────────────────────────────────────── */

static void env_name(const char *key, char *out, size_t n) {
    size_t o = snprintf(out, n, "DAVROS_");
    for (const char *p = key; *p && o + 1 < n; p++)
        out[o++] = (*p == '-') ? '_' : (char)toupper((unsigned char)*p);
    out[o < n ? o : n - 1] = '\0';
}

/* Environment booleans also take the shell conventions 1/0, yes/no, on/off
 * (DAVROS_NO_UPDATE_CHECK=1 is documented); the file and argv keep
 * true/false. */
static const char *env_bool(const char *v) {
    static const char *const yes[] = { "1", "yes", "on", "TRUE", "True", "YES", "ON" };
    static const char *const no[] = { "0", "no", "off", "FALSE", "False", "NO", "OFF" };
    for (size_t i = 0; i < sizeof(yes) / sizeof(yes[0]); i++)
        if (strcmp(v, yes[i]) == 0) return "true";
    for (size_t i = 0; i < sizeof(no) / sizeof(no[0]); i++)
        if (strcmp(v, no[i]) == 0) return "false";
    return v;
}

int davros_config_apply_env(DavrosConfig *c, void (*warn)(const char *)) {
    int applied = 0;
    for (int i = 0; c && i < c->n; i++) {
        char name[96];
        env_name(c->entries[i].key->key, name, sizeof(name));
        const char *v = getenv(name);
        if (!v || !*v) continue;
        if (c->entries[i].key->type == DAVROS_CFG_BOOL) v = env_bool(v);
        char err[256];
        if (davros_config_set(c, c->entries[i].key->key, v, err, sizeof(err)) == 0) {
            c->entries[i].src = DAVROS_SRC_ENV;
            applied++;
        }
        else if (warn) {
            char m[400];
            snprintf(m, sizeof(m), "%s ignored: %s", name, err);
            warn(m);
        }
    }
    return applied;
}

int davros_config_merge_argv(const DavrosConfig *c, int argc, char **argv, char ***out_argv) {
    if (!out_argv || argc < 1 || !argv) return -1;
    /* Flag names live in a static table of "--key" strings built once. */
    static char flags[sizeof(g_schema) / sizeof(g_schema[0])][72];
    int extra = 0;
    for (int i = 0; c && i < c->n; i++) {
        const DavrosCfgEntry *e = &c->entries[i];
        if (!e->set) continue;
        if (e->key->type == DAVROS_CFG_BOOL) extra += strcmp(e->v[0], "true") == 0;
        else extra += 2 * e->n;
    }
    char **av = (char **)malloc(((size_t)argc + (size_t)extra + 1) * sizeof(char *));
    if (!av) return -1;
    int k = 0;
    av[k++] = argv[0];
    for (int i = 0; c && i < c->n; i++) {
        const DavrosCfgEntry *e = &c->entries[i];
        if (!e->set) continue;
        snprintf(flags[i], sizeof(flags[i]), "--%s", e->key->key);
        if (e->key->type == DAVROS_CFG_BOOL) {
            if (strcmp(e->v[0], "true") == 0) av[k++] = flags[i];
            continue;
        }
        for (int j = 0; j < e->n; j++) { av[k++] = flags[i]; av[k++] = e->v[j]; }
    }
    for (int i = 1; i < argc; i++) av[k++] = argv[i];
    av[k] = NULL;
    *out_argv = av;
    return k;
}

/* ── provenance (Phase 40.3) ──────────────────────────────────────────── */

const char *davros_config_source_name(int src) {
    switch (src) {
    case DAVROS_SRC_FILE: return "file";
    case DAVROS_SRC_ENV:  return "env";
    case DAVROS_SRC_CLI:  return "cli";
    default:          return "default";
    }
}

int davros_config_mark_cli(DavrosConfig *c, int argc, char **argv) {
    int marked = 0;
    for (int i = 1; c && argv && i < argc; i++) {
        /* parse_args only takes the "--key value" form. */
        if (!argv[i] || strncmp(argv[i], "--", 2) != 0) continue;
        DavrosCfgEntry *e = entry_for(c, argv[i] + 2);
        if (e && e->src != DAVROS_SRC_CLI) { e->src = DAVROS_SRC_CLI; marked++; }
    }
    return marked;
}

static const DavrosConfig *g_active;
static char g_active_path[1024];
static int g_active_file_used;

void davros_config_publish(const DavrosConfig *c, const char *path, int file_used) {
    g_active = c;
    g_active_file_used = c ? file_used : 0;
    snprintf(g_active_path, sizeof(g_active_path), "%s", (c && path) ? path : "");
}

const char *davros_config_active_source(const char *key) {
    /* entry_for, not davros_config_get: a key given only as a flag is unset here. */
    const DavrosCfgEntry *e = (g_active && key) ? entry_for((DavrosConfig *)g_active, key) : NULL;
    return davros_config_source_name(e ? e->src : DAVROS_SRC_DEFAULT);
}

const char *davros_config_active_path(void) {
    return g_active_path[0] ? g_active_path : NULL;
}

int davros_config_active_file_used(void) { return g_active_file_used; }
