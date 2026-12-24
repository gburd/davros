#ifndef TN_SERVER_CONFIG_H
#define TN_SERVER_CONFIG_H

/*
 * Phase 22 — Server configuration knobs (CORS, auth, metrics, static serving,
 * web UI), populated from CliArgs in main.c and owned by ApiContext. Keeps
 * http_server.c decoupled from CLI argument parsing.
 */

#include "transformer/gen_params.h"
#include "reasoning/mcts_options.h"
#include "api/reasoning_split.h"

#define CHAT_MAX_N_DEFAULT  8       /* --max-n default: choices ("n") one request may ask for */
#define CHAT_MAX_N          64      /* --max-n upper bound */

#define SERVER_CORS_MAX_ORIGINS 16

/* Phase 23 stage 2b (2026-10-22): --parallel / --parallel-batch bounds and
 * defaults. */
#define DAVROS_PARALLEL_MAX            64
#define DAVROS_PARALLEL_BATCH_DEFAULT  128
/* With a GPU device: 512 (row 5-32, 2026-12-04, T4, 16 requests of 512
 * prompt tokens): against 256, TTFT p99 -16% (SmolLM2-1.7B Q8_0) and -27%
 * (Qwen2.5-7B Q4_K_M), throughput level or up, for 44-220 MiB more VRAM;
 * the cost is the inter-token p99 (+40-65%: more prompt rows beside each
 * decode step). docs/reports/serve-t4-batch-2026-12-04.md. */
#define DAVROS_PARALLEL_BATCH_GPU_DEFAULT 512
/* A prefill-only device (--device openvino): its graphs have one shape,
 * one prompt chunk of these rows, measured on the NPU at 256 (the NPU
 * report and the 5-47 floor runs); a larger graph pads every short tail
 * further and changes which rows share a chunk. Row 5-206. */
#define DAVROS_PARALLEL_BATCH_PREFILL_DEFAULT 256
#define DAVROS_PARALLEL_BATCH_MAX      4096
/* --prefill-budget on the CPU (row 3-52, 2026-12-09, c7i.4xlarge, chat
 * prompts with every 8th 1024 words, c4-c32): against no budget, ITL p99
 * -36% to -46% and TPOT p99 up to -28% (Qwen3-0.6B Q8_0, 12 rounds;
 * SmolLM2-1.7B Q8_0 alike), for the long prompts' TTFT p99 +0-19% (+37% on
 * the 1.7B at c32, with throughput -5%). Off with a GPU device: a T4 lost
 * 6-8% throughput at 256. docs/reports/prefill-budget-2026-12-09.md. */
#define DAVROS_PREFILL_BUDGET_CPU_DEFAULT 64
/* --spec-tokens bound (ROADMAP 3.7): draft tokens per step or round. */
#define SPEC_TOKENS_MAX                64
/* --engines (ROADMAP 3.9): engines (device thread, SIMD pool, KV) at most. */
#define DAVROS_ENGINES_MAX             16
/* 2026-11-09 (libxtc P1): --client-timeout and --max-connections. */
#define DAVROS_CLIENT_TIMEOUT_DEFAULT  30
#define DAVROS_CLIENT_TIMEOUT_MAX      86400
#define DAVROS_MAX_CONNECTIONS_DEFAULT 256
/* --timeout-keep-alive: seconds a kept-alive connection may sit idle between
 * requests (uvicorn's default, which vLLM and SGLang serve with; llama.cpp's
 * cpp-httplib uses the same 5). --keep-alive-requests: requests one
 * connection may carry (cpp-httplib's 100). */
#define DAVROS_KEEPALIVE_TIMEOUT_DEFAULT  5
/* --tls-session-tickets: at most a week, RFC 8446 4.6.1's ticket_lifetime cap. */
#define DAVROS_TLS_SESSION_TICKETS_MAX    604800
/* The TLS 1.2 session-ID cache's entries with --tls-session-tickets. */
#define DAVROS_TLS_SESSION_CACHE          1024
#define DAVROS_KEEPALIVE_REQUESTS_DEFAULT 100
#define DAVROS_KEEPALIVE_REQUESTS_MAX     (1 << 30)
/* --grammar-memory-mb: the run-time memory of every request's grammar
 * together (sampling/gbnf.h; one state may take about 60 MB). 0 = no limit. */
#define DAVROS_GRAMMAR_MEMORY_MB_DEFAULT 1024
#define DAVROS_GRAMMAR_MEMORY_MB_MAX     (1 << 20)
#define DAVROS_MAX_CONNECTIONS_MAX     65536
/* --step-timeout: a device job (one batched step, or a whole exclusive
 * request) running longer than this is treated as a hung kernel (P3). The
 * default is the 300 s vLLM, SGLang and TensorRT-LLM use for the same check. */
#define DAVROS_STEP_TIMEOUT_DEFAULT    300
#define DAVROS_STEP_TIMEOUT_MAX        86400
/* --encoder-max-tokens: the tokens one /v1/systemone, /v1/rerank or (on an
 * encoder) /v1/embeddings request may run, all its questions, pairs or
 * inputs together (0 = no limit). The job
 * holds the engine while it runs; 8192 takes about a minute on a 6-thread
 * i7-8850H (laya Q8_0, 2026-11-24), a fifth of the default step timeout.
 * Past half the step timeout a running job stops anyway (503). */
#define DAVROS_ENCODER_MAX_TOKENS_DEFAULT 8192
#define DAVROS_ENCODER_MAX_TOKENS_MAX     (1 << 24)

typedef struct {
    int   enabled;                          /* --cors */
    char *origins[SERVER_CORS_MAX_ORIGINS]; /* --cors-origin (repeatable); "*" = any */
    int   num_origins;
} CorsConfig;

typedef struct {
    char *api_key; /* --api-key; NULL = auth disabled (default) */
} AuthConfig;

typedef struct {
    int enabled; /* --metrics */
} MetricsConfig;
/* --debug-endpoints: GET /debug/{procs,loops,tail,dump} (libxtc runtime state). */

typedef enum {
    WEBUI_MODE_AUTO = 0, /* serve the UI whenever server_mode is set */
    WEBUI_MODE_ON,
    WEBUI_MODE_OFF
} WebUiMode;

typedef struct {
    CorsConfig    cors;
    AuthConfig    auth;
    MetricsConfig metrics;
    int           debug_endpoints;
    int           trace_requests;   /* --trace-requests: GET /debug/trace?id= */
    WebUiMode     web_ui;
    char         *static_dir;  /* --static-dir: serve UI from disk instead of the embedded bundle */
    char         *host;        /* --host: bind address (NULL: 127.0.0.1; api/bind_addr.h) */
    char         *tls_cert;    /* --tls-cert: PEM certificate chain; set = HTTPS only */
    char         *tls_key;     /* --tls-key: PEM private key of tls_cert */
    int           tls_session_tickets;   /* --tls-session-tickets: ticket life in s, 0 off */
    char         *lora_dir;    /* --lora-dir: POST /v1/lora/load reads adapters from here (NULL: refused) */
    /* Phase 22.2: image uploads via the web UI's image_url content parts.
     * Mirrors CliArgs.vision_path/proj_path — NULL means vision is disabled
     * for --server mode, matching the CLI's own --image/--vision/--proj
     * requirement (both must be set). */
    char         *vision_path;
    char         *proj_path;
    /* Generation defaults every request starts from (CLI generation flags,
     * see args_fill_gen_params) and the per-request max_tokens cap. Both are
     * published to clients via GET /v1/config so the web UI renders its
     * controls from the server's real values instead of hardcoded ones.
     * Pointer fields (system_prompt, stop) borrow argv. */
    GenerationParams gen_defaults;
    int              max_tokens_limit;
    char            *model_id;  /* reported by /v1/models; main.c sets the model file's basename */
    const char      *model_source; /* "gguf" or "safetensors" (/v1/models "source"); NULL = gguf */
    /* --fit (cli/fit_cmd.h FitInfo), or all NULL/0: /v1/config features.fit. */
    struct ServerFitInfo {
        int         on, cached, approximate;
        const char *budget, *target, *codes, *sensitivity, *source, *file, *plan;
        const char *calib;   /* --fit-calib's text (trellis tensors by block LDLQ), or NULL */
        double      seconds;
        long long   cache_mb;
    } fit;
    char            *ui_title;  /* --ui-title: web UI brand name (default "davros") */
    int              ui_logo;   /* --ui-logo: 0 = ascii block wordmark of ui_title (default), 1 = text */
    int              prompt_cache; /* --prompt-cache on|off: default for KV prefix reuse (1) */
    int              prompt_cache_mb;         /* --prompt-cache-mb: Phase 26 snapshot budget (0 = off) */
    int              prompt_cache_min_tokens; /* --prompt-cache-min-tokens: shortest stored sequence */
    int              prompt_cache_admit_second; /* --prompt-cache-admit second: block cache 2Q */
    const char      *kv_disk_dir;             /* --kv-disk-dir: KV checkpoints on disk (NULL: off) */
    int              kv_disk_mb;              /* --kv-disk-mb: their budget */
    unsigned long long kv_disk_weights_id;    /* the model file's kv_disk_file_id (main.c) */
    int              queue_size;      /* --queue-size: requests that may wait for the slot (0 = 429) */
    long long        max_queued_tokens; /* --max-queued-tokens: prompt backlog per engine
                                         * (0 = off) */
#define DAVROS_MAX_QUEUED_TOKENS_MAX (1LL << 40)
    int              queue_timeout_s; /* --queue-timeout: seconds a queued request waits */
    int              client_timeout_s; /* --client-timeout: seconds a client may stall a read or write */
    int              max_connections;  /* --max-connections: open client connections at once */
    /* --timeout-keep-alive: idle seconds between requests, 0 = one request each. */
    int              keepalive_timeout_s;
    /* --keep-alive-requests: requests one connection may carry. */
    int              keepalive_requests;
    /* --kv-events: KV block events and /v1/kv_blocks (ROADMAP 3.25). */
    int              kv_events;
    int              step_timeout_s;   /* --step-timeout: hung-device limit, 0 = off */
    int              isolate_engine;   /* --isolate-engine: the GPU module in a child process */
    const char      *otlp_endpoint;    /* --otlp-endpoint: the collector, NULL = off */
    int              encoder_max_tokens; /* --encoder-max-tokens: systemone / rerank / encoder embeddings request budget, 0 = none */
    int              parallel;        /* --parallel: chat requests served at once (1 = sequential) */
    int              parallel_batch;  /* --max-batched-tokens (--parallel-batch): rows per batched pass */
    int              max_seqs;        /* --max-seqs: sequences per batched pass (0 = every running one) */
    int              prefill_budget;  /* --prefill-budget: rows of a decode pass (0 = none) */
    int              admission;       /* --admission: BATCH_CORE_ADMIT_*, -1 unset (estimate where
                                       * the KV is paged, reserve where it is contiguous) */
    int              sliding_kv;      /* --sliding-kv capacity (1); 0: reuse */
    int              spec_ngram;      /* --spec: 1 ngram, 0 off, -1 auto (ngram on device parts); requests
                                         draft by prompt lookup unless they say not to */
    int              spec_tokens;     /* --spec-tokens: draft tokens per step, for any request that drafts */
    int              draft_threads;   /* --draft-threads: the draft's own pool beside a CPU part
                                         (0: none) */
    int              best_of;     /* --best-of: default candidates per request (1 = off) */
    int              best_of_max; /* --best-of-max: per-request cap */
    int              max_n;       /* --max-n: most choices ("n") per request */
    int              reasoning_format; /* --reasoning-format: REASONING_FORMAT_* (reasoning_split.h) */
    int              reasoning_budget; /* --reasoning-budget: thinking tokens, -1 = unlimited */
    int              grammar_memory_mb; /* --grammar-memory-mb: all grammars' run-time memory, 0 = no limit */
    int              chat_format; /* --chat-format: -1 = auto (from vocabulary), else ChatTemplateType;
                                     only used when the model has no embedded chat template */
    int              allow_request_template; /* requests may send "chat_template" (1; --no-request-template = 0) */
    int              allow_config_write;     /* POST /v1/config/defaults may save (1; --no-config-write = 0) */
    int              batch_routes_only;      /* davros batch: only its POST routes answer
                                                (api_batch_route) */
    const char      *chat_template_source;   /* "gguf" | "file" | "none" — published by /v1/config */
    MctsOptions      mcts;        /* Phase 30: --mcts* defaults every request starts from */
    int              mcts_max;    /* --mcts-max: per-request simulation cap (0 = search disabled) */
    const char      *prm_model;   /* basename of --prm, NULL when steps are self-scored */
    const SteerSet  *steer;       /* --control-vector files (main's; NULL = none): the default
                                     is in gen_defaults.steer, requests pick one by name */
    /* The same files as given (main's CliArgs), which each served model
     * loads again at its own width (api/served_model.h). */
    const char      *steer_paths[STEER_MAX_VECTORS];
    float            steer_scales[STEER_MAX_VECTORS];
    int              steer_n, steer_l0, steer_l1;
} ServerConfig;

/* Zero-initialise. Must be called before use. */
void server_config_init(ServerConfig *sc);

/* Adds an allowed CORS origin (or "*"). Returns 0 on success, -1 if the
 * origin list is full or origin is NULL. */
int server_config_add_cors_origin(ServerConfig *sc, const char *origin);

/* Frees heap-allocated fields (origins, api_key, static_dir). */
void server_config_free(ServerConfig *sc);

#endif /* TN_SERVER_CONFIG_H */
