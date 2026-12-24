#ifndef DAVROS_ARGS_H
#define DAVROS_ARGS_H

#include "reasoning/mcts.h"
#include <stdbool.h>
#include "core/platform.h"
#include "core/error.h"
#include "cli/color.h"
#include "api/server_config.h"
#include "transformer/gen_params.h"
#include "update/update_check.h"

#define CLI_MAX_CORS_ORIGINS 16
#define CLI_MAX_LORAS 16
#define CLI_MAX_SERVED_MODELS 8
#define DAVROS_KEEP_ALIVE_DEFAULT_S 300
#define DAVROS_LORA_MAX_DEFAULT 32   /* --lora-max */
#define DAVROS_LORA_MAX_MAX 1024

/* --gpu-layers without a number: not given (auto may split the model by
 * layers), or all (the whole model on the GPU, which auto must keep). */
#define GPU_LAYERS_UNSET (-1)
#define GPU_LAYERS_ALL   (-2)
#define CPU_MOE_UNSET    (-1)
#define CPU_MOE_ALL      (1 << 30)
#define MOE_CACHE_AUTO   (-1L)

// CLI Arguments Structure
typedef struct {
    char *model_path;
    char *tokenizer_path;
    char *prompt;
    char *image_path;
    char *vision_path;     /* Phase 34: path to vision.bin encoder weights (NULL = no image) */
    char *proj_path;       /* Phase 34: path to projector.bin weights (NULL = no image) */
    char *memory_db_path;  /* Phase 15: path to vector DB file (NULL = disable RAG) */
    float temperature;
    float top_p;
    int max_tokens;
    int num_threads;
    bool enable_reasoning;
    bool json_mode;           /* Phase 20: --json forces syntactically valid JSON output */
    bool raw_prompt;          /* --raw-prompt: no chat template, prompt fed verbatim */
    bool repl_single_turn;    /* --repl-single-turn: each REPL line its own conversation */
    bool ignore_eos;          /* --ignore-eos: generate exactly --max-tokens */
    int  rope_layout;         /* --rope-layout auto|norm|neox: -1 = from GGUF arch */
    char *perplexity_file;    /* --perplexity <file>: evaluate PPL, then exit */
    char *embed_text;         /* --embed <text>: print each line's embedding, then exit */
    char *eval_vectors;       /* --eval-vectors <fixture.json>: check logprob vectors, then exit */
    int  ppl_ctx;             /* --ppl-ctx <n>: tokens per chunk (512) */
    int  ppl_chunks;          /* --ppl-chunks <n>: 0 = all */
    char *imatrix_collect;    /* --imatrix-collect <file>: measure an importance matrix, then exit */
    char *imatrix_out;        /* --imatrix-out <file>: where it goes (default imatrix.gguf) */
    /* --fit (quant/fit.h, cli/fit_cmd.h): quantize a high-precision --model
     * to fit a budget at load. */
    char *fit;                /* --fit auto|<size> (NULL = off) */
    char *fit_target;         /* --fit-target ram|vram|disk (ram) */
    char *fit_cache;          /* --fit-cache <dir> (XDG cache) */
    char *fit_sens;           /* --fit-sens <json,...>: LookAtMyQuant measurements */
    char *fit_imatrix;        /* --fit-imatrix <file> (measured on built-in text) */
    char *fit_codes;          /* --fit-codes kquant (kquant) */
    char *fit_measure;        /* --fit-measure <text>: measure each tensor's KL, then exit */
    char *fit_calib;          /* --fit-calib <text>: trellis tensors by block LDLQ on it */
    int   fit_cache_mb;       /* --fit-cache-mb: MiB the fitted files may take (0: 4x the source) */
    bool verbose;
    int  log_level;           /* --log-level error|warn|info|debug: an XTC_LOG_* level (info) */
    int seed;
    int classifier_override;  /* -1 = auto (BF16 default), 0 = BF16, 1 = INT8, 2 = INT4,
                                  3 = auto-fast (let engine pick fastest quantized cls) */
    char *simd_override;      /* NULL = auto, or "avx2", "avx512f", "vnni", "scalar" */
    bool calibrate;           /* --calibrate: force re-calibration of optimal settings */
    bool show_version;        /* --version/-v: print version + detected SIMD backend, exit 0 */
    bool list_devices;        /* --list-devices: print the Vulkan devices, exit 0 */
    /* Phase 38: update notifications (update/update_check.h) */
    bool check_update;        /* --check-update: check now, print, exit (no --model needed) */
    bool no_update_check;     /* --no-update-check */
    char *update_repo;        /* --update-repo owner/name */
    char *update_api;         /* --update-api https://... (GitHub Enterprise / mirror) */
    int  update_interval_h;   /* --update-interval <hours>, -1 = default 24, 0 = off */
    int  update_channel;      /* --update-channel auto|stable|prerelease */
    char *dump_tensors_path;  /* --dump-tensors FILE: write intermediate tensors CSV  */
    /* Phase 21: API server */
    int   server_mode;        /* --server: run as OpenAI-compatible HTTP server        */
    int   server_port;        /* --port <N>: listen port (default: 8080)              */
    char *server_host;        /* --host <addr>: bind address (NULL: 127.0.0.1)         */
    /* Phase 22: API hardening */
    bool  cors_enabled;        /* --cors: enable CORS response headers                 */
    char *cors_origins[CLI_MAX_CORS_ORIGINS]; /* --cors-origin <origin> (repeatable)    */
    int   num_cors_origins;
    char *api_key;             /* --api-key <key>: require Authorization: Bearer <key> */
    bool  metrics_enabled;     /* --metrics: enable GET /metrics                       */
    char *otlp_endpoint;       /* --otlp-endpoint <url>: per-request spans to a collector */
    bool  debug_endpoints;     /* --debug-endpoints: GET /debug/{procs,loops,tail,dump} */
    bool  trace_requests;      /* --trace-requests: GET /debug/trace?id=<request id> */
    /* Phase 22.2: web UI */
    char     *static_dir;      /* --static-dir <path>: serve UI from disk (dev mode)   */
    char     *tls_cert;        /* --tls-cert <pem>: serve HTTPS with this certificate  */
    char     *tls_key;         /* --tls-key <pem>: the certificate's private key       */
    int       tls_session_tickets; /* --tls-session-tickets <s>: resumption, 0 = off  */
    WebUiMode web_ui_mode;     /* --web-ui <auto|on|off>: default auto                 */
    /* Phase 22.3: CLI/REPL polish */
    TnColorMode color_mode;    /* --color <auto|always|never>: default auto            */
    /* Phase 18: speculative decoding */
    char *draft_model_path;   /* --draft-model <path>: GGUF draft model. NULL (default)
                                  = disabled -- the ONLY way to enable speculative
                                  decoding; never a default/embedded path.         */
    int   spec_length;        /* --spec-length / --spec-tokens <N>: tokens drafted per
                                  round or step. Default 5. */
    int   draft_threads;      /* --draft-threads <N>: a SIMD pool of its own for the
                                  --draft-model beside a CPU part (0: none, default) */
    int   spec_ngram;         /* --spec auto|ngram|off: -1 (auto, default), 1, 0:
                                  whether the server's requests draft by prompt lookup */
    /* Phase 19: LoRA adapters */
    char *lora_path;          /* --lora <path>: .lora.bin adapter every request runs
                                  (the first unnamed --lora). NULL (default) = none. */
    /* --lora name=path (repeatable): adapters the server loads by name; a
     * request picks one with "model": "<base>:<name>", "<name>" or "lora".
     * lora_spec[i] points into argv ("name=path" or "path"). */
    char *lora_spec[CLI_MAX_LORAS];
    int   num_loras;
    char *lora_dir;           /* --lora-dir <dir>: POST /v1/lora/load reads from here */
    int   lora_max;           /* --lora-max <N>: adapters loaded at once (DAVROS_LORA_MAX_DEFAULT) */
    /* Models served beside --model (api/served_model.h): --serve-model
     * name=path (repeatable; pinned, never evicted), --models-dir DIR
     * (run-time loads and loads on first request by name), --keep-alive
     * SECONDS (idle run-time models unload; 0 never) and
     * --models-memory-mb (their budget; 0: free RAM at server start). */
    char *serve_model[CLI_MAX_SERVED_MODELS];
    int   num_serve_models;
    char *models_dir;
    int   keep_alive_s;
    int   models_memory_mb;
    /* ROADMAP 3.16: llama.cpp control vectors. --control-vector F[,F...]
     * (scale 1) and --control-vector-scaled F:S[,F:S...] (repeatable);
     * --control-vector-layer-range A B (inclusive, 0-based; default every
     * layer). Paths are copied (a comma list is split). */
    char   cvec_path[STEER_MAX_VECTORS][512];
    float  cvec_scale[STEER_MAX_VECTORS];
    int    n_cvec;
    int    cvec_l0, cvec_l1;   /* -1 = default */
    const SteerSet *steer;     /* main: the loaded vectors (NULL = none); their sum is the
                                  default args_fill_gen_params puts in every generation */
    /* Sampler chain + generation knobs (sampling/sampler_chain.h). In
     * --server mode these become the server-side defaults every API
     * request (and the web UI) starts from and may override. */
    int    top_k;              /* --top-k <N>: 0 = disabled (default)          */
    float  min_p;              /* --min-p <p>: 0 = disabled (default)          */
    float  repeat_penalty;     /* --repeat-penalty <r>: 1 = disabled (default) */
    float  presence_penalty;   /* --presence-penalty <v>: 0 = disabled         */
    float  frequency_penalty;  /* --frequency-penalty <v>: 0 = disabled        */
    int    repeat_last_n;      /* --repeat-last-n <N>: penalty window (64)     */
    char  *system_prompt;      /* --system-prompt <text>: NULL = none          */
    bool   no_request_template; /* --no-request-template: ignore API "chat_template" */
    bool   no_config_write;    /* --no-config-write: refuse POST /v1/config/defaults */
    char  *chat_template_file; /* --chat-template-file <path>: replaces the
                                  model's tokenizer.chat_template (CLI and
                                  --server); NULL = use the GGUF template     */
    char  *stop[GEN_MAX_STOP]; /* --stop <text> (repeatable)                   */
    int    n_stop;
    int    max_tokens_limit;   /* --max-tokens-limit <N>: per-request cap in
                                  --server mode; 0 = model context length    */
    /* Phase 33: watermarking (off by default) */
    bool   watermark;          /* --watermark                                   */
    char  *watermark_key;      /* --watermark-key <passphrase>                  */
    float  watermark_gamma;    /* --watermark-gamma <g> (default 0.25)          */
    float  watermark_delta;    /* --watermark-delta <d> (default 2.0)           */
    char  *watermark_detect;   /* --watermark-detect <text>: score text, exit   */
    char  *ui_title;           /* --ui-title <name>: web UI brand name          */
    int    ui_logo;            /* --ui-logo ascii|text (0 = ascii, default)     */
    int    chat_format;        /* --chat-format: -1 auto, else ChatTemplateType */
    /* Phase 28: distributed layers */
    int    rpc_worker_port;    /* --rpc-worker <port>: serve --layers, exit      */
    char  *worker_layers;      /* --layers A-B: range a worker serves           */
    bool   rpc_bind_all;       /* --rpc-bind-all: worker listens on 0.0.0.0     */
    char  *remote_layers;      /* --remote-layers host:port@A-B[,...]           */
    int    remote_retry_s;     /* --remote-retry-s <s>: reconnect window (30; 0 = off) */
    int    remote_wire;        /* --remote-wire f32|f16|q8: activations' RpcWire (f32) */
    bool   remote_retry_set;   /* --remote-retry-s was given (also by file or env) */
    char  *plan_layers;        /* --plan-layers GB,GB,...: print a RAM split    */
    int    queue_size;         /* --queue-size <N>: waiting chat requests (0)   */
    long long max_queued_tokens; /* --max-queued-tokens <N>: prompt backlog per engine (0 off) */
    int    queue_timeout_s;    /* --queue-timeout <s>: max wait (120)           */
    int    client_timeout_s;   /* --client-timeout <s>: idle client limit (30)  */
    int    max_connections;    /* --max-connections <N>: open connections (256) */
    int    keepalive_timeout_s; /* --timeout-keep-alive <s>: idle seconds between requests (5) */
    int    keepalive_requests; /* --keep-alive-requests <N>: requests per connection (100) */
    bool   kv_events;          /* --kv-events: GET /v1/kv_events and /v1/kv_blocks */
    int    step_timeout_s;     /* --step-timeout <s>: hung device job limit (300; 0 = off) */
    bool   isolate_engine;     /* --isolate-engine: the GPU module in a child process */
    int    encoder_max_tokens; /* --encoder-max-tokens <N>: systemone / rerank / encoder embeddings request budget (8192; 0 = none) */
    int    parallel;           /* --parallel <N>: chat requests served at once (1) */
    int    parallel_given;     /* --parallel was on the command line */
    int    parallel_batch;     /* --max-batched-tokens (--parallel-batch) <N>: rows per batched pass (128) */
    int    max_seqs;           /* --max-seqs <N>: sequences per batched pass (0 = all running) */
    int    prefill_budget;     /* --prefill-budget <N>: rows of a decode step (-1 = auto) */
    int    admission;          /* --admission estimate|reserve: BATCH_CORE_ADMIT_*; -1 unset */
    int    sliding_kv;         /* --sliding-kv reuse|capacity: 1 capacity (0, the default: reuse) */
    int    engines;            /* --engines <N>: engines, each its own device thread, pool and KV (1) */
    int    engine_threads;     /* --engine-threads <N>: pool threads per engine (0 = --threads / N) */
    int    best_of;            /* --best-of <N>: candidates, keep most likely (1) */
    int    best_of_max;        /* --best-of-max <N>: per-request cap (server, 8) */
    int    max_n;              /* --max-n <N>: largest "n" a request may ask for (server, 8) */
    int    reasoning_format;   /* --reasoning-format none|deepseek (server, deepseek) */
    int    reasoning_budget;   /* --reasoning-budget <N>: thinking tokens, -1 = no limit (server) */
    int    grammar_memory_mb;  /* --grammar-memory-mb <N>: all requests' grammar memory (server, 1024; 0 = no limit) */
    /* Phase 30: step-level MCTS (reasoning/mcts.h) and an optional PRM judge. */
    MctsOptions mcts;          /* --mcts N (simulations; 0 = off) --mcts-expand --mcts-depth
                                  --mcts-step-tokens --mcts-c --mcts-temperature --mcts-delim */
    int    mcts_max;           /* --mcts-max <N>: per-request simulation cap (server) */
    char  *prm_path;           /* --prm <gguf>: process reward model (judge) */
    char  *prm_format;         /* --prm-format <s>: judge input with {question} {steps} */
    char  *prm_good;           /* --prm-good <s> / --prm-bad <s>: judge answer strings */
    char  *prm_bad;
    char   mcts_delim_buf[16]; /* unescaped --mcts-delim */
    char  *attn_kernel;        /* --attn-kernel standard|tiled (standard)       */
    int    attn_tile;          /* --attn-tile <N>: tiled kernel tile (0 = L1d)  */
    int    attn_parallel_min_ctx; /* --attn-parallel-min-ctx <N> (256, 0=off)  */
    int    ctx_size;           /* --ctx-size <N>: context length (0 = auto)     */
    int    kv_type;            /* --kv-type f32|i8|i4 (KVCacheType, default f32) */
    const char *device;        /* --device cpu|vulkan[:N] (default cpu) */
    long long   device_cache_mb; /* --device-cache-mb <N> (-1: the default cap, 0: none) */
    const char *gpu_attention; /* --gpu-attention head|gqa (default head) */
    int         gpu_layers;    /* --gpu-layers n|all: last n layers on the GPU (GPU_LAYERS_*) */
    /* --gpu-layers n1,n2,...: layers per --device list entry (ROADMAP 5.6);
     * gpu_layer_n 0: not a list. */
    int         gpu_layer_list[16];
    int         gpu_layer_n;
    const char *gpu_layers_str;
    const char *placement;     /* --placement auto|single|data|layers (NULL = auto) */
    int         tensor_parallel; /* --tensor-parallel <N>: GPUs a tensor-parallel group (1: none) */
    bool  placement_reprobe;   /* --placement-reprobe: measure again, not the cached decision */
    /* --cpu-moe / --n-cpu-moe N (llama.cpp's names): the routed experts of
     * the first N layers (all: CPU_MOE_ALL) run on the CPU, the rest of the
     * model on the GPU --device (the MoE split, ROADMAP 5.4). CPU_MOE_UNSET:
     * not given (auto may choose the split). */
    int   cpu_moe;
    /* --override-tensor / -ot PATTERN=TARGET,... (llama.cpp's; repeatable):
     * the specs as given, checked against --device (cli/tensor_override.h). */
    const char *override_tensor[16];
    int         n_override_tensor;
    /* --moe-cache-mib N|auto: device memory for the MoE split's cache of
     * hot experts, in MiB (0, the default: none; MOE_CACHE_AUTO: what is
     * left after the weights and the KV). */
    long        moe_cache_mib;
    char  *kv_offload_dir;     /* --kv-offload <dir>: disk-backed KV (Phase 31) */
    float  kv_ram_fraction;    /* --kv-ram-fraction <f>: KV RAM budget (0=0.60) */
    int    prompt_cache_mb;    /* --prompt-cache-mb <N>: Phase 26 store (256)   */
    int    prompt_cache_min_tokens; /* --prompt-cache-min-tokens <N> (32)       */
    char  *kv_disk_dir;        /* --kv-disk-dir <dir>: KV checkpoints (ROADMAP 3.15) */
    int    kv_disk_mb;         /* --kv-disk-mb <N>: their budget (4096)           */
    bool   expert_stream;      /* --expert-stream: routed experts read into a cache */
    int    expert_cache_mb;    /* --expert-cache-mb <N>: its RAM (0: auto)        */
    bool   expert_prefetch;    /* --expert-prefetch on|off: next layer ahead (off) */
    char  *expert_hotlist;     /* --expert-hotlist <file>: preload from it, or write it */
    struct KvStore *kv_store;  /* the REPL's store when --kv-disk-dir applies (main.c) */
    bool   prompt_cache;       /* --prompt-cache on|off: server KV prefix reuse
                                  default (on)                                  */
    bool   prompt_cache_admit_second; /* --prompt-cache-admit first|second (first) */
} CliArgs;

// Parse CLI arguments into the CliArgs struct
TernaryError parse_args(CliArgs *args, int argc, char **argv);

// Builds the GenerationParams a CLI run (or the server defaults) starts from.
void args_fill_gen_params(const CliArgs *args, GenerationParams *gp);

/* Tokens per batched pass: --max-batched-tokens if given, else 256 when a
 * GPU device (--device other than cpu) runs the batch, else 128. */
int args_batch_tokens(const CliArgs *args);

/* Rows of a batched step that has decode rows: --prefill-budget if given,
 * else 0 (none) when a GPU device (--device other than cpu) runs the batch,
 * else DAVROS_PREFILL_BUDGET_CPU_DEFAULT. Keyed on the device only. */
int args_prefill_budget(const CliArgs *args);

/* Phase 38: update-check options from the --update-* / --no-update-check flags. */
void args_fill_update_options(const CliArgs *args, UpdateOptions *o);

// Print usage help
void print_usage(const char *prog_name);

/* A --device value: one entry (cpu, vulkan, vulkan:N, cuda, cuda:N, hip,
 * hip:N), a comma list of 2 to 16 (ROADMAP 5.6), cpu only first, or
 * openvino[:NAME|N] alone (a prefill device). 1 when valid. */
int device_spec_ok(const char *s);
/* 1 when a --device list names a GPU (vulkan, cuda, hip) and openvino
 * together, which --device refuses with its own reason (row 5-19). */
int device_spec_gpu_npu(const char *s);
/* Why --device refuses s before device_spec_ok's generic message (a GPU
 * beside openvino, measured to lose: row 5-19), or NULL. */
const char *device_spec_refusal(const char *s);

/* A comma list of layer counts (--gpu-layers n1,n2,...) into
 * layers[0 .. cap). Returns how many, or -1 when one is not a number of
 * layers (0 .. 1000000) or there are more than cap. */
int layer_list_parse(const char *s, int *layers, int cap);

/* A --gpu-layers value: n, all, auto, or n1,n2,... (one count per --device
 * list entry, at most cap). Sets *gpu_layers (a count or GPU_LAYERS_*) and
 * *n_list (0, or the list's length, the counts in list). 0, or -1 when v
 * is none of those. */
int gpu_layers_parse(const char *v, int *gpu_layers, int *list, int cap, int *n_list);

/* A --placement value: 1 for auto, single, data or layers. */
int placement_ok(const char *v);

#endif // DAVROS_ARGS_H
