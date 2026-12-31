#ifndef TN_API_SERVER_H
#define TN_API_SERVER_H

/*
 * Phase 21 — OpenAI-Compatible API Layer
 * Phase 22 — CORS/auth/metrics/OpenAPI/cancel hardening
 * 2026-11-09 — libxtc (migration P1/P2): one xtc_app on a server thread;
 *            a listener proc, one request proc (fiber) per connection, and
 *            the supervised engine proc (engine/engine.h) that owns
 *            admission, cancellation and the --parallel batch core. Model
 *            compute runs on a device worker thread, never on a fiber.
 *
 * Public interface for the embedded HTTP API server.
 *
 * Usage (from main.c):
 *   ApiContext ctx;
 *   api_context_init(&ctx, cfg, weights, run_state, moe_cfg, tok, tp);
 *   ctx.server_config = ...;             // optional, set before api_server_start
 *   api_server_start(port, &ctx);        // binds, starts the app on its thread
 *   // ... main thread blocks or runs REPL ...
 *   api_server_stop(&ctx);               // drains the app, joins its thread,
 *                                        // frees caches and server_config strings
 */

#include "backend/backend.h"
#include "core/error.h"
#include "core/config.h"
#include "core/gguf_reader.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer.h"
#include "transformer/encoder.h"
#include "api/server_config.h"
#include "api/metrics.h"
#include "api/engine_route.h"
#include "engine/engine.h"
#include "engine/engine_link.h"
#include "engine/host_ffn.h"
#include "engine/placement.h"
#include "engine/lora_registry.h"
#include "engine/model_registry.h"
#include "kv_cache/prefix_cache.h"
#include "kv_cache/prompt_store.h"
#include "kv_cache/kvstore.h"
#include "update/update_svr.h"
#include "api/config_writer.h"
#include <xtc_orc.h>
#include <xtc_proc.h>
#include <xtc_res.h>
#include <xtc_stats.h>
#include <xtc_sync.h>
#include <xtc_tls.h>
#include <pthread.h>
#include <stdatomic.h>

/* ── Inference context passed from main to API handler ──────────────────── */
typedef struct {
    const Config           *cfg;
    const TransformerWeights *weights;
    RunState               *run_state;
    const MoEConfig        *moe_cfg;
    Tokenizer              *tok;
    ThreadPool             *tp;
    struct PrmModel        *prm;   /* Phase 30 judge for "mcts" requests; NULL = self-scored */

    /* Phase 22: server hardening state. server_config may be populated by
     * the caller (main.c) any time before api_server_start(); the others are
     * initialised internally by api_context_init(). */
    ServerConfig    server_config;
    MetricsState    metrics;
    /* The engine proc's state: admission queue counters, the device worker,
     * the batch core (--parallel). Set up by api_server_start. */
    EngineShared    engine;
    /* --engines N (ROADMAP 3.9): engines 1..N-1 beside `engine`, each with
     * its own device thread (cpu<k>), SIMD pool of engine_threads, KV and
     * caches, restarted on its own by the app's supervisor. A batched
     * request goes to the engine its first messages hash to, so a
     * conversation's prefix stays in one engine's cache; exclusive jobs
     * (best-of, tree search, images, embeddings) run on `engine`, on main's
     * pool `tp`. n_engines and engine_threads (0: tp's threads / N) are set
     * by main before api_server_start; 0 or 1 = one engine. When the server
     * cannot run N engines it runs one on all of tp's threads. */
    int             n_engines;
    int             engine_threads;
    struct ApiEngine *xeng;           /* [n_engines - 1], made by api_server_start */
    /* --isolate-engine's server: the link that stands for every engine,
     * which run in the engine process (api/engine_child.h). */
    EngineLink       elink;
    ThreadPool     *engine0_tp;       /* engine 0's batch core pool with N engines, else NULL */
    ThreadPool     *draft_tp;         /* --draft-threads: the draft model's own pool, else NULL */
    /* --engines N: engine k's CPUs at engine_cpus[k * engine_threads ..
     * + engine_threads) (threading/cpu_plan.h): its device thread on the
     * first, its pool's threads on the rest. NULL: not pinned (the host
     * has fewer physical cores than N x engine_threads, or no topology). */
    int            *engine_cpus;
    /* Choices each engine holds or queues, by priority bucket
     * (api/engine_route.h), as the router counts them (engine_for_job reads
     * it; the request adds its choices once routed and takes them off in
     * request_release). */
    atomic_int      engine_load[DAVROS_ENGINES_MAX][ENGINE_ROUTE_BUCKETS];
    /* --engines N's labelled /metrics families (libxtc metric families,
     * made by start_engines, one child per engine): the slots in use, the
     * queue and the KV positions are gauges set at each scrape; routed is
     * counted where the router picks. moved is a plain counter. NULL when
     * one engine serves, or a family could not be made (it counts nothing). */
    xtc_metric_family_t *eng_fam[4];   /* slots_busy, queue_waiting, kv_tokens, routed_total */
    xtc_gauge_t   *eng_gauge[3][DAVROS_ENGINES_MAX];
    xtc_counter_t *eng_routed[DAVROS_ENGINES_MAX];
    xtc_counter_t *eng_moved;          /* davros_engine_moved_total */
    /* Phase 21.5: which tokens currently sit in run_state's KV cache, so the
     * next request can skip its shared prefix. Used by exclusive jobs on the
     * device thread; process-lifetime like the rest. */
    PrefixCache     prefix_cache;
    /* Phase 26: snapshots of several sequences (LRU, byte budget from
     * --prompt-cache-mb). Lazily initialised with prefix_cache. */
    PromptStore     prompt_store;
    int             prompt_store_ready;
    /* ROADMAP 3.15: the disk KV checkpoints (--kv-disk-dir) and their
     * "kvstore" server, a static child of the app beside "engine". */
    KvStore         kv_store;
    /* Phase 23 stage 2b: --parallel, what it ended up running: slots, and
     * why fewer than requested. */
    int             parallel_slots;
    const char     *parallel_note;
    long long       parallel_kv_budget;
    int             parallel_kv_block;    /* positions per KV block, 0: contiguous slots */
    int             spec_draft;           /* the batch core drafts with draft_cfg */

    /* Server state (filled by api_server_start) */
    int   server_fd;            /* listening socket fd, -1 when stopped */
    struct xtc_tls_ctx *tls;    /* --tls-cert: every connection is TLS; NULL = plain HTTP */
    /* --tls-session-tickets: the current ticket key (secret; the tls-keys
     * child rotates it, tls_ctx_free wipes it). tls_rotate: it is ours to
     * rotate (0 where the TLS library keeps its own key). */
    unsigned char tls_ticket_key[XTC_TLS_TICKET_KEY_LEN];
    int   tls_rotate;
    struct xtc_app *app;        /* the server's xtc_app (on app_thread) */
    pthread_t app_thread;
    pthread_t owner_thread;     /* called api_server_start; woken if the app fails */
    int   app_thread_started;
    atomic_int running;         /* 1 = serving, 0 = stopped / stop requested */
    xtc_res_t  net_res;         /* XTC_RES_FDS: listen socket + client connections (--max-connections) */
    xtc_res_t  req_mem;         /* XTC_RES_MEM_BYTES: request buffers in the request procs' memory contexts */
    atomic_int app_failed;      /* the app ended without api_server_stop (P3) */
    atomic_int device_lost;     /* a GPU device was lost: drained, exit 70 (5-132) */
    atomic_int services_up;      /* the "services" subtree runs (/metrics) */
    atomic_int services_crashes; /* update/config server faults and error exits (/metrics) */
    /* Every request proc is inside this gate from its first instruction to
     * its at-exit hook. At shutdown the listener closes it and drains it
     * before it returns, so the app's loop runs the requests in flight to
     * their end (http_server.c drain_requests). */
    xtc_gate_t *req_gate;
    /* --kv-events (ROADMAP 3.25): the KV block event hub every engine
     * publishes to (api/kv_events.h); NULL when off. An engine whose KV is
     * not paged describes its prefix records through kv_records[engine]
     * (kv_cache/kv_records.h); NULL for a paged one. */
    struct KvEvents  *kv_events;
    struct KvRecords *kv_records[DAVROS_ENGINES_MAX];
    long long   request_drain_ns;  /* drain budget; 0 = 28 s (tests set less) */
    atomic_int  requests_drained;  /* in the gate when it closed (log, tests) */
    atomic_int  requests_killed;   /* still running at the budget, so killed */
    atomic_int  requests_left;     /* still in the gate when the drain ended */
    /* libxtc scheduling classes on the server loop (design §3.3(e)): token
     * streaming and the engine get 4 shares and a 1 ms latency bound, request
     * procs reading and parsing 2, the listener 1. */
    xtc_exec_class_t cls_stream, cls_request, cls_background;
    struct psi_listener *pressure;  /* libxtc PSI listener (xtc_slab_pressure_create), or NULL */
    /* --device (backend/backend.h, 2026-11-15): the model's parts in
     * layer order, created by main before the server starts (slots =
     * --parallel); n_parts 0 = the CPU forward pass. gpu_ops / gpu_dev /
     * gpu_part are the accelerator part (the last one), which /metrics and
     * /v1/config describe; NULL when everything runs on the CPU. */
#define API_MAX_PARTS 16
    const DvBackendOps *part_ops[API_MAX_PARTS];
    DvDevice        *part_dev[API_MAX_PARTS];
    DvPart          *parts[API_MAX_PARTS];
    int              part_device[API_MAX_PARTS];   /* engine device (0 cpu0, 1 + k gpu<k>) per part */
    int              part_l0[API_MAX_PARTS];       /* first layer of each part (a --device list) */
    /* --tensor-parallel (ROADMAP 5.6): part i's devices after part_dev[i]
     * (part_tp[i] of them in all: 0 or 1 for a part on one device), closed
     * after the part. */
    DvDevice        *part_tp_dev[API_MAX_PARTS][DV_TP_MAX - 1];
    int              part_tp[API_MAX_PARTS];
    /* The KV cache each part holds: "f32", "f16" or "i8" (device_note_kv_types;
     * NULL when its bytes match none of them). A GPU part may differ from
     * --kv-type: QK-norm models keep F32 on the CPU but 8 bits on a GPU. */
    const char      *part_kv[API_MAX_PARTS];
    /* The kernels each part runs (DvBackendOps.part_kernels' line;
     * device_note_kernels): "" when its module cannot say. */
    char             part_kernels[API_MAX_PARTS][384];
    /* The DV_STEP_* features each part applies (dv_part_step_extras), what
     * all of them do (extras: what the model's requests may use) and, for a
     * feature some part lacks, why (extras_why[0] LoRA, [1] steering;
     * device_setup's extras check). */
    unsigned         part_extras[API_MAX_PARTS];
    unsigned         extras;
    const char      *extras_why[2];
    int              n_parts;
    /* A --device list (ROADMAP 5.6): the parts are on several devices in
     * list order, part_l0 their layer ranges; one device thread each. */
    int              multi_device;
    /* --placement (2026-11-16, ROADMAP 5.4): "single" (the GPU alone, or a
     * --gpu-layers split run one part after the other), "layers" (the split
     * as a two-group pipeline) or "data" (parts[0] the whole model on the
     * CPU, parts[1] on the GPU, each serving its own requests). Data mode's
     * startup probe: step seconds at 1 row and at probe_rows rows per part. */
    const char      *placement;
    double           probe_t1[API_MAX_PARTS], probe_tn[API_MAX_PARTS];
    double           probe_drag[API_MAX_PARTS];  /* data: how much part p running slows the other */
    int              probe_rows;
    int              parts_slots;  /* KV slots each part was created with (--parallel) */
    int              pipe_min_jobs;  /* layers: active requests from which the pipeline runs (0: from 2) */
    /* auto's split decision (plan_split): the mode it chose and that mode's
     * predicted step seconds, for the engine's served-step line; 0: none. */
    const char      *auto_mode;
    double           auto_pred_step;
    /* layers: the pipeline's groups (0: two; a device list: up to n_parts). */
    int              pipe_groups;
    /* The MoE split (--cpu-moe, --n-cpu-moe, or auto for a MoE model larger
     * than the GPU; ROADMAP 5.4): the GPU part (the only part) leaves the
     * routed experts of moe_split.layers to the host, which runs them on
     * the SIMD pool from the GPU's device thread. moe_split_n 0: no split. */
    HostFfn          moe_split;
    int              moe_split_n;    /* layers whose experts run on the CPU */
    size_t           moe_cache_bytes; /* the GPU's hot-expert cache (--moe-cache-mib); 0: none */
    /* The count the split's default tokens a pass came from
     * (placement_split_basis): the model's by the shared rule, not the part's
     * stream count (moe_split.stream_rows), which a host link can lower
     * (row 5-278). 0: no split, or --max-batched-tokens given. */
    int              moe_pass_basis;
    /* What the cache is, for /v1/config's moe_cache: NULL when none was
     * asked; "exact" (the host's bits, row 5-245), "[KNOWN] row 5-250: ..."
     * (Vulkan's, whose bits depend on history), or "refused (...)" (asked,
     * none made, and why). A string that lives as long as the process. */
    const char      *moe_cache_status;
    /* --placement auto with a model that fits the GPU (ROADMAP 3.18): the
     * stable rule's decision, for /v1/config. auto_decided 0: auto made no
     * such decision (a fixed --placement, a split, or no GPU). */
    int              auto_decided;
    int              auto_cached;    /* the decision came from the placement cache */
    int              auto_reprobe;   /* --placement-reprobe: the cache was not read */
    double           auto_probe_ms;  /* the probe's wall time at this start (0 when cached) */
    PlacementChoice  auto_choice;
    /* --device openvino (ROADMAP 5.7): a prefill device beside the CPU
     * (engine/prefill_dev.h). The model runs on the CPU (n_parts 0); prompt
     * chunks of prefill_min_rows or more rows go to prefill_part. NULL:
     * none. */
    const DvBackendOps *prefill_ops;
    DvDevice        *prefill_dev;
    DvPart          *prefill_part;
    const char      *prefill_name;
    int              prefill_min_rows, prefill_max_rows;
    /* The CPU's prompt step, w + k r seconds for k rows, probed at start
     * (row 5-47: the device's floor); r 0 when the probe failed. */
    double           prefill_cpu_w, prefill_cpu_r;
    /* --placement auto (row 5-48): the batch core may turn the device off
     * while the CPU's prompt step is the cheaper (BatchCoreOptions.
     * prefill_may_off); 0 under --placement single. */
    int              prefill_may_off;
    /* What computes the prompts' KV on the device (its backend, name and
     * driver line, hashed; never 0): GenerationParams.kv_dev of every
     * request, so device-computed KV is cached apart from the CPU's. */
    unsigned long long prefill_kv_key;
    /* The same for --device parts (each part's module, device, driver,
     * layers and KV type, hashed; 0 without parts): their KV is cached and
     * checkpointed apart from the CPU's. */
    unsigned long long parts_kv_key;
    const DvBackendOps *gpu_ops;
    DvDevice        *gpu_dev;
    DvPart          *gpu_part;
    const char      *gpu_name;
    int              gpu_layers;   /* layers on GPU parts (gpu_part's, or a list's total; 0 without) */
    /* An encoder model with --device (2026-11-25, ROADMAP 5.13): its layers
     * on gpu_dev (enc_dev.enc NULL: on the CPU). The embedding, rerank and
     * systemone jobs run them through enc_dev; no parts are made. */
    EncDevice        enc_dev;
    /* --draft-model with --server (ROADMAP 3.7): the draft model the batch
     * core proposes tokens with (main loads it; NULL: prompt lookup). */
    const Config             *draft_cfg;
    const TransformerWeights *draft_w;
    const MoEConfig          *draft_mc;
    const char               *draft_name;
    /* Row 3-134: a DFlash draft on the one GPU part (device_setup): the
     * device bytes placement kept for it (0: none), the draft's weights
     * with the model's embedding and head (dflash_bind; the part reads
     * them), draft_on_part once the one part holds it, and why it stays on
     * the CPU when a draft is given but not on the device (NULL: none). */
    size_t                    draft_room;
    TransformerWeights        draft_bound;
    DvDraft                   draft_dev;       /* the part's DvPartSpec.draft */
    int                       draft_part;      /* the GPU part was made with the draft */
    int                       draft_on_part;
    const char               *draft_why;
    /* The "update" xtc_svr (GET /v1/update); main sets it up with
     * update_svr_init. Zero = no update checker. */
    UpdateSvr        update;
    /* LoRA adapters requests pick by name (--lora name=path, POST
     * /v1/lora/load). main sets it up with lora_registry_init before the
     * server starts (zero: no adapters, every lookup NULL); the server
     * frees it at shutdown. */
    LoraRegistry     loras;
    /* Models served beside the primary one, by name (--serve-model,
     * --models-dir, POST /v1/models/load; api/served_model.h). main sets
     * it up with model_registry_init and served_model_ops before the
     * server starts (models_on 0: no other models, every request runs the
     * primary); the server frees it at shutdown. */
    ModelRegistry    models;
    int              models_on;
    /* 1 once api_engine_setup has sized everything start-up sizes from the
     * free memory and read the mapped files in. A model loaded before that
     * (--serve-model) leaves its files to that read-in; one loaded after
     * reads its own in (served_model_load). */
    int              startup_sized;
#if !defined(__linux__)
    /* The mapped bytes that still waited for that read-in when the pools
     * had been sized (mapped_file_pending_bytes; Linux reads a file in at
     * its open). Start-up's read-in comes after the sizing: read in first,
     * the files' bytes are gone from Windows's and illumos's free counts
     * and every pool is sized short by them. Tests read it. */
    long long        sized_pending;
#endif
    char            *models_dir;      /* --models-dir: loads by name read DIR/<name>.gguf */
    atomic_llong     models_kv_bytes; /* the loaded served models' host KV (served_model.c) */
    /* The primary's file and GGUF metadata (main.c; NULL for a Hugging
     * Face directory), for the Ollama routes (api/ollama_api.h). */
    const char      *model_path;
    const GGUFHeader *gguf_hdr;
    long long        keep_alive_ns;   /* --keep-alive: idle run-time models unload after it; 0 never */
    /* --isolate-engine: the link indices served models' engines hold
     * (bit k - EP_FIRST_SERVED), in the server; models_next_k the next a
     * --serve-model model takes (in argv order, the same in both
     * processes). Under models_mu. */
    unsigned         models_link_used;
    int              models_next_k;
    int              models_load_k;   /* engine process: a run-time load's index, 0 none */
    /* Entered by every model load, unload and sweep on the blocking pool:
     * the server's teardown shuts and drains it before it frees any
     * model, so none of them runs into the teardown. */
    xtc_gate_t      *models_gate;
    /* Unloaded models whose engine has not stopped yet (served_model.c);
     * models_mu guards the list. models_note is signalled when one goes
     * down and when collect frees some: a device load waiting for one
     * holding parts on its device parks on it (served_wait_devices). */
    pthread_mutex_t  models_mu;
    struct ServedModel *models_retired;
    xtc_notify_t    *models_note;
    /* The "config" xtc_svr: POST /v1/config/defaults, one save at a time.
     * Set up by api_server_start. */
    ConfigWriter     config_writer;
    /* The "services" subtree (http_server.c start_services): a nested
     * supervisor whose children are the update and config servers. libxtc
     * reads these for the root supervisor's life, so they live here. */
    xtc_child_spec_t svc_kids[2];
    xtc_sup_opts_t   svc_opts;
    xtc_sup_child_t  svc;
} ApiContext;

/* The batch core sizes its per-part arrays by its own copy of the limit
 * (batch_core.h). C99 has no static_assert: a negative array size fails
 * the build. */
typedef char api_max_parts_is_core[API_MAX_PARTS == API_MAX_PARTS_CORE ? 1 : -1];

/* Initialise an ApiContext with all inference state.
 * Does NOT start the server. */
void api_context_init(ApiContext *ctx,
                      const Config *cfg,
                      const TransformerWeights *weights,
                      RunState *run_state,
                      const MoEConfig *moe_cfg,
                      Tokenizer *tok,
                      ThreadPool *tp);


/* Starts the HTTP server on the given port, on a thread of its own, and
 * returns TN_OK once its app runs (api_server_stop() may follow at once),
 * or an error code when it did not start. */
TernaryError api_server_start(int port, ApiContext *ctx);

/* What computes ctx's --device parts' KV, as KvKey.dev: each part's
 * module, device, driver, first layer and KV type, FNV-1a; a CPU part's
 * also names its kv_read order ("kvio2", 2026-12-10), and a CUDA part's
 * that its checkpoints end before the prompt's last row ("canon1"), so
 * their checkpoints from before are never matched. Never 0. */
unsigned long long api_parts_kv_key(const ApiContext *ctx);

/* 1 when path is one of the POST routes a `davros batch` line may name
 * (the only routes, besides /health, its server answers). */
int api_batch_route(const char *path);

/* The largest request body the server reads (larger: 413), 8 MiB. */
#define API_MAX_BODY_BYTES (8 * 1024 * 1024)

/* Binds, starts the app and runs its loop on the calling thread until
 * SIGINT or SIGTERM drains it (xtc_app_drain_on_signal; on Windows also
 * Ctrl-Break and closing the console) or its supervisor gives up
 * (ctx->app_failed), then stops and frees the server as api_server_stop
 * does. Returns TN_OK after a run, or an error when the
 * server could not start. */
TernaryError api_server_run(int port, ApiContext *ctx);

/* The server's engine without its listener (the CLI's --device run): the
 * prefix record and snapshot store, the disk KV store, the engine's shared
 * state, the batch core (start_parallel: --parallel, the device parts), its
 * device workers and the --engines copies. Call after device_setup; the
 * engine runs as a child of the caller's app (engine_main on &ctx->engine),
 * whose loop the device workers take (api_engine_set_loop). TN_OK, or an
 * error with nothing of it left. */
TernaryError api_engine_setup(ApiContext *ctx);
/* Gives the device workers loop (NULL before the loop goes). */
void api_engine_set_loop(ApiContext *ctx, xtc_loop_t *loop);
/* Stops what api_engine_setup started, after the engine stopped. */
void api_engine_teardown(ApiContext *ctx);

/* The engines serving requests (1 + --engines' extra ones) and engine k
 * (0: ctx->engine). */
int api_engines_count(const ApiContext *ctx);
EngineShared *api_engine_at(ApiContext *ctx, int k);

/* --isolate-engine (api/engine_child.h). The names a job's JobSpec carries
 * (its grammar's GBNF, its adapter's name) and the payload its exclusive
 * body reads; and, in the engine process, the job built back from a spec
 * (NULL when this server cannot run it there). */
struct JobSpecRefs;
struct JobSpecRead;
void api_job_refs(ApiContext *ctx, const EngineJob *job, struct JobSpecRefs *refs);
EngineJob *api_job_from_spec(ApiContext *ctx, int eng, const EngineJob *spec,
                             struct JobSpecRead *rd);
/* The outputs a finished job hands back besides its EpDone (an encoder
 * job's result, a pooled row's state, a causal reranker's row's scores: a
 * malloc'd *out, NULL for none), in the engine process; and the server's
 * read of them into its job. */
void api_job_output(const ApiContext *ctx, const EngineJob *job, void **out, size_t *len);
void api_job_take_output(ApiContext *ctx, EngineJob *job, const void *out, size_t len);

/* Stops a server that api_server_start() started: it accepts no more
 * connections, its requests are drained, its thread is joined, and what it
 * holds is freed. Nothing when none is started. */
void api_server_stop(ApiContext *ctx);

#endif /* TN_API_SERVER_H */
