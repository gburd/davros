#ifndef DAVROS_CLI_DEVICE_SETUP_H
#define DAVROS_CLI_DEVICE_SETUP_H

/*
 * cli/device_setup: --device, --gpu-layers and --list-devices on the
 * device interface (backend/backend.h, 2026-11-15). The server's model is
 * placed as parts in layer order: the CPU takes the first layers and the
 * accelerator the last gpu_layers (llama.cpp's -ngl rule), so the
 * accelerator part runs the classifier.
 */

#include "api/api_server.h"
#include "cli/args.h"
#include "core/gguf_reader.h"

typedef struct {
    const char *device;         /* --device: "vulkan" or "vulkan:N" */
    int         gpu_layers;     /* --gpu-layers: layers on the accelerator, or GPU_LAYERS_UNSET
                                 * (auto may split) or GPU_LAYERS_ALL (cli/args.h) */
    const char *gpu_attention;  /* --gpu-attention: "head", "gqa" or NULL */
    const char *model_path;     /* the model file (its size estimates the weights) */
    int         slots;          /* --parallel */
    int         rows;           /* rows per step */
    int         rows_given;     /* --parallel-batch was given (else the MoE split picks its rows) */
    const char *placement;      /* --placement auto|single|data|layers (NULL = auto) */
    int         reprobe;        /* --placement-reprobe: measure again, replace the cached decision */
    uint64_t    model_id;       /* the model's content identity (placement cache key; 0: no cache) */
    int         threads;        /* the CPU thread pool's participants (placement cache key) */
    /* --gpu-layers n1,n2,...: layers per --device list entry, in order
     * (layer_list_n 0: not given; device_setup_multi measures). */
    const int  *layer_list;
    int         layer_list_n;
    const char *layer_list_str; /* as written, for messages */
    /* --isolate-engine: the device module runs in a child process
     * (backend/isolate.h); the parent's Config and the model file name
     * the model the child loads again. */
    int           isolate;
    const Config *loaded_cfg;   /* the Config as the loader returned it */
    const char   *simd_force;   /* TN_FORCE_BACKEND as main() set it (NULL: auto) */
    /* --tensor-parallel: devices per tensor-parallel group (1 or 0: none);
     * a --device list is taken in runs of this many, one part each. */
    int         tp;
    int         cpu_moe;        /* --cpu-moe / --n-cpu-moe (CPU_MOE_*, cli/args.h) */
    /* --override-tensor specs (checked by parse_args) and the GGUF names
     * they match (NULL without a GGUF header: overrides are refused). */
    const char *const *override_tensor;
    int                n_override_tensor;
    const GGUFHeader  *gguf_hdr;
    long               moe_cache_mib;   /* --moe-cache-mib (MOE_CACHE_AUTO: auto) */
    int                ctx_given;       /* --ctx-size was given: a part may not cut it */
} DeviceSetupOptions;

/* The most devices of one --device list (ROADMAP 5.6). */
#define DEVICE_MULTI_MAX 16

/* Opens the device and creates the parts on ctx (part_ops, part_dev, parts,
 * n_parts and the gpu_* fields). Shortens the context (cfg->seq_len,
 * ctx->server_config.max_tokens_limit) until the accelerator's KV fits in
 * its memory and the CPU part's KV fits the host's KV budget
 * (--kv-ram-fraction, kv_strategy_budget_tokens); max_seq is the context
 * the host allocated. Returns 0, or -1 with the reason printed. On -1
 * nothing is left open. */
int device_setup(ApiContext *ctx, Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                 ThreadPool *tp, int max_seq, const DeviceSetupOptions *o);

/* A --device list (ROADMAP 5.6, 2026-11-25): "vulkan:0,vulkan:1",
 * "cuda:0,cuda:1,cuda:2,cuda:3" or "cpu,vulkan:0,...". The devices hold
 * consecutive layer ranges in list order (cpu, when listed, first: it
 * embeds), each keeps its layers' KV, the rows pass between them as host
 * hidden states, and each part runs on its own device thread. The split
 * is o->layer_list when given, else each device's free memory and its
 * probed step time (placement_split_n). Mode: single (the parts in turn),
 * layers (the two-group pipeline), auto (the pipeline from the request
 * count placement_pipe_min_n gives, else single); data is refused.
 * Called by device_setup for a list. Returns 0, or -1 with the reason
 * printed and nothing left open. */
int device_setup_multi(ApiContext *ctx, Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                       ThreadPool *tp, int max_seq, const DeviceSetupOptions *o);

/* --fit auto (quant/fit.h): the bytes the weights may take on each device
 * the run uses, before the model is loaded.  The run's other needs come off
 * first: the KV of slots x ctx positions at --kv-type, the step scratch
 * (logits of `rows` rows, FIT_SCRATCH_BYTES of buffers) and a 10% margin.
 * On the CPU (device NULL or "cpu") budget[0] is that much of the free
 * RAM; with a GPU device, budget[0] is the GPU's (85% of its memory, as
 * fit_context counts) and *n_dev 1, or, with gpu_layers below the layer
 * count, budget[0] the CPU's for layers [0, n - gpu_layers) and budget[1]
 * the GPU's for the rest, *gpu_from = n - gpu_layers and *n_dev 2.
 * Returns 0, or -1 with the reason printed. */
#define FIT_SCRATCH_BYTES ((uint64_t)256 << 20)
int device_fit_budget(const char *device, const Config *cfg, const MoEConfig *mc, int slots,
                      int ctx, int rows, int gpu_layers, uint64_t budget[2], int *n_dev,
                      int *gpu_from);

/* The bytes a part on (ops, d) may take before its margin (device_part_room):
 * the device's free bytes (its size when it cannot say), and no more than
 * the RAM the process may still take for a device whose memory is host
 * RAM (an integrated GPU). Shared by device_setup and device_setup_multi. */
size_t device_room(const DvBackendOps *ops, DvDevice *d);

/* The attention kernel --gpu-attention asks a GPU part for (DvAttention):
 * DV_ATTN_GQA for "gqa", else DV_ATTN_HEAD. */
int device_attention(const DeviceSetupOptions *o);

/* A GPU part to size (device_part_bytes): layers [l0, l1), its context and
 * rows a step, the model file's bytes (the estimate without a count), the
 * attention kernel it takes at create, and the sequences it holds (a
 * recurrent model's state is per sequence, not per position). */
typedef struct {
    int    l0, l1;
    int    max_seq, rows;
    size_t file;
    int    attention;   /* device_attention's; the module's count sees it from ABI 20 */
    int    slots;       /* 0 counts as 1 */
} GpuPartSize;

/* What a part on (ops, gd) holds besides its KV: the backend's count
 * (part_fixed_bytes: the weights as the device stores them and its
 * scratch) where it has one, else the file's share of the layers and an
 * F16 classifier. Shared by device_setup and device_setup_multi. */
size_t device_part_bytes(const DvBackendOps *ops, DvDevice *gd, const Config *cfg,
                         const TransformerWeights *w, const MoEConfig *mc, const GpuPartSize *ps);

/* The bytes of room (device_room's) a part and its KV may take on (ops,
 * d): room less a fixed 512 MiB where the backend counts its parts
 * (part_fixed_bytes) and the device has its own memory and says how much
 * is free, else 85% of it, the margin an estimate, a host-memory device
 * or a device's whole size needs. */
size_t device_part_room(const DvBackendOps *ops, DvDevice *d, size_t room);

/* The positions per request a part of ps's layers holds on (ops, gd) for
 * `slots` requests: ps->max_seq when the part (device_part_bytes at that
 * context) and the KV of slots requests fit room, else the largest
 * multiple of 256 below it that fits; 0 when not even min(256,
 * ps->max_seq) fits, and the part is refused before part_create allocates
 * past the heap. Each try counts the part at its own context, as a
 * backend's scratch can depend on it. */
int device_part_ctx(const DvBackendOps *ops, DvDevice *gd, const Config *cfg,
                    const TransformerWeights *w, const MoEConfig *mc, const GpuPartSize *ps,
                    size_t room, int slots);

/* A part's context per request (ctx_len) below the one the host allocated
 * (max_seq), after the caller printed the part's line: with --ctx-size
 * given (o->ctx_given) an Error on stderr and -1, as a prompt longer than
 * ctx_len would be refused; else a Warning on stderr and 0. who names
 * what holds it ("GPU's memory", "CPU part's KV budget"). Shared by
 * device_setup and device_setup_multi. */
int device_ctx_cut(const DeviceSetupOptions *o, const char *who, int ctx_len, int max_seq);

/* --isolate-engine: starts the device process with module `name` ("vulkan",
 * "cuda", "hip"; "cpu-isolated" for tests) and returns its proxy ops, or
 * NULL with the reason in err. Once per server: a --device list opens its
 * other entries' devices through the same ops (one child holds them all). */
const DvBackendOps *device_isolate_load(const char *name, const DeviceSetupOptions *o,
                                        ThreadPool *tp, char *err, size_t cap);

/* Records in ctx->part_kv the KV cache each part holds, for /v1/config: a
 * CPU part's is --kv-type's; a device's is read from its kv_bytes_per_pos
 * (64, 32 or 17 sixteenths of a byte an element: "f32", "f16", "i8";
 * NULL for any other count). Once, after device_setup: an isolated
 * device's count is a call to its process. */
void device_note_kv_types(ApiContext *ctx, const Config *cfg, const MoEConfig *mc);

/* Records in ctx->part_kernels the kernels each part runs, for /v1/config,
 * and prints a "[kernels]" line for each. Once, after device_setup. */
void device_note_kernels(ApiContext *ctx, const Config *cfg);

/* Frees the parts and closes the devices. After the engine stopped. */
void device_teardown(ApiContext *ctx);

/* --list-devices: the kernel's accelerator nodes and the Vulkan module's
 * devices, on stdout. Returns the exit code (1 when no Vulkan). */
int device_list(void);

#endif /* DAVROS_CLI_DEVICE_SETUP_H */
