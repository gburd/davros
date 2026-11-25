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

typedef struct {
    const char *device;         /* --device: "vulkan" or "vulkan:N" */
    int         gpu_layers;     /* --gpu-layers: layers on the accelerator, or GPU_LAYERS_UNSET
                                 * (auto may split) or GPU_LAYERS_ALL (cli/args.h) */
    const char *gpu_attention;  /* --gpu-attention: "head", "gqa" or NULL */
    const char *model_path;     /* the model file (its size estimates the weights) */
    int         slots;          /* --parallel */
    int         rows;           /* rows per step */
    const char *placement;      /* --placement auto|single|data|layers (NULL = auto) */
    int         reprobe;        /* --placement-reprobe: measure again, replace the cached decision */
    uint64_t    model_id;       /* the model's content identity (placement cache key; 0: no cache) */
    int         threads;        /* the CPU thread pool's participants (placement cache key) */
} DeviceSetupOptions;

/* Opens the device and creates the parts on ctx (part_ops, part_dev, parts,
 * n_parts and the gpu_* fields). Shortens the context (cfg->seq_len,
 * ctx->server_config.max_tokens_limit) until the accelerator's KV fits in
 * its memory and the CPU part's KV fits the host's KV budget
 * (--kv-ram-fraction, kv_strategy_budget_tokens); max_seq is the context
 * the host allocated. Returns 0, or -1 with the reason printed. On -1
 * nothing is left open. */
int device_setup(ApiContext *ctx, Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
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

/* Frees the parts and closes the devices. After the engine stopped. */
void device_teardown(ApiContext *ctx);

/* --list-devices: the kernel's accelerator nodes and the Vulkan module's
 * devices, on stdout. Returns the exit code (1 when no Vulkan). */
int device_list(void);

#endif /* DAVROS_CLI_DEVICE_SETUP_H */
