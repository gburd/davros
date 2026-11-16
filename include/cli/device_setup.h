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

/* Frees the parts and closes the devices. After the engine stopped. */
void device_teardown(ApiContext *ctx);

/* --list-devices: the kernel's accelerator nodes and the Vulkan module's
 * devices, on stdout. Returns the exit code (1 when no Vulkan). */
int device_list(void);

#endif /* DAVROS_CLI_DEVICE_SETUP_H */
