#ifndef DAVROS_QUANT_FIT_H
#define DAVROS_QUANT_FIT_H

/*
 * quant/fit: the fit mode (docs/design/fit-quantization.md, ROADMAP 5.12):
 * quantize a high-precision model so it fits a memory budget, choosing a
 * type for every weight matrix with the least predicted damage, and cache
 * the result.
 *
 *   1. items: every tensor quant/quant_mix.h quantizes; its options are the
 *      code family's types (fit_codes_*) that fit its rows, less its floor
 *      (the output head, a tied token embedding and a MoE layer's shared
 *      expert at least Q6_K).  A MoE layer's routed experts are one stacked
 *      tensor per projection, so every expert of a layer takes one type,
 *      and its gate and up tensors are one item (FitItem.also); the router
 *      (ffn_gate_inp) stays F32;
 *   2. prices: each option's bytes on the device the tensor runs on
 *      (fit_price): the file bytes on disk; resident bytes in RAM or VRAM,
 *      where the loaders expand some types (a quantized token embedding to
 *      F32, the GPU modules Q2_K/Q3_K/Q5_K to Q8_0);
 *   3. sensitivity: a LookAtMyQuant measurement file (quant/fit_sens.h) or
 *      the proxy (quant/fit_proxy.h);
 *   4. the plan: quant/fit_plan.h's knapsack, one per device;
 *   5. the file: quant/requant.h with the plan's types, the plan in its
 *      davros.fit.* metadata, written to the cache atomically.
 *
 * The cache is keyed by what determines the plan (fit_cache_key): the
 * source's identity (src_model_id), the budget, the target, the code
 * family, the sensitivity source and the importance matrix, and
 * FIT_QUANT_VERSION.  The plan itself is known only after the costly steps,
 * so it is stored in the file (davros.fit.plan_id), not in its name.
 */

#include "core/src_tensor.h"
#include "quant/fit_plan.h"
#include "quant/imatrix.h"
#include "quant/trellis_hessian.h"
#include "threading/thread_pool.h"

#include <stdint.h>

/* Bump when the quantizers, the proxy, the priors or the floors change
 * what a plan or a file holds: old cache entries stop matching. */
#define FIT_QUANT_VERSION 8

typedef enum { FIT_TARGET_RAM = 0, FIT_TARGET_VRAM = 1, FIT_TARGET_DISK = 2 } FitTarget;

/* "ram", "vram", "disk"; -1 for anything else. */
int fit_target_parse(const char *s);
const char *fit_target_name(int target);

/* A code family's types (GGUFType) into types (FIT_MAX_OPTIONS of room),
 * cheapest first; the count, or -1 for an unknown family.  Families:
 * "kquant" (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, F16). */
int fit_codes_types(const char *codes, int *types);

/* "kquant" ... for --help and errors. */
const char *fit_codes_list(void);

/* "6GB", "6000MB", "5.5GiB", "800MiB", "6G", "270590336" (bytes, or with
 * a B), units in any case: bytes into *out.  GB and MB are powers of ten,
 * GiB and MiB of two.  Decimal digits only (no hex, no exponent).  0, or -1
 * when s is not a size. */
int fit_parse_size(const char *s, int64_t *out);

/* The GPU module a run's GPU tensors go to, for their VRAM prices: Vulkan
 * holds Q2_K, Q3_K, Q5_K and Q4_0..Q5_1 as Q8_0; CUDA (and HIP, built from
 * the same sources) the same, but Q4_0 and Q5_0 as they are (row 5-77). */
typedef enum { FIT_GPU_VULKAN = 0, FIT_GPU_CUDA = 1 } FitGpuKind;

/* The kind of a --device string: FIT_GPU_CUDA for cuda and hip (with or
 * without a :N suffix), else FIT_GPU_VULKAN (NULL included). */
int fit_gpu_kind(const char *device);

/* Bytes tensor t costs as type on target: see the header comment.  tied:
 * the model has no output.weight (token_embd is also the head).  gpu_kind:
 * the module holding it when target is FIT_TARGET_VRAM.  0 when the type
 * does not fit the tensor's rows. */
uint64_t fit_price(const SrcTensor *t, int type, int target, int tied, int gpu_kind);

/* One tensor of the plan, or two that must share a type. */
typedef struct {
    const char *name;
    /* A second tensor the plan gives the same type, its bytes in every
     * option's cost: a MoE layer's ffn_up_exps beside its ffn_gate_exps
     * (the loader requires one type for both).  NULL otherwise. */
    const char *also;
    int n_opt;
    int type[FIT_MAX_OPTIONS]; /* GGUFType, cheapest first */
    FitOption opt[FIT_MAX_OPTIONS];
    int device; /* 0, or 1 for the GPU part of a layer split */
    int gpu_types; /* the run has a GPU: only types its module reads (see fit_items_build) */
    int gpu_kind; /* FitGpuKind of that GPU, for VRAM prices */
    int choice; /* index into type after planning */
    int measured; /* the loss came from a measurement file */
} FitItem;

typedef struct {
    FitItem *items;
    int n;
    uint64_t fixed[2]; /* bytes of the tensors that are not quantized, per device */
    int tied;
} FitItems;

/* FitGpu.from for a run with every layer on one GPU (one budget, the
 * GPU's). */
#define FIT_GPU_ALL (-2)

/* Where a run's GPU tensors go: from (FIT_GPU_ALL, or the first GPU layer
 * of a split) and the module's kind (FitGpuKind). */
typedef struct {
    int from;
    int kind;
} FitGpu;

/* Every quantizable tensor of m with its options, priced on target.  gpu
 * NULL (or from -1): no tensor is on a GPU.  With gpu->from >= 0 a tensor
 * of layer >= from (and output.weight) is on device 1, the GPU; with
 * FIT_GPU_ALL every tensor is on the GPU and on device 0.  A tensor on the
 * GPU is priced as gpu->kind holds it in VRAM (its file bytes when target
 * is disk).  When the run has a GPU at all, no tensor
 * is offered a trellis code and no routed expert a type the GPU's expert
 * kernels do not read: the GPU module checks every layer's types before it
 * takes any (vk_model_supported), the CPU part of a split included.  Losses
 * are zero until a sensitivity source fills them.  0, or -1 with a
 * message. */
int fit_items_build(FitItems *it, const SrcModel *m, const char *codes, int target,
                    const FitGpu *gpu);

/* The bytes of the cheapest (lo) and the dearest (hi) plan per device,
 * fixed bytes included. */
void fit_items_bounds(const FitItems *it, uint64_t lo[2], uint64_t hi[2]);

/* An absolute budget of total bytes for a plan on two devices, as budget[d]
 * per device: each device gets its cheapest plan, and the room above both
 * is shared in proportion to what each device could still spend.  0, or -1
 * with a message when total is below the cheapest plan of both. */
int fit_items_split(const FitItems *it, uint64_t total, uint64_t budget[2]);
void fit_items_free(FitItems *it);

/* The knapsack per device: budget[d] bytes (fixed bytes included) for
 * device d.  0, or -1 with a message (a budget below the cheapest plan). */
int fit_items_plan(FitItems *it, const uint64_t budget[2], int n_devices);

/* Refuses a plan the run's GPU cannot take: with a GPU in the run, a
 * trellis code or an expert type its expert kernels do not read on any
 * tensor.  0, or -1 naming the first such tensor. */
int fit_items_check(const FitItems *it);

/* Sums of the chosen options: bytes per device (fixed included) and loss. */
void fit_items_totals(const FitItems *it, uint64_t cost[2], double *loss);

/* What determines a plan, hashed for the cache file's name. */
typedef struct {
    uint64_t src_id; /* src_model_id() */
    uint64_t budget[2]; /* bytes per device */
    int target, n_devices, gpu_from;
    int gpu_kind; /* FitGpuKind; hashed only when CUDA, so CPU and Vulkan names stay */
    char codes[16];
    uint64_t sens_id; /* content hash of --fit-sens, 0 for the proxy */
    uint64_t imatrix_id; /* content hash of the importance matrix, 0 for none */
} FitKey;

uint64_t fit_cache_key(const FitKey *k);

/* --fit auto's budget moves with free RAM between two starts, so the plan
 * is made for a budget rounded down to one of FIT_AUTO_STEPS steps between
 * a device's cheapest plan lo and its dearest hi (fit_items_bounds), and
 * two starts in the same step share a cache file.  fit_budget_step: the
 * step of budget (FIT_AUTO_STEPS for budget >= hi), -1 below lo.
 * fit_step_budget: the budget step j plans for. */
#define FIT_AUTO_STEPS 16
int fit_budget_step(uint64_t budget, uint64_t lo, uint64_t hi);
uint64_t fit_step_budget(int j, uint64_t lo, uint64_t hi);

/* What fit_file_check reads from a cached file. */
typedef struct {
    uint64_t cost[2]; /* davros.fit.cost, cost_gpu */
    char sensitivity[32]; /* davros.fit.sensitivity */
    int calib; /* davros.fit.ldlq: trellis tensors by block LDLQ (--fit-calib) */
    char why[GGUF_MAX_KEY_LEN + 64]; /* why the file is unusable (may name a tensor) */
} FitFileInfo;

/* Checks a cached fit file before it is used: it parses as a GGUF, every
 * tensor lies inside the file (a truncated copy fails), and it holds this
 * FIT_QUANT_VERSION's davros.fit.* keys with davros.fit.key == key.  0 and
 * *out filled; -1 when there is no file; -2 when it is unusable (out->why
 * says why). */
int fit_file_check(const char *path, uint64_t key, FitFileInfo *out);

/* The identity of a comma-separated list of files (--fit-sens a,b): a hash
 * of each file's content, in order, into *out; 0 for a NULL list.  0, or -1
 * with a message when a listed file cannot be read. */
int fit_files_id(const char *list, uint64_t *out);

/* Everything fit_write needs besides the items. */
typedef struct {
    const char *src_path, *out_path; /* out_path is written via a temp file and renamed */
    const char *imatrix_path; /* NULL: no importance weights */
    const char *sens_kind; /* "proxy" or "lookatmyquant" */
    const FitKey *key;
    int threads;
    /* Trellis tensors of the plan by block LDLQ on these calibration inputs
     * (quant/trellis_hessian.h, as --quantize --calib); NULL: the per-row
     * encoder.  Borrowed. */
    const TrhSource *calib;
} FitWriteOptions;

/* Quantizes the source to the plan (quant/requant.h) into out_path, the
 * plan in the davros.fit.* keys.  0, or -1 with a message (no file left). */
int fit_write(const FitWriteOptions *o, const FitItems *it);

/* --fit-show: prints a fit file's plan (its davros.fit.* keys and the
 * tensors per type).  The process exit code. */
int fit_show(const char *path);

#endif /* DAVROS_QUANT_FIT_H */
