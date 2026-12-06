#ifndef DAVROS_ENGINE_PLACEMENT_CACHE_H
#define DAVROS_ENGINE_PLACEMENT_CACHE_H

/*
 * engine/placement_cache: --placement auto's decision, kept on disk across
 * restarts (ROADMAP 3.18, 2026-11-25).
 *
 * The stable rule (placement_pick_stable) costs several probe rounds at
 * start-up, and even it can land on either side of a gain that sits on its
 * band's edge. A restart of the same server on the same host reuses the
 * decision instead: same choice, same text, no probe. The key is what
 * changes a device's measured speed or the choice itself: the model's
 * content (the identity --kv-disk-dir and --fit use), the CPU and each
 * device's name and driver version, the thread count, --parallel, the rows
 * a step, --gpu-layers and the rule's constants (margin, noise floor,
 * rounds, the extra rounds' limit, and their band's deviations and slack).
 * --placement-reprobe measures again and replaces the entry.
 *
 * One file per key, "<dir>/<16 hex digits of the key>", one line of text:
 *   davros-placement 3 <key> <pick> <cpu_rows> <rounds> <tps gpu> <tps cpu> <tps data>
 *       <cpu comparison> <data comparison> <t1 cpu> <tn cpu> <t1 gpu> <tn gpu>
 *       <drag gpu> <drag cpu> <probe rows>
 * a comparison being "<a> <b> <gain> <spread> <need> <won>"; doubles as C99
 * hex floats.
 * dir: $DAVROS_CACHE_DIR/placement, $XDG_CACHE_HOME/davros/placement or
 * ~/.cache/davros/placement.
 */

#include "engine/placement.h"

#include <stddef.h>
#include <stdint.h>

/* What the cache key covers. Strings are copied into the hash, not kept. */
typedef struct {
    uint64_t    model_id;     /* kv_disk_file_id of the model file, or src_model_id */
    const char *cpu;          /* the CPU model name */
    const char *device;       /* the accelerator's name */
    const char *driver;       /* its DvBackendOps.device_driver line */
    const char *backend;      /* "vulkan", "cuda" */
    int         threads;      /* the CPU thread pool's participants */
    int         slots;        /* --parallel */
    int         rows;         /* rows a step */
    int         gpu_layers;   /* --gpu-layers, or GPU_LAYERS_UNSET */
} PlacementKey;

/* What the cache keeps: the decision, its comparisons, and the probe
 * numbers data mode's admission needs (ApiContext's probe fields). */
typedef struct {
    PlacementChoice choice;
    double t1[2], tn[2];      /* step seconds at 1 and probe_rows rows; [0] the CPU, [1] the GPU */
    double drag[2];           /* [0] how much the CPU slows the GPU, [1] the reverse */
    int    probe_rows;
} PlacementEntry;

/* The key's 64-bit hash. gpu_attention: --gpu-attention ("head", "gqa"
 * or NULL); only gqa changes the key. */
uint64_t placement_cache_key(const PlacementKey *k, const char *gpu_attention);

/* The cache directory into buf (created, with its parents). 0, or -1 when
 * there is no home or the directory cannot be made. */
int placement_cache_dir(char *buf, size_t cap);

/* 1 with *e filled when dir holds a well-formed entry for key, else 0.
 * Well-formed: every mode index in range, every number finite, and data's
 * CPU requests at most slots (--parallel). */
int placement_cache_load(const char *dir, uint64_t key, int slots, PlacementEntry *e);

/* Writes the entry for key (temp file and rename). 0 or -1. */
int placement_cache_save(const char *dir, uint64_t key, const PlacementEntry *e);

/* auto's layer split for a model that does not fit the GPU (2026-12-02):
 * the GPU's layer count (plan_split) and the request count from which the
 * pipeline pays (plan_pipeline; 0: never), cached under its own key (the
 * PlacementKey's, with "split" and --gpu-attention after the backend) in a
 * file of its own:
 *   davros-placement-split 3 <key> <gpu_layers> <pipe_min>
 * A cached split skips both probes, about a second each on floki's RTX
 * and tens of seconds on a UHD 630. */
typedef struct {
    int gpu_layers;   /* 0 (the CPU alone beat every split) .. the model's layers - 1 */
    int pipe_min;     /* ctx->pipe_min_jobs: 0 (never) or a request count */
} PlacementSplit;

/* gpu_attention: --gpu-attention ("head", "gqa" or NULL), in the key. */
uint64_t placement_split_key(const PlacementKey *k, const char *gpu_attention);
/* An encoder's device-or-CPU decision (row 5-90), kept as a
 * PlacementEntry (placement_cache_load and _save) under its own key: the
 * PlacementKey's with "encoder". */
uint64_t placement_enc_key(const PlacementKey *k);
/* 1 with *e filled when dir holds a well-formed split for key (gpu_layers
 * in 0..n_layers - 1, pipe_min in 0..PLACEMENT_SPLIT_PIPE_MAX), else 0.
 * pipe_min may exceed --parallel: plan_pipeline probes up to 16 rows. */
#define PLACEMENT_SPLIT_PIPE_MAX 1024
int placement_split_load(const char *dir, uint64_t key, int n_layers, PlacementSplit *e);
int placement_split_save(const char *dir, uint64_t key, const PlacementSplit *e);

/* The MoE split's two-group decision (2026-12-04, Vulkan's overlap probe:
 * about 12 whole steps where two groups lose, 72 where they win to 64
 * rows), cached under its own key (the PlacementKey's with "moe-split",
 * --gpu-attention, the host layers' mask and --expert-stream, which
 * changes the probe's row limit) in a file of its own:
 *   davros-placement-moe 1 <key> <groups_rows>
 * groups_rows: 0 (one group) or 2 .. PLACEMENT_MOE_ROWS_MAX. */
#define PLACEMENT_MOE_ROWS_MAX 4096
uint64_t placement_moe_key(const PlacementKey *k, const char *gpu_attention,
                           const unsigned char *host_layers, int n_layers, int streamed);
/* 1 with *rows set when dir holds a well-formed entry for key, else 0. */
int placement_moe_load(const char *dir, uint64_t key, int *rows);
int placement_moe_save(const char *dir, uint64_t key, int rows);

#endif /* DAVROS_ENGINE_PLACEMENT_CACHE_H */
