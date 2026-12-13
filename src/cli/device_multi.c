/*
 * cli/device_multi.c: a model's layers over several devices (ROADMAP 5.6,
 * 2026-11-25). See cli/device_setup.h device_setup_multi.
 *
 * The devices of a --device list hold consecutive layer ranges in list
 * order: the first takes layers [0, n0) and embeds the tokens, the last
 * takes the final range and runs the output layer. Between devices a
 * step's rows travel as hidden states in host memory (the backend ABI's
 * DvStep.x), and each device keeps the KV of its own layers. The engine
 * runs each part on its own device thread (cpu0, gpu0 .. gpuK) and the
 * layer pipeline's groups, one per part, keep them all busy at once.
 *
 * The split comes from --gpu-layers when it lists one count per device,
 * else from each device's free memory (DvBackendOps.device_free) and a
 * probe of its step time for two layer ranges at the load the server
 * will run (placement_split_n). The whole thing stays out of
 * --placement auto's choice logic: auto with a device list asks this file
 * for the split and the pipeline's start, as device_setup does for one
 * GPU.
 */
#include "cli/device_setup.h"
#include "engine/placement.h"

#include "backend/cpu_backend.h"
#include "core/src_tensor.h"
#include "kv_cache/kv_strategy.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xtc.h>

/* One device of the list, opened; with --tensor-parallel n, one run of n
 * devices of one backend, which holds one part (DvBackendOps.part_create_tp):
 * dev is the first, tp_dev[0..tp-1] all of them, room the smallest one's
 * (each holds a share of every layer). */
typedef struct {
    const DvBackendOps *ops;
    DvDevice           *dev;
    char                spec[40];   /* as written: "vulkan:1", "cpu"; a run: its first "+n" */
    int                 is_cpu;
    int                 exact;      /* the backend counts a part's bytes (part_fixed_bytes) */
    int                 attention;  /* DvPartSpec.attention its parts take (dv_spec_attention) */
    size_t              room;       /* bytes its weights and KV may take (a run: on each device) */
    int                 tp;         /* devices in the run (0 or 1: one device) */
    DvDevice           *tp_dev[DV_TP_MAX];
} MultiDev;

/* What a device keeps free beside the probe part (device_part_room's
 * reserve, which the part's own room already left out). */
#define MULTI_RESERVE ((size_t)512 << 20)
/* Contexts are whole multiples of this, down to one. */
#define MULTI_CTX_STEP 256

/* Splits a comma list into at most cap items (each into item[i], at most
 * item_cap bytes). Returns the count, or -1 for an empty item or too many. */
static int split_list(const char *s, char item[][40], int cap) {
    int n = 0;
    while (s && *s) {
        const char *c = strchr(s, ',');
        size_t len = c ? (size_t)(c - s) : strlen(s);
        if (len == 0 || len >= 40 || n >= cap) return -1;
        memcpy(item[n], s, len);
        item[n][len] = '\0';
        n++;
        s = c ? c + 1 : NULL;
        if (c && !*s) return -1;
    }
    return n;
}

/* The backend name and index of one item: "vulkan:1" -> vulkan, 1. */
static void parse_item(const char *item, char *name, size_t cap, int *index) {
    const char *colon = strchr(item, ':');
    size_t n = colon ? (size_t)(colon - item) : strlen(item);
    if (n >= cap) n = cap - 1;
    memcpy(name, item, n);
    name[n] = '\0';
    *index = colon ? atoi(colon + 1) : -1;
}

static void close_one(MultiDev *di) {
    if (di->tp > 1) {
        for (int k = di->tp - 1; k >= 0; k--)
            if (di->tp_dev[k]) di->ops->close(di->tp_dev[k]);
    } else if (di->dev) {
        di->ops->close(di->dev);
    }
    di->dev = NULL;
    memset(di->tp_dev, 0, sizeof(di->tp_dev));
}

static void close_all(MultiDev *d, int n) {
    for (int i = n - 1; i >= 0; i--) close_one(&d[i]);
}

/* --tensor-parallel n: the opened devices d[0..*nd) in runs of n, each run
 * one entry (in place: d[k] holds run k). Every device of a run is a GPU
 * of one backend that has part_create_tp and takes the model split n
 * ways. Returns 0, or -1 with the reason printed and everything closed. */
static int group_runs(MultiDev *d, int *nd, int n, const Config *cfg, const TransformerWeights *w,
                      const MoEConfig *mc, const char *list) {
    if (n <= 1) return 0;
    const char *why = NULL;
    if (n > DV_TP_MAX) why = "at most " DV_TP_MAX_STR " GPUs a group";
    else if (*nd % n) why = "the device list is not a whole number of groups";
    for (int i = 0; !why && i < *nd; i++)
        if (d[i].is_cpu || d[i].ops != d[i - i % n].ops || !dv_op_has(d[i].ops, tp_supported) ||
            !dv_op_has(d[i].ops, part_create_tp) || !dv_op_has(d[i].ops, tp_fixed_bytes) ||
            !dv_op_has(d[i].ops, tp_kv_bytes_per_pos))
            why = "every device of a group is a GPU of one backend that runs tensor parallel "
                  "(cuda)";
    if (!why) why = d[0].ops->tp_supported(cfg, w, mc, n);
    if (why) {
        fprintf(stderr, "Error: --device %s with --tensor-parallel %d: %s\n", list, n, why);
        close_all(d, *nd);
        return -1;
    }
    int runs = *nd / n;
    for (int k = 0; k < runs; k++) {
        MultiDev run = d[k * n];
        size_t room = run.room;
        for (int j = 0; j < n; j++) {
            run.tp_dev[j] = d[k * n + j].dev;
            if (d[k * n + j].room < room) room = d[k * n + j].room;
        }
        run.tp = n;
        run.room = room;
        run.exact = 1;
        snprintf(run.spec, sizeof(run.spec), "%.30s+%d", d[k * n].spec, (n - 1) % 10); /* n <= 8 */
        d[k] = run;
    }
    for (int k = runs; k < *nd; k++) memset(&d[k], 0, sizeof(d[k]));
    *nd = runs;
    return 0;
}

/* Opens every device of the list and checks each can run the model.
 * Returns 0, or -1 with the reason printed and nothing left open. */
static int open_all(const char *list, const Config *cfg, const TransformerWeights *w,
                    const MoEConfig *mc, ThreadPool *tp, const DeviceSetupOptions *o, MultiDev *d,
                    int *n_out) {
    char item[DEVICE_MULTI_MAX][40];
    int n = split_list(list, item, DEVICE_MULTI_MAX);
    if (n < 2) {
        fprintf(stderr, "Error: --device %s: a list of 2 to %d devices, separated by commas\n", list,
                DEVICE_MULTI_MAX);
        return -1;
    }
    memset(d, 0, (size_t)n * sizeof(*d));
    /* --isolate-engine: one device process runs one module, and every
     * entry's device opens in it (iso_name: that module). The entries are
     * checked before the process starts. */
    char iso_name[32] = "";
    const DvBackendOps *iso_ops = NULL;
    for (int i = 0; o->isolate && i < n; i++) {
        char name[32];
        int index;
        parse_item(item[i], name, sizeof(name), &index);
        if (strcmp(name, "cpu") == 0 || (i > 0 && strcmp(name, iso_name) != 0)) {
            fprintf(stderr, "Error: --device %s with --isolate-engine: every entry a GPU of one "
                    "backend (its device process runs one module), not %s\n", list, item[i]);
            return -1;
        }
        snprintf(iso_name, sizeof(iso_name), "%s", name);
    }
    for (int i = 0; i < n; i++) {
        char name[32], err[512] = "";
        int index;
        parse_item(item[i], name, sizeof(name), &index);
        snprintf(d[i].spec, sizeof(d[i].spec), "%s", item[i]);
        /* By backend and index, so vulkan:0 and vulkan:00 are one device;
         * an entry without an index gets the warning below instead (cpu
         * can only come first). */
        for (int j = 0; j < i; j++) {
            char nj[32];
            int ij;
            parse_item(d[j].spec, nj, sizeof(nj), &ij);
            if (index >= 0 && ij == index && strcmp(nj, name) == 0) {
                fprintf(stderr, "Error: --device %s: %s is listed twice\n", list, item[i]);
                close_all(d, i);
                return -1;
            }
        }
        d[i].is_cpu = strcmp(name, "cpu") == 0;
        if (d[i].is_cpu && i != 0) {
            /* The CPU embeds (layer 0 on the host is free) and its pool
             * belongs to one thread: first in the list or not at all. */
            fprintf(stderr, "Error: --device %s: cpu goes first in a device list\n", list);
            close_all(d, i);
            return -1;
        }
        if (o->isolate && !iso_ops) iso_ops = device_isolate_load(name, o, tp, err, sizeof(err));
        d[i].ops = o->isolate ? iso_ops
                   : d[i].is_cpu ? dv_backend_cpu() : dv_backend_load(name, err, sizeof(err));
        if (!d[i].ops) {
            fprintf(stderr, "Error: --device %s: %s\n", item[i], err);
            close_all(d, i);
            return -1;
        }
        if (d[i].is_cpu) cpu_backend_set_pool(tp);
        d[i].dev = d[i].ops->open(d[i].is_cpu ? 0 : index, err, sizeof(err));
        const char *why = d[i].dev ? d[i].ops->supported(d[i].dev, cfg, w, mc) : err;
        if (!d[i].dev || why) {
            fprintf(stderr, "Error: --device %s%s%s%s: %s\n", item[i], d[i].dev ? " (" : "",
                    d[i].dev ? d[i].ops->device_name(d[i].dev) : "", d[i].dev ? ")" : "", why);
            close_all(d, i + 1);
            return -1;
        }
        /* An entry without an index is the backend's default device, which
         * an indexed entry of the list may name too: two parts on one GPU
         * work, but share its memory and time. */
        if (index < 0 && !d[i].is_cpu)
            fprintf(stderr, "Warning: --device %s: %s without an index is the default device, which "
                    "another entry may name too; give indices (--list-devices)\n", list, item[i]);
    }
    *n_out = n;
    return 0;
}

/* The bytes each device may give the model (device_part_room of
 * device_room: its free memory, and free RAM for an integrated GPU). The
 * CPU: unbounded here; its KV is held to the host's budget (fit_ctx). */
static void size_rooms(MultiDev *d, int n, int attention) {
    for (int i = 0; i < n; i++) {
        if (d[i].is_cpu) { d[i].room = (size_t)-1; continue; }
        d[i].exact = dv_op_has(d[i].ops, part_fixed_bytes);
        d[i].attention = dv_spec_attention(d[i].ops, attention);
        d[i].room = device_part_room(d[i].ops, d[i].dev, device_room(d[i].ops, d[i].dev));
    }
}

/* What a part of layers [l0, l1) holding `slots` sequences takes on device di besides its KV: a
 * run's largest rank's share (tp_fixed_bytes), else device_part_bytes()
 * (the backend's count, or the weights as the device stores them). 0 when
 * the backend's count fails (a type it does not take: supported() refused
 * it already). */
static size_t part_fixed(const MultiDev *di, const Config *cfg, const TransformerWeights *w,
                         const MoEConfig *mc, size_t file, int l0, int l1, int max_seq, int rows,
                         int slots) {
    if (di->tp > 1) {   /* a run: its largest rank's share */
        DvPartSpec s = { l0, l1, slots, max_seq, rows, mc, NULL, di->attention };
        size_t most = 0;
        for (int r = 0; r < di->tp; r++) {
            size_t b = di->ops->tp_fixed_bytes(cfg, w, &s, r, di->tp);
            if (b == 0) return 0;
            if (b > most) most = b;
        }
        return most;
    }
    if (di->exact) {
        DvPartSpec s = { l0, l1, slots, max_seq, rows, mc, NULL, di->attention };
        return di->ops->part_fixed_bytes(di->dev, cfg, w, &s);
    }
    const GpuPartSize ps = { l0, l1, max_seq, rows, file, di->attention, slots };
    return device_part_bytes(di->ops, di->dev, cfg, w, mc, &ps);
}

/* KV bytes a position a request of layers [l0, l1) on di: a run's
 * largest rank's share. */
static size_t kv_per_pos(const MultiDev *di, const Config *cfg, const MoEConfig *mc, int l0,
                         int l1) {
    if (di->tp <= 1) return di->ops->kv_bytes_per_pos(di->dev, cfg, mc, l0, l1);
    size_t most = 0;
    for (int r = 0; r < di->tp; r++) {
        size_t b = di->ops->tp_kv_bytes_per_pos(cfg, mc, l0, l1, r, di->tp);
        if (b > most) most = b;
    }
    return most;
}

/* A part of layers [l0, l1) on di: one device's, or a run's over its
 * devices (part_create_tp). NULL with the reason in err. */
static DvPart *part_on(const MultiDev *di, const Config *cfg, const TransformerWeights *w,
                       const DvPartSpec *s, char *err, size_t cap) {
    if (di->tp > 1) return di->ops->part_create_tp(di->tp_dev, di->tp, cfg, w, s, err, cap);
    return di->ops->part_create(di->dev, cfg, w, s, err, cap);
}

/* The most layers device i holds with every request's KV of ctx positions:
 * layers [n - g, n) on the last device (with the classifier), [0, g) on
 * the others, which keep at least one layer for the last. */
static int layers_cap(const MultiDev *di, int last, const Config *cfg, const TransformerWeights *w,
                      const MoEConfig *mc, size_t file, const DeviceSetupOptions *o, int ctx) {
    int n = cfg->n_layers;
    if (di->is_cpu) return n;
    for (int g = last ? n : n - 1; g > 0; g--) {
        int l0 = last ? n - g : 0, l1 = last ? n : g;
        size_t fixed = part_fixed(di, cfg, w, mc, file, l0, l1, ctx, o->rows, o->slots);
        size_t kv = (size_t)o->slots * (size_t)ctx * kv_per_pos(di, cfg, mc, l0, l1);
        if (fixed > 0 && fixed + kv <= di->room) return g;
    }
    return 0;
}

static double secs_now(void) { return (double)xtc_clock_mono() * 1e-9; }

/* One decode step of `rows` rows through a part (from layer 0 when first,
 * else from zero hidden states), fence waited for: seconds, 0 on failure. */
static double step_once(const DvBackendOps *ops, DvPart *p, int rows, int pos, const Config *cfg,
                        int first) {
    int tok[64], ps[64], sl[64];
    if (rows > 64) rows = 64;
    for (int r = 0; r < rows; r++) {
        tok[r] = cfg->bos_token_id >= 0 ? cfg->bos_token_id : 1;
        ps[r] = pos;
        sl[r] = 0;
    }
    float *x = first ? NULL : (float *)calloc((size_t)rows * (size_t)cfg->dim, sizeof(float));
    if (!first && !x) return 0;
    DvStep st = { rows, first ? tok : NULL, x, ps, sl, NULL, NULL };
    double t0 = secs_now();
    int fd = -1, ok = ops->begin(p, &st, &fd) == 0;
    if (ok && fd >= 0) ok = dv_fence_wait(fd) == 0;
    if (ok) ok = ops->end(p) != NULL;
    double t = secs_now() - t0;
    free(x);
    return ok ? t : 0;
}

/* The best of 5 steps after 2 warm-ups (the first builds pipelines, the
 * second lets an idle GPU clock up). Positions 0..6 of slot 0. */
static double step_best(const DvBackendOps *ops, DvPart *p, int rows, const Config *cfg, int first) {
    double best = 0;
    for (int k = 0; k < 2; k++) (void)step_once(ops, p, rows, 0, cfg, first);
    for (int k = 0; k < 5; k++) {
        double t = step_once(ops, p, rows, 1 + k, cfg, first);
        if (t <= 0) return 0;
        if (best == 0 || t < best) best = t;
    }
    return best;
}

/* Device i's cost line at `rows` rows a step: a probe part of a and of b
 * layers (one slot, 64 positions), each ending at the last layer when i
 * is the last device (so it counts the classifier) and starting at layer
 * 0 when i is the first (the embedding), fitted through the two times.
 * Returns 0, or -1 with the reason in err. */
static int probe_cost(const MultiDev *di, int first, int last, const Config *cfg,
                      const TransformerWeights *w, const MoEConfig *mc, int rows, int a, int b,
                      PlacementCost *c, char *err, size_t cap) {
    int n = cfg->n_layers, len[2] = { a, b };
    double t[2] = { 0, 0 };
    for (int k = 0; k < 2; k++) {
        int l0 = last ? n - len[k] : first ? 0 : (n - len[k]) / 2;
        DvPartSpec s = { l0, l0 + len[k], 1, 64, rows, mc, NULL, di->attention };
        DvPart *p = part_on(di, cfg, w, &s, err, cap);
        if (!p) return -1;
        t[k] = step_best(di->ops, p, rows, cfg, l0 == 0);
        di->ops->part_free(p);
        if (t[k] <= 0) {
            snprintf(err, cap, "a probe step failed");
            return -1;
        }
    }
    *c = placement_cost_fit(a, t[0], b, t[1]);
    return 0;
}

/* Every device's layer cap with the KV of ctx positions a request; the
 * layers they hold together. */
static int caps_at(const MultiDev *d, int nd, const Config *cfg, const TransformerWeights *w,
                   const MoEConfig *mc, size_t file, const DeviceSetupOptions *o, int ctx,
                   int *cap) {
    int total = 0;
    for (int i = 0; i < nd; i++) {
        cap[i] = layers_cap(&d[i], i == nd - 1, cfg, w, mc, file, o, ctx);
        total += cap[i];
    }
    return total;
}

/* The layer counts from measurement: each device's cost line at `rows`
 * rows, its layer cap from free memory with the KV of ctx positions a
 * request (lowered in MULTI_CTX_STEP steps, down to one, while the caps
 * hold fewer than the model's layers: fit_ctx then gives the context the
 * split holds), then placement_split_n (the last device keeps at least
 * one layer: it runs the output layer). Returns 0 with layers[] set, or
 * -1 with the reason printed. */
static int plan_counts(const MultiDev *d, int nd, const Config *cfg, const TransformerWeights *w,
                       const MoEConfig *mc, const DeviceSetupOptions *o, int ctx, int *layers) {
    int n = cfg->n_layers, rows = o->rows < 16 ? o->rows : 16;
    if (rows > o->slots) rows = o->slots;
    if (rows < 1) rows = 1;
    int a = n / 8 > 0 ? n / 8 : 1, b = n / 4 > a ? n / 4 : a + 1;
    if (b > n) b = n;
    PlacementCost cost[DEVICE_MULTI_MAX];
    int cap[DEVICE_MULTI_MAX];
    size_t file = src_path_bytes(o->model_path);
    while (caps_at(d, nd, cfg, w, mc, file, o, ctx, cap) < n && ctx > MULTI_CTX_STEP)
        ctx = (ctx - 1) / MULTI_CTX_STEP * MULTI_CTX_STEP;
    for (int i = 0; i < nd; i++) {
        char err[256] = "";
        if (a == b || probe_cost(&d[i], i == 0, i == nd - 1, cfg, w, mc, rows, a, b, &cost[i], err,
                                 sizeof(err)) != 0) {
            fprintf(stderr, "Error: --device %s: could not probe %s (%s); give the split with "
                    "--gpu-layers n1,n2,...\n", o->device, d[i].spec, err[0] ? err : "too few layers");
            return -1;
        }
        printf("[placement] %s (%s): %.2f ms a layer + %.2f ms at %d row%s a step; holds %d of %d "
               "layers at %d positions a request\n",
               d[i].spec, d[i].ops->device_name(d[i].dev), cost[i].per_layer * 1e3,
               cost[i].fixed * 1e3, rows, rows == 1 ? "" : "s", cap[i], n, ctx);
        layers[i] = i == nd - 1 ? 1 : 0;
    }
    double step = 0;
    if (placement_split_n(n, nd, cost, cap, layers, &step) != 0) {
        fprintf(stderr, "Error: --device %s: the devices hold too few of the %d layers with the KV of %d "
                "request%s at %d positions; use a smaller --parallel or --ctx-size\n", o->device, n,
                o->slots, o->slots == 1 ? "" : "s", ctx);
        return -1;
    }
    printf("[placement] layers over the devices:");
    for (int i = 0; i < nd; i++) printf(" %s %d", d[i].spec, layers[i]);
    printf(" (largest stage %.1f ms at %d rows)\n", step * 1e3, rows);
    return 0;
}

/* The context per request (placement_fit_ctx): the largest multiple of
 * MULTI_CTX_STEP up to ctx (ctx itself when it fits) at which every
 * device's part and its KV fit its room, and the CPU's KV the host's KV
 * budget, with each part counted at that context (fit_ctx_at). 0 when not
 * even MULTI_CTX_STEP positions fit. */
static int fit_ctx_at(const MultiDev *d, int nd, const int *layers, const Config *cfg,
                      const TransformerWeights *w, const MoEConfig *mc,
                      const DeviceSetupOptions *o, int ctx);
static int fit_ctx(const MultiDev *d, int nd, const int *layers, const Config *cfg,
                   const TransformerWeights *w, const MoEConfig *mc, const DeviceSetupOptions *o,
                   int ctx) {
    /* A part's count can shrink with its context (a Vulkan part's
     * split-K scratch exists only from 1024 positions: review w8-place-5b,
     * F8), so each candidate is checked at its own count. */
    for (int c = ctx;; c = (c - 1) / MULTI_CTX_STEP * MULTI_CTX_STEP) {
        if (fit_ctx_at(d, nd, layers, cfg, w, mc, o, c) == c) return c;
        if (c <= MULTI_CTX_STEP) return 0;
    }
}

/* fit_ctx with every part counted at ctx positions. */
static int fit_ctx_at(const MultiDev *d, int nd, const int *layers, const Config *cfg,
                      const TransformerWeights *w, const MoEConfig *mc,
                      const DeviceSetupOptions *o, int ctx) {
    PlacementDevFit f[DEVICE_MULTI_MAX];
    size_t file = src_path_bytes(o->model_path);
    int k = 0;
    for (int i = 0, l0 = 0; i < nd; l0 += layers[i], i++) {
        if (!layers[i]) continue;
        int l1 = l0 + layers[i];
        memset(&f[k], 0, sizeof(f[k]));
        if (d[i].is_cpu) {
            Config c = *cfg;
            c.n_layers = layers[i];
            long long budget = kv_strategy_budget_tokens(&c, mc, tn_get_free_ram());
            f[k].room = 1;
            f[k].max_pos = budget > 0 ? budget : 0;
        } else {
            f[k].room = (double)d[i].room;
            size_t fixed = part_fixed(&d[i], cfg, w, mc, file, l0, l1, ctx, o->rows, o->slots);
            f[k].fixed = fixed > 0 ? (double)fixed : -1.0;   /* 0: the backend cannot size it */
            f[k].kv_per_pos = (double)kv_per_pos(&d[i], cfg, mc, l0, l1);
        }
        k++;
    }
    return placement_fit_ctx(f, k, o->slots, ctx, MULTI_CTX_STEP);
}

/* Step seconds of the parts at `rows` rows, one stage each (the layer
 * pipeline's probe): t[p]. Returns 0, or -1 when a step failed. */
static int probe_stages(ApiContext *ctx, const Config *cfg, int rows, double *t) {
    for (int p = 0; p < ctx->n_parts; p++) {
        t[p] = step_best(ctx->part_ops[p], ctx->parts[p], rows, cfg, p == 0);
        if (t[p] <= 0) return -1;
    }
    return 0;
}

/* From how many requests the pipeline pays over the parts one after the
 * other (placement_pipe_min_n at 1, 2, 4, ... rows, with two groups):
 * ctx's pipe_min_jobs and placement ("layers", or "single" when it never
 * pays). --placement layers keeps the pipeline from 2 requests regardless.
 * The pipeline runs a group per part, at most one per request
 * (ctx->pipe_groups): a round of g steps over k stages of fixed + per-row
 * x rows seconds takes k x fixed + k x per-row x rows / g, which falls as
 * g grows to k (2026-11-29; by the w6 probe on four T4s, 16 rows a round
 * take 1147 ms with 4 groups of 4 rows, 1418 ms with 2 of 8). */
static void plan_pipeline_n(ApiContext *ctx, const Config *cfg, const DeviceSetupOptions *o) {
    int rows = o->rows < 16 ? o->rows : 16, r[8], n = 0, k = ctx->n_parts;
    if (rows > o->slots) rows = o->slots;
    double t[8 * DEVICE_MULTI_MAX];
    int failed = 0;
    for (int m = 1; m <= rows && n < 8 && !failed; m *= 2, n++) {
        r[n] = m;
        failed = probe_stages(ctx, cfg, m, t + (size_t)n * (size_t)k) != 0;
    }
    int is_layers = o->placement && strcmp(o->placement, "layers") == 0;
    int min = failed || n < 2 ? 0 : placement_pipe_min_n(r, t, n, k, PLACEMENT_PIPE_MARGIN);
    printf("[placement] stage ms at rows");
    for (int i = 0; i < n && !failed; i++) {
        printf(" %d:", r[i]);
        for (int p = 0; p < k; p++) printf("%s%.1f", p ? "/" : " ", t[(size_t)i * (size_t)k + (size_t)p] * 1e3);
    }
    if (failed) printf(" (a probe step failed)");
    ctx->pipe_groups = k < o->slots ? k : o->slots;
    if (is_layers) {
        ctx->pipe_min_jobs = 0;
        ctx->placement = "layers";
        printf("; --placement layers: the pipeline from 2 requests, %d groups\n", ctx->pipe_groups);
    } else if (min > 0) {
        ctx->pipe_min_jobs = min;
        ctx->placement = "layers";
        printf("; the pipeline from %d request%s, %d groups\n", min, min == 1 ? "" : "s",
               ctx->pipe_groups);
    } else {
        ctx->pipe_min_jobs = 0;
        ctx->placement = "single";
        printf("; the pipeline never pays: the parts run one after the other\n");
    }
}

/* After the list's parts exist: when the whole model fits the first
 * device by itself (part_fixed + the KV of every request's context, in
 * its room), one step of `rows` rows on a one-slot part of the whole model
 * there, against the list's step for the same rows (the parts in turn,
 * or in the pipeline, as the server runs them: without it the stages'
 * sum at `rows`; with it the planner's round, placement_pick_pipeline_n:
 * each of G groups runs rows / G rows through every stage, so a round is
 * the larger of G x the slowest stage and the stages' sum, both at rows
 * / G). A one device faster by
 * MULTI_ALONE_MARGIN gets a warning with both times (ROADMAP 5.6: "a
 * warning when one device alone beats the list"); the list still serves.
 * The probe part is freed before the server starts. */
#define MULTI_ALONE_MARGIN 0.05
static void warn_if_one_beats(ApiContext *ctx, const MultiDev *d0, const Config *cfg,
                              const TransformerWeights *w, const MoEConfig *mc,
                              const DeviceSetupOptions *o, int ctx_len) {
    int n = cfg->n_layers, rows = o->rows < 16 ? o->rows : 16, k = ctx->n_parts;
    if (rows > o->slots) rows = o->slots;
    if (rows < 1 || d0->is_cpu || d0->tp > 1 || k < 2) return;
    size_t file = src_path_bytes(o->model_path);
    size_t need = part_fixed(d0, cfg, w, mc, file, 0, n, ctx_len, o->rows, o->slots) +
                  (size_t)o->slots * (size_t)ctx_len * kv_per_pos(d0, cfg, mc, 0, n);
    /* The whole model and every request's KV must fit the device's room
     * at open (size_rooms): else one device alone is no option. The probe
     * part (one slot, at most 1024 positions) sits beside the device's
     * list part, so it needs that much free now. */
    if (need == 0 || need > d0->room) {
        printf("[placement] %s alone cannot hold the model with %d request%s of %d positions "
               "(%.2f GB of %.2f): the list it is\n", d0->ops->device_name(d0->dev), o->slots,
               o->slots == 1 ? "" : "s", ctx_len, (double)need / 1e9, (double)d0->room / 1e9);
        return;
    }
    int probe_ctx = ctx_len < 1024 ? ctx_len : 1024;
    size_t probe = part_fixed(d0, cfg, w, mc, file, 0, n, probe_ctx, rows, o->slots) +
                   (size_t)probe_ctx * kv_per_pos(d0, cfg, mc, 0, n);
    size_t free_now = dv_device_free(d0->ops, d0->dev);
    if (free_now < probe + MULTI_RESERVE) {
        printf("[placement] %s alone would hold the model (%.2f GB with every request's KV); "
               "not compared: no room beside the list's part for a probe\n",
               d0->ops->device_name(d0->dev), (double)need / 1e9);
        return;
    }
    int piped = strcmp(ctx->placement, "layers") == 0 && o->slots >= ctx->pipe_min_jobs;
    int groups = piped && ctx->pipe_groups > 0 ? ctx->pipe_groups : 1;
    int stage_rows = rows / groups > 0 ? rows / groups : 1;
    double t[DEVICE_MULTI_MAX];
    if (probe_stages(ctx, cfg, stage_rows, t) != 0) return;
    double list = 0, slowest = 0;
    for (int p = 0; p < k; p++) {
        list += t[p];
        if (t[p] > slowest) slowest = t[p];
    }
    if (piped && groups * slowest > list) list = groups * slowest;
    char err[256] = "";
    DvPartSpec s = { 0, n, 1, probe_ctx, rows, mc, NULL, d0->attention };
    DvPart *one = part_on(d0, cfg, w, &s, err, sizeof(err));
    double alone = one ? step_best(d0->ops, one, rows, cfg, 1) : 0;
    if (one) d0->ops->part_free(one);
    if (alone <= 0) return;
    printf("[placement] %d rows a step: %.1f ms on the list, %.1f ms on %s alone\n", rows,
           list * 1e3, alone * 1e3, d0->ops->device_name(d0->dev));
    if (alone < list * (1.0 - MULTI_ALONE_MARGIN))
        fprintf(stderr, "Warning: [placement] --device %s: %s alone holds the model and runs a "
                "%d-row step in %.1f ms against the list's %.1f ms; --device %s serves faster\n",
                o->device, d0->ops->device_name(d0->dev), rows, alone * 1e3, list * 1e3, d0->spec);
}

/* Creates the parts in layer order; devices with no layers are closed.
 * Returns 0, or -1 with everything closed. */
static int make_parts(ApiContext *ctx, MultiDev *d, int nd, const int *layers, const Config *cfg,
                      const TransformerWeights *w, const MoEConfig *mc, const DeviceSetupOptions *o, int ctx_len) {
    int n = cfg->n_layers;
    for (int i = 0, l0 = 0; i < nd; i++) {
        if (!layers[i]) {
            printf("[placement] %s takes no layers: left out\n", d[i].spec);
            close_one(&d[i]);
            continue;
        }
        DvPartSpec s = { l0, l0 + layers[i], o->slots, ctx_len, o->rows, mc, NULL,
                         d[i].attention };
        char err[256] = "";
        DvPart *p = part_on(&d[i], cfg, w, &s, err, sizeof(err));
        if (!p) {
            fprintf(stderr, "Error: --device %s (%s, layers %d-%d): %s\n", d[i].spec,
                    d[i].ops->device_name(d[i].dev), s.l0, s.l1 - 1, err);
            close_all(d + i, nd - i);
            device_teardown(ctx);
            return -1;
        }
        int k = ctx->n_parts++;
        ctx->part_ops[k] = d[i].ops;
        ctx->part_dev[k] = d[i].dev;
        ctx->parts[k] = p;
        ctx->part_l0[k] = l0;
        ctx->part_tp[k] = d[i].tp;
        for (int j = 1; j < d[i].tp; j++) ctx->part_tp_dev[k][j - 1] = d[i].tp_dev[j];
        d[i].dev = NULL;   /* the part list owns them */
        memset(d[i].tp_dev, 0, sizeof(d[i].tp_dev));
        d[i].tp = 0;
        l0 += layers[i];
        if (l0 == n) break;
    }
    ctx->parts_slots = o->slots;
    return 0;
}

int device_setup_multi(ApiContext *ctx, Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                       ThreadPool *tp, int max_seq, const DeviceSetupOptions *o) {
    int n = cfg->n_layers, nd = 0, layers[DEVICE_MULTI_MAX];
    MultiDev d[DEVICE_MULTI_MAX];
    if (o->placement && strcmp(o->placement, "data") == 0) {
        fprintf(stderr, "Error: --placement data with a device list: not yet (each device would need "
                "the whole model); use layers, single or auto\n");
        return -1;
    }
    /* One count cannot say how a list shares the layers; "all" keeps
     * meaning the measured split. */
    if (o->layer_list_n == 0 && o->gpu_layers >= 0) {
        fprintf(stderr, "Error: --gpu-layers %d with a device list: give one count per device "
                "(n1,n2,...), or leave it out for a measured split\n", o->gpu_layers);
        return -1;
    }
    /* Step 1: open every device, then the split: --gpu-layers' list, or
     * measured. */
    if (open_all(o->device, cfg, w, mc, tp, o, d, &nd) != 0) return -1;
    size_rooms(d, nd, device_attention(o));
    /* --tensor-parallel: the list's runs are its entries from here on. */
    if (group_runs(d, &nd, o->tp, cfg, w, mc, o->device) != 0) return -1;
    int ctx_len = max_seq;
    if (o->layer_list_n > 0) {
        int sum = 0;
        for (int i = 0; i < o->layer_list_n; i++) sum += o->layer_list[i];
        if (o->layer_list_n != nd || sum != n || o->layer_list[nd - 1] == 0) {
            fprintf(stderr, "Error: --gpu-layers %s: one count per --device entry (%d), summing to the "
                    "model's %d layers, the last above 0\n", o->layer_list_str, nd, n);
            close_all(d, nd);
            return -1;
        }
        memcpy(layers, o->layer_list, (size_t)nd * sizeof(int));
    } else if (nd == 1) {
        layers[0] = n;   /* one tensor-parallel group: the whole model */
    } else {
        int probe_ctx = max_seq < 1024 ? max_seq : 1024;
        if (plan_counts(d, nd, cfg, w, mc, o, probe_ctx, layers) != 0) {
            close_all(d, nd);
            return -1;
        }
    }
    /* Step 2: the context every device's KV allows, then the parts. */
    ctx_len = fit_ctx(d, nd, layers, cfg, w, mc, o, max_seq);
    if (ctx_len == 0) {
        fprintf(stderr, "Error: --device %s: the split's parts and the KV of %d request%s of %d "
                "positions do not fit the devices' free memory; use a smaller --parallel, or "
                "another split\n", o->device, o->slots, o->slots == 1 ? "" : "s",
                max_seq < MULTI_CTX_STEP ? max_seq : MULTI_CTX_STEP);
        close_all(d, nd);
        return -1;
    }
    if (ctx_len < max_seq)
        printf("[placement] context per request %d tokens (the devices' memory for %d request%s)\n", ctx_len,
               o->slots, o->slots == 1 ? "" : "s");
    if (device_ctx_cut(o, "devices' memory", ctx_len, max_seq) != 0) {
        close_all(d, nd);
        return -1;
    }
    if (ctx_len < cfg->seq_len) cfg->seq_len = ctx_len;
    if (ctx->server_config.max_tokens_limit > ctx_len) ctx->server_config.max_tokens_limit = ctx_len;
    MultiDev first = d[0];   /* make_parts may close devices it gives no layers */
    if (make_parts(ctx, d, nd, layers, cfg, w, mc, o, ctx_len) != 0) return -1;
    /* Step 3: the mode. single runs the parts in turn; layers and auto
     * use the pipeline (auto from the probed request count). */
    int is_single = o->placement && strcmp(o->placement, "single") == 0;
    if (ctx->n_parts < 2) ctx->placement = "single";
    else if (is_single || o->slots < 2) ctx->placement = "single";
    else plan_pipeline_n(ctx, cfg, o);
    if (ctx->n_parts >= 2 && layers[0] > 0) warn_if_one_beats(ctx, &first, cfg, w, mc, o, ctx_len);
    int g = ctx->n_parts - 1;
    ctx->gpu_ops = ctx->part_ops[g];
    ctx->gpu_dev = ctx->part_dev[g];
    ctx->gpu_part = ctx->parts[g];
    ctx->gpu_name = ctx->gpu_ops->device_name(ctx->gpu_dev);
    /* Every GPU part's layers: with a cpu-first list, all but the CPU's. */
    ctx->gpu_layers = strcmp(ctx->part_ops[0]->name, "cpu") == 0 ? n - ctx->part_l0[1] : n;
    ctx->multi_device = 1;
    for (int p = 0; p < ctx->n_parts; p++) {
        int l1 = p == g ? n : ctx->part_l0[p + 1];
        char over[32] = "";
        if (ctx->part_tp[p] > 1)
            snprintf(over, sizeof(over), " x %d (tensor parallel)", ctx->part_tp[p]);
        printf("[GPU] %s%s: layers %d-%d (%.2f GB)\n",
               ctx->part_ops[p]->device_name(ctx->part_dev[p]), over, ctx->part_l0[p], l1 - 1,
               (double)ctx->part_ops[p]->part_memory(ctx->parts[p]) / 1e9);
    }
    if (o->gpu_attention && strcmp(o->gpu_attention, "gqa") == 0)
        for (int p = 0; p < ctx->n_parts; p++)
            if (ctx->part_ops[p]->set_attention(ctx->parts[p], DV_ATTN_GQA) != 0)
                fprintf(stderr, "Warning: --gpu-attention gqa: %s keeps head\n",
                        ctx->part_ops[p]->device_name(ctx->part_dev[p]));
    printf("[placement] %s over %d devices%s\n", ctx->placement, ctx->n_parts,
           strcmp(ctx->placement, "layers") == 0 ? ", run as a pipeline" : "");
    return 0;
}
