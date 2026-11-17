/*
 * cli/device_setup.c: --device / --gpu-layers / --list-devices through the
 * device interface. See cli/device_setup.h.
 */
#include "cli/device_setup.h"
#include "engine/placement.h"

#include "backend/cpu_backend.h"
#include "distributed/dist_plan.h"
#include "kv_cache/kv_strategy.h"

#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <xtc_accel.h>

/* The accelerator's backend name and device index from --device. */
static void parse_device(const char *device, char *name, size_t cap, int *index) {
    const char *colon = strchr(device, ':');
    size_t n = colon ? (size_t)(colon - device) : strlen(device);
    if (n >= cap) n = cap - 1;
    memcpy(name, device, n);
    name[n] = '\0';
    *index = colon ? atoi(colon + 1) : -1;
}

static size_t file_bytes(const char *path) {
    size_t bytes = 0;
    FILE *f = fopen(path, "rb");
    if (f && fseek(f, 0, SEEK_END) == 0) {
        long sz = ftell(f);
        bytes = sz > 0 ? (size_t)sz : 0;
    }
    if (f) fclose(f);
    return bytes;
}

/* Halves the context until the accelerator part's KV (per_pos bytes per
 * position per slot, as the backend reports it) and its share of the
 * weights fit in 85% of device memory. shortcut: the weights are estimated
 * by the model file's size times the part's share of the layers (the GPU keeps
 * Q8_0/F16 as stored), plus the whole classifier when the part does not
 * hold every layer; a part whose weights alone exceed the device fails in
 * part_create with a clear error. */
static int fit_context(size_t dev, size_t weights, size_t per_pos, int slots, int ctx_len) {
    size_t room = dev * 85 / 100 > weights ? dev * 85 / 100 - weights : 0;
    while (ctx_len > 256 && (size_t)slots * (size_t)ctx_len * per_pos > room) ctx_len /= 2;
    return ctx_len;
}

/* The context per slot that keeps the CPU part's KV (layers [0, cpu_layers)
 * at --kv-type) within the budget start_parallel gives the all-CPU batch
 * core: --kv-ram-fraction of free RAM (of free disk with --kv-offload), and
 * at least one host context (host_ctx). Unlike the all-CPU slots, a part's
 * slots hold their whole KV from the start, so slots x context must fit.
 * Returns ctx_len when it fits or free RAM is unknown, the largest context
 * that fits otherwise, and 0 when not even min(256, ctx_len) positions per
 * slot fit. *bytes gets the budget. */
static int fit_cpu_context(const Config *cfg, const MoEConfig *mc, int cpu_layers, int slots,
                           int ctx_len, int host_ctx, double *bytes) {
    Config c = *cfg;
    c.n_layers = cpu_layers;
    long long free_ram = tn_get_free_ram();
    long long budget = kv_strategy_budget_tokens(&c, mc, free_ram);
    if (budget < host_ctx) budget = host_ctx;
    *bytes = (double)budget * (double)kv_strategy_bytes_per_token(&c, mc);
    if (free_ram <= 0 || (long long)slots * ctx_len <= budget) return ctx_len;
    long long fit = budget / slots;
    int floor = ctx_len < 256 ? ctx_len : 256;
    return fit < floor ? 0 : (int)fit;
}

void device_teardown(ApiContext *ctx) {
    for (int i = ctx->n_parts - 1; i >= 0; i--) {
        ctx->part_ops[i]->part_free(ctx->parts[i]);
        ctx->part_ops[i]->close(ctx->part_dev[i]);
        ctx->parts[i] = NULL;
        ctx->part_dev[i] = NULL;
    }
    ctx->n_parts = 0;
    ctx->gpu_ops = NULL;
    ctx->gpu_dev = NULL;
    ctx->gpu_part = NULL;
    ctx->gpu_layers = 0;
}

/* Places layers [spec->l0, spec->l1) on the opened device d as the next
 * part; the part list owns d from here on (closed with it). On failure d is
 * closed. */
static int add_part(ApiContext *ctx, const DvBackendOps *ops, DvDevice *d, const Config *cfg,
                    const TransformerWeights *w, const DvPartSpec *spec, const char *device) {
    char err[256] = "";
    DvPart *p = ops->part_create(d, cfg, w, spec, err, sizeof(err));
    if (!p) {
        fprintf(stderr, "Error: --device %s (%s, layers %d-%d): %s\n", device, ops->device_name(d),
                spec->l0, spec->l1 - 1, err);
        ops->close(d);
        return -1;
    }
    int i = ctx->n_parts++;
    ctx->parts_slots = spec->n_slots;
    ctx->part_ops[i] = ops;
    ctx->part_dev[i] = d;
    ctx->parts[i] = p;
    return 0;
}

/* Opens ops' device index and checks it can run the model. NULL with the
 * reason printed. */
static DvDevice *open_checked(const DvBackendOps *ops, int index, const Config *cfg,
                              const TransformerWeights *w, const MoEConfig *mc, const char *device) {
    char err[256] = "";
    DvDevice *d = ops->open(index, err, sizeof(err));
    if (!d) {
        fprintf(stderr, "Error: --device %s: %s\n", device, err);
        return NULL;
    }
    const char *why = ops->supported(d, cfg, w, mc);
    if (why) {
        fprintf(stderr, "Error: --device %s (%s): %s\n", device, ops->device_name(d), why);
        ops->close(d);
        return NULL;
    }
    return d;
}

static double secs_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* One decode step of `rows` rows through a part (slots 0 .. n_slots-1 in
 * turn, position pos), its fence waited for here: seconds, or 0 when the
 * part failed. */
static double probe_step(const DvBackendOps *ops, DvPart *p, int n_slots, int rows, int pos,
                         const Config *cfg, int first) {
    int tok[64];
    float *x = NULL;
    int ps[64], sl[64];
    if (rows > 64) rows = 64;
    for (int r = 0; r < rows; r++) {
        tok[r] = cfg->bos_token_id >= 0 ? cfg->bos_token_id : 1;
        ps[r] = pos;
        sl[r] = r % n_slots;
    }
    if (!first) {   /* a later part: zero hidden states (the time does not depend on them) */
        x = (float *)calloc((size_t)rows * (size_t)cfg->dim, sizeof(float));
        if (!x) return 0;
    }
    DvStep st = { rows, first ? tok : NULL, x, ps, sl, NULL };
    double t0 = secs_now();
    int fd = -1, ok = ops->begin(p, &st, &fd) == 0;
    if (ok && fd >= 0) {
        struct pollfd pf = { fd, POLLIN, 0 };
        while (poll(&pf, 1, 60 * 1000) < 0 && errno == EINTR) {}
        close(fd);
    }
    if (ok) ok = ops->end(p) != NULL;
    double t = secs_now() - t0;
    free(x);
    return ok ? t : 0;
}

/* The best of 5 decode steps at `rows` rows, after two warm-ups. The
 * probe writes KV at positions 0..5 of the first slots, which every
 * request overwrites from position 0. */
static double probe_best(const DvBackendOps *ops, DvPart *p, int n_slots, int rows,
                         const Config *cfg, int first) {
    double best = 0;
    /* Two warm-ups: the first builds this row count's pipelines and
     * buffers, the second lets an idle GPU clock up. */
    for (int k = 0; k < 2; k++) (void)probe_step(ops, p, n_slots, rows, 0, cfg, first);
    for (int k = 0; k < 5; k++) {
        double t = probe_step(ops, p, n_slots, rows, 1 + k, cfg, first);
        if (t > 0 && (best == 0 || t < best)) best = t;
    }
    return best;
}

/* Data mode's probe: each part's decode step at 1 row and at `rows` rows,
 * into ctx->probe_t1/tn. Returns 0, or -1 with a warning on stderr when a
 * part's step failed (its times are then meaningless). */
static int probe_parts(ApiContext *ctx, const Config *cfg, int rows) {
    if (rows > 64) rows = 64;
    ctx->probe_rows = rows;
    int failed = 0;
    for (int p = 0; p < ctx->n_parts; p++) {
        /* rows first: a GPU that idled down clocks up on it, so the 1-row
         * steps after it are not taken at a low clock. */
        double bn = probe_best(ctx->part_ops[p], ctx->parts[p], ctx->parts_slots, rows, cfg, 1);
        double b1 = probe_best(ctx->part_ops[p], ctx->parts[p], ctx->parts_slots, 1, cfg, 1);
        ctx->probe_t1[p] = b1 > 0 ? b1 : 1;
        ctx->probe_tn[p] = bn > 0 ? bn : 1;
        if (b1 <= 0 || bn <= 0) {
            fprintf(stderr, "Warning: [placement] %s: the probe's decode step failed\n",
                    ctx->part_ops[p]->device_name(ctx->part_dev[p]));
            failed = 1;
            continue;
        }
        printf("[placement] %s: decode step %.2f ms at 1 row (%.0f tok/s), %.2f ms at %d rows "
               "(%.0f tok/s)\n", ctx->part_ops[p]->device_name(ctx->part_dev[p]), b1 * 1e3, 1 / b1,
               bn * 1e3, rows, rows / bn);
    }
    return failed ? -1 : 0;
}

/* Both parts of data mode stepping `rows` rows at the same time, each on a
 * thread of its own, for about 0.5 s: each part's mean step seconds with
 * the other busy, in t_both[0..1]. A GPU that shares the CPU's die (or its
 * memory bandwidth), and the thread that feeds it, slow down here. */
typedef struct {
    const DvBackendOps *ops;
    DvPart *p;
    int n_slots, rows, steps;
    const Config *cfg;
    double secs;
    atomic_int *stop;
} ProbeRun;

static void *probe_thread(void *arg) {
    ProbeRun *r = (ProbeRun *)arg;
    double t0 = secs_now();
    while (!atomic_load(r->stop) && r->steps < 200) {
        if (probe_step(r->ops, r->p, r->n_slots, r->rows, 1 + r->steps % 4, r->cfg, 1) <= 0) break;
        r->steps++;
        if (secs_now() - t0 > 0.5) atomic_store(r->stop, 1);
    }
    r->secs = secs_now() - t0;
    return NULL;
}

static void probe_concurrent(ApiContext *ctx, const Config *cfg, int rows, double t_both[2]) {
    atomic_int stop;
    atomic_init(&stop, 0);
    ProbeRun run[2];
    pthread_t th[2];
    for (int p = 0; p < 2; p++) {
        ProbeRun r = { ctx->part_ops[p], ctx->parts[p], ctx->parts_slots, rows, 0, cfg, 0, &stop };
        run[p] = r;
    }
    int started[2];
    for (int p = 0; p < 2; p++) started[p] = pthread_create(&th[p], NULL, probe_thread, &run[p]) == 0;
    for (int p = 0; p < 2; p++) if (started[p]) pthread_join(th[p], NULL);
    for (int p = 0; p < 2; p++)
        t_both[p] = started[p] && run[p].steps > 0 ? run[p].secs / run[p].steps : 0;
}

/* Data mode's drag (ctx->probe_drag): each part's step with the other
 * running beside it, over its step alone. probe_drag[0] is how much the
 * CPU part running slows the GPU's, [1] the reverse. Logged. */
static void probe_drag(ApiContext *ctx, const Config *cfg, int rows) {
    double t_both[2] = { 0, 0 };
    probe_concurrent(ctx, cfg, rows, t_both);
    double sc = t_both[0] > 0 ? t_both[0] / ctx->probe_tn[0] : 1, sg = t_both[1] > 0 ? t_both[1] / ctx->probe_tn[1] : 1;
    ctx->probe_drag[0] = sg < 1 ? 1 : sg;
    ctx->probe_drag[1] = sc < 1 ? 1 : sc;
    printf("[placement] both devices at once, %d rows each: CPU step %.1f ms (x%.2f), GPU %.1f ms (x%.2f)\n",
           rows, t_both[0] * 1e3, ctx->probe_drag[1], t_both[1] * 1e3, ctx->probe_drag[0]);
}

/* Data mode's parts become single: the CPU part goes, the GPU's becomes
 * the only one. */
static void drop_cpu_part(ApiContext *ctx) {
    ctx->part_ops[0]->part_free(ctx->parts[0]);
    ctx->part_ops[0]->close(ctx->part_dev[0]);
    ctx->part_ops[0] = ctx->part_ops[1];
    ctx->part_dev[0] = ctx->part_dev[1];
    ctx->parts[0] = ctx->parts[1];
    ctx->probe_t1[0] = ctx->probe_t1[1];
    ctx->probe_tn[0] = ctx->probe_tn[1];
    ctx->parts[1] = NULL;
    ctx->part_dev[1] = NULL;
    ctx->n_parts = 1;
    ctx->placement = "single";
}

/* auto, a model that fits on the GPU, with data mode's two parts made:
 * keeps data when the CPU's own requests beside the GPU's add more than 10%
 * at --parallel requests, measured with both devices running at once;
 * else, or when a probe step fails, frees the CPU part (single). Logs the
 * numbers and the choice. */
static void plan_data_or_single(ApiContext *ctx, const Config *cfg, int slots, int rows) {
    if (probe_parts(ctx, cfg, rows) != 0) {
        fprintf(stderr, "Warning: [placement] auto: without the probe's numbers, the GPU alone\n");
        drop_cpu_part(ctx);
        return;
    }
    probe_drag(ctx, cfg, rows);
    /* Each device's cost line, slowed by what running both at once did to
     * its rows-row step. */
    double sc = ctx->probe_drag[1], sg = ctx->probe_drag[0];
    PlacementCost cpu = placement_cost_fit(1, ctx->probe_t1[0], rows, ctx->probe_tn[0]);
    PlacementCost gpu = placement_cost_fit(1, ctx->probe_t1[1], rows, ctx->probe_tn[1]);
    PlacementCost cpu_b = { cpu.per_layer * sc, cpu.fixed * sc }, gpu_b = { gpu.per_layer * sg, gpu.fixed * sg };
    int n_cpu = 0;
    double alone = (double)slots / (gpu.fixed + gpu.per_layer * slots);
    double mix = placement_mix_tps(slots, gpu_b, cpu_b, &n_cpu);
    int data = slots > 1 && placement_pick_data(alone, mix, PLACEMENT_DATA_MARGIN);
    printf("[placement] auto: at %d requests the GPU alone gives %.0f tok/s, %d on the CPU and %d on the "
           "GPU %.0f: %s\n", slots, alone, n_cpu, slots - n_cpu, mix,
           data ? "data (each device serves its own requests)" : "single (the GPU alone)");
    if (!data) drop_cpu_part(ctx);
}

/* What device_setup decided before the parts exist (build_parts). */
typedef struct {
    const DvBackendOps *ops;   /* the accelerator's backend */
    DvDevice *gd, *cd;         /* the accelerator, and the CPU (NULL: not used) */
    int gl;                    /* layers on the accelerator */
    int data;                  /* data mode: both devices hold the whole model */
    int auto_data;             /* auto chose data because the model fits: keep it only if it pays */
    int auto_pipe;             /* auto split: keep the pipeline only if it pays */
    int whole_fits;            /* auto split: the whole model fits with a shorter context */
} PartPlan;

/* auto, a split: from how many active requests does the two-group
 * pipeline beat running the parts one after the other? Probes both parts
 * at 1, 2, 4, ... rows (up to `rows`) and sets ctx->pipe_min_jobs
 * (placement_pipe_min, 3% margin); never: single. */
static void plan_pipeline(ApiContext *ctx, const Config *cfg, int rows) {
    int r[8], n = 0;
    double c[8], g[8];
    char line[512];
    int len = 0;
    for (int k = 1; k <= rows && n < 8; k *= 2, n++) {
        r[n] = k;
        c[n] = probe_best(ctx->part_ops[0], ctx->parts[0], ctx->parts_slots, k, cfg, 1);
        g[n] = probe_best(ctx->part_ops[1], ctx->parts[1], ctx->parts_slots, k, cfg, 0);
        len += snprintf(line + len, sizeof(line) - (size_t)len, "%s%d: %.1f / %.1f", n ? ", " : "", k,
                        c[n] * 1e3, g[n] * 1e3);
        if (len >= (int)sizeof(line)) len = (int)sizeof(line) - 1;
    }
    int failed = 0;
    for (int k = 0; k < n; k++) failed |= c[k] <= 0 || g[k] <= 0;
    if (failed)
        fprintf(stderr, "Warning: [placement] auto: a probe step of the split failed; its parts run "
                "one after the other\n");
    int min = failed ? 0 : placement_pipe_min(r, c, g, n, PLACEMENT_PIPE_MARGIN);
    printf("[placement] auto: split step ms (CPU part / GPU part) at rows %s; ", line);
    if (min > 0) printf("the pipeline from %d request%s: layers\n", min, min == 1 ? "" : "s");
    else printf("the pipeline never pays: single (one part after the other)\n");
    ctx->pipe_min_jobs = min;
    if (!min) ctx->placement = "single";
}

/* auto's split probe: a probe part on each device (one slot, `rows` rows
 * a step) for two layer ranges ending at the last layer (a and b layers),
 * so each range includes the classifier the real split's GPU part runs;
 * each pair timed at 1, 4 and 16 rows below `target` and at target itself
 * (target <= rows), and fitted to a cost line per device
 * (placement_cost_fit). Returns the probes made, 0 when a part or a step
 * failed (the reason in err). */
static int probe_split(const PartPlan *pp, const DvBackendOps *cpu, const Config *cfg,
                       const TransformerWeights *w, int rows, int target, int a, int b,
                       PlacementProbe *pr, char *err, size_t err_cap) {
    const DvBackendOps *ops = pp->ops;
    int n = cfg->n_layers, len[2] = { a, b }, np = 0, sizes[3];
    double tg[2][3] = { { 0 } }, tc[2][3] = { { 0 } };
    for (int k = 1; k < target && np < 2; k *= 4) sizes[np++] = k;
    sizes[np++] = target;
    for (int i = 0; i < 2; i++) {
        DvPartSpec gs = { n - len[i], n, 1, 64, rows }, cs = { 0, len[i], 1, 64, rows };
        DvPart *gp = ops->part_create(pp->gd, cfg, w, &gs, err, err_cap);
        DvPart *cp = cpu->part_create(pp->cd, cfg, w, &cs, err, err_cap);
        /* Largest first: an idle GPU clocks up on it (probe_parts). */
        for (int k = np - 1; k >= 0; k--) {
            if (gp) tg[i][k] = probe_best(ops, gp, 1, sizes[k], cfg, 0);
            if (cp) tc[i][k] = probe_best(cpu, cp, 1, sizes[k], cfg, 1);
        }
        if (gp) ops->part_free(gp);
        if (cp) cpu->part_free(cp);
    }
    for (int k = 0; k < np; k++) {
        if (!tg[0][k] || !tg[1][k] || !tc[0][k] || !tc[1][k]) return 0;
        pr[k].rows = sizes[k];
        pr[k].cpu = placement_cost_fit(a, tc[0][k], b, tc[1][k]);
        pr[k].gpu = placement_cost_fit(a, tg[0][k], b, tg[1][k]);
    }
    return np;
}

/* auto, a model that does not fit with a full context per request: the
 * GPU layer count. Probes the split at up to three row counts up to the
 * most requests the server runs at once (--parallel, capped at the rows
 * a step takes; probe_split) and picks, for that many, the split with the smallest pipeline
 * step within g_max; when the whole model fits with a shorter context,
 * it is kept unless the split is faster (placement_pick_layers_at). The
 * choice at each probed request count is logged. A probe that fails:
 * g_max, or the whole model when it fits. */
static int plan_split(const PartPlan *pp, const DvBackendOps *cpu, const Config *cfg,
                      const TransformerWeights *w, int rows, int slots) {
    int g_max = pp->gl;
    int n = cfg->n_layers, a = g_max / 4 > 0 ? g_max / 4 : 1, b = g_max / 2 > a ? g_max / 2 : a + 1;
    int fallback = pp->whole_fits ? n : g_max;
    if (b > g_max) return fallback;
    char err[256] = "";
    PlacementProbe pr[3];
    int target = slots < rows ? slots : rows, g = n;
    int np = probe_split(pp, cpu, cfg, w, rows, target, a, b, pr, err, sizeof(err));
    if (np == 0) {
        fprintf(stderr, "Warning: [placement] auto: could not probe the layer split (%s); %d layers on "
                "the GPU\n", err[0] ? err : "a probe step failed", fallback);
        return fallback;
    }
    PlacementLayers pl = { n, g_max, pp->whole_fits, { 0, 0 }, { 0, 0 } };
    double step[2] = { 0, 0 };
    for (int k = 0; k < np; k++) {
        int gk = placement_pick_layers_at(&pl, pr, np, pr[k].rows, PLACEMENT_SPLIT_MARGIN, step);
        printf("[placement] auto: %2d row%s a step: CPU %.2f ms a layer + %.2f ms, GPU %.2f ms a layer + "
               "%.2f ms: %d layers on the GPU (%.1f ms a step%s)\n", pr[k].rows, pr[k].rows == 1 ? "" : "s",
               pl.cpu.per_layer * 1e3, pl.cpu.fixed * 1e3, pl.gpu.per_layer * 1e3, pl.gpu.fixed * 1e3,
               gk, (gk < n ? step[0] : step[1]) * 1e3, gk == n ? ", the whole model" : " one part after the other");
    }
    g = placement_pick_layers_at(&pl, pr, np, target, PLACEMENT_SPLIT_MARGIN, step);
    printf("[placement] auto: the GPU holds at most %d of %d layers with the full context; for %d "
           "request%s at once: %s\n", g_max, n, target, target == 1 ? "" : "s",
           g < n ? "split" : "the whole model on the GPU, with a shorter context");
    if (g < n) printf("[placement] auto: %d layers on the GPU\n", g);
    return g;
}

/* The most layers (counting from the last) whose weights and the KV of
 * `slots` x ctx_len positions fit the GPU, with the classifier on it
 * (device_setup's estimate). */
static int gpu_layers_fit(const DvBackendOps *ops, DvDevice *gd, const Config *cfg, size_t file,
                          int slots, int ctx_len) {
    size_t dev = ops->device_memory(gd), room = dev * 85 / 100;
    int n = cfg->n_layers;
    for (int g = n; g > 0; g--) {
        size_t weights = file / (size_t)n * (size_t)g;
        if (g < n) weights += (size_t)cfg->vocab_size * (size_t)cfg->dim * 2;
        size_t kv = (size_t)slots * (size_t)ctx_len * ops->kv_bytes_per_pos(gd, cfg, n - g, n);
        if (weights + kv <= room) return g;
    }
    return 0;
}

/* The mode and GPU layer count for --placement p (NULL = auto) and
 * --gpu-layers gl: "data", "single" (gl == n, or a split run one part
 * after the other), "layers" (the split as a pipeline). auto keeps the
 * whole model on the GPU when it fits with a 1024-position context (or
 * the host context, if shorter) for every request, as the all-GPU server
 * did (it shrinks the context to what fits), and decides data or single
 * after the parts exist (plan_data_or_single); else it splits. */
static const char *choose_mode(const DeviceSetupOptions *o, const Config *cfg, int max_seq, PartPlan *pp) {
    const char *p = o->placement;
    int n = cfg->n_layers;
    pp->auto_data = 0;
    if (p && strcmp(p, "data") == 0) return "data";
    if (p && strcmp(p, "single") == 0) return "single";
    if (p && strcmp(p, "layers") == 0) return pp->gl < n ? "layers" : "single";
    if (pp->gl < n) return "layers";            /* auto with an explicit --gpu-layers split */
    int ctx_need = max_seq < 1024 ? max_seq : 1024;
    /* An explicit --gpu-layers all (or n or more) keeps the whole model
     * on the GPU; only an unset one lets auto split it. */
    int fit = o->gpu_layers != GPU_LAYERS_UNSET ? n
            : gpu_layers_fit(pp->ops, pp->gd, cfg, file_bytes(o->model_path), o->slots, ctx_need);
    if (fit >= n) {
        pp->auto_data = o->slots > 1;
        return pp->auto_data ? "data" : "single";
    }
    pp->gl = fit;
    /* The whole model with 256 positions per request, the least the
     * server's context cut goes to (fit_context). */
    pp->whole_fits = gpu_layers_fit(pp->ops, pp->gd, cfg, file_bytes(o->model_path), o->slots,
                                    max_seq < 256 ? max_seq : 256) >= n;
    printf("[placement] auto: the model and %d x %d positions of KV do not fit %s (%.1f GB): "
           "%s\n", o->slots, ctx_need, pp->ops->device_name(pp->gd),
           (double)pp->ops->device_memory(pp->gd) / 1e9,
           pp->whole_fits ? "a layer split, or the whole model with a shorter context" : "split by layers");
    return "layers";
}

/* Sizes the context and creates the parts for the chosen placement: the
 * CPU part first (data: the whole model; a split: layers [0, n - gl)),
 * then the GPU's (data or single: the whole model; a split: the last gl
 * layers). The accelerator part's KV must fit device memory and the CPU
 * part's the host's KV budget. Then auto's probes of the real parts:
 * data or single (plan_data_or_single), pipeline or serial
 * (plan_pipeline). Returns 0, or -1 with everything closed. */
static int build_parts(ApiContext *ctx, Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                       int max_seq, const DeviceSetupOptions *o, PartPlan pp) {
    const DvBackendOps *cpu = dv_backend_cpu(), *ops = pp.ops;
    DvDevice *gd = pp.gd, *cd = pp.cd;
    int gl = pp.gl, data = pp.data, auto_data = pp.auto_data;
    int n_layers = cfg->n_layers;
    /* Step 1: one context per slot for both parts. */
    int ctx_len = max_seq;
    {
        size_t dev = ops->device_memory(gd);
        size_t weights = file_bytes(o->model_path) / (size_t)n_layers * (size_t)gl;
        /* The part with the last layer holds the whole classifier (F16, or
         * Q8_0 at about half that), which the layer share covers only when
         * gl is close to n_layers: a 150k vocabulary is 15% of a 1.5B file. */
        if (gl < n_layers) weights += (size_t)cfg->vocab_size * (size_t)cfg->dim * 2;
        size_t per_pos = ops->kv_bytes_per_pos(gd, cfg, n_layers - gl, n_layers);
        ctx_len = fit_context(dev, weights, per_pos, o->slots, max_seq);
        if (ctx_len < max_seq)
            printf("[GPU] context per request %d tokens (device memory %.1f GB for %d request%s)\n",
                   ctx_len, (double)dev / 1e9, o->slots, o->slots == 1 ? "" : "s");
    }
    int cpu_layers = data ? n_layers : n_layers - gl;
    if (cd) {
        double budget = 0;
        int fit = fit_cpu_context(cfg, mc, cpu_layers, o->slots, ctx_len, max_seq, &budget);
        if (fit == 0 && auto_data) {
            /* auto: the CPU cannot hold its own copy's KV; the GPU alone. */
            cpu->close(cd);
            cd = NULL;
            data = auto_data = 0;
            ctx->placement = "single";
        } else if (fit == 0) {
            fprintf(stderr, "Error: --device %s: the KV cache of the %d CPU layers for %d request%s "
                    "does not fit in its budget, %.2f GB (--kv-ram-fraction); use a smaller "
                    "--parallel, a larger --gpu-layers or --kv-ram-fraction\n",
                    o->device, cpu_layers, o->slots, o->slots == 1 ? "" : "s", budget / 1e9);
            cpu->close(cd);
            ops->close(gd);
            return -1;
        } else if (fit < ctx_len) {
            ctx_len = fit;
            printf("[CPU] context per request %d tokens (KV budget %.2f GB for %d request%s)\n",
                   ctx_len, budget / 1e9, o->slots, o->slots == 1 ? "" : "s");
        }
    }
    if (ctx_len < cfg->seq_len) cfg->seq_len = ctx_len;
    if (ctx->server_config.max_tokens_limit > ctx_len) ctx->server_config.max_tokens_limit = ctx_len;

    /* Step 2: the parts, in layer order. */
    if (cd) {
        DvPartSpec cs = { 0, cpu_layers, o->slots, ctx_len, o->rows };
        if (add_part(ctx, cpu, cd, cfg, w, &cs, o->device) != 0) {
            ops->close(gd);
            return -1;
        }
    }
    DvPartSpec gs = { n_layers - gl, n_layers, o->slots, ctx_len, o->rows };
    if (add_part(ctx, ops, gd, cfg, w, &gs, o->device) != 0) {
        device_teardown(ctx);
        return -1;
    }
    /* Step 3: auto with a model that fits: data, or the GPU alone. */
    int probe_rows = o->rows < 16 ? o->rows : 16;
    if (auto_data) plan_data_or_single(ctx, cfg, o->slots, probe_rows);
    else if (data && probe_parts(ctx, cfg, probe_rows) != 0) {
        /* --placement data: admission needs both devices' step times. */
        fprintf(stderr, "Warning: [placement] data: without the probe's numbers, the GPU alone "
                "(--placement single)\n");
        drop_cpu_part(ctx);
    } else if (data) {
        probe_drag(ctx, cfg, probe_rows);
    }
    else if (pp.auto_pipe && ctx->n_parts == 2 && o->slots > 1) plan_pipeline(ctx, cfg, probe_rows);
    data = strcmp(ctx->placement, "data") == 0;
    int g = ctx->n_parts - 1;
    ctx->gpu_ops = ops;
    ctx->gpu_dev = gd;
    ctx->gpu_part = ctx->parts[g];
    ctx->gpu_name = ops->device_name(gd);
    ctx->gpu_layers = gl;
    if (o->gpu_attention && strcmp(o->gpu_attention, "gqa") == 0 &&
        ops->set_attention(ctx->gpu_part, DV_ATTN_GQA) != 0)
        fprintf(stderr, "Warning: --gpu-attention gqa needs at most 8 query heads per KV head; using head\n");
    if (data)
        printf("[GPU] %s: model on the device (%.2f GB) and on the CPU (%.2f GB), each serving "
               "its own requests (--placement data)\n", ctx->gpu_name,
               (double)ops->part_memory(ctx->gpu_part) / 1e9, (double)cpu->part_memory(ctx->parts[0]) / 1e9);
    else if (gl == n_layers)
        printf("[GPU] %s: model on the device (%.2f GB)\n", ctx->gpu_name,
               (double)ops->part_memory(ctx->gpu_part) / 1e9);
    else
        printf("[GPU] %s: layers %d-%d on the device (%.2f GB), layers 0-%d on the CPU "
               "(%.2f GB)%s\n", ctx->gpu_name, n_layers - gl, n_layers - 1,
               (double)ops->part_memory(ctx->gpu_part) / 1e9, n_layers - gl - 1,
               (double)cpu->part_memory(ctx->parts[0]) / 1e9,
               strcmp(ctx->placement, "layers") == 0 ? ", run as a pipeline" : "");
    return 0;
}

int device_setup(ApiContext *ctx, Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                 ThreadPool *tp, int max_seq, const DeviceSetupOptions *o) {
    /* The batch core the parts run in has no remote ranges; the server
     * would keep the GPU's copy unused and run the sequential path. */
    if (dist_plan_active()) {
        fprintf(stderr, "Error: --device %s cannot be combined with --remote-layers yet\n", o->device);
        return -1;
    }
    char name[32], err[512] = "";
    int index;
    parse_device(o->device, name, sizeof(name), &index);
    const DvBackendOps *ops = dv_backend_load(name, err, sizeof(err));
    if (!ops) {
        fprintf(stderr, "Error: --device %s: %s\n", o->device, err);
        return -1;
    }
    if (ctx->run_state && ctx->run_state->active_lora) {
        fprintf(stderr, "Error: --device %s: --lora adapters run on the CPU only so far\n", o->device);
        return -1;
    }
    int n_layers = cfg->n_layers;
    int gl = o->gpu_layers < 0 || o->gpu_layers > n_layers ? n_layers : o->gpu_layers;
    if (o->placement && strcmp(o->placement, "data") == 0 && gl < n_layers) {
        fprintf(stderr, "Error: --placement data puts the whole model on each device; drop "
                "--gpu-layers %d\n", gl);
        return -1;
    }
    if (gl == 0) {
        /* Nothing on the accelerator: the server's own CPU path, no parts. */
        printf("[GPU] --gpu-layers 0: the model runs on the CPU\n");
        return 0;
    }

    /* Step 1: open the GPU and check it can run the model; choose the mode
     * (auto may shrink gl to what fits); open the CPU when a mode needs it. */
    const DvBackendOps *cpu = dv_backend_cpu();
    PartPlan pp = { ops, NULL, NULL, gl, 0, 0, 0, 0 };
    pp.gd = open_checked(ops, index, cfg, w, mc, o->device);
    if (!pp.gd) return -1;
    const char *mode = choose_mode(o, cfg, max_seq, &pp);
    pp.data = strcmp(mode, "data") == 0;
    if (pp.gl == 0) {
        printf("[placement] auto: no layer fits %s; the model runs on the CPU\n", ops->device_name(pp.gd));
        ops->close(pp.gd);
        return 0;
    }
    if (pp.gl < n_layers || pp.data) {
        cpu_backend_set_pool(tp);
        pp.cd = open_checked(cpu, 0, cfg, w, mc, o->device);
        if (!pp.cd) {
            ops->close(pp.gd);
            return -1;
        }
    }
    int is_auto = !o->placement || strcmp(o->placement, "auto") == 0;
    if (pp.gl < n_layers && is_auto && o->gpu_layers == GPU_LAYERS_UNSET)
        pp.gl = plan_split(&pp, cpu, cfg, w, o->rows < 16 ? o->rows : 16, o->slots);
    if (pp.gl == n_layers && pp.cd && !pp.data) {
        /* auto kept the model whole: the CPU is not needed. */
        cpu->close(pp.cd);
        pp.cd = NULL;
        mode = "single";
    }
    pp.auto_pipe = is_auto && pp.gl < n_layers;
    ctx->placement = mode;
    return build_parts(ctx, cfg, w, mc, max_seq, o, pp);
}

int device_list(void) {
    /* The kernel's view (libxtc xtc_accel_probe): DRM render nodes and
     * accel-subsystem NPUs, whose completion fences libxtc can wait on. */
    xtc_accel_dev_t ad[16];
    int na = 0;
    (void)xtc_accel_probe(ad, 16, &na);
    printf("%d accelerator node%s (libxtc)%s\n", na, na == 1 ? "" : "s",
           na == 0 ? ": none, or libxtc built without accel support" : "");
    for (int i = 0; i < na && i < 16; i++)
        printf("  %s %s %s%s%s\n", ad[i].kind == XTC_ACCEL_KIND_NPU ? "npu" : "gpu", ad[i].name, ad[i].node,
               ad[i].driver[0] ? " driver " : "", ad[i].driver);
    char err[512] = "", buf[4096] = "";
    const DvBackendOps *vk = dv_backend_load("vulkan", err, sizeof(err));
    if (!vk) {
        printf("No Vulkan: %s\n", err);
        return 1;
    }
    int n = vk->list(buf, sizeof(buf));
    if (n < 0) {
        printf("No Vulkan: %s\n", buf);
        return 1;
    }
    printf("%d Vulkan device%s\n%s", n, n == 1 ? "" : "s", buf);
    return 0;
}
