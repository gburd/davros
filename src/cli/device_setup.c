/*
 * cli/device_setup.c: --device / --gpu-layers / --list-devices through the
 * device interface. See cli/device_setup.h.
 */
#include "cli/device_setup.h"

#include "backend/cpu_backend.h"
#include "distributed/dist_plan.h"
#include "kv_cache/kv_strategy.h"

#include <errno.h>
#include <poll.h>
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

/* One decode step of `rows` rows through part p (slots 0..rows-1, position
 * pos): seconds, the fence waited for here. */
static double probe_step(ApiContext *ctx, int p, int rows, int pos, const Config *cfg) {
    int tok[64], ps[64], sl[64];
    for (int r = 0; r < rows; r++) {
        tok[r] = cfg->bos_token_id >= 0 ? cfg->bos_token_id : 1;
        ps[r] = pos;
        sl[r] = r % ctx->parts_slots;
    }
    DvStep st = { rows, tok, NULL, ps, sl, NULL };
    double t0 = secs_now();
    int fd = -1;
    if (ctx->part_ops[p]->begin(ctx->parts[p], &st, &fd) != 0) return 0;
    if (fd >= 0) {
        struct pollfd pf = { fd, POLLIN, 0 };
        while (poll(&pf, 1, 60 * 1000) < 0 && errno == EINTR) {}
        close(fd);
    }
    (void)ctx->part_ops[p]->end(ctx->parts[p]);
    return secs_now() - t0;
}

/* Data mode's startup probe (ROADMAP 5.4): each part's decode step at 1
 * row and at `rows` rows, the best of 3 after a warm-up, into
 * ctx->probe_t1/tn. The probe writes KV at position 0..3 of the first
 * slots, which every request overwrites from position 0. */
static void probe_parts(ApiContext *ctx, const Config *cfg, int rows) {
    if (rows > 64) rows = 64;
    if (rows > ctx->parts_slots * 8) rows = ctx->parts_slots * 8;
    ctx->probe_rows = rows;
    for (int p = 0; p < ctx->n_parts; p++) {
        double b1 = 1e9, bn = 1e9;
        (void)probe_step(ctx, p, rows, 0, cfg);   /* warm-up: first-use allocations, pipelines */
        for (int k = 0; k < 3; k++) {
            double t1 = probe_step(ctx, p, 1, 1 + k, cfg), tn = probe_step(ctx, p, rows, 1 + k, cfg);
            if (t1 > 0 && t1 < b1) b1 = t1;
            if (tn > 0 && tn < bn) bn = tn;
        }
        ctx->probe_t1[p] = b1;
        ctx->probe_tn[p] = bn;
        printf("[placement] %s: decode step %.2f ms at 1 row (%.0f tok/s), %.2f ms at %d rows "
               "(%.0f tok/s)\n", ctx->part_ops[p]->device_name(ctx->part_dev[p]), b1 * 1e3, 1 / b1,
               bn * 1e3, rows, rows / bn);
    }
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
    int data = o->placement && strcmp(o->placement, "data") == 0;
    if (data && gl < n_layers) {
        fprintf(stderr, "Error: --placement data puts the whole model on each device; drop "
                "--gpu-layers %d\n", gl);
        return -1;
    }
    ctx->placement = data ? "data" : gl == n_layers ? "single"
                   : o->placement && strcmp(o->placement, "single") == 0 ? "single" : "layers";
    if (gl == 0) {
        /* Nothing on the accelerator: the server's own CPU path, no parts. */
        printf("[GPU] --gpu-layers 0: the model runs on the CPU\n");
        return 0;
    }

    /* Step 1: open what the split needs and check each device can run the
     * model. */
    const DvBackendOps *cpu = dv_backend_cpu();
    DvDevice *cd = NULL, *gd = NULL;
    if (gl < n_layers || data) {
        cpu_backend_set_pool(tp);
        cd = open_checked(cpu, 0, cfg, w, mc, o->device);
        if (!cd) return -1;
    }
    gd = open_checked(ops, index, cfg, w, mc, o->device);
    if (!gd) {
        if (cd) cpu->close(cd);
        return -1;
    }

    /* Step 2: one context per slot for both parts: the accelerator part's
     * KV (the last gl layers) must fit device memory, and the CPU part's
     * (the first n_layers - gl) the host's KV budget. */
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
        if (fit == 0) {
            fprintf(stderr, "Error: --device %s: the KV cache of the %d CPU layers for %d request%s "
                    "does not fit in its budget, %.2f GB (--kv-ram-fraction); use a smaller "
                    "--parallel, a larger --gpu-layers or --kv-ram-fraction\n",
                    o->device, cpu_layers, o->slots, o->slots == 1 ? "" : "s", budget / 1e9);
            cpu->close(cd);
            ops->close(gd);
            return -1;
        }
        if (fit < ctx_len) {
            ctx_len = fit;
            printf("[CPU] context per request %d tokens (KV budget %.2f GB for %d request%s)\n",
                   ctx_len, budget / 1e9, o->slots, o->slots == 1 ? "" : "s");
        }
    }
    if (ctx_len < cfg->seq_len) cfg->seq_len = ctx_len;
    if (ctx->server_config.max_tokens_limit > ctx_len) ctx->server_config.max_tokens_limit = ctx_len;

    /* Step 3: the parts, in layer order (data mode: the CPU's whole model,
     * then the GPU's). */
    if (cd) {
        DvPartSpec cs = { 0, cpu_layers, o->slots, ctx_len, o->rows };
        if (add_part(ctx, cpu, cd, cfg, w, &cs, o->device) != 0) {
            if (gd) ops->close(gd);
            return -1;
        }
    }
    {
        DvPartSpec gs = { n_layers - gl, n_layers, o->slots, ctx_len, o->rows };
        if (add_part(ctx, ops, gd, cfg, w, &gs, o->device) != 0) {
            device_teardown(ctx);
            return -1;
        }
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
                   "(%.2f GB)\n", ctx->gpu_name, n_layers - gl, n_layers - 1,
                   (double)ops->part_memory(ctx->gpu_part) / 1e9, n_layers - gl - 1,
                   (double)cpu->part_memory(ctx->parts[0]) / 1e9);
    }
    if (data) probe_parts(ctx, cfg, o->rows < 16 ? o->rows : 16);
    return 0;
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
