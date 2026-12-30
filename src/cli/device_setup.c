/*
 * cli/device_setup.c: --device / --gpu-layers / --list-devices through the
 * device interface. See cli/device_setup.h.
 */
#include "cli/device_setup.h"
#include "engine/placement.h"
#include "engine/placement_cache.h"

#include "backend/cpu_backend.h"
#include "distributed/dist_plan.h"
#include "cli/tensor_override.h"
#include "engine/batch_core.h"
#include "engine/host_ffn.h"
#include "engine/prefill_dev.h"
#include "kv_cache/kv_quant_ops.h"
#include "kv_cache/kv_strategy.h"
#include "core/bw_cache.h"
#include "core/hardware_profile.h"
#include "core/src_tensor.h"
#include "math/simd_dispatch.h"
#include "transformer/dflash.h"
#include "transformer/moe_stream.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <limits.h>
#include <string.h>
#include <xtc.h>
#include <xtc_accel.h>
#include <xtc_blocking.h>
#include <xtc_future.h>

/* The accelerator's backend name and device index from --device. */
static void parse_device(const char *device, char *name, size_t cap, int *index) {
    const char *colon = strchr(device, ':');
    size_t n = colon ? (size_t)(colon - device) : strlen(device);
    if (n >= cap) n = cap - 1;
    memcpy(name, device, n);
    name[n] = '\0';
    *index = colon ? atoi(colon + 1) : -1;
}

/* The device index of --device name:X: X itself when it is a number, else
 * the first of ops' devices (its list, "i: NAME ...") whose name starts
 * with X, in any case (openvino:NPU, openvino:npu, openvino:GPU); index
 * (-1, the default device) when there is no suffix. -2 when X names no
 * device: printed, with the devices there are. */
static int device_index(const DvBackendOps *ops, const char *device, int index) {
    const char *colon = strchr(device, ':');
    if (!colon || (colon[1] >= '0' && colon[1] <= '9')) return index;
    char buf[4096] = "", names[1024] = "";
    if (ops->list(buf, sizeof(buf)) < 0) {
        fprintf(stderr, "Error: --device %s: %s lists no devices: %s\n", device, ops->name, buf);
        return -2;
    }
    size_t want = strlen(colon + 1), used = 0;
    for (char *line = buf; *line; ) {
        char *nl = strchr(line, '\n'), *sp = strchr(line, ' ');
        if (nl) *nl = '\0';
        if (sp && strlen(sp + 1) >= want) {
            int eq = 1;
            for (size_t k = 0; k < want && eq; k++)
                eq = tolower((unsigned char)sp[1 + k]) == tolower((unsigned char)colon[1 + k]);
            if (eq) return atoi(line);
        }
        if (sp && used < sizeof(names)) {
            const char *end = strchr(sp + 1, ' ');
            int k = snprintf(names + used, sizeof(names) - used, "%s%.*s", used ? ", " : "",
                             (int)(end ? end - sp - 1 : (long)strlen(sp + 1)), sp + 1);
            if (k > 0) used += (size_t)k;
        }
        if (!nl) break;
        line = nl + 1;
    }
    fprintf(stderr, "Error: --device %s: %s has no device named %s (it has: %s)\n", device, ops->name,
            colon + 1, names[0] ? names : "none");
    return -2;
}

/* The model's bytes: a .gguf's size, or a Hugging Face directory's shards. */
static size_t file_bytes(const char *path) { return src_path_bytes(path); }

int device_attention(const DeviceSetupOptions *o) {
    return o->gpu_attention && strcmp(o->gpu_attention, "gqa") == 0 ? DV_ATTN_GQA : DV_ATTN_HEAD;
}

/* The backend's own count where it has one (part_fixed_bytes: every
 * buffer the part would make but its KV, the weights as the device
 * stores them and its scratch for max_seq positions and `rows` rows a
 * step; Vulkan and CUDA). A backend without it (or whose count fails) is
 * estimated by the file's share of the layers, plus an F16 classifier on
 * a part that has the last layer but not the first (the file's share
 * holds the embedding, which stands in for the head only on a part with
 * every layer). Review w8-cpuk-4 F3: the share is 2.5 to 4.8 times low
 * for an IQ or low K-quant model that a GPU holds as Q8_0, so every GPU
 * module counts its own parts. */
size_t device_part_bytes(const DvBackendOps *ops, DvDevice *gd, const Config *cfg,
                         const TransformerWeights *w, const MoEConfig *mc, const GpuPartSize *ps) {
    const int n = cfg->n_layers;
    if (dv_op_has(ops, part_fixed_bytes)) {
        DvPartSpec s = { ps->l0, ps->l1, ps->slots > 0 ? ps->slots : 1, ps->max_seq, ps->rows,
                         mc, NULL, dv_spec_attention(ops, ps->attention), ps->draft, 0, 0 };
        size_t b = ops->part_fixed_bytes(gd, cfg, w, &s);
        if (b > 0 && ps->draft && dv_op_has(ops, draft_bytes)) b += ops->draft_bytes(gd, &s);
        if (b > 0) return b;
    }
    size_t total = ps->file / (size_t)n * (size_t)(ps->l1 - ps->l0);
    if (ps->l1 == n && ps->l0 > 0) total += (size_t)cfg->vocab_size * (size_t)cfg->dim * 2;
    return total;
}

/* What placement keeps spare on the device beside a part it sizes by the
 * backend's count (part_fixed_bytes), on a device with its own memory:
 * the runtime's allocations after open (CUDA graphs, cuBLAS, the Vulkan
 * driver's) and other processes' growth (2026-11-29). A fixed amount, not
 * a share: 15% of a 22.5 GB L4 halved Qwen3-30B-A3B's context (review
 * w8-place-5, F4). */
#define DEVICE_PART_RESERVE ((size_t)512 << 20)

size_t device_part_room(const DvBackendOps *ops, DvDevice *d, size_t room) {
    if (dv_op_has(ops, part_fixed_bytes) && !dv_device_host_memory(ops, d) &&
        dv_device_free(ops, d) > 0)
        return room > DEVICE_PART_RESERVE ? room - DEVICE_PART_RESERVE : 0;
    return room / 100 * 85;
}

/* The memory a part on (ops, d) may take, before the 85% placement keeps
 * spare: the device's free bytes now (device_free) when it can say, else
 * its size; and for a device whose memory is the host's RAM (an integrated
 * GPU, a software device: device_host_memory) no more than the RAM the
 * process may still take, cgroup limits included (free_ram). Such a
 * device's device_memory is its heap size, which can be most of the host's
 * RAM however much of it is in use (2026-11-25: the UHD 630's heap reads
 * 27.8 GB on a host with 62 GB, and auto sized 16 slots of KV into it and
 * was killed in a 16 GB cgroup); a discrete GPU's heap may be half used by
 * another process. */
static long long free_ram(void);
size_t device_room(const DvBackendOps *ops, DvDevice *d) {
    PlacementHeap h = { (double)ops->device_memory(d), (double)dv_device_free(ops, d) };
    if (dv_device_host_memory(ops, d)) {
        long long ram = free_ram();
        if (ram > 0 && (h.free <= 0 || (double)ram < h.free)) h.free = (double)ram;
    }
    return (size_t)(placement_heap_room(h) / 0.85);
}

/* The RAM the process may still take (tn_get_free_ram: MemAvailable, or
 * less under a cgroup limit). DAVROS_TEST_FREE_RAM (bytes) stands in for
 * it in the e2e tests. */
static long long free_ram(void) {
    const char *fake = getenv("DAVROS_TEST_FREE_RAM");
    return fake && *fake ? atoll(fake) : tn_get_free_ram();
}

/* free_ram() for weights that stay in the mapped file
 * (tn_get_mappable_ram). */
static long long mappable_ram(void) {
    const char *fake = getenv("DAVROS_TEST_FREE_RAM");
    return fake && *fake ? atoll(fake) : tn_get_mappable_ram();
}

/* device_part_ctx's grain and floor, as device_multi's MULTI_CTX_STEP. */
#define DEVICE_CTX_STEP 256

/* Whether the server's parts on ops page their KV (docs/design/gpu-paged-kv.md): the module
 * has the kv_blocks op, and the start is one batch_core_paged takes (one route, no disk
 * checkpoints, no tensor-parallel group, a model whose attention KV grows with the context).
 * The planner then counts a part's KV by the blocks it will hold. */
static int device_paged(const DvBackendOps *ops, const MoEConfig *mc, const DeviceSetupOptions *o) {
    if (!dv_op_has(ops, kv_blocks) || o->tp > 1 || o->kv_disk) return 0;
    if (o->placement && strcmp(o->placement, "data") == 0) return 0;
    return !(mc && (mc->is_ssm || mc->is_nemotron_h));
}

/* The positions of KV a paged part must hold at least: one whole context, and the least
 * context per request the planner cuts to (DEVICE_CTX_STEP) for every request. A request
 * past that waits for blocks or preempts (batch_core's plan_blocks). Contiguous: every
 * request's whole context. */
static long long kv_floor(int paged, int slots, int ctx) {
    const long long s = slots > 0 ? slots : 1, all = s * ctx;
    if (!paged) return all;
    const long long each = s * (ctx < DEVICE_CTX_STEP ? ctx : DEVICE_CTX_STEP);
    return each > ctx ? each : ctx;
}

/* The blocks a paged part made at ctx positions a request takes: what room leaves after the
 * part's other bytes (fixed), at most every request's whole context, at least least_pos
 * positions (gpu_kv_plan's). 0 when not even that fits (the caller has checked it does). */
static int kv_blocks_for(size_t room, size_t fixed, size_t per_pos, int slots, int ctx,
                         long long least_pos) {
    const long long per_block = (long long)per_pos * DV_KV_BLOCK;
    const long long ctx_blocks = (ctx + DV_KV_BLOCK - 1) / DV_KV_BLOCK;
    const long long all = (slots > 0 ? slots : 1) * ctx_blocks;
    const long long least = (least_pos + DV_KV_BLOCK - 1) / DV_KV_BLOCK;
    long long fit = per_block > 0 && room > fixed ? (long long)(room - fixed) / per_block : 0;
    if (fit > all) fit = all;
    if (fit > INT_MAX) fit = INT_MAX;
    return fit < least ? 0 : (int)fit;
}

/* Whether the part of ps's layers at `pos` positions and the KV of slots
 * requests fit room. The part is counted as it would be made at pos: a
 * Vulkan part's split-K scratch exists only from 1024 positions (review
 * w8-place-5b, F8), so a count at the asked context can refuse a part that
 * fits at a shorter one. */
static int part_fits_at(const DvBackendOps *ops, DvDevice *gd, const Config *cfg,
                        const TransformerWeights *w, const MoEConfig *mc, const GpuPartSize *ps,
                        size_t room, int slots, int paged, size_t per_pos, int pos) {
    GpuPartSize at = *ps;
    at.max_seq = pos;
    const size_t fixed = device_part_bytes(ops, gd, cfg, w, mc, &at);
    return (double)fixed + (double)kv_floor(paged, slots, pos) * (double)per_pos <= (double)room;
}

int device_part_ctx(const DvBackendOps *ops, DvDevice *gd, const Config *cfg,
                    const TransformerWeights *w, const MoEConfig *mc, const GpuPartSize *ps,
                    size_t room, int slots, int paged) {
    const size_t per_pos = ops->kv_bytes_per_pos(gd, cfg, mc, ps->l0, ps->l1);
    const int want = ps->max_seq;
    if (part_fits_at(ops, gd, cfg, w, mc, ps, room, slots, paged, per_pos, want)) return want;
    if (want <= DEVICE_CTX_STEP ||
        !part_fits_at(ops, gd, cfg, w, mc, ps, room, slots, paged, per_pos, DEVICE_CTX_STEP))
        return 0;
    /* Bisect over the multiples of DEVICE_CTX_STEP below want: lo steps
     * fit, hi + 1 steps do not (or are want itself, which did not). A part
     * just past its room so loses less than a step, where halving lost
     * half its context (review w8-place-7 N3: 138 MB of GQA partials took
     * the 1050 Ti from 61440 positions to 30720). The count grows with the
     * context, so the largest fitting multiple is found. */
    int lo = 1, hi = (want - 1) / DEVICE_CTX_STEP;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (part_fits_at(ops, gd, cfg, w, mc, ps, room, slots, paged, per_pos,
                         mid * DEVICE_CTX_STEP))
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo * DEVICE_CTX_STEP;
}

/* Row 5-224: a cut used to be one stdout line, and every longer prompt
 * then failed at the request (GPT-OSS-20B at --n-cpu-moe 14 on an 8 GB
 * card: 256 positions, 0 of 16 requests of 260 tokens served). */
int device_ctx_cut(const DeviceSetupOptions *o, const char *who, int ctx_len, int max_seq) {
    if (ctx_len >= max_seq) return 0;
    if (o->ctx_given) {
        fprintf(stderr, "Error: --ctx-size %d: the %s holds %d positions a request for "
                "%d request%s; use a smaller --ctx-size or --parallel%s\n", max_seq, who, ctx_len,
                o->slots, o->slots == 1 ? "" : "s",
                o->cpu_moe != CPU_MOE_UNSET ? ", or a larger --n-cpu-moe" : "");
        return -1;
    }
    fprintf(stderr, "Warning: the %s cuts the context per request from %d to %d "
            "positions; a longer prompt is refused (with --ctx-size given, the start is)\n", who,
            max_seq, ctx_len);
    return 0;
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
    long long ram = free_ram();
    long long budget = kv_strategy_budget_tokens(&c, mc, ram);
    if (budget < host_ctx) budget = host_ctx;
    *bytes = (double)budget * (double)kv_strategy_bytes_per_token(&c, mc);
    if (ram <= 0 || (long long)slots * ctx_len <= budget) return ctx_len;
    long long fit = budget / slots;
    int floor = ctx_len < 256 ? ctx_len : 256;
    return fit < floor ? 0 : (int)fit;
}

/* fit_cpu_context's budget in positions: what the CPU part's KV of cpu_layers may hold
 * (at least one host context; 0: free RAM unknown, no cap). */
static long long cpu_kv_budget(const Config *cfg, const MoEConfig *mc, int cpu_layers,
                               int host_ctx) {
    Config c = *cfg;
    c.n_layers = cpu_layers;
    const long long ram = free_ram();
    if (ram <= 0) return 0;
    const long long budget = kv_strategy_budget_tokens(&c, mc, ram);
    return budget < host_ctx ? host_ctx : budget;
}

void device_note_kv_types(ApiContext *ctx, const Config *cfg, const MoEConfig *mc) {
    /* The GPU modules' head width (QK-norm models have their own). */
    const int hd = mc && mc->has_qk_norm && mc->attn_head_dim > 0 ? mc->attn_head_dim
                                                                  : cfg->dim / cfg->n_heads;
    for (int i = 0; i < ctx->n_parts; i++) {
        const DvBackendOps *ops = ctx->part_ops[i];
        /* The CPU backend's parts keep the CPU's own KV rows (kvq_row_layout;
         * the wide-head cache of a QK-norm model in F32 at any --kv-type),
         * which the GPU byte counts below do not describe. */
        if (strcmp(ops->name, "cpu") == 0) {
            ctx->part_kv[i] = mc && mc->has_qk_norm                ? "f32"
                              : kv_strategy_kv_type() == KV_TYPE_I8 ? "i8"
                              : kv_strategy_kv_type() == KV_TYPE_I4 ? "i4"
                                                                    : "f32";
            continue;
        }
        /* A part's first layer's K and V: two rows of n_kv_heads x hd. */
        const int l0 = ctx->part_l0[i];
        const size_t per = ops->kv_bytes_per_pos(ctx->part_dev[i], cfg, mc, l0, l0 + 1);
        const size_t elems = (size_t)2 * (size_t)cfg->n_kv_heads * (size_t)hd;
        ctx->part_kv[i] = per == 0                 ? NULL
                          : per * 16 == elems * 64 ? "f32"
                          : per * 16 == elems * 32 ? "f16"
                          : per * 16 == elems * 17 ? "i8"
                                                   : NULL;
    }
}

void device_note_kernels(ApiContext *ctx, const Config *cfg) {
    for (int i = 0; i < ctx->n_parts; i++) {
        const DvBackendOps *ops = ctx->part_ops[i];
        char *k = ctx->part_kernels[i];
        dv_part_kernels(ops, ctx->parts[i], k, sizeof(ctx->part_kernels[i]));
        const int l0 = ctx->part_l0[i];
        const int l1 = i + 1 < ctx->n_parts && ctx->part_l0[i + 1] > l0 ? ctx->part_l0[i + 1]
                                                                       : cfg->n_layers;
        printf("[kernels] %s (%s), layers %d-%d: %s\n", ops->name,
               ops->device_name(ctx->part_dev[i]), l0, l1 - 1,
               k[0] ? k : "unknown (the module does not say)");
    }
}

void device_teardown(ApiContext *ctx) {
    if (ctx->enc_dev.enc) {
        ctx->gpu_ops->enc_free(ctx->enc_dev.enc);
        ctx->gpu_ops->close(ctx->gpu_dev);
        ctx->enc_dev.enc = NULL;
        ctx->enc_dev.ops = NULL;
    }
    if (ctx->prefill_part) {
        ctx->prefill_ops->part_free(ctx->prefill_part);
        ctx->prefill_ops->close(ctx->prefill_dev);
        ctx->prefill_part = NULL;
        ctx->prefill_dev = NULL;
        ctx->prefill_ops = NULL;
    }
    for (int i = ctx->n_parts - 1; i >= 0; i--) {
        ctx->part_ops[i]->part_free(ctx->parts[i]);
        for (int k = ctx->part_tp[i] - 2; k >= 0; k--)
            ctx->part_ops[i]->close(ctx->part_tp_dev[i][k]);
        ctx->part_ops[i]->close(ctx->part_dev[i]);
        ctx->parts[i] = NULL;
        ctx->part_dev[i] = NULL;
        ctx->part_tp[i] = 0;
    }
    ctx->n_parts = 0;
    host_ffn_free(&ctx->moe_split);
    ctx->moe_split_n = 0;
    ctx->multi_device = 0;
    ctx->gpu_ops = NULL;
    ctx->gpu_dev = NULL;
    ctx->gpu_part = NULL;
    ctx->gpu_layers = 0;
}

/* Places layers [spec->l0, spec->l1) on the opened device d as the next
 * part; the part list owns d from here on (closed with it). On failure d is
 * closed. */
static void register_part(ApiContext *ctx, const DvBackendOps *ops, DvDevice *d,
                          const DvPartSpec *spec, DvPart *p);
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
    register_part(ctx, ops, d, spec, p);
    return 0;
}

/* add_part with spec's DFlash draft on the part; a part that cannot hold it is made without
 * it (the draft then runs on the CPU, ctx->draft_why says why). */
static int add_draft_part(ApiContext *ctx, const DvBackendOps *ops, DvDevice *d,
                          const Config *cfg, const TransformerWeights *w, DvPartSpec *spec,
                          const char *device) {
    if (!spec->draft) return add_part(ctx, ops, d, cfg, w, spec, device);
    char err[256] = "";
    DvPart *p = ops->part_create(d, cfg, w, spec, err, sizeof(err));
    if (p) {
        register_part(ctx, ops, d, spec, p);
        ctx->draft_part = 1;
        return 0;
    }
    static char why[320];
    snprintf(why, sizeof(why), "the device did not take the draft: %s", err);
    ctx->draft_why = why;
    fprintf(stderr, "[GPU] %s; it drafts on the CPU\n", why);
    spec->draft = NULL;
    return add_part(ctx, ops, d, cfg, w, spec, device);
}

/* p (layers spec->l0 .. on d) as the next part; the part list owns d. */
static void register_part(ApiContext *ctx, const DvBackendOps *ops, DvDevice *d,
                          const DvPartSpec *spec, DvPart *p) {
    int i = ctx->n_parts++;
    ctx->parts_slots = spec->n_slots;
    ctx->part_l0[i] = spec->l0;
    ctx->part_ops[i] = ops;
    ctx->part_dev[i] = d;
    ctx->parts[i] = p;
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
    return (double)xtc_clock_mono() * 1e-9;
}

/* One decode step of `rows` rows through a part (slots 0 .. n_slots-1 in
 * turn, position pos), its fence waited for here: seconds, or 0 when the
 * part failed. */
static double probe_step(const DvBackendOps *ops, DvPart *p, int n_slots, int rows, int pos,
                         const Config *cfg, int first) {
    int tok[64];
    float *x = NULL;
    int ps[64], sl[64], ids[64];
    const int *tb[64];
    if (rows > 64) rows = 64;
    for (int r = 0; r < rows; r++) {
        tok[r] = cfg->bos_token_id >= 0 ? cfg->bos_token_id : 1;
        ps[r] = pos;
        sl[r] = r % n_slots;
        ids[r] = sl[r];   /* a paged part: block id slot for the slot's first block */
        tb[r] = &ids[r];
    }
    const int paged = dv_op_has(ops, kv_blocks) && ops->kv_blocks(p) > sl[rows - 1];
    if (dv_op_has(ops, kv_blocks) && ops->kv_blocks(p) > 0 && (!paged || pos >= DV_KV_BLOCK))
        return 0;
    /* Sliding blocks (row 5-274): the same one-entry tables, when the part has as many. */
    const int swa = dv_op_has(ops, kv_blocks_swa) ? ops->kv_blocks_swa(p) : 0;
    if (swa > 0 && swa <= sl[rows - 1]) return 0;
    if (!first) {   /* a later part: zero hidden states (the time does not depend on them) */
        x = (float *)calloc((size_t)rows * (size_t)cfg->dim, sizeof(float));
        if (!x) return 0;
    }
    DvStep st = { rows, first ? tok : NULL, x, ps, sl, NULL, NULL, NULL, paged ? tb : NULL,
                  swa > 0 ? tb : NULL };
    double t0 = secs_now();
    int fd = -1, ok = ops->begin(p, &st, &fd) == 0;
    if (ok && fd >= 0) (void)dv_fence_wait(fd);
    if (ok) ok = ops->end(p) != NULL;
    double t = secs_now() - t0;
    free(x);
    return ok ? t : 0;
}

/* The best of 5 decode steps at `rows` rows, after two warm-ups. The
 * probe writes KV at positions 0..5 of the first slots, which every
 * request overwrites from position 0. */
static double probe_steps(const DvBackendOps *ops, DvPart *p, int n_slots, int rows, const Config *cfg,
                          int first, int warm, int timed) {
    double best = 0;
    for (int k = 0; k < warm; k++) (void)probe_step(ops, p, n_slots, rows, 0, cfg, first);
    for (int k = 0; k < timed; k++) {
        double t = probe_step(ops, p, n_slots, rows, 1 + k, cfg, first);
        if (t > 0 && (best == 0 || t < best)) best = t;
    }
    return best;
}

/* Two warm-ups: the first builds this row count's pipelines and buffers,
 * the second lets an idle GPU clock up. */
static double probe_best(const DvBackendOps *ops, DvPart *p, int n_slots, int rows,
                         const Config *cfg, int first) {
    return probe_steps(ops, p, n_slots, rows, cfg, first, 2, 5);
}

/* A split's two probe parts in turn, as a serial split serves (the CPU
 * part, then the GPU part, alternating with no pause between them): each
 * part's mean step at `rows` rows over about PROBE_CHAIN_S seconds after
 * two warm-up rounds, into t[0] (CPU) and t[1] (GPU); 0 for a part whose
 * step failed. An integrated GPU slows the CPU part here more than either
 * part's steps alone show, and the slowdown builds over a second or so
 * (floki's Iris Xe: a best of 5 read the CPU part x1.14 to x1.70 from
 * start to start; served, x1.75), hence a mean over a while. */
#define PROBE_CHAIN_S 1.0
static void probe_chain(const DvBackendOps *gops, DvPart *gp, const DvBackendOps *cops, DvPart *cp,
                        const Config *cfg, int rows, double t[2]) {
    double sum[2] = { 0, 0 }, t0 = 0;
    int steps = 0;
    t[0] = t[1] = 0;
    for (int k = 0; k < 200; k++) {
        double c = probe_step(cops, cp, 1, rows, 1 + k % 4, cfg, 1);
        double g = probe_step(gops, gp, 1, rows, 1 + k % 4, cfg, 0);
        if (c <= 0 || g <= 0) return;
        if (k == 1) t0 = secs_now();
        if (k < 2) continue;
        sum[0] += c;
        sum[1] += g;
        steps++;
        if (steps >= 5 && secs_now() - t0 > PROBE_CHAIN_S) break;
    }
    t[0] = sum[0] / steps;
    t[1] = sum[1] / steps;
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

/* Data's prompt probe (placement_pick_prompts): one prompt step of one
 * sequence's `rows` rows at positions 0 .. rows - 1 through part p, the
 * last row's logits wanted as a served prompt chunk's are: seconds, or 0
 * when the step failed. The rows write KV in the part's first slot, which
 * a request overwrites from position 0. A part that pages its KV (auto's
 * GPU part, plan_fit) takes the sequence in its first four blocks. */
static double probe_prompt_step(const DvBackendOps *ops, DvPart *p, const Config *cfg, int rows) {
    static const int seq_blocks[64 / DV_KV_BLOCK] = { 0, 1, 2, 3 };
    int tok[64], pos[64], sl[64];
    const int *tb[64];
    unsigned char want[64];
    if (rows > 64) rows = 64;
    for (int r = 0; r < rows; r++) {
        tok[r] = cfg->bos_token_id >= 0 ? cfg->bos_token_id : 1;
        pos[r] = r;
        sl[r] = 0;
        tb[r] = seq_blocks;
        want[r] = r == rows - 1;
    }
    const int blocks = dv_op_has(ops, kv_blocks) ? ops->kv_blocks(p) : 0;
    if (blocks > 0 && blocks < 64 / DV_KV_BLOCK) return 0;
    /* Sliding blocks (row 5-274): the same tables. */
    const int swa = dv_op_has(ops, kv_blocks_swa) ? ops->kv_blocks_swa(p) : 0;
    if (swa > 0 && swa < 64 / DV_KV_BLOCK) return 0;
    DvStep st = { rows, tok, NULL, pos, sl, want, NULL, NULL, blocks > 0 ? tb : NULL,
                  swa > 0 ? tb : NULL };
    double t0 = secs_now();
    int fd = -1, ok = ops->begin(p, &st, &fd) == 0;
    if (ok && fd >= 0) (void)dv_fence_wait(fd);
    if (ok) ok = ops->end(p) != NULL;
    double t = secs_now() - t0;
    return ok ? t : 0;
}

/* probe_prompt_step's best of three after a warm-up, in seconds a row (0:
 * a step failed). */
static double probe_prompt_rate(const DvBackendOps *ops, DvPart *p, const Config *cfg, int rows) {
    double best = 0;
    for (int k = 0; k < 4; k++) {
        double t = probe_prompt_step(ops, p, cfg, rows);
        if (t <= 0) return 0;
        if (k > 0 && (best == 0 || t < best)) best = t;
    }
    return best / (rows > 64 ? 64 : rows);
}

/* Both parts of data mode stepping `rows` rows at the same time, each on a
 * thread of its own, for about 0.5 s: each part's mean step seconds with
 * the other busy, in t_both[0..1]. A GPU that shares the CPU's die (or its
 * memory bandwidth), and the thread that feeds it, slow down here. */
typedef struct {
    const DvBackendOps *ops;
    DvPart *p;
    int n_slots, rows, steps;
    int first;                 /* the part has layer 0: it takes tokens, else hidden states */
    const Config *cfg;
    double secs;
    atomic_int *stop;
    xtc_promise_t *done;
    int prompt;                /* prompt steps (probe_prompt_step), not decode steps */
} ProbeRun;

/* One device's half, on a blocking-pool thread (ROADMAP 2.8: no threads of
 * the probe's own); done is set when it returns. */
static int probe_run(void *arg) {
    ProbeRun *r = (ProbeRun *)arg;
    double t0 = secs_now();
    while (!atomic_load(r->stop) && r->steps < 200) {
        const int pos = 1 + r->steps % 4;
        double t = r->prompt ? probe_prompt_step(r->ops, r->p, r->cfg, r->rows)
                             : probe_step(r->ops, r->p, r->n_slots, r->rows, pos, r->cfg, r->first);
        if (t <= 0) break;
        r->steps++;
        if (secs_now() - t0 > 0.5) atomic_store(r->stop, 1);
    }
    r->secs = secs_now() - t0;
    (void)xtc_promise_set(r->done, 0, XTC_OK);
    return 0;
}

/* prompt: probe_prompt_step's steps of `rows` rows of one sequence, not
 * decode steps (part's first layer must be 0). */
static void probe_concurrent(const DvBackendOps *const ops[2], DvPart *const part[2],
                             const int n_slots[2], const int first[2], const Config *cfg, int rows,
                             int prompt, double t_both[2]) {
    atomic_int stop;
    atomic_init(&stop, 0);
    ProbeRun run[2];
    xtc_future_t *fut[2] = { NULL, NULL };
    for (int p = 0; p < 2; p++) {
        ProbeRun r = { ops[p], part[p], n_slots[p], rows, 0, first[p], cfg, 0, &stop, NULL,
                       prompt };
        run[p] = r;
        if (xtc_future_create(&run[p].done, &fut[p]) != XTC_OK) fut[p] = NULL;
        if (fut[p] && xtc_blocking_submit(probe_run, &run[p]) != XTC_OK) {
            xtc_promise_destroy(run[p].done);
            (void)xtc_future_wait(fut[p], NULL, -1);
            fut[p] = NULL;
        }
    }
    int started[2];
    for (int p = 0; p < 2; p++) {
        started[p] = fut[p] != NULL;
        if (started[p]) (void)xtc_future_wait(fut[p], NULL, -1);
    }
    for (int p = 0; p < 2; p++)
        t_both[p] = started[p] && run[p].steps > 0 ? run[p].secs / run[p].steps : 0;
}

/* Data mode's drag (ctx->probe_drag): each part's step with the other
 * running beside it, over its step alone. probe_drag[0] is how much the
 * CPU part running slows the GPU's, [1] the reverse. Logged. */
static void probe_drag(ApiContext *ctx, const Config *cfg, int rows) {
    double t_both[2] = { 0, 0 };
    const int n_slots[2] = { ctx->parts_slots, ctx->parts_slots }, first[2] = { 1, 1 };
    probe_concurrent(ctx->part_ops, ctx->parts, n_slots, first, cfg, rows, 0, t_both);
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

/* What device_setup decided before the parts exist (build_parts). */
typedef struct {
    const DvBackendOps *ops;   /* the accelerator's backend */
    DvDevice *gd, *cd;         /* the accelerator, and the CPU (NULL: not used) */
    int gl;                    /* layers on the accelerator */
    int data;                  /* data mode: both devices hold the whole model */
    int auto_fit;              /* auto, the model fits the GPU: the GPU, the CPU or both (plan_fit) */
    int auto_pipe;             /* auto split: keep the pipeline only if it pays */
    const MoEConfig *mc;       /* the model's, for every DvPartSpec */
    const TransformerWeights *w;   /* the model's, for device_part_bytes */
    /* auto's split from the placement cache: the cached pipeline request
     * count (0 never), or -1 when the split was probed (split_key: where
     * to save it, 0 none). */
    int pipe_cached;
    uint64_t split_key;
    /* plan_split's pick with its stage scales (SplitProbe), for
     * split_pipeline's check of the mode it costed and for plan_pipeline
     * (all 0: not probed, a cached split). */
    PlacementLayers pick;
    /* plan_split's choice for the served-step log line: "the CPU alone",
     * "a serial split" or "a two-group split", and its predicted step
     * seconds (0: not probed). */
    const char *pred_mode;
    double pred_step;
    int attention;             /* the GPU parts' DvPartSpec.attention (dv_spec_attention) */
    int paged;                 /* the parts page their KV (device_paged) */
} PartPlan;

/* One probe round of plan_fit: the GPU part gp and the CPU probe part cp
 * at `rows` rows and at 1, alone, and (rows > 1) both at once, into *f
 * (cost lines and drags) and the raw step seconds g[], c[] ([0] 1 row,
 * [1] `rows`). The first round warms up as probe_best does (two steps
 * untimed, the best of five); a later one finds the pipelines built and
 * the clocks up and times the best of two. On a UHD 630 with SmolLM2-1.7B
 * at 16 rows (2.3 s a GPU step) three rounds take about 1.6 times one
 * round of the first kind. Returns 0, or -1 when a step failed. */
static int probe_round(const DvBackendOps *ops, DvPart *gp, int gs, DvPart *cp, const Config *cfg,
                       int rows, int later, PlacementFit *f, double g[2], double c[2]) {
    const DvBackendOps *cpu = dv_backend_cpu();
    double both[2] = { 0, 0 };   /* [0] the CPU's step, [1] the GPU's, both running */
    int warm = later ? 0 : 2, timed = later ? 2 : 5;
    /* R rows first: an idle GPU clocks up on them (probe_parts). */
    g[1] = probe_steps(ops, gp, gs, rows, cfg, 1, warm, timed);
    g[0] = rows > 1 ? probe_steps(ops, gp, gs, 1, cfg, 1, warm, timed) : g[1];
    c[1] = probe_steps(cpu, cp, 1, rows, cfg, 1, warm, timed);
    c[0] = rows > 1 ? probe_steps(cpu, cp, 1, 1, cfg, 1, warm, timed) : c[1];
    if (!g[0] || !g[1] || !c[0] || !c[1]) return -1;
    const DvBackendOps *po[2] = { cpu, ops };
    DvPart *pa[2] = { cp, gp };
    const int ns[2] = { 1, gs }, first[2] = { 1, 1 };
    if (rows > 1) probe_concurrent(po, pa, ns, first, cfg, rows, 0, both);
    f->gpu = placement_cost_fit(1, g[0], rows, g[1]);
    f->cpu = placement_cost_fit(1, c[0], rows, c[1]);
    f->drag_gpu = both[1] > g[1] ? both[1] / g[1] : 1.0;
    f->drag_cpu = both[0] > c[1] ? both[0] / c[1] : 1.0;
    return 0;
}

/* The placement cache's key for this start (engine/placement_cache.h):
 * plan_fit's decision, or with split the layer split's (gpu_layers then
 * the GPU's layer bound), or with moe_host (the MoE split's host layers,
 * gpu_layers the layer count) its two-group decision's, split then
 * saying --expert-stream. */
static uint64_t fit_key(const DvBackendOps *ops, DvDevice *gd, const DeviceSetupOptions *o,
                        int gpu_layers, int split, const unsigned char *moe_host) {
    char cpu[256], model[128], driver[512];
    tn_bw_cache_cpu_model(model, sizeof(model));
    const TnHardwareProfile *hw = tn_hardware_profile_get();
    /* The CPU's speed depends on its kernels as well as its model. */
    snprintf(cpu, sizeof(cpu), "%s|%s|cls%d", model, tn_simd_backend_name(),
             hw ? (int)hw->classifier_fmt : -1);
    dv_device_driver(ops, gd, driver, sizeof(driver));
    PlacementKey k = { o->model_id, cpu, ops->device_name(gd), driver, ops->name, o->threads, o->slots,
                       o->rows, gpu_layers };
    if (moe_host) return placement_moe_key(&k, o->gpu_attention, moe_host, gpu_layers, split);
    return split ? placement_split_key(&k, o->gpu_attention)
                 : placement_cache_key(&k, o->gpu_attention);
}

/* The pick of plan_fit's cached decision for this start (PLACEMENT_*), or -1 when the cache
 * holds none or --placement-reprobe asks for a new one.
 * NB: plan_fit's own load must find what this one does: the same key and conditions. */
static int fit_cached_pick(const DvBackendOps *ops, DvDevice *gd, const DeviceSetupOptions *o) {
    char dir[1024];
    PlacementEntry e;
    if (o->reprobe || o->model_id == 0 || placement_cache_dir(dir, sizeof(dir)) != 0) return -1;
    const uint64_t key = fit_key(ops, gd, o, o->gpu_layers, 0, NULL);
    return placement_cache_load(dir, key, o->slots, &e) ? e.choice.pick : -1;
}

/* Each step time at its least over the rounds into e, and each drag as
 * the least step beside the other device over the least step alone, as
 * the stable rule's best round takes them (data mode's admission reads
 * them through ctx's probe fields). */
static void entry_best(PlacementEntry *e, const double g[][2], const double c[][2],
                       const PlacementFit *f, int n) {
    double both[2] = { 0, 0 };
    for (int r = 0; r < n; r++) {
        const double v[6] = { c[r][0], c[r][1], g[r][0], g[r][1], f[r].drag_gpu * g[r][1],
                              f[r].drag_cpu * c[r][1] };
        double *out[6] = { &e->t1[0], &e->tn[0], &e->t1[1], &e->tn[1], &both[0], &both[1] };
        for (int i = 0; i < 6; i++)
            if (r == 0 || v[i] < *out[i]) *out[i] = v[i];
    }
    e->drag[0] = both[0] > e->tn[1] ? both[0] / e->tn[1] : 1.0;
    e->drag[1] = both[1] > e->tn[0] ? both[1] / e->tn[0] : 1.0;
}

/* PLACEMENT_PROBE_BUDGET_S, or DAVROS_PLACEMENT_BUDGET_S (seconds; the
 * e2e tests set 0 to exercise the cut). */
static double probe_budget(void) {
    const char *e = getenv("DAVROS_PLACEMENT_BUDGET_S");
    char *end = NULL;
    double v = e && *e ? strtod(e, &end) : -1;
    return v >= 0 && end && *end == '\0' ? v : PLACEMENT_PROBE_BUDGET_S;
}

/* Data's prompt test for plan_fit (placement_pick_prompts) on the GPU part
 * gp and the CPU probe part cp: each device's prompt step of `rows` rows
 * alone (probe_prompt_rate), then both at once, whose steps over the steps
 * alone are the drags. The decode probe's drags do not carry over: on
 * wini's Arc 140V, SmolLM2-135M's decode steps slowed 1.0-1.3x beside the
 * CPU's, and the prompt test with those passed in one of ten starts where
 * served data never beat the Arc. A drag that was not measured is 1, the
 * same as no drag, so a failed concurrent run cannot hide a loss: the
 * rates alone already decide it. Logs the times. */
static void probe_prompts(const DvBackendOps *ops, DvPart *gp, DvPart *cp, const Config *cfg,
                          int rows, PlacementChoice *ch) {
    const DvBackendOps *cpu = dv_backend_cpu();
    PlacementPrompt pr = { probe_prompt_rate(ops, gp, cfg, rows),
                           probe_prompt_rate(cpu, cp, cfg, rows), 1.0, 1.0 };
    const DvBackendOps *po[2] = { cpu, ops };
    DvPart *pa[2] = { cp, gp };
    const int ns[2] = { 1, 1 }, first[2] = { 1, 1 };
    double both[2] = { 0, 0 };   /* [0] the CPU's step, [1] the GPU's, both running */
    if (pr.gpu > 0 && pr.cpu > 0) probe_concurrent(po, pa, ns, first, cfg, rows, 1, both);
    if (both[1] > 0) pr.drag_gpu = both[1] / (pr.gpu * rows);
    if (both[0] > 0) pr.drag_cpu = both[0] / (pr.cpu * rows);
    (void)placement_pick_prompts(ch, &pr, PLACEMENT_DATA_MARGIN);
    printf("[placement] auto: prompt step of %d rows: GPU %.3f ms a row, CPU %.3f; both at once: "
           "GPU x%.2f, CPU x%.2f\n", rows, pr.gpu * 1e3, pr.cpu * 1e3, pr.drag_gpu, pr.drag_cpu);
}

/* plan_fit's measurement: probe rounds with a CPU probe part (the whole
 * model with one slot of 64 positions: review F10, no --parallel slots of
 * KV only to measure), at R rows and at 1, decided by
 * placement_pick_stable. PLACEMENT_PROBE_ROUNDS rounds, then more, up to
 * PLACEMENT_PROBE_MAX, while a comparison that decides the choice sits
 * within its noise of its bar (placement_more_rounds): the CPU against
 * the GPU, and data against the device it is compared with, and while the
 * rounds past the first PLACEMENT_PROBE_ROUNDS have taken less than
 * PLACEMENT_PROBE_BUDGET_S (*cut 1 when the budget stopped the rounds).
 * 0 with *e filled, or -1 with the reason printed (a part or a step
 * failed). */
static int probe_fit(ApiContext *ctx, DvDevice *cd, const Config *cfg, const TransformerWeights *w,
                     const MoEConfig *mc, const DeviceSetupOptions *o, int rows, int data_no_room,
                     PlacementEntry *e, int *cut) {
    const DvBackendOps *cpu = dv_backend_cpu(), *ops = ctx->part_ops[0];
    char err[256] = "";
    /* The part also takes data's prompt probe: pr_rows rows of one sequence
     * (no more than a step's rows, the context, or the part's 64 positions). */
    int pr_rows = o->rows < 64 ? o->rows : 64;
    if (pr_rows > cfg->seq_len) pr_rows = cfg->seq_len;
    DvPartSpec spec = { 0, cfg->n_layers, 1, 64, rows > pr_rows ? rows : pr_rows, mc, NULL,
                        DV_ATTN_HEAD, NULL, 0, 0 };
    DvPart *cp = cpu->part_create(cd, cfg, w, &spec, err, sizeof(err));
    PlacementFit f[PLACEMENT_PROBE_MAX];
    double g[PLACEMENT_PROBE_MAX][2], c[PLACEMENT_PROBE_MAX][2];
    int n = 0, failed = !cp;
    double extra_from = 0;
    memset(e, 0, sizeof(*e));
    *cut = 0;
    while (!failed && n < PLACEMENT_PROBE_MAX) {
        PlacementFit r = { o->slots, o->gpu_layers == GPU_LAYERS_UNSET, { 0, 0 }, { 0, 0 }, 1.0, 1.0,
                           data_no_room };
        if (probe_round(ops, ctx->parts[0], ctx->parts_slots, cp, cfg, rows, n > 0, &r, g[n], c[n]) != 0) {
            failed = 1;
            break;
        }
        f[n] = r;
        printf("[placement] auto: round %d: decode step at 1 and %d rows: GPU %.1f / %.1f ms, CPU %.1f / "
               "%.1f ms; both at once: GPU x%.2f, CPU x%.2f\n", n + 1, rows, g[n][0] * 1e3, g[n][1] * 1e3,
               c[n][0] * 1e3, c[n][1] * 1e3, r.drag_gpu, r.drag_cpu);
        n++;
        if (n < PLACEMENT_PROBE_ROUNDS) continue;
        if (n == PLACEMENT_PROBE_ROUNDS) extra_from = secs_now();
        (void)placement_pick_stable(f, n, PLACEMENT_DATA_MARGIN, &e->choice);
        int next = placement_probe_next(n, &e->choice, secs_now() - extra_from, probe_budget());
        if (next == PLACEMENT_PROBE_DONE) break;
        if (next == PLACEMENT_PROBE_CUT) {
            *cut = 1;
            printf("[placement] auto: the extra probe rounds passed their %.0f s budget after %d "
                   "rounds: a tentative decision, not cached\n", probe_budget(), n);
            break;
        }
    }
    /* Data on decode steps must also win on prompt rows; probed only when
     * the decode rounds chose data (DAVROS_TEST_PLACEMENT_PROMPTS: always,
     * for the e2e tests on a device where they never do; a choice that is
     * not data stays). */
    const char *always = getenv("DAVROS_TEST_PLACEMENT_PROMPTS");
    if (!failed) entry_best(e, (const double (*)[2])g, (const double (*)[2])c, f, n);
    if (!failed && (e->choice.pick == PLACEMENT_DATA || (always && *always)))
        probe_prompts(ops, ctx->parts[0], cp, cfg, pr_rows, &e->choice);
    if (cp) cpu->part_free(cp);
    if (failed) {
        fprintf(stderr, "Warning: [placement] auto: could not probe the CPU beside the GPU (%s); the GPU "
                "alone\n", err[0] ? err : "a probe step failed");
        return -1;
    }
    e->probe_rows = rows;
    return 0;
}

/* One comparison of the decision, for the log: "<a> <gain>% over <b>
 * (needs > <need>%)". */
static void log_cmp(const char *what, const PlacementCmp *c) {
    static const char *const name[3] = { "the GPU alone", "the CPU alone", "data" };
    if (c->a < 0) return;
    printf("[placement] auto: %s: %s %+.1f%% over %s (rounds deviate %.1f%%), needs > %.1f%%: %s\n", what,
           name[c->a], c->gain * 100, name[c->b], c->spread * 100, c->need * 100,
           c->won ? "taken" : "not taken");
    if (placement_tie(c))
        printf("[placement] auto: %s gains %.1f%% +- %.1f%%, within noise of the %.0f%% bar: %s\n",
               name[c->a], c->gain * 100, placement_tie_band(c) * 100, c->need * 100, name[c->b]);
}

/* Whether data mode's CPU copy fits the RAM free now: the KV of --parallel
 * requests of min(256, context) positions each (the least add_cpu_route
 * cuts to), the logits of a step and FIT_SCRATCH_BYTES, within 90% of free
 * RAM (free_ram, cgroup limits included). gpu_host: what the GPU's part
 * holds in host RAM (an integrated or software device). The kernel's free
 * count has it already, as the part exists; a pinned free RAM
 * (DAVROS_TEST_FREE_RAM) does not, so it comes off that one. The weights
 * are the mapped file, which the CPU already reads. *need and *room get
 * the bytes. 1 when free RAM is unknown. */
static int data_room(const Config *cfg, const MoEConfig *mc, const DeviceSetupOptions *o, double gpu_host,
                     double *need, double *room) {
    long long ram = free_ram();
    int pos = cfg->seq_len < 256 ? cfg->seq_len : 256;
    *need = (double)o->slots * pos * (double)kv_strategy_bytes_per_token(cfg, mc) +
            (double)o->rows * cfg->vocab_size * 4.0 + (double)FIT_SCRATCH_BYTES;
    const char *pinned = getenv("DAVROS_TEST_FREE_RAM");
    *room = ram > 0 ? (double)ram * 0.9 - (pinned && *pinned ? gpu_host : 0) : 0;
    return ram <= 0 || *need <= *room;
}

/* auto, a model whose weights fit the GPU, its part made (the only part):
 * which devices serve it. The decision comes from the placement cache
 * (engine/placement_cache.h) when it holds one for this model, host and
 * shape and --placement-reprobe is not given; else from probe_fit, and is
 * stored unless data was left out for RAM. Leaves the numbers in ctx's
 * probe fields in data mode's part order (CPU first) and the decision in
 * ctx->auto_*. Logs both. A probe
 * that fails: PLACEMENT_GPU, with a warning.
 * Data mode needs the CPU's copy's KV for --parallel requests in the RAM
 * left once the GPU's part exists (an integrated GPU's part took its share
 * of that RAM already): when not even 256 positions a request fit
 * (data_room), data is not a choice, and a cached data decision falls back
 * to the better device alone for this start. So does any data decision
 * when !data_fits: the GPU's part pages its KV, and the fixed table data's
 * routes need (build_parts) does not hold the context the start asks. */
static int plan_fit(ApiContext *ctx, DvDevice *cd, const Config *cfg, const TransformerWeights *w,
                    const MoEConfig *mc, const DeviceSetupOptions *o, int data_fits) {
    const DvBackendOps *ops = ctx->part_ops[0];
    int rows = o->rows < 16 ? o->rows : 16;
    if (rows > o->slots) rows = o->slots;
    if (rows < 1) rows = 1;
    double need = 0, room = 0;
    double gpu_host = dv_device_host_memory(ops, ctx->part_dev[0]) ? (double)ops->part_memory(ctx->parts[0]) : 0;
    int data_no_room = o->slots > 1 && !data_room(cfg, mc, o, gpu_host, &need, &room);
    if (data_no_room)
        printf("[placement] auto: not data: the CPU's copy needs %.2f GB for %d requests of 256 "
               "positions, %.2f GB of RAM is free\n", need / 1e9, o->slots, room / 1e9);
    char dir[1024];
    int have_dir = o->model_id != 0 && placement_cache_dir(dir, sizeof(dir)) == 0;
    uint64_t key = have_dir ? fit_key(ops, ctx->part_dev[0], o, o->gpu_layers, 0, NULL) : 0;
    PlacementEntry e;
    double t0 = secs_now();
    int cached = have_dir && !o->reprobe && placement_cache_load(dir, key, o->slots, &e), cut = 0;
    if (!cached && probe_fit(ctx, cd, cfg, w, mc, o, rows, data_no_room, &e, &cut) != 0)
        return PLACEMENT_GPU;
    double probe_ms = cached ? 0 : (secs_now() - t0) * 1e3;
    /* A probe that left data out for want of RAM never compared it, so its
     * choice must not stand for a start with the RAM back. */
    if (!cached && have_dir && data_no_room)
        printf("[placement] auto: not cached: data was left out for RAM, so the next start probes again\n");
    else if (!cached && have_dir && !cut && placement_cache_save(dir, key, &e) != 0)
        fprintf(stderr, "Warning: [placement] auto: could not write the decision to %s\n", dir);
    PlacementChoice *ch = &e.choice;
    const char *no_data = cached && data_no_room ? "the cached choice is data, which does not fit "
                                                   "the RAM left now"
                        : !data_fits ? "the choice is data, whose GPU part keeps each request's "
                                       "whole context, which the device does not hold" : NULL;
    if (no_data && ch->pick == PLACEMENT_DATA) {
        (void)placement_drop_data(ch);
        printf("[placement] auto: %s: the faster device alone for this start\n", no_data);
    }
    ctx->probe_rows = e.probe_rows;
    ctx->probe_t1[0] = e.t1[0]; ctx->probe_tn[0] = e.tn[0];
    ctx->probe_t1[1] = e.t1[1]; ctx->probe_tn[1] = e.tn[1];
    ctx->probe_drag[0] = e.drag[0]; ctx->probe_drag[1] = e.drag[1];
    ctx->auto_decided = 1;
    ctx->auto_cached = cached;
    ctx->auto_reprobe = o->reprobe;
    ctx->auto_probe_ms = probe_ms;
    ctx->auto_choice = *ch;
    static const char *const what[3] = { "the GPU alone", "the CPU alone",
                                         "data (each device serves its own requests)" };
    if (cached)
        printf("[placement] auto: decision from the cache (%s/%016llx; --placement-reprobe measures "
               "again)\n", dir, (unsigned long long)key);
    else
        printf("[placement] auto: %d probe rounds in %.1f s\n", ch->rounds, probe_ms / 1e3);
    printf("[placement] auto: at %d request%s the GPU alone gives %.0f tok/s, the CPU alone %.0f", o->slots,
           o->slots == 1 ? "" : "s", ch->tps[PLACEMENT_GPU], ch->tps[PLACEMENT_CPU]);
    if (o->slots > 1)
        printf(", %d on the CPU and %d on the GPU %.0f", ch->cpu_rows, o->slots - ch->cpu_rows,
               ch->tps[PLACEMENT_DATA]);
    printf(" (best of %d rounds)\n", ch->rounds);
    log_cmp("one device", &ch->cpu);
    log_cmp("both devices", &ch->data);
    log_cmp("both devices on prompt rows", &ch->prompt);
    int cpu_ok = o->gpu_layers == GPU_LAYERS_UNSET;
    printf("[placement] auto: choice: %s%s\n", what[ch->pick], cpu_ok ? "" : " (--gpu-layers given: not the "
           "CPU alone)");
    return ch->pick;
}

/* auto chose data: the CPU's whole-model part, with --parallel slots of
 * KV in the host's budget, goes in front of the GPU's (data mode's part
 * order); the context per request shrinks to what its KV allows. Owns cd
 * from here on. Returns 0, or -1 when it cannot be made (the GPU alone
 * stays, with a warning). */
static int add_cpu_route(ApiContext *ctx, DvDevice *cd, Config *cfg, const TransformerWeights *w,
                         const MoEConfig *mc, int max_seq, const DeviceSetupOptions *o) {
    const DvBackendOps *cpu = dv_backend_cpu();
    double budget = 0;
    int ctx_len = cfg->seq_len;
    int fit = fit_cpu_context(cfg, mc, cfg->n_layers, o->slots, ctx_len, max_seq, &budget);
    if (fit == 0) {
        fprintf(stderr, "Warning: [placement] auto: the CPU's copy's KV for %d requests does not fit its "
                "budget, %.2f GB (--kv-ram-fraction); the GPU alone\n", o->slots, budget / 1e9);
        cpu->close(cd);
        return -1;
    }
    if (o->ctx_given && fit < ctx_len) {
        fprintf(stderr, "Warning: [placement] auto: the CPU's copy's KV holds %d positions a "
                "request, under --ctx-size %d; the GPU alone\n", fit, ctx_len);
        cpu->close(cd);
        return -1;
    }
    DvPartSpec cs = { 0, cfg->n_layers, o->slots, fit, o->rows, mc, NULL, DV_ATTN_HEAD, NULL,
                      0, 0 };
    if (add_part(ctx, cpu, cd, cfg, w, &cs, o->device) != 0) return -1;
    if (fit < ctx_len) {
        cfg->seq_len = fit;
        if (ctx->server_config.max_tokens_limit > fit) ctx->server_config.max_tokens_limit = fit;
        printf("[CPU] context per request %d tokens (KV budget %.2f GB for %d request%s)\n", fit,
               budget / 1e9, o->slots, o->slots == 1 ? "" : "s");
        (void)device_ctx_cut(o, "CPU's KV budget", fit, ctx_len);   /* a warning: no --ctx-size */
    }
    /* [GPU, CPU] -> [CPU, GPU]. */
    const DvBackendOps *ops = ctx->part_ops[0];
    DvDevice *d = ctx->part_dev[0];
    DvPart *p = ctx->parts[0];
    ctx->part_ops[0] = ctx->part_ops[1]; ctx->part_dev[0] = ctx->part_dev[1]; ctx->parts[0] = ctx->parts[1];
    ctx->part_ops[1] = ops; ctx->part_dev[1] = d; ctx->parts[1] = p;
    return 0;
}

/* The GPU's part, the only part and made from gs, with ctx_len positions a request and
 * `blocks` KV blocks (0: the fixed table), swa of them for its sliding-window layers (row
 * 5-274; 0: one kind): made again unless it is so already. Auto's part
 * pages its KV where the GPU alone serves and keeps the fixed table for data, whose routes
 * hold each slot's whole context (device_paged). The caller sets the context per request.
 * Returns 0, or -1 with the device closed and the reason printed. */
static int gpu_part_as(ApiContext *ctx, const Config *cfg, const TransformerWeights *w,
                       DvPartSpec *gs, int ctx_len, int blocks, int swa, const char *device) {
    const DvBackendOps *ops = ctx->part_ops[0];
    DvDevice *gd = ctx->part_dev[0];
    if (gs->max_seq == ctx_len && gs->kv_blocks == blocks && gs->kv_blocks_swa == swa) return 0;
    ops->part_free(ctx->parts[0]);
    ctx->n_parts = 0;
    ctx->draft_part = 0;
    gs->max_seq = ctx_len;
    gs->kv_blocks = blocks;
    gs->kv_blocks_swa = swa;
    return add_draft_part(ctx, ops, gd, cfg, w, gs, device);
}

/* auto chose data, and the GPU's part, made from gs, is the only part: the CPU's route goes
 * in front of it (add_cpu_route, which owns cd). fixed > 0: the GPU alone would page, and
 * the part gets the fixed table at `fixed` positions a request first (gpu_part_as). Returns
 * 1 when data stands, 0 when the CPU's route could not be made (the GPU alone serves, the
 * context per request as it was), or -1 with everything closed. */
static int serve_data(ApiContext *ctx, DvDevice *cd, Config *cfg, const TransformerWeights *w,
                      const MoEConfig *mc, int max_seq, const DeviceSetupOptions *o,
                      DvPartSpec *gs, int fixed) {
    const int seq = cfg->seq_len, limit = ctx->server_config.max_tokens_limit;
    if (fixed > 0) {
        printf("[GPU] data: the fixed table, %d positions a request%s\n", fixed,
               gs->kv_blocks > 0 ? " (the part is made again: the probe ran on its blocks)" : "");
        if (gpu_part_as(ctx, cfg, w, gs, fixed, 0, 0, o->device) != 0) {
            dv_backend_cpu()->close(cd);
            return -1;
        }
        if (fixed < seq) cfg->seq_len = fixed;
        if (limit > fixed) ctx->server_config.max_tokens_limit = fixed;
    }
    if (add_cpu_route(ctx, cd, cfg, w, mc, max_seq, o) != 0) {
        cfg->seq_len = seq;
        ctx->server_config.max_tokens_limit = limit;
        return 0;
    }
    ctx->placement = "data";
    /* A warning: plan_fit dropped data where the table would cut a --ctx-size. */
    if (fixed > 0) (void)device_ctx_cut(o, "GPU's fixed table", fixed, seq);
    return 1;
}

/* auto, a split: from how many active requests does the two-group
 * pipeline beat running the parts one after the other? Probes both parts
 * at 1, 2, 4, ... rows (up to `rows`) and sets ctx->pipe_min_jobs
 * (placement_pipe_min, 3% margin, each group's stages slowed by plan_split's
 * drags; a drag that failed: never); never: single. -1 when a probe step
 * failed (and single), else 0. */
static int plan_pipeline(ApiContext *ctx, const Config *cfg, int rows,
                         const PlacementStageScale *scale) {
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
    int min = failed ? 0 : placement_pipe_min(r, c, g, n, scale, PLACEMENT_PIPE_MARGIN);
    printf("[placement] auto: split step ms (CPU part / GPU part) at rows %s; ", line);
    if (min > 0) printf("the pipeline from %d request%s: layers\n", min, min == 1 ? "" : "s");
    else printf("the pipeline never pays: single (one part after the other)\n");
    ctx->pipe_min_jobs = min;
    if (!min) ctx->placement = "single";
    return failed ? -1 : 0;
}

/* auto's pipeline decision for its split: from the placement cache when
 * plan_split's lookup found one (pp->pipe_cached >= 0), else measured
 * (plan_pipeline) and saved with the layer count. A pick costed as two
 * groups that the decision serves one part after the other at `slots`
 * requests is weighed against the CPU alone again (placement_split_serves);
 * returns 1 when the CPU alone wins (saved as 0 layers), else 0. */
static int split_pipeline(ApiContext *ctx, const Config *cfg, const PartPlan *pp, int rows,
                          int slots) {
    char dir[1024];
    if (pp->pipe_cached >= 0) {
        ctx->pipe_min_jobs = pp->pipe_cached;
        if (!pp->pipe_cached) ctx->placement = "single";
        printf("[placement] auto: the pipeline from the cache: %s\n", pp->pipe_cached
               ? "layers" : "single (one part after the other)");
        return 0;
    }
    int failed = plan_pipeline(ctx, cfg, rows, &pp->pick.scale) != 0;
    int lost = !placement_split_serves(&pp->pick, ctx->pipe_min_jobs, slots,
                                       PLACEMENT_SPLIT_MARGIN);
    if (lost)
        printf("[placement] auto: the CPU alone beats the split as it runs at %d requests, one "
               "part after the other (%.1f ms a step against the CPU's %.1f, a %.0f%% margin): "
               "the model runs on the CPU\n", slots, pp->pick.serial * 1e3, pp->pick.cpu_all * 1e3,
               PLACEMENT_SPLIT_MARGIN * 100);
    PlacementSplit e = { lost ? 0 : pp->gl, lost ? 0 : ctx->pipe_min_jobs };
    if (pp->split_key && !failed && placement_cache_dir(dir, sizeof(dir)) == 0 &&
        placement_split_save(dir, pp->split_key, &e) != 0)
        fprintf(stderr, "Warning: [placement] auto: could not write the split to %s\n", dir);
    return lost;
}

/* What probe_split measures: the cost lines (pr[0 .. np - 1], in
 * increasing rows) and the drag, each stage's step with the other's
 * beside it over its step alone, at the pipeline groups' rows (1: fewer
 * than 2 rows, so no groups; 0: the probe failed). */
typedef struct {
    PlacementProbe pr[2];
    PlacementStageScale scale;
} SplitProbe;

/* auto's split probe: two splits of the model, a and b layers on the GPU
 * (a probe part of one slot and `rows` rows a step on each device: the
 * GPU's ends at the last layer, so it runs the classifier the real
 * split's GPU part runs, and the CPU's holds the layers before it, so its
 * line is measured at the CPU layer counts a split has, not extrapolated
 * to them); each pair timed at target rows and, from 2, at the pipeline
 * groups' half (target <= rows), and fitted to a cost line per device
 * (placement_cost_fit), in increasing rows. The b pair also runs at the
 * half both at once (probe_concurrent, as data mode's drag), which the
 * two groups' stages do. Returns the probes made, 0 when a part or a step
 * failed (the reason in err). */
static int probe_split(const PartPlan *pp, const DvBackendOps *cpu, const Config *cfg,
                       const TransformerWeights *w, int rows, int target, int a, int b,
                       SplitProbe *out, char *err, size_t err_cap) {
    const DvBackendOps *ops = pp->ops;
    /* The split runs serially at target rows or as two groups of half
     * (placement_pick_layers_at), so both decide it. */
    int n = cfg->n_layers, len[2] = { a, b }, np = 0, sizes[2];
    double tg[2][2] = { { 0 } }, tc[2][2] = { { 0 } }, both[2] = { 1, 1 }, chain[2] = { 0, 0 };
    if (target >= 2) sizes[np++] = (target + 1) / 2;
    sizes[np++] = target;
    for (int i = 0; i < 2; i++) {
        DvPartSpec gs = { n - len[i], n, 1, 64, rows, pp->mc, NULL, pp->attention, NULL, 0, 0 };
        DvPartSpec cs = { 0, n - len[i], 1, 64, rows, pp->mc, NULL, DV_ATTN_HEAD, NULL, 0, 0 };
        DvPart *gp = ops->part_create(pp->gd, cfg, w, &gs, err, err_cap);
        DvPart *cp = cpu->part_create(pp->cd, cfg, w, &cs, err, err_cap);
        /* Largest first: an idle GPU clocks up on it (probe_parts). */
        for (int k = np - 1; k >= 0; k--) {
            if (gp) tg[i][k] = probe_best(ops, gp, 1, sizes[k], cfg, 0);
            if (cp) tc[i][k] = probe_best(cpu, cp, 1, sizes[k], cfg, 1);
        }
        if (i == 1 && np == 2 && gp && cp) {
            const DvBackendOps *po[2] = { cpu, ops };
            DvPart *pa[2] = { cp, gp };
            const int ns[2] = { 1, 1 }, first[2] = { 1, 0 };
            probe_concurrent(po, pa, ns, first, cfg, sizes[0], 0, both);
        }
        if (i == 1 && gp && cp) probe_chain(ops, gp, cpu, cp, cfg, target, chain);
        if (gp) ops->part_free(gp);
        if (cp) cpu->part_free(cp);
    }
    for (int k = 0; k < np; k++) {
        if (!tg[0][k] || !tg[1][k] || !tc[0][k] || !tc[1][k]) return 0;
        out->pr[k].rows = sizes[k];
        out->pr[k].cpu = placement_cost_fit(n - a, tc[0][k], n - b, tc[1][k]);
        out->pr[k].gpu = placement_cost_fit(a, tg[0][k], b, tg[1][k]);
    }
    /* The drags at the half; -1 when a stage made no step beside the other
     * (the pipeline is then not costed, never taken on a guess). */
    out->scale.drag_cpu = np < 2 ? 1 : both[0] > 0 ? both[0] / tc[1][0] : -1;
    out->scale.drag_gpu = np < 2 ? 1 : both[1] > 0 ? both[1] / tg[1][0] : -1;
    /* The parts in turn: 1 when not measured (the lone lines stand). */
    out->scale.chain_cpu = chain[0] > 0 ? chain[0] / tc[1][np - 1] : 1;
    out->scale.chain_gpu = chain[1] > 0 ? chain[1] / tg[1][np - 1] : 1;
    return np;
}

/* The whole model's decode step on the CPU at `rows` rows (a probe part of
 * one slot and 64 positions, as plan_fit's): seconds, or 0 when the part
 * or a step failed. */
static double probe_cpu_all(const PartPlan *pp, const DvBackendOps *cpu, const Config *cfg,
                            const TransformerWeights *w, int rows) {
    char err[256] = "";
    DvPartSpec cs = { 0, cfg->n_layers, 1, 64, rows, pp->mc, NULL, DV_ATTN_HEAD, NULL, 0, 0 };
    DvPart *cp = cpu->part_create(pp->cd, cfg, w, &cs, err, sizeof(err));
    if (!cp) return 0;
    double t = probe_best(cpu, cp, 1, rows, cfg, 1);
    cpu->part_free(cp);
    return t;
}

/* auto, a model that does not fit the GPU whole: the GPU layer count, or
 * 0 for the CPU alone. Probes the split at the rows one step holds with
 * every request running (--parallel, capped at the step's row budget) and
 * at half of them (probe_split), and the CPU alone at those rows
 * (probe_cpu_all), then picks within g_max for that many requests
 * (placement_pick_layers_at: each split costed as it runs). A split probe
 * that fails: g_max; a CPU probe that fails: the best split.
 * shortcut: one pick at the full load; a split re-picked as the load
 * changes needs its KV moved between devices (ROADMAP 5.4). */
static int plan_split(PartPlan *pp, const DvBackendOps *cpu, const Config *cfg,
                      const TransformerWeights *w, int rows, int slots) {
    int g_max = pp->gl;
    /* a = 1: the first pair is the 1-layer split itself, so the CPU line
     * runs through its measured n - 1 layers (review w8-place-6 F6: a line
     * from g_max / 4 and g_max / 2 CPU layers, read at n - 1, came out
     * 1.4-1.7x fast on a loaded arnold), and every split up to b layers
     * interpolates. */
    int n = cfg->n_layers, a = 1, b = g_max / 2 > a ? g_max / 2 : a + 1;
    /* b may pass g_max: a probe part holds one slot of 64 positions, and
     * one GPU layer must still be weighed against the CPU alone. */
    if (b >= n) return g_max;
    char err[256] = "";
    SplitProbe sp;
    memset(&sp, 0, sizeof(sp));
    int target = slots < rows ? slots : rows;
    double t0 = secs_now();
    int np = probe_split(pp, cpu, cfg, w, rows, target, a, b, &sp, err, sizeof(err));
    if (np == 0) {
        fprintf(stderr, "Warning: [placement] auto: could not probe the layer split (%s); %d layers on "
                "the GPU\n", err[0] ? err : "a probe step failed", g_max);
        pp->split_key = 0;   /* nothing measured: nothing to cache */
        return g_max;
    }
    PlacementLayers pl = { n, g_max, probe_cpu_all(pp, cpu, cfg, w, target), sp.scale, { 0, 0 },
                           { 0, 0 }, 0, 0, 0, 0 };
    double probe_ms = (secs_now() - t0) * 1e3;
    int g = placement_pick_layers_at(&pl, sp.pr, np, target, PLACEMENT_SPLIT_MARGIN);
    /* Unweighed against the CPU alone, the split is no measured win. */
    if (pl.cpu_all <= 0) {
        fprintf(stderr, "Warning: [placement] auto: could not probe the CPU alone; the split, not "
                "cached\n");
        pp->split_key = 0;
    }
    /* A drag that could not be measured leaves the pipeline out of this
     * pick, so it is not kept for the next start either. */
    if (sp.scale.drag_cpu < 0 || sp.scale.drag_gpu < 0) {
        printf("[placement] auto: the split's stages could not be timed beside each other: the "
               "parts are costed one after the other, and the split is not cached\n");
        pp->split_key = 0;
    }
    pp->pick = pl;
    printf("[placement] auto: %2d row%s a step: CPU %.2f ms a layer + %.2f ms, GPU %.2f ms a layer + "
           "%.2f ms (%.1f ms a step one part after the other)\n", target, target == 1 ? "" : "s",
           pl.cpu.per_layer * 1e3, pl.cpu.fixed * 1e3, pl.gpu.per_layer * 1e3, pl.gpu.fixed * 1e3,
           pl.serial * 1e3);
    printf("[placement] auto: the stages beside each other at %d rows: CPU x%.2f, GPU x%.2f; in "
           "turn at %d: CPU x%.2f, GPU x%.2f\n", sp.pr[0].rows, sp.scale.drag_cpu,
           sp.scale.drag_gpu, target, sp.scale.chain_cpu, sp.scale.chain_gpu);
    printf("[placement] auto: the GPU holds at most %d of %d layers with the KV of %d request%s; "
           "the best split for %d at once, %d layers on the GPU: %.1f ms a step (%s); the CPU "
           "alone: %.1f ms (the probes took %.0f ms)\n", g_max, n, slots, slots == 1 ? "" : "s",
           target, pl.split, pl.split_step * 1e3,
           pl.piped ? "two groups" : "one part after the other", pl.cpu_all * 1e3, probe_ms);
    pp->pred_mode = g == 0 ? "the CPU alone" : pl.piped ? "a two-group split" : "a serial split";
    pp->pred_step = g == 0 ? pl.cpu_all : pl.split_step;
    if (g == 0 && pl.split_step * (1.0 + PLACEMENT_SPLIT_MARGIN) < pl.cpu_all)
        printf("[placement] auto: a cost line came out flat (probe noise): the measured CPU "
               "alone; the model runs on the CPU\n");
    else if (g == 0)
        printf("[placement] auto: the CPU alone beats the split by more than %.0f%%: the model "
               "runs on the CPU\n", PLACEMENT_SPLIT_MARGIN * 100);
    else
        printf("[placement] auto: for %d at once: %d layers on the GPU\n", target, g);
    return g;
}

/* The most layers (counting from the last) whose weights and the KV of
 * `slots` x ps->max_seq positions fit the GPU, with the classifier on it
 * (device_part_bytes; ps's layers are ignored). A paged part counts the same
 * reservation, so paging never costs the layers or the requests a contiguous part
 * would have held (build_parts spends what is left over). */
static int gpu_layers_fit(const DvBackendOps *ops, DvDevice *gd, const Config *cfg,
                          const TransformerWeights *w, const MoEConfig *mc, GpuPartSize ps,
                          int slots) {
    size_t room = device_part_room(ops, gd, device_room(ops, gd));
    int n = cfg->n_layers;
    for (int g = n; g > 0; g--) {
        ps.l0 = n - g;
        ps.l1 = n;
        size_t weights = device_part_bytes(ops, gd, cfg, w, mc, &ps);
        size_t kv = (size_t)slots * (size_t)ps.max_seq *
                    ops->kv_bytes_per_pos(gd, cfg, mc, n - g, n);
        if (weights + kv <= room) return g;
    }
    return 0;
}

/* The mode and GPU layer count for --placement p (NULL = auto) and
 * --gpu-layers gl: "data", "single" (gl == n, or a split run one part
 * after the other), "layers" (the split as a pipeline). auto keeps the
 * whole model on the GPU when its weights and the KV of 256 positions
 * (the least fit_context cuts to) for every request fit, as the all-GPU
 * server did, and decides between the GPU, the CPU and both once the
 * GPU's part exists (plan_fit); else it splits, as many layers on the GPU
 * as fit with a 1024-position context (or the host context, if shorter)
 * for every request (plan_split picks among them). */
static const char *choose_mode(const DeviceSetupOptions *o, const Config *cfg, int max_seq, PartPlan *pp) {
    const char *p = o->placement;
    int n = cfg->n_layers;
    pp->auto_fit = 0;
    if (p && strcmp(p, "data") == 0) return "data";
    if (p && strcmp(p, "single") == 0) return "single";
    if (p && strcmp(p, "layers") == 0) return pp->gl < n ? "layers" : "single";
    if (pp->gl < n) return "layers";            /* auto with an explicit --gpu-layers split */
    GpuPartSize ps = { 0, n, max_seq < 256 ? max_seq : 256, o->rows, file_bytes(o->model_path),
                       device_attention(o), o->slots, NULL };
    /* An explicit --gpu-layers all (or n or more) keeps the whole model
     * on the GPU (plan_fit may still add the CPU's own copy); only an
     * unset one lets auto split it. */
    if (o->gpu_layers != GPU_LAYERS_UNSET ||
        gpu_layers_fit(pp->ops, pp->gd, cfg, pp->w, pp->mc, ps, o->slots) >= n) {
        pp->auto_fit = 1;
        return "single";
    }
    /* A split runs its first layers on the CPU's parts, which refuse some
     * models the CPU alone serves (routed experts, MLA, recurrent layers):
     * those run on the CPU (gl 0), the one placement left that can run them. */
    const char *why = dv_backend_cpu()->supported(NULL, cfg, pp->w, pp->mc);
    if (why) {
        printf("[placement] auto: the model and %d x 256 positions of KV do not fit %s (%.1f GB "
               "free), and the CPU's parts cannot run a split (%s): the model runs on the CPU\n",
               o->slots, pp->ops->device_name(pp->gd), (double)device_room(pp->ops, pp->gd) / 1e9,
               why);
        pp->gl = 0;
        return "single";
    }
    ps.max_seq = max_seq < 1024 ? max_seq : 1024;
    pp->gl = gpu_layers_fit(pp->ops, pp->gd, cfg, pp->w, pp->mc, ps, o->slots);
    printf("[placement] auto: the model and %d x 256 positions of KV do not fit %s (%.1f GB free): split "
           "by layers\n", o->slots, pp->ops->device_name(pp->gd),
           (double)device_room(pp->ops, pp->gd) / 1e9);
    if (pp->gl == 0)
        printf("[placement] auto: no layer fits %s; the model runs on the CPU\n",
               pp->ops->device_name(pp->gd));
    return "layers";
}

/* The KV plan of a paged GPU part of ps's layers for o->slots requests of up to ps->max_seq
 * positions, given ctx_m, the context a contiguous part would have (device_part_ctx; 0: it
 * would not fit). Returns the context per request to serve (0: none fits) and sets *least to
 * the positions the part must hold at least.
 *
 * A paged part reserves what the contiguous part would: o->slots x ctx_m positions on the same
 * layers, so it admits every request the contiguous one did. With that reservation it serves
 * the whole asked context when the part sized for it still fits beside the reservation (the
 * blocks the room leaves then let requests grow past ctx_m), else ctx_m. Only where the
 * contiguous part does not fit at all, or would cut a --ctx-size the user gave, does the part
 * reserve less: kv_floor's one context and DEVICE_CTX_STEP positions a request, the new
 * capability paging adds (a start the contiguous part refuses).
 *
 * shortcut: VRAM left over after the reservation goes to blocks, never to more GPU layers
 * (gpu_layers_fit counts the contiguous reservation); choosing between the two needs the
 * placement's cost model to weigh a layer against admitted requests. */
static int gpu_kv_plan(const DvBackendOps *ops, DvDevice *gd, const Config *cfg,
                       const TransformerWeights *w, const MoEConfig *mc, const GpuPartSize *ps,
                       size_t room, const DeviceSetupOptions *o, int ctx_m, long long *least) {
    const size_t per_pos = ops->kv_bytes_per_pos(gd, cfg, mc, ps->l0, ps->l1);
    const int want = ps->max_seq;
    if (ctx_m > 0 && !(o->ctx_given && ctx_m < want)) {
        *least = (long long)(o->slots > 0 ? o->slots : 1) * ctx_m;
        GpuPartSize at = *ps;
        const double fixed = (double)device_part_bytes(ops, gd, cfg, w, mc, &at);
        const double need = (double)*least > (double)want ? (double)*least : (double)want;
        return fixed + need * (double)per_pos <= (double)room ? want : ctx_m;
    }
    const int ctx = device_part_ctx(ops, gd, cfg, w, mc, ps, room, o->slots, 1);
    *least = ctx > 0 ? kv_floor(1, o->slots, ctx) : 0;
    return ctx;
}

/* Row 5-274, device_swa_ctx's test at c positions a request: whether ps's part and its two
 * kinds' floor fit room, and then each kind's blocks. A request of c positions holds c
 * positions of the part's other layers, and of its sliding layers at most
 * batch_core_swa_keep blocks after a step and one more during it, beside a step's rows for
 * the prompt chunk in flight. */
static int swa_fits(const DvBackendOps *ops, DvDevice *gd, const Config *cfg,
                    const TransformerWeights *w, const MoEConfig *mc, const GpuPartSize *ps,
                    size_t room, int slots, int c, int *full, int *swa) {
    const size_t per_pos = ops->kv_bytes_per_pos(gd, cfg, mc, ps->l0, ps->l1);
    const size_t per_swa = ops->kv_bytes_per_pos_swa(gd, cfg, mc, ps->l0, ps->l1);
    const double bf = (double)(per_pos - per_swa) * DV_KV_BLOCK;
    const double bs = (double)per_swa * DV_KV_BLOCK;
    const long long s = slots > 0 ? slots : 1, cb = (c + DV_KV_BLOCK - 1) / DV_KV_BLOCK;
    const long long chunk = (ps->rows + DV_KV_BLOCK - 1) / DV_KV_BLOCK;
    const long long keep = batch_core_swa_keep(cfg->swa_window, c);
    const long long one = keep < cb ? keep + 1 : cb;   /* batch_core's pool_swa_create's least */
    const long long step = (DEVICE_CTX_STEP + DV_KV_BLOCK - 1) / DV_KV_BLOCK;
    const long long all_f = s * cb, all_s = s * one + chunk;
    const long long lf = cb + (s - 1) * (step < cb ? step : cb);
    const long long ls = one + (s - 1) * (step < one ? step : one) + chunk;
    /* The part at c positions with sliding blocks (its count of the second kind's pieces). */
    GpuPartSize at = *ps;
    at.max_seq = c;
    double fixed = (double)device_part_bytes(ops, gd, cfg, w, mc, &at);
    if (dv_op_has(ops, part_fixed_bytes)) {
        DvPartSpec one_kind = { at.l0, at.l1, (int)s, c, at.rows, mc, NULL,
                                dv_spec_attention(ops, at.attention), at.draft, 1, 0 };
        DvPartSpec two_kinds = one_kind;
        two_kinds.kv_blocks_swa = 1;
        fixed += (double)ops->part_fixed_bytes(gd, cfg, w, &two_kinds) -
                 (double)ops->part_fixed_bytes(gd, cfg, w, &one_kind);
    }
    if (fixed + (double)lf * bf + (double)ls * bs > (double)room) return 0;
    const double t = ((double)room - fixed) / ((double)all_f * bf + (double)all_s * bs);
    long long f = t >= 1.0 ? all_f : (long long)((double)all_f * t);
    long long g = t >= 1.0 ? all_s : (long long)((double)all_s * t);
    if (f < lf) f = lf;
    if (g < ls) g = ls;
    *full = f > INT_MAX ? INT_MAX : (int)f;
    *swa = g > INT_MAX ? INT_MAX : (int)g;
    return 1;
}

int device_swa_ctx(const DvBackendOps *ops, DvDevice *gd, const Config *cfg,
                   const TransformerWeights *w, const MoEConfig *mc, const GpuPartSize *ps,
                   size_t room, int slots, int ctx_given, int *full, int *swa) {
    const int want = ps->max_seq;
    if (swa_fits(ops, gd, cfg, w, mc, ps, room, slots, want, full, swa)) return want;
    if (ctx_given || want <= DEVICE_CTX_STEP ||
        !swa_fits(ops, gd, cfg, w, mc, ps, room, slots, DEVICE_CTX_STEP, full, swa))
        return 0;
    /* device_part_ctx's bisection over the multiples of DEVICE_CTX_STEP below want. */
    int lo = 1, hi = (want - 1) / DEVICE_CTX_STEP;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (swa_fits(ops, gd, cfg, w, mc, ps, room, slots, mid * DEVICE_CTX_STEP, full, swa))
            lo = mid;
        else
            hi = mid - 1;
    }
    (void)swa_fits(ops, gd, cfg, w, mc, ps, room, slots, lo * DEVICE_CTX_STEP, full, swa);
    return lo * DEVICE_CTX_STEP;
}

int device_swa_plan(const DvBackendOps *ops, DvDevice *gd, const Config *cfg,
                    const TransformerWeights *w, const MoEConfig *mc, const GpuPartSize *ps,
                    size_t room, const DeviceSetupOptions *o, int ctx_one, long long least,
                    int *full, int *swa) {
    int f = 0, g = 0;
    const int c = device_swa_ctx(ops, gd, cfg, w, mc, ps, room, o->slots, o->ctx_given, &f, &g);
    if (c <= 0 || c < ctx_one) return 0;
    /* One kind starts this context too: it keeps the prefix cache, so it stays unless the
     * operator asked for capacity and two kinds hold more requests' whole contexts. A whole
     * context is cb full blocks and, of the sliding kind, what swa_fits counts a request
     * (the prompt chunk's reserve aside); compared in blocks x blocks, without dividing. */
    if (c == ctx_one) {
        GpuPartSize at = *ps;
        at.max_seq = ctx_one;
        const long long one = kv_blocks_for(
            room, device_part_bytes(ops, gd, cfg, w, mc, &at),
            ops->kv_bytes_per_pos(gd, cfg, mc, ps->l0, ps->l1), o->slots, ctx_one, least);
        const long long cb = (c + DV_KV_BLOCK - 1) / DV_KV_BLOCK;
        const long long keep = batch_core_swa_keep(cfg->swa_window, c);
        const long long each = keep < cb ? keep + 1 : cb;
        const long long by_full = f * each;
        const long long by_swa = (g - (ps->rows + DV_KV_BLOCK - 1) / DV_KV_BLOCK) * cb;
        const long long two = by_full < by_swa ? by_full : by_swa;
        if (!o->sliding_kv || two <= one * each) return 0;
    }
    *full = f;
    *swa = g;
    return c;
}

/* Sizes the context and creates the parts for the chosen placement: the
 * CPU part first (data: the whole model; a split: layers [0, n - gl)),
 * then the GPU's (data or single: the whole model; a split: the last gl
 * layers). The accelerator part's KV must fit device memory and the CPU
 * part's the host's KV budget. Then auto's probes: with a model that
 * fits, the GPU, the CPU or both (plan_fit; the CPU alone leaves no parts
 * and the host's context as it was); with a split, pipeline or serial
 * (plan_pipeline). Returns 0, or -1 with everything closed. */
/* Row 3-134: a DFlash draft (--draft-model) goes on the GPU part that holds the whole model
 * when the backend takes one (draft_bytes): ps->draft is set (device_part_bytes then counts
 * the draft at each context tried) unless the draft runs on the CPU, ctx->draft_why saying
 * why. An optional speed feature never cuts an explicit ask: with --ctx-size and --parallel
 * both given and the context no longer fitting room with the draft, it stays on the CPU. */
static void draft_room(ApiContext *ctx, const DvBackendOps *ops, DvDevice *gd,
                       const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                       const DeviceSetupOptions *o, GpuPartSize *ps, size_t room, int whole) {
    ctx->draft_why = NULL;
    ps->draft = NULL;
    if (!ctx->draft_w || !ctx->draft_w->dflash) return;
    if (!whole) {
        ctx->draft_why = "the draft runs on the device only beside a part that holds the whole "
                         "model";
    } else if (!dv_op_has(ops, draft_bytes)) {
        ctx->draft_why = "this device's module has no device draft";
    } else {
        dflash_bind(&ctx->draft_bound, ctx->draft_w, w);
        ctx->draft_dev = (DvDraft){ ctx->draft_cfg, &ctx->draft_bound, ctx->draft_mc };
        GpuPartSize at = *ps;
        at.draft = &ctx->draft_dev;
        const int fit = device_part_ctx(ops, gd, cfg, w, mc, &at, room, o->slots, 0);
        if (fit == 0) ctx->draft_why = "the draft does not fit beside the model on the device";
        else if (fit < ps->max_seq && o->ctx_given && o->slots_given)
            ctx->draft_why = "--ctx-size and --parallel leave no room for the draft on the device";
        else ps->draft = &ctx->draft_dev;
    }
    if (ctx->draft_why) printf("[GPU] the DFlash draft runs on the CPU: %s\n", ctx->draft_why);
}

/* After placement: whether the one part holds the draft draft_room made room for (the part
 * was made with it, add_part). */
static void draft_placed(ApiContext *ctx) {
    ctx->draft_on_part = ctx->draft_room > 0 && ctx->n_parts == 1 && ctx->draft_part;
    if (ctx->draft_room > 0 && !ctx->draft_on_part && !ctx->draft_why)
        ctx->draft_why = "the draft runs on the device only beside a part that holds the whole "
                         "model";
}

static int build_parts(ApiContext *ctx, Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                       int max_seq, const DeviceSetupOptions *o, PartPlan pp) {
    const DvBackendOps *cpu = dv_backend_cpu(), *ops = pp.ops;
    DvDevice *gd = pp.gd, *cd = pp.cd;
    int gl = pp.gl, data = pp.data;
    int n_layers = cfg->n_layers, host_seq = cfg->seq_len, host_limit = ctx->server_config.max_tokens_limit;
    /* Step 1: one context per slot for both parts. Paged, the GPU part first reserves
     * what a contiguous part would (gpu_kv_plan), so paging never admits fewer requests. */
    int ctx_len = max_seq;
    int ctx_fixed = 0;        /* the context the fixed table gives a request (0: none fits) */
    long long kv_least = 0;   /* paged: the positions the GPU part reserves at least */
    /* A whole-GPU paged part whose module keeps sliding-window layers apart (row 5-274):
     * the blocks of each kind when device_swa_plan takes two, then swa_two, their context,
     * and swa_one, the context one kind would have served. */
    int swa_full = 0, swa_blocks = 0, swa_one = 0, swa_two = 0;
    const int swa_ok = pp.paged && gl == n_layers && !data && (!cd || pp.auto_fit) &&
                       cfg->swa_window > 0 && dv_op_has(ops, kv_bytes_per_pos_swa) &&
                       ops->kv_bytes_per_pos_swa(gd, cfg, mc, 0, n_layers) > 0;
    {
        size_t dev = device_room(ops, gd), room = device_part_room(ops, gd, dev);
        GpuPartSize ps = { n_layers - gl, n_layers, max_seq, o->rows,
                           file_bytes(o->model_path), device_attention(o), o->slots, NULL };
        draft_room(ctx, ops, gd, cfg, w, mc, o, &ps, room, gl == n_layers && !data);
        ctx_len = ctx_fixed = device_part_ctx(ops, gd, cfg, w, mc, &ps, room, o->slots, 0);
        if (pp.paged) ctx_len = gpu_kv_plan(ops, gd, cfg, w, mc, &ps, room, o, ctx_len, &kv_least);
        if (swa_ok && !ps.draft) {
            swa_one = ctx_len;
            swa_two = device_swa_plan(ops, gd, cfg, w, mc, &ps, room, o, ctx_len, kv_least,
                                      &swa_full, &swa_blocks);
            if (swa_two > 0) ctx_len = swa_two;
        }
        if (ps.draft) {
            const DvPartSpec ds = { ps.l0, ps.l1, o->slots, ctx_len, o->rows, mc, NULL,
                                    dv_spec_attention(ops, ps.attention), ps.draft, 0, 0 };
            ctx->draft_room = ops->draft_bytes(gd, &ds);
            printf("[GPU] the DFlash draft goes on the device: %.2f GB of its memory (weights and "
                   "KV)\n", (double)ctx->draft_room / 1e9);
        }
        if (ctx_len == 0) {
            fprintf(stderr, "Error: --device %s (%s): %d layer%s and the KV of %d request%s of 256 "
                    "positions need more than the %.2f GB the device has free; use a smaller "
                    "--gpu-layers or --parallel\n", o->device, ops->device_name(gd), gl, gl == 1 ? "" : "s",
                    o->slots, o->slots == 1 ? "" : "s", (double)room / 1e9);
            if (cd) cpu->close(cd);
            ops->close(gd);
            return -1;
        }
        if (ctx_len < max_seq)
            printf("[GPU] context per request %d tokens (device memory free %.1f GB for %d request%s)\n",
                   ctx_len, (double)dev / 1e9, o->slots, o->slots == 1 ? "" : "s");
        if (device_ctx_cut(o, "GPU's memory", ctx_len, max_seq) != 0) {
            if (cd) cpu->close(cd);
            ops->close(gd);
            return -1;
        }
    }
    int cpu_layers = data ? n_layers : n_layers - gl;
    long long cpu_budget = 0;   /* paged: the CPU part's KV budget, in positions */
    if (cd && !pp.auto_fit) {
        double budget = 0;
        /* Paged, the CPU part must hold the GPU part's reservation, not every request's
         * whole context; its blocks are then capped by its budget (Step 2). */
        const int cpu_ctx = pp.paged ? (int)(kv_least / (o->slots > 0 ? o->slots : 1)) : ctx_len;
        int fit = fit_cpu_context(cfg, mc, cpu_layers, o->slots, cpu_ctx, max_seq, &budget);
        cpu_budget = cpu_kv_budget(cfg, mc, cpu_layers, max_seq);
        if (pp.paged && fit == cpu_ctx) fit = ctx_len;
        if (fit == 0 && pp.auto_pipe && o->gpu_layers == GPU_LAYERS_UNSET) {
            /* auto chose this split, and the CPU's own path already holds
             * the model and its KV: serve there rather than refuse. */
            printf("[placement] auto: the split's %d CPU layers need more KV for %d request%s than "
                   "their budget, %.2f GB: the model runs on the CPU alone\n", cpu_layers, o->slots,
                   o->slots == 1 ? "" : "s", budget / 1e9);
            cpu->close(cd);
            ops->close(gd);
            ctx->placement = "single";
            ctx->auto_mode = pp.pick.cpu_all > 0 ? "the CPU alone" : NULL;
            ctx->auto_pred_step = pp.pick.cpu_all;
            return 0;
        }
        if (fit == 0) {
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
            if (device_ctx_cut(o, "CPU part's KV budget", ctx_len, max_seq) != 0) {
                cpu->close(cd);
                ops->close(gd);
                return -1;
            }
        }
    }
    if (ctx_len < cfg->seq_len) cfg->seq_len = ctx_len;
    if (ctx->server_config.max_tokens_limit > ctx_len) ctx->server_config.max_tokens_limit = ctx_len;

    /* Step 2: the parts, in layer order. Paged, the GPU part takes the blocks its room
     * leaves and the CPU part as many (the server's pool has the fewest any part holds). */
    int blocks = swa_full;
    if (pp.paged && !swa_blocks) {
        const GpuPartSize ps = { n_layers - gl, n_layers, ctx_len, o->rows,
                                 file_bytes(o->model_path), device_attention(o), o->slots,
                                 ctx->draft_room > 0 ? &ctx->draft_dev : NULL };
        const size_t room = device_part_room(ops, gd, device_room(ops, gd));
        blocks = kv_blocks_for(room, device_part_bytes(ops, gd, cfg, w, mc, &ps),
                               ops->kv_bytes_per_pos(gd, cfg, mc, n_layers - gl, n_layers),
                               o->slots, ctx_len, kv_least);
        /* The CPU part holds as many, within its KV budget (never below the reservation,
         * which fit_cpu_context checked). */
        const long long cap = cpu_budget / DV_KV_BLOCK;
        if (cd && !pp.auto_fit && cap > 0 && blocks > cap && cap * DV_KV_BLOCK >= kv_least)
            blocks = (int)cap;
    }
    if (cd && !pp.auto_fit) {
        DvPartSpec cs = { 0, cpu_layers, o->slots, ctx_len, o->rows, mc, NULL, DV_ATTN_HEAD, NULL,
                          blocks, 0 };
        if (add_part(ctx, cpu, cd, cfg, w, &cs, o->device) != 0) {
            ops->close(gd);
            return -1;
        }
    }
    /* auto with a model that fits: the part pages as the GPU alone serves it, and plan_fit
     * probes that. Data needs the fixed table (serve_data), which must hold the context
     * asked; a start whose cached decision is data makes that part at once, not twice. */
    const int data_fits = blocks == 0 || (ctx_fixed > 0 && !(o->ctx_given && ctx_fixed < max_seq));
    const int fixed_first = pp.auto_fit && blocks > 0 && data_fits &&
                            fit_cached_pick(ops, gd, o) == PLACEMENT_DATA;
    DvPartSpec gs = { n_layers - gl, n_layers, o->slots, fixed_first ? ctx_fixed : ctx_len, o->rows,
                      mc, NULL, pp.attention, ctx->draft_room > 0 ? &ctx->draft_dev : NULL,
                      fixed_first ? 0 : blocks, fixed_first ? 0 : swa_blocks };
    if (add_draft_part(ctx, ops, gd, cfg, w, &gs, o->device) != 0) {
        device_teardown(ctx);
        return -1;
    }
    /* Step 3: auto with a model that fits: the GPU, the CPU or both. */
    int probe_rows = o->rows < 16 ? o->rows : 16;
    if (pp.auto_fit) {
        int pick = plan_fit(ctx, cd, cfg, w, mc, o, data_fits);
        if (pick == PLACEMENT_CPU) {
            cpu->close(cd);
            device_teardown(ctx);
            cfg->seq_len = host_seq;
            ctx->server_config.max_tokens_limit = host_limit;
            ctx->placement = "single";
            printf("[placement] auto: the model runs on the CPU (%s is slower)\n", ops->device_name(gd));
            return 0;
        }
        int served = 0;   /* data stands */
        if (pick != PLACEMENT_DATA) cpu->close(cd);
        else served = serve_data(ctx, cd, cfg, w, mc, max_seq, o, &gs, blocks > 0 ? ctx_fixed : 0);
        if (served < 0) return -1;
        /* The GPU alone serves on its blocks, whichever form the part was made in. */
        if (!served && gpu_part_as(ctx, cfg, w, &gs, ctx_len, blocks, swa_blocks, o->device) != 0)
            return -1;
    } else if (data && probe_parts(ctx, cfg, probe_rows) != 0) {
        /* --placement data: admission needs both devices' step times. */
        fprintf(stderr, "Warning: [placement] data: without the probe's numbers, the GPU alone "
                "(--placement single)\n");
        drop_cpu_part(ctx);
    } else if (data) {
        probe_drag(ctx, cfg, probe_rows);
    }
    else if (pp.auto_pipe && ctx->n_parts == 2 && o->slots > 1 &&
             split_pipeline(ctx, cfg, &pp, probe_rows, o->slots)) {
        device_teardown(ctx);
        cfg->seq_len = host_seq;
        ctx->server_config.max_tokens_limit = host_limit;
        ctx->placement = "single";
        ctx->auto_mode = "the CPU alone";
        ctx->auto_pred_step = pp.pick.cpu_all;
        return 0;
    }
    data = strcmp(ctx->placement, "data") == 0;
    int g = ctx->n_parts - 1;
    ctx->gpu_ops = ops;
    ctx->gpu_dev = gd;
    ctx->gpu_part = ctx->parts[g];
    /* Said of the part that serves, by its own count: auto's data has the fixed table. */
    const int swa_took = dv_op_has(ops, kv_blocks_swa) ? ops->kv_blocks_swa(ctx->gpu_part) : 0;
    if (blocks > 0 && ops->kv_blocks(ctx->gpu_part) > 0 && swa_took > 0) {
        printf("[GPU] KV in blocks: %d blocks of %d positions (%lld positions for %d request%s "
               "of up to %d), sliding layers %d blocks (window %d)\n", blocks, DV_KV_BLOCK,
               (long long)blocks * DV_KV_BLOCK, o->slots, o->slots == 1 ? "" : "s", ctx_len,
               swa_took, cfg->swa_window);
        /* What two kinds cost, said at every start that takes them. */
        if (swa_one == swa_two)
            printf("[GPU] --sliding-kv capacity: more positions fit by keeping sliding-window "
                   "layers to their window; prompts are not reused from the prefix cache at "
                   "this size\n");
        else
            printf("[GPU] This size holds %d positions a request by keeping sliding-window "
                   "layers to their window (%d with every layer at the context); prompts are "
                   "not reused from the prefix cache at this size\n", swa_two, swa_one);
    } else if (blocks > 0 && ops->kv_blocks(ctx->gpu_part) > 0)
        printf("[GPU] KV in blocks: %d blocks of %d positions (%lld positions for %d request%s "
               "of up to %d)\n", blocks, DV_KV_BLOCK, (long long)blocks * DV_KV_BLOCK, o->slots,
               o->slots == 1 ? "" : "s", ctx_len);
    ctx->gpu_name = ops->device_name(gd);
    ctx->gpu_layers = gl;
    if (o->gpu_attention && strcmp(o->gpu_attention, "gqa") == 0 &&
        ops->set_attention(ctx->gpu_part, DV_ATTN_GQA) != 0)
        fprintf(stderr, "Warning: --gpu-attention gqa needs at most 8 query heads per KV head, "
                "and device memory for its split-K scratch (it grows with --parallel-batch); "
                "using head\n");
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

/* The rows of the largest encoder pass a request makes: the batchers cut
 * passes at 4096 rows (embed.c, rerank.c, systemone.c), and one input
 * reaches the context (bert's n_pos; RoPE encoders' seq_len). */
#define ENC_PASS_ROWS_MAX 4096

/* The probe's pass: ENC_PROBE_SEQS inputs of ENC_PROBE_LEN tokens (a short
 * /v1/embeddings batch; a 64-input batch takes ModernBERT-base about 10 s
 * on a laptop CPU, too long for every start). */
#define ENC_PROBE_SEQS 4
#define ENC_PROBE_LEN  128

/* One timed probe pass of the encoder on dev (NULL: the CPU): seconds; -1
 * when the pass failed, -2 when the device failed it and the CPU ran it
 * (encoder.c's fallback: the pass timed the CPU, not the device). */
static double enc_probe_pass(const EncoderWeights *ew, const EncDevice *dev, ThreadPool *tp,
                             const int *ids, int len) {
    EncSeq seqs[ENC_PROBE_SEQS];
    for (int q = 0; q < ENC_PROBE_SEQS; q++) seqs[q] = (EncSeq){ ids + (size_t)q * len, len };
    float *out = (float *)malloc((size_t)ENC_PROBE_SEQS * ew->dim * sizeof(float));
    if (!out) return -1;
    int fell = 0;
    const EncRun run = { tp, NULL, NULL, dev, &fell };
    double t0 = secs_now();
    TernaryError err = encoder_embed_seqs(ew, seqs, ENC_PROBE_SEQS, ENC_POOL_MEAN, out, &run);
    double t = secs_now() - t0;
    free(out);
    return err != TN_OK ? -1 : fell ? -2 : t;
}

/* The placement cache's key for an encoder's decision: fit_key's fields,
 * with the probe pass's tokens as its rows. */
static uint64_t enc_key(const DvBackendOps *ops, DvDevice *d, const DeviceSetupOptions *o) {
    char cpu[256], model[128], driver[512];
    tn_bw_cache_cpu_model(model, sizeof(model));
    snprintf(cpu, sizeof(cpu), "%s|%s", model, tn_simd_backend_name());
    dv_device_driver(ops, d, driver, sizeof(driver));
    PlacementKey k = { o->model_id, cpu, ops->device_name(d), driver, ops->name, o->threads, 1,
                       ENC_PROBE_SEQS * ENC_PROBE_LEN, GPU_LAYERS_UNSET };
    return placement_enc_key(&k);
}

/* The probe of an encoder on the device against the CPU: one warm-up
 * pass each (the device's scratch, the CPU's thread buffers), then rounds
 * of one pass each, decided by placement_pick_stable at one request. A
 * pass's seconds per token is its cost line's fixed term, so the rates
 * (c->tps) are tokens a second. Extra rounds stop at the probe budget as
 * the decoder's do (*cut 1: a tentative decision, not cached). Returns 0
 * with *c filled, 1 when the device failed a pass and the CPU ran it (the
 * device cannot run the probe's pass: no rate to compare), or -1 when a
 * pass failed. */
static int enc_probe(const EncDevice *dev, const EncoderWeights *ew, ThreadPool *tp,
                     PlacementChoice *c, int *cut) {
    const int len = ew->rope || ew->n_pos >= ENC_PROBE_LEN ? ENC_PROBE_LEN : ew->n_pos;
    int *ids = (int *)malloc((size_t)ENC_PROBE_SEQS * len * sizeof(int));
    if (!ids) return -1;
    const int tokens = ENC_PROBE_SEQS * len;
    for (int i = 0; i < tokens; i++) ids[i] = (int)((7u + 31u * (unsigned)i) % (unsigned)ew->vocab);
    PlacementFit f[PLACEMENT_PROBE_MAX];
    int n = 0;
    double w0 = enc_probe_pass(ew, dev, tp, ids, len);
    int failed = 0;
    if (w0 == -2) failed = 1;
    else if (w0 < 0 || enc_probe_pass(ew, NULL, tp, ids, len) < 0) failed = -1;
    double extra_from = 0;
    *cut = 0;
    while (!failed && n < PLACEMENT_PROBE_MAX) {
        double g = enc_probe_pass(ew, dev, tp, ids, len);
        double k = g == -2 ? 0 : enc_probe_pass(ew, NULL, tp, ids, len);
        if (g <= 0 || k <= 0) {
            failed = g == -2 ? 1 : -1;
            break;
        }
        PlacementFit r = { 1, 1, { 0, g / tokens }, { 0, k / tokens }, 1.0, 1.0, 1 };
        f[n++] = r;
        printf("[placement] auto: encoder round %d: a pass of %d x %d tokens: device %.1f ms, CPU "
               "%.1f ms\n", n, ENC_PROBE_SEQS, len, g * 1e3, k * 1e3);
        if (n < PLACEMENT_PROBE_ROUNDS) continue;
        if (n == PLACEMENT_PROBE_ROUNDS) extra_from = secs_now();
        (void)placement_pick_stable(f, n, PLACEMENT_DATA_MARGIN, c);
        int next = placement_probe_next(n, c, secs_now() - extra_from, probe_budget());
        *cut = next == PLACEMENT_PROBE_CUT;
        if (next != PLACEMENT_PROBE_MORE) break;
    }
    free(ids);
    return failed;
}

/* --placement auto for an encoder on (ops, d) as e: PLACEMENT_GPU to keep
 * it there, PLACEMENT_CPU to run it on the CPU (logged). An explicit
 * --gpu-layers keeps the device, as for a decoder (with a warning when the
 * largest pass does not fit: such a pass falls back to the CPU). Else the
 * CPU when the weights and the scratch of the largest pass
 * (enc_scratch_bytes) do not fit 85% of room (device_room before the
 * weights went up); then the faster of the two by the decoder's rule (the
 * CPU only past PLACEMENT_DATA_MARGIN and the noise floor), cached in the
 * placement cache. A device that fails a probe pass (the CPU ran it) runs
 * the encoder on the CPU, and that is not cached: a failure is not a
 * speed. A module without enc_scratch_bytes (an older ABI) skips the room
 * check. */
static int enc_place(ApiContext *ctx, const DvBackendOps *ops, DvDevice *d, DvEnc *e, size_t room,
                     const Config *cfg, const EncoderWeights *ew, ThreadPool *tp,
                     const DeviceSetupOptions *o) {
    /* Step 1: the room for the largest pass. */
    const char *name = ops->device_name(d);
    const int asked = o->gpu_layers != GPU_LAYERS_UNSET;
    if (dv_op_has(ops, enc_scratch_bytes)) {
        int rows = cfg->seq_len > ENC_PASS_ROWS_MAX ? cfg->seq_len : ENC_PASS_ROWS_MAX;
        double need = (double)ops->enc_memory(e) + (double)ops->enc_scratch_bytes(e, rows);
        if (need > (double)room * 0.85 && asked) {
            fprintf(stderr, "Warning: [placement] the encoder and a %d-row pass need %.2f GB, %s "
                    "has %.2f GB: --gpu-layers keeps it there, and a pass that does not fit "
                    "runs on the CPU\n", rows, need / 1e9, name, (double)room * 0.85 / 1e9);
        } else if (need > (double)room * 0.85) {
            printf("[placement] auto: the encoder and a %d-row pass need %.2f GB, %s has %.2f GB: "
                   "the encoder runs on the CPU (--placement single keeps it there)\n", rows,
                   need / 1e9, name, (double)room * 0.85 / 1e9);
            return PLACEMENT_CPU;
        }
    }
    if (asked) return PLACEMENT_GPU;
    /* Step 2: the cached decision, or the probe. */
    char dir[1024];
    int have_dir = o->model_id != 0 && placement_cache_dir(dir, sizeof(dir)) == 0;
    uint64_t key = have_dir ? enc_key(ops, d, o) : 0;
    PlacementEntry pe;
    int cached = have_dir && !o->reprobe && placement_cache_load(dir, key, 1, &pe);
    double t0 = secs_now();
    int cut = 0;
    if (!cached) {
        memset(&pe, 0, sizeof(pe));
        const EncDevice dev = { ops, e };
        const int pr = enc_probe(&dev, ew, tp, &pe.choice, &cut);
        if (pr == 1) {
            printf("[placement] auto: %s failed the encoder probe's pass (the CPU ran it): the "
                   "encoder runs on the CPU; not cached (--placement single keeps the "
                   "device)\n", name);
            return PLACEMENT_CPU;
        }
        if (pr != 0) {
            fprintf(stderr, "Warning: [placement] auto: an encoder probe pass failed; the encoder "
                    "stays on %s\n", name);
            return PLACEMENT_GPU;
        }
        pe.probe_rows = ENC_PROBE_SEQS * ENC_PROBE_LEN;
        pe.t1[0] = pe.tn[0] = 1.0 / pe.choice.tps[PLACEMENT_CPU];
        pe.t1[1] = pe.tn[1] = 1.0 / pe.choice.tps[PLACEMENT_GPU];
        pe.drag[0] = pe.drag[1] = 1.0;
        if (cut)
            printf("[placement] auto: the extra encoder rounds passed their %.0f s budget: a "
                   "tentative decision, not cached\n", probe_budget());
        else if (have_dir && placement_cache_save(dir, key, &pe) != 0)
            fprintf(stderr, "Warning: [placement] auto: could not write the decision to %s\n", dir);
    }
    /* Step 3: the decision, for the log and /v1/config. */
    PlacementChoice *ch = &pe.choice;
    ctx->auto_decided = 1;
    ctx->auto_cached = cached;
    ctx->auto_reprobe = o->reprobe;
    ctx->auto_probe_ms = cached ? 0 : (secs_now() - t0) * 1e3;
    ctx->auto_choice = *ch;
    if (cached)
        printf("[placement] auto: encoder decision from the cache (%s/%016llx; "
               "--placement-reprobe measures again)\n", dir, (unsigned long long)key);
    printf("[placement] auto: encoder tokens a second: %s %.0f, the CPU %.0f (best of %d rounds)\n",
           name, ch->tps[PLACEMENT_GPU], ch->tps[PLACEMENT_CPU], ch->rounds);
    log_cmp("encoder", &ch->cpu);
    if (ch->pick == PLACEMENT_CPU) printf("[placement] auto: the encoder runs on the CPU\n");
    return ch->pick == PLACEMENT_CPU ? PLACEMENT_CPU : PLACEMENT_GPU;
}

/* An encoder model (bert, nomic-bert, modern-bert): its layers on the
 * device (DvBackendOps.enc_create), no parts and no KV. --gpu-layers has
 * nothing to split: the encoder runs whole on the device (--gpu-layers 0:
 * on the CPU). --placement auto (the default) keeps an explicit
 * --gpu-layers on the device, else checks that the largest pass a request
 * makes fits the device beside the weights, then whether the device beats
 * the CPU (enc_place); --placement single keeps the encoder on the device. */
static int encoder_setup(ApiContext *ctx, const DvBackendOps *ops, int index, const Config *cfg,
                         const TransformerWeights *w, ThreadPool *tp, const DeviceSetupOptions *o) {
    if (o->gpu_layers == 0) {
        printf("[GPU] --gpu-layers 0: the encoder runs on the CPU\n");
        return 0;
    }
    if (!dv_op_has(ops, enc_create) || !dv_op_has(ops, enc_run)) {
        fprintf(stderr, "Error: --device %s: the %s module runs no encoder models; drop --device "
                "(the CPU runs them)\n", o->device, ops->name);
        return -1;
    }
    char err[256] = "";
    DvDevice *d = ops->open(index, err, sizeof(err));
    if (!d) {
        fprintf(stderr, "Error: --device %s: %s\n", o->device, err);
        return -1;
    }
    const size_t room = device_room(ops, d);   /* before the weights take some */
    DvEnc *e = ops->enc_create(d, w->enc, err, sizeof(err));
    if (!e) {
        fprintf(stderr, "Error: --device %s (%s): %s\n", o->device, ops->device_name(d), err);
        ops->close(d);
        return -1;
    }
    if (!o->placement || strcmp(o->placement, "auto") == 0) {
        if (enc_place(ctx, ops, d, e, room, cfg, w->enc, tp, o) != PLACEMENT_GPU) {
            ops->enc_free(e);
            ops->close(d);
            return 0;
        }
    }
    ctx->enc_dev.ops = ops;
    ctx->enc_dev.enc = e;
    ctx->gpu_ops = ops;
    ctx->gpu_dev = d;
    ctx->gpu_name = ops->device_name(d);
    ctx->gpu_layers = w->enc->n_layers + (w->enc->decision ? w->enc->decision->n_layers : 0);
    printf("[GPU] %s: encoder on the device (%.2f GB)\n", ctx->gpu_name, (double)ops->enc_memory(e) / 1e9);
    return 0;
}

/* The prompt rows a step sends to the prefill device, at least (a chunk
 * of fewer runs on the CPU with the step's other rows): below this the
 * device's fixed-shape graph does mostly padding, and a CPU step of that
 * many rows is short. */
#define PREFILL_MIN_ROWS_DEFAULT 32

/* What a prefill device's graphs reaching past `past` take, as the
 * OpenVINO module makes them: one graph for past 0, then rows, 2 rows,
 * 4 rows, ... below past, then past itself; each holds a copy of the
 * weights (weight_bytes, the model file: about what the NPU's compiled
 * graph holds) and, past P, its past K and V inputs (2 L n_kv P hd
 * floats). An estimate: the plugin does not report what it allocates. */
static double prefill_graph_bytes(const Config *cfg, double weight_bytes, int rows, int past) {
    const double kv = 2.0 * cfg->n_layers * cfg->n_kv_heads * (cfg->dim / cfg->n_heads) * sizeof(float);
    double b = weight_bytes;
    int P = rows;
    for (; P < past; P *= 2) b += weight_bytes + kv * P;
    if (past > rows) b += weight_bytes + kv * past;
    return b;
}

/* The longest past whose graphs (prefill_graph_bytes) take at most half
 * the RAM the process may still take, the rest left to the KV cache and
 * the CPU's copy of the model; max_seq when they all fit, and at least
 * rows (one graph after the first). Chunks past it run on the CPU. */
static int prefill_graph_past(const Config *cfg, double weight_bytes, int rows, int max_seq) {
    long long ram = free_ram();
    if (ram <= 0) return max_seq;
    int past = max_seq;
    while (past > rows && prefill_graph_bytes(cfg, weight_bytes, rows, past) > 0.5 * (double)ram) {
        int smaller = rows;
        while (smaller * 2 < past) smaller *= 2;
        past = smaller;
    }
    return past;
}

/* The CPU's prompt step for the prefill device's floor (row 5-47): one
 * sequence's rows at positions 0 .. rows - 1 through the whole model on a
 * CPU part of one slot, the best of three after a warm-up, in seconds; 0
 * when a step failed. A prompt tail's cost on the CPU is a step like it. */
static double probe_prompt_rows(const DvBackendOps *cpu, DvPart *cp, const Config *cfg, int rows) {
    int *tok = (int *)malloc((size_t)rows * sizeof(int));
    int *pos = (int *)malloc((size_t)rows * sizeof(int));
    int *sl = (int *)calloc((size_t)rows, sizeof(int));
    double best = 0;
    for (int r = 0; tok && pos && sl && r < rows; r++) {
        tok[r] = cfg->bos_token_id >= 0 ? cfg->bos_token_id : 1;
        pos[r] = r;
    }
    for (int k = 0; tok && pos && sl && k < 4; k++) {
        DvStep st = { rows, tok, NULL, pos, sl, NULL, NULL, NULL, NULL, NULL };
        double t0 = secs_now();
        int fd = -1, ok = cpu->begin(cp, &st, &fd) == 0;
        if (ok && fd >= 0) (void)dv_fence_wait(fd);
        if (ok) ok = cpu->end(cp) != NULL;
        double t = secs_now() - t0;
        if (!ok) { best = 0; break; }
        if (k > 0 && (best == 0 || t < best)) best = t;
    }
    free(tok);
    free(pos);
    free(sl);
    return best;
}

/* The CPU's prompt line for the floor: steps of PREFILL_PROBE_ROWS[0] and
 * [1] rows (probe_prompt_rows) into *w + k * *r. 0, or -1 when the CPU
 * part or a step failed (the floor then waits for served CPU prompt steps). */
static const int PREFILL_PROBE_ROWS[2] = { 16, 64 };
static int probe_prompt_line(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                             ThreadPool *tp, double *cw, double *cr) {
    char err[256] = "";
    const DvBackendOps *cpu = dv_backend_cpu();
    /* The server's pool, as its prompt steps run (without it the part
     * runs one thread). */
    cpu_backend_set_pool(tp);
    DvDevice *cd = cpu->open(0, err, sizeof(err));
    if (!cd) return -1;
    DvPartSpec cs = { 0, cfg->n_layers, 1, PREFILL_PROBE_ROWS[1], PREFILL_PROBE_ROWS[1], mc, NULL,
                      DV_ATTN_HEAD, NULL, 0, 0 };
    DvPart *cp = cpu->part_create(cd, cfg, w, &cs, err, sizeof(err));
    double t[2] = { 0, 0 };
    for (int i = 0; cp && i < 2; i++) t[i] = probe_prompt_rows(cpu, cp, cfg, PREFILL_PROBE_ROWS[i]);
    if (cp) cpu->part_free(cp);
    cpu->close(cd);
    if (!(t[0] > 0) || !(t[1] > t[0])) return -1;
    *cr = (t[1] - t[0]) / (double)(PREFILL_PROBE_ROWS[1] - PREFILL_PROBE_ROWS[0]);
    *cw = t[0] - PREFILL_PROBE_ROWS[0] * *cr;
    if (*cw < 0) *cw = 0;
    return 0;
}

/* A prefill backend (DvBackendOps.prefill_begin, --device openvino): the
 * device takes prompt chunks of up to `rows` rows; the model stays on the
 * CPU, which decodes. Returns 0, or -1 with the reason printed. */
static int prefill_setup(ApiContext *ctx, const DvBackendOps *ops, int index, const Config *cfg,
                         const TransformerWeights *w, const MoEConfig *mc, ThreadPool *tp,
                         int max_seq, const DeviceSetupOptions *o) {
    char err[512] = "";
    if (o->gpu_layers != GPU_LAYERS_UNSET && o->gpu_layers != GPU_LAYERS_ALL) {
        fprintf(stderr, "Error: --device %s runs prompt chunks of the whole model; drop --gpu-layers\n",
                o->device);
        return -1;
    }
    if (o->placement && strcmp(o->placement, "auto") != 0 && strcmp(o->placement, "single") != 0) {
        fprintf(stderr, "Error: --device %s: --placement %s is for GPU devices; the %s device runs "
                "prompt chunks beside the CPU (auto or single)\n", o->device, o->placement,
                ops->name);
        return -1;
    }
    if (index == -2) return -1;   /* device_index said why */
    /* The model's own refusal first (QK-norm, biases, ...), then the KV. */
    DvDevice *d = open_checked(ops, index, cfg, w, mc, o->device);
    if (!d) return -1;
    const char *why = prefill_dev_supported(ctx->run_state);
    if (why) {
        fprintf(stderr, "Error: --device %s: %s\n", o->device, why);
        ops->close(d);
        return -1;
    }
    /* The graphs' memory bounds how far into a context the device runs
     * (review F4): past the cap, a prompt's later chunks run on the CPU. */
    const double wb = (double)file_bytes(o->model_path);
    int past = prefill_graph_past(cfg, wb, o->rows, max_seq);
    DvPartSpec spec = { 0, cfg->n_layers, 1, past, o->rows, mc, NULL, DV_ATTN_HEAD, NULL, 0, 0 };
    DvPart *p = ops->part_create(d, cfg, w, &spec, err, sizeof(err));
    if (!p) {
        fprintf(stderr, "Error: --device %s (%s): %s\n", o->device, ops->device_name(d), err);
        ops->close(d);
        return -1;
    }
    printf("[%s] graphs for prompts up to %d of the %d-token context take about %.1f GB of host RAM "
           "once ready%s\n", ops->name, past, max_seq, prefill_graph_bytes(cfg, wb, o->rows, past) / 1e9,
           past < max_seq ? " (half the free RAM: later chunks run on the CPU)" : "");
    ctx->prefill_ops = ops;
    ctx->prefill_dev = d;
    ctx->prefill_part = p;
    ctx->prefill_name = ops->device_name(d);
    ctx->prefill_max_rows = o->rows;
    ctx->prefill_min_rows = o->rows < PREFILL_MIN_ROWS_DEFAULT ? o->rows : PREFILL_MIN_ROWS_DEFAULT;
    /* The CPU's side of the floor (row 5-47); the device's is measured on
     * its first chunks (its graphs are not ready yet). Under auto the same
     * costs may turn the device off (row 5-48). */
    ctx->prefill_may_off = !o->placement || strcmp(o->placement, "auto") == 0;
    if (probe_prompt_line(cfg, w, mc, tp, &ctx->prefill_cpu_w, &ctx->prefill_cpu_r) == 0)
        printf("[%s] the CPU's prompt step: %.1f ms + %.2f ms a row; prompt chunks go to %s "
               "from the rows where the CPU would take longer than one of its chunks\n", ops->name,
               ctx->prefill_cpu_w * 1e3, ctx->prefill_cpu_r * 1e3, ops->device_name(d));
    printf("[%s] --placement %s: %s\n", ops->name, ctx->prefill_may_off ? "auto" : "single",
           ctx->prefill_may_off ? "prompts run on the CPU instead while the device's chunk takes "
                                  "longer than the CPU's (the device is probed every few chunks)"
                                : "the device takes every chunk it can");
    /* The KV the device computes is keyed by what computed it (KvKey.dev):
     * the module, the device and its driver, and the chunk size, which
     * decides which rows run together. FNV-1a. */
    char drv[256] = "", id[512];
    dv_device_driver(ops, d, drv, sizeof(drv));
    snprintf(id, sizeof(id), "%s|%s|%s|%d", ops->name, ctx->prefill_name, drv, o->rows);
    unsigned long long h = 0xcbf29ce484222325ULL;
    for (const char *c = id; *c; c++) h = (h ^ (unsigned char)*c) * 0x100000001b3ULL;
    ctx->prefill_kv_key = h ? h : 1;
    printf("[%s] %s: prompt chunks of %d to %d rows; the CPU decodes and runs the rest\n", ops->name,
           ctx->prefill_name, ctx->prefill_min_rows, ctx->prefill_max_rows);
    printf("[%s] greedy text can differ from a CPU-only server's after a prompt the device ran: "
           "the CPU rounds activations to 8 bits, the device does not (an NPU computes in f16)\n",
           ops->name);
    return 0;
}

/* The device bytes of layer l's routed experts (gate, up and down of
 * every expert), as the GGUF stores them. */
static double expert_bytes(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                           int l) {
    int t13 = w->expert_w13_quant_per_layer ? w->expert_w13_quant_per_layer[l]
                                            : w->expert_w13_quant_type;
    int t2 = w->expert_w2_quant_per_layer ? w->expert_w2_quant_per_layer[l]
                                          : w->expert_w2_quant_type;
    double per = (double)cfg->dim * (double)mc->expert_hidden_dim * (double)mc->num_experts;
    return per * (2.0 * gguf_type_bpe((GGUFType)t13) + gguf_type_bpe((GGUFType)t2));
}

/* Layer l's routed experts and router as a GPU part holds them: the
 * file's bytes, Q6_K in its split form (212 bytes a block for 210), and the
 * F32 router. 0 for a layer without routed experts. */
static double expert_dev_bytes(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                               int l) {
    if (!moe_layer_is_moe(mc, l)) return 0;
    int t[2] = { w->expert_w13_quant_per_layer ? w->expert_w13_quant_per_layer[l]
                                               : w->expert_w13_quant_type,
                 w->expert_w2_quant_per_layer ? w->expert_w2_quant_per_layer[l]
                                              : w->expert_w2_quant_type };
    double bpe[2];
    for (int i = 0; i < 2; i++)
        bpe[i] = t[i] == GGUF_TYPE_Q6_K ? 212.0 / 256.0 : gguf_type_bpe((GGUFType)t[i]);
    double per = (double)cfg->dim * (double)mc->expert_hidden_dim * (double)mc->num_experts;
    return per * (2.0 * bpe[0] + bpe[1]) + (double)mc->num_experts * cfg->dim * 4.0;
}

/* The share of the device's free bytes a MoE split's part may take. Its
 * other bytes are measured (moe_split_fixed), not estimated from the file,
 * so the margin is the driver's, not placement_heap_room's 15%: on the RTX
 * 3070 Ti a part of 7.92 GB of 8.07 free allocated and served. */
#define MOE_SPLIT_ROOM 0.97

/* What a MoE split's part on gd holds besides its own layers' experts and
 * its KV, measured rather than estimated: a part with every layer's
 * experts on the host, one slot of 256 positions and `rows` rows a step
 * (its streamed prompt steps' buffers made, their crossover not measured)
 * is made and freed, and its bytes are the drop in the device's free bytes
 * (its part_memory where the device does not say, and on a device whose
 * memory is host RAM, where the budget does not follow allocations), less
 * its KV. So the
 * reserve is whatever the backend allocates for the weights it keeps and
 * its step buffers: the classifier, attention, the logits and attention
 * scratch for `rows` rows (GQA's partials with `attention` DV_ATTN_GQA on
 * a module that reads it), the stream buffers (sized by the largest
 * layer's experts, which is at least what the real part's are). What the
 * part holds above the backend's own count (part_fixed_bytes, which leaves
 * out the copies a part makes only from memory left over) comes off: the
 * probe, with no experts on the device, gets 1.41 GB of CUDA's F16 copies
 * for GPT-OSS-20B on an 8 GB card where the real part gets 0.26 GB (row
 * 5-224). 0 when the part cannot be made (reason in err). */
static double moe_split_fixed(const DvBackendOps *ops, DvDevice *gd, const Config *cfg,
                              const TransformerWeights *w, const MoEConfig *mc, ThreadPool *tp,
                              int rows, int attention, char *err, size_t err_cap) {
    int n = cfg->n_layers;
    HostFfn h;
    if (host_ffn_init(&h, cfg, w, mc, tp, rows, n) != 0) {
        snprintf(err, err_cap, "out of memory for the MoE split's scratch");
        return 0;
    }
    if (h.stream_rows != 0) h.stream_rows = 1;   /* the buffers, not the measurement */
    DvPartSpec spec = { 0, n, 1, 256, rows, mc, &h.ffn, dv_spec_attention(ops, attention), NULL,
                        0, 0 };
    size_t free0 = dv_device_free(ops, gd);
    DvPart *p = ops->part_create(gd, cfg, w, &spec, err, err_cap);
    size_t free1 = dv_device_free(ops, gd);
    double fixed = 0;
    if (p) {
        double mem = (double)ops->part_memory(p);
        double delta = free0 > free1 ? (double)(free0 - free1) : 0;
        if (dv_device_host_memory(ops, gd) || delta <= 0 || delta > 2 * mem) delta = mem;
        const double kv = 256.0 * (double)ops->kv_bytes_per_pos(gd, cfg, mc, 0, n);
        const double count = dv_op_has(ops, part_fixed_bytes) && !dv_device_host_memory(ops, gd)
                                 ? (double)ops->part_fixed_bytes(gd, cfg, w, &spec) : 0;
        fixed = placement_moe_split_own(delta, mem, kv, count);
        printf("[moe-split] the part's own bytes at %d rows a step: %.2f GB (device free before "
               "%.2f GB, after %.2f; part_memory %.2f; the backend's count %.2f)\n", rows,
               fixed / 1e9, (double)free0 / 1e9, (double)free1 / 1e9, mem / 1e9, count / 1e9);
        ops->part_free(p);
    }
    host_ffn_free(&h);
    return fixed > 0 ? fixed : 0;
}

/* The MoE split's CPU layer count for a model whose routed experts the
 * GPU can also run (Vulkan): the fewest leading layers whose experts stay
 * on the host so that the part's own bytes (fixed, moe_split_fixed), the
 * other layers' experts and the KV of `slots` x ctx_len positions fit
 * MOE_SPLIT_ROOM of the device's room (placement_moe_cpu_layers); the
 * layer count when no layer's experts fit. */
static int moe_split_fit(const DvBackendOps *ops, DvDevice *gd, const Config *cfg,
                         const TransformerWeights *w, const MoEConfig *mc, int slots, int ctx_len,
                         double fixed) {
    int n = cfg->n_layers;
    double *lb = (double *)calloc((size_t)n, sizeof(double));
    if (!lb) return n;
    for (int l = 0; l < n; l++) lb[l] = expert_dev_bytes(cfg, w, mc, l);
    double room = (double)device_room(ops, gd) * MOE_SPLIT_ROOM;
    double kv = (double)slots * ctx_len * (double)ops->kv_bytes_per_pos(gd, cfg, mc, 0, n);
    int cpu = placement_moe_cpu_layers(room, fixed, lb, n, kv, 0);
    free(lb);
    return cpu;
}

/* auto's split with some layers' experts on the GPU (p, cpu < n of
 * them on the host): the same part with every layer's experts on the host
 * instead, when that decodes one row faster (2026-12-03: on floki's RTX
 * 3070 Ti a GPU-resident MoE layer at one row took about 1.9 ms against
 * the host's 0.7, so auto's 11 GPU expert layers cost 13 ms a token at
 * c1). Times a one-row decode step of each (the best of 5 after 2
 * warm-ups); the faster part stays, with ctx->moe_split and *cpu to
 * match. At more rows the GPU's experts gain (one read for many rows),
 * so the rule takes the host shape only when it is faster at one row by
 * MOE_HOST_ALL_MARGIN, and the caller runs it only with up to
 * MOE_HOST_ALL_SLOTS slots and no --moe-cache-mib (a cache would put the
 * GPU expert kernels this probe times back into the served part). The
 * host shape is tried only when every layer's experts fit the free RAM
 * (within 90%: they are read from the mapped file, and a probe that
 * decodes one token on warm pages would not see a page-cache miss), and
 * it takes the VRAM the experts freed as context: fit (the fitted split's
 * fit inputs) sizes its KV again without them, and gs->max_seq gets the
 * part's context. *gkey holds the fitted layer set's two-group cache
 * key (moe_groups_cached) and gets the kept set's, so each part's
 * decision is saved under its own shape. Returns the part to keep, or NULL when neither
 * could be made again (ctx->moe_split then holds the fitted layers). */
#define MOE_HOST_ALL_MARGIN 0.10
/* The fitted split's fit inputs (moe_split_setup): the device room for
 * the part, its bytes without experts, the KV bytes a position, and the
 * context wanted. */
typedef struct {
    double room, fixed, per_pos;
    int    max_seq;
} MoeHostFit;
/* The most --parallel slots at which the probe runs: above, the
 * fitted split is kept (its GPU experts gain with rows). */
#define MOE_HOST_ALL_SLOTS 4
static uint64_t moe_groups_cached(HostFfn *h, const DvBackendOps *ops, DvDevice *gd,
                                  const Config *cfg, const DeviceSetupOptions *o);
static void moe_groups_save(const HostFfn *h, uint64_t key);
static DvPart *moe_host_all_if_faster(ApiContext *ctx, const DvBackendOps *ops, DvDevice *gd,
                                      const Config *cfg, const TransformerWeights *w,
                                      const MoEConfig *mc, ThreadPool *tp, DvPartSpec *gs,
                                      DvPart *p, const MoeHostFit *fit, int *cpu,
                                      const DeviceSetupOptions *o, uint64_t *gkey) {
    const int n = cfg->n_layers, fit_cpu = *cpu, fit_n = ctx->moe_split_n, rows = gs->max_rows;
    double all_host = 0;
    for (int l = 0; l < n; l++)
        if (moe_layer_is_moe(mc, l)) all_host += expert_bytes(cfg, w, mc, l);
    long long ram = mappable_ram();
    if (ram > 0 && all_host > (double)ram * 0.9) {
        printf("[placement] auto: not every layer's experts on the CPU: they need %.2f GB and "
               "%.2f GB of RAM is free\n", all_host / 1e9, (double)ram / 1e9);
        return p;
    }
    double t0 = secs_now();
    double t_fit = probe_best(ops, p, gs->n_slots, 1, cfg, 1);
    if (t_fit <= 0) return p;
    /* The host shape's context: the fit again without any GPU experts. */
    int all_len = placement_fit_positions(fit->room, fit->fixed, fit->per_pos, gs->n_slots,
                                          fit->max_seq, 256);
    DvPartSpec as = *gs;
    if (all_len > as.max_seq) as.max_seq = all_len;
    char err[256] = "";
    /* The host shape on ctx->moe_split itself (the part keeps the
     * DvHostFfn's address): the fitted one is made again from fit if the
     * host shape loses. The fitted part's two-group decision is saved
     * first, so its next start's part skips that probe too. */
    moe_groups_save(&ctx->moe_split, *gkey);
    ops->part_free(p);
    host_ffn_free(&ctx->moe_split);
    DvPart *q = NULL;
    double t_all = 0;
    if (host_ffn_init(&ctx->moe_split, cfg, w, mc, tp, rows, n) == 0) {
        *gkey = moe_groups_cached(&ctx->moe_split, ops, gd, cfg, o);
        q = ops->part_create(gd, cfg, w, &as, err, sizeof(err));
        t_all = q ? probe_best(ops, q, as.n_slots, 1, cfg, 1) : 0;
    }
    printf("[placement] auto: the MoE split's one-row decode step: %.1f ms with %d layers' "
           "experts on the CPU, %.1f ms with every layer's (probe %.1f s)\n", t_fit * 1e3,
           fit_n, t_all * 1e3, secs_now() - t0);
    /* DAVROS_TEST_MOE_HOST_ALL (e2e_moe_split): 1 takes the host shape, 0
     * the fitted one, whatever the times. */
    const char *force = getenv("DAVROS_TEST_MOE_HOST_ALL");
    int take = force && *force ? atoi(force) != 0
                               : t_all > 0 && t_all < t_fit * (1.0 - MOE_HOST_ALL_MARGIN);
    if (q && take) {
        ctx->moe_split_n = host_ffn_count(&ctx->moe_split);
        *cpu = n;
        printf("[placement] auto: every layer's routed experts on the CPU (one row %+.0f%%), "
               "%d positions a request (the fitted split: %d of %d)\n",
               (t_all / t_fit - 1.0) * 100, as.max_seq, gs->max_seq, fit->max_seq);
        *gs = as;
        return q;
    }
    if (q) ops->part_free(q);
    host_ffn_free(&ctx->moe_split);
    if (host_ffn_init(&ctx->moe_split, cfg, w, mc, tp, rows, fit_cpu) != 0) return NULL;
    *gkey = moe_groups_cached(&ctx->moe_split, ops, gd, cfg, o);
    ctx->moe_split_n = host_ffn_count(&ctx->moe_split);
    return ops->part_create(gd, cfg, w, gs, err, sizeof(err));
}

/* --moe-cache-mib for the split's part p (made without a cache, its KV
 * for ctx_len positions a request): the device bytes left past p's own
 * and the free room's MOE_SPLIT_ROOM (placement_cache_bytes: never the
 * KV's), and p made again with them (DvHostFfn.cache_bytes). Returns the
 * part to keep: the cached one, or p when there is no cache (none asked,
 * nothing left, a module of an older ABI), or p made again without a
 * cache when the cached one failed (logged; NULL if that fails too). The
 * old part is freed before the new one is made: both would not fit. */
static DvPart *moe_cache_part(const DvBackendOps *ops, DvDevice *gd, const Config *cfg,
                              const TransformerWeights *w, const DeviceSetupOptions *o,
                              const DvPartSpec *gs, DvPart *p, DvHostFfn *ffn, int ctx_len,
                              size_t *cache_bytes, const char **status) {
    *cache_bytes = 0;
    *status = NULL;
    if (o->moe_cache_mib == 0) return p;
    /* Every way out without a cache sets *status to why (/v1/config). */
    static char refused[400];
    if (ops->abi < DV_ABI_HOST_FFN_CACHE) {
        printf("[moe-split] --moe-cache-mib: the %s module predates the cache (backend ABI %u); "
               "no cache\n", ops->name, ops->abi);
        snprintf(refused, sizeof(refused), "refused (the %s module predates it)", ops->name);
        *status = refused;
        return p;
    }
    /* The part exists: the free room now is what is left past it (its
     * weights, step buffers and KV are allocated). */
    double room = (double)device_room(ops, gd) * MOE_SPLIT_ROOM;
    double asked = o->moe_cache_mib < 0 ? PLACEMENT_CACHE_AUTO : (double)o->moe_cache_mib * 1048576;
    double bytes = placement_cache_bytes(room, 0, 0, gs->n_slots, ctx_len, asked);
    if (bytes <= 0 && asked > 0 && asked < PLACEMENT_CACHE_MIN) {
        printf("[moe-split] --moe-cache-mib %ld: below the %.0f MiB minimum; no cache\n",
               o->moe_cache_mib, PLACEMENT_CACHE_MIN / 1048576);
        snprintf(refused, sizeof(refused), "refused (below the %.0f MiB minimum)",
                 PLACEMENT_CACHE_MIN / 1048576);
        *status = refused;
        return p;
    }
    if (bytes <= 0) {
        printf("[moe-split] --moe-cache-mib: no room left for a cache (%.0f MB free beside the "
               "part)\n", room / 1e6);
        snprintf(refused, sizeof(refused), "refused (no room on the device beside the part)");
        *status = refused;
        return p;
    }
    size_t used = 0;
    const char *why = NULL;
    /* A module whose cache has the host's bits (row 5-245, CUDA's) says so
     * (cache_exact), and why when it made none (cache_why). One that runs
     * it on its own kernels (Vulkan's) writes neither: its bits depend on
     * history. */
    int exact = 0;
    ffn->cache_bytes = (size_t)bytes;
    ffn->cache_used = &used;
    ffn->cache_why = &why;
    ffn->cache_exact = &exact;
    char err[256] = "";
    ops->part_free(p);
    DvPart *c = ops->part_create(gd, cfg, w, gs, err, sizeof(err));
    ffn->cache_used = NULL;
    ffn->cache_why = NULL;
    ffn->cache_exact = NULL;
    if (!c) {
        fprintf(stderr, "Warning: [moe-split] the part with a %.0f MB expert cache failed (%s); "
                "without one\n", bytes / 1e6, err);
        snprintf(refused, sizeof(refused), "refused (the part with it failed: %s)", err);
        *status = refused;
        ffn->cache_bytes = 0;
        c = ops->part_create(gd, cfg, w, gs, err, sizeof(err));
        return c;
    }
    if (used == 0) {
        snprintf(refused, sizeof(refused), "refused (%s)", why ? why : "the module made none");
        *status = refused;
        printf("[moe-split] --moe-cache-mib: no cache of hot experts on %s: %s\n",
               ops->device_name(gd), why ? why : "the module made none");
        return c;
    }
    *status = exact ? "exact"
                    : "[KNOWN] row 5-250: its experts run on the GPU's own kernels, so results "
                      "depend on which experts were cached (the conversation's history)";
    printf("[moe-split] a cache of hot experts: %.0f MB on %s (--moe-cache-mib %s)%s\n",
           (double)used / 1e6, ops->device_name(gd), o->moe_cache_mib < 0 ? "auto" : "set",
           exact ? "; results are the uncached split's"
                 : "; [KNOWN] row 5-250: its results depend on which experts were cached");
    *cache_bytes = used;
    return c;
}

/* The MoE split's two-group decision for this host shape from the
 * placement cache (DvHostFfn.groups_rows; unless --placement-reprobe):
 * h's groups_rows is set when an entry exists, so the part skips its
 * probe. Returns the key (0: no cache directory). */
static uint64_t moe_groups_cached(HostFfn *h, const DvBackendOps *ops, DvDevice *gd,
                                  const Config *cfg, const DeviceSetupOptions *o) {
    char dir[1024];
    if (o->model_id == 0 || placement_cache_dir(dir, sizeof(dir)) != 0) return 0;
    uint64_t key = fit_key(ops, gd, o, cfg->n_layers, h->ffn.expert_get != NULL, h->layers);
    int rows = -1;
    if (!o->reprobe && placement_moe_load(dir, key, &rows)) {
        h->groups_rows = rows;
        printf("[moe-split] two row groups from the cache (%s/%016llx; --placement-reprobe "
               "measures again): up to %d rows%s\n", dir, (unsigned long long)key, rows,
               rows ? "" : " (never)");
    }
    return key;
}

/* Saves what the part used (h->groups_rows) under key. */
static void moe_groups_save(const HostFfn *h, uint64_t key) {
    char dir[1024];
    if (!key || h->groups_rows < 0 || placement_cache_dir(dir, sizeof(dir)) != 0) return;
    if (placement_moe_save(dir, key, h->groups_rows) != 0)
        fprintf(stderr, "Warning: [moe-split] could not cache the two-group decision in %s\n",
                dir);
}

/* The MoE split's step rows when --parallel-batch is not given: up to the
 * row count where prompt steps start streaming experts to the device
 * (placement_split_rows), with a line saying so. streamed: --expert-stream,
 * under which prompt steps never stream. */
static void moe_split_rows(ApiContext *ctx, const DeviceSetupOptions *o, int streamed) {
    const HostFfn *h = &ctx->moe_split;
    int l = 0;
    while (l < h->cfg->n_layers && !h->layers[l]) l++;
    const int mx = l < h->cfg->n_layers && h->w->expert_w13_quant_per_layer &&
                   h->w->expert_w13_quant_per_layer[l] == GGUF_TYPE_MXFP4;
    const int model_rows = dv_stream_rows_fixed(h->mc->num_experts, h->mc->num_experts_per_tok,
                                                mx, 0);
    const int basis = placement_split_basis(h->stream_rows, h->stream_asked != DV_STREAM_FIXED,
                                            model_rows);
    const int rows = placement_split_rows(basis, o->slots);
    ctx->moe_pass_basis = basis;
    ctx->server_config.parallel_batch = rows;
    if (ctx->moe_split.stream_rows > 0)
        printf("[moe-split] steps of up to %d rows (prompt steps stream from %d rows; "
               "--parallel-batch sets it)\n", rows, ctx->moe_split.stream_rows);
    else
        printf("[moe-split] steps of up to %d rows (prompt steps never stream%s; "
               "--parallel-batch sets it)\n", rows, streamed ? ": --expert-stream" : "");
}

/* The MoE split's [GPU] line, once ctx holds the part: the device's bytes
 * and the experts of the final host layer set (the one-row probe may have
 * changed it), with where they are read from. */
static void moe_split_log(const ApiContext *ctx, const Config *cfg, const TransformerWeights *w,
                          const MoEConfig *mc) {
    const int n = cfg->n_layers;
    double host = 0;
    for (int l = 0; l < n; l++)
        if (ctx->moe_split.layers[l]) host += expert_bytes(cfg, w, mc, l);
    printf("[GPU] %s: the model on the device (%.2f GB) but the routed experts of %d of %d "
           "layers, which run on the CPU from %s (%.2f GB; the MoE split)\n",
           ctx->gpu_name, (double)ctx->gpu_ops->part_memory(ctx->gpu_part) / 1e9,
           ctx->moe_split_n, n,
           moe_stream_cache(w) ? "the expert cache (--expert-stream)" : "the mapped file",
           host / 1e9);
    if (ctx->moe_split.shared_used > 0)
        printf("[moe-split] the shared experts of %d of those layers run on the GPU, with the "
               "CPU's arithmetic (results are the CPU's)\n", ctx->moe_split.shared_used);
}

/* The MoE split (ROADMAP 5.4, docs/design/moe-split.md): one GPU part
 * holding every layer, the routed experts of the first `cpu` layers left
 * to the host (ctx->moe_split runs them on the SIMD pool from the GPU
 * part's thread). The context shrinks until the KV of every request fits
 * beside what the GPU holds. With `grow` (auto chose cpu from an estimate
 * of the device's bytes) a part that does not fit moves the experts of
 * n_layers / 8 more layers to the host and tries again. Returns 0, or -1
 * with the reason printed and nothing left open (gd closed).
 * shortcut: 126 lines, past the 100-line limit; split the fit-and-grow loop
 * into its own function when this function next grows. */
static int moe_split_setup(ApiContext *ctx, const DvBackendOps *ops, DvDevice *gd, Config *cfg,
                           const TransformerWeights *w, const MoEConfig *mc, ThreadPool *tp,
                           int max_seq, const DeviceSetupOptions *o, int cpu, int grow,
                           const unsigned char *mask) {
    int n = cfg->n_layers, ctx_len = 0;
    uint64_t gkey = 0;   /* the two-group decision's cache key (moe_groups_cached) */
    /* Without --parallel-batch the part takes steps of up to
     * PLACEMENT_SPLIT_ROWS_MAX rows, and the server's step rows are set
     * below from where its prompt steps start to stream. */
    int rows = o->rows_given ? o->rows : PLACEMENT_SPLIT_ROWS_MAX;
    if (rows < o->slots) rows = o->slots;
    size_t dev = device_room(ops, gd), per_pos = ops->kv_bytes_per_pos(gd, cfg, mc, 0, n);
    DvPart *p = NULL;
    char err[256] = "";
    const int attention = device_attention(o), paged = device_paged(ops, mc, o);
    int blocks = 0;
    double fixed = moe_split_fixed(ops, gd, cfg, w, mc, tp, rows, attention, err, sizeof(err));
    if (fixed <= 0) {
        fprintf(stderr, "Error: --device %s (%s): the MoE split's part: %s\n", o->device,
                ops->device_name(gd), err);
        ops->close(gd);
        return -1;
    }
    /* auto with a device that runs experts: as many layers' experts on it
     * as fit beside the part's own bytes and 1024 positions a request. */
    if (cpu < 0) {
        cpu = moe_split_fit(ops, gd, cfg, w, mc, o->slots, max_seq < 1024 ? max_seq : 1024, fixed);
        if (cpu >= n)
            printf("[placement] auto: %s does not hold the MoE model whole: the MoE split, every "
                   "layer's routed experts on the CPU\n", ops->device_name(gd));
        else
            printf("[placement] auto: %s does not hold the MoE model whole: the MoE split, the "
                   "routed experts of the first %d layers on the CPU\n", ops->device_name(gd), cpu);
    }
    for (;;) {
        if ((mask ? host_ffn_init_mask(&ctx->moe_split, cfg, w, mc, tp, rows, mask)
                  : host_ffn_init(&ctx->moe_split, cfg, w, mc, tp, rows, cpu)) != 0) {
            snprintf(err, sizeof(err), "out of memory for the MoE split's scratch");
            break;
        }
        ctx->moe_split_n = host_ffn_count(&ctx->moe_split);
        gkey = moe_groups_cached(&ctx->moe_split, ops, gd, cfg, o);
        double weights = fixed;
        for (int l = 0; l < n; l++)
            if (!ctx->moe_split.layers[l]) weights += expert_dev_bytes(cfg, w, mc, l);
        /* --ctx-size given: the whole of it or no fit (auto then moves
         * more layers' experts to the host). */
        const int least = o->ctx_given ? max_seq : 256;
        const double room = (double)dev * MOE_SPLIT_ROOM;
        ctx_len = placement_fit_positions(room, weights, (double)per_pos, o->slots, max_seq,
                                          least);
        /* Paged: the contiguous part's reservation (o->slots x ctx_len) first, as
         * gpu_kv_plan; the whole context when it still fits beside it, the blocks what the
         * room leaves. */
        const long long kv_least = (long long)o->slots * ctx_len;
        if (paged && ctx_len > 0 && ctx_len < max_seq &&
            weights + (double)(kv_least > max_seq ? kv_least : max_seq) * per_pos <= room)
            ctx_len = max_seq;
        blocks = paged && ctx_len > 0 ? kv_blocks_for((size_t)room, (size_t)weights, per_pos,
                                                      o->slots, ctx_len, kv_least) : 0;
        if (ctx_len > 0) {
            DvPartSpec gs = { 0, n, o->slots, ctx_len, rows, mc, &ctx->moe_split.ffn,
                              dv_spec_attention(ops, attention), NULL, blocks, 0 };
            p = ops->part_create(gd, cfg, w, &gs, err, sizeof(err));
        } else {
            snprintf(err, sizeof(err), "the model less the experts of %d layer%s, with its step "
                     "buffers (%.2f GB), and the KV of %d request%s of %d positions need more "
                     "than the %.2f GB the device has free",
                     ctx->moe_split_n, ctx->moe_split_n == 1 ? "" : "s", weights / 1e9, o->slots,
                     o->slots == 1 ? "" : "s", least < max_seq ? least : max_seq,
                     (double)dev * MOE_SPLIT_ROOM / 1e9);
        }
        if (p) break;
        host_ffn_free(&ctx->moe_split);
        ctx->moe_split_n = 0;
        if (!grow || cpu >= n) break;
        cpu += n / 8 > 0 ? n / 8 : 1;
        printf("[placement] auto: the MoE split did not fit (%s); the experts of the first %d "
               "layers on the CPU\n", err, cpu < n ? cpu : n);
    }
    if (!p) {
        fprintf(stderr, "Error: --device %s (%s): %s; use a larger --n-cpu-moe (or --cpu-moe) or "
                "a smaller --parallel\n", o->device, ops->device_name(gd), err);
        ops->close(gd);
        return -1;
    }
    DvPartSpec gs = { 0, n, o->slots, ctx_len, rows, mc, &ctx->moe_split.ffn,
                      dv_spec_attention(ops, attention), NULL, blocks, 0 };
    /* auto's fitted split with GPU expert layers, one request a slot: the
     * shape with every layer's experts on the host instead, if faster. */
    if (grow && !mask && ctx->moe_split_n < n && o->slots <= MOE_HOST_ALL_SLOTS &&
        o->moe_cache_mib == 0) {
        const MoeHostFit fit = { (double)dev * MOE_SPLIT_ROOM, fixed, (double)per_pos, max_seq };
        p = moe_host_all_if_faster(ctx, ops, gd, cfg, w, mc, tp, &gs, p, &fit, &cpu, o, &gkey);
        ctx_len = gs.max_seq;
    }
    if (!p) {
        fprintf(stderr, "Error: --device %s (%s): the MoE split's part could not be made "
                "again after the one-row probe\n", o->device, ops->device_name(gd));
        host_ffn_free(&ctx->moe_split);
        ctx->moe_split_n = 0;
        ops->close(gd);
        return -1;
    }
    p = moe_cache_part(ops, gd, cfg, w, o, &gs, p, &ctx->moe_split.ffn, ctx_len,
                       &ctx->moe_cache_bytes, &ctx->moe_cache_status);
    if (!p) {
        fprintf(stderr, "Error: --device %s (%s): the MoE split's part could not be made again "
                "after its cache failed\n", o->device, ops->device_name(gd));
        host_ffn_free(&ctx->moe_split);
        ctx->moe_split_n = 0;
        ops->close(gd);
        return -1;
    }
    register_part(ctx, ops, gd, &gs, p);
    moe_groups_save(&ctx->moe_split, gkey);
    /* cpu0's busy time starts with the first request: the probes above ran
     * host experts, and the GPU side resets its own counter after them
     * (review w8-place-3, F20). */
    atomic_store(&ctx->moe_split.busy_ns, 0);
    if (!o->rows_given) moe_split_rows(ctx, o, moe_stream_cache(w) != NULL);
    if (ctx_len < cfg->seq_len) cfg->seq_len = ctx_len;
    if (ctx->server_config.max_tokens_limit > ctx_len)
        ctx->server_config.max_tokens_limit = ctx_len;
    ctx->placement = "single";
    ctx->gpu_ops = ops;
    ctx->gpu_dev = gd;
    ctx->gpu_part = p;
    ctx->gpu_name = ops->device_name(gd);
    ctx->gpu_layers = n;
    if (o->gpu_attention && strcmp(o->gpu_attention, "gqa") == 0 &&
        ops->set_attention(p, DV_ATTN_GQA) != 0)
        fprintf(stderr, "Warning: --gpu-attention gqa needs at most 8 query heads per KV head; "
                "using head\n");
    moe_split_log(ctx, cfg, w, mc);
    if (ctx_len < max_seq)
        printf("[GPU] context per request %d tokens (device memory free %.1f GB for %d "
               "request%s)\n", ctx_len, (double)dev / 1e9, o->slots, o->slots == 1 ? "" : "s");
    if (device_ctx_cut(o, "GPU's memory", ctx_len, max_seq) != 0) {
        device_teardown(ctx);
        return -1;
    }
    return 0;
}

/* Why the MoE split cannot run this model on gd, or NULL. */
static const char *moe_split_why(const DvBackendOps *ops, DvDevice *gd, const Config *cfg,
                                 const TransformerWeights *w, const MoEConfig *mc) {
    const char *why = host_ffn_model_ok(w, mc);
    if (!why)
        why = dv_op_has(ops, host_ffn_supported)
                  ? ops->host_ffn_supported(gd, cfg, w, mc)
                  : "the module predates the MoE split (no host_ffn_supported op)";
    return why;
}

/* --override-tensor's layers into mask[0..n_layers): 1 when the split
 * takes the start (the overrides send some layer's experts to the CPU), 0
 * when they send none (no split; the overrides keep every tensor on the
 * device), -1 refused (printed). why: moe_split_wanted's reason the
 * split cannot run, or NULL. */
static int override_mask(const DvBackendOps *ops, DvDevice *gd, const Config *cfg,
                         const TransformerWeights *w, const MoEConfig *mc,
                         const DeviceSetupOptions *o, const char *why, unsigned char *mask) {
    char err[512] = "the model is not a GGUF file: --override-tensor matches GGUF tensor names";
    int n = !o->gguf_hdr ? -1
          : tensor_override_cpu_experts(o->override_tensor, o->n_override_tensor, o->gguf_hdr,
                                        cfg->n_layers, mask, err, sizeof(err));
    if (n < 0 || (n > 0 && why)) {
        fprintf(stderr, "Error: --device %s (%s): %s\n", o->device, ops->device_name(gd),
                n < 0 ? err : why);
        return -1;
    }
    if (n == 0) return 0;
    int gpu_experts = 0;
    for (int l = 0; l < cfg->n_layers; l++) gpu_experts |= !mask[l] && moe_layer_is_moe(mc, l);
    const char *no = gpu_experts ? ops->supported(gd, cfg, w, mc) : NULL;
    if (no) {
        fprintf(stderr, "Error: --device %s (%s): --override-tensor leaves experts on the device, "
                "which cannot run them (%s); send every layer's experts to the CPU\n", o->device,
                ops->device_name(gd), no);
        return -1;
    }
    printf("[placement] --override-tensor: the routed experts of %d layer%s on the CPU\n", n,
           n == 1 ? "" : "s");
    return 1;
}

/* Whether this start takes the MoE split, and with how many leading MoE
 * layers' experts on the CPU (*cpu; CPU_MOE_ALL: every one; -1: auto, the
 * fit in moe_split_setup decides): --cpu-moe or
 * --n-cpu-moe asks for it; auto (no --gpu-layers, --placement auto) takes
 * it for a MoE model the GPU does not hold whole when the backend runs a
 * MoE layer's FFN on the host. 1: split, 0: not, -1: refused (printed). */
static int moe_split_wanted(const DvBackendOps *ops, DvDevice *gd, const Config *cfg,
                            const TransformerWeights *w, const MoEConfig *mc, int max_seq,
                            const DeviceSetupOptions *o, int *cpu) {
    const char *why = moe_split_why(ops, gd, cfg, w, mc);
    int is_auto = !o->placement || strcmp(o->placement, "auto") == 0;
    /* --n-cpu-moe 0, or N short of the first MoE layer, leaves every
     * expert on the GPU: no split, as llama.cpp. */
    int any = 0;
    for (int l = 0; o->cpu_moe != CPU_MOE_UNSET && l < o->cpu_moe && l < cfg->n_layers; l++)
        any |= moe_layer_is_moe(mc, l);
    if (o->cpu_moe != CPU_MOE_UNSET && !any) return 0;
    if (o->cpu_moe != CPU_MOE_UNSET) {
        if (why) {
            fprintf(stderr, "Error: --device %s (%s): --cpu-moe: %s\n", o->device,
                    ops->device_name(gd), why);
            return -1;
        }
        if (o->placement && strcmp(o->placement, "auto") != 0 &&
            strcmp(o->placement, "single") != 0) {
            fprintf(stderr, "Error: --cpu-moe runs the model as one GPU part; --placement %s does "
                    "not apply\n", o->placement);
            return -1;
        }
        *cpu = o->cpu_moe;
        /* --n-cpu-moe N short of every layer keeps the other experts on the
         * GPU: the device must run them. */
        int all = 1;
        for (int l = o->cpu_moe; l < cfg->n_layers && all; l++) all = !moe_layer_is_moe(mc, l);
        if (!all && ops->supported(gd, cfg, w, mc)) {
            fprintf(stderr, "Error: --device %s (%s): --n-cpu-moe %d leaves experts on the device, "
                    "which cannot run them (%s); use --cpu-moe\n", o->device, ops->device_name(gd),
                    o->cpu_moe, ops->supported(gd, cfg, w, mc));
            return -1;
        }
        return 1;
    }
    if (why || !is_auto || o->gpu_layers != GPU_LAYERS_UNSET) return 0;
    /* auto: the split when the model with 256 positions per request of KV
     * does not fit whole (as choose_mode's test), or when the device runs
     * no experts at all. */
    const GpuPartSize ps = { 0, cfg->n_layers, max_seq < 256 ? max_seq : 256, o->rows,
                             file_bytes(o->model_path), device_attention(o), o->slots, NULL };
    if (!ops->supported(gd, cfg, w, mc) &&
        gpu_layers_fit(ops, gd, cfg, w, mc, ps, o->slots) >= cfg->n_layers)
        return 0;
    /* A device that runs experts: moe_split_setup fits the count (-1). */
    *cpu = ops->supported(gd, cfg, w, mc) ? CPU_MOE_ALL : -1;
    if (*cpu == CPU_MOE_ALL)
        printf("[placement] auto: %s does not hold the MoE model whole: the MoE split, every "
               "layer's routed experts on the CPU\n", ops->device_name(gd));
    return 1;
}

/* auto's layer count for a split, or 0 for the CPU alone: from the
 * placement cache (the split's key: fit_key's fields with the GPU's layer
 * bound in gpu_layers) unless --placement-reprobe, else plan_split, whose
 * result split_pipeline saves with the pipeline decision (the CPU alone
 * and one request are saved here: no pipeline follows). A cached count
 * above what fits now (less free memory) is not used. */
static int split_cached(PartPlan *pp, const DvBackendOps *cpu, const Config *cfg,
                        const TransformerWeights *w, const DeviceSetupOptions *o) {
    char dir[1024];
    PlacementSplit e;
    int have_dir = o->model_id != 0 && placement_cache_dir(dir, sizeof(dir)) == 0;
    /* The VRAM bound is in the key: another bound, another split. */
    if (have_dir) pp->split_key = fit_key(pp->ops, pp->gd, o, pp->gl, 1, NULL);
    if (have_dir && !o->reprobe &&
        placement_split_load(dir, pp->split_key, cfg->n_layers, &e) &&
        e.gpu_layers <= pp->gl) {
        printf("[placement] auto: the split from the cache (%s/%016llx; --placement-reprobe "
               "measures again): %d layers on the GPU%s\n", dir, (unsigned long long)pp->split_key,
               e.gpu_layers, e.gpu_layers ? "" : " (the CPU alone)");
        pp->pipe_cached = e.pipe_min;
        return e.gpu_layers;
    }
    int g = plan_split(pp, cpu, cfg, w, o->rows < 16 ? o->rows : 16, o->slots);
    PlacementSplit one = { g, 0 };
    if (pp->split_key && (o->slots <= 1 || g == 0) && g < cfg->n_layers &&
        placement_split_save(dir, pp->split_key, &one) != 0)
        fprintf(stderr, "Warning: [placement] auto: could not write the split to %s\n", dir);
    return g;
}

static int device_place(ApiContext *ctx, Config *cfg, const TransformerWeights *w,
                        const MoEConfig *mc, ThreadPool *tp, int max_seq,
                        const DeviceSetupOptions *o) {
    /* The batch core the parts run in has no remote ranges; the server
     * would keep the GPU's copy unused and run the sequential path. */
    if (dist_plan_active()) {
        fprintf(stderr, "Error: --device %s cannot be combined with --remote-layers yet\n", o->device);
        return -1;
    }
    /* A device list: layers over several devices (ROADMAP 5.6). */
    if (strchr(o->device, ',')) {
        return device_setup_multi(ctx, cfg, w, mc, tp, max_seq, o) != 0 ? -1 : 0;
    }
    if (o->layer_list_n > 1) {
        fprintf(stderr, "Error: --gpu-layers %s: a list of counts needs a --device list\n", o->layer_list_str);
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
    if (o->cpu_moe != CPU_MOE_UNSET && (cfg->is_encoder || !(mc && mc->is_moe))) {
        fprintf(stderr, "Error: --cpu-moe and --n-cpu-moe: not a routed-expert (MoE) model\n");
        return -1;
    }
    /* -ngl 99 -ot exps=CPU (llama.cpp's recipe): a count of every layer or
     * more is the split's own shape; fewer would leave layers off the GPU. */
    if ((o->cpu_moe != CPU_MOE_UNSET || o->n_override_tensor > 0) && o->gpu_layers >= 0 &&
        o->gpu_layers < cfg->n_layers) {
        fprintf(stderr, "Error: --cpu-moe, --n-cpu-moe and --override-tensor keep every layer's "
                "attention on the GPU; --gpu-layers %d is fewer than the model's %d layers (give "
                "%d or more, or drop it)\n", o->gpu_layers, cfg->n_layers, cfg->n_layers);
        return -1;
    }
    if (o->moe_cache_mib != 0 && (cfg->is_encoder || !(mc && mc->is_moe))) {
        fprintf(stderr, "Error: --moe-cache-mib caches the MoE split's experts: not a "
                "routed-expert (MoE) model\n");
        return -1;
    }
    if (o->n_override_tensor > 0 && (cfg->is_encoder || !(mc && mc->is_moe) ||
                                     dv_op_has(ops, prefill_begin))) {
        fprintf(stderr, "Error: --override-tensor moves a MoE model's routed experts to the CPU "
                "beside a GPU --device: %s\n", dv_op_has(ops, prefill_begin)
                ? "this --device runs prompt chunks only" : "not a routed-expert (MoE) model; use "
                "--gpu-layers for a split by layers");
        return -1;
    }
    if (o->cpu_moe != CPU_MOE_UNSET && dv_op_has(ops, prefill_begin)) {
        fprintf(stderr, "Error: --cpu-moe and --n-cpu-moe need a GPU --device; --device %s runs "
                "prompt chunks only\n", o->device);
        return -1;
    }
    if (cfg->is_encoder) return encoder_setup(ctx, ops, index, cfg, w, tp, o);
    /* --expert-stream: the GPU serves beside the streamed experts only as
     * the MoE split, whose host layers read them through the cache. */
    const int streamed = moe_stream_cache(w) != NULL;
    if (streamed && dv_op_has(ops, prefill_begin)) {
        fprintf(stderr, "Error: --expert-stream needs a GPU --device for the MoE split; "
                "--device %s runs prompt chunks only\n", o->device);
        return -1;
    }
    if (dv_op_has(ops, prefill_begin) && dv_op_has(ops, prefill_end))
        return prefill_setup(ctx, ops, device_index(ops, o->device, index), cfg, w, mc, tp, max_seq,
                             o);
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

    /* Step 0: a MoE model may take the MoE split (its experts on the CPU),
     * which one GPU part runs; a backend that runs no experts (CUDA)
     * refuses the model whole but takes the split. */
    if (mc && mc->is_moe) {
        DvDevice *gd = ops->open(index, err, sizeof(err));
        if (!gd) {
            fprintf(stderr, "Error: --device %s: %s\n", o->device, err);
            return -1;
        }
        int cpu_moe = 0, split;
        unsigned char *mask = NULL;
        if (o->n_override_tensor > 0) {
            mask = (unsigned char *)calloc((size_t)n_layers, 1);
            const char *why = moe_split_why(ops, gd, cfg, w, mc);
            split = !mask ? -1 : override_mask(ops, gd, cfg, w, mc, o, why, mask);
        } else {
            split = moe_split_wanted(ops, gd, cfg, w, mc, max_seq, o, &cpu_moe);
        }
        int rc = 0;
        if (split > 0)
            rc = moe_split_setup(ctx, ops, gd, cfg, w, mc, tp, max_seq, o, cpu_moe,
                                 o->cpu_moe == CPU_MOE_UNSET && !mask, mask);
        else
            ops->close(gd);
        free(mask);
        if (split != 0) return split < 0 ? -1 : rc;
        if (streamed) {
            fprintf(stderr, "Error: --expert-stream with --device %s runs the MoE split only, "
                    "and this start is not one (the GPU would hold every expert); add "
                    "--cpu-moe or drop --expert-stream\n", o->device);
            return -1;
        }
        if (o->moe_cache_mib != 0) {
            printf("[moe-split] --moe-cache-mib: no MoE split (the GPU holds every expert): no "
                   "expert cache\n");
            ctx->moe_cache_status = "refused (no MoE split: the GPU holds every expert)";
        }
    }

    /* Step 1: open the GPU and check it can run the model; choose the mode
     * (auto may shrink gl to what fits); open the CPU when a mode needs it. */
    const DvBackendOps *cpu = dv_backend_cpu();
    PartPlan pp;
    memset(&pp, 0, sizeof(pp));
    pp.ops = ops;
    pp.gl = gl;
    pp.mc = mc;
    pp.w = w;
    pp.pipe_cached = -1;
    pp.attention = dv_spec_attention(ops, device_attention(o));
    pp.paged = device_paged(ops, mc, o);
    pp.gd = open_checked(ops, index, cfg, w, mc, o->device);
    if (!pp.gd) return -1;
    const char *mode = choose_mode(o, cfg, max_seq, &pp);
    pp.data = strcmp(mode, "data") == 0;
    if (pp.gl == 0) {   /* choose_mode said why */
        ops->close(pp.gd);
        return 0;
    }
    if (pp.gl < n_layers || pp.data || pp.auto_fit) {
        cpu_backend_set_pool(tp);
        /* auto with a model the GPU holds whole only compares the CPU's
         * copy with the GPU's: a model the CPU parts cannot run (MLA,
         * recurrent layers) goes to the GPU alone. */
        const char *why = pp.auto_fit && !pp.data && pp.gl == n_layers ? cpu->supported(NULL, cfg, w, mc) : NULL;
        if (why) {
            pp.auto_fit = 0;
            printf("[placement] auto: the GPU alone (the CPU's parts cannot run this model: %s)\n", why);
        } else {
            pp.cd = open_checked(cpu, 0, cfg, w, mc, o->device);
            if (!pp.cd) {
                ops->close(pp.gd);
                return -1;
            }
        }
    }
    int is_auto = !o->placement || strcmp(o->placement, "auto") == 0;
    if (pp.gl < n_layers && is_auto && o->gpu_layers == GPU_LAYERS_UNSET)
        pp.gl = split_cached(&pp, cpu, cfg, w, o);
    ctx->auto_mode = pp.pred_mode;
    ctx->auto_pred_step = pp.pred_step;
    if (pp.gl == 0) {   /* auto's split lost to the CPU alone (plan_split) */
        if (pp.cd) cpu->close(pp.cd);
        ops->close(pp.gd);
        return 0;
    }
    pp.auto_pipe = is_auto && pp.gl < n_layers;
    ctx->placement = mode;
    return build_parts(ctx, cfg, w, mc, max_seq, o, pp) != 0 ? -1 : 0;
}

/* What every part applies of DvStep.extras (row 5-93) into
 * ctx->part_extras[] and ctx->extras, the reason for a feature some part
 * lacks into ctx->extras_why[]. A model whose parts do not all apply LoRA
 * refuses adapters (a run-time load too); one given at startup is an
 * error. */
static int extras_check(ApiContext *ctx, const DeviceSetupOptions *o) {
    ctx->extras = DV_STEP_LORA | DV_STEP_STEER;
    ctx->extras_why[0] = ctx->extras_why[1] = NULL;
    /* The prefill device's chunks take neither, and an encoder on the
     * device has no part to apply them. */
    if (ctx->prefill_part) {
        ctx->extras = 0;
        ctx->extras_why[0] = "LoRA adapters are not on the prefill device; this server runs "
                             "prompt chunks with --device";
        ctx->extras_why[1] = "steering is not on the prefill device";
    }
    if (ctx->enc_dev.enc) {
        ctx->extras = 0;
        ctx->extras_why[0] = "LoRA adapters do not apply to an encoder model";
        ctx->extras_why[1] = "steering does not apply to an encoder model";
    }
    for (int i = 0; i < ctx->n_parts; i++) {
        const char *why[2];
        const unsigned e = dv_part_step_extras(ctx->part_ops[i], ctx->parts[i], why);
        ctx->part_extras[i] = e;
        for (int f = 0; f < 2; f++)
            if (!(e & (1u << f)) && !ctx->extras_why[f]) ctx->extras_why[f] = why[f];
        ctx->extras &= e;
    }
    if (ctx->extras & DV_STEP_LORA) return 0;
    if (lora_registry_count(&ctx->loras) > 0) {
        fprintf(stderr, "Error: --device %s: --lora: %s\n", o->device, ctx->extras_why[0]);
        return -1;
    }
    lora_registry_refuse(&ctx->loras, ctx->extras_why[0]);
    return 0;
}

int device_setup(ApiContext *ctx, Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                 ThreadPool *tp, int max_seq, const DeviceSetupOptions *o) {
    ctx->draft_room = 0;
    ctx->draft_part = 0;
    if (device_place(ctx, cfg, w, mc, tp, max_seq, o) != 0) return -1;
    draft_placed(ctx);
    return extras_check(ctx, o);
}

/* Free RAM less the CPU's share of the run (device_fit_budget). */
static uint64_t ram_room(const Config *cfg, const MoEConfig *mc, int cpu_layers, int slots, int ctx,
                         int rows) {
    long long ram = free_ram();
    Config c = *cfg;
    c.n_layers = cpu_layers;
    double need = (double)slots * ctx * (double)kv_strategy_bytes_per_token(&c, mc) +
                  (double)rows * cfg->vocab_size * 4.0 + (double)FIT_SCRATCH_BYTES;
    double room = (double)ram * 0.9 - need;
    return ram > 0 && room > 0 ? (uint64_t)room : 0;
}

int device_fit_budget(const char *device, const Config *cfg, const MoEConfig *mc, int slots,
                      int ctx, int rows, int gpu_layers, uint64_t budget[2], int *n_dev,
                      int *gpu_from) {
    int n = cfg->n_layers;
    budget[0] = budget[1] = 0;
    *n_dev = 1;
    *gpu_from = -1;
    if (!device || strcmp(device, "cpu") == 0) {
        budget[0] = ram_room(cfg, mc, n, slots, ctx, rows);
        return 0;
    }
    if (strchr(device, ',')) {
        fprintf(stderr, "Error: --fit auto with a --device list: not yet; quantize for one device "
                "(--device <one>) or give --fit a size\n");
        return -1;
    }
    char name[32], err[512] = "";
    int index;
    parse_device(device, name, sizeof(name), &index);
    const DvBackendOps *ops = dv_backend_load(name, err, sizeof(err));
    DvDevice *d = ops ? ops->open(index, err, sizeof(err)) : NULL;
    if (!d) {
        fprintf(stderr, "Error: --fit auto: --device %s: %s\n", device, err);
        return -1;
    }
    int gl = gpu_layers < 0 || gpu_layers > n ? n : gpu_layers;
    double room = (double)device_room(ops, d) * 0.85 -
                  (double)slots * ctx * (double)ops->kv_bytes_per_pos(d, cfg, mc, n - gl, n) -
                  (double)rows * cfg->vocab_size * 4.0;
    ops->close(d);
    uint64_t gpu = room > 0 ? (uint64_t)room : 0;
    if (gl < n) {
        budget[0] = ram_room(cfg, mc, n - gl, slots, ctx, rows);
        budget[1] = gpu;
        *n_dev = 2;
        *gpu_from = n - gl;
    } else {
        budget[0] = gpu;
    }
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
    /* Then each module's own view: --device vulkan:N, cuda:N, hip:N and
     * openvino:N index these. */
    static const char *const mods[4][2] = { { "vulkan", "Vulkan" }, { "cuda", "CUDA" }, { "hip", "HIP" },
                                            { "openvino", "OpenVINO" } };
    int found = 0;
    for (int m = 0; m < 4; m++) {
        char err[512] = "", buf[4096] = "";
        const DvBackendOps *ops = dv_backend_load(mods[m][0], err, sizeof(err));
        int n = ops ? ops->list(buf, sizeof(buf)) : -1;
        if (n < 0) {
            printf("No %s: %s\n", mods[m][1], ops ? buf : err);
            continue;
        }
        printf("%d %s device%s\n%s", n, mods[m][1], n == 1 ? "" : "s", buf);
        found = 1;
    }
    return found ? 0 : 1;
}
