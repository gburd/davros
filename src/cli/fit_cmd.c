/*
 * cli/fit_cmd.c: see cli/fit_cmd.h.
 *
 * The steps, as docs/design/fit-quantization.md "The mode" lists them:
 *   1. the source (core/src_tensor.h), and a refusal of a quantized one;
 *   2. the budget: --fit <size>, or device_fit_budget (auto);
 *   3. the cache key; a file already in the cache is used as it is;
 *   4. the importance matrix: --fit-imatrix, else measured on the built-in
 *      text (quant/fit_calib.h) by loading the source on the CPU;
 *   5. the sensitivities: --fit-sens and/or the proxy;
 *   6. the plan (the knapsack per device) and the file, renamed into the
 *      cache once complete.
 */
#include "cli/fit_cmd.h"
#include "cli/device_setup.h"
#include "cli/model_load.h"
#include "core/gguf_loader.h"
#include "core/text_file.h"
#include "kv_cache/kv_disk.h"
#include "kv_cache/kv_strategy.h"
#include "memory/mapped_file.h"
#include "quant/fit.h"
#include "quant/fit_calib.h"
#include "quant/fit_measure.h"
#include "quant/fit_proxy.h"
#include "quant/fit_sens.h"
#include "quant/imatrix_collect.h"
#include "quant/quant_mix.h"
#include "quant/trellis_hessian.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_gguf.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _MSC_VER
#include <sys/utime.h>
#define utime _utime
#else
#include <utime.h>
#endif
#include <xtc.h>
#include <xtc_fs.h>

static FitInfo g_info;

/* --fit-cache-mb's default: the fitted files may take this many times the
 * source's bytes. */
#define FIT_CACHE_SOURCES 4

const FitInfo *fit_cmd_info(void) { return &g_info; }

/* ── The cache directory ─────────────────────────────────────────────── */

/* --fit-cache, else $XDG_CACHE_HOME/davros/fit, else ~/.cache/davros/fit,
 * each level created.  0, or -1 when no directory could be made. */
static int cache_dir(const CliArgs *a, char *out, size_t cap) {
    const char *d;
    if (a->fit_cache)
        snprintf(out, cap, "%s", a->fit_cache);
    else if ((d = getenv("XDG_CACHE_HOME")) && *d)
        snprintf(out, cap, "%s/davros/fit", d);
    else if ((d = getenv("HOME")) && *d)
        snprintf(out, cap, "%s/.cache/davros/fit", d);
    else
        return -1;
    char p[1024];
    snprintf(p, sizeof(p), "%s", out);
    for (char *c = p + 1; *c; c++) {
        if (*c != '/') continue;
        *c = '\0';
        (void)xtc_fs_mkdir(p);
        *c = '/';
    }
    (void)xtc_fs_mkdir(p);
    return src_path_is_dir(out) ? 0 : -1;
}

/* A file's content hash (0 for NULL or unreadable). */
static uint64_t file_id(const char *path) {
    if (!path) return 0;
    size_t len = 0;
    char *t = tn_read_text_file(path, (size_t)1 << 30, &len);
    uint64_t h = t ? kv_disk_file_id(t, len, len) : 0;
    free(t);
    return h;
}

static int file_exists(const char *path) {
    xtc_fs_stat_t st = XTC_FS_STAT_INIT;
    return xtc_fs_stat(path, &st) == XTC_OK && !st.is_dir && st.bytes > 0;
}

/* Marks a cache file used now, for the eviction order.  Note that libxtc
 * has no call to set a file's times, hence utime(). */
static void touch(const char *path) { (void)utime(path, NULL); }

/* ── Eviction ────────────────────────────────────────────────────────── */

typedef struct {
    char name[256];
    int64_t bytes, mtime;
} CacheEntry;

static int by_mtime(const void *a, const void *b) {
    const CacheEntry *x = a, *y = b;
    return x->mtime < y->mtime ? -1 : x->mtime > y->mtime;
}

/* Removes the least recently used fitted files of dir until the fitted
 * files there take at most cap bytes; keep (the file this run uses) stays. */
static void evict(const char *dir, const char *keep, uint64_t cap) {
    xtc_fs_dir_t *d = NULL;
    if (xtc_fs_dir_open(dir, &d) != XTC_OK) return;
    CacheEntry *e = NULL;
    int n = 0, room = 0;
    uint64_t total = 0;
    const char *name;
    char path[1400];
    while (xtc_fs_dir_next(d, &name) == XTC_OK && name) {
        size_t len = strlen(name);
        if (strncmp(name, "fit-", 4) != 0 || len < 5 || len >= sizeof(e->name) ||
            strcmp(name + len - 5, ".gguf") != 0)
            continue;
        xtc_fs_stat_t st = XTC_FS_STAT_INIT;
        snprintf(path, sizeof(path), "%s/%s", dir, name);
        if (xtc_fs_stat(path, &st) != XTC_OK || st.is_dir) continue;
        total += (uint64_t)st.bytes;
        if (strcmp(path, keep) == 0) continue;
        if (n == room) {
            room = room ? room * 2 : 16;
            CacheEntry *g = realloc(e, sizeof(*e) * (size_t)room);
            if (!g) break;
            e = g;
        }
        snprintf(e[n].name, sizeof(e[n].name), "%s", name);
        e[n].bytes = st.bytes;
        e[n++].mtime = st.mtime_ns;
    }
    xtc_fs_dir_close(d);
    qsort(e, (size_t)n, sizeof(*e), by_mtime);
    for (int i = 0; i < n && total > cap; i++) {
        snprintf(path, sizeof(path), "%s/%s", dir, e[i].name);
        if (xtc_fs_unlink(path) != XTC_OK) continue;
        total -= (uint64_t)e[i].bytes;
        printf("[fit] evicted %s (%.1f MB; --fit-cache-mb)\n", path, (double)e[i].bytes / 1e6);
    }
    free(e);
}

/* ── The source ──────────────────────────────────────────────────────── */

/* Refuses a source whose weight matrices are already quantized:
 * requantizing compounds the error (the design's step 1). */
static int source_ok(const SrcModel *m, const char *path) {
    const GGUFHeader *h = src_model_header(m);
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        int t = (int)h->tensors[i].type;
        if (h->tensors[i].n_dims >= 2 && t != GGUF_TYPE_F32 && t != GGUF_TYPE_F16 &&
            t != GGUF_TYPE_BF16) {
            fprintf(stderr,
                    "Error: --fit: %s holds %s tensors (%s); --fit quantizes a BF16, F16 "
                    "or F32 source\n",
                    path, gguf_type_name((GGUFType)t), h->tensors[i].name);
            return -1;
        }
    }
    return 0;
}

/* ── The budget ──────────────────────────────────────────────────────── */

/* The budget per device.  Both forms take the same device route: the
 * device is opened (so a bad --device stops the run before any quantizing)
 * and the layer split found (device_fit_budget), so every tensor is priced,
 * and offered types, on the device it will run on.  --fit auto keeps the
 * measured bytes per device; --fit <size> replaces them with its size, which
 * plan_and_write shares between the devices of a split. */
static int budget_of(const CliArgs *a, const SrcModel *m, FitKey *k) {
    int fixed = strcmp(a->fit, "auto") != 0;
    int64_t v = 0;
    if (fixed && fit_parse_size(a->fit, &v) != 0) {
        fprintf(stderr, "Error: --fit %s: a size (6GB, 6000MB, 5.5GiB) or auto\n", a->fit);
        return -1;
    }
    if (!fixed && k->target == FIT_TARGET_DISK) {
        fprintf(stderr, "Error: --fit auto measures RAM or VRAM; with --fit-target disk give a "
                        "size\n");
        return -1;
    }
    Config cfg;
    MoEConfig mc;
    if (config_from_gguf(&cfg, src_model_header(m)) != TN_OK ||
        moe_config_from_gguf(&mc, src_model_header(m)) != TN_OK)
        return -1;
    int ctx = a->ctx_size > 0 ? a->ctx_size : (cfg.seq_len < 4096 ? cfg.seq_len : 4096);
    int slots = a->server_mode && a->parallel > 0 ? a->parallel : 1;
    int gl =
        a->gpu_layers == GPU_LAYERS_ALL || a->gpu_layers == GPU_LAYERS_UNSET ? -1 : a->gpu_layers;
    /* auto with --fit-target vram measures a GPU even without --device; a
     * size needs no measuring, so only a --device opens one. */
    const char *dev = !fixed && k->target == FIT_TARGET_VRAM && !a->device ? "vulkan" : a->device;
    if (device_fit_budget(dev, &cfg, &mc, slots, ctx, args_batch_tokens(a), gl, k->budget,
                          &k->n_devices, &k->gpu_from) != 0)
        return -1;
    int gpu = dev && strcmp(dev, "cpu") != 0;
    if (gpu && k->n_devices == 1) k->gpu_from = FIT_GPU_ALL;
    k->gpu_kind = gpu ? fit_gpu_kind(dev) : FIT_GPU_VULKAN;
    if (fixed) {
        k->budget[0] = (uint64_t)v;
        k->budget[1] = 0;
        snprintf(g_info.budget, sizeof(g_info.budget), "%.2f GB%s", (double)v / 1e9,
                 k->n_devices > 1 ? " (RAM and the GPU's together)" : gpu ? " (the GPU's)" : "");
        return 0;
    }
    if (gpu && k->n_devices == 1) k->target = FIT_TARGET_VRAM;
    snprintf(g_info.budget, sizeof(g_info.budget), "auto: %.2f GB%s%s (%d x %d positions of KV)",
             (double)k->budget[0] / 1e9, k->n_devices > 1 ? " of RAM, " : "",
             k->n_devices > 1 ? "and the GPU's" : "", slots, ctx);
    printf("[fit] budget %s\n", g_info.budget);
    return 0;
}

/* ── The importance matrix ───────────────────────────────────────────── */

/* Measures one on the built-in text, on the CPU, into path. */
static int collect_imatrix(const char *src, const char *path, ThreadPool *tp) {
    LoadedModel lm;
    printf("[fit] measuring an importance matrix on the built-in text\n");
    if (load_gguf_model(&lm, src, false, 512, tp, false) != TN_OK) return -1;
    mapped_file_read_in();   /* nothing after the load is sized from the free memory */
    Tokenizer t;
    memset(&t, 0, sizeof(t));
    const char *text = fit_calib_text();
    size_t len = strlen(text);
    int *toks = malloc(sizeof(int) * (len + 2));
    int rc = -1, n = 0;
    if (toks && tokenizer_load_from_gguf(&t, &lm.gguf_hdr) == TN_OK) {
        int bos = lm.config.bos_token_id >= 0 ? lm.config.bos_token_id : t.bos_token_id;
        if (t.add_bos_token && bos >= 0) toks[n++] = bos;
        int k = tokenizer_encode(&t, text, len, toks + n, (int)len + 1);
        int ctx = (n + k) / 2 < 512 ? (n + k) / 2 : 512;
        ImatCollectOptions o = { ctx, 0, t.add_bos_token ? bos : -1, "davros fit calibration",
                                 NULL };
        ImatSet set;
        if (k > 0 && imatrix_collect(toks, n + k, &o, &lm.gguf_hdr, &lm.config, &lm.weights,
                                     lm.state, &lm.moe_config, tp, NULL, NULL, &set) == TN_OK) {
            /* Through a temp name of its own and a rename, as the fitted
             * file: a killed run or a full disk leaves no partial imatrix
             * under the name later runs read. */
            char tmp[1200];
            int fd = -1;
            snprintf(tmp, sizeof(tmp), "%s.tmp-XXXXXX", path);
            if (xtc_fs_mkstemp(tmp, &fd) == XTC_OK) {
                (void)xtc_fs_close(fd);
                rc = imat_save(&set, tmp) == 0 && xtc_fs_rename(tmp, path) == XTC_OK ? 0 : -1;
                if (rc != 0) (void)xtc_fs_unlink(tmp);
            }
            imat_free(&set);
        }
    }
    tokenizer_free(&t);
    free(toks);
    loaded_model_free(&lm);
    return rc;
}

/* ── Plan summary ────────────────────────────────────────────────────── */

static void summarize(const FitItems *it) {
    int count[64] = { 0 }, tr[5] = { 0 };
    for (int i = 0; i < it->n; i++) {
        int t = it->items[i].type[it->items[i].choice];
        if (qmix_trellis_k(t))
            tr[qmix_trellis_k(t)]++;
        else if (t >= 0 && t < 64)
            count[t]++;
    }
    size_t o = 0;
    g_info.plan[0] = '\0';
    for (int t = 0; t < 64; t++)
        if (count[t] && o < sizeof(g_info.plan))
            o += (size_t)snprintf(g_info.plan + o, sizeof(g_info.plan) - o, "%s%s %d",
                                  o ? ", " : "", gguf_type_name((GGUFType)t), count[t]);
    for (int k = 1; k <= 4; k++)
        if (tr[k] && o < sizeof(g_info.plan))
            o += (size_t)snprintf(g_info.plan + o, sizeof(g_info.plan) - o, "%sTR%d %d",
                                  o ? ", " : "", k, tr[k]);
}

/* ── Calibration for the trellis encoder ─────────────────────────────── */

/* The source loaded with the built-in text's tokens, for block LDLQ. */
typedef struct {
    LoadedModel lm;
    int *toks;
    int loaded;
    TrhSource src;
} FitCalib;

static void fit_calib_free(FitCalib *c) {
    free(c->toks);
    if (c->loaded) loaded_model_free(&c->lm);
    memset(c, 0, sizeof(*c));
}

/* Chunks of 512 tokens of --fit-calib's text the LDLQ measurement takes,
 * as --quantize --calib's default. */
#define FIT_CALIB_CHUNKS 32

/* --fit-calib's text, FIT_CALIB_CHUNKS chunks of 512 tokens (fewer, with a
 * warning, when the text is shorter).  0 with c->src set, or -1 with a
 * message: the caller then fails the fit. */
static int fit_calib_load(FitCalib *c, const char *path, const char *calib, ThreadPool *tp) {
    enum { N_CTX = 512 };
    memset(c, 0, sizeof(*c));
    size_t len = 0;
    char *text = tn_read_text_file(calib, (size_t)64 << 20, &len);
    if (!text) {
        fprintf(stderr, "Error: --fit-calib: cannot read %s (must be 1 B..64 MiB)\n", calib);
        return -1;
    }
    /* A token is rarely more than 16 bytes: no more text than the chunks need. */
    if (len > (size_t)FIT_CALIB_CHUNKS * N_CTX * 16) len = (size_t)FIT_CALIB_CHUNKS * N_CTX * 16;
    int n = -1, bos = -1;
    Tokenizer t;
    memset(&t, 0, sizeof(t));
    if (load_gguf_model(&c->lm, path, false, N_CTX, tp, false) == TN_OK) {
        c->loaded = 1;
        c->toks = malloc(sizeof(int) * (len + 1));
        if (c->toks && tokenizer_load_from_gguf(&t, &c->lm.gguf_hdr) == TN_OK)
            n = tokenizer_encode(&t, text, len, c->toks, (int)len + 1);
        bos = c->lm.config.bos_token_id >= 0 ? c->lm.config.bos_token_id : t.bos_token_id;
    }
    tokenizer_free(&t);
    free(text);
    const int chunks = n / N_CTX < FIT_CALIB_CHUNKS ? n / N_CTX : FIT_CALIB_CHUNKS;
    c->src = (TrhSource){ &c->lm.config, &c->lm.weights, &c->lm.moe_config, c->lm.state, c->toks,
                          N_CTX, chunks, bos };
    if (!c->loaded || chunks < 1 || !trh_supported(&c->src)) {
        fprintf(stderr, "Error: --fit-calib %s: %s\n", calib,
                chunks < 1 ? "fewer than 512 tokens" : "the source cannot be measured (a dense "
                                                       "model on the batched CPU forward only)");
        fit_calib_free(c);
        return -1;
    }
    printf("[fit] trellis tensors by block LDLQ on %d chunks of %d tokens of %s\n",
           c->src.n_chunks, c->src.n_ctx, calib);
    if (chunks < FIT_CALIB_CHUNKS)
        printf("[fit] warning: --fit-calib %s gives %d of %d chunks; on a short text LDLQ can "
               "come out worse than the per-row encoder\n", calib, chunks, FIT_CALIB_CHUNKS);
    return 0;
}

static int plan_has_trellis(const FitItems *it) {
    for (int i = 0; i < it->n; i++)
        if (qmix_trellis_k(it->items[i].type[it->items[i].choice])) return 1;
    return 0;
}

/* Steps 5-6: sensitivities, plan, file. */
typedef struct {
    const char *imat, *out;
    const char *measured; /* a complete --fit-measure file of the source, or NULL */
} FitPaths;

static int plan_and_write(const CliArgs *a, SrcModel *m, const FitKey *k, const FitPaths *fp,
                          FitItems *it, ThreadPool *tp) {
    const char *imat = fp->imat, *out = fp->out;
    ImatSet im;
    memset(&im, 0, sizeof(im));
    int rc = -1;
    double t0 = (double)xtc_clock_mono() / 1e9;
    if (imat && imat_load(&im, imat) != 0) goto done;
    if (fit_proxy_losses(it, m, imat ? &im : NULL, tp) != 0) goto done;
    int n_opt = 0;
    for (int i = 0; i < it->n; i++) n_opt += it->items[i].n_opt;
    printf("[fit] proxy sensitivities of %d tensors, %d options: %.1f s\n", it->n, n_opt,
           (double)xtc_clock_mono() / 1e9 - t0);
    g_info.sensitivity = "proxy";
    if (fp->measured) {
        FitMeasureSet ms;
        int mapped = 0;
        if (fit_measure_load(&ms, fp->measured) == 0) {
            /* The prior against this model's measurement, per role: a
             * check printed for the user, not applied. */
            double ratio[FIT_MEASURE_ROLES];
            const char *role[FIT_MEASURE_ROLES];
            if (fit_measure_prior_check(it, &ms, ratio, role) > 0) {
                printf("[fit] measured KL / prior's estimate, median per role:");
                for (int r = 0; r < FIT_MEASURE_ROLES; r++)
                    if (ratio[r] > 0) printf(" %s %.2g", role[r], ratio[r]);
                printf("\n");
            }
            fit_measure_apply(it, &ms, &mapped);
            fit_measure_set_free(&ms);
        }
        g_info.sensitivity = mapped ? "measured+proxy" : "proxy";
        printf("[fit] %s: %d of %d tensors measured (--fit-measure); the rest from the proxy\n",
               fp->measured, mapped, it->n);
    }
    if (a->fit_sens) {
        int mapped = 0, own = 0;
        if (fit_sens_apply(it, a->fit_sens, &g_info.approximate, &mapped, &own) != 0) goto done;
        /* davros's own files never cover the embedding or the head. */
        g_info.sensitivity = own                  ? "measured+proxy"
                             : mapped == it->n    ? "lookatmyquant"
                                                  : "lookatmyquant+proxy";
        printf("[fit] --fit-sens: %d of %d tensors measured by %s%s%s\n", mapped, it->n,
               own ? "davros --fit-measure" : "LookAtMyQuant",
               g_info.approximate ? " (its codes mapped to the nearest K-quant)" : "",
               mapped < it->n ? "; the rest from the proxy" : "");
    }
    uint64_t budget[2] = { k->budget[0], k->budget[1] };
    if (k->n_devices > 1 && strcmp(a->fit, "auto") != 0 &&
        fit_items_split(it, k->budget[0], budget) != 0)
        goto done;
    if (fit_items_plan(it, budget, k->n_devices) != 0 || fit_items_check(it) != 0) goto done;
    uint64_t cost[2];
    double loss;
    fit_items_totals(it, cost, &loss);
    summarize(it);
    printf("[fit] plan: %s; %.2f GB%s, predicted KL %.4f (%s)\n", g_info.plan,
           (double)cost[0] / 1e9, k->n_devices > 1 ? " + GPU" : "", loss, g_info.sensitivity);
    /* A temp name of its own in the cache directory, so two runs planning
     * the same file at once never write into each other's. */
    char tmp[1500];
    int fd = -1;
    snprintf(tmp, sizeof(tmp), "%s.tmp-XXXXXX", out);
    if (xtc_fs_mkstemp(tmp, &fd) != XTC_OK) {
        fprintf(stderr, "Error: --fit: cannot create a file in the cache directory\n");
        goto done;
    }
    (void)xtc_fs_close(fd);
    FitWriteOptions wo = { a->model_path, tmp, imat, g_info.sensitivity, k, a->num_threads, NULL };
    /* Trellis tensors by block LDLQ on --fit-calib, as --quantize --calib;
     * the per-row encoder without it. */
    FitCalib fc;
    memset(&fc, 0, sizeof(fc));
    if (a->fit_calib && plan_has_trellis(it)) {
        if (fit_calib_load(&fc, a->model_path, a->fit_calib, tp) != 0) goto done;
        wo.calib = &fc.src;
        g_info.calib = 1;
    }
    rc = fit_write(&wo, it);
    fit_calib_free(&fc);
    if (rc != 0) goto done;
    rc = -1;
    if (xtc_fs_rename(tmp, out) != XTC_OK) {
        fprintf(stderr, "Error: --fit: cannot move %s to %s\n", tmp, out);
        (void)xtc_fs_unlink(tmp);
        goto done;
    }
    rc = 0;
done:
    imat_free(&im);
    return rc;
}

/* ── The mode ────────────────────────────────────────────────────────── */

/* --fit auto: each device's budget rounded down to its step
 * (fit_budget_step), so starts whose free memory differs by less than a
 * step plan for the same bytes and share one cache file.  delta -1 or +1:
 * one step lower or higher on every device that has one (the cache
 * lookup's neighbours).  0, -1 when a budget is below the cheapest plan
 * (with a message), or 1 when delta asks for a step no device has. */
static int round_auto(FitKey *k, const uint64_t measured[2], const FitItems *it, int delta) {
    uint64_t lo[2], hi[2];
    fit_items_bounds(it, lo, hi);
    int moved = 0;
    for (int d = 0; d < k->n_devices; d++) {
        int j = fit_budget_step(measured[d], lo[d], hi[d]);
        if (j < 0) {
            const char *what = d || k->target == FIT_TARGET_VRAM ? "VRAM" : "RAM";
            fprintf(stderr,
                    "Error: --fit auto: the budget of %.1f MB (free %s less the run's KV, "
                    "scratch and a margin) is %.1f MB below the smallest plan\n",
                    (double)measured[d] / 1e6, what, (double)(lo[d] - measured[d]) / 1e6);
            return -1;
        }
        if ((delta < 0 && j > 0) || (delta > 0 && j < FIT_AUTO_STEPS)) {
            j += delta;
            moved = 1;
        }
        k->budget[d] = fit_step_budget(j, lo[d], hi[d]);
        if (!delta)
            printf("[fit] %s %.1f MB, step %d of %d: plans for %.1f MB (smallest plan %.1f MB, "
                   "largest %.1f MB)\n",
                   d ? "GPU budget" : "budget", (double)measured[d] / 1e6, j, FIT_AUTO_STEPS,
                   (double)k->budget[d] / 1e6, (double)lo[d] / 1e6, (double)hi[d] / 1e6);
    }
    return delta && !moved ? 1 : 0;
}

/* The cache file's name: what a person tells plans apart by (the source,
 * the target, the codes, the budget), then the key, which alone decides a
 * hit. */
static void cache_name(char *out, size_t cap, const char *dir, const CliArgs *a, const FitKey *k) {
    char base[65];
    const char *p = a->model_path;
    size_t len = strlen(p);
    while (len > 1 && p[len - 1] == '/') len--;
    size_t start = len;
    while (start > 0 && p[start - 1] != '/') start--;
    size_t n = 0;
    for (size_t i = start; i < len && n + 1 < sizeof(base); i++) {
        char c = p[i];
        int ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                 c == '.' || c == '-' || c == '_';
        base[n++] = ok ? c : '_';
    }
    base[n] = '\0';
    if (n > 5 && strcmp(base + n - 5, ".gguf") == 0) base[n - 5] = '\0';
    snprintf(out, cap, "%s/fit-%s-%s-%s-%lluMB-%016llx.gguf", dir, base, fit_target_name(k->target),
             k->codes, (unsigned long long)((k->budget[0] + k->budget[1]) / 1000000),
             (unsigned long long)fit_cache_key(k));
}

/* --fit auto with no file for its own step: a start whose free memory
 * sits near a step's edge takes the plan of the step above when that file
 * is within its measured budget (the plan's cost is in the file), else the
 * step below's, which always fits, instead of writing a second file. */
static void neighbour(const CliArgs *a, const char *dir, const uint64_t measured[2],
                      const FitItems *it, FitKey *k, char *out, size_t cap) {
    for (int delta = 1; delta >= -1; delta -= 2) {
        FitKey n = *k;
        char path[1400];
        FitFileInfo info;
        if (round_auto(&n, measured, it, delta) != 0) continue;
        cache_name(path, sizeof(path), dir, a, &n);
        if (fit_file_check(path, fit_cache_key(&n), &info) != 0) continue;
        if (info.cost[0] > measured[0] || (k->n_devices > 1 && info.cost[1] > measured[1]))
            continue;
        *k = n;
        snprintf(out, cap, "%s", path);
        return;
    }
}

/* The importance matrix: --fit-imatrix, else one measured on the built-in
 * text, cached beside the plans by source and FIT_QUANT_VERSION (which
 * covers the text and the forward pass that measures it).  0, or -1. */
static int imatrix_path(const CliArgs *a, const char *dir, uint64_t src_id, char *out, size_t cap,
                        ThreadPool *tp) {
    if (a->fit_imatrix) {
        snprintf(out, cap, "%s", a->fit_imatrix);
        return 0;
    }
    snprintf(out, cap, "%s/imatrix-%016llx-v%d.gguf", dir, (unsigned long long)src_id,
             FIT_QUANT_VERSION);
    if (file_exists(out) || collect_imatrix(a->model_path, out, tp) == 0) return 0;
    fprintf(stderr, "Error: --fit: could not measure an importance matrix (give one with "
                    "--fit-imatrix)\n");
    return -1;
}

/* The flags' target and codes into k.  0, or -1 with a message. */
static int key_flags(const CliArgs *a, FitKey *k) {
    k->target = a->fit_target ? fit_target_parse(a->fit_target) : FIT_TARGET_RAM;
    snprintf(k->codes, sizeof(k->codes), "%s", a->fit_codes ? a->fit_codes : "kquant");
    if (k->target < 0) {
        fprintf(stderr, "Error: --fit-target %s: ram, vram or disk\n", a->fit_target);
        return -1;
    }
    int types[FIT_MAX_OPTIONS];
    if (fit_codes_types(k->codes, types) < 0) {
        fprintf(stderr, "Error: --fit-codes %s: one of %s\n", k->codes, fit_codes_list());
        return -1;
    }
    return 0;
}

/* A cached file for the key, checked (fit_file_check): 1 when it is used,
 * 0 when there is none, or it was damaged and is removed to be rebuilt. */
static int cache_hit(const char *out, const FitKey *k) {
    static FitFileInfo info;
    int r = fit_file_check(out, fit_cache_key(k), &info);
    if (r == -2) {
        printf("[fit] %s is unusable (%s): rebuilding it\n", out, info.why);
        (void)xtc_fs_unlink(out);
        return 0;
    }
    if (r != 0) return 0;
    g_info.cached = 1;
    g_info.sensitivity = info.sensitivity;
    g_info.calib = info.calib;
    touch(out);
    printf("[fit] cached: %s\n", out);
    return 1;
}

/* What a measurement file depends on, all of it in the file's name: the
 * source's identity, the code family, the importance matrix, the
 * calibration text's content and how much of it was run (--ppl-ctx,
 * --ppl-chunks), and FIT_MEASURE_VERSION.  Another text or chunk count is
 * another file, so a run never resumes, or reports complete, a measurement
 * of something else. */
typedef struct {
    uint64_t src_id, imat_id, text_id;
    const char *codes;
    int n_ctx, n_chunks;
} MeasureKey;

/* The part of the name --fit matches on: any text, any chunks. */
static void measure_prefix(char *out, size_t cap, const MeasureKey *mk) {
    snprintf(out, cap, "davros-sens-%016llx-%s-%016llx-", (unsigned long long)mk->src_id,
             mk->codes, (unsigned long long)mk->imat_id);
}

static void measure_suffix(char *out, size_t cap) {
    snprintf(out, cap, "-m%d.json", FIT_MEASURE_VERSION);
}

/* Where the measurement mk goes in dir: next to the source (a file beside
 * a GGUF, a file inside a Hugging Face directory), or the fit cache
 * directory when the source's is not writable. */
static void measure_name(char *out, size_t cap, const char *dir, const MeasureKey *mk) {
    char pre[160], suf[32];
    measure_prefix(pre, sizeof(pre), mk);
    measure_suffix(suf, sizeof(suf));
    snprintf(out, cap, "%s/%s%016llx-%dx%d%s", dir, pre, (unsigned long long)mk->text_id,
             mk->n_chunks, mk->n_ctx, suf);
}

/* The directory a measurement of path lives in: path itself for a Hugging
 * Face directory, else the GGUF's directory. */
static void source_dir(const char *path, char *out, size_t cap) {
    if (src_path_is_dir(path)) {
        snprintf(out, cap, "%s", path);
        return;
    }
    const char *slash = strrchr(path, '/');
    if (!slash)
        snprintf(out, cap, ".");
    else
        snprintf(out, cap, "%.*s", (int)(slash - path), path);
}

static int dir_writable(const char *dir) {
    char probe[1200];
    int fd = -1;
    snprintf(probe, sizeof(probe), "%s/.davros-probe-XXXXXX", dir);
    if (xtc_fs_mkstemp(probe, &fd) != XTC_OK) return 0;
    (void)xtc_fs_close(fd);
    (void)xtc_fs_unlink(probe);
    return 1;
}

/* The newest file of dir whose name starts with pre and ends with suf, if
 * it is newer than *mtime: its path into out, its time into *mtime. */
static void newest_in(const char *dir, const char *pre, const char *suf, char *out, size_t cap,
                      int64_t *mtime) {
    xtc_fs_dir_t *d = NULL;
    if (!dir || xtc_fs_dir_open(dir, &d) != XTC_OK) return;
    const size_t lp = strlen(pre), ls = strlen(suf);
    const char *name;
    while (xtc_fs_dir_next(d, &name) == XTC_OK && name) {
        const size_t len = strlen(name);
        if (len < lp + ls || strncmp(name, pre, lp) != 0 || strcmp(name + len - ls, suf) != 0)
            continue;
        char path[1400];
        xtc_fs_stat_t st = XTC_FS_STAT_INIT;
        snprintf(path, sizeof(path), "%s/%s", dir, name);
        if (xtc_fs_stat(path, &st) != XTC_OK || st.is_dir || st.bytes <= 0 ||
            st.mtime_ns <= *mtime)
            continue;
        *mtime = st.mtime_ns;
        snprintf(out, cap, "%s", path);
    }
    xtc_fs_dir_close(d);
}

/* The measurement --fit plans from: the newest complete --fit-measure file
 * of the source, code family and importance matrix, on any text, in the
 * source's directory or the cache.  "Complete" is a file without the
 * .partial suffix: fit_measure_mode renames it when the last item is in.
 * 0 with its path in out, or -1 when there is none. */
static int measured_path(const CliArgs *a, const char *cache, const MeasureKey *mk, char *out,
                         size_t cap) {
    char dir[1024], pre[160], suf[32];
    source_dir(a->model_path, dir, sizeof(dir));
    measure_prefix(pre, sizeof(pre), mk);
    measure_suffix(suf, sizeof(suf));
    int64_t mtime = INT64_MIN;
    out[0] = '\0';
    newest_in(dir, pre, suf, out, cap, &mtime);
    newest_in(cache, pre, suf, out, cap, &mtime);
    return out[0] ? 0 : -1;
}

static int items_have_experts(const FitItems *it) {
    for (int i = 0; i < it->n; i++)
        if (strstr(it->items[i].name, "_exps.")) return 1;
    return 0;
}

int fit_cmd_prepare(CliArgs *a, ThreadPool *tp) {
    if (!a->fit) return 0;
    double t0 = (double)xtc_clock_mono() / 1e9;
    SrcModel *m = NULL;
    if (src_model_open(&m, a->model_path) != TN_OK) return -1;
    FitKey k;
    memset(&k, 0, sizeof(k));
    FitItems it;
    memset(&it, 0, sizeof(it));
    int rc = -1;
    if (key_flags(a, &k) != 0 || source_ok(m, a->model_path) != 0 || budget_of(a, m, &k) != 0)
        goto done;
    /* The items come before the key: an auto budget is rounded by their
     * prices.  Building them is cheap; their losses are the costly part. */
    const FitGpu gpu = { k.gpu_from, k.gpu_kind };
    if (fit_items_build(&it, m, k.codes, k.target, &gpu) != 0) goto done;
    if (a->fit_calib && items_have_experts(&it)) {
        fprintf(stderr, "Error: --fit-calib: block LDLQ measures dense models only; this source "
                        "has routed experts (drop --fit-calib)\n");
        goto done;
    }
    int is_auto = strcmp(a->fit, "auto") == 0;
    uint64_t measured[2] = { k.budget[0], k.budget[1] };
    if (is_auto && round_auto(&k, measured, &it, 0) != 0) goto done;
    char dir[1024], out[1400], imat[1100];
    if (cache_dir(a, dir, sizeof(dir)) != 0) {
        fprintf(stderr, "Error: --fit: no cache directory (--fit-cache DIR)\n");
        goto done;
    }
    k.src_id = src_model_id(m);
    if (fit_files_id(a->fit_sens, &k.sens_id) != 0) goto done;
    k.imatrix_id = file_id(a->fit_imatrix);
    /* A --fit-measure file of the source changes the plan: its content is
     * part of the key, as --fit-sens's is. */
    char meas[1400];
    const MeasureKey mk = { k.src_id, k.imatrix_id, 0, k.codes, 0, 0 };
    const int have_m = measured_path(a, dir, &mk, meas, sizeof(meas)) == 0;
    k.sens_id ^= have_m ? file_id(meas) * 0x9e3779b97f4a7c15ull : 0;
    /* --fit-calib changes a trellis plan's bytes; a K-quant plan has none. */
    const int calib = a->fit_calib && strcmp(k.codes, "kquant") != 0;
    if (a->fit_calib && !calib)
        printf("[fit] --fit-calib: --fit-codes kquant has no trellis tensors to encode\n");
    k.imatrix_id ^= calib ? file_id(a->fit_calib) * 0xc2b2ae3d27d4eb4full : 0;
    cache_name(out, sizeof(out), dir, a, &k);
    if (is_auto && !file_exists(out)) neighbour(a, dir, measured, &it, &k, out, sizeof(out));
    snprintf(g_info.source, sizeof(g_info.source), "%s", a->model_path);
    snprintf(g_info.file, sizeof(g_info.file), "%s", out);
    g_info.on = 1;
    g_info.target = fit_target_name(k.target);
    g_info.codes = a->fit_codes ? a->fit_codes : "kquant";
    if (!cache_hit(out, &k)) {
        FitPaths fp = { imat, out, have_m ? meas : NULL };
        if (imatrix_path(a, dir, k.src_id, imat, sizeof(imat), tp) != 0 ||
            plan_and_write(a, m, &k, &fp, &it, tp) != 0)
            goto done;
        g_info.seconds = (double)xtc_clock_mono() / 1e9 - t0;
        printf("[fit] wrote %s in %.1f s\n", out, g_info.seconds);
    }
    uint64_t cap = a->fit_cache_mb > 0 ? (uint64_t)a->fit_cache_mb << 20
                                       : (uint64_t)src_model_bytes(m) * FIT_CACHE_SOURCES;
    g_info.cache_mb = (long long)(cap >> 20);
    evict(dir, out, cap);
    rc = 0;
done:
    fit_items_free(&it);
    src_model_close(m);
    if (rc == 0) {
        a->model_path = g_info.file;
        printf("[fit] model: %s (%s, %s)\n", g_info.file, g_info.plan[0] ? g_info.plan : "cached",
               g_info.sensitivity);
    }
    return rc;
}


/* ── --fit-measure ───────────────────────────────────────────────────── */

typedef struct {
    const char *path;      /* <file>.partial, renamed to <file> when complete */
    const char *model;
    const FitMeasureSource *src;
    double floor;
} MeasureSave;

static int save_partial(const FitMeasureSet *set, double floor, void *user) {
    MeasureSave *ms = user;
    ms->floor = floor;
    return fit_measure_save(set, ms->path, ms->model, ms->src, floor);
}

static void measure_progress(int done, int total, const char *item, double seconds, double floor,
                             double differ, void *user) {
    (void)user;
    const double left = done > 0 ? seconds / done * (total - done) : 0;
    if (done == 1) printf("[fit-measure] KL floor (nothing quantized): %.3g\n", floor);
    char routed[64] = "";
    if (differ >= 0)
        snprintf(routed, sizeof(routed), ", routing fixed: %.2f%% of picks would differ",
                 100.0 * differ);
    printf("[fit-measure] %d/%d %s (%.0f s, about %.0f s left%s)\n", done, total, item, seconds,
           left, routed);
    fflush(stdout);
}

/* Tokenizes the text into chunks of n_ctx tokens (BOS first when the
 * model adds one, as --perplexity). *n_chunks of them into *toks. */
static int measure_tokens(const LoadedModel *lm, const char *path, int n_ctx, int want,
                          int **toks, int *n_chunks, int *bos) {
    Tokenizer t;
    memset(&t, 0, sizeof(t));
    size_t len = 0;
    char *text = tn_read_text_file(path, (size_t)64 << 20, &len);
    if (!text) {
        fprintf(stderr, "Error: --fit-measure: cannot read %s (must be 1 B..64 MiB)\n", path);
        return -1;
    }
    int rc = -1;
    if (tokenizer_load_from_gguf(&t, &lm->gguf_hdr) == TN_OK) {
        /* A token is rarely more than 16 bytes: no more text than the chunks need. */
        if (len > (size_t)want * (size_t)n_ctx * 16) len = (size_t)want * (size_t)n_ctx * 16;
        *toks = malloc(sizeof(int) * (len + 1));
        const int got = *toks ? tokenizer_encode(&t, text, len, *toks, (int)len + 1) : -1;
        *n_chunks = got < 0 ? 0 : got / n_ctx < want ? got / n_ctx : want;
        *bos = !t.add_bos_token ? -1 : lm->config.bos_token_id >= 0 ? lm->config.bos_token_id
                                                                    : t.bos_token_id;
        if (*n_chunks >= 1) rc = 0;
        else fprintf(stderr, "Error: --fit-measure: %s has fewer than %d tokens\n", path, n_ctx);
    }
    tokenizer_free(&t);
    free(text);
    return rc;
}

/* The reference pass keeps the whole text's distribution and every layer's
 * inputs in RAM (fit_measure_bytes): refuse a text that would not fit in
 * the free RAM the loaded model leaves.  0, or -1 with a message. */
static int measure_fits(const FitMeasureSource *src) {
    size_t need = 0;
    const long long free_b = tn_get_free_ram();
    const int ok = fit_measure_bytes(src, &need) == TN_OK;
    if (ok && (free_b < 0 || need <= (size_t)free_b)) return 0;
    fprintf(stderr,
            "Error: --fit-measure: %d chunks of %d tokens hold %.1f GB for the reference pass, "
            "%.1f GB of RAM is free; use fewer --ppl-chunks\n",
            src->n_chunks, src->n_ctx, ok ? (double)need / 1e9 : INFINITY,
            (double)(free_b > 0 ? free_b : 0) / 1e9);
    return -1;
}

int fit_measure_mode(CliArgs *a, ThreadPool *tp) {
    SrcModel *m = NULL;
    if (src_model_open(&m, a->model_path) != TN_OK) return 1;
    FitKey k;
    memset(&k, 0, sizeof(k));
    FitItems it;
    memset(&it, 0, sizeof(it));
    LoadedModel lm;
    memset(&lm, 0, sizeof(lm));
    ImatSet im;
    memset(&im, 0, sizeof(im));
    FitMeasureSet set;
    memset(&set, 0, sizeof(set));
    int *toks = NULL, rc = 1, loaded = 0;
    char dir[1024], cache[1024], out[1400], partial[1420], imat[1100];
    if (key_flags(a, &k) != 0 || source_ok(m, a->model_path) != 0) goto done;
    /* Every tensor on the CPU, priced on disk: the options do not depend on
     * a budget, and the fit later looks up each option it offers. */
    if (fit_items_build(&it, m, k.codes, FIT_TARGET_DISK, NULL) != 0) goto done;
    if (cache_dir(a, cache, sizeof(cache)) != 0) {
        fprintf(stderr, "Error: --fit-measure: no cache directory (--fit-cache DIR)\n");
        goto done;
    }
    k.src_id = src_model_id(m);
    if (imatrix_path(a, cache, k.src_id, imat, sizeof(imat), tp) != 0 || imat_load(&im, imat) != 0)
        goto done;
    source_dir(a->model_path, dir, sizeof(dir));
    const int n_ctx = a->ppl_ctx > 0 ? a->ppl_ctx : 512;
    const int n_chunks = a->ppl_chunks > 0 ? a->ppl_chunks : 2;
    const MeasureKey mk = { k.src_id, file_id(a->fit_imatrix), file_id(a->fit_measure), k.codes,
                            n_ctx, n_chunks };
    measure_name(out, sizeof(out), dir_writable(dir) ? dir : cache, &mk);
    snprintf(partial, sizeof(partial), "%s.partial", out);
    if (file_exists(out)) {
        printf("[fit-measure] %s is complete\n", out);
        rc = 0;
        goto done;
    }
    if (fit_measure_load(&set, partial) == 0)
        printf("[fit-measure] resuming %s: %d records\n", partial, set.n);
    printf("[fit-measure] loading %s\n", a->model_path);
    if (load_gguf_model(&lm, a->model_path, false, n_ctx, tp, false) != TN_OK) goto done;
    loaded = 1;
    FitMeasureSource src;
    memset(&src, 0, sizeof(src));
    if (measure_tokens(&lm, a->fit_measure, n_ctx, n_chunks, &toks, &src.n_chunks, &src.bos) != 0)
        goto done;
    src.cfg = &lm.config;
    src.w = &lm.weights;
    src.mc = &lm.moe_config;
    src.s = lm.state;
    src.src = m;
    src.im = &im;
    src.tokens = toks;
    src.n_ctx = n_ctx;
    if (!fit_measure_supported(&src)) {
        fprintf(stderr, "Error: --fit-measure runs on the batched CPU forward of dense and GQA "
                        "MoE models only%s\n",
                lm.weights.g3n ? ", and not over Gemma 3n's AltUp streams" : "");
        goto done;
    }
    if (measure_fits(&src) != 0) goto done;
    mapped_file_read_in();   /* after measure_fits, which reads the free memory */
    const char *base = strrchr(a->model_path, '/');
    /* The floor of the .partial until this run measures one: a run killed
     * after its last item's save and before the rename has nothing left to
     * measure. */
    MeasureSave ms = { partial, base && base[1] ? base + 1 : a->model_path, &src, set.floor };
    printf("[fit-measure] %d tensors, %d chunks of %d tokens of %s -> %s\n", it.n, src.n_chunks,
           n_ctx, a->fit_measure, out);
    TernaryError e = fit_measure_run(&src, &it, &set, save_partial, measure_progress, &ms, tp);
    if (e != TN_OK) {
        fprintf(stderr, "Error: --fit-measure: %s\n", tn_error_str(e));
        goto done;
    }
    if (fit_measure_save(&set, partial, ms.model, &src, ms.floor) != 0 ||
        xtc_fs_rename(partial, out) != XTC_OK) {
        fprintf(stderr, "Error: --fit-measure: cannot write %s\n", out);
        goto done;
    }
    printf("[fit-measure] wrote %s (%d records)\n", out, set.n);
    rc = 0;
done:
    fit_measure_set_free(&set);
    free(toks);
    imat_free(&im);
    if (loaded) loaded_model_free(&lm);
    fit_items_free(&it);
    src_model_close(m);
    return rc;
}

/* ── --fit-show ──────────────────────────────────────────────────────── */

int fit_show_wanted(int argc, char **argv) {
    return argc > 1 && strcmp(argv[1], "--fit-show") == 0;
}

int fit_show_run(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: davros --fit-show <file.gguf>\n");
        return 1;
    }
    return fit_show(argv[2]);
}
