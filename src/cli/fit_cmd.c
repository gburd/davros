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
#include "quant/fit.h"
#include "quant/fit_calib.h"
#include "quant/fit_proxy.h"
#include "quant/fit_sens.h"
#include "quant/imatrix_collect.h"
#include "quant/quant_mix.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_gguf.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xtc.h>
#include <xtc_fs.h>

static FitInfo g_info;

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
            rc = imat_save(&set, path);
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

/* Steps 5-6: sensitivities, plan, file. */
static int plan_and_write(const CliArgs *a, SrcModel *m, const FitKey *k, const char *imat,
                          const char *out, ThreadPool *tp) {
    FitItems it;
    if (fit_items_build(&it, m, k->codes, k->target, k->gpu_from) != 0) return -1;
    ImatSet im;
    memset(&im, 0, sizeof(im));
    int rc = -1;
    double t0 = (double)xtc_clock_mono() / 1e9;
    if (imat && imat_load(&im, imat) != 0) goto done;
    if (fit_proxy_losses(&it, m, imat ? &im : NULL, tp) != 0) goto done;
    int n_opt = 0;
    for (int i = 0; i < it.n; i++) n_opt += it.items[i].n_opt;
    printf("[fit] proxy sensitivities of %d tensors, %d options: %.1f s\n", it.n, n_opt,
           (double)xtc_clock_mono() / 1e9 - t0);
    g_info.sensitivity = "proxy";
    if (a->fit_sens) {
        int mapped = 0;
        if (fit_sens_apply(&it, a->fit_sens, &g_info.approximate, &mapped) != 0) goto done;
        g_info.sensitivity = mapped == it.n ? "lookatmyquant" : "lookatmyquant+proxy";
        printf("[fit] --fit-sens: %d of %d tensors measured by LookAtMyQuant%s%s\n", mapped, it.n,
               g_info.approximate ? " (its codes mapped to the nearest K-quant)" : "",
               mapped < it.n ? "; the rest from the proxy" : "");
    }
    uint64_t budget[2] = { k->budget[0], k->budget[1] };
    if (k->n_devices > 1 && strcmp(a->fit, "auto") != 0 &&
        fit_items_split(&it, k->budget[0], budget) != 0)
        goto done;
    if (fit_items_plan(&it, budget, k->n_devices) != 0 || fit_items_check(&it) != 0) goto done;
    uint64_t cost[2];
    double loss;
    fit_items_totals(&it, cost, &loss);
    summarize(&it);
    printf("[fit] plan: %s; %.2f GB%s, predicted KL %.4f (%s)\n", g_info.plan,
           (double)cost[0] / 1e9, k->n_devices > 1 ? " + GPU" : "", loss, g_info.sensitivity);
    /* A temp name of its own in the cache directory, so two runs planning
     * the same file at once never write into each other's. */
    char tmp[1200];
    int fd = -1;
    snprintf(tmp, sizeof(tmp), "%s.tmp-XXXXXX", out);
    if (xtc_fs_mkstemp(tmp, &fd) != XTC_OK) {
        fprintf(stderr, "Error: --fit: cannot create a file in the cache directory\n");
        goto done;
    }
    (void)xtc_fs_close(fd);
    FitWriteOptions wo = { a->model_path, tmp, imat, g_info.sensitivity, k, a->num_threads };
    if (fit_write(&wo, &it) != 0) goto done;
    if (xtc_fs_rename(tmp, out) != XTC_OK) {
        fprintf(stderr, "Error: --fit: cannot move %s to %s\n", tmp, out);
        (void)xtc_fs_unlink(tmp);
        goto done;
    }
    rc = 0;
done:
    imat_free(&im);
    fit_items_free(&it);
    return rc;
}

/* ── The mode ────────────────────────────────────────────────────────── */

int fit_cmd_prepare(CliArgs *a, ThreadPool *tp) {
    if (!a->fit) return 0;
    double t0 = (double)xtc_clock_mono() / 1e9;
    SrcModel *m = NULL;
    if (src_model_open(&m, a->model_path) != TN_OK) return -1;
    FitKey k;
    memset(&k, 0, sizeof(k));
    int rc = -1;
    k.target = a->fit_target ? fit_target_parse(a->fit_target) : FIT_TARGET_RAM;
    snprintf(k.codes, sizeof(k.codes), "%s", a->fit_codes ? a->fit_codes : "kquant");
    if (k.target < 0) {
        fprintf(stderr, "Error: --fit-target %s: ram, vram or disk\n", a->fit_target);
        goto done;
    }
    int types[FIT_MAX_OPTIONS];
    if (fit_codes_types(k.codes, types) < 0) {
        fprintf(stderr, "Error: --fit-codes %s: one of %s\n", k.codes, fit_codes_list());
        goto done;
    }
    if (source_ok(m, a->model_path) != 0 || budget_of(a, m, &k) != 0) goto done;
    char dir[1024], out[1100], imat[1100];
    if (cache_dir(a, dir, sizeof(dir)) != 0) {
        fprintf(stderr, "Error: --fit: no cache directory (--fit-cache DIR)\n");
        goto done;
    }
    k.src_id = src_model_id(m);
    if (fit_files_id(a->fit_sens, &k.sens_id) != 0) goto done;
    k.imatrix_id = file_id(a->fit_imatrix);
    snprintf(out, sizeof(out), "%s/fit-%016llx.gguf", dir, (unsigned long long)fit_cache_key(&k));
    snprintf(g_info.source, sizeof(g_info.source), "%s", a->model_path);
    snprintf(g_info.file, sizeof(g_info.file), "%s", out);
    g_info.on = 1;
    g_info.target = fit_target_name(k.target);
    g_info.codes = a->fit_codes ? a->fit_codes : "kquant";
    g_info.sensitivity = a->fit_sens ? "lookatmyquant" : "proxy";
    if (file_exists(out)) {
        g_info.cached = 1;
        printf("[fit] cached: %s\n", out);
        rc = 0;
        goto done;
    }
    /* The importance matrix: given, cached beside the plans by source, or
     * measured now. */
    const char *im = a->fit_imatrix;
    if (!im) {
        snprintf(imat, sizeof(imat), "%s/imatrix-%016llx.gguf", dir, (unsigned long long)k.src_id);
        if (!file_exists(imat) && collect_imatrix(a->model_path, imat, tp) != 0) {
            fprintf(stderr, "Error: --fit: could not measure an importance matrix (give one with "
                            "--fit-imatrix)\n");
            goto done;
        }
        im = imat;
    }
    if (plan_and_write(a, m, &k, im, out, tp) != 0) goto done;
    g_info.seconds = (double)xtc_clock_mono() / 1e9 - t0;
    printf("[fit] wrote %s in %.1f s\n", out, g_info.seconds);
    rc = 0;
done:
    src_model_close(m);
    if (rc == 0) {
        a->model_path = g_info.file;
        printf("[fit] model: %s (%s, %s)\n", g_info.file, g_info.plan[0] ? g_info.plan : "cached",
               g_info.sensitivity);
    }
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
