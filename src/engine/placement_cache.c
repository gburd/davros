/*
 * engine/placement_cache.c: see engine/placement_cache.h.
 */
#include "engine/placement_cache.h"

#include "kv_cache/kv_disk.h"
#include "runtime/file_io.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xtc.h>
#include <xtc_fs.h>

/* A new version when the rule changes and its constants do not, so a
 * decision taken under the old rule is probed again: 2, the drags pair
 * with a measured step (w5-place review F1); 3, a gain on the bar after
 * the most rounds is a tie; 4, data must also win on prompt rows. */
#define PLACEMENT_CACHE_TAG "davros-placement 4"

/* Appends s and its terminating NUL to buf at *len (cut at cap). */
static void put_str(char *buf, size_t cap, size_t *len, const char *s) {
    size_t n = strlen(s ? s : "") + 1;
    if (*len + n > cap) n = cap - *len;
    memcpy(buf + *len, s ? s : "", n);
    *len += n;
}

/* The key's hash with tag put after the backend ("" for plan_fit's). */
static uint64_t key_hash(const PlacementKey *k, const char *tag) {
    /* Field by field, strings with their NUL, so no two keys concatenate
     * to the same bytes and the struct's padding stays out. */
    char buf[2048];
    size_t len = 0;
    int64_t v[5] = { (int64_t)k->model_id, k->threads, k->slots, k->rows, k->gpu_layers };
    /* The rule's constants: a decision taken under another rule is stale. */
    double rule[6] = { PLACEMENT_DATA_MARGIN, PLACEMENT_NOISE_FLOOR, PLACEMENT_PROBE_ROUNDS,
                       PLACEMENT_PROBE_MAX, PLACEMENT_MORE_MADS, PLACEMENT_MORE_SLACK };
    memcpy(buf, v, sizeof(v));
    len = sizeof(v);
    memcpy(buf + len, rule, sizeof(rule));
    len += sizeof(rule);
    put_str(buf, sizeof(buf), &len, k->cpu);
    put_str(buf, sizeof(buf), &len, k->device);
    put_str(buf, sizeof(buf), &len, k->driver);
    put_str(buf, sizeof(buf), &len, k->backend);
    if (tag[0]) put_str(buf, sizeof(buf), &len, tag);
    return kv_disk_file_id(buf, len, len);
}

uint64_t placement_cache_key(const PlacementKey *k, const char *gpu_attention) {
    /* The GPU part plan_fit times runs the kernel --gpu-attention names.
     * Only gqa adds a tag, so the default key, and every decision cached
     * under it, stays valid. */
    int gqa = gpu_attention && strcmp(gpu_attention, "gqa") == 0;
    return key_hash(k, gqa ? "fit|gqa" : "");
}

uint64_t placement_split_key(const PlacementKey *k, const char *gpu_attention) {
    /* --gpu-attention changes the GPU part's step time (not its bound). */
    char tag[64];
    snprintf(tag, sizeof(tag), "split|%s", gpu_attention ? gpu_attention : "");
    return key_hash(k, tag);
}

uint64_t placement_enc_key(const PlacementKey *k) { return key_hash(k, "encoder"); }

int placement_cache_dir(char *buf, size_t cap) {
    const char *d;
    int w;
    if ((d = getenv("DAVROS_CACHE_DIR")) && *d) w = snprintf(buf, cap, "%s/placement", d);
    else if ((d = getenv("XDG_CACHE_HOME")) && *d) w = snprintf(buf, cap, "%s/davros/placement", d);
    else if ((d = getenv("HOME")) && *d) w = snprintf(buf, cap, "%s/.cache/davros/placement", d);
    else return -1;
    if (w < 0 || (size_t)w >= cap) return -1;
    /* Each level, as fit_cmd's cache_dir does. */
    for (char *c = buf + 1; *c; c++) {
        if (*c != '/') continue;
        *c = '\0';
        (void)xtc_fs_mkdir(buf);
        *c = '/';
    }
    (void)xtc_fs_mkdir(buf);
    return 0;
}

static int entry_path(char *buf, size_t cap, const char *dir, uint64_t key) {
    int w = snprintf(buf, cap, "%s/%016" PRIx64, dir, key);
    return w < 0 || (size_t)w >= cap ? -1 : 0;
}

/* Doubles go out as C99 hex floats (%a): exact, so a reloaded decision
 * prints and routes as the measured one did. */
#define CMP_FMT " %d %d %a %a %a %d"
#define CMP_OUT(c) (c).a, (c).b, (c).gain, (c).spread, (c).need, (c).won
#define CMP_IN(c) &(c).a, &(c).b, &(c).gain, &(c).spread, &(c).need, &(c).won
#define CMP_SCAN " %d %d %la %la %la %d"

int placement_cache_save(const char *dir, uint64_t key, const PlacementEntry *e) {
    char path[1024], line[1024];
    if (entry_path(path, sizeof(path), dir, key) != 0) return -1;
    const PlacementChoice *c = &e->choice;
    int w = snprintf(line, sizeof(line),
                     "%s %016" PRIx64 " %d %d %d %a %a %a" CMP_FMT CMP_FMT CMP_FMT
                     " %a %a %a %a %a %a %d\n",
                     PLACEMENT_CACHE_TAG, key, c->pick, c->cpu_rows, c->rounds, c->tps[0], c->tps[1],
                     c->tps[2], CMP_OUT(c->cpu), CMP_OUT(c->data), CMP_OUT(c->prompt), e->t1[0],
                     e->tn[0], e->t1[1], e->tn[1], e->drag[0], e->drag[1], e->probe_rows);
    if (w < 0 || (size_t)w >= sizeof(line)) return -1;
    return davros_file_replace(path, line, (size_t)w);
}

/* A comparison as placement_pick_stable makes one: modes -1..2 (-1: not
 * compared), finite numbers, won 0 or 1. */
static int cmp_ok(const PlacementCmp *c) {
    return c->a >= -1 && c->a <= PLACEMENT_DATA && c->b >= -1 && c->b <= PLACEMENT_DATA && isfinite(c->gain) &&
           isfinite(c->spread) && isfinite(c->need) && (c->won == 0 || c->won == 1);
}

/* Every field of a parsed entry in the range the probe gives it: the
 * modes index name tables in the log and /v1/config. */
static int entry_ok(const PlacementEntry *x, int slots) {
    const PlacementChoice *c = &x->choice;
    int ok = c->pick >= PLACEMENT_GPU && c->pick <= PLACEMENT_DATA && c->rounds >= 1 && c->rounds <= 64 &&
             c->cpu_rows >= 0 && c->cpu_rows <= slots && x->probe_rows >= 1 && cmp_ok(&c->cpu) &&
             cmp_ok(&c->data) && cmp_ok(&c->prompt);
    for (int i = 0; i < 3; i++) ok = ok && isfinite(c->tps[i]) && c->tps[i] >= 0;
    for (int i = 0; i < 2; i++)
        ok = ok && x->t1[i] > 0 && isfinite(x->t1[i]) && x->tn[i] > 0 && isfinite(x->tn[i]) &&
             x->drag[i] >= 1 && isfinite(x->drag[i]);
    return ok;
}

int placement_cache_load(const char *dir, uint64_t key, int slots, PlacementEntry *e) {
    char path[1024], *text = NULL;
    if (entry_path(path, sizeof(path), dir, key) != 0) return 0;
    if (davros_file_read(path, 4096, &text, NULL) != 0) return 0;
    PlacementEntry x;
    memset(&x, 0, sizeof(x));
    PlacementChoice *c = &x.choice;
    char tag[32] = "", ver[8] = "";
    uint64_t k = 0;
    int n = sscanf(text, "%31s %7s %" SCNx64 " %d %d %d %la %la %la" CMP_SCAN CMP_SCAN CMP_SCAN
                   " %la %la %la %la %la %la %d",
                   tag, ver, &k, &c->pick, &c->cpu_rows, &c->rounds, &c->tps[0], &c->tps[1], &c->tps[2],
                   CMP_IN(c->cpu), CMP_IN(c->data), CMP_IN(c->prompt), &x.t1[0], &x.tn[0], &x.t1[1],
                   &x.tn[1], &x.drag[0], &x.drag[1], &x.probe_rows);
    free(text);
    char got[48];
    snprintf(got, sizeof(got), "%s %s", tag, ver);
    /* Another version, another key, a truncated or edited file: a miss, so
     * the caller probes and rewrites it. */
    if (n != 34 || strcmp(got, PLACEMENT_CACHE_TAG) != 0 || k != key || !entry_ok(&x, slots))
        return 0;
    *e = x;
    return 1;
}

/* NB: bump when plan_split's or plan_pipeline's measurement or rule
 * changes: the key holds no davros version, so an old file would be used. */
#define PLACEMENT_SPLIT_TAG "davros-placement-split 3"

int placement_split_save(const char *dir, uint64_t key, const PlacementSplit *e) {
    char path[1024], line[128];
    if (entry_path(path, sizeof(path), dir, key) != 0) return -1;
    int w = snprintf(line, sizeof(line), "%s %016" PRIx64 " %d %d\n", PLACEMENT_SPLIT_TAG, key,
                     e->gpu_layers, e->pipe_min);
    if (w < 0 || (size_t)w >= sizeof(line)) return -1;
    return davros_file_replace(path, line, (size_t)w);
}

int placement_split_load(const char *dir, uint64_t key, int n_layers, PlacementSplit *e) {
    char path[1024], *text = NULL;
    if (entry_path(path, sizeof(path), dir, key) != 0) return 0;
    if (davros_file_read(path, 512, &text, NULL) != 0) return 0;
    char tag[32] = "", ver[8] = "", got[48];
    uint64_t k = 0;
    PlacementSplit x = { 0, -1 };
    int n = sscanf(text, "%31s %7s %" SCNx64 " %d %d", tag, ver, &k, &x.gpu_layers, &x.pipe_min);
    free(text);
    snprintf(got, sizeof(got), "%s %s", tag, ver);
    if (n != 5 || strcmp(got, PLACEMENT_SPLIT_TAG) != 0 || k != key || x.gpu_layers < 0 ||
        x.gpu_layers >= n_layers || x.pipe_min < 0 || x.pipe_min > PLACEMENT_SPLIT_PIPE_MAX)
        return 0;
    *e = x;
    return 1;
}

/* NB: bump when the overlap probe's measurement or rule changes. */
#define PLACEMENT_MOE_TAG "davros-placement-moe 1"

uint64_t placement_moe_key(const PlacementKey *k, const char *gpu_attention,
                           const unsigned char *host_layers, int n_layers, int streamed) {
    /* The host layers' mask by its hash: another mask, another part. */
    uint64_t mask = host_layers && n_layers > 0
                        ? kv_disk_file_id(host_layers, (size_t)n_layers, (size_t)n_layers) : 0;
    char tag[96];
    snprintf(tag, sizeof(tag), "moe-split|%s|%d|%016" PRIx64 "%s",
             gpu_attention ? gpu_attention : "", n_layers, mask, streamed ? "|stream" : "");
    return key_hash(k, tag);
}

int placement_moe_save(const char *dir, uint64_t key, int rows) {
    char path[1024], line[96];
    if (rows < 0 || rows == 1 || rows > PLACEMENT_MOE_ROWS_MAX ||
        entry_path(path, sizeof(path), dir, key) != 0)
        return -1;
    int w = snprintf(line, sizeof(line), "%s %016" PRIx64 " %d\n", PLACEMENT_MOE_TAG, key, rows);
    if (w < 0 || (size_t)w >= sizeof(line)) return -1;
    return davros_file_replace(path, line, (size_t)w);
}

int placement_moe_load(const char *dir, uint64_t key, int *rows) {
    char path[1024], *text = NULL;
    if (entry_path(path, sizeof(path), dir, key) != 0) return 0;
    if (davros_file_read(path, 256, &text, NULL) != 0) return 0;
    char tag[32] = "", ver[8] = "", got[48];
    uint64_t k = 0;
    int r = -1;
    int n = sscanf(text, "%31s %7s %" SCNx64 " %d", tag, ver, &k, &r);
    free(text);
    snprintf(got, sizeof(got), "%s %s", tag, ver);
    if (n != 4 || strcmp(got, PLACEMENT_MOE_TAG) != 0 || k != key || r < 0 || r == 1 ||
        r > PLACEMENT_MOE_ROWS_MAX)
        return 0;
    *rows = r;
    return 1;
}
