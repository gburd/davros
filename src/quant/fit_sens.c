/*
 * quant/fit_sens.c: see quant/fit_sens.h.  Reads LookAtMyQuant's
 * measurement JSON (MIT, Copyright (c) 2026 Shin Megami Boson; see NOTICE).
 */
#include "quant/fit_sens.h"
#include "api/json_value.h"
#include "core/gguf_reader.h"
#include "core/text_file.h"
#include "quant/kquant.h"
#include "quant/quant_mix.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/compat.h" /* strtok_r on MSVC */

static const struct {
    const char *hf, *gguf;
} k_roles[] = {
    { "self_attn.q_proj", "attn_q" }, { "self_attn.k_proj", "attn_k" },
    { "self_attn.v_proj", "attn_v" }, { "self_attn.o_proj", "attn_output" },
    { "mlp.gate_proj", "ffn_gate" },  { "mlp.up_proj", "ffn_up" },
    { "mlp.down_proj", "ffn_down" },
};

int fit_sens_gguf_name(const char *item, char *out, size_t cap) {
    if (strncmp(item, "embed.", 6) == 0)
        return snprintf(out, cap, "token_embd.weight") < 0 ? -1 : 0;
    if (strncmp(item, "head.", 5) == 0) return snprintf(out, cap, "output.weight") < 0 ? -1 : 0;
    int l = -1, n = 0;
    if (sscanf(item, "%d.%n", &l, &n) != 1 || l < 0 || n == 0) return -1;
    for (size_t i = 0; i < sizeof(k_roles) / sizeof(k_roles[0]); i++)
        if (strcmp(item + n, k_roles[i].hf) == 0)
            return snprintf(out, cap, "blk.%d.%s.weight", l, k_roles[i].gguf) < 0 ? -1 : 0;
    return -1;
}

int fit_sens_option_type(const char *o, int *approx) {
    static const struct {
        const char *name;
        int type, approx;
    } map[] = {
        { "Q2_K", GGUF_TYPE_Q2_K, 0 }, { "Q3_K", GGUF_TYPE_Q3_K, 0 }, { "Q4_K", GGUF_TYPE_Q4_K, 0 },
        { "Q5_K", GGUF_TYPE_Q5_K, 0 }, { "Q6_K", GGUF_TYPE_Q6_K, 0 }, { "Q8_0", GGUF_TYPE_Q8_0, 0 },
        { "BF16", GGUF_TYPE_F16, 0 },  { "F16", GGUF_TYPE_F16, 0 },   { "fp16", GGUF_TYPE_F16, 0 },
        { "tr2", GGUF_TYPE_Q2_K, 1 },  { "tr3", GGUF_TYPE_Q3_K, 1 },  { "tr4", GGUF_TYPE_Q4_K, 1 },
        { "lm4", GGUF_TYPE_Q4_K, 1 },  { "lm5", GGUF_TYPE_Q5_K, 1 },  { "lm6", GGUF_TYPE_Q6_K, 1 },
        { "lm8", GGUF_TYPE_Q8_0, 1 },
    };
    for (size_t i = 0; i < sizeof(map) / sizeof(map[0]); i++)
        if (strcmp(o, map[i].name) == 0) {
            *approx = map[i].approx;
            return map[i].type;
        }
    return -1;
}

/* Losses one item collected, by GGUFType (< 64). */
/* Slots: GGUFTypes below 64, and SENS_TR + k for trellis TR<k>. */
#define SENS_TR 64
#define SENS_SLOTS 69
typedef struct {
    double loss[SENS_SLOTS];
    unsigned char have[SENS_SLOTS];
} SensRow;

static int slot_of(int type) {
    if (qmix_trellis_k(type)) return SENS_TR + qmix_trellis_k(type);
    return type >= 0 && type < SENS_TR ? type : -1;
}

static double bpw(int slot) {
    if (slot > SENS_TR) return slot - SENS_TR;
    int type = slot;
    if (type == GGUF_TYPE_F16) return 16;
    int blk = kq_type_block(type);
    return blk ? 8.0 * (double)kq_row_size(type, blk) / blk : 0;
}

/* The K-quant a legacy 32-block type stands in for. */
static int nominal(int type) {
    switch (type) {
    case GGUF_TYPE_Q4_0:
    case GGUF_TYPE_Q4_1:
        return GGUF_TYPE_Q4_K;
    case GGUF_TYPE_Q5_0:
    case GGUF_TYPE_Q5_1:
        return GGUF_TYPE_Q5_K;
    default:
        return type;
    }
}

static double row_loss(const SensRow *r, int type) {
    const int slot = slot_of(type);
    if (slot < 0) return 0;
    if (r->have[slot]) return r->loss[slot];
    if (slot < SENS_TR && r->have[nominal(type)]) return r->loss[nominal(type)];
    double best = INFINITY, v = 0;
    for (int t = 0; t < SENS_SLOTS; t++)
        if (r->have[t] && fabs(bpw(t) - bpw(slot)) < best) {
            best = fabs(bpw(t) - bpw(slot));
            v = r->loss[t];
        }
    return v;
}

static int item_index(const FitItems *it, const char *name) {
    for (int i = 0; i < it->n; i++)
        if (strcmp(it->items[i].name, name) == 0) return i;
    return -1;
}

static double num(const JsonValue *v) { return v && v->type == JV_NUM ? strtod(v->s, NULL) : NAN; }

/* One measured KL into slot t of item i: embedding buckets sum, else the
 * smaller of two values that map to one slot wins. */
static void add_value(SensRow *rows, int i, int t, double dkl, int bucket) {
    SensRow *row = &rows[i];
    if (dkl < 0) dkl = 0;
    if (bucket && row->have[t] == 2) {
        row->loss[t] += dkl;
    } else if (!row->have[t] || dkl < row->loss[t]) {
        row->loss[t] = dkl;
        row->have[t] = bucket ? 2 : 1;
    }
}

/* Adds one record to rows (one SensRow per item). Embedding buckets sum. */
static void add_record(const FitItems *it, SensRow *rows, const JsonValue *r, int *approx) {
    const JsonValue *item = json_value_get(r, "item"), *opt = json_value_get(r, "option");
    const JsonValue *kind = json_value_get(r, "kind");
    double dkl = num(json_value_get(r, "dkl"));
    if (!item || item->type != JV_STR || !opt || json_value_is_str(kind, "kv") || !isfinite(dkl))
        return;
    if (json_value_get(r, "predicted")) return;
    char name[GGUF_MAX_KEY_LEN], obuf[32];
    /* A GGUF name as it is (davros --fit-measure's records), else
     * LookAtMyQuant's item name mapped. */
    if (strncmp(item->s, "blk.", 4) == 0)
        snprintf(name, sizeof(name), "%s", item->s);
    else if (fit_sens_gguf_name(item->s, name, sizeof(name)) != 0)
        return;
    int i = item_index(it, name);
    if (i < 0) return;
    if (opt->type == JV_STR)
        snprintf(obuf, sizeof(obuf), "%s", opt->s);
    else
        return;
    int a = 0, t = fit_sens_option_type(obuf, &a);
    /* Any type davros writes, by its own name (Q4_0 .. Q5_1, TR2 .. TR4). */
    if (t < 0) {
        const int dt = qmix_type_parse(obuf);
        if (qmix_trellis_k(dt)) {
            add_value(rows, i, SENS_TR + qmix_trellis_k(dt), dkl, 0);
            return;
        }
        t = dt;
    }
    /* A trellis code is also its own option, measured as it is. */
    int tk = obuf[0] == 't' && obuf[1] == 'r' && obuf[2] >= '2' && obuf[2] <= '4' && !obuf[3]
                 ? obuf[2] - '0'
                 : 0;
    if (tk) add_value(rows, i, SENS_TR + tk, dkl, strncmp(item->s, "embed.", 6) == 0);
    if (t < 0 || t >= SENS_TR) return;
    add_value(rows, i, t, dkl, strncmp(item->s, "embed.", 6) == 0);
    *approx |= a;
}

static int read_file(const FitItems *it, SensRow *rows, const char *path, int *approx, int *own) {
    size_t len = 0;
    char *text = tn_read_text_file(path, (size_t)512 << 20, &len);
    if (!text) {
        fprintf(stderr, "Error: --fit-sens: cannot read %s\n", path);
        return -1;
    }
    char err[160] = "";
    JsonValue *v = json_value_parse(text, len, NULL, err, sizeof(err));
    free(text);
    const JsonValue *recs = v ? json_value_get(v, "records") : NULL;
    if (!recs || recs->type != JV_ARR) {
        fprintf(stderr, "Error: --fit-sens: %s is not a LookAtMyQuant measurement (%s)\n", path,
                v ? "no records array" : err);
        json_value_free(v);
        return -1;
    }
    *own &= json_value_is_str(json_value_get(v, "method"), "davros --fit-measure");
    for (int k = 0; k < recs->n; k++)
        if (recs->v[k].type == JV_OBJ) add_record(it, rows, &recs->v[k], approx);
    json_value_free(v);
    return 0;
}

int fit_sens_apply(FitItems *it, const char *files, int *approx, int *n_mapped, int *own) {
    *approx = 0;
    *n_mapped = 0;
    *own = 1;
    SensRow *rows = calloc((size_t)(it->n ? it->n : 1), sizeof(SensRow));
    char *list = strdup(files);
    int rc = rows && list ? 0 : -1;
    for (char *save = NULL, *p = list ? strtok_r(list, ",", &save) : NULL; p && rc == 0;
         p = strtok_r(NULL, ",", &save))
        rc = read_file(it, rows, p, approx, own);
    for (int i = 0; rc == 0 && i < it->n; i++) {
        int any = 0;
        for (int t = 0; t < SENS_SLOTS; t++) any |= rows[i].have[t];
        if (!any) continue;
        FitItem *x = &it->items[i];
        for (int o = 0; o < x->n_opt; o++) x->opt[o].loss = row_loss(&rows[i], x->type[o]);
        x->measured = 1;
        (*n_mapped)++;
    }
    if (rc == 0 && *n_mapped == 0) {
        fprintf(stderr, "Error: --fit-sens %s: no record names a tensor of this model\n", files);
        rc = -1;
    }
    free(rows);
    free(list);
    return rc;
}
