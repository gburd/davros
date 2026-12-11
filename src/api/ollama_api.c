/*
 * api/ollama_api.c — Ollama's model routes. See api/ollama_api.h.
 */
#include "api/ollama_api.h"
#include "api/api_dialect.h"
#include "api/api_info.h"
#include "api/json_value.h"
#include "api/json_write.h"
#include "api/served_model.h"
#include "api/tool_calls.h"
#include "core/sha256.h"
#include "core/src_tensor.h"
#include "transformer/embed.h"
#include "transformer/encoder.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xtc.h>
#include <xtc_fs.h>

/* Ollama's quantization names by general.file_type (its fs/gguf/file_type.go
 * order, llama.cpp's LLAMA_FTYPE_*). NULL past the end or for a retired id. */
static const char *ftype_name(uint32_t t) {
    static const char *const names[] = {
        "F32", "F16", "Q4_0", "Q4_1", NULL, NULL, NULL, "Q8_0", "Q5_0", "Q5_1",
        "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M",
        "Q6_K", "IQ2_XXS", "IQ2_XS", "Q2_K_S", "IQ3_XS", "IQ3_XXS", "IQ1_S", "IQ4_NL",
        "IQ3_S", "IQ3_M", "IQ2_S", "IQ2_M", "IQ4_XS", "IQ1_M", "BF16", NULL, NULL, NULL,
        "TQ1_0", "TQ2_0", "MXFP4_MOE",
    };
    return t < sizeof(names) / sizeof(names[0]) ? names[t] : NULL;
}

/* Ollama's parameter_size: 7.6B, 135.00M, 900K (format.HumanNumber). */
static void human_number(uint64_t n, char *buf, size_t size) {
    if (n >= 1000000000ull) {
        double v = (double)n / 1e9;
        snprintf(buf, size, v == (double)(uint64_t)v ? "%.0fB" : "%.1fB", v);
    } else if (n >= 1000000ull) {
        double v = (double)n / 1e6;
        snprintf(buf, size, v == (double)(uint64_t)v ? "%.0fM" : "%.2fM", v);
    } else if (n >= 1000ull) {
        snprintf(buf, size, "%.0fK", (double)n / 1e3);
    } else {
        snprintf(buf, size, "%llu", (unsigned long long)n);
    }
}

/* The weights' element count: general.parameter_count when the file has
 * it, else the product of every tensor's dims. */
static uint64_t param_count(const GGUFHeader *h) {
    const GGUFMeta *m = gguf_meta_find(h, "general.parameter_count");
    if (m && m->val_type == GGUF_VAL_UINT64) return m->val.u64;
    uint64_t n = 0;
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        uint64_t e = 1;
        for (uint32_t d = 0; d < h->tensors[i].n_dims; d++) e *= h->tensors[i].dims[d];
        n += e;
    }
    return n;
}

/* One model as the routes describe it. */
typedef struct {
    char              name[160];
    const char       *path;
    const GGUFHeader *hdr;          /* NULL: a file not loaded (or a directory) */
    const Tokenizer  *tok;
    const Config     *cfg;
    int               loaded;
} OModel;

/* "details": the family and quantization from the GGUF, empty without one. */
static void details_json(JsonBuf *jb, const OModel *m) {
    const GGUFHeader *h = m->hdr;
    const char *q = h ? ftype_name(gguf_meta_u32(h, "general.file_type", 1024)) : NULL;
    char size[32] = "";
    if (h) human_number(param_count(h), size, sizeof(size));
    xtc_fs_stat_t st = XTC_FS_STAT_INIT;
    int dir = m->path && xtc_fs_stat(m->path, &st) == XTC_OK && st.is_dir;
    jb_raw(jb, ",\"details\":{\"parent_model\":\"\",");
    jb_key(jb, "format"); jb_str(jb, dir ? "safetensors" : "gguf");
    jb_raw(jb, ","); jb_key(jb, "family"); jb_str(jb, h ? h->arch : "");
    jb_raw(jb, ",\"families\":");
    if (h) { jb_raw(jb, "["); jb_str(jb, h->arch); jb_raw(jb, "]"); } else jb_raw(jb, "null");
    jb_raw(jb, ","); jb_key(jb, "parameter_size"); jb_str(jb, size);
    jb_raw(jb, ","); jb_key(jb, "quantization_level"); jb_str(jb, q ? q : "");
    if (m->cfg) { jb_raw(jb, ","); jb_key(jb, "context_length"); jb_int(jb, m->cfg->seq_len); }
    jb_raw(jb, "}");
}

/* "size", "digest" and "modified_at" of the model's file: the digest a
 * SHA-256 of path, size and mtime (see the header). */
static void file_json(JsonBuf *jb, const OModel *m, int with_modified) {
    xtc_fs_stat_t st = XTC_FS_STAT_INIT;
    int ok = m->path && xtc_fs_stat(m->path, &st) == XTC_OK;
    int64_t bytes = ok ? (int64_t)src_path_bytes(m->path) : 0;
    char key[4200], hex[65] = "";
    snprintf(key, sizeof(key), "%s\n%lld\n%lld", m->path ? m->path : m->name, (long long)bytes,
             (long long)(ok ? st.mtime_ns : 0));
    Sha256 s;
    unsigned char d[32];
    sha256_init(&s);
    sha256_update(&s, key, strlen(key));
    sha256_final(&s, d);
    sha256_to_hex(d, hex);
    jb_raw(jb, ","); jb_key(jb, "size"); jb_int(jb, bytes);
    jb_raw(jb, ","); jb_key(jb, "digest"); jb_str(jb, hex);
    if (with_modified) {
        char at[48];
        dialect_ollama_time(ok ? st.mtime_ns : 0, at, sizeof(at));
        jb_raw(jb, ","); jb_key(jb, "modified_at"); jb_str(jb, at);
    }
}

/* One /api/tags or /api/ps entry. */
static void model_entry(JsonBuf *jb, const OModel *m, int ps, int first) {
    jb_raw(jb, first ? "{" : ",{");
    jb_key(jb, "name"); jb_str(jb, m->name);
    jb_raw(jb, ","); jb_key(jb, "model"); jb_str(jb, m->name);
    file_json(jb, m, !ps);
    details_json(jb, m);
    if (ps) {
        /* Loaded until the server stops, or until --keep-alive unloads an
         * idle served model: a time far ahead, as Ollama gives a model kept
         * loaded for good. */
        jb_raw(jb, ",\"expires_at\":\"2318-08-05T00:00:00Z\",\"size_vram\":0");
        if (m->cfg) { jb_raw(jb, ","); jb_key(jb, "context_length"); jb_int(jb, m->cfg->seq_len); }
    }
    jb_raw(jb, "}");
}

/* The primary model. */
static OModel primary(const ApiContext *ctx) {
    OModel m;
    memset(&m, 0, sizeof(m));
    snprintf(m.name, sizeof(m.name), "%s", api_model_id(ctx));
    m.path = ctx->model_path;
    m.hdr = ctx->gguf_hdr;
    m.tok = ctx->tok;
    m.cfg = ctx->cfg;
    m.loaded = 1;
    return m;
}

/* A served model, held (e). */
static OModel served(const ModelEntry *e) {
    OModel m;
    memset(&m, 0, sizeof(m));
    ModelView v = served_model_view(e);
    snprintf(m.name, sizeof(m.name), "%s", v.id);
    m.path = served_model_path(e);
    m.hdr = served_model_header(e);
    m.tok = v.tok;
    m.cfg = v.cfg;
    m.loaded = 1;
    return m;
}

/* 1 when name is a loaded served model (it is listed as such). */
static int is_loaded(ApiContext *ctx, const char *name) {
    ModelEntry *e = ctx->models_on ? model_registry_acquire(&ctx->models, name) : NULL;
    model_registry_release(e);
    return e != NULL;
}

/* The --models-dir models not loaded: each <name>.gguf, and each
 * directory with a config.json, as a request names it. */
static void models_dir_entries(ApiContext *ctx, JsonBuf *jb, int *first) {
    xtc_fs_dir_t *d = NULL;
    if (!ctx->models_dir || xtc_fs_dir_open(ctx->models_dir, &d) != XTC_OK) return;
    const char *f;
    char path[4096];
    while (xtc_fs_dir_next(d, &f) == XTC_OK && f) {
        if (f[0] == '.') continue;
        OModel m;
        memset(&m, 0, sizeof(m));
        size_t n = strlen(f);
        snprintf(path, sizeof(path), "%s/%s", ctx->models_dir, f);
        xtc_fs_stat_t st = XTC_FS_STAT_INIT;
        if (xtc_fs_stat(path, &st) != XTC_OK) continue;
        if (st.is_dir) {
            char cfg[4200];
            snprintf(cfg, sizeof(cfg), "%s/config.json", path);
            if (!xtc_fs_exists(cfg)) continue;
            snprintf(m.name, sizeof(m.name), "%s", f);
        } else if (n > 5 && strcmp(f + n - 5, ".gguf") == 0) {
            snprintf(m.name, sizeof(m.name), "%.*s", (int)(n - 5), f);
        } else {
            continue;
        }
        if (is_loaded(ctx, m.name) || strcmp(m.name, api_model_id(ctx)) == 0) continue;
        m.path = path;
        model_entry(jb, &m, 0, *first);
        *first = 0;
    }
    xtc_fs_dir_close(d);
}

char *ollama_models_json(ApiContext *ctx, int loaded_only) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"models\":[");
    int first = 1;
    /* A server started with only --models-dir has no primary to list. */
    if (ctx->cfg) {
        OModel p = primary(ctx);
        model_entry(&jb, &p, loaded_only, 1);
        first = 0;
    }
    ModelInfo info[32];
    int n = ctx->models_on ? model_registry_list(&ctx->models, info, 32) : 0;
    for (int i = 0; i < n; i++) {
        ModelEntry *e = model_registry_acquire(&ctx->models, info[i].name);
        if (!e) continue;   /* unloaded since */
        OModel m = served(e);
        model_entry(&jb, &m, loaded_only, first);
        first = 0;
        model_registry_release(e);
    }
    if (!loaded_only) models_dir_entries(ctx, &jb, &first);
    jb_raw(&jb, "]}");
    return jb_finish(&jb);
}

/* Element i of an array value at *p (advanced past it), as JSON. Returns
 * 0, or -1 for an element type it does not list. */
static int meta_element(JsonBuf *jb, GGUFValType t, const uint8_t **p) {
    if (t == GGUF_VAL_STRING) {
        uint64_t len;
        memcpy(&len, *p, 8);
        char *s = (char *)malloc((size_t)len + 1);
        if (!s) { jb->err = 1; return -1; }
        memcpy(s, *p + 8, (size_t)len);
        s[len] = '\0';
        jb_str(jb, s);
        free(s);
        *p += 8 + len;
        return 0;
    }
    if (t == GGUF_VAL_INT32 || t == GGUF_VAL_UINT32 || t == GGUF_VAL_FLOAT32) {
        int32_t i;
        uint32_t u;
        float f;
        memcpy(&i, *p, 4);
        memcpy(&u, *p, 4);
        memcpy(&f, *p, 4);
        if (t == GGUF_VAL_INT32) jb_int(jb, i);
        else if (t == GGUF_VAL_UINT32) jb_int(jb, u);
        else jb_num(jb, f);
        *p += 4;
        return 0;
    }
    return -1;
}

/* One metadata value as JSON: scalars as they are, strings escaped,
 * arrays as [] unless verbose (Ollama's maxArraySize 0) and then their
 * numbers or strings (at most 1M elements). */
static void meta_value(JsonBuf *jb, const GGUFMeta *m, int verbose) {
    char num[48];
    switch (m->val_type) {
    case GGUF_VAL_UINT8:  jb_int(jb, m->val.u8); return;
    case GGUF_VAL_INT8:   jb_int(jb, m->val.i8); return;
    case GGUF_VAL_UINT16: jb_int(jb, m->val.u16); return;
    case GGUF_VAL_INT16:  jb_int(jb, m->val.i16); return;
    case GGUF_VAL_UINT32: jb_int(jb, m->val.u32); return;
    case GGUF_VAL_INT32:  jb_int(jb, m->val.i32); return;
    case GGUF_VAL_UINT64:
        snprintf(num, sizeof(num), "%llu", (unsigned long long)m->val.u64);
        jb_raw(jb, num);
        return;
    case GGUF_VAL_INT64:  jb_int(jb, (long long)m->val.i64); return;
    case GGUF_VAL_FLOAT32: jb_num(jb, m->val.f32); return;
    case GGUF_VAL_FLOAT64: jb_num(jb, m->val.f64); return;
    case GGUF_VAL_BOOL:   jb_bool(jb, m->val.boolean); return;
    case GGUF_VAL_STRING: jb_str(jb, m->val.string.str); return;
    case GGUF_VAL_ARRAY:  break;
    }
    jb_raw(jb, "[");
    uint64_t count = verbose ? m->val.array.count : 0;
    if (count > (1u << 20)) count = 1u << 20;
    const uint8_t *p = (const uint8_t *)m->val.array.data;
    for (uint64_t i = 0; p && i < count; i++) {
        if (i) jb_raw(jb, ",");
        /* shortcut: another element type ends the list in a null; add it if a client reads one. */
        if (meta_element(jb, m->val.array.elem_type, &p) != 0) {
            jb_raw(jb, "null");
            break;
        }
    }
    jb_raw(jb, "]");
}

/* Ollama's capabilities: completion for a model that generates, tools when
 * its template reads them, thinking when it thinks, embedding. */
static void capabilities_json(JsonBuf *jb, const OModel *m) {
    const char *tmpl = m->tok ? m->tok->chat_template : NULL;
    int emb = m->cfg && m->hdr && (m->cfg->is_encoder || (m->cfg->pooling >= ENC_POOL_MEAN &&
                                                          m->cfg->pooling <= ENC_POOL_LAST));
    jb_raw(jb, ",\"capabilities\":[");
    int n = 0;
    if (m->cfg && !m->cfg->is_encoder) { jb_raw(jb, "\"completion\""); n++; }
    if (tmpl && tool_template_reads_tools(tmpl)) { jb_raw(jb, n++ ? ",\"tools\"" : "\"tools\""); }
    if (tmpl && strstr(tmpl, "<think>")) { jb_raw(jb, n++ ? ",\"thinking\"" : "\"thinking\""); }
    if (emb) jb_raw(jb, n ? ",\"embedding\"" : "\"embedding\"");
    jb_raw(jb, "]");
}

static char *error_json(const char *msg) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"error\":"); jb_str(&jb, msg); jb_raw(&jb, "}");
    return jb_finish(&jb);
}

/* The show body for m. */
static char *show_body(const OModel *m, int verbose) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"modelfile\":\"\",\"parameters\":\"\",");
    const char *tmpl = m->tok && m->tok->chat_template ? m->tok->chat_template : "";
    jb_key(&jb, "template"); jb_str(&jb, tmpl);
    char at[48];
    xtc_fs_stat_t st = XTC_FS_STAT_INIT;
    int64_t mtime = m->path && xtc_fs_stat(m->path, &st) == XTC_OK ? st.mtime_ns : 0;
    dialect_ollama_time(mtime, at, sizeof(at));
    jb_raw(&jb, ","); jb_key(&jb, "modified_at"); jb_str(&jb, at);
    details_json(&jb, m);
    jb_raw(&jb, ",\"model_info\":{");
    const GGUFHeader *h = m->hdr;
    int n = 0;
    for (uint64_t i = 0; h && i < h->n_meta; i++) {
        const GGUFMeta *e = &h->meta[i];
        /* As Ollama: no general.name, and the template has its own field. */
        if (strcmp(e->key, "general.name") == 0 || strcmp(e->key, "tokenizer.chat_template") == 0)
            continue;
        if (n++) jb_raw(&jb, ",");
        jb_key(&jb, e->key);
        meta_value(&jb, e, verbose);
    }
    jb_raw(&jb, "}");
    capabilities_json(&jb, m);
    jb_raw(&jb, "}");
    return jb_finish(&jb);
}

char *ollama_show_json(ApiContext *ctx, const char *name, int verbose, int *status) {
    char want[160];
    snprintf(want, sizeof(want), "%s", name ? name : "");
    size_t wl = strlen(want);
    if (wl > 7 && strcmp(want + wl - 7, ":latest") == 0) want[wl - 7] = '\0';
    *status = 200;
    ModelEntry *e = ctx->models_on && want[0] ? model_registry_acquire(&ctx->models, want) : NULL;
    if (e) {
        OModel m = served(e);
        char *out = show_body(&m, verbose);
        model_registry_release(e);
        return out;
    }
    /* A server of one model runs any name, as the chat route does; with
     * served models only the primary's own name is the primary. */
    if (ctx->cfg && (!ctx->models_on || !want[0] || strcmp(want, api_model_id(ctx)) == 0)) {
        OModel p = primary(ctx);
        return show_body(&p, verbose);
    }
    /* A --models-dir file not loaded yet: its file alone (the header). */
    char path[4096], cfg[4200];
    if (ctx->models_dir && want[0] && !strchr(want, '/') && !strchr(want, '\\') && want[0] != '.') {
        snprintf(path, sizeof(path), "%s/%s.gguf", ctx->models_dir, want);
        snprintf(cfg, sizeof(cfg), "%s/%s/config.json", ctx->models_dir, want);
        int file = xtc_fs_exists(path), dir = !file && xtc_fs_exists(cfg);
        if (dir) snprintf(path, sizeof(path), "%s/%s", ctx->models_dir, want);
        if (file || dir) {
            OModel m;
            memset(&m, 0, sizeof(m));
            snprintf(m.name, sizeof(m.name), "%s", want);
            m.path = path;
            return show_body(&m, verbose);
        }
    }
    *status = 404;
    char msg[256];
    snprintf(msg, sizeof(msg), "model '%.160s' not found (GET /api/tags lists them)", want);
    return error_json(msg);
}

char *ollama_version_json(const char *davros) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"version\":\"" OLLAMA_API_VERSION "\",");
    jb_key(&jb, "davros"); jb_str(&jb, davros);
    jb_raw(&jb, "}");
    return jb_finish(&jb);
}

char *ollama_embed_to_openai(const char *body, char *model, size_t model_size, const char **param,
                             char *why, size_t why_size) {
    JsonValue *req = json_value_parse(body, strlen(body), NULL, NULL, 0);
    *param = NULL;
    model[0] = '\0';
    if (!req || req->type != JV_OBJ) {
        json_value_free(req);
        snprintf(why, why_size, "Invalid JSON in request body");
        return NULL;
    }
    const JsonValue *mv = json_value_get(req, "model");
    if (mv && mv->type == JV_STR) snprintf(model, model_size, "%s", mv->s);
    const JsonValue *in = json_value_get(req, "input");
    int ok = in && (in->type == JV_STR || in->type == JV_ARR);
    for (int i = 0; ok && in->type == JV_ARR && i < in->n; i++) ok = in->v[i].type == JV_STR;
    char *out = NULL;
    if (!ok) {
        *param = "input";
        snprintf(why, why_size, in && (in->type == JV_OBJ || in->type == JV_ARR)
                 ? "input must be text or a list of text (images and audio are not supported)"
                 : "input must be a string or a list of strings");
    } else {
        char *text = json_value_dump(in);
        JsonBuf jb;
        jb_init(&jb);
        jb_raw(&jb, "{\"input\":"); jb_raw(&jb, text ? text : "\"\"");
        const JsonValue *dm = json_value_get(req, "dimensions");
        char *dims = dm && dm->type == JV_NUM ? json_value_dump(dm) : NULL;
        if (dims) { jb_raw(&jb, ",\"dimensions\":"); jb_raw(&jb, dims); }
        jb_raw(&jb, "}");
        free(text);
        free(dims);
        out = jb_finish(&jb);
        if (!out) snprintf(why, why_size, "out of memory");
    }
    json_value_free(req);
    return out;
}

char *ollama_embed_json(const char *openai, const char *model, int64_t total_ns) {
    JsonValue *r = openai ? json_value_parse(openai, strlen(openai), NULL, NULL, 0) : NULL;
    const JsonValue *data = json_value_get(r, "data");
    if (!data || data->type != JV_ARR) { json_value_free(r); return NULL; }
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{"); jb_key(&jb, "model"); jb_str(&jb, model);
    jb_raw(&jb, ",\"embeddings\":[");
    for (int i = 0; i < data->n; i++) {
        char *v = json_value_dump(json_value_get(&data->v[i], "embedding"));
        if (i) jb_raw(&jb, ",");
        jb_raw(&jb, v ? v : "[]");
        free(v);
    }
    const JsonValue *pt = json_value_get(json_value_get(r, "usage"), "prompt_tokens");
    jb_raw(&jb, "],"); jb_key(&jb, "total_duration"); jb_int(&jb, total_ns);
    jb_raw(&jb, ",\"load_duration\":0,"); jb_key(&jb, "prompt_eval_count");
    jb_int(&jb, pt && pt->type == JV_NUM ? atoll(pt->s) : 0);
    jb_raw(&jb, "}");
    json_value_free(r);
    return jb_finish(&jb);
}
