/*
 * tools/ov_prefill.c: a dense model's prompt on the Intel NPU through
 * OpenVINO, against davros's CPU forward pass (docs/design/npu-openvino.md,
 * ROADMAP 5.7).
 *
 * The tool builds the model's graph with ov/ov_graph (every layer, static
 * shapes, the KV cache as inputs and outputs) for chunks of C rows and runs
 * a prompt of up to 2C tokens through it: the first chunk at position 0 with
 * no past (P = 0), the second at position C reading the first chunk's K and
 * V (P = C), as the davros-openvino module runs prompt chunks. Tokens are
 * embedded on the host; the hidden states come back before the final norm
 * and the tool runs the head.
 *
 * Checked against davros's transformer_forward_multi_rows over the same
 * rows, in one step: per chunk the worst cosine of every row's hidden state
 * (after the last layer), and the last row's logits (argmax). The reference
 * runs F32 activations: Q8_0 on its F32-activation kernel, K-quant
 * projections as the graph holds them (kquant_reference).
 *   DAVROS_OV_REF_F32=1 makes the K-quant reference exact F32 instead.
 *
 *   ov_prefill <model.gguf> [chunks 1|2] [chunk] [threads] [device] [prompt]
 *     defaults: 2 256 8 NPU "The capital of France is"
 *   DAVROS_OV_FILL=1 repeats the prompt to fill every chunk (full-chunk timing).
 *   DAVROS_OV_PROFILE=1 compiles with PERF_COUNT and prints the device time
 *   per op type and the slowest nodes of the last chunk.
 *   DAVROS_OV_PRECISION=f16|f32 sets INFERENCE_PRECISION_HINT.
 *   DAVROS_OV_CONFIG="KEY=VALUE,KEY=VALUE" passes more compile properties
 *   (e.g. NPU_USE_NPUW=YES,NPUW_FOLD=YES).
 *
 * Exits 0 when the device matches (worst row cosine > 0.999 and the same
 * argmax for each chunk), 1 otherwise, 77 when OpenVINO does not list the
 * device.
 */
#include "backend/q4k_x8.h"
#include "backend/to_q8_0.h"
#include "cli/model_load.h"
#include "core/gguf_quant.h"
#include "math/simd_dispatch.h"
#include "memory/mapped_file.h"
#include "ov/ov_graph.h"
#include "runtime/xtc_rt.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_gguf.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/forward.h"

#include <xtc.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Last: on Windows it defines BOOLEAN as its own enumerator, which breaks
 * <windows.h> included after it. */
#include <openvino/c/openvino.h>

#define RUNS 5

static double now_s(void) { return (double)xtc_clock_mono() / 1e9; }

#define OV_OK(call)                                                                   \
    do {                                                                              \
        if ((call) != OK) {                                                           \
            fprintf(stderr, "%s failed: %s\n", #call, ov_get_last_err_msg());         \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

/* Per row: cosine and relative L2 of a against b. Returns the worst cosine. */
static int g_worst_row;   /* compare()'s worst row, for the printout */

static double compare(const float *a, const float *b, int rows, int D, double *worst_l2) {
    double worst = 1.0;
    *worst_l2 = 0;
    g_worst_row = 0;
    for (int r = 0; r < rows; r++) {
        double ab = 0, aa = 0, bb = 0, dd = 0;
        for (int i = 0; i < D; i++) {
            double x = a[(size_t)r * D + i], y = b[(size_t)r * D + i];
            ab += x * y; aa += x * x; bb += y * y; dd += (x - y) * (x - y);
        }
        double c = ab / (sqrt(aa * bb) + 1e-30), e = sqrt(dd / (bb + 1e-30));
        if (c < worst) {
            worst = c;
            g_worst_row = r;
        }
        if (e > *worst_l2) *worst_l2 = e;
    }
    return worst;
}

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

/* The head on one hidden state h: final norm, then the classifier with the
 * output weight (or the tied embedding) dequantized row by row. */
static void head_logits(const LoadedModel *M, const float *h_in, float *out) {
    const int D = M->config.dim, V = M->config.vocab_size;
    float *h = (float *)malloc((size_t)D * sizeof(float)), *row = (float *)malloc((size_t)D * sizeof(float));
    double ss = 0;
    for (int i = 0; i < D; i++) ss += (double)h_in[i] * h_in[i];
    float inv = 1.0f / sqrtf((float)(ss / D) + M->config.rms_norm_eps);
    for (int i = 0; i < D; i++) h[i] = h_in[i] * inv * M->weights.rms_final_weight[i];
    const GGUFTensor *t = gguf_find_tensor(&M->gguf_hdr, "output.weight");
    if (!t) t = gguf_find_tensor(&M->gguf_hdr, "token_embd.weight");
    size_t rb = t->size_bytes / (size_t)V;   /* bytes per row; padding sits at the end */
    for (int v = 0; v < V; v++) {
        (void)gguf_dequant(row, (const uint8_t *)t->data + (size_t)v * rb, (int)t->type, (size_t)D);
        double acc = 0;
        for (int i = 0; i < D; i++) acc += (double)row[i] * h[i];
        out[v] = (float)acc;
    }
    free(h);
    free(row);
}

/* The CPU's K-quant kernels (Q4_K, its x8 repack, Q6_K, Q5_K, Q3_K, Q2_K)
 * round activations to 8 bits and have no F32-activation form. For a
 * like-for-like reference their projections become the weights the graph
 * holds (ov_graph.h: dequantized, then i8 blocks of 32 with an f16 scale,
 * amax / 127), as Q8_0 for the CPU's F32-activation Q8_0 kernel; with
 * DAVROS_OV_REF_F32=1 they become exact F32 instead, which also measures
 * that requantization. The graph is built before this, from the loaded
 * weights. Returns the number of projections converted. */
static int kquant_reference(const Config *c, TransformerWeights *w) {
    const int L = c->n_layers, dim = c->dim, hd = dim / c->n_heads;
    const int qd = c->n_heads * hd, kvd = c->n_kv_heads * hd, hid = c->hidden_dim;
    const int as_f32 = getenv("DAVROS_OV_REF_F32") != NULL;
    tn_i8 **fs[7] = { w->wq, w->wk, w->wv, w->wo, w->w1, w->w2, w->w3 };
    int *ts[7] = { w->wq_type, w->wk_type, w->wv_type, w->wo_type, w->w1_type, w->w2_type, w->w3_type };
    const int ns[7] = { dim, dim, dim, qd, dim, hid, dim }, ds[7] = { qd, kvd, kvd, dim, hid, dim, hid };
    int done = 0;
    for (int i = 0; i < 7; i++)
        for (int l = 0; l < L; l++) {
            const int t = ts[i][l];
            const int gt = t == WEIGHT_TYPE_Q4K || t == WEIGHT_TYPE_Q4K_X8 ? GGUF_TYPE_Q4_K
                         : t == WEIGHT_TYPE_Q6K ? GGUF_TYPE_Q6_K : t == WEIGHT_TYPE_Q5K ? GGUF_TYPE_Q5_K
                         : t == WEIGHT_TYPE_Q3K ? GGUF_TYPE_Q3_K : t == WEIGHT_TYPE_Q2K ? GGUF_TYPE_Q2_K : -1;
            if (gt < 0) continue;
            const size_t e = (size_t)ns[i] * ds[i];
            float *f = (float *)malloc(e * sizeof(float));
            unsigned char *rows = t == WEIGHT_TYPE_Q4K_X8 ? (unsigned char *)malloc(e / 256 * 144) : NULL;
            if (!f || (t == WEIGHT_TYPE_Q4K_X8 && !rows)) { fprintf(stderr, "out of memory\n"); exit(1); }
            if (rows) dv_q4k_unpack_x8(rows, (const unsigned char *)fs[i][l], ns[i], ds[i]);
            if (gguf_dequant(f, rows ? (const void *)rows : (const void *)fs[i][l], gt, e) != 0) {
                fprintf(stderr, "dequant\n");
                exit(1);
            }
            free(rows);
            /* shortcut: the old pointers and the copies leak; the tool exits after one comparison. */
            if (as_f32) {
                fs[i][l] = (tn_i8 *)f;
                ts[i][l] = WEIGHT_TYPE_F32;
            } else {
                unsigned char *q = (unsigned char *)malloc(e / 32 * 34);
                if (!q) { fprintf(stderr, "out of memory\n"); exit(1); }
                for (size_t b = 0; b < e / 32; b++) {
                    const float *x = f + b * 32;
                    float amax = 0.0f;
                    for (int k = 0; k < 32; k++) amax = fmaxf(amax, fabsf(x[k]));
                    const float sc = amax / 127.0f, inv = sc != 0.0f ? 1.0f / sc : 0.0f;
                    uint16_t h = dv_float_to_half(sc);
                    memcpy(q + b * 34, &h, 2);
                    for (int k = 0; k < 32; k++) q[b * 34 + 2 + k] = (unsigned char)(int8_t)roundf(x[k] * inv);
                }
                free(f);
                fs[i][l] = (tn_i8 *)q;
                ts[i][l] = WEIGHT_TYPE_Q8_0;
            }
            done++;
        }
    return done;
}

/* davros on the CPU: n rows at positions 0 .. n-1 through every layer, one
 * step; hidden states after the last layer into hidden ([n][dim]). */
static double cpu_run(LoadedModel *M, const int *tok, int n, ThreadPool *tp, float *hidden) {
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    if (spec_batch_scratch_alloc(&sb, &M->config, n) != TN_OK) { fprintf(stderr, "scratch\n"); exit(1); }
    RunState **st = (RunState **)malloc((size_t)n * sizeof(RunState *));
    int *pos = (int *)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; i++) { st[i] = M->state; pos[i] = i; }
    double t0 = now_s();
    TernaryError e = transformer_forward_multi_rows(tok, NULL, pos, st, n, 0, NULL, &M->config,
                                                    &M->weights, &sb, &M->moe_config, tp, NULL);
    double t = now_s() - t0;
    if (e != TN_OK) { fprintf(stderr, "cpu forward: %s\n", tn_error_str(e)); exit(1); }
    memcpy(hidden, sb.x, (size_t)n * M->config.dim * sizeof(float));
    spec_batch_scratch_free(&sb);
    free(st); free(pos);
    return t;
}

/* DAVROS_OV_PROFILE: the last run's device time summed per (op type,
 * kernel), the 16 largest first. */
typedef struct { char key[96]; long long us; int n; } ProfRow;

static int prof_cmp(const void *a, const void *b) {
    long long x = ((const ProfRow *)a)->us, y = ((const ProfRow *)b)->us;
    return x < y ? 1 : x > y ? -1 : 0;
}

/* One executed node of the profile, for the slowest-nodes list. */
typedef struct { long long us; const char *name, *type, *exec; } ProfNode;

static int node_cmp(const void *a, const void *b) {
    long long x = ((const ProfNode *)a)->us, y = ((const ProfNode *)b)->us;
    return x < y ? 1 : x > y ? -1 : 0;
}

/* The slowest executed nodes, with the IR shape of the op a node name
 * "l<id>" came from (ovir_op names its layers so). */
static void print_slowest(const ov_profiling_info_list_t *pl, const OvIr *ir) {
    ProfNode *v = (ProfNode *)calloc(pl->size + 1, sizeof(ProfNode));
    int n = 0;
    for (size_t i = 0; v && i < pl->size; i++) {
        const ov_profiling_info_t *p = &pl->profiling_infos[i];
        if (p->status != EXECUTED) continue;
        ProfNode e = { p->real_time, p->node_name, p->node_type, p->exec_type };
        v[n++] = e;
    }
    if (v) qsort(v, (size_t)n, sizeof(ProfNode), node_cmp);
    for (int k = 0; k < n && k < 12; k++) {
        char shape[96] = "";
        int id = -1;
        if (v[k].name && sscanf(v[k].name, "l%d", &id) == 1 && id >= 0 && id < ir->n_nodes) {
            const OvIrNode *nd = &ir->nodes[id];
            int len = 0;
            for (int d = 0; d < nd->rank && len < (int)sizeof(shape) - 24; d++)
                len += snprintf(shape + len, sizeof(shape) - (size_t)len, d ? "x%lld" : "[%lld",
                                (long long)nd->dims[d]);
            if (len) snprintf(shape + len, sizeof(shape) - (size_t)len, "]");
        }
        printf("  %8.3f ms  %-28.28s %s / %s %s\n", v[k].us / 1e3, v[k].name ? v[k].name : "?",
               v[k].type ? v[k].type : "?", v[k].exec ? v[k].exec : "?", shape);
    }
    free(v);
}

static void print_profile(ov_infer_request_t *rq, const OvIr *ir) {
    ov_profiling_info_list_t pl = { 0 };
    if (ov_infer_request_get_profiling_info(rq, &pl) != OK) {
        printf("profile: %s\n", ov_get_last_err_msg());
        return;
    }
    ProfRow *r = (ProfRow *)calloc(pl.size + 1, sizeof(ProfRow));
    int nr = 0;
    long long total = 0;
    for (size_t i = 0; r && i < pl.size; i++) {
        const ov_profiling_info_t *p = &pl.profiling_infos[i];
        if (p->status != EXECUTED) continue;
        char key[96];
        snprintf(key, sizeof(key), "%s / %s", p->node_type ? p->node_type : "?",
                 p->exec_type ? p->exec_type : "?");
        int k = 0;
        while (k < nr && strcmp(r[k].key, key) != 0) k++;
        if (k == nr) { snprintf(r[nr].key, sizeof(r[nr].key), "%s", key); nr++; }
        r[k].us += p->real_time;
        r[k].n++;
        total += p->real_time;
    }
    if (r) qsort(r, (size_t)nr, sizeof(ProfRow), prof_cmp);
    printf("profile: %zu nodes, %.2f ms device time in executed nodes\n", pl.size, total / 1e3);
    for (int k = 0; k < nr && k < 16; k++)
        printf("  %8.2f ms %5.1f%% %5d x  %s\n", r[k].us / 1e3, total ? 100.0 * r[k].us / total : 0.0,
               r[k].n, r[k].key);
    free(r);
    printf("profile: the slowest nodes\n");
    print_slowest(&pl, ir);
    ov_profiling_info_list_free(&pl);
}


/* One compiled graph (C rows, P past positions) and its request. */
typedef struct {
    ov_model_t          *model;
    ov_compiled_model_t *cm;
    ov_infer_request_t  *rq;
    ov_tensor_t         *wt;
    OvIr                 ir;
    double               compile_s;
} Graph;

static const char *g_dev;

/* Builds, reads and compiles the graph for (C, P) on g_dev. */
static void graph_make(Graph *g, ov_core_t *core, const LoadedModel *M, int C, int P,
                       const char *cache, int prof) {
    char err[256] = "";
    memset(g, 0, sizeof(*g));
    double t0 = now_s();
    if (ov_graph_build(&g->ir, &M->config, &M->weights, C, P, gguf_dequant, err, sizeof(err)) != 0) {
        fprintf(stderr, "graph: %s\n", err);
        exit(1);
    }
    size_t xml_len = 0;
    char *xml = ovir_finish(&g->ir, &xml_len);
    if (!xml) { fprintf(stderr, "graph: out of memory\n"); exit(1); }
    printf("IR (C %d, P %d): %d nodes, %.1f KB of XML, %.1f MB of weights, built in %.2f s\n", C, P,
           g->ir.n_nodes, xml_len / 1024.0, g->ir.w_n / 1e6, now_s() - t0);
    int64_t wd = (int64_t)g->ir.w_n;
    ov_shape_t ws;
    OV_OK(ov_shape_create(1, &wd, &ws));
    OV_OK(ov_tensor_create_from_host_ptr(U8, ws, g->ir.w, &g->wt));
    ov_shape_free(&ws);
    OV_OK(ov_core_read_model_from_memory_buffer(core, xml, xml_len, g->wt, &g->model));
    free(xml);
    /* The compile properties: the cache, then the optional ones. */
    ov_property_t props[16];
    size_t np = 0;
    props[np].key = ov_property_key_cache_dir; props[np++].value = cache;
    const char *prec = getenv("DAVROS_OV_PRECISION");
    if (prof) { props[np].key = ov_property_key_enable_profiling; props[np++].value = "YES"; }
    if (prec) { props[np].key = ov_property_key_hint_inference_precision; props[np++].value = prec; }
    static char extra[1024];
    snprintf(extra, sizeof(extra), "%s", getenv("DAVROS_OV_CONFIG") ? getenv("DAVROS_OV_CONFIG") : "");
    for (char *kv = strtok(extra, ","); kv && np < 16; kv = strtok(NULL, ",")) {
        char *eq = strchr(kv, '=');
        if (!eq) continue;
        *eq = '\0';
        props[np].key = kv;
        props[np++].value = eq + 1;
    }
    t0 = now_s();
    OV_OK(ov_core_compile_model_props(core, g->model, g_dev, np, props, &g->cm));
    g->compile_s = now_s() - t0;
    printf("%s: graph (C %d, P %d) compiled in %.2f s\n", g_dev, C, P, g->compile_s);
    OV_OK(ov_compiled_model_create_infer_request(g->cm, &g->rq));
}

static void graph_free(Graph *g) {
    ov_infer_request_free(g->rq);
    ov_compiled_model_free(g->cm);
    ov_model_free(g->model);
    ov_tensor_free(g->wt);
    ovir_free(&g->ir);
}

/* Copies n floats into the request's input i. */
static void set_input(ov_infer_request_t *rq, size_t i, const float *src, size_t n) {
    ov_tensor_t *t = NULL;
    void *p = NULL;
    OV_OK(ov_infer_request_get_input_tensor_by_index(rq, i, &t));
    OV_OK(ov_tensor_data(t, &p));
    memcpy(p, src, n * sizeof(float));
    ov_tensor_free(t);
}

/* The request's output i's data (valid until the next infer). */
static float *output(ov_infer_request_t *rq, size_t i) {
    ov_tensor_t *t = NULL;
    void *p = NULL;
    OV_OK(ov_infer_request_get_output_tensor_by_index(rq, i, &t));
    OV_OK(ov_tensor_data(t, &p));
    ov_tensor_free(t);
    return (float *)p;
}

/* Runs chunk k (rows [k C, k C + n) of tok) through g, past K/V from kvp
 * ([layers][2][KV][P][hd], NULL for P = 0); the hidden states into h
 * ([C][dim]) and the chunk's K/V appended into kvp's next C positions
 * when kv_out is not NULL ([layers][2][KV][C][hd]). Returns the median
 * seconds of RUNS runs. */
static double chunk_run(Graph *g, const LoadedModel *M, const int *tok, int C, int P, int pos0, int n,
                        const float *kvp, float *h, float *kv_out) {
    const Config *cfg = &M->config;
    const int D = cfg->dim, hd = D / cfg->n_heads, L = cfg->n_layers;
    const size_t qw = (size_t)cfg->n_heads * hd, kw = (size_t)cfg->n_kv_heads * hd;
    float *x = (float *)calloc((size_t)C * D, sizeof(float));
    float *cq = (float *)malloc((size_t)C * qw * sizeof(float)), *sq = (float *)malloc((size_t)C * qw * sizeof(float));
    float *ck = (float *)malloc((size_t)C * kw * sizeof(float)), *sk = (float *)malloc((size_t)C * kw * sizeof(float));
    float *mask = (float *)malloc((size_t)C * (P + C) * sizeof(float));
    for (int i = 0; i < n; i++) transformer_embed_token(x + (size_t)i * D, tok[i], cfg, &M->weights);
    ov_graph_rope(cfg, M->state->rope_freq, C, pos0, n, cq, sq, ck, sk);
    ov_graph_mask(C, P, pos0, n, mask);
    set_input(g->rq, OV_GRAPH_IN_X, x, (size_t)C * D);
    set_input(g->rq, OV_GRAPH_IN_CQ, cq, (size_t)C * qw);
    set_input(g->rq, OV_GRAPH_IN_SQ, sq, (size_t)C * qw);
    set_input(g->rq, OV_GRAPH_IN_CK, ck, (size_t)C * kw);
    set_input(g->rq, OV_GRAPH_IN_SK, sk, (size_t)C * kw);
    set_input(g->rq, OV_GRAPH_IN_MASK, mask, (size_t)C * (P + C));
    const size_t past = (size_t)cfg->n_kv_heads * P * hd;
    for (int i = 0; P && i < 2 * L; i++) set_input(g->rq, OV_GRAPH_IN_PAST + (size_t)i, kvp + (size_t)i * past, past);
    double t[RUNS];
    for (int r = 0; r < RUNS; r++) {
        double a = now_s();
        OV_OK(ov_infer_request_infer(g->rq));
        t[r] = now_s() - a;
    }
    for (int i = 0; i < RUNS; i++)
        for (int j = i + 1; j < RUNS; j++) if (t[j] < t[i]) { double s = t[i]; t[i] = t[j]; t[j] = s; }
    memcpy(h, output(g->rq, 0), (size_t)C * D * sizeof(float));
    for (int i = 0; kv_out && i < 2 * L; i++)
        memcpy(kv_out + (size_t)i * cfg->n_kv_heads * C * hd, output(g->rq, 1 + (size_t)i),
               (size_t)cfg->n_kv_heads * C * hd * sizeof(float));
    free(x); free(cq); free(sq); free(ck); free(sk); free(mask);
    return t[RUNS / 2];
}

int main(int argc, char **argv) {
#if defined(_WIN32)
    davros_rt_power_throttling_off();   /* time the CPU at full clock, as davros runs */
#endif
    if (argc < 2) {
        fprintf(stderr, "usage: ov_prefill <model.gguf> [chunks 1|2] [chunk] [threads] [device] [prompt]\n");
        return 1;
    }
    int chunks = argc > 2 ? atoi(argv[2]) : 2, C = argc > 3 ? atoi(argv[3]) : 256;
    int threads = argc > 4 ? atoi(argv[4]) : 8;
    g_dev = argc > 5 ? argv[5] : "NPU";
    const char *prompt = argc > 6 ? argv[6] : "The capital of France is";
    if (chunks != 1 && chunks != 2) chunks = 2;
    tn_simd_init();
    tn_q8_0_f32_activations = 1;   /* the device runs f32 activations; compare like for like */

    /* Step 1: the model and the prompt's tokens. */
    ThreadPool *tp = threadpool_create(threads);
    static LoadedModel M;
    memset(&M, 0, sizeof(M));
    if (load_gguf_model(&M, argv[1], false, chunks * C + 8, tp, false) != TN_OK) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }
    mapped_file_read_in();   /* as the CLI and the server do once start-up has sized the KV */
    const char *why = ov_graph_supported(&M.config, &M.weights, &M.moe_config);
    if (why) { printf("model not supported by the OpenVINO graph: %s\n", why); return 1; }
    /* DAVROS_OV_TEST_YARN=<factor>: YaRN RoPE on the loaded model (factor,
     * the original context its own), for the CPU and the graph alike: a check
     * of the graph's YaRN tables on a model that has none. */
    const char *yf = getenv("DAVROS_OV_TEST_YARN");
    if (yf && atof(yf) > 1.0) {
        M.config.rope_freq_scale = 1.0f / (float)atof(yf);
        M.config.rope_yarn_ext_factor = 1.0f;
        printf("YaRN on: factor %.1f, original context %d\n", atof(yf), M.config.rope_orig_ctx_len);
    }
    /* DAVROS_OV_LAYERS=<n>: the first n layers only, in the graph and the
     * CPU alike, so a run per n finds the first layer whose hidden states
     * part. */
    const char *lc = getenv("DAVROS_OV_LAYERS");
    if (lc && atoi(lc) > 0 && atoi(lc) < M.config.n_layers) M.config.n_layers = atoi(lc);
    static Tokenizer tk;
    if (tokenizer_load_from_gguf(&tk, &M.gguf_hdr) != TN_OK) { fprintf(stderr, "tokenizer\n"); return 1; }
    int N = chunks * C;
    int *tok = (int *)malloc((size_t)N * sizeof(int));
    int n = tokenizer_encode(&tk, prompt, strlen(prompt), tok, N);
    if (n <= 0) { fprintf(stderr, "prompt: no tokens\n"); return 1; }
    if (getenv("DAVROS_OV_FILL")) {
        for (int i = n; i < N; i++) tok[i] = tok[i % n];
        n = N;
    }
    /* A short prompt in two chunks: the first chunk takes all but its last
     * rows, so the second has something to attend to. */
    int n1 = chunks == 1 ? (n < C ? n : C) : (n > C ? C : n - n / 2), n2 = n - n1;
    if (chunks == 2 && (n2 < 1 || n2 > C)) { fprintf(stderr, "prompt: %d tokens for 2 x %d\n", n, C); return 1; }
    if (chunks == 1) n = n1;
    const int D = M.config.dim, V = M.config.vocab_size, L = M.config.n_layers;
    const int hd = D / M.config.n_heads;
    printf("model %s: %d layers, dim %d, heads %d/%d, ffn %d; prompt %d tokens (%d + %d), chunk %d\n",
           argv[1], L, D, M.config.n_heads, M.config.n_kv_heads, M.config.hidden_dim, n, n1, n2, C);

    /* Step 2: OpenVINO and the graphs: P = 0, and P = C for the second chunk. */
    ov_core_t *core = NULL;
    OV_OK(ov_core_create(&core));
    ov_available_devices_t devs = { 0 };
    OV_OK(ov_core_get_available_devices(core, &devs));
    int listed = 0;
    for (size_t i = 0; i < devs.size; i++)
        if (strncmp(devs.devices[i], g_dev, strlen(g_dev)) == 0) listed = 1;
    if (!listed) { printf("%s not listed by OpenVINO\n", g_dev); return 77; }
    const char *cache = getenv("DAVROS_OV_CACHE") ? getenv("DAVROS_OV_CACHE") : "ov_cache";
    int prof = getenv("DAVROS_OV_PROFILE") != NULL;
    Graph g0, g1;
    graph_make(&g0, core, &M, C, 0, cache, prof && chunks == 1);
    if (chunks == 2) graph_make(&g1, core, &M, C, C, cache, prof);

    /* Step 3: the chunks. The first one's K/V becomes the second's past
     * (its first n1 positions; the rest, padding rows, is masked). */
    const size_t kvc = (size_t)2 * L * M.config.n_kv_heads * C * hd;
    float *h = (float *)malloc((size_t)N * D * sizeof(float));
    float *kv = (float *)malloc(kvc * sizeof(float));
    double t0 = chunk_run(&g0, &M, tok, C, 0, 0, n1, NULL, h, kv);
    printf("%s: chunk 1 (P 0, %d rows) %.2f ms median: %.0f chunk rows/s\n", g_dev, n1, t0 * 1e3, C / t0);
    if (chunks == 2) {
        double t1 = chunk_run(&g1, &M, tok + n1, C, C, n1, n2, kv, h + (size_t)n1 * D, NULL);
        printf("%s: chunk 2 (P %d, %d rows) %.2f ms median: %.0f chunk rows/s\n", g_dev, C, n2, t1 * 1e3, C / t1);
        if (prof) print_profile(g1.rq, &g1.ir);
    } else if (prof) {
        print_profile(g0.rq, &g0.ir);
    }

    /* Step 4: davros's CPU over the same rows, and the comparison. */
    int nf = kquant_reference(&M.config, &M.weights);
    if (nf) printf("cpu reference: %d K-quant projections as %s\n", nf,
                   getenv("DAVROS_OV_REF_F32") ? "exact F32" : "the graph's 8-bit blocks (Q8_0)");
    float *cpu_h = (float *)malloc((size_t)n * D * sizeof(float));
    double tc = cpu_run(&M, tok, n, tp, cpu_h);
    printf("cpu (davros, %d threads): %d rows in %.2f ms\n", threads, n, tc * 1e3);
    float *dl = (float *)malloc((size_t)V * sizeof(float)), *cl = (float *)malloc((size_t)V * sizeof(float));
    int ok = 1;
    for (int k = 0; k < chunks; k++) {
        int r0 = k ? n1 : 0, nr = k ? n2 : n1;
        double e2, el2;
        double c = compare(h + (size_t)r0 * D, cpu_h + (size_t)r0 * D, nr, D, &e2);
        const int wr = g_worst_row;
        head_logits(&M, h + (size_t)(r0 + nr - 1) * D, dl);
        head_logits(&M, cpu_h + (size_t)(r0 + nr - 1) * D, cl);
        double lc = compare(dl, cl, 1, V, &el2);
        int a = argmax(dl, V), b = argmax(cl, V);
        char ta[64], tb[64];
        snprintf(ta, sizeof(ta), "%s", tokenizer_decode(&tk, tok[r0 + nr - 1], a));
        snprintf(tb, sizeof(tb), "%s", tokenizer_decode(&tk, tok[r0 + nr - 1], b));
        printf("chunk %d: hidden states worst cosine %.6f (row %d), worst relative L2 %.2e; "
               "last-row logits cosine %.6f, argmax %s %d '%s', cpu %d '%s'\n", k + 1, c, r0 + wr,
               e2, lc, g_dev, a, ta, b, tb);
        ok &= c > 0.999 && a == b;
    }
    printf("%s\n", ok ? "MATCH" : "MISMATCH");

    graph_free(&g0);
    if (chunks == 2) graph_free(&g1);
    ov_available_devices_free(&devs);
    ov_core_free(core);
    free(h); free(kv); free(cpu_h); free(dl); free(cl); free(tok);
    threadpool_destroy(tp);
    return ok ? 0 : 1;
}
