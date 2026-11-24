/*
 * tools/ov_probe.c: the go/no-go probe of docs/design/npu-openvino.md
 * (ROADMAP 5.7). Builds one GGUF Q4_0 matmul y = x W^T as an OpenVINO model,
 * compiles it for each device named on the command line, checks the result
 * against a float reference, and times it against davros's own CPU kernel on
 * the same rows.
 *
 * The model is IR v11 XML written into memory (the OpenVINO C API cannot
 * build a graph op by op), with the weights in one host buffer that the IR's
 * constants point into: Q4_0 codes as u4 [N][K/32][32], their f16 scales as
 * [N][K/32][1], and a u4 zero point of 8, in the decompression pattern
 * (Convert, Subtract, Multiply, Reshape, MatMul transpose_b) the NPU plugin
 * compiles into its compressed matmul. The codes are the GGUF ones, not a
 * requantization, so the device computes on the CPU's weights.
 *
 *   ov_probe [rows] [K] [N] [threads] [device ...]   defaults 256 2048 8192 8 NPU
 *
 * Prints one line per device: compile time, the median of 20 runs, rows/s,
 * and the relative L2 error against the float reference; then the CPU's
 * parallel_matmul_q8a_tokens median on the same rows. Exits 0 when every
 * named device ran and matched (relative L2 < 1e-2), 77 when OpenVINO lists
 * none of them, 1 otherwise.
 */
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "math/q8_0_act.h"
#include "math/simd_dispatch.h"
#include "threading/thread_pool.h"

#include <xtc.h>

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Last: on Windows it defines BOOLEAN as its own enumerator, which breaks
 * <windows.h> (pulled in by libxtc and davros headers) included after it. */
#include <openvino/c/openvino.h>

#define Q4_0_BLOCK 32
#define Q4_0_BYTES 18
#define RUNS 20

/* A growable string for the IR XML. Allocation failure aborts the probe. */
typedef struct {
    char  *s;
    size_t n, cap;
} Buf;

static void put(Buf *b, const char *fmt, ...) {
    va_list ap;
    for (;;) {
        va_start(ap, fmt);
        int k = vsnprintf(b->s + b->n, b->cap - b->n, fmt, ap);
        va_end(ap);
        if (k >= 0 && b->n + (size_t)k < b->cap) { b->n += (size_t)k; return; }
        b->cap = b->cap ? b->cap * 2 : 4096;
        b->s = (char *)realloc(b->s, b->cap);
        if (!b->s) { fprintf(stderr, "out of memory\n"); exit(1); }
    }
}

/* <port> with its dims, e.g. dims "8192,64,32". */
static void port(Buf *b, int id, const char *prec, const char *dims) {
    put(b, "<port id=\"%d\" precision=\"%s\">", id, prec);
    char tmp[128];
    snprintf(tmp, sizeof(tmp), "%s", dims);
    for (char *t = strtok(tmp, ","); t; t = strtok(NULL, ","))
        put(b, "<dim>%s</dim>", t);
    put(b, "</port>");
}

/* A Const layer over [offset, offset + size) of the weights buffer. */
static void konst(Buf *b, int id, const char *et, const char *prec, const char *dims,
                  size_t offset, size_t size) {
    char shape[128];
    snprintf(shape, sizeof(shape), "%s", dims);
    put(b, "<layer id=\"%d\" name=\"c%d\" type=\"Const\" version=\"opset1\">"
           "<data element_type=\"%s\" shape=\"%s\" offset=\"%zu\" size=\"%zu\"/><output>",
        id, id, et, shape, offset, size);
    port(b, 0, prec, dims);
    put(b, "</output></layer>");
}

/* A one- or two-input op; in2 NULL for one input. */
static void op(Buf *b, int id, const char *type, const char *data, const char *prec_in1,
               const char *in1, const char *prec_in2, const char *in2, const char *prec_out,
               const char *out) {
    put(b, "<layer id=\"%d\" name=\"l%d\" type=\"%s\" version=\"opset1\">%s<input>",
        id, id, type, data);
    port(b, 0, prec_in1, in1);
    if (in2) port(b, 1, prec_in2, in2);
    put(b, "</input><output>");
    port(b, in2 ? 2 : 1, prec_out, out);
    put(b, "</output></layer>");
}

/* The weights buffer: u4 codes, f16 scales, the u4 zero point, the reshape
 * target. Offsets are what the IR names. */
typedef struct {
    uint8_t *data;
    size_t   codes_off, codes_size, scales_off, scales_size, zp_off, shape_off, size;
} Weights;

/* GGUF Q4_0 rows -> OpenVINO u4 (two codes per byte, element 2k in the low
 * nibble) and f16 scales. A GGUF block keeps element j in the low nibble of
 * qs[j] and element j + 16 in the high nibble. */
static int weights_pack(Weights *wt, const uint8_t *q4, int K, int N) {
    const int nb = K / Q4_0_BLOCK;
    wt->codes_off = 0;
    wt->codes_size = (size_t)N * K / 2;
    wt->scales_off = wt->codes_size;
    wt->scales_size = (size_t)N * nb * 2;
    wt->zp_off = wt->scales_off + wt->scales_size;
    wt->shape_off = (wt->zp_off + 1 + 7) & ~(size_t)7;
    wt->size = wt->shape_off + 2 * sizeof(int64_t);
    wt->data = (uint8_t *)calloc(1, wt->size);
    if (!wt->data) return -1;
    for (size_t blk = 0; blk < (size_t)N * nb; blk++) {
        const uint8_t *src = q4 + blk * Q4_0_BYTES;
        memcpy(wt->data + wt->scales_off + blk * 2, src, 2);
        uint8_t codes[Q4_0_BLOCK];
        for (int j = 0; j < 16; j++) {
            codes[j] = src[2 + j] & 0x0F;
            codes[j + 16] = src[2 + j] >> 4;
        }
        uint8_t *dst = wt->data + wt->codes_off + blk * (Q4_0_BLOCK / 2);
        for (int k = 0; k < Q4_0_BLOCK / 2; k++)
            dst[k] = (uint8_t)(codes[2 * k] | (codes[2 * k + 1] << 4));
    }
    wt->data[wt->zp_off] = 8;
    int64_t shape[2] = { N, K };
    memcpy(wt->data + wt->shape_off, shape, sizeof(shape));
    return 0;
}

/* The IR of y[M][N] = x[M][K] (dequant W)^T. */
static char *ir_xml(const Weights *wt, int M, int K, int N, size_t *len) {
    Buf b = { 0 };
    char x[64], w3[64], s3[64], w2[64], y[64];
    snprintf(x, sizeof(x), "%d,%d", M, K);
    snprintf(w3, sizeof(w3), "%d,%d,%d", N, K / Q4_0_BLOCK, Q4_0_BLOCK);
    snprintf(s3, sizeof(s3), "%d,%d,1", N, K / Q4_0_BLOCK);
    snprintf(w2, sizeof(w2), "%d,%d", N, K);
    snprintf(y, sizeof(y), "%d,%d", M, N);
    put(&b, "<?xml version=\"1.0\"?><net name=\"q4_0_matmul\" version=\"11\"><layers>");
    put(&b, "<layer id=\"0\" name=\"x\" type=\"Parameter\" version=\"opset1\">"
            "<data shape=\"%s\" element_type=\"f32\"/><output>", x);
    port(&b, 0, "FP32", x);
    put(&b, "</output></layer>");
    konst(&b, 1, "u4", "U4", w3, wt->codes_off, wt->codes_size);
    op(&b, 2, "Convert", "<data destination_type=\"f16\"/>", "U4", w3, NULL, NULL, "FP16", w3);
    konst(&b, 3, "u4", "U4", "1,1,1", wt->zp_off, 1);
    op(&b, 4, "Convert", "<data destination_type=\"f16\"/>", "U4", "1,1,1", NULL, NULL,
       "FP16", "1,1,1");
    op(&b, 5, "Subtract", "<data auto_broadcast=\"numpy\"/>", "FP16", w3, "FP16", "1,1,1",
       "FP16", w3);
    konst(&b, 6, "f16", "FP16", s3, wt->scales_off, wt->scales_size);
    op(&b, 7, "Multiply", "<data auto_broadcast=\"numpy\"/>", "FP16", w3, "FP16", s3, "FP16", w3);
    konst(&b, 8, "i64", "I64", "2", wt->shape_off, 2 * sizeof(int64_t));
    op(&b, 9, "Reshape", "<data special_zero=\"false\"/>", "FP16", w3, "I64", "2", "FP16", w2);
    op(&b, 10, "Convert", "<data destination_type=\"f32\"/>", "FP16", w2, NULL, NULL, "FP32", w2);
    op(&b, 11, "MatMul", "<data transpose_a=\"false\" transpose_b=\"true\"/>", "FP32", x,
       "FP32", w2, "FP32", y);
    put(&b, "<layer id=\"12\" name=\"y\" type=\"Result\" version=\"opset1\"><input>");
    port(&b, 0, "FP32", y);
    put(&b, "</input></layer></layers><edges>");
    static const int e[][4] = { { 1, 0, 2, 0 }, { 3, 0, 4, 0 }, { 2, 1, 5, 0 }, { 4, 1, 5, 1 },
                                { 5, 2, 7, 0 }, { 6, 0, 7, 1 }, { 7, 2, 9, 0 }, { 8, 0, 9, 1 },
                                { 9, 2, 10, 0 }, { 0, 0, 11, 0 }, { 10, 1, 11, 1 },
                                { 11, 2, 12, 0 } };
    for (size_t i = 0; i < sizeof(e) / sizeof(e[0]); i++)
        put(&b, "<edge from-layer=\"%d\" from-port=\"%d\" to-layer=\"%d\" to-port=\"%d\"/>",
            e[i][0], e[i][1], e[i][2], e[i][3]);
    put(&b, "</edges></net>");
    *len = b.n;
    return b.s;
}

static double now_s(void) { return (double)xtc_clock_mono() / 1e9; }

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static double rel_l2(const float *a, const float *ref, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)a[i] - ref[i];
        num += d * d;
        den += (double)ref[i] * ref[i];
    }
    return den > 0 ? sqrt(num / den) : sqrt(num);
}

#define OV_CHECK(call)                                                              \
    do {                                                                            \
        ov_status_e st_ = (call);                                                   \
        if (st_ != OK) {                                                            \
            printf("  %s: %s failed: %d %s\n", dev, #call, (int)st_, ov_get_last_err_msg()); \
            goto out;                                                               \
        }                                                                           \
    } while (0)

/* Compile and run the model on one device. Returns 0 when it ran and
 * matched the reference, 1 otherwise. */
static int run_device(ov_core_t *core, const char *dev, const char *xml, size_t xml_len,
                      ov_tensor_t *wtensor, const float *x, const float *ref, int M, int K, int N,
                      const char *cache_dir) {
    int rc = 1;
    ov_model_t *model = NULL;
    ov_compiled_model_t *cm = NULL;
    ov_infer_request_t *rq = NULL;
    ov_tensor_t *xt = NULL, *yt = NULL;
    ov_shape_t xs = { 0 };
    char *full = NULL;
    if (ov_core_get_property(core, dev, ov_property_key_device_full_name, &full) == OK) {
        printf("  %s: %s\n", dev, full);
        ov_free(full);
    }
    OV_CHECK(ov_core_read_model_from_memory_buffer(core, xml, xml_len, wtensor, &model));
    double t0 = now_s();
    OV_CHECK(ov_core_compile_model(core, model, dev, 2, &cm, ov_property_key_cache_dir,
                                   cache_dir));
    double t_compile = now_s() - t0;
    OV_CHECK(ov_compiled_model_create_infer_request(cm, &rq));
    int64_t xd[2] = { M, K };
    OV_CHECK(ov_shape_create(2, xd, &xs));
    OV_CHECK(ov_tensor_create_from_host_ptr(F32, xs, (void *)x, &xt));
    OV_CHECK(ov_infer_request_set_input_tensor_by_index(rq, 0, xt));
    double t[RUNS];
    for (int r = 0; r < RUNS; r++) {
        double a = now_s();
        OV_CHECK(ov_infer_request_infer(rq));
        t[r] = now_s() - a;
    }
    qsort(t, RUNS, sizeof(double), cmp_double);
    OV_CHECK(ov_infer_request_get_output_tensor_by_index(rq, 0, &yt));
    void *yp = NULL;
    OV_CHECK(ov_tensor_data(yt, &yp));
    double e = rel_l2((const float *)yp, ref, (size_t)M * N);
    double gops = 2.0 * M * K * N / t[RUNS / 2] / 1e9;
    printf("  %s: compile %.2f s, run median %.3f ms (min %.3f, max %.3f), %.0f rows/s, "
           "%.0f GOP/s, rel L2 %.2e\n", dev, t_compile, t[RUNS / 2] * 1e3, t[0] * 1e3,
           t[RUNS - 1] * 1e3, M / t[RUNS / 2], gops, e);
    rc = e < 1e-2 ? 0 : 1;
    if (rc) printf("  %s: result differs from the reference\n", dev);
out:
    if (yt) ov_tensor_free(yt);
    if (xt) ov_tensor_free(xt);
    if (xs.dims) ov_shape_free(&xs);
    if (rq) ov_infer_request_free(rq);
    if (cm) ov_compiled_model_free(cm);
    if (model) ov_model_free(model);
    return rc;
}

/* Random Q4_0 rows: uniform codes; f16 scales in [2^-7, 2^-6) (exponent
 * 8, a random 10-bit mantissa), the size of a real model's. */
static uint8_t *random_q4_0(int K, int N, uint32_t seed) {
    const size_t nb = (size_t)K / Q4_0_BLOCK;
    uint8_t *q = (uint8_t *)malloc((size_t)N * nb * Q4_0_BYTES);
    if (!q) return NULL;
    uint32_t s = seed;
    for (size_t blk = 0; blk < (size_t)N * nb; blk++) {
        uint8_t *b = q + blk * Q4_0_BYTES;
        s = s * 1664525u + 1013904223u;
        uint16_t h = (uint16_t)((8u << 10) | ((s >> 16) & 0x3FFu));
        memcpy(b, &h, 2);
        for (int j = 0; j < 16; j++) {
            s = s * 1664525u + 1013904223u;
            b[2 + j] = (uint8_t)(s >> 24);
        }
    }
    return q;
}

int main(int argc, char **argv) {
    int M = argc > 1 ? atoi(argv[1]) : 256;
    int K = argc > 2 ? atoi(argv[2]) : 2048;
    int N = argc > 3 ? atoi(argv[3]) : 8192;
    int threads = argc > 4 ? atoi(argv[4]) : 8;
    if (M <= 0 || K <= 0 || K % Q4_0_BLOCK || N <= 0 || threads <= 0) {
        fprintf(stderr, "usage: ov_probe [rows] [K, a multiple of 32] [N] [threads] [device ...]\n");
        return 1;
    }
    tn_simd_init();

    /* The weights, the input and the float reference. */
    uint8_t *q4 = random_q4_0(K, N, 12345u);
    float *x = (float *)malloc((size_t)M * K * sizeof(float));
    float *wf = (float *)malloc((size_t)N * K * sizeof(float));
    float *ref = (float *)calloc((size_t)M * N, sizeof(float));
    float *cpu = (float *)malloc((size_t)M * N * sizeof(float));
    Weights wt = { 0 };
    if (!q4 || !x || !wf || !ref || !cpu || weights_pack(&wt, q4, K, N)) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    uint32_t s = 777u;
    for (size_t i = 0; i < (size_t)M * K; i++) {
        s = s * 1664525u + 1013904223u;
        x[i] = (float)(s >> 8) / 8388608.0f - 1.0f;
    }
    gguf_dequant_q4_0(wf, q4, (size_t)N * K);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double acc = 0;
            for (int k = 0; k < K; k++) acc += (double)x[(size_t)m * K + k] * wf[(size_t)n * K + k];
            ref[(size_t)m * N + n] = (float)acc;
        }
    printf("Q4_0 matmul: %d rows x K %d -> N %d (%.1f MB of weights)\n", M, K, N,
           (double)N * K / Q4_0_BLOCK * Q4_0_BYTES / 1e6);

    /* OpenVINO: version, devices, then each device named. */
    ov_version_t ver;
    if (ov_get_openvino_version(&ver) == OK) {
        printf("OpenVINO %s\n", ver.buildNumber);
        ov_version_free(&ver);
    }
    ov_core_t *core = NULL;
    if (ov_core_create(&core) != OK) {
        printf("ov_core_create failed: %s\n", ov_get_last_err_msg());
        return 1;
    }
    ov_available_devices_t devs = { 0 };
    if (ov_core_get_available_devices(core, &devs) != OK) {
        printf("ov_core_get_available_devices failed: %s\n", ov_get_last_err_msg());
        return 1;
    }
    printf("devices:");
    for (size_t i = 0; i < devs.size; i++) printf(" %s", devs.devices[i]);
    printf("\n");
    char *drv = NULL;
    if (ov_core_get_property(core, "NPU", "NPU_DRIVER_VERSION", &drv) == OK) {
        printf("NPU driver version: %s\n", drv);
        ov_free(drv);
    }

    int64_t wd[1] = { (int64_t)wt.size };
    ov_shape_t ws;
    ov_tensor_t *wtensor = NULL;
    if (ov_shape_create(1, wd, &ws) != OK ||
        ov_tensor_create_from_host_ptr(U8, ws, wt.data, &wtensor) != OK) {
        printf("weights tensor: %s\n", ov_get_last_err_msg());
        return 1;
    }
    size_t xml_len = 0;
    char *xml = ir_xml(&wt, M, K, N, &xml_len);
    const char *cache_dir = getenv("DAVROS_OV_CACHE") ? getenv("DAVROS_OV_CACHE") : "ov_cache";

    int failed = 0, seen = 0;
    static const char *def_dev[] = { "NPU" };
    const char **want = argc > 5 ? (const char **)argv + 5 : def_dev;
    int n_want = argc > 5 ? argc - 5 : 1;
    for (int i = 0; i < n_want; i++) {
        int listed = 0;
        for (size_t j = 0; j < devs.size; j++)
            if (strncmp(devs.devices[j], want[i], strlen(want[i])) == 0) listed = 1;
        if (!listed) { printf("  %s: not listed by OpenVINO\n", want[i]); failed = 1; continue; }
        seen++;
        failed |= run_device(core, want[i], xml, xml_len, wtensor, x, ref, M, K, N, cache_dir);
    }

    /* davros's CPU kernel on the same rows (Q8_0 activations, as decode). */
    ThreadPool *tp = threadpool_create(threads);
    double t[RUNS];
    for (int r = 0; r < RUNS; r++) {
        double a = now_s();
        if (parallel_matmul_q8a_tokens(cpu, x, q4, GGUF_TYPE_Q4_0, K, N, M, tp) != 0) {
            printf("  cpu: parallel_matmul_q8a_tokens failed\n");
            return 1;
        }
        t[r] = now_s() - a;
    }
    qsort(t, RUNS, sizeof(double), cmp_double);
    printf("  cpu (davros, %d threads): run median %.3f ms (min %.3f, max %.3f), %.0f rows/s, "
           "%.0f GOP/s, rel L2 %.2e\n", threads, t[RUNS / 2] * 1e3, t[0] * 1e3,
           t[RUNS - 1] * 1e3, M / t[RUNS / 2], 2.0 * M * K * N / t[RUNS / 2] / 1e9,
           rel_l2(cpu, ref, (size_t)M * N));
    threadpool_destroy(tp);

    ov_tensor_free(wtensor);
    ov_shape_free(&ws);
    ov_available_devices_free(&devs);
    ov_core_free(core);
    free(xml); free(wt.data); free(q4); free(x); free(wf); free(ref); free(cpu);
    if (!seen) return 77;
    return failed;
}
