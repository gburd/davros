#ifndef DAVROS_CUDA_CU_KERNELS_H
#define DAVROS_CUDA_CU_KERNELS_H

/*
 * cuda/cu_kernels: the CUDA module's device kernels (2026-11-21, ROADMAP
 * 5.5), as C-callable launchers that queue work on a stream. Built by nvcc
 * into davros-cuda.so only; cu_model.c is the one caller.
 *
 * Weight layouts on the device (cu_model.c uploads them), a weight of d
 * rows of n elements, row j holding output j's coefficients:
 *   CU_WT_F16:  [d][n] half.
 *   CU_WT_Q8_0: [d][n] int8 quants, then [d][n / 32] half scales (GGUF's
 *               34-byte blocks split so every quant load is 16-byte aligned).
 *   CU_WT_Q4K:  GGUF Q4_K blocks unchanged, 144 bytes per 256 elements.
 *   CU_WT_Q6K:  [d][n / 256] x 192 bytes (ql 128, qh 64, as in GGUF), then
 *               [d][n / 256] x 20 bytes (16 int8 scales, f32 d).
 *   CU_WT_MXFP4 (routed experts only, GPT-OSS): [d][n / 32] x 16 bytes of
 *               E2M1 codes (GGUF's, element i of a block in byte i % 16's
 *               low or high nibble), then [d][n / 32] E8M0 exponents.
 *   CU_WT_Q4_0, CU_WT_Q5_0: [d][n / 2] nibbles in GGUF's block order, then
 *               (Q5_0) [d][n / 32] x 4 bytes of fifth bits, then [d][n / 32]
 *               half scales.
 *   CU_WT_Q5_1 (routed experts only, row 5-239): Q5_0's nibbles and fifth
 *               bits, then [d][n / 32] x (half scale, half min).
 *   CU_WT_Q5K (routed experts only, row 5-300): GGUF Q5_K blocks unchanged,
 *               176 bytes per 256 elements.
 * The KV cache is F16, [slot][layer][kv head][pos][hd] for K and for V.
 *
 * Every launcher takes the stream as a void * (a cudaStream_t) so this
 * header needs no CUDA headers, and returns 0, or -1 when the launch failed.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Whether the module holds code the current device runs (a build for
 * sm_89 cannot run on sm_86): NULL, or the runtime's reason. */
const char *cu_kernels_check(void);

/* Weight types; F32 is only for MoE routers. Q4_0 and Q5_0 (AWQ, GPTQ) stay in 4 and 5 bits
 * (cu_gemv_q4_0 and load16) with the codes of their exact Q8_0 conversion. */
enum { CU_WT_F16 = 1, CU_WT_Q8_0 = 2, CU_WT_Q4K = 3, CU_WT_Q6K = 4, CU_WT_F32 = 5, CU_WT_Q4_0 = 6,
       CU_WT_Q5_0 = 7, CU_WT_MXFP4 = 8, CU_WT_Q5_1 = 9, CU_WT_Q5K = 10 };

/* Most rows one GEMV launch takes (cu_gemv loops over chunks of this). */
#define CU_GEMV_MAX_ROWS 16
/* Most rows a step of F16 weights runs on the GEMV (its 8-row pass on
 * gemv_f16_kernel); cuBLAS takes larger steps (cu_model.c gemm_from). */
#define CU_GEMV_F16_ROWS 8
/* Decode steps of at least this many rows run the routed experts on the
 * tensor cores (cu_moe_gemm, where the device runs it), fewer on
 * cu_moe_gemv (T4, Qwen3-0.9B-A0.6B Q4_K_M: 8 / 16 rows 13.0 / 19.7 ms
 * against 13.7 / 24.8 on the GEMV; a switch at 5 rows 11.4 against 11.2). */
#define CU_MOE_GEMM_ROWS 8
/* K-quant experts on 8-bit activations (cu_moe_gemv_kq8) keep a decode step
 * on the GEMV while its entries per expert, rows x k / ne for ne experts of
 * which a row picks k, average at most this many. rows x k / ne is a
 * function of the rows for a given model, so the pick depends only on the
 * device, the weight type, the rows and the rows' role (thor RTX PRO 4000,
 * a layer's experts at Qwen3-Coder-30B-A3B's shapes, 128 experts top 8, on
 * random picks: 16 rows 0.51 ms against 1.08 on cu_moe_gemm, 64 rows 0.87
 * against 1.60, 128 rows 1.43 against 1.70; with a few experts picked far
 * more often than the rest, 32 rows 0.35 against 0.46 and 64 rows 0.63
 * against 0.59; Qwen4-35B-A3B's, 256 experts, 128 rows 1.27 against 2.19). */
#define CU_MOE_KQ8_ENTRIES 4

/* The fewest decode rows whose routed experts run on cu_moe_gemm, where the
 * device runs it, for ne experts of which a row picks k; kq8: the layer's
 * experts run on cu_moe_gemv_kq8 below it (K-quants on 8-bit activations). */
static inline int cu_moe_gemm_from(int ne, int k, int kq8) {
    const int r = kq8 && k > 0 ? CU_MOE_KQ8_ENTRIES * ne / k + 1 : 0;
    return r > CU_MOE_GEMM_ROWS ? r : CU_MOE_GEMM_ROWS;
}

/* out[r][j] (+)= sum_i w[j][i] x[r][i] for rows r < rows, j < d, from f32
 * activations; acc: add into out (the residual add). */
int cu_gemv(void *st, const void *w, int wt, const float *x, float *out, int n, int d, int rows, int acc);
/* cu_gemv in one launch for any row count, each row's result with
 * cu_gemv's bits (for weights of few output rows: the MoE router). */
int cu_gemv_wide(void *st, const void *w, int wt, const float *x, float *out, int n, int d,
                 int rows, int acc);
/* x [rows][n] to 8-bit blocks of 32 (d = amax / 127, round to nearest
 * even, as the CPU's tn_quantize_q8_0_act) into xq: [rows][n] int8, then
 * [rows][n / 32] float scales, then [rows][n / 32] int16 sums of the
 * blocks' codes, which the K-quant GEMVs read: CU_Q8_BYTES in all. */
#define CU_Q8_BYTES(rows, n) ((size_t)(rows) * (n) + (size_t)(rows) * ((n) / 32) * 6)
int cu_quant_q8(void *st, const float *x, void *xq, int n, int rows);
/* cu_gemv for Q8_0 weights on cu_quant_q8 activations (integer dots):
 * dp4a for few rows, int8 tensor cores from cu_gemv_q8_mma_rows rows on
 * when mma is set (the device's cu_gemv_q8_mma_usable). Both give the same
 * bits, so a row's output does not depend on the step's row count. */
int cu_gemv_q8(void *st, const void *w, const void *xq, float *out, int n, int d, int rows, int acc, int mma);
/* cu_gemv_q8 for Q4_0 or Q5_0 weights (wt CU_WT_Q4_0 or CU_WT_Q5_0) kept in
 * 4 or 5 bits: nibbles [d][n / 2] in GGUF's block order, then (Q5_0) the
 * fifth bits [d][n / 32] as u32, then F16 scales [d][n / 32]. The bits of
 * cu_gemv_q8 on the same weights converted to Q8_0 (code - 8 or - 16), at
 * about half the bytes; dp4a only. */
int cu_gemv_q4_0(void *st, const void *w, int wt, const void *xq, float *out, int n, int d,
                 int rows, int acc);
/* cu_gemv for Q4_K, Q5_K or Q6_K weights (wt CU_WT_Q4K, CU_WT_Q5K or
 * CU_WT_Q6K; n a multiple of 256) on cu_quant_q8 activations: integer dots
 * per weight sub-block. A row's bits depend neither on rows nor on form. */
int cu_gemv_kq8(void *st, const void *w, int wt, const void *xq, float *out, int n, int d, int rows,
                int acc, int form);
/* How the K-quant GEMVs on 8-bit activations cut a step, for speed alone.
 * Wide: a warp takes 2 weight rows from 2 input rows on, a launch up to
 * CU_GEMV_MAX_ROWS input rows. Narrow: 1 weight row at 3 to 8 input rows,
 * and launches of at most 8 on inputs of under 8192 columns. cu_kq8_form:
 * the faster one on a device of compute capability cc (10 major + minor);
 * wide on HIP. cu_kq8_rows: the most input rows of one cu_gemv_kq8 launch
 * over n columns; a step of more rows runs several. */
enum { CU_KQ8_WIDE, CU_KQ8_NARROW, CU_KQ8_FORMS };
int cu_kq8_form(int cc);
int cu_kq8_rows(int form, int n);
/* cu_gemv_kq8 (acc 0) of n_segs (at most CU_KQ8_SEGS) weights on one
 * input together: out[s] = w[s] (type wt[s], d[s] rows of n) . x for rows
 * rows (at most CU_GEMV_MAX_ROWS), each output with the bits of
 * cu_gemv_kq8's. One launch, or in the narrow form one for every 8 rows at
 * any n. Returns 0 when launched, -1 for bad arguments or a failed launch. */
#define CU_KQ8_SEGS 3
int cu_gemv_kq8_segs(void *st, const void *const *w, const int *wt, const void *xq,
                     float *const *out, int n, const int *d, int n_segs, int rows, int form);
/* Whether the current device runs the int8 tensor-core GEMV: this build
 * holds code for it compiled for compute 8.0 or newer. */
int cu_gemv_q8_mma_usable(void);
/* Tests: sets the fewest rows that take the tensor cores (0: never; < 0
 * leaves it) and returns the previous setting (-1: not set yet). It applies
 * only where cu_gemv_q8 gets mma set. */
int cu_gemv_q8_mma_rows(int min_rows);
/* The fewest rows of a chunk that take the tensor cores where cu_gemv_q8
 * gets mma set (0: never): a test's setting, else DAVROS_CU_Q8_MMA's or
 * the default. */
int cu_gemv_q8_mma_from(void);
/* Most rows cu_kq_gemm takes. */
#define CU_KQ_MAX_ROWS 32
/* out[r][j] (+)= sum_i w[j][i] xh[r][i] for rows r < rows (at most
 * CU_KQ_MAX_ROWS), on F16 tensor cores, decoding weight type wt in the
 * kernel (no F16 copy); xh is [rows][n] half, n a multiple of 32. A row's
 * output does not depend on the other rows of the step. -1: rows or n out
 * of range. Only where cu_kq_gemm_usable says the device runs it. */
int cu_kq_gemm(void *st, const void *w, int wt, const void *xh, float *out, int n, int d, int rows,
               int acc);
/* Whether this build holds the code cu_kq_gemm needs for the current
 * device (mma.sync and ldmatrix: compute 7.5 on; never on HIP). */
int cu_kq_gemm_usable(void);
/* Rows [j0, j0 + nrows) of weight w as [nrows][n] half into dst. */
int cu_dequant_f16(void *st, const void *w, int wt, int n, int d, int j0, int nrows, void *dst);
/* f32 [count] -> half [count] (activations for cuBLAS), saturated to
 * +-65504. */
int cu_f32_to_f16(void *st, const float *x, void *dst, size_t count);
/* out[r] = x[r] / rms(x[r]) * w, rows of n. out may be x. */
int cu_rmsnorm(void *st, const float *x, const float *w, float *out, int n, int rows, float eps);
/* cu_rmsnorm's rows into outh as half, with cu_f32_to_f16's bits, and into
 * out's first rows32 rows only (out may not be x). */
int cu_rmsnorm_h(void *st, const float *x, const float *w, float *out, void *outh, int n, int rows,
                 int rows32, float eps);
/* Per-head RMSNorm of q [rows][nq][hd] and k [rows][nk][hd] (Qwen3), then of v
 * [rows][nv][hd] without a weight (Gemma 4's V norm; nv 0: none). hd at most 512. */
int cu_qk_norm(void *st, float *q, float *k, float *v, const float *qn, const float *kn, int rows,
               int nq, int nk, int nv, int hd, float eps);
/* x[i] *= s (op 0) or x[i] = s * tanh(x[i] / s) (op 1, Gemma's final soft-cap), n elements. */
int cu_scale(void *st, float *x, size_t n, int op, float s);
/* LoRA (row 5-93): one entry of a per-layer, per-target table, by the
 * adapter slot a row runs (cu_model.c): A [rank][n] and B transposed,
 * [rank][d], as f16 on the device, rank 0 when the adapter has no such
 * target. */
typedef struct {
    const void *a, *b;
    int         rank;
    float       scale;
} CuLoraMod;
/* Up to three LoRA targets that read one input (q, k and v; gate and up; o; down): for
 * each, the per-slot module table tab[t], its output y[t] [rows][d[t]] (added to) and
 * width d[t]. */
typedef struct {
    const CuLoraMod *tab[3];
    float           *y[3];
    int              d[3];
    int              nt;
} CuLoraGroup;
/* LoRA for g's targets on rows rows of x [rows][n]: y_r += scale * B (A x_r), f32 sums, for
 * each row whose slot[r] (device ints) is not -1 (tab[slot[r]] its module; rank 0: none).
 * Two launches: the shrink into t [rows][3][CU_LORA_KMAX] (device scratch), then the
 * expand. Ranks up to CU_LORA_KMAX. y must not overlap x. */
#define CU_LORA_KMAX 256
int cu_lora(void *st, const float *x, const CuLoraGroup *g, const int *slot, float *t, int n,
            int rows);
/* One row's steering (row 5-93; steering.c's steer_apply): v [n_layers]
 * [dim] f32, has [n_layers], inv_norm2 [n_layers]; v NULL: none. */
typedef struct {
    const float *v;
    const unsigned char *has;
    const float *inv_norm2;
    float scale;
    int   mode, l0, l1;
} CuSteerRow;
/* After model layer `layer`, for rows rows of x [rows][dim]: y += scale
 * d (mode 0) or y -= scale d dot(d, y) / dot(d, d) (mode 1, the dot in
 * double as the CPU's), where row r's entry (sr, device) has a vector and
 * a direction at that layer within its range. */
int cu_steer(void *st, float *x, const CuSteerRow *sr, int dim, int rows, int layer);
/* RoPE of q and k at each row's position pos[r] (device ints), as
 * math/rope.c's apply_rope_ex: layout 0 rotates pairs (2i, 2i + 1), 1
 * (NEOX) pairs (i, i + rot / 2), over the first rot dims of each head
 * (partial rotary, Phi-3; rot == hd: all of it) with freq [rot / 2]. With
 * ext_factor != 0 a pair blends its interpolated and extrapolated angles by
 * YaRN's ramp between corr0 and corr1 and both outputs scale by
 * attn_factor (1 + 0.1 ln(1 / freq_scale)); attn_factor alone otherwise. */
typedef struct {
    int layout, rot;
    float freq_scale, ext_factor, attn_factor, corr0, corr1;
    int kstride;   /* elements from one K head to the next (0: hd), MLA's rope key (record_mla) */
} CuRope;
int cu_rope(void *st, float *q, float *k, const int *pos, const float *freq, int rows, int nq, int nk,
            int hd, const CuRope *r);
/* x[r][i] += b[i], rows of width. */
int cu_add_bias(void *st, float *x, const float *b, int rows, int width);
/* g = act(g) * u over n elements; act 0 SiLU, 1 ReLU^2, 2 GELU-tanh (Gemma's
 * GeGLU, ffn.c's ffn_activate), 3 GPT-OSS's clamped
 * SwiGLU (moe_experts.c's swiglu_oai: g clamped above and u both ways at 7,
 * g sigmoid(1.702 g) (u + 1)). */
int cu_act_mul(void *st, float *g, const float *u, size_t n, int act);
/* act(g) * u over n elements into h as half, with cu_f32_to_f16's bits,
 * and into g's first n32 elements only (the rest of g is left as is). */
int cu_act_mul_h(void *st, float *g, const float *u, void *h, size_t n, size_t n32, int act);
/* Routed experts (row 5-18). The most picks a row and experts a layer. */
/* Absorbed MLA (record_mla, 2026-12-21). cu_mla_rows, a block per row: mode 0 normalizes
 * x[r][0 .. n) in place (rows of xs elements) by RMSNorm with weight w, mode 1 copies
 * x[r][xo .. xo + n) to out[r][oo ..] (rows of xs and os). cu_attn_mla: the attention over
 * the latent cache (F16 rows of w = lora + rope elements, kv_store's layout with one head, in
 * the blocks tbl names, as cu_attention's), q [rows][nq][w] each head's [q_abs | q_pe], out
 * [rows][nq][lora] each head's latent sum; -1 when w > 640 or lora > 512. */
int cu_mla_rows(void *st, float *x, const float *w, float *out, int rows, int n, int xs, int xo,
                int os, int oo, float eps, int mode);
int cu_attn_mla(void *st, const float *q, const void *kc, const int *pos, const int *tbl,
                float *out, int rows, int nq, int w, int lora, int max_seq, int kv_ofs,
                int pos_elems, float scale);
#define CU_MOE_MAXK 16
#define CU_MOE_MAXE 512
#define CU_MOE_MAXG 64   /* expert groups (DeepSeek-V3's group-limited routing) */
/* logits [rows][ne] plus bias [ne] (NULL: none) to pick and wgt [rows][k]:
 * gating 0 softmax, 1 sigmoid, then the top k (lowest index on a tie); 2
 * the top k raw logits, then a softmax of those k (GPT-OSS, moe_router.c's
 * SOFTMAX_WEIGHT). DeepSeek-V3: the top k by the probability plus sel [ne]
 * (a selection-only bias; NULL: none) within the n_grp_used best of n_grp
 * groups (n_grp <= 1: none), the weights the probabilities. Renormalised to
 * sum 1 if norm, times scale (0: 1), then each pick's weight times esc[its
 * expert] (Gemma 4; NULL: none). -1: k, ne or n_grp out of range. */
int cu_moe_route(void *st, const float *logits, const float *bias, const float *esc, int *pick,
                 float *wgt, int rows, int ne, int k, int gating, int norm, float scale,
                 const float *sel, int n_grp, int n_grp_used);
/* Tests: cu_moe_route one thread a row, every step in order: the bits
 * cu_moe_route must give. */
int cu_moe_route_ref(void *st, const float *logits, const float *bias, const float *esc,
                     int *pick, float *wgt, int rows, int ne, int k, int gating, int norm,
                     float scale);
/* The entries pick [entries] grouped by expert in expert, then entry,
 * order: sorted entry i is entry er[i] of expert eid[i]; ofs[e] ..
 * ofs[e + 1] are expert e's (ofs: ne + 1 ints). */
int cu_moe_sort(void *st, const int *pick, int *eid, int *er, int *ofs, int entries, int ne);
/* For every expert e and sorted entry i of it (entries of them in all),
 * out[scatter ? er[i] : i] = W_e . in[gather ? er[i] / k : i], W_e [d][n]
 * of type wt at w + e * stride; an entry's result does not depend on the
 * other entries. */
int cu_moe_gemv(void *st, const void *w, size_t stride, int wt, const float *in, float *out,
                const int *ofs, const int *er, int n, int d, int ne, int k, int entries,
                int gather, int scatter);
/* cu_moe_gemv for Q4_K, Q5_K or Q6_K experts on cu_quant_q8 activations xq
 * (rows_all rows of n): out[scatter ? er[i] : i] = W_e . xq[gather ? er[i]
 * / k : i] for sorted entry i of expert e = eid[i]. Each entry's result has
 * the bits of cu_gemv_kq8 of its row on its expert's weights, so it does
 * not depend on the other entries. -1: wt not a K-quant or n % 256. */
int cu_moe_gemv_kq8(void *st, const void *w, size_t stride, int wt, const void *xq, float *out,
                    const int *eid, const int *ofs, const int *er, int n, int d, int k,
                    int entries, int rows_all, int gather, int scatter, int form);
/* cu_moe_gemv on F16 tensor cores for prefill-sized steps (row 5-123): xh
 * is the input as half ([rows][n], gathered by er[i] / k when gather, or
 * [entries][n]), max_entries the most entries one expert can hold (the
 * step's rows). Each expert's weights are read once a tile of 32 of its
 * entries. -1: n not a multiple of 32. Only where cu_kq_gemm_usable. */
int cu_moe_gemm(void *st, const void *w, size_t stride, int wt, const void *xh, float *out,
                const int *ofs, const int *er, int n, int d, int ne, int k, int max_entries,
                int gather, int scatter);
/* Sorted entry i (cu_moe_sort) of expert eid[i]: out[scatter ? er[i] :
 * i][j] += b[eid[i] d + j] for j < d (GPT-OSS's expert biases, rows as
 * cu_moe_gemv writes them). */
int cu_moe_bias(void *st, float *out, const float *b, const int *eid, const int *er, int entries,
                int d, int scatter);
/* x [rows][dim] += sum over c < k of wgt[r][c] y[r k + c], in pick order, then the shared
 * expert's output sy [rows][dim] (NULL: none) times sigmoid(sg[r]) (sg NULL: times 1). With
 * set, x = that sum (Gemma 4's routed branch). */
int cu_moe_combine(void *st, float *x, const float *y, const float *wgt, const float *sy,
                   const float *sg, int rows, int dim, int k, int set);
/* The scales of an 8-bit KV cache (--kv-type i8, 2026-12-02): one F16
 * per 32 elements of a head's row, at the element's offset / 32. NULL in
 * the calls below: the cache's elements are F16. */
typedef struct {
    void *k, *v;
} CuKvScales;
/* The KV cache is in blocks of CU_KV_BS positions (docs/design/gpu-paged-kv.md): tbl is the
 * step's block tables on the device, int r holding row r's offset from r to its entries
 * (block ids for positions 0 .. pos[r], one per CU_KV_BS). In a block, a layer's KV starts
 * kv_ofs elements into each position's pos_elems (every layer's heads x width: Gemma 4's
 * layers have their own), each head [CU_KV_BS][hd]. max_seq is unused (kept for the
 * signature). */
#define CU_KV_BS 16
/* k, v [rows][nk][hd] into the cache at (row r's block for pos[r], head) of such a layer:
 * F16 (sc NULL, saturated to +-65504), or 8-bit codes with their scale
 * (sc set: amax / 127 per 32 elements, codes rounded half to even, as the
 * Vulkan module's 8-bit cache; hd a multiple of 32). */
int cu_kv_store(void *st, const float *k, const float *v, void *kc, void *vc, const CuKvScales *sc,
                const int *pos, const int *tbl, int rows, int nk, int hd, int max_seq, int kv_ofs,
                int pos_elems);
/* A layer's attention options (row 5-09): a sliding window (the last
 * window positions, the row's own included; 0 = all) and sink logits
 * [nq] in each head's softmax sum (GPT-OSS; NULL = none). NULL: neither. */
typedef struct {
    int window;
    const float *sinks;
    float softcap;   /* Gemma 2: scores -> softcap tanh(score / softcap) after the scale; 0: none */
} CuAttnOpt;
/* Causal attention of q [rows][nq][hd] over each row's slot, positions
 * 0..pos[r] (a window's last ones, opt), into out [rows][nq][hd], one
 * block per (row, KV head, split).
 * rowmap (NULL: rows 0 .. rows - 1) lists the rows to do, rows of them.
 * part not NULL: split s takes positions [s chunk, (s + 1) chunk) of each
 * row (n_split x chunk must cover every row's context, n_split >= 1) with
 * partials in part, [rows][nq][n_split][hd + 2] floats; a row's result
 * then depends on chunk, not on n_split or the other rows. part NULL: one
 * block per (row, KV head), n_split and chunk ignored (other bits).
 * hd is 64, 128, 256 or 512 and nq / nk at most 8 (cu_attn_ok). kv_ofs and pos_elems
 * place the layer's KV as cu_kv_store. */
int cu_attention(void *st, const float *q, const void *kc, const void *vc, const CuKvScales *sc,
                 const int *pos, const int *tbl, float *out, float *part, int rows, int nq, int nk,
                 int hd, int max_seq, int kv_ofs, int pos_elems, float scale, int n_split,
                 int chunk,
                 const int *rowmap, const CuAttnOpt *opt);
/* Attention for prompt runs on tensor cores: blocks holds n_blocks (first
 * row, rows) pairs, each up to CU_ATTN_RB rows of one slot at consecutive
 * positions; K and V are read once per block instead of once per row.
 * Head widths 64 and 128, on a device whose per-block shared memory
 * holds the kernel's tiles (cu_attn_rows_ok). */
#define CU_ATTN_RB 64
enum { CU_ATTN_ROWS_HD64 = 1u, CU_ATTN_ROWS_HD128 = 2u };
/* For the current device, which allows smem_optin bytes of shared memory
 * per block (cudaDevAttrMaxSharedMemoryPerBlockOptin): opts the kernel in
 * for each head width that fits and returns those as CU_ATTN_ROWS_* bits.
 * Head width 64 takes 18 KiB, 128 takes 34 KiB: every device from Volta
 * on fits both. */
unsigned cu_attn_rows_setup(int smem_optin);
/* Whether cu_attention_rows runs head width hd, given setup's mask. */
int cu_attn_rows_ok(int hd, unsigned mask);
int cu_attention_rows(void *st, const float *q, const void *kc, const void *vc,
                      const CuKvScales *sc, const int *pos, const int *tbl, float *out,
                      const int *blocks, int n_blocks, int nq, int nk, int hd, int max_seq,
                      int kv_ofs, int pos_elems, float scale, const CuAttnOpt *opt);
int cu_attn_ok(int hd, int group);
/* Trellis codes (quant/trellis.h, 2026-11-23). x [rows][n] rotated into
 * out [rows][n] (quant/rht.h tr_rht's bits): signs one bit a column, bt
 * Paley's factor transposed for p > 2 (else NULL), norm (float)(1 /
 * sqrt(n)). n * 4 bytes must fit a block's shared memory (48 KiB). */
int cu_tr_rht(void *st, const float *x, float *out, const uint32_t *signs, const float *bt, int n, int a, int p,
              float norm, int rows);
/* out[r][map(j)] (+)= scale[j] sum_c table[state_jc] x[r][c] for the
 * grows rows of one row group (map NULL: row j), x rotated. d: the
 * matrix's rows (out's stride). n % 32 == 0. */
int cu_tr_gemv(void *st, const uint32_t *codes, const float *scales, const int *map, const float *table,
               const float *x, float *out, int n, int d, int k, int grows, int rows, int acc);
/* One row group's rows as F16, dst[map(j)][c] = half(table[state] scale[j]). */
int cu_tr_dequant_f16(void *st, const uint32_t *codes, const float *scales, const int *map, const float *table,
                      int n, int k, int grows, void *dst);
/* One row group through cu_kq_gemm's kernel (row 5-82): out[r][map(j)] (+)=
 * sum_c W_j[c] xh[r][c] for the group's grows rows, W_j its rows decoded as
 * cu_tr_dequant_f16 does, xh [rows][n] half (the rotated input), rows at
 * most CU_KQ_MAX_ROWS, n a multiple of 32; out has d columns. A row's
 * output does not depend on the step's other rows. Only where
 * cu_kq_gemm_usable says the device runs it. */
int cu_tr_gemm(void *st, const uint32_t *codes, const float *scales, const int *map,
               const float *table, const void *xh, float *out, int n, int d, int k, int grows,
               int rows, int acc);

/* dst[i] = src[idx[i]] for i < count, rows of width floats. */
int cu_gather_rows(void *st, const float *src, float *dst, const int *idx, int count, int width);
/* Rows by a device list (a draft undo's, read on the device, so a graph serves any list):
 * for k < list[0] of at most cap, with e = list[1 + k], src row e into dst row k (mode 0),
 * src row k into dst row e (1), or src row e into dst row e (2); width floats a row, rows
 * src_stride and dst_stride floats apart (0: width). */
int cu_list_rows(void *st, const float *src, float *dst, const int *list, int cap, int width,
                 size_t src_stride, size_t dst_stride, int mode);

/* Qwen3.5's Gated DeltaNet (qwen35_attention.c; the Vulkan module's
 * q35_conv, q35_delta and q35_gate shaders, the same state layout). The
 * kernels walk the step's rows in step order, ord[k] the device row of
 * step row k (cu_model.c's stage_meta puts decode rows first); a slot's
 * rows come together and in position order there. A row at position 0
 * reads a zero history and state, and a slot's last row of the step
 * stores them back, so no op resets a sequence.
 * cu_q35_conv: the depthwise causal conv1d (k taps, 2..8) of x [rows][c]
 * with each slot's history hist [slot][nlin][k - 1][c] at linear layer
 * li, then SiLU, into out [rows][c]; kern [c][k], a channel's taps
 * contiguous. With gated set it is LFM2's gated short conv (nemotron_h.c's
 * shortconv_rows): x is [rows][3 c] of [b | c | x], the conv runs over b *
 * x (the history keeps that), and out is c * conv, no SiLU. */
int cu_q35_conv(void *st, const float *x, float *out, float *hist, const float *kern,
                const int *pos, const int *slot, const int *ord, int rows, int c, int k, int li,
                int nlin, int gated);
/* Tests: cu_q35_conv a thread per channel over the step's rows in turn at
 * every row count: the bits cu_q35_conv (the rows in parallel from 8 rows)
 * must give. */
int cu_q35_conv_ref(void *st, const float *x, float *out, float *hist, const float *kern,
                    const int *pos, const int *slot, const int *ord, int rows, int c, int k,
                    int li, int nlin, int gated);
/* The recurrence of nv v-heads of state width 128 (a block per v-head and slot)
 * over xc [rows][(2 nk + nv) * 128] ([q | k | v], the conv's output):
 * per row q and k of the row's k-head L2-normed, beta = sigmoid(beta),
 * g = exp(a * softplus(alpha + dtb)), S = g S, S += k (beta (v - S^T k))^T,
 * o = S^T q / sqrt(128), then the gated norm o = rmsnorm(o) * nw *
 * silu(z) (sig_gate: * sigmoid(z), Qwen4) into out [rows][nv * 128].
 * State st [slot][nlin][nv][128][128] ([i][d]), slots 0 .. n_slots - 1.
 * block_heads: k-head hv / (nv / nk) (Qwen3-Next), else hv % nk (Qwen3.5). */
int cu_q35_delta(void *st, const float *xc, const float *z, const float *beta,
                 const float *alpha, float *state, float *out, const float *a,
                 const float *dtb, const float *nw, const int *pos, const int *slot,
                 const int *ord, int rows, int nk, int nv, int li, int nlin, int block_heads,
                 int sig_gate, float eps, int n_slots);
/* Tests: cu_q35_delta a block per v-head, the slots' rows one after
 * another (n_slots unused): the bits cu_q35_delta must give. */
int cu_q35_delta_ref(void *st, const float *xc, const float *z, const float *beta,
                     const float *alpha, float *state, float *out, const float *a,
                     const float *dtb, const float *nw, const int *pos, const int *slot,
                     const int *ord, int rows, int nk, int nv, int li, int nlin,
                     int block_heads, int sig_gate, float eps);
/* The full-attention layers' [Q | gate] heads, qg [rows][nq][2 hd]:
 * mode 0 copies each head's Q into q [rows][nq][hd]; mode 1 multiplies
 * q (attention's output by then) by sigmoid(gate), element by element. */
int cu_q35_gate(void *st, const float *qg, float *q, int rows, int nq, int hd, int mode);

/* Qwen4's hyper-connections (transformer/qwen4.h, qwen4.c's hc_* and
 * ple_apply): each row holds hc residual streams of dim floats, res
 * [rows][hc][dim]. cu_hc_norm: each stream RMS-normed by its own gamma
 * ([hc][dim]) into out (may be x). cu_hc_act: the mixer's down output lo
 * [rows][lr + ni] over hc, its lr low-rank values SiLU'd into lr_out
 * [rows][lr] and its ni injection logits into inject [rows][ni].
 * cu_hc_mix: out [rows][dim] = (1 / hc) sum_s xn_s * sigmoid(gate_s).
 * cu_hc_combine: res_s += 2 sigmoid(inject_s) * y, or with inject NULL
 * res_s = y (the embedding into every stream). */
int cu_hc_norm(void *st, const float *x, const float *gamma, float *out, int rows, int hc, int dim,
               float eps);
int cu_hc_act(void *st, const float *lo, float *lr_out, float *inject, int rows, int lr, int ni,
              int hc);
int cu_hc_mix(void *st, const float *xn, const float *gate, float *out, int rows, int hc, int dim);
int cu_hc_combine(void *st, float *res, const float *y, const float *inject, int rows, int hc,
                  int dim);
/* out [rows][dim] = (1 / hc) sum_s res_s, the streams' mean (a DFlash tap). */
int cu_hc_mean(void *st, const float *res, float *out, int rows, int hc, int dim);
/* The n-gram embedding's gate: per (row, stream), key [rows][hc][dim]
 * and res's streams normed (nk, nq; key in place), g = sigmoid(sign(d)
 * sqrt(|d|)) of their dot d over sqrt(dim), gv's stream = val [rows][dim]
 * * g. cu_ple_conv: res += gv + silu(the dilated causal conv of cn, each
 * slot's history hist [slot][(k - 1) dil + 1][c] a ring keyed by position),
 * rows in step order (ord), as cu_q35_conv; a position before 0 reads 0. */
int cu_ple_gate(void *st, float *key, const float *res, const float *val, const float *nk,
                const float *nq, float *gv, int rows, int hc, int dim, float eps);
int cu_ple_conv(void *st, float *res, const float *gv, const float *cn, float *hist, const float *w,
                const int *pos, const int *slot, const int *ord, int rows, int c, int k, int dil);
/* Qwen4's sparse attention indexer (transformer/qwen4_qsa.h). cu_qsa_store:
 * each row's raw key kraw [rows][d] into raw [slot][max_seq][d] at its
 * position, then each block of ratio cells a row completes pooled into
 * pooled [slot][max_seq / ratio + 1][d] (the mean of its raw keys, RMS-normed
 * by kn, NEOX-rotated over rot dims at its first cell, freq [rot / 2]).
 * cu_qsa_pick: per row, its (pos + 1) / ratio complete blocks scored by its
 * normed, rotated query heads q [rows][nh][d] (sum of relu(q_h . pooled_b) /
 * sqrt(d)) into score [rows][max_seq / ratio + 1]; past n_top blocks the
 * n_top best (ties to the earlier block), their cells and the tail cells
 * into sel [rows][stride] ascending, the count into nsel (0: none, dense).
 * cu_attention_sel: the rows with nsel > 0 attend to their cells only (a
 * block per row and query head), into out [rows][nq][hd] over the dense
 * attention's rows; K and V as cu_attention reads them. hd 64, 128 or 256,
 * stride * 4 bytes at most 40 KiB. */
int cu_qsa_store(void *st, const float *kraw, float *raw, float *pooled, const float *kn,
                 const float *freq, const int *pos, const int *slot, int rows, int d, int ratio,
                 int max_seq, int rot, float eps);
int cu_qsa_pick(void *st, const float *q, const float *pooled, const int *pos, const int *slot,
                float *score, int *sel, int *nsel, int rows, int nh, int d, int ratio, int n_top,
                int max_seq, int stride);
int cu_attention_sel(void *st, const float *q, const void *kc, const void *vc, const CuKvScales *sc,
                     const int *tbl, const int *sel, const int *nsel, float *out, int rows, int nq,
                     int nk, int hd, int max_seq, int kv_ofs, int pos_elems, int stride,
                     float scale);
/* ids[r] = sample_argmax of row r of logits (n values, rows pitch
 * floats apart), its tie rule included: the first index of the largest
 * value, a NaN never chosen unless logits[0] is (row 5-193). */
int cu_argmax(void *st, const float *logits, int *ids, int rows, int n, size_t pitch);
/* The EOS masks of greedy rows (row 5-193): list[0] entries follow, each
 * an offset into logits that gets -inf, as gen_session's masks write the
 * host's row before its argmax. The count is read on the device, so a
 * graph replays one launch for any list up to max (the grid's span). */
int cu_mask_ids(void *st, float *logits, const int *list, int max);

/* Encoders (2026-11-25, cuda/cu_encoder.h). LayerNorm of rows of x into
 * out (out may be x; w, b NULL: none). */
int cu_enc_layernorm(void *st, const float *x, const float *w, const float *b, float *out, int n, int rows,
                     float eps);
/* Element-wise over n elements of x: ADD x += y; BIAS x[i] += y[i % m];
 * GELU (erf, bert's FFN) and RELU of x; MUL_SILU x *= silu(y); GLU x [rows][m] =
 * act(y[r][i]) * y[r][m + i] from y [rows][2m] (sub 0 GELU tanh, 1 GELU
 * erf, 2 SiLU), n = rows * m. */
enum { CU_ENC_EW_ADD = 0, CU_ENC_EW_BIAS, CU_ENC_EW_GELU, CU_ENC_EW_RELU, CU_ENC_EW_MUL_SILU, CU_ENC_EW_GLU };
int cu_enc_ew(void *st, float *x, const float *y, size_t n, int m, int op, int sub);
/* NEOX RoPE of q, k [rows][nh][hd] at pos[r] from cs [position][hd / 2]
 * (cos, sin) pairs. */
int cu_enc_rope(void *st, float *q, float *k, const int *pos, const float *cs, int rows, int nh, int hd);
/* Bidirectional attention of query blocks [blk0, blk0 + n_blk) into out,
 * rows [n][nh][hd]: block b is the rows from blk[b] to 16 rows or its
 * sequence's end (dv_enc_blocks, backend/enc_blocks.h); row i sees keys j
 * in [lo[i], hi[i]) and, with half_window > 0, |i - j| <= half_window.
 * hd 32, 64 or 128 (cu_enc_attn_ok). */
int cu_enc_attn_ok(int hd);
int cu_enc_attention(void *st, const float *q, const float *k, const float *v, float *out,
                     const int *lo, const int *hi, const int *blk, int nh, int hd, int half_window,
                     int blk0, int n_blk, float scale);

/* Tensor parallel (2026-11-30, ROADMAP 5.6). The all-reduce of count
 * floats of partial sums over n_ranks ranks, each on its own stream (and
 * GPU), through host memory all of them map: hbuf [2][n_ranks][count]
 * floats and flags [n_ranks * 32] unsigned (one cache line a rank), both
 * zeroed once and shared by the group; counter ([2] unsigned) and err
 * are this rank's, in device memory, zeroed once. Each rank queues the
 * same sequence of calls; call k of every rank meets the others' call k.
 * x += the sum of the ranks' part in rank order, the same bits on every
 * rank. A rank that waits longer than budget_ns
 * nanoseconds of wall time sets *err and goes on (its result is then
 * wrong: the caller fails the step). NB: every rank's stream must be able
 * to run its wait while the others are still queueing: the ranks' streams
 * run concurrently. Anything that serializes launches or kernels
 * (CUDA_LAUNCH_BLOCKING=1, compute-sanitizer, one GPU without concurrent
 * kernels for ranks as streams) turns each wait into a budget expiry. */
int cu_tp_allreduce(void *st, float *x, const float *part, float *hbuf, unsigned *flags,
                    unsigned *counter, int *err, int rank, int n_ranks, size_t count,
                    long long budget_ns);
/* Loads cu_tp_allreduce's kernels on the current device (before a group's
 * first step: a kernel loaded at its first launch may wait for a spinning
 * one). Returns 0 or -1. */
int cu_tp_kernels_load(void);

/* cuda/cu_hotexp.cu (row 5-245): a host layer's cached experts with the
 * host's arithmetic. entries picks; pick i is expert slot[i] (weights at
 * w1, w3 + slot * s13 and w2 + slot * s2, GGUF's own Q4_K blocks for gate
 * and up, Q6_K (q6) or Q4_K for down) on Q8_K activation row row[i] of xq
 * (cu_hx_q8k_bytes() a block, dim / 256 blocks a row); its down output,
 * before the routing weight, into y [entries][dim]. g, u [entries][eh]
 * and hq [entries][eh / 256 blocks] are scratch. poly: the host's SiLU is
 * its AVX-512 polynomial (else glibc's expf). Each output has the bits of
 * transformer/moe_experts.c's single pick on an x86-64 host. -1: dim or eh
 * not a multiple of 256, or a failed launch. */
int cu_hx_experts(void *st, const void *w1, const void *w3, size_t s13, const void *w2, size_t s2,
                  int q6, const void *xq, const int *slot, const int *row, int entries, int dim,
                  int eh, float *g, float *u, void *hq, float *y, int poly);
size_t cu_hx_q8k_bytes(void);
/* cuda/cu_hotexp.cu (row 5-305): a host layer's shared expert with the
 * host's arithmetic, its gate, up (w1, w3: sh rows of dim) and down (w2:
 * dim rows of sh) Q8_0 in the GEMV's device layout, on rows Q8_0
 * activation rows x0 (cu_hx_q80_bytes() a block, dim / 32 blocks a row):
 * each row's down output into y [rows][dim]. g, u [rows][sh] are scratch;
 * poly as cu_hx_experts.
 * Each output has the bits of transformer/moe_experts.c's single pick of
 * an all-Q8_0 job on an x86-64 host. -1: dim or sh not a multiple of 32,
 * sh above 4096, or a failed launch. */
int cu_hx_shared(void *st, const void *w1, const void *w3, const void *w2, const void *x0,
                 int rows, int dim, int sh, float *g, float *u, float *y, int poly);
size_t cu_hx_q80_bytes(void);
/* Row 5-257: nb Q6_K blocks of a matrix (GGUF's 210-byte blocks, as the
 * MoE split's expert cache holds them) into the layout cu_model.c's
 * plain_host gives a streamed set (the 192 bytes of every block, then each
 * block's 16 scales and d as f32), on the stream: the bytes st_fill would
 * have written, so a step's bits do not depend on where they came from. */
int cu_q6k_plain(void *st, const void *src, void *dst, int nb);

#ifdef __cplusplus
}
#endif

#endif /* DAVROS_CUDA_CU_KERNELS_H */
