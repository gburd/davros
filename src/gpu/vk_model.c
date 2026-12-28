/*
 * gpu/vk_model.c — see gpu/vk_model.h.
 */
#include "gpu/vk_model.h"

#include "gpu/vk_shaders.h"
#include "backend/q8_0_r16.h"
#include "core/gguf_reader.h"
#include "quant/rht.h"
#include "quant/trellis.h"
#include "core/unpack.h"
#include "transformer/gemma4.h"
#include "transformer/qwen4.h"
#include "transformer/qwen4_qsa.h"
#include "transformer/nemotron_h.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#if !defined(_WIN32)
#include <poll.h>
#include <unistd.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <string.h>

#define LOCAL 256
/* A slot's rows one step may record for a draft undo: its decode row and up to 8 drafts
 * (SPEC_POLICY_MAX_DEPTH, engine/spec_policy.h; the module links nothing of the engine). */
#define VK_Q35_RB_ROWS 9
/* Qwen4: each slot's last tokens by position, for the n-gram hashes (ngram <= 8). */
#define Q4_TOKS 8
#define ATTN_GQA_MAXG 8   /* MAXG in attn_gqa.comp */
#define QSA_SEL_MAX 4096 /* attn_sel.comp's SMAX: a row's picked cells (16 KiB of scores) */
#define ATTN_MAX_SPLIT 32 /* split-K chunks per row (partials buffer size) */
#define VK_KV_BS 16       /* positions a KV block holds: DV_KV_BLOCK, common.glsl KV_BS */
#define MOE_MV_ENTRIES 16 /* moe_mv.comp up to this many entries (2 rows at top-8), moe_mm past */
/* attn_rows split-K (2026-12-02): a block step whose context reaches ROWS_SPLIT_CTX positions
 * cuts it into chunks of ROWS_CHUNK positions, at most ROWS_MAX_SPLIT (a fixed chunk, so a
 * row's partials do not depend on the step's other rows). */
static int ROWS_SPLIT_CTX = 1024, ROWS_CHUNK = 512;   /* DAVROS_VK_ROWS_SPLIT=ctx,chunk (tests) */
static int ROWS_SPLIT_WGS = 512;   /* no split from this many (block, head) workgroups */
#define ROWS_MAX_SPLIT 16
/* The classifier runs on at most this many rows at a time, so the device
 * logits buffer holds LOGIT_ROWS rows rather than a step's: 512 rows of
 * Qwen2.5's 152k vocabulary are 297 MiB, which kept Qwen2.5-7B Q8_0 (7.2
 * GiB of weights) off an 8 GB GPU. Decode steps want at most --parallel
 * rows (plus drafts) and prompt chunks one, so most steps take one pass. */
#define LOGIT_ROWS 64
/* The MoE split's hot-expert cache: the most slots filled a step (a slot
 * is one expert's gate, up and down: 3 MB for Qwen3-30B-A3B Q4_K_M, about
 * 0.25 ms over the RTX 3070 Ti's PCIe). */
#define CACHE_REFILL_MAX 8
#define ROWS_QB 16        /* QB in attn_rows.comp: rows per block */
/* Choices measured per device, by exact PCI vendor and device ID: a device
 * the table does not name takes VK_DEV_TUNE_DEFAULT. An entry leaves a
 * default only where it was measured to gain beyond the A/A spread in
 * every case measured and lose in none; a choice that changes which kernel
 * runs changes bits, so it is keyed on the device, never on a probe.
 *
 * attn_rows_min (row 5-160): the shortest run of prompt rows (consecutive
 * positions of one slot) that takes attn_rows.comp. Measured with one
 * slot's tail of 2 to 32 prompt rows after 512, 2,048 and 4,096 positions
 * (SmolLM2-1.7B Q4_K_M, GPU ms, A/A then rotated rounds). On the RTX 3070
 * Ti Laptop 4-row tails run 13-24% faster on attn.comp, but at 16 a 12-row
 * tail lost 3% at 2,048 positions and 13% at 4,096; on the T4 tails of 4
 * to 12 rows gained 2-35% at 16 and longer ones held.
 *
 * q5k_native (row 5-07): Q5_K projections stay in their own format (5.5
 * bits a weight) on the 8-bit kernels, else they are converted to Q8_0 at
 * upload (8.5 bits). No device takes the own format yet: it wins only at
 * the steps matvec_kq does not run. SmolLM2-1.7B Q5_K_M, GPU ms a step,
 * against the Q8_0 copy (review w8-vk8-7): on the T4 decode of 1 row
 * 8.35 -> 7.54 and 512-row prompts 183.25 -> 169.31, but 4 to 64 rows,
 * where Q5_K runs matvec_kq and the copy matvec_q8, lose 6-29% (16 rows
 * 21.94 -> 26.88, a 64-row prompt 52.97 -> 68.51); on the RTX 3070 Ti
 * Laptop prompts lose 4-6% (the Q5_K kernel 59.5-60.9 ms against the
 * copy's 49.2-50.2). The UHD 630 is unmeasured (no cooperative matrices:
 * its prompt steps take other kernels).
 *
 * mv_rows_q8 (row 5-167): with cooperative matrices, the most rows an
 * 8-bit step (Q8_0, the Q5_K copy, Q4_K, Q6_K) runs on matvec before the
 * GEMM (matmul_q8_cm, matmul_kq_cm) takes it; 0 keeps MVQ_ROWS_CM (64).
 * The entry is the most rows at which some step kind or weight type still
 * loses on the GEMM, so every longer step gains or ties. SmolLM2-1.7B, GPU
 * ms a step, the GEMM over matvec at decode steps (a row per slot), one
 * slot's prompt rows, and decode rows with a prompt chunk (2026-12-08,
 * 3-6 rounds). RTX 3070 Ti Laptop: decode and mixed steps cross between
 * 32 and 40 rows (x0.86-0.93 at 40), prompt rows between 48 and 56
 * (x1.09-1.14 at 40, x0.94-1.02 at 48); at 56 and 64 every kind runs
 * x0.67-0.79, Q8_0, the Q5_K copy and Q4_K_M alike: 56. Tesla T4: Q4_K
 * and Q6_K cross between 32 and 40 rows (x0.78-0.91 at 40), the Q5_K copy
 * at about 40 (x0.98-1.00) and Q8_0 between 40 and 48 (x1.03-1.04 at 40,
 * x0.96-1.00 at 48); at 56 and 64 every kind and type runs x0.59-0.88: 48.
 * Note that a step past the bound runs another kernel, so the bound also
 * caps how far a decode step drafts with each row's bits kept
 * (vk_model_same_kernel_rows). */
static const VkDevTune VK_DEV_TUNE_DEFAULT = { 0, 0, 4, 0, 0 };
static const VkDevTune VK_DEV_TUNE[] = {
    { 0x10DE, 0x1EB8, 16, 0, 48 },   /* Tesla T4 (TU104) */
    { 0x10DE, 0x24A0, 8, 0, 56 },    /* GeForce RTX 3070 Ti Laptop GPU (GA104) */
};

VkDevTune vk_dev_tune(uint32_t vendor, uint32_t device) {
    for (size_t i = 0; i < sizeof(VK_DEV_TUNE) / sizeof(VK_DEV_TUNE[0]); i++)
        if (VK_DEV_TUNE[i].vendor == vendor && VK_DEV_TUNE[i].device == device)
            return VK_DEV_TUNE[i];
    VkDevTune t = VK_DEV_TUNE_DEFAULT;
    t.vendor = vendor;
    t.device = device;
    return t;
}

/* Push-constant blocks; layouts match the shaders (scalar layout). */
typedef struct { uint64_t w, x, out; uint32_t n, d, rows, wtype, accumulate; uint32_t pad; } PMatmul;
/* PMatmul.pad: matmul.comp's y0 (mm's row-tile split); 0 for every other kernel. */
typedef struct { uint64_t x, w, out; uint32_t n, rows; float eps; } PRms;
typedef struct {
    uint64_t q, k, pos, freq;
    uint32_t rows, nq, nk, hd, layout;
    float freq_scale, ext_factor, attn_factor, corr0, corr1;
    uint32_t rot;
    uint32_t qs, ks;   /* head strides in q and k (0: hd), MLA's (record_mla) */
} PRope;
/* kv_ofs: the layer's first element of a slot's position (the earlier layers' heads x
 * widths, Layer.kv_ofs); pos_elems: every layer's of the part (VkModel.pos_elems). */
typedef struct {
    uint64_t k, v, kc, vc, pos, tbl;
    uint32_t rows, nk, hd, max_seq, kv_ofs, pos_elems;
    uint64_t kcs, vcs;
} PKv;
/* map: attn's rowmap, attn_rows' blocks. window: a sliding layer's window (0: all), in the
 * head width's place (the shaders take it as HD), so the block stays within the 128 bytes
 * every Vulkan device takes; sinks: the layer's [nq] sink logits (0: none). */
typedef struct {
    uint64_t q, kc, vc, pos, tbl, out;   /* tbl: the rows' block tables (stage_tables) */
    uint32_t rows, nq, nk, window, max_seq, kv_ofs, pos_elems;
    float scale;
    uint32_t chunk, n_split;
    uint64_t part, map, kcs, vcs, sinks;
} PAttn;
/* attn_mla.comp and mla_row.comp (record_mla). */
typedef struct {
    uint64_t q, kc, pos, tbl, out;
    uint32_t rows, nq, w, lora, max_seq, kv_ofs, pos_elems;
    float scale;
} PAttnMla;
typedef struct {
    uint64_t x, w, out;
    uint32_t rows, n, xs, xo, os, oo;
    float eps;
    uint32_t mode;
} PMlaRow;
typedef char pattn_fits_check[sizeof(PAttn) <= 128 ? 1 : -1];
typedef struct { uint64_t part, out; uint32_t rows, nq, hd, n_split; uint64_t blocks; } PAttnReduce;
typedef struct { uint64_t g, u; uint32_t n, act, w, us; } PSilu;
/* nv V heads after Q's and K's, normed without a weight (Gemma 4); nv 0: none. */
typedef struct { uint64_t q, k, qn, kn; uint32_t rows, nq, nk, hd; float eps; uint32_t nv;
                 uint64_t v; } PQkNorm;
typedef struct { uint64_t x; uint32_t n, op; float s; } PScale;   /* scale.comp */
typedef struct {   /* lora_a.comp */
    uint64_t x, slot, tab[3], t;
    uint32_t n, n_slots;
} PLoraA;
typedef struct {   /* lora_b.comp */
    uint64_t slot, tab[3], y[3], t;
    uint32_t d[3], nt, n_slots;
} PLoraB;
typedef struct { uint64_t x, tab; uint32_t dim, rows, layer; } PSteer;   /* steer.comp */
typedef char plora_fits_check[sizeof(PLoraB) <= 128 && sizeof(PLoraA) <= 128 ? 1 : -1];
typedef struct {
    uint64_t logits, pick, wgt;
    uint32_t rows, ne, k, gating, norm;   /* gating: 0 softmax, 1 sigmoid, 2 softmax of picks */
    float scale;
    uint64_t bias;
    uint64_t escale;   /* [ne] per-expert weight scale (Gemma 4), 0: none */
    uint64_t sel;      /* [ne] selection-only bias (DeepSeek-V3), 0: none */
    uint32_t n_grp, n_grp_used;   /* group-limited routing (DeepSeek-V3); n_grp <= 1: none */
} PMoeRoute;
typedef struct { uint64_t out, b, eid, er; uint32_t rows, d, scatter; } PMoeBias;
typedef struct { uint64_t pick, eid, xr, er, ofs, tl; uint32_t n, ne, k, ntl; } PMoeSort;
typedef struct {
    uint64_t w, x, out, eid, xr, er, wstride;
    uint32_t n, d, rows, wtype, gather, scatter;
    uint64_t tl;   /* moe_mm only: moe_sort's tile list, and the dispatch's first tile */
    uint32_t t0;
} PMoeMm;
typedef struct { uint64_t x, y, wgt, sy, sg; uint32_t rows, dim, k, set; } PMoeCombine;
#define MOE_MAXK 16     /* MAXK in moe_route.comp */
#define MOE_MAXE 512    /* cnt[] in moe_sort.comp */
#define MOE_MAXG 64     /* MAXG in moe_route.comp */

/* The most moe_mm tiles (moe_sort.comp's: up to 32 entries of one expert) that E entries over
 * ne experts can need: each expert used takes ceil(c / 32) of them, and at most min(E, ne)
 * experts are used, so at most (E + 31 min(E, ne)) / 32. */
static int moe_tiles(int E, int ne) {
    int used = E < ne ? E : ne;
    return (E + 31 * used) / 32;
}

/* The multiply-adds of one moe_mm dispatch, at most (but one tile, whatever its size): the
 * dispatches of a step's tiles run back to back with no barrier between them. Sized for an
 * Intel UHD 630, whose i915 driver preempts a compute context only between dispatches and
 * resets the GPU when one runs past its 640 ms preemption timeout: GPT-OSS-20B's MXFP4 experts
 * run about 2e10 a second there, so ~25 ms a dispatch; a step's first touch of the experts
 * took 12x that (302 ms at 1e9, 2026-12-10), so the bound keeps a margin for it. */
#define MOE_MM_DISPATCH_FMAS 5e8

/* The same for matmul_q8 on a device whose integer dots are emulated (vk_idot_emulated, so
 * only with DAVROS_VK_IDOT=1: the tests on llvmpipe and on a UHD 630), counting its tiles'
 * padded multiply-adds. On a UHD 630 SmolLM2-135M's head (49152 x 576) at 24 rows, one
 * dispatch of 768 64-row tiles, took 0.47-0.63 s on a loaded host (2026-12-25), and i915
 * reset the context in about 1 of 3 runs (row 5-312): the emulated dots run about 2e9 a
 * second there, so ~0.1 s a dispatch. */
#define Q8MM_EMU_DISPATCH_FMAS 2e8

/* The multiply-adds of one submit on a device whose memory is the host's (an integrated GPU,
 * llvmpipe), at most (but one cut unit: a layer's attention half, its FFN half, or one
 * classifier pass): record_step submits and waits before a unit that would pass it. i915
 * cancels a request still running after 20 s (CONFIG_DRM_I915_REQUEST_TIMEOUT) whatever its
 * dispatches; a 256-row GPT-OSS-20B step is 20-40 s on a UHD 630 in one submit. The budget is
 * vk_encoder.c's ENC_SUBMIT_FLOPS; at the UHD 630's slowest measured rate (GPT-OSS's MXFP4
 * experts, about 8e9 a second) a submit stays near 1.3 s, and one unit alone (a 256-row
 * GPT-OSS FFN half, 2.5e10) near 3 s. Every kernel and its order stay as they are, so a row's
 * bits do not depend on the cuts. Discrete devices take none (vk_model_set_submit_budget). */
#define SUBMIT_FMAS_HOST_MEM 1e10
/* How long a cut's wait polls the fence before it blocks: a cut submit on a slow device runs
 * seconds, so the poll is short. */
#define SUBMIT_SPIN_NS 1000000LL
typedef struct { uint64_t x, y; uint32_t n, m; } PAdd;
typedef struct { uint64_t x, xq; uint32_t n, rows; } PQuant;
typedef struct { uint64_t x, w, out, xq; uint32_t n, rows; float eps; } PRmsQ8;
typedef struct {
    uint64_t x, out, hist, kern, pos, slot;
    uint32_t rows, C, K, li, nlin, gated;
} PQ35Conv;
typedef struct {
    uint64_t xc, z, beta, alpha, st, out, a, dtb, nw, pos, slot;
    uint32_t rows, nk, nv, li, nlin, block_heads, sig_gate;
    float eps;
} PQ35Delta;
typedef char pq35delta_fits_check[sizeof(PQ35Delta) <= 128 ? 1 : -1];
typedef struct { uint64_t qg, q; uint32_t rows, nq, hd, mode; } PQ35Gate;
/* Qwen4's shaders (hc_norm.comp, hc_elem.comp, ple_gate.comp, ple_conv.comp). */
typedef struct { uint64_t x, g, out; uint32_t dim, hc, n; float eps; } PHcNorm;
typedef struct { uint64_t a, b, c, d; uint32_t n, dim, hc, lr, ni, mode; } PHcElem;
enum { HC_ACT, HC_MIX, HC_COMBINE, HC_FILL, HC_ZERO, HC_MEAN };
typedef struct {
    uint64_t key, res, val, nk, nq, gv;
    uint32_t dim, hc, n;
    float eps;
} PPleGate;
typedef struct {
    uint64_t res, gv, cn, hist, w, pos, slot;
    uint32_t rows, C, K, dil;
} PPleConv;
typedef struct {
    uint64_t kraw, raw, pooled, kn, freq, pos, slot;
    uint32_t rows, d, ratio, max_seq, rot, mode;
    float eps;
} PQsaStore;
typedef struct {
    uint64_t q, pooled, pos, slot, score, sel, nsel;
    uint32_t rows, nh, d, ratio, n_top, max_seq, stride;
} PQsaPick;
typedef struct {
    uint64_t q, kc, vc, tbl, sel, nsel, out, kcs, vcs;
    uint32_t rows, nq, nk, max_seq, kv_ofs, pos_elems, stride;
    float scale;
} PAttnSel;
typedef char pattnsel_fits_check[sizeof(PAttnSel) <= 128 ? 1 : -1];
typedef struct { uint64_t x, out, signs, bt; uint32_t n, a, p, pad; float norm; } PTrRht;
typedef struct { uint64_t codes, x, out, scales, rowmap, table; uint32_t n, d, rows, k, grows, accumulate; } PTrMv;
typedef struct { uint64_t codes, out, scales, rowmap, table; uint32_t n, k, grows, f32; } PTrDq;

/* With cooperative matrices: matvec up to MV_ROWS_CM rows, the small
 * matmul_cm tile up to CM_SMALL_ROWS (DAVROS_VK_MV_ROWS / _CM_SMALL override,
 * for tuning). */
static int MV_ROWS_CM = 4, CM_SMALL_ROWS = 64;
/* With integer dot products: Q8_0 weights take matvec_q8 (8-bit
 * activations) up to a bound (DAVROS_VK_MV_Q8_ROWS overrides),
 * steps past 16 rows in 16-row passes. A step of SmolLM2-1.7B Q8_0 (GPU
 * ms, 2026-11-29): RTX 3070 Ti at 17 / 32 / 64 / 96 rows 13.2 / 15.1 /
 * 29.8 / 45.3 on matvec_q8 against 27.4 / 28.9 / 43.2 / 42.0 on the
 * cooperative-matrix matmul; Iris Xe (no cooperative matrices) at 17 / 64
 * / 256 rows 66 / 172 / 686 against 282 / 292 / 1105 on the tiled matmul,
 * and equal at 512 (Qwen2.5-1.5B). So the bound (VkModel.mv_rows_q8) is
 * MVQ_ROWS_CM with cooperative matrices and MVQ_ROWS_TILED without. A step
 * past it rounds activations differently and is not batch invariant with
 * a smaller one. */
#define MVQ_ROWS_CM 64
#define MVQ_ROWS_TILED 256
/* With matmul_q8 (below) the bound is MVQ_ROWS_Q8MM: on the Iris Xe
 * matvec_q8 takes 90-97 / 172-200 ms at 32 / 64 rows against matmul_q8's
 * 111 / 117 (one 64-row tile either way), and 686-710 at 256 against 451. */
#define MVQ_ROWS_Q8MM 32
/* With matmul_q8_cm (int8 cooperative matrices, below) it stays
 * MVQ_ROWS_CM, so steps of up to 64 rows (decode rows and a prompt chunk)
 * keep matvec_q8's bits: on an RTX 3070 Ti (SmolLM2-1.7B Q8_0, GPU ms,
 * 2026-11-30) the two take the same time at 33 and 48 rows (18-20 and
 * 19-23), and a 64-row step costs 30.4 on matvec_q8 against 19.7-23.2. */
/* matmul_q8.comp's tile: weight rows x input rows, and the 32-element
 * blocks staged per stage. Steps of Q8_0 weights past mv_rows_q8 take it
 * (8-bit activations, integer dots) on a device with integer dots and no
 * cooperative matrices; DAVROS_VK_Q8MM=1 also where it has them, =0
 * never (the f16/f32 matmuls), for comparison. */
#define Q8MM_BM 64
#define Q8MM_BN 64
#define Q8MM_KB 4
/* matmul_q8_cm.comp (2026-11-30): the same products on int8 cooperative
 * matrices (16 x 16 x 32, s8 x s8 -> s32), where the device lists them;
 * it takes the place of matmul_q8 (DAVROS_VK_Q8MM=cm also asks for it,
 * =1 for matmul_q8 instead). Its shape {LOCAL, WM, WN, TM, TN, KB}: 128
 * input rows by 64 weight rows in 8 subgroups (one matrix row each, four
 * weight matrices), two blocks a stage. By a sweep on an RTX 3070 Ti
 * (512-row steps, GPU ms): SmolLM2-1.7B Q8_0 91.7-93.4 against 95.0-98.4
 * for 4,2,1,4,2 and 103.9-106.0 for 4,2,2,4,2; Qwen2.5-7B Q8_0 335-337
 * against 387-392 and 364-368. */
static const uint32_t Q8CM_SHAPE[6] = { 256, 8, 1, 1, 4, 2 };
/* matmul_kq_cm's shapes (2026-12-02): Q4_K, Q6_K, and Q6_K for a step of
 * at least KQ_WIDE_WGS workgroups. Each is Q8CM_SHAPE's 128 x 64 tile, so
 * they share its dispatch grid. Each output adds the same terms in the
 * same order in any shape, but the compiled code can still round
 * differently: on an RTX 3070 Ti the two Q6_K shapes give the same bits
 * (test_vk_ops checks it, as a step's size picks one) and Q4_K's own and
 * Q8CM_SHAPE do not, so Q4_K takes one shape at every size. By a sweep on an
 * RTX 3070 Ti (GPU ms of a prompt step's Q4_K or Q6_K matmuls, Q4_K_M
 * files): Q4_K at 4,2,2,2,4 against Q8CM_SHAPE, Mistral-7B 128 rows 72.5
 * against 78.3, 512 rows 246 against 276, SmolLM2-1.7B the same; Q6_K at
 * 4,1,2,4,2, Mistral-7B 512 rows 50 against 65, SmolLM2-1.7B 11.5 against
 * 19.5, but slower in steps under about 96 workgroups (SmolLM2-1.7B 256
 * rows, 64 workgroups: 9.6 against 9.0). Q4_K's entry is the default of
 * kq_shape_probe, which may take another shape for the device. */
static const uint32_t KQCM_SHAPE[3][6] = {
    { 256, 4, 2, 2, 2, 4 }, { 256, 8, 1, 1, 4, 2 }, { 128, 4, 1, 2, 4, 2 } };
#define KQ_WIDE_WGS 96

/* matvec_q8 pipelines, one per input-row pass width NC = 1, 2, 4, 8, 16
 * (a step of n rows takes the smallest NC >= n), with WR weight rows per
 * subgroup. WR by an RTX 3070 Ti sweep (2026-11-15, SmolLM2-1.7B shapes);
 * DAVROS_VK_MVQ_WR="a,b,c,d,e" overrides, for tuning, with 1, 2, 4 or 8
 * (the shader's butterfly halves WR x NC values per stage, so other
 * values would leave weight rows unwritten); others keep the default. */
#define MVQ_N 5
static const uint32_t MVQ_WR[MVQ_N] = { 2, 1, 1, 4, 4 };
#define MVQ_LOCAL 128
#define MVQ_KC 32    /* KC in matvec_q8.comp: the same for every NC (batch invariance) */

/* Every path that uploads or counts a Q5_K weight asks this, so the count
 * and the upload agree: its inputs are the context's (vk_open read the
 * environment), fixed for its lifetime. */
int vk_q5k_native(const VkCtx *vk) {
    const int env = vk_q5k_env(vk);
    uint32_t sg_lo, sg_hi;
    vk_subgroup_range(vk, &sg_lo, &sg_hi);
    const int can = vk_has_idot(vk) && vk_has_coopmat_s8(vk) && sg_lo > 0 &&
                    MVQ_LOCAL % sg_lo == 0;
    if (env == 1 && !can) {
        static atomic_int warned;
        if (atomic_exchange(&warned, 1) == 0)
            fprintf(stderr, "[vulkan] warning: DAVROS_VK_Q5K=native needs integer dots and int8 "
                    "cooperative matrices, which %s does not run here: Q5_K takes the Q8_0 "
                    "copy\n", vk_device_name(vk));
        return 0;
    }
    if (!can || env == 0) return 0;
    return env == 1 || vk_dev_tune(vk_vendor_id(vk), vk_device_id(vk)).q5k_native;
}

/* The shaders' weight types (PMatmul.wtype; kquant.glsl for 3 and 4).
 * WT_TR, trellis codes, has kernels of its own (trellis_*.comp): it never
 * reaches the matmul shaders' wtype. */
enum { WT_F32 = 0, WT_F16 = 1, WT_Q8_0 = 2, WT_Q4K = 3, WT_Q6K = 4, WT_TR = 5, WT_TERN = 6,
       WT_Q5K = 7, WT_MXFP4 = 8, WT_Q5_0 = 9,
       WT_Q5_1 = 10 };   /* 8-10: experts only (moe_w.glsl) */

/* matmul_kq_cm's CS_ALIAS (spec constant 9) for weight type t, before kq_cs_probe: stage the
 * output in the input rows' quants (1) or its own array (0). On for Q4_K, where it saves the
 * shared memory that keeps two workgroups an SM (T4 and RTX 3070 Ti both faster), and for Q5_K,
 * which shares Q4_K's layout and kernel path; off for Q6_K,
 * master's form, which kq_cs_probe may change for the wide pipeline (Q6_K's wide pipeline with
 * it: Mistral-7B -17% on a T4, SmolLM2-1.7B +48% on an RTX 3070 Ti, 2026-12-05). A constant of
 * its own, not a test of WT in the shader: that form crashed NVIDIA 595's SPIR-V compiler. */
static int kq_cs_alias(uint32_t t) { return t != WT_Q6K; }

/* matmul_kq_cm's shared arrays for weight type t in shape ks {LOCAL, WM,
 * WN, TM, TN, KB}: the quants of BM input rows and of NH copies of BN
 * weight rows a block (2 for Q6_K's two scale groups; 16 bytes per block
 * half, one padding unit per row), their scales, Q4_K's and Q5_K's min
 * term (three 16-byte units and a float per input and per weight row; 16
 * bytes each of its four arrays otherwise), and a 16 x 16 f32 matrix per
 * subgroup unless those fit in the input rows' quants and cs (CS_ALIAS) asks
 * for that (16 bytes then). */
static size_t kq_shared_bytes(const uint32_t *ks, uint32_t t, int cs) {
    size_t bm = (size_t)ks[1] * ks[3] * 16, bn = (size_t)ks[2] * ks[4] * 16, kb = ks[5];
    size_t nh = t == WT_Q6K ? 2 : 1, mk = t != WT_Q6K;
    int alias = cs && bm * (kb * 2 + 1) >= (size_t)ks[1] * ks[2] * 64;
    return 16 * ((kb * 2 + 1) * bm + (kb * nh * 2 + 1) * bn) + 4 * kb * (bm + nh * bn) +
           (mk ? 52 * (bm + bn) : 64) + (alias ? 16 : (size_t)ks[1] * ks[2] * 1024);
}

/* Trellis projections (2026-11-23): steps of up to TR_MV_ROWS rows run
 * trellis_mv.comp on the codes; larger ones dequantize the matrix to F16
 * (trellis_dq.comp) and take the F16 matmuls. DAVROS_VK_TR_MV_ROWS
 * overrides, for tuning. */
static int TR_MV_ROWS = 16;
/* trellis_mv.comp: weight rows per workgroup, and at most this many
 * workgroups, each looping over row blocks so it loads the table into
 * shared memory once. */
#define TR_RPW 16
#define TR_MAX_WG 256
/* trellis_mv: adjacent weight rows a thread runs per load of x
 * (DAVROS_VK_TR_WR overrides, for tuning). */
#define TR_WR 2   /* RTX 3070 Ti: 1.7B TR3 decode 12.2 -> 10.6 ms (1 row), 48 -> 36 ms (16) */
/* xr regions: the inputs of one phase (q, k, v; gate, up) rotate into
 * their own, so their matmuls run without a barrier between them. */
#define TR_REGIONS 3

/* A trellis matrix on the device: one buffer holding the sign bits, B^T
 * (Paley's factor, p > 2), and per row group its codes, scales, row map
 * and table, at the byte offsets below. */
typedef struct {
    int n, d, a, p, n_groups;
    float norm;               /* (float)(1 / sqrt(n)), as tr_rht */
    int rot;                  /* matrices of one input with the same signs share a rotation id */
    const uint32_t *host_signs;   /* the loader's sign bits (the weights outlive the model) */
    size_t signs, bt;
    struct { int k, rows, has_map; size_t codes, scales, map, table; } g[TR_MAX_GROUPS];
    VkBuf *buf;
} VkTr;

typedef struct {
    VkBuf *wq, *wk, *wv, *wo, *w1, *w2, *w3;
    int    tq, tk, tv, to, t1, t2, t3;
    VkBuf *rms_att, *rms_ffn;
    VkBuf *sub_att, *sub_ffn;             /* BitNet sub-norms before wo and w2, or NULL */
    VkBuf *post_att, *post_ffn;           /* Gemma's norms of wo's and w2's outputs, or NULL */
    VkBuf *bq, *bk, *bv;      /* NULL when the model has no bias */
    VkBuf *bo, *sinks;        /* output bias [dim] and sink logits [nq] (GPT-OSS); NULL: none */
    VkBuf *qn, *kn;           /* per-head QK-norm weights [hd] (Qwen3); NULL: none */
    /* The layer's attention shape (layer_hd, layer_nk): head width, KV heads, Q and K/V
     * widths, and its KV's first element of a slot's position. kind 1: the sliding layers'
     * own width and KV heads (Gemma 4), which take the *_s attention pipelines. */
    int    hd, nk, qd, kvd, kv_ofs, kind;
    /* With sliding blocks (VkModel.swa): 1 for a sliding-window layer, whose KV is in kc_swa's
     * blocks at kv_ofs (counted among the part's sliding layers), else 0. Not kind, which is
     * the head shape (GPT-OSS's and Gemma 2/3's sliding layers share the others' width). */
    int    kv_kind;
    /* A layer that reads an earlier layer's KV (Gemma 4's shared-KV layers, config_kv_source):
     * kvd 0 (it holds no KV, so kv_ofs skips it), no K or V projection, and kv_src the
     * source's index in the part, whose kv_ofs its attention reads. -1: its own KV. */
    int    kv_src;
    /* Gemma 4's per-layer embedding tail (gemma4_layer_tail), NULL: none: inp_gate [ple_dim]
     * x [dim] and proj [dim] x [ple_dim] in their shader types, and post_norm [dim]. */
    VkBuf *pg, *pp, *ppn;
    int    tpg, tpp;
    int    hid;               /* the dense FFN's width (Gemma 4's differ by layer: w->ffn_dim) */
    int    moe;               /* its FFN is routed experts (moe_layer_is_moe): DeepSeek's leading
                                 layers in a MoE model are dense (w1, w2, w3) */
    float  out_scale;         /* x *= it after the layer (Gemma 4's layer_output_scale); 0: none */
    /* A MoE layer (w1, w2, w3 NULL): the F32 router [ne][dim] and every
     * expert's gate, up and down stacked, expert e at e x the stride. */
    VkBuf *router, *e1, *e2, *e3;
    VkBuf *rb, *eb1, *eb3, *eb2;  /* router logit bias [ne], experts' [ne][width] (GPT-OSS) */
    VkBuf *psb;                   /* selection-only bias [ne] (DeepSeek-V3's exp_probs_b) */
    int    te13, te2;             /* their shader weight types */
    size_t s13, s2;               /* bytes per expert */
    /* Its shared expert (Qwen2-MoE, Qwen3.5-MoE), NULL: none: gate, up and down in their
     * expert form, the gate's row [dim] (NULL: weight 1) and their shader weight types. */
    VkBuf *sh1, *sh3, *sh2, *shg;
    int    tsh1, tsh3, tsh2;
    /* Gemma 4 26B-A4B's routed branch beside the dense FFN (record_g4_routed), NULL: none:
     * the router's input scale over sqrt(dim) [dim], each expert's output scale [ne], and
     * the norms before the experts, after the dense branch and after the experts [dim]. */
    VkBuf *rsc, *esc, *pre2, *pn1, *pn2;
    VkTr *tr[7];                  /* trellis forms of q, k, v, o, 1, 2, 3 (NULL: not trellis) */
    /* A host layer's cache of hot experts (DvHostFfn.cache_bytes): c_n
     * slots of gate, up and down at the strides above (te13 .. s2 set);
     * slot_of[e] the slot of expert e or -1, ex_of[s] the expert in slot
     * s or -1, hits[e] its picks since the last halving. c_n 0: none. */
    VkBuf *c_e1, *c_e3, *c_e2;
    int    c_n;
    int   *slot_of, *ex_of;
    unsigned char *on_dev;        /* [ne] slot_of[e] >= 0, for run_partial */
    float *hits;
    /* Qwen3.5's layers. A Gated DeltaNet layer (lin): its qkv, z (output
     * gate), alpha, beta and out projections, the conv taps [C][K], ssm_a,
     * dt_bias [nv] and the gated norm [ss]; li its index among the part's
     * linear layers (rs, cs). It holds no KV (kvd 0: kv_ofs skips it). */
    int    lin, li;
    VkBuf *lqkv, *lz, *la, *lb, *lout, *lconv, *lssm_a, *ldtb, *lnorm;
    int    tqkv, tz, ta, tb, tout;
    /* An LFM2 short-conv layer (sc; si its index among the part's, for scs): in_proj [3 dim]
     * x [dim], out_proj [dim] x [dim] in their shader types and the taps [dim][K]. It holds
     * no KV (kvd 0). */
    int    sc, si;
    VkBuf *sc_in, *sc_out, *sc_conv;
    int    tsin, tsout;
    /* Qwen4's indexer on a full layer (qsa; qi its index among the part's indexers, for
     * qsa_raw and qsa_pool): its key and query projections and their norms [qsa_d]. */
    int    qsa, qi;
    VkBuf *xk, *xq, *xkn, *xqn;
    int    txk, txq;
    /* An absorbed MLA layer (DeepSeek-V2/V3, record_mla; VkModel.mla): the query's nope and
     * rope rows (mqn [nq * nope] and mqp [nq * rope] of wq, or of the query LoRA's q_b, with
     * q_a [ql] and its norm mqa_n), the KV compression's latent and rope-key rows (mla_l
     * [lora], mla_p [rope]) and the latent's norm, and the per-head k_b [nq][lora][nope] and
     * v_b [nq][v_dim][lora] stacks, head h at h x the stride. */
    VkBuf *mqn, *mqp, *mqa, *mqa_n, *mla_l, *mla_p, *mla_n, *mkb, *mvb;
    int    tqn, tqp, tqa, tml, tmp, tkb, tvb;
    size_t skb, svb;
} Layer;

/* A part's device copy of a LoRA adapter, and of a control vector (row 5-93). */
typedef struct VkLoraDev {
    unsigned long long id;     /* LoRAWeights.id; 0: empty */
    unsigned long long used;   /* ex_clock at its last step */
    VkBuf *buf;                /* every layer's and target's A then B, f16 */
} VkLoraDev;

typedef struct VkSteerDev {
    const SteerVec *v;
    VkBuf *buf;                /* [n_layers][dim] f32, then [n_layers] {has, inv_norm2} */
} VkSteerDev;

struct VkModel {
    VkCtx *vk;
    const Config *cfg;
    const TransformerWeights *w;
    int n_slots, max_seq, max_rows;
    /* KV in blocks of VK_KV_BS positions (docs/design/gpu-paged-kv.md): n_kv_blocks in all,
     * max_blocks a sequence. paged: the host's tables name them (DvPartSpec.kv_blocks); else
     * the fixed table, slot s's position p in block s x max_blocks + p / VK_KV_BS. */
    int n_kv_blocks, max_blocks, paged;
    size_t tbl_off;                       /* the step's tables in meta (stage_tables) */
    const int *const *step_table;         /* the next begin's host tables (vk_model_set_tables) */
    /* Paged with sliding blocks (row 5-274, DvPartSpec.kv_blocks_swa): the sliding layers keep
     * their KV in n_kv_blocks_swa blocks of their own (kc_swa, vc_swa, kcs_swa, vcs_swa;
     * pos_elems_swa a position's elements), named by the host's sliding tables, which
     * stage_tables puts tbl_swa bytes after tbl_off in meta. The full blocks (kc, vc) then
     * hold the other layers only (pos_elems). */
    int swa, n_kv_blocks_swa, pos_elems_swa;
    size_t tbl_swa;
    VkBuf *kc_swa, *vc_swa, *kcs_swa, *vcs_swa;
    const int *const *step_table_swa;     /* the next begin's (vk_model_set_tables_swa) */
    int dim, hidden, nq, nk, hd, kv_dim, vocab;
    int qd;                               /* nq * hd: dim, or wider (Qwen3's independent head width) */
    /* With per-layer shapes (Gemma 4) nk, hd, qd and kv_dim are the widest layer's, which size
     * the scratch; each Layer has its own. pos_elems: a slot position's KV elements, every
     * layer's heads x width. */
    int pos_elems;
    int l0, n_layers;                     /* model layers [l0, l0 + n_layers) */
    int first, last;                      /* embeds tokens (l0 == 0); runs the head (ends the model) */
    Layer *L;                             /* [n_layers], layer l0 + i at i */
    VkBuf *rms_final, *wcls, *freq;
    VkBuf *freq_swa;   /* the sliding layers' own RoPE table [hd / 2] (Gemma 3), or NULL */
    int rot;                              /* rotated dims per head (rope.comp): hd or rope_dim */
    float yarn_corr[2];                   /* YaRN ramp bounds (rope.comp), as attention.c's */
    int tcls;
    VkBuf *kc, *vc;                       /* [slot][layer][kv_head]: V [pos][hd], K [hd / 4][pos][4] */
    VkBuf *kcs, *vcs;                     /* VK_KV_Q8: their scales, one f16 per 32 elements */
    /* The KV in kv_nb buffers of kv_spb blocks each where one would pass the device's
     * largest buffer (vk_max_buffer; kv_split): block b is block b % kv_spb of buffer
     * b / kv_spb. kc .. vcs above are buffer 0, kv_more[a][i - 1] buffer i of array a (K, V,
     * K scales, V scales; 4 to 7 the sliding blocks' kc_swa .. vcs_swa, in kv_nb_swa
     * buffers of as many blocks), and kv_tab holds every buffer's address, [8][kv_tab_w],
     * for the shaders (common.glsl kv_buf). kv_nb and kv_nb_swa 1 (kv_split_on 0): one
     * buffer an array, no table, today's pipelines; a limit that holds one block but not two
     * splits with kv_shift 0. */
    int kv_nb, kv_nb_swa, kv_spb, kv_shift, kv_tab_w;
    int kv_split_c;                       /* the KV_SPLIT constant the pipelines took */
    VkBuf **kv_more[8];
    VkBuf *kv_tab;
    int kvt;                              /* their elements: VK_KV_F32, VK_KV_F16 or VK_KV_Q8 */
    VkBuf *x, *xb, *q, *k, *v, *att, *hb, *hb2, *logits;   /* scratch [max_rows x ...] */
    VkBuf *logits_host;                   /* host-visible copy target for logits (last part) */
    VkBuf *hidden_host;                   /* host-visible copy of x [rows][dim] (other parts) */
    VkBuf *meta;                          /* host-visible: pos, slot, x rows */
    VkPipe *p_matvec, *p_matmul, *p_matmul_cm, *p_matmul_cm_s, *p_rms, *p_rope, *p_kv, *p_attn, *p_attn_gqa, *p_attn_reduce, *p_silu, *p_add;
    VkPipe *p_matvec_q8[MVQ_N], *p_quant; /* NULL without integer dot products */
    VkPipe *p_rms_q8;                     /* rmsnorm + quant_q8 in one dispatch (norm_x) */
    VkPipe *p_matvec_kq[MVQ_N];           /* Q4_K and Q6_K on 8-bit activations */
    VkPipe *p_matvec_kq5[MVQ_N];          /* and Q5_K (matvec_kq5), where it is kept native */
    /* Q8_0 steps past mv_rows_q8 (matmul_q8 or matmul_q8_cm); NULL: the f16/f32 matmuls. */
    VkPipe *p_matmul_q8;
    /* matmul_kq_cm for Q4_K ([0]), Q6_K ([1]; [2] in steps of at least
     * KQ_WIDE_WGS workgroups, NULL: [1]) and Q5_K ([3]) steps past
     * mv_rows_q8, on matmul_q8_cm's tile; NULL: matmul_cm. */
    VkPipe *p_matmul_kq_cm[4];
    int kq_probe;                         /* Q4_K's prompt shape is the probe's to pick */
    int q5k_n, q5k_own;                   /* Q5_K projections uploaded; kept as they are */
    int kq_probed[2];                     /* Q4_K's, Q5_K's: layer * 7 + projection timed, or -1 */
    uint32_t kq_epi;                      /* matmul_kq_cm's EPI: vk_kq_epi() */
    uint32_t q8mm_bm, q8mm_bn;            /* its tile: weight rows x input rows */
    int      q8mm_split;                  /* matmul_q8 on emulated dots: dispatches split (mm) */
    VkPipe *p_attn_rows;                  /* NULL for head widths other than 64 and 128 */
    VkPipe *p_attn_s, *p_attn_gqa_s;      /* kind 1 layers' attn and attn_gqa (Gemma 4); or NULL */
    VkPipe *p_scale;                      /* scale.comp */
    VkPipe *p_qk_norm;
    VkPipe *p_moe_route, *p_moe_sort, *p_moe_mm, *p_moe_combine;   /* MoE models only */
    VkPipe *p_moe_bias;                   /* the experts' biases (GPT-OSS) */
    VkPipe *p_moe_mv;                     /* moe_mm's work for up to MOE_MV_ENTRIES entries */
    int moe_mv_on;                        /* 0: DAVROS_VK_MOE_MV=0, moe_mm for every step */
    int ne, top_k, ehid;                  /* experts, picks per row, expert hidden width (MoE) */
    int gating, norm_topk;                /* moe_route.comp's gating and norm */
    float wscale;
    int n_grp, n_grp_used;                /* its expert groups (DeepSeek-V3), 0: none */
    VkBuf *rlog, *pick, *wgt, *eid, *exr, *eer, *eofs, *eh, *eh2, *ey;   /* MoE scratch */
    VkBuf *etl;                           /* moe_sort's tile list for moe_mm (moe_tiles ints) */
    int shid;                             /* shared expert width, 0: no GPU layer has one */
    VkBuf *shy, *shl;                     /* its output [rows][dim] and gate logits [rows] */
    /* Gemma 4 26B-A4B (some GPU layer has Layer.rsc): the dense branch's output, and the
     * router's input then the routed branch's output (record_g4_routed), [rows][dim]. */
    int    g4moe;
    VkBuf *g4a, *g4b;
    int etl_n;                            /* the tiles moe_sort_rec's last sort may have written */
    double submit_fmas;                   /* a submit's budget (SUBMIT_FMAS_HOST_MEM), 0: none */
    double sub_work;                      /* multiply-adds recorded into the open submit */
    double step_ctx;                      /* this step: the rows' positions + 1, summed */
    int cut_on;                           /* this step may cut (submit_cut); never cached */
    int cut_failed;                       /* a cut's submit, wait or begin failed this step */
    int n_blocks, n_rest;                 /* this step: attn_rows blocks, rows left to attn (meta) */
    int rows_split;                       /* this step: attn_rows chunks (0: none) */
    VkBuf *rows_part;                     /* their partials [rows][nq][ROWS_MAX_SPLIT][hd + 2] */
    uint32_t mvq_wr[MVQ_N];               /* weight rows per subgroup of each */
    uint32_t mvq_sg;                      /* their (required) subgroup size */
    int mv_rows_q8;                       /* Q8_0 steps of up to this many rows take them */
    VkBuf *xq;                            /* 8-bit activations [rows][n] int8, then [rows][n/32] f32 scales */
    const VkBuf *xq_of;                   /* the buffer xq holds, quantized in this step; NULL: none */
    /* Split-K partials [max_rows][nq][ATTN_MAX_SPLIT][hd + 2]; GQA only. */
    VkBuf *attn_part;
    int attn_split;                       /* chunks per row for the GQA kernel (0 = no split, -1 auto) */
    unsigned wt_mask;                     /* 1 << the shader weight types the part's matmuls use */
    int attn_kind;                        /* VK_ATTN_HEAD or VK_ATTN_GQA */
    int attn_rows_min;                    /* shortest run for attn_rows.comp (0: never) */
    int pending_nw;                       /* logits rows (last part) or hidden rows of the submitted step */
    int pending_fd;                       /* the step's completion went out (fd or host wait) */
    int end_failed;                       /* the last end's step failed (vk_model_step_failed) */
    /* vk_model_set_taps (DvBackendOps.set_taps): the hidden rows a draft
     * reads, tap[j] a layer-input index of the part or DV_TAP_*. tap_host
     * (host-visible) gets them tap by tap, [n_tap][max_rows][its width]
     * (record_tap), tap_rows [max_rows][tap_w] side by side at end;
     * tap_n: the rows of the step submitted (0: none kept). */
    int tap[DFLASH_MAX_TAPS], n_tap, tap_w, tap_n, taps_ok;
    VkBuf *tap_host;
    float *tap_rows;
    uint32_t cm_bm, cm_bn;                /* p_matmul_cm's tile: input rows x weight rows */
    uint32_t rpw;                         /* weight rows per matvec workgroup */
    uint32_t gen;                         /* this model's number: part of its command-cache keys */
    VkPipe *p_tr_rht, *p_tr_mv, *p_tr_dq; /* trellis models only */
    VkBuf *xr;                            /* rotated activations: TR_REGIONS x [rows][tr_wide] */
    int tr_wide;                          /* the widest trellis input (0: no trellis weights) */
    int tr_region[7];                     /* this phase: the xr region of each projection */
    VkBuf *trh;                           /* F16 dequant scratch for prompt steps (NULL: none) */
    int trh_used;                         /* a matmul of this step read trh */
    int tr_rot_next;
    uint32_t tr_rpw;                      /* trellis_mv's weight rows per block */
    const DvHostFfn *host;                /* MoE split: layers whose FFN the host runs, or NULL */
    int gpu_moe;                          /* some layer's experts are held on the GPU */
    int moe_pipes;                        /* moe_* pipelines and scratch exist (held or streamed) */
    /* The MoE split's streamed steps (DvHostFfn.stream_rows): a host
     * layer's router and experts, put in their device form by the host's
     * threads into one of two host staging buffers while the GPU runs the
     * segment before, then copied into st_dev and run there. */
    VkBuf *st_host[2], *st_dev[2];        /* st_dev[0] NULL: the part does not stream */
    struct StLay *st_lay;                 /* [n_layers]: where a host layer's set sits in them */
    int st_ok;                            /* the part may stream (stream_wanted) */
    int st_xfer;                          /* 2 buffers, a transfer queue: copies beside compute */
    int st_on;                            /* the step being recorded streams */
    /* The segment being recorded opens with the FFN of the set in
     * st_dev[st_lead] (-1: it does not), copied in first from
     * st_host[st_copy] on the compute queue (-1: it is there already). */
    int st_lead, st_copy;
    /* The MoE split's two-group steps (forward_groups): a step of 2 to
     * ov_rows rows may run as two groups of rows, one group's segment on
     * the GPU while the host runs the other's FFN (0: never). While a
     * group's segment is recorded, seg_row0 is its first row in meta and
     * hidden_host (0 else). */
    int ov_rows, seg_row0;
    /* The hot-expert cache (layers' c_n > 0): the picks of the rows whose
     * host FFN ran last, as slots (-1: not on the device) and weights (0
     * for those), [max_rows][top_k], host-visible; c_rowcnt[r] row r's
     * cached picks; xa the rows' hidden states after attention, which the
     * cached experts read (their FFN norm). The refill of one slot a step,
     * recorded at its start from c_stage (c_ref_*: -1 none). */
    VkBuf *c_pick, *c_wgt, *xa, *c_stage;
    int   *c_hpick;                       /* [max_rows][top_k] run_partial's picks */
    float *c_hwgt;
    int    c_want;                        /* a cache exists: plan refills each step */
    int    c_open;                        /* part layer whose cached half opens the segment; -1 */
    int    c_ref_n;                       /* refills staged for the step being recorded */
    int    c_ref_l[CACHE_REFILL_MAX], c_ref_s[CACHE_REFILL_MAX];
    int    c_cursor;                      /* the layer the next refill pass starts at */
    unsigned long long c_steps, c_hit_n, c_pick_n, c_fills;
    size_t device_bytes;
    /* Absorbed MLA (DeepSeek-V2/V3, mla 1; record_mla): the latent and rope widths, nope and
     * v head widths, the query LoRA's width (0: none) and the attention scale; a layer's KV is
     * one row of lora + rope elements a position (hd = that, nk 1), the latent serving as both
     * K and V. Its RoPE table (mla_freq [rope / 2]) and YaRN bounds are its own; the scratch
     * rows mq ([nq][nope + rope]: q_nope then q_pe), mqn_s ([nq][nope]: q_nope compact, the
     * k_b stack's input), mqa ([nq][lora + rope]: q_abs then q_pe), mla_in (the latent and
     * rope key, [lora + rope]), mlat ([nq][lora]: each head's latent sum) and mqr (the query
     * LoRA's [ql]); the static head-to-"expert" table mpick
     * ([rows][nq]: h) that moe_sort turns into the per-head stacks' entries. */
    int mla, mla_lora, mla_rope, mla_nope, mla_v, mla_ql;
    float mla_scale, mla_corr[2];
    VkBuf *mla_freq, *mq, *mqn_s, *mqa_s, *mla_in, *mlat, *mqr, *mpick;
    VkPipe *p_attn_mla, *p_mla_row;
    /* Qwen3.5 (q35 1; 2 Qwen3-Next's block head repeat): the part's linear
     * layers (n_lin); their shape; each slot's recurrent
     * state rs [slot][n_lin][nv][ss][ss] and conv history cs
     * [slot][n_lin][ck - 1][conv]; the linear layers' scratch rows (sqkv:
     * the qkv projection, sconv: the conv's output, sz: z, sbeta, salpha,
     * score: the recurrence's output) and the full layers' [Q | gate] rows
     * (qg). */
    int q35, n_lin, nkh, nv, ss, ck, conv, vd;
    VkBuf *rs, *cs, *sqkv, *sconv, *sz, *sbeta, *salpha, *score, *qg;
    VkPipe *p_q35_conv, *p_q35_delta, *p_q35_gate;
    /* LFM2's short convolutions (record_sconv; MoEConfig.sconv_layers): the part's n_sc conv
     * layers of sc_k taps, each slot's history scs [slot][n_sc][sc_k - 1][dim] (b * x, as
     * NemotronHState.sconv), and the step's in_proj rows sbcx [rows][3 dim] and conv output
     * sco [rows][dim]. q35_conv.comp runs the conv in its gated mode. */
    int n_sc, sc_k;
    VkBuf *scs, *sbcx, *sco;
    /* Draft rows' undo (vk_model_seq_arm, vk_model_seq_settle). rb_n[s] > 0: slot s's rows
     * at positions [rb_p0[s], rb_p0[s] + rb_n[s]) in the next step are drafts; that step
     * copies the slot's rs and cs into rb_snap ([slot][rs | cs], q35_state_bytes a slot)
     * before its first layer, and each linear layer's qkv, beta and alpha rows of the slot
     * into rb_rec ([slot][li][row][conv + 2 nv], up to VK_Q35_RB_ROWS rows from the slot's
     * first row of the step: rb_pos[s] its position, rb_rows[s] its rows). rb_snapped[s]: that
     * step took slot s's snapshot, the one thing a settle that replays may start from.
     * Qwen4's n-gram embedding keeps two rings by position, which drafts overwrite: rb_ple
     * holds each armed slot's conv ring ([slot][kr][hc * dim], the ple_hist slot's copy) and
     * the conv inputs of its rows ([slot][row][hc * dim], VK_Q35_RB_ROWS rows), rb_tok the
     * token ring before the step and the step's tokens of the slot ([slot][Q4_TOKS +
     * VK_Q35_RB_ROWS], host side). A MoE split part (host set)
     * has no undo: its steps never record (forward_split), so seq_arm refuses. */
    VkBuf *rb_snap, *rb_rec, *rb_ple;
    int *rb_p0, *rb_n, *rb_pos, *rb_rows, *rb_step, *rb_snapped, *rb_tok;
    int rb_on;                            /* the step being recorded has armed slots */
    /* Qwen4 (q4 set; transformer/qwen4.h, the CUDA module's record_q4_* order): the step's
     * hc residual streams res [R][hc * dim] and the mixers' scratch (xn [R][hc * dim], lo
     * [R][lr + hc], lrb [R][lr], gate [R][hc * dim], inj [R][hc]); each layer's attention and
     * FFN mixer and the head's (mix_down, mix_up, mix_norm: 2 a layer, then the head; their
     * shader types tmix_down, tmix_up). The n-gram embedding's layer ple (-1: none), its key
     * and value projections, norms and conv taps, each slot's conv ring ple_hist [slot][(k - 1)
     * ngram + 1][hc * dim] (by position), the step's decoded table rows (pemb [R][ple_w],
     * uploaded with the step), key, val, gv and cn; each slot's last Q4_TOKS tokens by
     * position (q4_tok, host side), from which the step hashes each row's n-grams. The step's
     * row order (ord) is the step's own, so the conv walks rows 0 .. n - 1. */
    const Qwen4Weights *q4;
    int q4_hc, lr, wide, ple, ple_w;
    VkBuf **mix_down, **mix_up, **mix_norm;
    int *tmix_down, *tmix_up;
    VkBuf *res, *xn, *lo, *lrb, *gate, *inj;
    VkBuf *ple_key, *ple_val, *ple_nk, *ple_nq, *ple_nc, *ple_conv, *ple_hist;
    int tple_key, tple_val;
    VkBuf *pemb, *pkey, *pval, *pgv, *pcn;
    int *q4_tok;
    VkPipe *p_hc_norm, *p_hc_elem, *p_ple_gate, *p_ple_conv;
    /* Gemma 4's per-layer embeddings (gemma4_ple_rows), g4_pw = n_layers x ple_dim wide, 0:
     * none. The model-wide projection g4_mp [g4_pw][dim] (shader type tg4_mp) and the slices'
     * norm g4_pn [ple_dim], pre-scaled by 1 / sqrt(2); each row's per_layer_token_embd row,
     * scaled by sqrt(ple_dim) / sqrt(2) on the host (g4_tok [R][g4_pw], uploaded with the
     * step); the step's rows g4_ple [R][g4_pw] and each layer's gate g4_gate [R][ple_dim]. */
    int g4_pw, tg4_mp;
    VkBuf *g4_mp, *g4_pn, *g4_tok, *g4_ple, *g4_gate;
    /* Qwen4's sparse-attention indexer (the CUDA module's record_qsa): qsa_layers full
     * layers with one, keys of qsa_d by qsa_h query heads, blocks of qsa_ratio cells, picks of
     * qsa_top blocks (qsa_stride cells a row at most, the tail included), rotated over
     * qsa_rot dims. Each slot's raw keys qsa_raw [layer][slot][max_seq][d] and pooled block
     * keys qsa_pool [layer][slot][max_seq / ratio + 1][d]; the step's raw keys qsa_kr, queries
     * qsa_q, block scores qsa_score and picks qsa_sel / qsa_nsel. */
    int qsa_layers, qsa_d, qsa_h, qsa_ratio, qsa_top, qsa_stride, qsa_rot;
    VkBuf *qsa_raw, *qsa_pool, *qsa_kr, *qsa_q, *qsa_score, *qsa_sel, *qsa_nsel;
    VkPipe *p_qsa_store, *p_qsa_pick, *p_attn_sel;
    /* LoRA adapters and steering (row 5-93), set for the next step by
     * vk_model_set_extras. lora_dev[] holds device copies of the adapters
     * recent steps ran (n_slots entries at most, by LoRAWeights.id: an id
     * names one file's bits): each its layers' A and B as f16 in one
     * buffer. ex_tab (host visible) holds every entry's A and B addresses,
     * rank and scale, [layer][target][2][n_slots] uvec4 (rank 0: no such
     * target); ex_row each step row's entry (-1: none); ex_t the shrink's
     * output [max_rows][3][VK_LORA_KMAX]. steer_dev[] the vectors
     * steps met, by address (each [model layers][dim] f32, then [model
     * layers] {has, 1 / dot(d, d)}); ex_steer each step row's {vector,
     * scale, mode} and {l0, l1, meta}, two uvec4 (address 0: none). */
    VkLoraDev *lora_dev;
    unsigned long long ex_clock;
    VkBuf *ex_tab, *ex_row, *ex_steer, *ex_t;
    VkSteerDev *steer_dev;
    int n_steer_dev;
    int lora_on, steer_on;                /* the next step's (vk_model_set_extras) */
    VkPipe *p_lora_a, *p_lora_b, *p_steer;
};

/* The host's model-format helpers (vk_model_set_host): the module links
 * nothing of davros. */
static const DvHost *g_host;

void vk_model_set_host(const DvHost *host) { g_host = host; }

const DvHost *vk_model_host(void) { return g_host; }

/* The attention head width: the model's own (MoEConfig.attn_head_dim,
 * Qwen3 with key_length != dim/n_heads), else dim/n_heads. */
static int head_width(const Config *cfg, const MoEConfig *mc) {
    /* Absorbed MLA: the cache's one row of latent and rope key a position (record_mla). */
    if (mc && mc->has_mla) return mc->kv_lora_rank + mc->qk_rope_head_dim;
    return mc && (mc->has_qk_norm || mc->has_linear_attn) && mc->attn_head_dim > 0
               ? mc->attn_head_dim : cfg->dim / cfg->n_heads;
}

/* Layer l's head width and KV head count, as the CPU's wide-head cache keeps them
 * (config_layer_head_dim, config_layer_kv_heads): Gemma 4's sliding layers have their own
 * width (MoEConfig.attn_head_dim_swa) and its global layers their own KV head count
 * (Config.kv_heads_global); every other model's layers share head_width and n_kv_heads. */
static int layer_hd(const Config *cfg, const MoEConfig *mc, int l) {
    return config_layer_head_dim(cfg, head_width(cfg, mc), mc ? mc->attn_head_dim_swa : 0, l);
}

/* Absorbed MLA keeps one KV row a position: one KV head (head_width). */
static int layer_nk(const Config *cfg, const MoEConfig *mc, int l) {
    return mc && mc->has_mla ? 1 : config_layer_kv_heads(cfg, l);
}

/* Whether layer l is a Qwen3.5 Gated DeltaNet layer: no attention, no KV
 * (its state is per slot: q35_state_bytes). */
static int q35_lin(const MoEConfig *mc, int l) {
    return mc && mc->has_linear_attn && !q35_layer_is_full_attn(mc, l);
}

/* Whether layer l keeps no attention KV for its mixer's sake: a Gated DeltaNet layer or an
 * LFM2 short convolution (both keep a per-slot state instead). */
static int no_kv_mixer(const MoEConfig *mc, int l) {
    return q35_lin(mc, l) || moe_layer_is_sconv(mc, l);
}

/* Layer l's KV elements per position: its heads x width (none for a Gated
 * DeltaNet layer or a layer that reads an earlier layer's KV). */
static size_t layer_kv_elems(const Config *cfg, const MoEConfig *mc, int l) {
    if (no_kv_mixer(mc, l) || config_kv_source(cfg, l) != l) return 0;
    return (size_t)layer_nk(cfg, mc, l) * (size_t)layer_hd(cfg, mc, l);
}

/* Layers [l0, l1)'s widest head, most KV heads, widest K/V row and the KV elements of one
 * position over all of them: what a part's scratch and cache take (vk_model_create_split,
 * vk_model_fixed_bytes, vk_model_kv_bytes_per_pos). *q8_hd is a layer's width that is not a
 * multiple of 32 (8-bit KV needs whole blocks, kv_kind), else the widest. mixed: the
 * layers have more than one (width, KV heads), so attn_rows (one shape) is not made.
 * pos_elems_swa: the sliding-window layers' share of pos_elems. */
typedef struct { int hd, nk, kvd, q8_hd, mixed; size_t pos_elems, pos_elems_swa; } PartShape;

static PartShape part_shape(const Config *cfg, const MoEConfig *mc, int l0, int l1) {
    PartShape s = { 0, 0, 0, 0, 0, 0, 0 };
    int odd = 0;
    for (int l = l0; l < l1; l++) {
        const int hd = layer_hd(cfg, mc, l), nk = layer_nk(cfg, mc, l);
        s.mixed |= hd != layer_hd(cfg, mc, l0) || nk != layer_nk(cfg, mc, l0);
        if (hd > s.hd) s.hd = hd;
        if (nk > s.nk) s.nk = nk;
        if (hd * nk > s.kvd) s.kvd = hd * nk;
        if (hd % 32) odd = hd;
        s.pos_elems += layer_kv_elems(cfg, mc, l);
        if (config_layer_is_swa(cfg, l)) s.pos_elems_swa += layer_kv_elems(cfg, mc, l);
    }
    s.q8_hd = odd ? odd : s.hd;
    /* attn_mla.comp reads F32 and F16 rows only: an MLA part's 8-bit KV request takes F16
     * (kv_kind's fallback for a width not a multiple of 32). */
    if (mc && mc->has_mla) s.q8_hd = 1;
    return s;
}

/* The fewest KV heads of any layer: the largest query group (attn_gqa's G bound). */
static int min_kv_heads(const Config *cfg) {
    return cfg->kv_heads_global > 0 && cfg->kv_heads_global < cfg->n_kv_heads
               ? cfg->kv_heads_global : cfg->n_kv_heads;
}

/* The head width the sliding layers' own RoPE table (rope_freq_swa) covers. */
static int swa_width(const Config *cfg, const MoEConfig *mc) {
    return mc && mc->attn_head_dim_swa > 0 ? mc->attn_head_dim_swa : head_width(cfg, mc);
}

/* Qwen3.5's per-slot device state for the linear layers of [l0, l1): the
 * recurrent state and the conv history, F32 (0 for any other model). */
static size_t q35_state_bytes(const MoEConfig *mc, int l0, int l1) {
    if (!(mc && mc->has_linear_attn)) return 0;
    size_t lin = 0;
    for (int l = l0; l < l1; l++) lin += (size_t)q35_lin(mc, l);
    const size_t ss = (size_t)mc->ssm_state_size;
    const size_t conv = 2 * (size_t)mc->ssm_group_count * ss + (size_t)mc->ssm_inner_size;
    return lin * ((size_t)mc->ssm_time_step_rank * ss * ss +
                  (size_t)(mc->ssm_conv_kernel - 1) * conv) * 4;
}

/* The dims of a head RoPE rotates: Phi-3's rope_dim or Qwen3.5's attn_rope_dim, else the
 * whole head (hd). */
static int rope_rot(const Config *cfg, const MoEConfig *mc, int hd) {
    if (mc && mc->has_linear_attn && mc->attn_rope_dim > 0 && mc->attn_rope_dim < hd)
        return mc->attn_rope_dim;
    return cfg->rope_dim > 0 && cfg->rope_dim < hd ? cfg->rope_dim : hd;
}

/* A layer's per-head QK-norm weights, or NULL: dense Qwen3 keeps them in
 * q35_attn_*_norm, a Qwen3 with its own head width in qwen3moe_attn_*_norm
 * (gguf_loader.c). */
static const float *qk_norm(const TransformerWeights *w, const MoEConfig *mc, int l, int k) {
    float **wide = k ? w->qwen3moe_attn_k_norm : w->qwen3moe_attn_q_norm;
    float **std = k ? w->q35_attn_k_norm : w->q35_attn_q_norm;
    if (mc && mc->has_qk_norm && wide) return wide[l];
    return std ? std[l] : NULL;
}

/* A GGUF expert type as the shaders' weight type, or -1 for one they do
 * not read. */
static int expert_type(int gguf) {
    switch (gguf) {
    case GGUF_TYPE_F32: return 0;
    case GGUF_TYPE_F16: return 1;
    case GGUF_TYPE_Q8_0: return 2;
    case GGUF_TYPE_Q4_K: return 3;
    case GGUF_TYPE_Q6_K: return 4;
    case GGUF_TYPE_Q5_K: return WT_Q5K;
    case GGUF_TYPE_MXFP4: return WT_MXFP4;
    case GGUF_TYPE_Q5_0: return WT_Q5_0;
    case GGUF_TYPE_Q5_1: return WT_Q5_1;
    default: return -1;
    }
}

/* Whether expert type t (expert_type) is a 256-element K-quant block. */
static int expert_kq(int t) { return t == WT_Q4K || t == WT_Q5K || t == WT_Q6K; }

/* Bytes of one row of n weights of an MLA stack type mla_stack_type takes, as the loader's
 * tn_dense_row_bytes steps through the stack (mla_head_stack); 0 for any other type. */
static size_t mla_row_bytes(int weight_type, int n) {
    switch (weight_type) {
    case WEIGHT_TYPE_F32: return (size_t)n * 4;
    case WEIGHT_TYPE_F16: return (size_t)n * 2;
    case WEIGHT_TYPE_Q8_0: return (size_t)n / 32 * 34;
    case WEIGHT_TYPE_Q4K: return (size_t)n / 256 * 144;
    case WEIGHT_TYPE_Q6K: return (size_t)n / 256 * 210;
    case WEIGHT_TYPE_Q5_0: return (size_t)n / 32 * 22;
    case WEIGHT_TYPE_Q5_1: return (size_t)n / 32 * 24;
    default: return 0;
    }
}

/* An MLA k_b or v_b stack's loader type (WEIGHT_TYPE_*, mla_head_stack) as the expert type
 * moe_mm reads it in, or -1: each head's matrix is one "expert" (record_mla). */
static int mla_stack_type(int weight_type) {
    switch (weight_type) {
    case WEIGHT_TYPE_F32: return expert_type(GGUF_TYPE_F32);
    case WEIGHT_TYPE_F16: return expert_type(GGUF_TYPE_F16);
    case WEIGHT_TYPE_Q8_0: return expert_type(GGUF_TYPE_Q8_0);
    case WEIGHT_TYPE_Q4K: return expert_type(GGUF_TYPE_Q4_K);
    case WEIGHT_TYPE_Q6K: return expert_type(GGUF_TYPE_Q6_K);
    case WEIGHT_TYPE_Q5_0: return expert_type(GGUF_TYPE_Q5_0);
    case WEIGHT_TYPE_Q5_1: return expert_type(GGUF_TYPE_Q5_1);
    default: return -1;
    }
}

/* A shared expert matrix's GGUF type (shared_w*_type_per_layer) as the loader type
 * upload_w takes, the dense projections' path, or -1 for one it does not take. */
static int shared_type(int gguf) {
    switch (gguf) {
    case GGUF_TYPE_F32: return WEIGHT_TYPE_F32;
    case GGUF_TYPE_F16: return WEIGHT_TYPE_F16;
    case GGUF_TYPE_BF16: return WEIGHT_TYPE_BF16;
    case GGUF_TYPE_Q8_0: return WEIGHT_TYPE_Q8_0;
    case GGUF_TYPE_Q4_K: return WEIGHT_TYPE_Q4K;
    case GGUF_TYPE_Q5_K: return WEIGHT_TYPE_Q5K;
    case GGUF_TYPE_Q6_K: return WEIGHT_TYPE_Q6K;
    case GGUF_TYPE_Q4_0: return WEIGHT_TYPE_Q4_0;
    case GGUF_TYPE_Q4_1: return WEIGHT_TYPE_Q4_1;
    case GGUF_TYPE_Q5_0: return WEIGHT_TYPE_Q5_0;
    case GGUF_TYPE_Q5_1: return WEIGHT_TYPE_Q5_1;
    case GGUF_TYPE_Q2_K: return WEIGHT_TYPE_Q2K;
    case GGUF_TYPE_Q3_K: return WEIGHT_TYPE_Q3K;
    case GGUF_TYPE_IQ4_XS: return WEIGHT_TYPE_IQ4XS;
    case GGUF_TYPE_IQ4_NL: return WEIGHT_TYPE_IQ4NL;
    default: return -1;
    }
}

/* Whether layer l has a shared expert (n_shared_experts, its gate, up and down). */
static int has_shared(const TransformerWeights *w, const MoEConfig *mc, int l) {
    return mc->n_shared_experts > 0 && w->moe_shared_w1 && w->moe_shared_w1[l];
}

/* Whether the model is Gemma 4 26B-A4B's layout: routed experts beside a dense GeGLU FFN
 * in every layer (gemma4_moe_ffn). */
static int g4_moe(const TransformerWeights *w) { return w->g4 && w->g4->router_scale; }

/* Why layer l's shared expert cannot run on the GPU, or NULL: types upload_w takes
 * (K-quants on 256-wide inputs, the rest on 32-wide), a width within the FFN buffers
 * (hb, hb2: hidden_dim wide). */
static const char *shared_supported(const Config *cfg, const TransformerWeights *w,
                                    const MoEConfig *mc, int l) {
    const int sh = mc->shared_expert_hidden_dim;
    if (!w->moe_shared_w3 || !w->moe_shared_w2 || !w->moe_shared_w3[l] || !w->moe_shared_w2[l] ||
        !w->shared_w1_type_per_layer || !w->shared_w2_type_per_layer ||
        !w->shared_w3_type_per_layer)
        return "a shared expert without its up and down matrices or their types";
    if (sh <= 0 || sh % 32 || sh > cfg->hidden_dim)
        return "a shared expert wider than the FFN buffers or not a multiple of 32";
    const int t[3] = { w->shared_w1_type_per_layer[l], w->shared_w3_type_per_layer[l],
                       w->shared_w2_type_per_layer[l] };
    for (int i = 0; i < 3; i++) {
        const int lt = shared_type(t[i]);
        if (lt < 0) return "a shared expert type the GPU does not read";
        const int kq = lt == WEIGHT_TYPE_Q4K || lt == WEIGHT_TYPE_Q5K || lt == WEIGHT_TYPE_Q6K ||
                       lt == WEIGHT_TYPE_Q2K || lt == WEIGHT_TYPE_Q3K || lt == WEIGHT_TYPE_IQ4XS;
        if (kq && (i == 2 ? sh : cfg->dim) % 256)
            return "K-quant shared experts need widths that are multiples of 256";
    }
    return NULL;
}

/* Whether layer l's FFN is the host's (the MoE split, DvHostFfn). */
static int host_layer(const unsigned char *host, int l) { return host && host[l]; }

/* The MoE split's streamed prompt steps (defined with forward_split). */
static int  stream_wanted(const VkModel *m, const char *gpu_moe_why);
static int  stream_setup(VkModel *m);
static int  stream_at(const VkModel *m);
static void record_stream_ffn(VkModel *m, const Layer *y, int i, int n);
/* Its two-group steps (defined with forward_groups). */
static int  overlap_setup(VkModel *m);
/* Its cache of hot experts (defined with forward_split). */
static int  cache_setup(VkModel *m, const char **why);
static void record_cached_half(VkModel *m, int i, int r0, int rn);

/* Why a MoE model cannot run on the GPU, or NULL: routed experts in every
 * layer from the leading dense ones on (DeepSeek's first_k_dense_replace
 * layers run the dense FFN, Layer.moe), and for the layers whose experts
 * stay on the GPU (host: the layers the host runs the FFN of, NULL: none)
 * at most MOE_MAXK picks of MOE_MAXE experts, expert types the shaders
 * read. */
static const char *moe_supported(const Config *cfg, const TransformerWeights *w,
                                 const MoEConfig *mc, const unsigned char *host) {
    int gpu_moe = 0;
    for (int l = 0; l < cfg->n_layers; l++) gpu_moe += !host_layer(host, l);
    if (!gpu_moe) return NULL;
    if (mc->num_experts_per_tok > MOE_MAXK || mc->num_experts > MOE_MAXE || mc->num_experts_per_tok < 1)
        return "more experts per token than the GPU router takes";
    /* Routing moe_route.comp does not do (Llama 4), whatever else refuses those models
     * today. */
    if (mc->expert_gating_func != 0 && mc->expert_gating_func != MOE_GATING_SOFTMAX &&
        mc->expert_gating_func != MOE_GATING_SIGMOID &&
        mc->expert_gating_func != MOE_GATING_SOFTMAX_WEIGHT)
        return "only softmax, sigmoid and softmax-of-the-picks expert gating run on the GPU";
    if (mc->moe_layer_step > 0 || mc->weight_before_ffn)
        return "interleaved MoE layers and routing weights before the FFN are not on the GPU "
               "path yet";
    /* DeepSeek-V3's group-limited routing (moe_route.comp's groups) up to MOE_MAXG groups. */
    if (mc->n_expert_groups > MOE_MAXG) return "more expert groups than the GPU router takes";
    /* A router logit bias and the experts' biases (GPT-OSS) and a selection-only bias
     * (DeepSeek-V3's moe_probs_b) run. The MoE split's host experts and cache take none. */
    for (int l = 0; l < cfg->n_layers; l++) {
        if (host && w->moe_probs_b && w->moe_probs_b[l])
            return "an expert selection bias does not run beside the MoE split yet";
        if (host && ((w->moe_gate_b && w->moe_gate_b[l]) || (w->moe_b1 && w->moe_b1[l]) ||
                     (w->moe_b2 && w->moe_b2[l]) || (w->moe_b3 && w->moe_b3[l])))
            return "router and expert biases do not run beside the MoE split yet";
    }
    if (!w->has_expert_quant || !w->moe_gate_w || !w->expert_w13_quant_per_layer || !w->expert_w2_quant_per_layer)
        return "experts not in the GGUF stacked layout";
    if (mc->expert_hidden_dim % 32) return "expert width not a multiple of 32";
    for (int l = 0; l < cfg->n_layers; l++) {
        if (host_layer(host, l)) continue;
        int a = w->expert_w13_quant_per_layer[l], b = w->expert_w2_quant_per_layer[l];
        if (expert_type(a) < 0 || expert_type(b) < 0)
            return "only F32, F16, Q8_0, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K and MXFP4 expert weights "
                   "run on the GPU so far";
        if ((expert_kq(expert_type(a)) && cfg->dim % 256) ||
            (expert_kq(expert_type(b)) && mc->expert_hidden_dim % 256))
            return "K-quant experts need widths that are multiples of 256";
        if (has_shared(w, mc, l)) {
            const char *why = shared_supported(cfg, w, mc, l);
            if (why) return why;
        }
    }
    return NULL;
}

/* Qwen4's hyper-connections and n-gram embedding as this module runs them (record_q4_*,
 * the CUDA module's q4_unsupported), or why not. A Qwen4 part holds every layer
 * (vk_model_create_split): a later part would get rows of dim, not the hc streams, and the
 * n-gram layer needs the tokens. */
static int map_type(int t, int q5k);

/* A weight type upload_w takes for a mixer or an n-gram projection (no trellis, nothing it
 * reads as F32 but F32 itself). */
static int q4_type_ok(int t) {
    const int wt = map_type(t, 0);
    return wt != WT_TR && wt != WT_TERN && (wt != WT_F32 || t == WEIGHT_TYPE_F32);
}

static const char *q4_supported(const Config *cfg, const TransformerWeights *w,
                                const MoEConfig *mc) {
    const Qwen4Weights *q = w->q4;
    if (!mc || !mc->has_linear_attn || !mc->is_moe || !q->attn || !q->ffn)
        return "Qwen4 without its Gated DeltaNet and routed experts is not a model this path knows";
    if (q->mtp_eh) return "Qwen4's MTP block runs on the CPU only";
    for (int j = 0; j <= 2 * cfg->n_layers; j++) {
        const Qwen4Mixer *x = j == 2 * cfg->n_layers ? &q->head
                              : j % 2 ? &q->ffn[j / 2] : &q->attn[j / 2];
        if (!q4_type_ok(x->down_type) || !q4_type_ok(x->up_type))
            return "a hyper-connection mixer type the Vulkan module does not read";
    }
    if ((q->hc * cfg->dim) % 256 || q->low_rank % 32)
        return "hyper-connection widths the Vulkan shaders do not take";
    if (q->ple_layer >= 0 && ((q->n_heads * q->row_dim) % 32 || q->conv_k > 8 ||
                              !q4_type_ok(q->key_type) || !q4_type_ok(q->value_type)))
        return "an n-gram embedding the Vulkan module does not read";
    for (int l = 0; q->qsa && mc->qsa_ratio > 0 && l < cfg->n_layers; l++) {
        const Qwen4Indexer *ix = &q->qsa[l];
        if (q35_lin(mc, l)) continue;
        if (!ix->k_proj) return "a full layer without its sparse attention indexer";
        /* qsa_store.comp's key in 512 floats of shared memory; attn_sel.comp's picked
         * cells' scores in QSA_SEL_MAX. */
        if (mc->qsa_dim > 512 || mc->qsa_dim % 32 || mc->qsa_top_k % mc->qsa_ratio ||
            mc->qsa_top_k + mc->qsa_ratio - 1 > QSA_SEL_MAX || !q4_type_ok(ix->k_type) ||
            !q4_type_ok(ix->q_type))
            return "a sparse attention indexer the Vulkan module does not take";
    }
    return NULL;
}

/* Qwen3.5/3.6's shapes and weights as q35_conv.comp and q35_delta.comp take
 * them, or why not. */
static const char *q35_supported(const Config *cfg, const TransformerWeights *w,
                                 const MoEConfig *mc, const unsigned char *host) {
    (void)host;
    /* q35_delta.comp: a thread per state column, the state in registers. */
    if (mc->ssm_state_size != 128 || mc->ssm_conv_kernel < 2 || mc->ssm_conv_kernel > 8)
        return "a Gated DeltaNet state other than 128 wide, or a conv kernel outside 2-8, is "
               "not on the GPU path yet";
    if (mc->ssm_time_step_rank % mc->ssm_group_count || mc->ssm_inner_size !=
        mc->ssm_time_step_rank * mc->ssm_state_size)
        return "a Gated DeltaNet head layout the GPU kernels do not take";
    if (cfg->dim % 256 || mc->ssm_inner_size % 256)
        return "Gated DeltaNet widths that are not multiples of 256";
    for (int l = 0; l < cfg->n_layers; l++) {
        if (q35_layer_is_full_attn(mc, l)) continue;
        for (int k = 0; k < 5; k++) {
            const int t = w->q35_ssm_type[k][l];
            if (t != WEIGHT_TYPE_F32 && t != WEIGHT_TYPE_F16 && t != WEIGHT_TYPE_BF16 &&
                t != WEIGHT_TYPE_Q8_0 && t != WEIGHT_TYPE_Q8_0_R16 && t != WEIGHT_TYPE_Q4K &&
                t != WEIGHT_TYPE_Q4K_X8 && t != WEIGHT_TYPE_Q6K && vk_q8_0_source_type(t) < 0)
                return "only F32, F16, BF16, Q8_0, Q4_0/1, Q5_0/1 and Q2_K-Q6_K Gated DeltaNet "
                       "weights run on the GPU so far";
        }
    }
    return NULL;
}

const char *vk_model_supported(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc) {
    return vk_model_supported_split(cfg, w, mc, NULL);
}

/* Whether a weight type runs as a dense projection on the GPU (upload_w's forms). */
static int proj_type_ok(int t) {
    return t == WEIGHT_TYPE_F32 || t == WEIGHT_TYPE_F16 || t == WEIGHT_TYPE_BF16 ||
           t == WEIGHT_TYPE_Q8_0 || t == WEIGHT_TYPE_Q8_0_R16 || t == WEIGHT_TYPE_Q4K ||
           t == WEIGHT_TYPE_Q4K_X8 || t == WEIGHT_TYPE_Q6K || vk_q8_0_source_type(t) >= 0;
}

/* Dense LFM2's short-conv layers as record_sconv takes them, or why not: the hybrid stack's
 * layers in the loader's standard views (lfm2_layer_views), every layer marked a short
 * conv in sconv_layers one, taps q35_conv.comp holds in registers (2 to 8). */
static const char *sconv_supported(const Config *cfg, const TransformerWeights *w,
                                   const MoEConfig *mc) {
    const NemotronHWeights *nw = w->nemo;
    if (!nw || nw->ink || nw->n_layers != cfg->n_layers || cfg->n_layers > 64)
        return "an LFM2 model without its layer views is not one the GPU path knows";
    if (nw->conv_len < 2 || nw->conv_len > 8)
        return "an LFM2 short convolution of other than 2 to 8 taps is not on the GPU path";
    if (nw->head_dim != cfg->dim / cfg->n_heads || nw->n_kv_heads != cfg->n_kv_heads)
        return "an LFM2 attention shape the GPU path does not know";
    for (int l = 0; l < cfg->n_layers; l++) {
        const NemoLayer *L = &nw->layers[l];
        if ((L->kind == NEMO_SHORTCONV) != moe_layer_is_sconv(mc, l) ||
            (L->kind != NEMO_SHORTCONV && L->kind != NEMO_ATTN) || !L->ffn.gate ||
            L->ffn.router)
            return "an LFM2 layer the GPU path does not know";
        if (L->kind == NEMO_SHORTCONV &&
            (!proj_type_ok(L->conv.in_type) || !proj_type_ok(L->conv.out_type)))
            return "an LFM2 short-conv projection type the GPU does not read";
    }
    return NULL;
}

/* MLA's attention scale, mla_attention.c's mla_kq_scale (llama.cpp deepseek2.cpp's kq_scale):
 * mscale^2 / sqrt(nope + rope), with mscale = 1 + rope_yarn_log_mul ln(1 / freq_scale) under
 * YaRN, else 1. This must stay identical to the CPU's. */
static float mla_kq_scale(const Config *cfg, const MoEConfig *mc) {
    float mscale = 1.0f;
    if (cfg->rope_yarn_ext_factor != 0.0f && cfg->rope_yarn_log_mul != 0.0f &&
        cfg->rope_freq_scale < 1.0f)
        mscale = 1.0f + cfg->rope_yarn_log_mul * logf(1.0f / cfg->rope_freq_scale);
    return mscale * mscale / sqrtf((float)(mc->qk_nope_head_dim + mc->qk_rope_head_dim));
}

/* Whether an MLA model's attention runs on the GPU (record_mla), or why not: the absorbed
 * layout only (the fused one, legacy V2-Lite files, expands K and V per head), widths the
 * shaders take, and per-head k_b and v_b stacks moe_mm reads. */
static const char *mla_supported(const Config *cfg, const TransformerWeights *w,
                                 const MoEConfig *mc) {
    if (!mc->mla_absorbed)
        return "MLA's fused layout (a legacy file without a query LoRA) runs on the CPU only";
    const int lora = mc->kv_lora_rank, rope = mc->qk_rope_head_dim, nope = mc->qk_nope_head_dim;
    const int vd = mc->v_head_dim, ql = mc->q_lora_rank;
    if (lora % 32 || nope % 32 || vd % 32 || rope % 4 || rope <= 0 || (ql > 0 && ql % 32))
        return "MLA widths that are not multiples of 32 (the rope width of 4)";
    if ((lora + rope) / 4 > 160 || lora / 4 > LOCAL || rope / 2 > 256)
        return "an MLA latent row wider than attn_mla.comp takes (640)";
    for (int l = 0; l < cfg->n_layers; l++) {
        const int kt = mla_stack_type(w->mla_wk_b_type[l]);
        const int vt = mla_stack_type(w->mla_wv_b_type[l]);
        if (kt < 0 || vt < 0)
            return "only F32, F16, Q8_0, Q5_0, Q5_1, Q4_K and Q6_K MLA k_b and v_b stacks run on "
                   "the GPU";
        if ((expert_kq(kt) && nope % 256) || (expert_kq(vt) && lora % 256))
            return "K-quant MLA k_b or v_b stacks need widths that are multiples of 256";
        const int t[5] = { ql > 0 ? w->mla_wq_a_type[l] : w->mla_wq_type[l],
                           ql > 0 ? w->mla_wq_b_type[l] : WEIGHT_TYPE_F32,
                           w->mla_wkv_a_type[l], w->wo_type[l], WEIGHT_TYPE_F32 };
        for (int i = 0; i < 5; i++)
            if (map_type(t[i], 0) == WT_TR || map_type(t[i], 0) == WT_TERN ||
                (map_type(t[i], 0) == WT_F32 && t[i] != WEIGHT_TYPE_F32))
                return "an MLA projection type the GPU does not read";
    }
    return NULL;
}

const char *vk_model_supported_split(const Config *cfg, const TransformerWeights *w,
                                     const MoEConfig *mc, const unsigned char *host) {
    if (!cfg || !w) return "no model";
    if (!g_host) return "the Vulkan module was not given the host's helpers";
    if (w->q35_is_q2_0_model ||
        (mc && (mc->is_ssm || (mc->is_nemotron_h && !mc->sconv_layers) || mc->is_rwkv7)))
        return "only attention models with dense or routed-expert FFNs, Qwen3.5/3.6's "
               "Gated DeltaNet and LFM2's short convolutions run on the GPU";
    if (mc && mc->sconv_layers) {
        const char *why = sconv_supported(cfg, w, mc);
        if (why) return why;
    }
    if (mc && mc->has_mla) {
        const char *why = mla_supported(cfg, w, mc);
        if (why) return why;
    }
    if (mc && mc->has_linear_attn) {
        const char *why = q35_supported(cfg, w, mc, host);
        if (why) return why;
    }
    if (mc && mc->is_moe) {
        const char *why = moe_supported(cfg, w, mc, host);
        if (why) return why;
    }
    if (host && !(mc && mc->is_moe)) return "the host runs only routed-expert FFNs";
    /* BitNet's ternary projections run as WT_TERN (2026-12-02); a ternary output head
     * of its own (wcls_is_ternary, packed rows in wcls) does not. */
    if (w->wcls_is_ternary) return "a ternary output head runs on the CPU only";
    if (cfg->is_encoder) return "encoder models run through vk_enc_create, not as parts";
    /* An independent head width comes with the QK-norm attention (Qwen3:
     * has_qk_norm, the norms in qwen3moe_attn_*_norm); any other model with
     * one is not a model this path knows. */
    int hd = head_width(cfg, mc);
    if (hd != cfg->dim / cfg->n_heads &&
        !(mc && (mc->has_qk_norm || mc->has_linear_attn || mc->has_mla)))
        return "head width differs from dim/heads";
    /* Every Config feature the shaders do not implement, as
     * cu_model_supported refuses them: without these checks a Gemma or
     * Phi-4 file loaded and ran a wrong forward pass (2026-12-01). */
    /* rope.comp rotates rot = rope_dim dims (Phi-3) as pairs of the same layout. */
    if (cfg->rope_dim % 2) return "an odd partial-rotary width";
    /* Gemma 3's sliding layers' own base runs (freq_swa) when they rotate the whole head;
     * Gemma 4's own sliding head width is refused below. */
    if (w->rope_freq_swa && cfg->rope_dim > 0 && cfg->rope_dim < hd)
        return "sliding layers' own RoPE base with a partial rotary width is not on the GPU path "
               "yet";
    /* Gemma's embedding and query scales, its final soft-cap (Gemma 4) and its attention
     * soft-cap (Gemma 2, the attention pipelines' CAP) run; Qwen4's sparse attention
     * (attn_sel.comp) takes no soft-cap. */
    if (cfg->attn_softcap != 0.0f && (cfg->attn_softcap < 0.0f || w->q4))
        return "an attention soft-cap beside Qwen4's sparse attention is not on the GPU path";
    /* SmolLM3's NoPE layers (nope_step, every fourth) leave Q and K unrotated; Llama 4's own
     * NoPE layers also scale Q by a temperature, and its chunked attention and QK L2 norm
     * are not here. */
    if (cfg->attn_temp_floor > 0 || cfg->attn_chunk > 0 || cfg->qk_l2_norm)
        return "Llama 4's chunked and NoPE attention is not on the GPU path yet";
    /* act_type 2 is Gemma's GeGLU (silu_mul.comp), in a dense FFN and in Gemma 4's experts;
     * act_type 3 (GPT-OSS's clamped SwiGLU) is the experts' alone: a model with it has no
     * dense FFN (moe_supported refuses leading dense layers and interleaved MoE layers). */
    if (cfg->act_type != 0 && cfg->act_type != 1 &&
        !(cfg->act_type == 2 && (!(mc && mc->is_moe) || g4_moe(w))) &&
        !(cfg->act_type == 3 && mc && mc->is_moe))
        return "only SiLU, ReLU^2 and GeGLU gates (and GPT-OSS's experts' clamped SwiGLU) run on "
               "the GPU";
    if (cfg->layer_norm || cfg->parallel_ffn)
        return "LayerNorm and the parallel attention + FFN block (Phi-2) are not on the GPU path "
               "yet";
    if (w->final_norm_b || w->wcls_b)
        return "final-norm and classifier biases (Phi-2) are not on the GPU path yet";
    /* Granite's residual scale runs on the attention's and the dense FFN's outputs; routed
     * experts (Granite-MoE) add theirs to the residual in moe_combine.comp, unscaled. */
    if (cfg->residual_scale != 0.0f && mc && mc->is_moe)
        return "Granite-MoE's residual scale is not on the GPU path yet";
    if (cfg->qk_norm_full)
        return "a QK-norm over all heads (OLMo 2) is not on the GPU path yet";
    /* Gemma 4: the V norm, per-layer head widths and KV head counts, V from K,
     * layer_output_scale, the experts beside the dense FFN, shared-KV layers, per-layer FFN
     * widths and per-layer embeddings all run. A part's own layers must hold the KV its
     * shared-KV layers read (vk_model_create_split). */
    if (cfg->ple_dim > 0 && (!w->g4 || !w->g4->tok || !g_host->dequant ||
                             gguf_row_bytes((GGUFType)w->g4->tok_type,
                                            (size_t)cfg->n_layers * cfg->ple_dim) == 0))
        return "per-layer embeddings in a table the host cannot decode";
    if (cfg->ple_dim % 32) return "a per-layer embedding width that is not a multiple of 32";
    /* qk_norm.comp runs the V norm beside the QK-norm (Gemma 4 has both). */
    if (cfg->v_norm && !qk_norm(w, mc, 0, 0))
        return "a V norm without the per-head QK-norm";
    if (g4_moe(w) && !(mc && mc->is_moe))
        return "Gemma 4's routed-expert tables without routed experts";
    if (w->g3n || cfg->altup_n > 0)
        return "AltUp streams and LAuReL (Gemma 3n) are not on the GPU path yet";
    if (w->q4) {
        const char *why = q4_supported(cfg, w, mc);
        if (why) return why;
    }
    if (w->ffn_sparsity)
        return "the FFN's activation sparsity (Gemma 3n) is not on the GPU path yet";
    if (w->ffn_dim)
        for (int l = 0; l < cfg->n_layers; l++)
            if (w->ffn_dim[l] % 32) return "a layer's FFN width is not a multiple of 32";
    /* A table kept in the file (GPT-OSS's Q8_0 token_embd): each row decodes through the
     * host's dequant (embed_row), as the CPU's embed_token_raw. */
    if (w->embd_raw &&
        (!g_host->dequant || gguf_row_bytes((GGUFType)w->embd_raw_type, (size_t)cfg->dim) == 0))
        return "a quantized embedding table of a type the host cannot decode";
    for (int l = 0; l < cfg->n_layers; l++) {
        /* Gemma's post-norms run in a dense layer (record_step) and in Gemma 4's MoE layers
         * (after both branches); another routed-expert layer's FFN adds into x itself. */
        if (w->rms_post_ffn_weight && w->rms_post_ffn_weight[l] && mc && moe_layer_is_moe(mc, l) &&
            !g4_moe(w))
            return "a post-FFN norm after routed experts is not on the GPU path yet";
        if ((w->b1 && w->b1[l]) || (w->b2 && w->b2[l]) || (w->att_norm_b && w->att_norm_b[l]))
            return "FFN and attention-norm biases (Phi-2) are not on the GPU path yet";
        if (!w->w3[l] && !(mc && moe_layer_is_moe(mc, l)))
            return "a gateless FFN (Phi-2) is not on the GPU path yet";
        /* V from K's projection (Gemma 4's global layers: record_step copies K into V) is
         * the wide-head attention's, qwen3moe_attention.c's. A Gated DeltaNet layer has
         * no attention projections. */
        if (!w->wv[l] && !(mc && (mc->has_qk_norm || mc->has_mla)) && !no_kv_mixer(mc, l))
            return "a layer without attn_v outside the wide-head attention";
        if (w->ffn_norm_b && w->ffn_norm_b[l])
            return "FFN-norm biases (StarCoder2) are not on the GPU path yet";
        const int lhd = layer_hd(cfg, mc, l), lnk = layer_nk(cfg, mc, l);
        /* MLA's one cache row (attn_mla.comp, bounded by mla_supported) is no attention head. */
        if (lhd > 512 && !(mc && mc->has_mla)) return "head width above 512";
        if (lhd % 4) return "head width not a multiple of 4";
        if (lnk <= 0 || cfg->n_heads % lnk) return "heads not a multiple of KV heads";
    }
    if (hd > 512 && !(mc && mc->has_mla)) return "head width above 512";
    if (hd % 4) return "head width not a multiple of 4";
    if (cfg->dim % 32 || cfg->hidden_dim % 32) return "model width not a multiple of 32";
    if (cfg->n_heads % cfg->n_kv_heads) return "heads not a multiple of KV heads";
    for (int l = 0; l < cfg->n_layers; l++) {
        const int t[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l],
                           w->w1_type[l], w->w2_type[l], w->w3_type[l] };
        /* A routed-expert layer's dense projections: Gemma 4's branch beside the experts. An
         * MLA layer's attention projections are its own (mla_supported) and its leading
         * dense layers' FFN the generic one. */
        const int moe_l = mc && moe_layer_is_moe(mc, l) && !g4_moe(w);
        const int p0 = mc && mc->has_mla ? 4 : 0, np = moe_l ? 4 : 7;
        for (int i = p0; i < np; i++)
            if (t[i] != WEIGHT_TYPE_F32 && t[i] != WEIGHT_TYPE_F16 && t[i] != WEIGHT_TYPE_BF16 &&
                t[i] != WEIGHT_TYPE_Q8_0 && t[i] != WEIGHT_TYPE_Q8_0_R16 &&
                t[i] != WEIGHT_TYPE_Q4K && t[i] != WEIGHT_TYPE_Q4K_X8 &&
                t[i] != WEIGHT_TYPE_Q6K && t[i] != WEIGHT_TYPE_TRELLIS &&
                t[i] != WEIGHT_TYPE_TERNARY && vk_q8_0_source_type(t[i]) < 0)
                return "only F32, F16, BF16, Q8_0, Q4_0/1, Q5_0/1, Q2_K-Q6_K, trellis and ternary "
                       "projection weights run on the GPU so far";
        const void *ws[7] = { w->wq[l], w->wk[l], w->wv[l], w->wo[l], w->w1[l], w->w2[l], w->w3[l] };
        for (int i = 0; i < np; i++) {
            int a, pp;
            /* trellis_rht.comp gives each output of a Paley row a thread. */
            if (t[i] == WEIGHT_TYPE_TRELLIS &&
                (tr_rht_factor(((const TrMatrix *)ws[i])->n, &a, &pp) != 0 || pp > LOCAL))
                return "a trellis matrix's Hadamard factor is wider than the GPU rotation takes";
        }
    }
    if (!w->embd_f32 && !w->token_embedding_table && !w->embd_raw) return "no embedding table";
    /* The F16 head copy (upload_cls) reads wcls, the BF16 table or embd_f32: a file-kept
     * table needs its own head (wcls_raw, GPT-OSS's output.weight) or a BF16 wcls. */
    if (w->embd_raw && !w->wcls && !w->token_embedding_table && !w->embd_f32 &&
        !(w->wcls_raw && (w->wcls_raw_type == GGUF_TYPE_Q8_0 ||
                          w->wcls_raw_type == GGUF_TYPE_Q6_K ||
                          w->wcls_raw_type == GGUF_TYPE_Q4_K)))
        return "no classifier the GPU can upload";
    return NULL;
}

/* Token t's embedding row into out (dim floats): from the table the file keeps (embd_raw,
 * decoded by the host's dequant, as the CPU's embed_token_raw; a row that does not decode
 * becomes zeros, as there), else embd_f32 or the BF16 table (DvHost.embed_token). */
static void embed_row(const VkModel *m, float *out, int t) {
    const TransformerWeights *w = m->w;
    if (!w->embd_raw) {
        g_host->embed_token(out, t, w->embd_f32, w->token_embedding_table, m->dim);
    } else {
        const size_t rb = gguf_row_bytes((GGUFType)w->embd_raw_type, (size_t)m->dim);
        const unsigned char *row = (const unsigned char *)w->embd_raw + (size_t)t * rb;
        if (g_host->dequant(out, row, w->embd_raw_type, (size_t)m->dim) != 0)
            memset(out, 0, (size_t)m->dim * sizeof(float));
    }
    /* Gemma's sqrt(dim), as transformer_embed_token. */
    if (m->cfg->embd_scale > 0.0f)
        for (int i = 0; i < m->dim; i++) out[i] *= m->cfg->embd_scale;
}

/* Token t's row of Gemma 4's per_layer_token_embd into out (g4_pw floats), decoded by the
 * host's dequant and scaled by sqrt(ple_dim) / sqrt(2), as gemma4_ple_rows' step 2 (a token
 * outside the vocabulary takes token 0's row there too; a row that does not decode becomes
 * zeros, as embed_token_raw's). */
static void g4_tok_row(const VkModel *m, float *out, int t) {
    const Gemma4Weights *g4 = m->w->g4;
    const size_t pw = (size_t)m->g4_pw;
    const size_t rb = gguf_row_bytes((GGUFType)g4->tok_type, pw);
    const unsigned char *row =
        (const unsigned char *)g4->tok + (size_t)(t >= 0 && t < m->vocab ? t : 0) * rb;
    if (g_host->dequant(out, row, g4->tok_type, pw) != 0) memset(out, 0, pw * sizeof(float));
    const float s = sqrtf((float)m->cfg->ple_dim) * (1.0f / sqrtf(2.0f));
    for (size_t i = 0; i < pw; i++) out[i] *= s;
}

/* Qwen4's n-gram embedding rows of the step's row r: the table rows of token t's n-grams
 * with its slot's tokens before pos (q4_tok, by position; none before 0, which cuts the
 * window as the CPU's q4_prev reset does), decoded by the host into pemb's row r; then t
 * becomes the slot's token at pos. A slot's rows come in position order, so each row's
 * predecessors are staged before it (the CUDA module's stage_ngram). */
static void stage_ngram(VkModel *m, float *emb, int t, int pos, int sl) {
    const Qwen4Weights *q = m->q4;
    int *ring = m->q4_tok + (size_t)sl * Q4_TOKS;
    if (t < 0 || t >= m->vocab) {
        memset(emb, 0, (size_t)m->ple_w * 4);
        return;
    }
    int prev[Q4_MAX_NGRAM];
    for (int j = 0; j < Q4_MAX_NGRAM; j++)
        prev[j] = j < Q4_TOKS && pos - 1 - j >= 0 ? ring[(pos - 1 - j) % Q4_TOKS] : -1;
    uint64_t rows[Q4_MAX_PLE_HEADS];
    qwen4_ngram_rows(rows, t, prev, q);
    for (int h = 0; h < q->n_heads; h++) {
        float *o = emb + (size_t)h * q->row_dim;
        const uint8_t *src = q->table + rows[h] * q->table_row_bytes;
        if (rows[h] >= q->table_rows || g_host->dequant(o, src, q->table_type, (size_t)q->row_dim))
            memset(o, 0, (size_t)q->row_dim * 4);
    }
    ring[pos % Q4_TOKS] = t;
}

int vk_q8_0_source_type(int weight_type) {
    switch (weight_type) {
    case WEIGHT_TYPE_Q4_0: return GGUF_TYPE_Q4_0;
    case WEIGHT_TYPE_Q4_1: return GGUF_TYPE_Q4_1;
    case WEIGHT_TYPE_Q5_0: return GGUF_TYPE_Q5_0;
    case WEIGHT_TYPE_Q5_1: return GGUF_TYPE_Q5_1;
    case WEIGHT_TYPE_Q3K:  return GGUF_TYPE_Q3_K;
    case WEIGHT_TYPE_Q5K:  return GGUF_TYPE_Q5_K;   /* unless the device keeps it (q5k) */
    case WEIGHT_TYPE_Q2K:  return GGUF_TYPE_Q2_K;
    case WEIGHT_TYPE_IQ4XS: return GGUF_TYPE_IQ4_XS;
    case WEIGHT_TYPE_IQ4NL: return GGUF_TYPE_IQ4_NL;
    case WEIGHT_TYPE_IQ2XS: return GGUF_TYPE_IQ2_XS;
    case WEIGHT_TYPE_IQ2S: return GGUF_TYPE_IQ2_S;
    case WEIGHT_TYPE_IQ3XXS: return GGUF_TYPE_IQ3_XXS;
    case WEIGHT_TYPE_IQ3S: return GGUF_TYPE_IQ3_S;
    case WEIGHT_TYPE_IQ1M: return GGUF_TYPE_IQ1_M;
    case WEIGHT_TYPE_IQ2XXS: return GGUF_TYPE_IQ2_XXS;
    case WEIGHT_TYPE_IQ1S: return GGUF_TYPE_IQ1_S;
    default: return -1;
    }
}

/* The shaders' type for loader type t. q5k: the device keeps Q5_K in its own
 * format (VkDevTune.q5k_native); else Q5_K is converted to Q8_0, as the
 * other vk_q8_0_source_types are. */
static int map_type(int t, int q5k) {
    if (t == WEIGHT_TYPE_Q5K && q5k) return WT_Q5K;
    if (vk_q8_0_source_type(t) >= 0) return WT_Q8_0;   /* converted at upload (vk_to_q8_0) */
    switch (t) {
    case WEIGHT_TYPE_F16: case WEIGHT_TYPE_BF16: return WT_F16;   /* BF16 converted at upload */
    case WEIGHT_TYPE_Q8_0: case WEIGHT_TYPE_Q8_0_R16: return WT_Q8_0;
    case WEIGHT_TYPE_Q4K: case WEIGHT_TYPE_Q4K_X8: return WT_Q4K;
    case WEIGHT_TYPE_Q6K: return WT_Q6K;
    case WEIGHT_TYPE_TRELLIS: return WT_TR;
    case WEIGHT_TYPE_TERNARY: return WT_TERN;
    default: return WT_F32;
    }
}

static size_t weight_bytes(int wt, int n, int d) {
    size_t e = (size_t)n * (size_t)d;
    return wt == WT_F16 ? e * 2 : wt == WT_Q8_0 ? (e / 32) * 34 : e * 4;
}

void vk_q4k_unpack_x8(unsigned char *dst, const unsigned char *src, int n, int d) {
    int nb = n / 256;
    for (int g = 0; g < d / 8; g++)
        for (int b = 0; b < nb; b++) {
            const unsigned char *x = src + ((size_t)g * nb + b) * 1152;
            for (int r = 0; r < 8; r++) {
                unsigned char *o = dst + ((size_t)(g * 8 + r) * nb + b) * 144;
                memcpy(o, x + 2 * r, 2);          /* d */
                memcpy(o + 2, x + 16 + 2 * r, 2); /* dmin */
                for (int q = 0; q < 16; q++) memcpy(o + 16 + 8 * q, x + 128 + 64 * q + 8 * r, 8);
                /* 6-bit (scale, min) of sub-blocks 0-3 and 4-7, in the
                 * row-major 12-byte form: see tn_q4k_repack_x8. */
                unsigned char sc[8], mn[8];
                for (int h = 0; h < 2; h++)
                    for (int i = 0; i < 4; i++) {
                        const unsigned char *s = x + 32 + 48 * h + 12 * i;
                        int lo = r & 3, hi4 = r >= 4;
                        unsigned s6 = hi4 ? (unsigned)((s[8 + lo] & 15) | ((s[lo] >> 6) << 4)) : (unsigned)(s[lo] & 63);
                        unsigned m6 = hi4 ? (unsigned)((s[8 + lo] >> 4) | ((s[4 + lo] >> 6) << 4)) : (unsigned)(s[4 + lo] & 63);
                        sc[4 * h + i] = (unsigned char)s6;
                        mn[4 * h + i] = (unsigned char)m6;
                    }
                unsigned char *k = o + 4;
                for (int i = 0; i < 4; i++) {
                    k[i] = (unsigned char)(sc[i] | ((sc[4 + i] >> 4) << 6));
                    k[4 + i] = (unsigned char)(mn[i] | ((mn[4 + i] >> 4) << 6));
                    k[8 + i] = (unsigned char)((sc[4 + i] & 15) | ((mn[4 + i] & 15) << 4));
                }
            }
        }
}

int vk_acc_layout(VkCtx *vk, int map[256]) {
    uint32_t lo = 0, hi = 0;
    vk_subgroup_range(vk, &lo, &hi);
    if (!vk_has_coopmat(vk) || (lo && (32 < lo || 32 > hi))) return 0;
    VkPipe *pp = lo ? vk_pipe_new_sg(vk, VKS_ACC_LAYOUT, VKS_ACC_LAYOUT_LEN, 8, NULL, 0, 32)
                    : vk_pipe_new(vk, VKS_ACC_LAYOUT, VKS_ACC_LAYOUT_LEN, 8, NULL, 0);
    VkBuf *out = vk_buf_new(vk, 257 * 4, VK_BUF_READBACK);
    int n = 0;
    if (pp && out && vk_begin(vk) == 0) {
        uint64_t addr = vk_buf_addr(out);
        vk_dispatch(vk, pp, &addr, 1, 1, 1);
        int got[257];
        if (vk_submit_wait(vk) == 0 && vk_download(vk, out, 0, got, sizeof(got)) == 0 &&
            got[0] == 8) {
            memcpy(map, got + 1, 256 * sizeof(int));
            n = 8;
        }
    }
    vk_buf_free(vk, out);
    vk_pipe_free(vk, pp);
    return n;
}

/* matmul_kq_cm's EPI for this device (row 5-122; vk_model.h): 1, the per-element epilogue,
 * only when vk_acc_layout's map is the one that epilogue indexes (lane l, element i at row
 * l / 4 + 8 (i >> 2), column 2 (l % 4) + (i & 1) + 8 ((i >> 1) & 1); NVIDIA's) at every
 * element; otherwise 0, the fragment epilogue, whose results do not depend on the layout.
 * DAVROS_VK_KQ_EPI=0 keeps 0 (for A/B). */
uint32_t vk_kq_epi(VkCtx *vk) {
    const char *e = getenv("DAVROS_VK_KQ_EPI");
    if (e && e[0] == '0') return 0;
    int map[256];
    if (vk_acc_layout(vk, map) != 8) return 0;
    for (int l = 0; l < 32; l++)
        for (int i = 0; i < 8; i++) {
            int r = l / 4 + 8 * (i >> 2), c = 2 * (l % 4) + (i & 1) + 8 * ((i >> 1) & 1);
            if (map[l * 8 + i] != r * 16 + c) return 0;
        }
    return 1;
}


/* An f16's value (the module links nothing of davros). */
static float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, mant = h & 0x3ffu, u;
    if (e == 0x1f) u = sign | 0x7f800000u | (mant << 13);
    else if (e != 0) u = sign | ((e + 112) << 23) | (mant << 13);
    else if (mant == 0) u = sign;
    else {                                   /* subnormal: normalise */
        e = 113;
        while (!(mant & 0x400u)) { mant <<= 1; e--; }
        u = sign | (e << 23) | ((mant & 0x3ffu) << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* float -> f16 bits, round to nearest even. */
static uint16_t float_to_half(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u, ex = (u >> 23) & 0xff, mant = u & 0x7fffffu;
    uint16_t o;
    if (ex == 0xff) o = (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0));
    else {
        int e = (int)ex - 127 + 15;
        if (e >= 31) o = (uint16_t)(sign | 0x7c00u);
        else if (e <= 0) {
            if (e < -10) o = (uint16_t)sign;
            else {
                mant |= 0x800000u;
                uint32_t shift = (uint32_t)(14 - e);
                uint32_t hm = mant >> shift, rem = mant & ((1u << shift) - 1), halfway = 1u << (shift - 1);
                if (rem > halfway || (rem == halfway && (hm & 1))) hm++;
                o = (uint16_t)(sign | hm);
            }
        } else {
            uint32_t hm = mant >> 13, rem = mant & 0x1fffu;
            uint16_t v = (uint16_t)(sign | ((uint32_t)e << 10) | hm);
            if (rem > 0x1000u || (rem == 0x1000u && (hm & 1))) v++;
            o = v;
        }
    }
    return o;
}

void vk_mxfp4_planes(unsigned char *dst, const unsigned char *src, int n, int d) {
    size_t nb = (size_t)d * (size_t)(n / 32);
    unsigned char *ex = dst + nb * 16;
    for (size_t b = 0; b < nb; b++) {
        memcpy(dst + b * 16, src + b * 17 + 1, 16);
        ex[b] = src[b * 17];
    }
    memset(ex + nb, 0, (nb + 15) / 16 * 16 - nb);
}

void vk_q5_planes(unsigned char *dst, const unsigned char *src, int q5_1, int n, int d) {
    const size_t nb = (size_t)d * (size_t)(n / 32), bb = q5_1 ? 24 : 22, hb = q5_1 ? 4 : 2;
    unsigned char *qh = dst + nb * 16, *sc = qh + nb * 4;
    for (size_t b = 0; b < nb; b++) {
        const unsigned char *blk = src + b * bb;
        memcpy(dst + b * 16, blk + bb - 16, 16);
        memcpy(qh + b * 4, blk + hb, 4);
        memcpy(sc + b * hb, blk, hb);
    }
    memset(sc + nb * hb, 0, (nb * bb + 15) / 16 * 16 - nb * bb);
}

/* Q6_K [d rows][n/256 blocks of (ql 128, qh 64, 16 int8 scales, f16 d)]
 * -> [d][n/256] x 192 bytes of quants, then [d][n/256] x (16 scales, f32
 * d): aligned 16-byte quant loads in the shaders (kquant.glsl). */
static void q6k_split_to(unsigned char *h, const unsigned char *src, int n, int d) {
    size_t nb = (size_t)d * (size_t)(n / 256);
    for (size_t i = 0; i < nb; i++) {
        const unsigned char *b = src + i * 210;
        memcpy(h + i * 192, b, 192);
        unsigned char *t = h + nb * 192 + i * 20;
        memcpy(t, b + 192, 16);
        uint16_t f16;
        memcpy(&f16, b + 208, 2);
        float f = half_to_float(f16);
        memcpy(t + 16, &f, 4);
    }
}

static unsigned char *q6k_split(const unsigned char *src, int n, int d, size_t *bytes) {
    size_t nb = (size_t)d * (size_t)(n / 256);
    unsigned char *h = (unsigned char *)malloc(nb * 212);
    if (!h) return NULL;
    q6k_split_to(h, src, n, d);
    *bytes = nb * 212;
    return h;
}

/* Q8_0 [d rows][n/32 blocks of (f16 scale, 32 int8)] -> [d][n] int8 quants,
 * then [d][n/32] f16 scales: 16-byte aligned quant loads in the shaders.
 * The buffer's bytes are added to *total. */
static VkBuf *upload_q8_0_to(VkCtx *vk, size_t *total, const void *src, int n, int d) {
    size_t nb = (size_t)n / 32, q = (size_t)n * d, bytes = q + (size_t)d * nb * 2;
    unsigned char *h = (unsigned char *)malloc(bytes);
    if (!h) return NULL;
    const unsigned char *s = (const unsigned char *)src;
    for (size_t j = 0; j < (size_t)d; j++)
        for (size_t b = 0; b < nb; b++) {
            const unsigned char *blk = s + (j * nb + b) * 34;
            memcpy(h + q + (j * nb + b) * 2, blk, 2);
            memcpy(h + j * (size_t)n + b * 32, blk + 2, 32);
        }
    VkBuf *buf = vk_buf_new(vk, bytes, 0);
    if (buf && vk_upload(vk, buf, 0, h, bytes) != 0) { vk_buf_free(vk, buf); buf = NULL; }
    if (buf) *total += bytes;
    free(h);
    return buf;
}

static VkBuf *upload_q8_0(VkModel *m, const void *src, int n, int d) {
    return upload_q8_0_to(m->vk, &m->device_bytes, src, n, d);
}

int vk_to_q8_0(unsigned char *dst, const void *src, int gguf_type, int n, int d) {
    const size_t nb = (size_t)n / 32;
    const unsigned char *s = (const unsigned char *)src;
    /* Q4_0 and Q5_0 are d * (q - 8) and d * (q - 16): the same scale and
     * the shifted codes are a Q8_0 block of the same values. */
    if (gguf_type == GGUF_TYPE_Q4_0 || gguf_type == GGUF_TYPE_Q5_0) {
        const size_t bb = gguf_type == GGUF_TYPE_Q4_0 ? 18 : 22;
        for (size_t i = 0; i < (size_t)d * nb; i++) {
            const unsigned char *b = s + i * bb, *qs = b + bb - 16;
            unsigned char *o = dst + i * 34;
            uint32_t qh = 0;
            if (gguf_type == GGUF_TYPE_Q5_0) memcpy(&qh, b + 2, 4);
            const int off = gguf_type == GGUF_TYPE_Q4_0 ? 8 : 16;
            memcpy(o, b, 2);
            for (int j = 0; j < 16; j++) {
                int lo = (qs[j] & 15) | (int)(((qh >> j) & 1u) << 4);
                int hi = (qs[j] >> 4) | (int)(((qh >> (j + 16)) & 1u) << 4);
                o[2 + j] = (unsigned char)(int8_t)(lo - off);
                o[18 + j] = (unsigned char)(int8_t)(hi - off);
            }
        }
        return 0;
    }
    /* The others: the host's dequantizer, then Q8_0 as llama.cpp's
     * quantize_row_q8_0 makes it (scale amax / 127, codes rounded). The
     * error is half an 8-bit step, well below the source's own. */
    size_t row_src = 0;
    switch (gguf_type) {
    case GGUF_TYPE_Q4_1: row_src = nb * 20; break;
    case GGUF_TYPE_Q5_1: row_src = nb * 24; break;
    case GGUF_TYPE_Q5_K: row_src = (size_t)n / 256 * 176; break;
    case GGUF_TYPE_Q3_K: row_src = (size_t)n / 256 * 110; break;
    case GGUF_TYPE_Q2_K: row_src = (size_t)n / 256 * 84; break;
    case GGUF_TYPE_IQ4_XS: row_src = (size_t)n / 256 * 136; break;
    case GGUF_TYPE_IQ4_NL: row_src = nb * 18; break;
    case GGUF_TYPE_IQ2_XS: row_src = (size_t)n / 256 * 74; break;
    case GGUF_TYPE_IQ2_S: row_src = (size_t)n / 256 * 82; break;
    case GGUF_TYPE_IQ3_XXS: row_src = (size_t)n / 256 * 98; break;
    case GGUF_TYPE_IQ3_S: row_src = (size_t)n / 256 * 110; break;
    case GGUF_TYPE_IQ1_M: row_src = (size_t)n / 256 * 56; break;
    case GGUF_TYPE_IQ2_XXS: row_src = (size_t)n / 256 * 66; break;
    case GGUF_TYPE_IQ1_S: row_src = (size_t)n / 256 * 50; break;
    default: return -1;
    }
    float *row = (float *)malloc((size_t)n * sizeof(float));
    if (!row) return -1;
    for (size_t j = 0; j < (size_t)d; j++) {
        if (g_host->dequant(row, s + j * row_src, gguf_type, (size_t)n) != 0) { free(row); return -1; }
        for (size_t b = 0; b < nb; b++) {
            const float *x = row + b * 32;
            unsigned char *o = dst + (j * nb + b) * 34;
            float amax = 0.0f;
            for (int k = 0; k < 32; k++) amax = fmaxf(amax, fabsf(x[k]));
            const float sc = amax / 127.0f, id = sc != 0.0f ? 1.0f / sc : 0.0f;
            uint16_t h = float_to_half(sc);
            memcpy(o, &h, 2);
            for (int k = 0; k < 32; k++) o[2 + k] = (unsigned char)(int8_t)roundf(x[k] * id);
        }
    }
    free(row);
    return 0;
}

static VkBuf *upload_to(VkCtx *vk, size_t *total, const void *src, size_t bytes) {
    VkBuf *b = vk_buf_new(vk, bytes, 0);
    if (!b) return NULL;
    if (vk_upload(vk, b, 0, src, bytes) != 0) { vk_buf_free(vk, b); return NULL; }
    *total += bytes;
    return b;
}

static VkBuf *upload(VkModel *m, const void *src, size_t bytes) {
    return upload_to(m->vk, &m->device_bytes, src, bytes);
}

/* upload_tr's layout of tm in t (t->p already set): the offset of each
 * part, 16-byte aligned, and the buffer's bytes. vk_model_fixed_bytes
 * counts a trellis matrix by it too. */
static size_t tr_layout(VkTr *t, const TrMatrix *tm) {
    const size_t sw = (size_t)(tm->n + 31) / 32;
    size_t at = 0;
#define TR_PART(field, bytes) do { t->field = at; at += ((bytes) + 15) & ~(size_t)15; } while (0)
    TR_PART(signs, sw * 4);
    if (t->p > 2) TR_PART(bt, (size_t)t->p * t->p * 4);
    for (int g = 0; g < tm->n_groups; g++) {
        const TrGroup *gr = &tm->g[g];
        t->g[g].k = gr->k;
        t->g[g].rows = gr->rows;
        t->g[g].has_map = gr->row_map != NULL;
        TR_PART(g[g].codes, (size_t)gr->rows * tr_row_words(tm->n, gr->k) * 4);
        TR_PART(g[g].scales, (size_t)gr->rows * 4);
        if (gr->row_map) TR_PART(g[g].map, (size_t)gr->rows * 4);
        TR_PART(g[g].table, (size_t)TR_STATES * 4);
    }
#undef TR_PART
    return at;
}

/* A trellis matrix (the loader's TrMatrix) in one device buffer, each part
 * 16-byte aligned: the sign bits, B^T for p > 2 (as tr_rht_plan_init makes
 * it), then per row group its codes, scales, row map and table. rot: the
 * rotation id of an earlier matrix of the same width and signs (q, k and v
 * of an LDLQ encode share one), else a new one. NULL on failure. */
static VkTr *upload_tr(VkModel *m, const TrMatrix *tm, VkTr *const *prev, int n_prev) {
    VkTr *t = (VkTr *)calloc(1, sizeof(*t));
    if (!t) return NULL;
    t->n = tm->n;
    t->d = tm->d;
    t->n_groups = tm->n_groups;
    t->norm = (float)(1.0 / sqrt((double)tm->n));
    if (tr_rht_factor(tm->n, &t->a, &t->p) != 0) { free(t); return NULL; }
    const size_t sw = (size_t)(tm->n + 31) / 32;
    t->rot = ++m->tr_rot_next;
    for (int i = 0; i < n_prev; i++)
        if (prev[i] && prev[i]->n == t->n && memcmp(prev[i]->host_signs, tm->sign_bits, sw * 4) == 0)
            t->rot = prev[i]->rot;
    t->host_signs = tm->sign_bits;
    const size_t at = tr_layout(t, tm);
    unsigned char *h = (unsigned char *)calloc(1, at);
    if (!h) { free(t); return NULL; }
    memcpy(h + t->signs, tm->sign_bits, sw * 4);
    int ok = t->p <= 2 || tr_paley_t((float *)(void *)(h + t->bt), t->p - 1) == 0;
    for (int g = 0; g < tm->n_groups; g++) {
        const TrGroup *gr = &tm->g[g];
        memcpy(h + t->g[g].codes, gr->codes, (size_t)gr->rows * tr_row_words(tm->n, gr->k) * 4);
        memcpy(h + t->g[g].scales, gr->scales, (size_t)gr->rows * 4);
        if (gr->row_map) memcpy(h + t->g[g].map, gr->row_map, (size_t)gr->rows * 4);
        memcpy(h + t->g[g].table, gr->table, (size_t)TR_STATES * 4);
    }
    t->buf = ok ? upload(m, h, at) : NULL;
    free(h);
    if (!t->buf) { free(t); return NULL; }
    return t;
}

/* One projection of the loader's type t as the shaders' type wt, its
 * bytes added to *total. */
static VkBuf *upload_w_to(VkCtx *vk, size_t *total, const void *src, int t, int wt, int n, int d) {
    const int conv = wt == WT_Q5K ? -1 : vk_q8_0_source_type(t);
    if (conv >= 0) {
        unsigned char *h = (unsigned char *)malloc((size_t)d * ((size_t)n / 32) * 34);
        if (!h) return NULL;
        VkBuf *b = vk_to_q8_0(h, src, conv, n, d) == 0 ? upload_q8_0_to(vk, total, h, n, d) : NULL;
        free(h);
        return b;
    }
    if (t == WEIGHT_TYPE_Q8_0_R16) {   /* back to GGUF Q8_0 rows first */
        unsigned char *h = (unsigned char *)malloc((size_t)d * ((size_t)n / 32) * 34);
        if (!h) return NULL;
        dv_q8_0_unpack_r16(h, (const unsigned char *)src, n, d);
        VkBuf *b = upload_q8_0_to(vk, total, h, n, d);
        free(h);
        return b;
    }
    if (wt == WT_Q8_0) return upload_q8_0_to(vk, total, src, n, d);
    if (t == WEIGHT_TYPE_BF16) {
        const size_t e = (size_t)n * (size_t)d;
        uint16_t *h = (uint16_t *)malloc(e * sizeof(uint16_t));
        if (!h) return NULL;
        const uint16_t *bf = (const uint16_t *)src;
        for (size_t i = 0; i < e; i++) {
            const uint32_t u = (uint32_t)bf[i] << 16;
            float f;
            memcpy(&f, &u, 4);
            h[i] = float_to_half(f);
        }
        VkBuf *b = upload_to(vk, total, h, e * sizeof(uint16_t));
        free(h);
        return b;
    }
    if (t == WEIGHT_TYPE_Q4K) return upload_to(vk, total, src, (size_t)d * (size_t)(n / 256) * 144);
    if (t == WEIGHT_TYPE_Q5K)
        return upload_to(vk, total, src, (size_t)d * (size_t)(n / 256) * 176);
    if (t == WEIGHT_TYPE_Q4K_X8) {
        size_t bytes = (size_t)d * (size_t)(n / 256) * 144;
        unsigned char *h = (unsigned char *)malloc(bytes);
        if (!h) return NULL;
        vk_q4k_unpack_x8(h, (const unsigned char *)src, n, d);
        VkBuf *b = upload_to(vk, total, h, bytes);
        free(h);
        return b;
    }
    if (wt == WT_Q6K) {
        size_t bytes = 0;
        unsigned char *h = q6k_split((const unsigned char *)src, n, d, &bytes);
        if (!h) return NULL;
        VkBuf *b = upload_to(vk, total, h, bytes);
        free(h);
        return b;
    }
    return upload_to(vk, total, src, weight_bytes(wt, n, d));
}

static VkBuf *upload_w(VkModel *m, const void *src, int t, int wt, int n, int d) {
    return upload_w_to(m->vk, &m->device_bytes, src, t, wt, n, d);
}

VkBuf *vk_weight_upload(VkCtx *vk, const void *src, int weight_type, int n, int d, int *wt, size_t *total) {
    /* The encoder (its only caller) runs every weight on the f32 kernels, which read no
     * Q5_K: always the Q8_0 copy. */
    *wt = map_type(weight_type, 0);
    if (*wt == WT_TR || (weight_type != WEIGHT_TYPE_F32 && *wt == WT_F32)) return NULL;
    return upload_w_to(vk, total, src, weight_type, *wt, n, d);
}

/* The device bytes of one n x d weight of shader type wt (Q8_0 and Q6_K
 * as repacked: the same totals as GGUF's but for Q6_K's f32 scale). */
static size_t device_weight_bytes(int wt, int n, int d) {
    size_t e = (size_t)n * (size_t)d;
    if (wt == WT_Q4K) return e / 256 * 144;
    if (wt == WT_Q5K) return e / 256 * 176;
    if (wt == WT_Q6K) return e / 256 * 212;
    if (wt == WT_MXFP4) return e / 2 + (e / 32 + 15) / 16 * 16;   /* vk_mxfp4_planes */
    if (wt == WT_Q5_0 || wt == WT_Q5_1)   /* vk_q5_planes */
        return (e / 32 * (wt == WT_Q5_0 ? 22 : 24) + 15) / 16 * 16;
    return weight_bytes(wt, n, d);
}

/* ne experts of a stacked GGUF tensor (expert e at e x its GGUF size,
 * gguf_loader.c load_routed_experts), each n x d of GGUF type gt, as one
 * buffer of experts in their device form (as upload_w makes them) at
 * *stride bytes each. */
/* One expert (n x d of shader type wt, GGUF layout at src) in its device
 * form into o (device_weight_bytes(wt, n, d) bytes). */
static void expert_to_device(unsigned char *o, const unsigned char *src, int wt, int n, int d) {
    if (wt == WT_Q8_0) {
        size_t nb = (size_t)n / 32, q = (size_t)n * d;
        for (size_t j = 0; j < (size_t)d; j++)
            for (size_t b = 0; b < nb; b++) {
                const unsigned char *blk = src + (j * nb + b) * 34;
                memcpy(o + q + (j * nb + b) * 2, blk, 2);
                memcpy(o + j * (size_t)n + b * 32, blk + 2, 32);
            }
    } else if (wt == WT_Q6K) {
        q6k_split_to(o, src, n, d);
    } else if (wt == WT_MXFP4) {
        vk_mxfp4_planes(o, src, n, d);
    } else if (wt == WT_Q5_0 || wt == WT_Q5_1) {
        vk_q5_planes(o, src, wt == WT_Q5_1, n, d);
    } else {
        memcpy(o, src, device_weight_bytes(wt, n, d));
    }
}

/* ne matrices (each n x d, shader expert type wt, GGUF layout at ex[e]) as one buffer of
 * their device forms at *stride bytes each: upload_experts' layout. */
static VkBuf *upload_stack(VkModel *m, tn_i8 *const *ex, int wt, int ne, int n, int d,
                           size_t *stride) {
    size_t one = device_weight_bytes(wt, n, d), total = one * (size_t)ne;
    unsigned char *h = (unsigned char *)malloc(total);
    if (!h) return NULL;
    for (int e = 0; e < ne; e++)
        expert_to_device(h + (size_t)e * one, (const unsigned char *)ex[e], wt, n, d);
    VkBuf *b = upload(m, h, total);
    free(h);
    *stride = one;
    return b;
}

static VkBuf *upload_experts(VkModel *m, tn_i8 *const *ex, int gt, int ne, int n, int d,
                             size_t *stride) {
    return upload_stack(m, ex, expert_type(gt), ne, n, d, stride);
}

/* Projection i of layer y (q, k, v, o, 1, 2, 3): a trellis matrix keeps
 * its VkTr in y->tr[i] and returns its buffer; the rest as upload_w. */
/* A ternary projection's scale for layer l (weights.h's per-layer scales), 1 where the
 * model has none. */
static float tscale(const float *s, int l) { return s ? s[l] : 1.0f; }

/* BitNet ternary rows (WT_TERN, kquant.glsl): each of the d rows of packed_bytes(n) bytes
 * padded to a multiple of 16, then the tensor's scale. */
static VkBuf *upload_tern(VkModel *m, const void *src, float scale, int n, int d) {
    size_t pb = packed_bytes((size_t)n), rb = (pb + 15) & ~(size_t)15;
    unsigned char *h = (unsigned char *)calloc((size_t)d * rb + 16, 1);
    if (!h) return NULL;
    for (int j = 0; j < d; j++)
        memcpy(h + (size_t)j * rb, (const unsigned char *)src + (size_t)j * pb, pb);
    memcpy(h + (size_t)d * rb, &scale, sizeof(scale));
    VkBuf *b = upload(m, h, (size_t)d * rb + 16);
    free(h);
    return b;
}

static VkBuf *upload_proj(VkModel *m, Layer *y, int i, const void *src, int t, int wt, int n, int d,
                          float scale) {
    if (wt == WT_TERN) return upload_tern(m, src, scale, n, d);
    if (wt != WT_TR) return upload_w(m, src, t, wt, n, d);
    y->tr[i] = upload_tr(m, (const TrMatrix *)src, y->tr, i);
    return y->tr[i] ? y->tr[i]->buf : NULL;
}

/* MLA layer l into y (record_mla's weights, Layer's comment): the query (or its LoRA, its
 * norm and q_b), the KV compression, the latent's norm, k_b and v_b as per-head stacks in
 * their expert form, and wo, each in its shader type. 0, or -1 when an upload failed. */
static int upload_mla(VkModel *m, Layer *y, int l, int q5) {
    const TransformerWeights *w = m->w;
    const int dim = m->dim, nq = m->nq, lora = m->mla_lora, rope = m->mla_rope;
    const int nope = m->mla_nope, vd = m->mla_v, ql = m->mla_ql, qw = nope + rope;
    if (ql > 0) {
        y->tqa = map_type(w->mla_wq_a_type[l], q5);
        y->tqn = map_type(w->mla_wq_b_type[l], q5);
        y->mqa = upload_w(m, w->mla_wq_a[l], w->mla_wq_a_type[l], y->tqa, dim, ql);
        y->mqa_n = upload(m, w->mla_q_a_norm[l], (size_t)ql * 4);
        y->mqn = upload_w(m, w->mla_wq_b[l], w->mla_wq_b_type[l], y->tqn, ql, nq * qw);
        if (!y->mqa || !y->mqa_n) return -1;
    } else {
        y->tqn = map_type(w->mla_wq_type[l], q5);
        y->mqn = upload_w(m, w->mla_wq[l], w->mla_wq_type[l], y->tqn, dim, nq * qw);
    }
    y->tml = map_type(w->mla_wkv_a_type[l], q5);
    y->mla_l = upload_w(m, w->mla_wkv_a[l], w->mla_wkv_a_type[l], y->tml, dim, lora + rope);
    y->mla_n = upload(m, w->rms_attn_sub_norm[l], (size_t)lora * 4);
    /* Head h's k_b [lora][nope] and v_b [v][lora] at h x their row bytes (mla_head_stack). */
    y->tkb = mla_stack_type(w->mla_wk_b_type[l]);
    y->tvb = mla_stack_type(w->mla_wv_b_type[l]);
    const size_t kb1 = (size_t)lora * mla_row_bytes(w->mla_wk_b_type[l], nope);
    const size_t vb1 = (size_t)vd * mla_row_bytes(w->mla_wv_b_type[l], lora);
    tn_i8 **hs = (tn_i8 **)malloc(2 * (size_t)nq * sizeof(*hs));
    if (!hs) return -1;
    for (int h = 0; h < nq; h++) {
        hs[h] = w->mla_wk_b[l] + (size_t)h * kb1;
        hs[nq + h] = w->mla_wv_b[l] + (size_t)h * vb1;
    }
    y->mkb = upload_stack(m, hs, y->tkb, nq, nope, lora, &y->skb);
    y->mvb = upload_stack(m, hs + nq, y->tvb, nq, lora, vd, &y->svb);
    free(hs);
    y->to = map_type(w->wo_type[l], q5);
    y->wo = upload_w(m, w->wo[l], w->wo_type[l], y->to, nq * vd, dim);
    m->wt_mask |= 1u << y->tqn | 1u << y->tml | 1u << y->to | (ql > 0 ? 1u << y->tqa : 0u);
    return y->mqn && y->mla_l && y->mla_n && y->mkb && y->mvb && y->wo ? 0 : -1;
}

/* Qwen3.5's Gated DeltaNet layer l into y (y->lin set): the five
 * projections in their shader types and the F32 conv taps, decay, dt bias
 * and gated-norm weights. 0, or -1 when an upload failed. */
static int upload_linear(VkModel *m, Layer *y, int l, int q5) {
    const TransformerWeights *w = m->w;
    const int dim = m->dim;
    int *const ts[5] = { &y->tqkv, &y->tz, &y->ta, &y->tb, &y->tout };
    VkBuf **const bs[5] = { &y->lqkv, &y->lz, &y->la, &y->lb, &y->lout };
    const tn_i8 *src[5] = { w->q35_ssm_qkv[l], w->q35_ssm_gate[l], w->q35_ssm_alpha[l],
                            w->q35_ssm_beta[l], w->q35_ssm_out[l] };
    const int n[5] = { dim, dim, dim, dim, m->vd };
    const int d[5] = { m->conv, m->vd, m->nv, m->nv, dim };
    for (int k = 0; k < 5; k++) {
        const int t = w->q35_ssm_type[k][l];
        *ts[k] = map_type(t, q5);
        *bs[k] = upload_w(m, src[k], t, *ts[k], n[k], d[k]);
        if (!*bs[k]) return -1;
    }
    y->lconv = upload(m, w->q35_ssm_conv1d[l], (size_t)m->conv * (size_t)m->ck * 4);
    y->lssm_a = upload(m, w->q35_ssm_a[l], (size_t)m->nv * 4);
    y->ldtb = upload(m, w->q35_ssm_dt_bias[l], (size_t)m->nv * 4);
    y->lnorm = upload(m, w->q35_ssm_norm[l], (size_t)m->ss * 4);
    return y->lconv && y->lssm_a && y->ldtb && y->lnorm ? 0 : -1;
}

/* LFM2's short-conv layer l into y (y->sc set): in_proj and out_proj in their shader types
 * and the F32 taps. 0, or -1 when an upload failed. */
static int upload_sconv(VkModel *m, Layer *y, int l, int q5) {
    const NemoShortConv *C = &m->w->nemo->layers[l].conv;
    const int dim = m->dim;
    y->tsin = map_type(C->in_type, q5);
    y->tsout = map_type(C->out_type, q5);
    y->sc_in = upload_w(m, C->in_proj, C->in_type, y->tsin, dim, 3 * dim);
    y->sc_out = upload_w(m, C->out_proj, C->out_type, y->tsout, dim, dim);
    y->sc_conv = upload(m, C->conv, (size_t)dim * (size_t)m->sc_k * 4);
    return y->sc_in && y->sc_out && y->sc_conv ? 0 : -1;
}

/* Qwen4's mixers (each layer's attention and FFN mixer, then the head's: norm [hc * dim],
 * down [hc * dim -> lr + hc, the head's lr], up [lr -> hc * dim]) and the n-gram
 * embedding's key and value projections, norms and conv taps, in their shader types (the
 * CUDA module's upload_q4). 0, or -1 when an upload failed. */
static int upload_q4(VkModel *m) {
    const Qwen4Weights *q = m->q4;
    const int nm = 2 * m->n_layers + 1, q5 = vk_q5k_native(m->vk);
    m->mix_down = (VkBuf **)calloc((size_t)nm, sizeof(VkBuf *));
    m->mix_up = (VkBuf **)calloc((size_t)nm, sizeof(VkBuf *));
    m->mix_norm = (VkBuf **)calloc((size_t)nm, sizeof(VkBuf *));
    m->tmix_down = (int *)calloc((size_t)nm, sizeof(int));
    m->tmix_up = (int *)calloc((size_t)nm, sizeof(int));
    if (!m->mix_down || !m->mix_up || !m->mix_norm || !m->tmix_down || !m->tmix_up) return -1;
    for (int i = 0; i < nm; i++) {
        const Qwen4Mixer *x = i == nm - 1 ? &q->head : i % 2 ? &q->ffn[i / 2] : &q->attn[i / 2];
        const int nd = m->lr + (i == nm - 1 ? 0 : m->q4_hc);
        m->tmix_down[i] = map_type(x->down_type, q5);
        m->tmix_up[i] = map_type(x->up_type, q5);
        m->mix_norm[i] = upload(m, x->norm, (size_t)m->wide * 4);
        m->mix_down[i] = upload_w(m, x->down, x->down_type, m->tmix_down[i], m->wide, nd);
        m->mix_up[i] = upload_w(m, x->up, x->up_type, m->tmix_up[i], m->lr, m->wide);
        if (!m->mix_norm[i] || !m->mix_down[i] || !m->mix_up[i]) return -1;
        m->wt_mask |= 1u << m->tmix_down[i] | 1u << m->tmix_up[i];
    }
    /* The indexers of the part's full layers. */
    for (int i = 0; m->qsa_layers > 0 && i < m->n_layers; i++) {
        Layer *y = &m->L[i];
        const Qwen4Indexer *ix = &q->qsa[m->l0 + i];
        if (!y->qsa) continue;
        y->txk = map_type(ix->k_type, q5);
        y->txq = map_type(ix->q_type, q5);
        y->xk = upload_w(m, ix->k_proj, ix->k_type, y->txk, m->dim, m->qsa_d);
        y->xq = upload_w(m, ix->q_proj, ix->q_type, y->txq, m->dim, m->qsa_h * m->qsa_d);
        y->xkn = upload(m, ix->k_norm, (size_t)m->qsa_d * 4);
        y->xqn = upload(m, ix->q_norm, (size_t)m->qsa_d * 4);
        if (!y->xk || !y->xq || !y->xkn || !y->xqn) return -1;
        m->wt_mask |= 1u << y->txk | 1u << y->txq;
    }
    if (m->ple < 0) return 0;
    m->tple_key = map_type(q->key_type, q5);
    m->tple_val = map_type(q->value_type, q5);
    m->ple_key = upload_w(m, q->key, q->key_type, m->tple_key, m->ple_w, m->wide);
    m->ple_val = upload_w(m, q->value, q->value_type, m->tple_val, m->ple_w, m->dim);
    m->wt_mask |= 1u << m->tple_key | 1u << m->tple_val;
    m->ple_nk = upload(m, q->norm_key, (size_t)m->wide * 4);
    m->ple_nq = upload(m, q->norm_query, (size_t)m->wide * 4);
    m->ple_nc = upload(m, q->norm_conv, (size_t)m->wide * 4);
    m->ple_conv = upload(m, q->conv, (size_t)m->wide * (size_t)q->conv_k * 4);
    return m->ple_key && m->ple_val && m->ple_nk && m->ple_nq && m->ple_nc && m->ple_conv ? 0
                                                                                       : -1;
}

static VkBuf *scratch(VkModel *m, size_t bytes) {
    VkBuf *b = vk_buf_new(m->vk, bytes, 0);
    if (b) m->device_bytes += bytes;
    return b;
}

/* Gemma 4 26B-A4B's GPU layer l beside its experts (record_g4_moe): the dense branch's
 * projections in their shader types (y->t1, t2, t3 set), the router's input scale over
 * sqrt(dim), each expert's output scale and the three branch norms. 0, or -1 when an
 * upload failed. */
static int upload_g4_moe(VkModel *m, Layer *y, int l) {
    const TransformerWeights *w = m->w;
    const Gemma4Weights *g = w->g4;
    const int dim = m->dim, hid = y->hid;
    float *rs = (float *)malloc((size_t)dim * sizeof(float));
    if (!rs) return -1;
    const float inv = 1.0f / sqrtf((float)dim);
    for (int i = 0; i < dim; i++) rs[i] = g->router_scale[l][i] * inv;
    y->rsc = upload(m, rs, (size_t)dim * 4);
    free(rs);
    y->w1 = upload_proj(m, y, 4, w->w1[l], w->w1_type[l], y->t1, dim, hid, tscale(w->s1, l));
    y->w2 = upload_proj(m, y, 5, w->w2[l], w->w2_type[l], y->t2, hid, dim, tscale(w->s2, l));
    y->w3 = upload_proj(m, y, 6, w->w3[l], w->w3_type[l], y->t3, dim, hid, tscale(w->s3, l));
    y->esc = upload(m, g->expert_scale[l], (size_t)m->ne * 4);
    y->pre2 = upload(m, g->pre_norm_2[l], (size_t)dim * 4);
    y->pn1 = upload(m, g->post_norm_1[l], (size_t)dim * 4);
    y->pn2 = upload(m, g->post_norm_2[l], (size_t)dim * 4);
    m->g4moe = 1;
    return y->rsc && y->w1 && y->w2 && y->w3 && y->esc && y->pre2 && y->pn1 && y->pn2 ? 0 : -1;
}

/* Classifier as F16 (vocab x dim), from whichever host form the loader kept. */
static VkBuf *upload_cls(VkModel *m) {
    const TransformerWeights *w = m->w;
    size_t n = (size_t)m->vocab * (size_t)m->dim;
    uint16_t *h = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!h) return NULL;
    const uint16_t *bf = w->wcls ? w->wcls : w->token_embedding_table;
    for (size_t i = 0; i < n; i++) {
        float f;
        if (bf) { uint32_t u = (uint32_t)bf[i] << 16; memcpy(&f, &u, 4); }
        else f = w->embd_f32[i];
        h[i] = float_to_half(f);
    }
    VkBuf *b = upload(m, h, n * sizeof(uint16_t));
    free(h);
    return b;
}

void vk_model_free(VkModel *m) {
    if (!m) return;
    VkCtx *c = m->vk;
    for (int l = 0; m->L && l < m->n_layers; l++) {
        Layer *y = &m->L[l];
        VkBuf *bs[] = { y->wq, y->wk, y->wv, y->wo, y->w1, y->w2, y->w3, y->rms_att, y->rms_ffn,
                        y->bq, y->bk, y->bv, y->bo, y->sinks, y->qn, y->kn,
                        y->router, y->e1, y->e2, y->e3, y->rb, y->eb1, y->eb3, y->eb2,
                        y->sub_att, y->sub_ffn, y->post_att, y->post_ffn,
                        y->c_e1, y->c_e3, y->c_e2, y->sh1, y->sh3, y->sh2, y->shg,
                        y->rsc, y->esc, y->pre2, y->pn1, y->pn2,
                        y->lqkv, y->lz, y->la, y->lb, y->lout, y->lconv, y->lssm_a, y->ldtb,
                        y->lnorm, y->xk, y->xq, y->xkn, y->xqn, y->pg, y->pp, y->ppn, y->psb,
                        y->mqn, y->mqp, y->mqa, y->mqa_n, y->mla_l, y->mla_p, y->mla_n, y->mkb,
                        y->mvb, y->sc_in, y->sc_out, y->sc_conv };
        for (size_t i = 0; i < sizeof(bs) / sizeof(*bs); i++) vk_buf_free(c, bs[i]);
        free(y->slot_of);
        free(y->ex_of);
        free(y->on_dev);
        free(y->hits);
        for (int i = 0; i < 7; i++) free(y->tr[i]);   /* their buffers are wq .. w3 */
    }
    free(m->L);
    free(m->tap_rows);
    VkBuf *bs[] = { m->rms_final, m->wcls, m->freq, m->freq_swa, m->kc, m->vc, m->x, m->xb, m->q,
                    m->k, m->v,
                    m->att, m->attn_part, m->rows_part, m->hb, m->hb2, m->logits, m->logits_host,
                    m->hidden_host, m->tap_host,
                    m->meta, m->xq, m->rlog, m->pick, m->wgt, m->eid, m->exr, m->eer, m->eofs,
                    m->etl,
                    m->eh, m->eh2, m->ey, m->xr, m->trh, m->kcs, m->vcs, m->kc_swa, m->vc_swa,
                    m->kcs_swa, m->vcs_swa, m->st_host[0],
                    m->st_host[1], m->st_dev[0], m->st_dev[1], m->c_pick, m->c_wgt, m->xa,
                    m->c_stage, m->shy, m->shl, m->g4a, m->g4b, m->rs, m->cs, m->sqkv, m->sconv,
                    m->sz, m->sbeta, m->salpha, m->score, m->qg, m->rb_snap, m->rb_rec, m->rb_ple,
                    m->scs, m->sbcx, m->sco,
                    m->res, m->xn, m->lo, m->lrb, m->gate, m->inj, m->ple_key, m->ple_val,
                    m->ple_nk, m->ple_nq, m->ple_nc, m->ple_conv, m->ple_hist, m->pemb, m->pkey,
                    m->pval, m->pgv, m->pcn, m->qsa_raw, m->qsa_pool, m->qsa_kr, m->qsa_q,
                    m->qsa_score, m->qsa_sel, m->qsa_nsel, m->g4_mp, m->g4_pn, m->g4_tok,
                    m->g4_ple, m->g4_gate, m->mla_freq, m->mq, m->mqn_s, m->mqa_s, m->mla_in,
                    m->mlat,
                    m->mqr, m->mpick };
    for (size_t i = 0; i < sizeof(bs) / sizeof(*bs); i++) vk_buf_free(c, bs[i]);
    for (int a = 0; a < 8; a++) {
        const int nb = a < 4 ? m->kv_nb : m->kv_nb_swa;
        for (int i = 0; m->kv_more[a] && i < nb - 1; i++) vk_buf_free(c, m->kv_more[a][i]);
        free(m->kv_more[a]);
    }
    vk_buf_free(c, m->kv_tab);
    vk_pipe_free(c, m->p_attn_mla);
    vk_pipe_free(c, m->p_mla_row);
    for (int j = 0; m->mix_down && j <= 2 * m->n_layers; j++) {
        vk_buf_free(c, m->mix_down[j]);
        vk_buf_free(c, m->mix_up[j]);
        vk_buf_free(c, m->mix_norm[j]);
    }
    free(m->mix_down);
    free(m->mix_up);
    free(m->mix_norm);
    free(m->tmix_down);
    free(m->tmix_up);
    free(m->q4_tok);
    free(m->rb_tok);
    vk_pipe_free(c, m->p_hc_norm);
    vk_pipe_free(c, m->p_hc_elem);
    vk_pipe_free(c, m->p_ple_gate);
    vk_pipe_free(c, m->p_ple_conv);
    vk_pipe_free(c, m->p_qsa_store);
    vk_pipe_free(c, m->p_qsa_pick);
    vk_pipe_free(c, m->p_attn_sel);
    free(m->st_lay);
    free(m->c_hpick);
    free(m->c_hwgt);
    VkPipe *ps[] = { m->p_matvec, m->p_matmul, m->p_matmul_cm, m->p_matmul_cm_s, m->p_rms, m->p_rope, m->p_kv, m->p_attn, m->p_attn_gqa, m->p_attn_reduce, m->p_silu, m->p_add, m->p_quant, m->p_attn_rows, m->p_qk_norm,
                     m->p_attn_s, m->p_attn_gqa_s, m->p_scale,
                     m->p_moe_route, m->p_moe_sort, m->p_moe_mm, m->p_moe_combine, m->p_moe_mv,
                     m->p_moe_bias, m->p_tr_rht, m->p_tr_mv, m->p_tr_dq, m->p_matmul_q8,
                     m->p_rms_q8, m->p_matmul_kq_cm[0], m->p_matmul_kq_cm[1],
                     m->p_matmul_kq_cm[2], m->p_matmul_kq_cm[3], m->p_q35_conv,
                     m->p_q35_delta, m->p_q35_gate, m->p_lora_a, m->p_lora_b,
                     m->p_steer };
    for (size_t i = 0; i < sizeof(ps) / sizeof(*ps); i++) vk_pipe_free(c, ps[i]);
    for (int k = 0; m->lora_dev && k < m->n_slots; k++) vk_buf_free(c, m->lora_dev[k].buf);
    for (int k = 0; k < m->n_steer_dev; k++) vk_buf_free(c, m->steer_dev[k].buf);
    free(m->lora_dev);
    free(m->steer_dev);
    VkBuf *ex[] = { m->ex_tab, m->ex_row, m->ex_steer, m->ex_t };
    for (size_t i = 0; i < sizeof(ex) / sizeof(*ex); i++) vk_buf_free(c, ex[i]);
    for (int i = 0; i < MVQ_N; i++) vk_pipe_free(c, m->p_matvec_q8[i]);
    for (int i = 0; i < MVQ_N; i++) vk_pipe_free(c, m->p_matvec_kq[i]);
    for (int i = 0; i < MVQ_N; i++) vk_pipe_free(c, m->p_matvec_kq5[i]);
    free(m->rb_p0);
    free(m);
}

#define FAIL(msg) do { fail_msg(vk, err, err_cap, msg); vk_model_free(m); return NULL; } while (0)

/* The KV cache's elements for a request of kind (VK_KV_DEFAULT: F16,
 * 2026-11-15, since attention at 16 rows reads all of it every step and
 * F32 doubles those bytes). DAVROS_VK_KV=f32|f16|q8 overrides either, for
 * the tests. Q8 needs head widths that are multiples of 32 (one scale per
 * 32 elements) and keeps F16 otherwise. */
static int kv_kind(int kind, int hd) {
    const char *kt = getenv("DAVROS_VK_KV");
    if (kt && strcmp(kt, "f32") == 0) kind = VK_KV_F32;
    else if (kt && strcmp(kt, "f16") == 0) kind = VK_KV_F16;
    else if (kt && strcmp(kt, "q8") == 0) kind = VK_KV_Q8;
    if (kind == VK_KV_DEFAULT || (kind == VK_KV_Q8 && hd % 32)) kind = VK_KV_F16;
    return kind;
}

/* Bytes of KV one element costs, its scale's share included, in units of
 * 1/16 byte: F32 64, F16 32, Q8 17 (a byte, and 2 bytes per 32). */
static size_t kv_sixteenths(int kvt) {
    return kvt == VK_KV_F32 ? 64 : kvt == VK_KV_F16 ? 32 : 17;
}

/* attn_rows split-K's threshold, chunk and workgroup bound for a new
 * model (each model's own): 1024, 512 and 512, or DAVROS_VK_ROWS_SPLIT's
 * "ctx,chunk" (tests; chunks in whole tiles of attn_rows' TK). 1 when
 * DAVROS_VK_ROWS_SPLIT=0 turns the split off. vk_model_fixed_bytes reads
 * it too, so a part's count has the rows_part buffer exactly when the
 * part makes it. */
static int rows_split_conf(int *ctx, int *chunk, int *wgs) {
    const char *rs = getenv("DAVROS_VK_ROWS_SPLIT");
    int c0 = 0, c1 = 0;
    *ctx = 1024; *chunk = 512; *wgs = 512;
    if (rs && sscanf(rs, "%d,%d", &c0, &c1) == 2 && c0 > 0 && c1 >= 32 && c1 % 32 == 0) {
        *ctx = c0;
        *chunk = c1;
        *wgs = 1 << 30;
    }
    return rs && rs[0] == '0';
}

/* The attention kernel a part takes at create: GQA when the caller asks
 * for it (DvPartSpec.attention, --gpu-attention gqa) or DAVROS_VK_ATTN=gqa
 * does, and the model has at most ATTN_GQA_MAXG query heads per KV head;
 * else head. vk_model_create_split and vk_model_fixed_bytes both ask it,
 * so the count holds the partials create makes. */
static int attn_at_create(int attn, int nq, int nk) {
    const char *ak = getenv("DAVROS_VK_ATTN");
    int want = attn == VK_ATTN_GQA || (ak && strcmp(ak, "gqa") == 0);
    return want && nk > 0 && nq / nk <= ATTN_GQA_MAXG ? VK_ATTN_GQA : VK_ATTN_HEAD;
}

/* Whether any MoE layer of [l0, l1) keeps its experts on the GPU (the
 * MoE pipelines and scratch are made only then). */
static int gpu_experts(const VkModel *m, int l0, int l1) {
    for (int l = l0; m->ne > 0 && l < l1; l++)
        if (!host_layer(m->host ? m->host->layers : NULL, l)) return 1;
    return 0;
}

/* A model's number for its command-cache keys (VkModel.gen): a fresh one at
 * create and whenever its recordings change (vk_model_set_taps), so a key of
 * another model, or of this one before, never matches. */
static uint32_t vk_model_gen_next(void) {
    static atomic_uint gens;
    return atomic_fetch_add(&gens, 1) + 1;
}

VkModel *vk_model_create(VkCtx *vk, const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                         int n_slots, int max_seq, int max_rows, char *err, size_t err_cap) {
    return vk_model_create_range(vk, cfg, w, mc, 0, cfg ? cfg->n_layers : 0, n_slots, max_seq, max_rows,
                                 VK_KV_DEFAULT, err, err_cap);
}

VkModel *vk_model_create_range(VkCtx *vk, const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                               int l0, int l1, int n_slots, int max_seq, int max_rows, int kv,
                               char *err, size_t err_cap) {
    return vk_model_create_split(vk, cfg, w, mc, l0, l1, n_slots, max_seq, max_rows, kv,
                                 VK_ATTN_HEAD, 0, NULL, err, err_cap);
}

/* The candidate shapes {LOCAL, WM, WN, TM, TN, KB} for Q4_K's prompt matmul (2026-12-03, row
 * 5-122), all of Q8CM_SHAPE's 128 x 64 tile (mm() dispatches every K-quant matmul on its grid):
 * KQCM_SHAPE's (the best on an RTX 3070 Ti) first. On a T4 (SmolLM2-1.7B Q4_K_M, a 512-row
 * step's Q4_K matmuls) they took 114.9, 95.0 and 98.7 ms; on an RTX 3070 Ti 4,2,2,2,2 took 71
 * against 60 for the first. */
static const uint32_t KQ_PROBE_SHAPES[][6] = {
    { 256, 4, 2, 2, 2, 4 }, { 256, 4, 2, 2, 2, 2 }, { 128, 4, 1, 2, 4, 2 } };

/* GPU ns a dispatch of p on pp over gx x gy workgroups, four dispatches in one submit timed on
 * the GPU's clock (the submit's timestamps, vk_busy: a host-side time had a floor of about 2.5 ms
 * on an RTX 3070 Ti that hid every shape's difference); 0 when it could not be timed. */
static double kq_once(VkModel *m, const VkPipe *pp, const PMatmul *p, uint32_t gx, uint32_t gy) {
    unsigned long long b0, b1, n0, n1;
    if (vk_begin(m->vk) != 0) return 0;
    vk_busy(m->vk, &b0, &n0);
    for (int i = 0; i < 4; i++) {
        vk_dispatch(m->vk, pp, p, gx, gy, 1);
        vk_barrier(m->vk);
    }
    if (vk_submit_wait(m->vk) != 0) return 0;
    vk_busy(m->vk, &b1, &n1);
    return n1 == n0 + 1 ? (double)(b1 - b0) / 4 : 0;   /* 0: no timestamps on this queue */
}

/* qsort's order for doubles. */
static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

/* The load-time probes' clock: each of the nc (at most KQ_MAXC) pipelines pp[c] (NULL ones
 * skipped) runs the dispatch p, and best[c] gets its GPU ns a dispatch, 0 where it could not be
 * timed. A laptop part's clock still steps up while the model loads, several times within one
 * probe (an RTX 3070 Ti, 2026-12-05: one Q6_K dispatch 2.7, then 1.7, 1.2 and 0.8 ms over 24
 * rounds), so a candidate's best round can come from a faster clock than its rival's, and a
 * best-of-rounds pick flipped between loads. Instead each round times every candidate in turn
 * (the order reversed every other round), and best[c] is the median over the rounds after
 * KQ_WARM of c's time over the first candidate's in the same round, times the first candidate's
 * fastest round: a step inside one round moves only that round's ratios. */
enum { KQ_ROUNDS = 16, KQ_WARM = 3, KQ_MAXC = 8 };
/* kq_time times nothing past KQ_MAXC candidates, so kq_shape_probe's (each shape in both
 * epilogue forms) must fit; C99 has no static_assert: a negative array size fails the build. */
typedef char kq_maxc_check[2 * sizeof(KQ_PROBE_SHAPES) / sizeof(KQ_PROBE_SHAPES[0]) <= KQ_MAXC
                           ? 1 : -1];
static void kq_time(VkModel *m, VkPipe *const *pp, int nc, const PMatmul *p, uint32_t gx,
                    uint32_t gy, double *best) {
    double t[KQ_ROUNDS][KQ_MAXC], r[KQ_ROUNDS];
    int ref = -1, nr = 0;
    for (int c = 0; c < nc; c++) {
        best[c] = 0;
        if (ref < 0 && pp[c]) ref = c;
    }
    if (ref < 0 || nc > KQ_MAXC) return;
    for (int k = 0; k < KQ_ROUNDS; k++) {
        int ok = 1;
        for (int i = 0; i < nc; i++) {
            int c = k % 2 ? nc - 1 - i : i;
            t[nr][c] = pp[c] ? kq_once(m, pp[c], p, gx, gy) : 0;
            if (pp[c] && t[nr][c] <= 0) ok = 0;
        }
        if (ok && k >= KQ_WARM) nr++;
    }
    if (nr == 0) return;
    double fast = t[0][ref];
    for (int k = 1; k < nr; k++)
        if (t[k][ref] < fast) fast = t[k][ref];
    for (int c = 0; c < nc; c++) {
        if (!pp[c]) continue;
        for (int k = 0; k < nr; k++) r[k] = t[k][c] / t[k][ref];
        qsort(r, (size_t)nr, sizeof(double), cmp_dbl);
        best[c] = fast * (nr % 2 ? r[nr / 2] : (r[nr / 2 - 1] + r[nr / 2]) / 2);
    }
}

/* The prompt matmul of K-quant type wt (Q4_K or Q5_K) in each of KQ_PROBE_SHAPES that fits in
 * shared memory, timed on the part's first projection of that type (q, k, v, o, gate, down, up
 * in turn: llama.cpp's Q4_K_S and Q4_K_M keep Q5_K or Q6_K in v and down alone) at the largest
 * step it takes (max_rows, at most 512) on the step's own scratch (contents do not change the
 * time), by kq_time; the fastest becomes p_matmul_kq_cm[slot] for the part's lifetime, and
 * kq_probed[] records the projection. Every shape gives a row the same bits
 * whatever the step's other rows, so one shape for every step keeps steps batch invariant.
 * Keeps the shape it has when anything fails. Prints one line. A few ms at load. */
static void kq_shape_probe(VkModel *m, int wt, int slot, const char *tn) {
    VkBuf *w = NULL, *out = NULL;
    int n = 0, d = 0, at = -1;
    for (int l = 0; l < m->n_layers && !w; l++) {
        const Layer *y = &m->L[l];
        const int ffn = !y->moe || y->rsc;   /* Gemma 4: the dense branch */
        const struct { VkBuf *w; int t, n, d; VkBuf *out; } pr[7] = {
            { y->wq, y->tq, m->dim, y->qd, m->q }, { y->wk, y->tk, m->dim, y->kvd, m->k },
            { y->wv, y->tv, m->dim, y->kvd, m->v }, { y->wo, y->to, y->qd, m->dim, m->xb },
            { ffn ? y->w1 : NULL, y->t1, m->dim, y->hid, m->hb },
            { ffn ? y->w2 : NULL, y->t2, y->hid, m->dim, m->xb },
            { ffn ? y->w3 : NULL, y->t3, m->dim, y->hid, m->hb2 } };
        for (int i = 0; i < 7 && !w; i++)
            if (pr[i].w && pr[i].t == wt) {
                w = pr[i].w; out = pr[i].out; n = pr[i].n; d = pr[i].d; at = l * 7 + i;
            }
    }
    int rows = m->max_rows < 512 ? m->max_rows : 512;
    if (!w || rows <= m->mv_rows_q8) return;
    m->kq_probed[wt == WT_Q5K] = at;
    /* Candidates: each shape that fits, with the device's epilogue (kq_epi); under EPI 1 each
     * also with the integer dots read through the bias and converted (EPI_BIAS 1, 0): nv of
     * them a shape. The two give the same bits (matmul_kq_cm.comp, EPI_BIAS), so the pick
     * changes speed only. Q6_K's pipelines keep EPI_BIAS 1: this times Q4_K alone. */
    enum { NS = sizeof(KQ_PROBE_SHAPES) / sizeof(KQ_PROBE_SHAPES[0]) };
    const int nv = m->kq_epi ? 2 : 1, nc = NS * nv;
    VkPipe *pp[2 * NS] = { NULL };
    double best[2 * NS];
    int pick = -1;
    PMatmul p = { vk_buf_addr(w), vk_buf_addr(m->xq), vk_buf_addr(out), (uint32_t)n, (uint32_t)d,
                  (uint32_t)rows, (uint32_t)wt, 0, 0 };
    uint32_t gx = ((uint32_t)d + m->q8mm_bm - 1) / m->q8mm_bm;
    uint32_t gy = ((uint32_t)rows + m->q8mm_bn - 1) / m->q8mm_bn;
    for (int c = 0; c < nc; c++) {
        const uint32_t *ks = KQ_PROBE_SHAPES[c / nv];
        const int cs = kq_cs_alias((uint32_t)wt);
        if (kq_shared_bytes(ks, (uint32_t)wt, cs) > vk_shared_bytes(m->vk)) continue;
        const uint32_t spec[10] = { ks[0], ks[1], ks[2], ks[3], ks[4], ks[5], (uint32_t)wt,
                                    m->kq_epi, c % nv == 0, (uint32_t)cs };
        pp[c] = vk_pipe_new(m->vk, VKS_MATMUL_KQ_CM, VKS_MATMUL_KQ_CM_LEN, 48, spec, 10);
    }
    kq_time(m, pp, nc, &p, gx, gy, best);
    for (int c = 0; c < nc; c++)
        if (best[c] > 0 && (pick < 0 || best[c] < best[pick])) pick = c;
    if (pick >= 0) {
        vk_pipe_free(m->vk, m->p_matmul_kq_cm[slot]);
        m->p_matmul_kq_cm[slot] = pp[pick];
        vk_pipe_set_name(pp[pick], tn);
        pp[pick] = NULL;
    }
    char line[384];
    int len = snprintf(line, sizeof(line), "[GPU] %s prompt shape, ms for %d rows:",
                       wt == WT_Q5K ? "Q5_K" : "Q4_K", rows);
    for (int c = 0; c < nc; c++) {
        const uint32_t *ks = KQ_PROBE_SHAPES[c / nv];
        if (len > 0 && (size_t)len < sizeof(line) && best[c] > 0)
            len += snprintf(line + len, sizeof(line) - (size_t)len, " %u,%u,%u,%u,%u%s %.2f",
                            ks[1], ks[2], ks[3], ks[4], ks[5],
                            nv == 1 ? "" : c % nv == 0 ? "/bias" : "/i2f", best[c] * 1e-6);
        vk_pipe_free(m->vk, pp[c]);
    }
    if (pick >= 0) {
        const uint32_t *ks = KQ_PROBE_SHAPES[pick / nv];
        fprintf(stderr, "%s; takes %u,%u,%u,%u,%u%s\n", line, ks[1], ks[2], ks[3], ks[4], ks[5],
                nv == 1 ? "" : pick % nv == 0 ? "/bias" : "/i2f");
    }
}

/* Q6_K's wide pipeline (p_matmul_kq_cm[2], built with CS_ALIAS 0) against the same pipeline with
 * the output staged in the input rows' quants (CS_ALIAS 1), timed by kq_time on the part's
 * largest Q6_K projection that takes the wide pipeline at the largest step (max_rows, at most
 * 512), where most of its time goes, on the step's own scratch; the faster becomes
 * p_matmul_kq_cm[2] for the part's lifetime. Staging
 * in Aq frees shared memory for more workgroups an SM, which wins or loses by device and by grid
 * (2026-12-05, 512-row steps: Mistral-7B 90 -> 75 ms on a T4, SmolLM2-1.7B 13.5 -> 20.2 ms on an
 * RTX 3070 Ti), so no fixed rule serves both. The two forms give the same bits (test_vk_ops), so
 * the pick changes speed only and depends on the device, the shape and the step, never on free
 * memory. Keeps CS_ALIAS 0 when anything fails. Prints one line. */
static void kq_cs_probe(VkModel *m) {
    int rows = m->max_rows < 512 ? m->max_rows : 512;
    if (!m->p_matmul_kq_cm[2] || rows <= m->mv_rows_q8) return;
    const uint32_t gy = ((uint32_t)rows + m->q8mm_bn - 1) / m->q8mm_bn;
    /* The part's dense projections, with their widths and output scratch. */
    PMatmul p = { 0 };
    for (int l = 0; l < m->n_layers; l++) {
        const Layer *y = &m->L[l];
        const int ffn = !y->moe || y->rsc;   /* Gemma 4: the dense branch */
        const struct { VkBuf *w; int t, n, d; VkBuf *out; } pr[7] = {
            { y->wq, y->tq, m->dim, y->qd, m->q }, { y->wk, y->tk, m->dim, y->kvd, m->k },
            { y->wv, y->tv, m->dim, y->kvd, m->v }, { y->wo, y->to, y->qd, m->dim, m->xb },
            { ffn ? y->w1 : NULL, y->t1, m->dim, y->hid, m->hb },
            { ffn ? y->w2 : NULL, y->t2, y->hid, m->dim, m->xb },
            { ffn ? y->w3 : NULL, y->t3, m->dim, y->hid, m->hb2 } };
        for (int i = 0; i < 7; i++) {
            uint32_t gx = ((uint32_t)pr[i].d + m->q8mm_bm - 1) / m->q8mm_bm;
            if (!pr[i].w || pr[i].t != WT_Q6K || gx * gy < KQ_WIDE_WGS ||
                (uint64_t)pr[i].n * (uint32_t)pr[i].d <= (uint64_t)p.n * p.d)
                continue;
            p = (PMatmul){ vk_buf_addr(pr[i].w), vk_buf_addr(m->xq), vk_buf_addr(pr[i].out),
                           (uint32_t)pr[i].n, (uint32_t)pr[i].d, (uint32_t)rows,
                           (uint32_t)WT_Q6K, 0, 0 };
        }
    }
    const uint32_t *ks = KQCM_SHAPE[2];
    if (!p.w || kq_shared_bytes(ks, WT_Q6K, 1) > vk_shared_bytes(m->vk)) return;
    const uint32_t spec[10] = { ks[0], ks[1], ks[2], ks[3], ks[4], ks[5], WT_Q6K, m->kq_epi, 1,
                                1 };
    VkPipe *pp[2] = { m->p_matmul_kq_cm[2],
                      vk_pipe_new(m->vk, VKS_MATMUL_KQ_CM, VKS_MATMUL_KQ_CM_LEN, 48, spec, 10) };
    double best[2];
    const uint32_t gx = (p.d + m->q8mm_bm - 1) / m->q8mm_bm;
    kq_time(m, pp, 2, &p, gx, gy, best);
    const int aq = pp[1] && best[0] > 0 && best[1] > 0 && best[1] < best[0];
    if (aq) {
        m->p_matmul_kq_cm[2] = pp[1];
        vk_pipe_set_name(pp[1], "matmul_kq_cm_q6w");
        pp[1] = pp[0];
    }
    vk_pipe_free(m->vk, pp[1]);
    fprintf(stderr, "[GPU] Q6_K wide staging, ms for %d rows of %u x %u: own %.2f, aq %.2f; "
            "takes %s\n", rows, p.n, p.d, best[0] * 1e-6, best[1] * 1e-6, aq ? "aq" : "own");
}

/* The bytes one KV block takes in the KV's code arrays (K, and V the same): every layer's
 * heads for VK_KV_BS positions (m->pos_elems and m->kvt set). Its scales, when 8-bit, are
 * a sixteenth of the codes' count in bytes. */
static size_t kv_block_bytes(const VkModel *m) {
    const size_t es = m->kvt == VK_KV_F32 ? 4 : m->kvt == VK_KV_F16 ? 2 : 1;
    return (size_t)m->pos_elems * VK_KV_BS * es;
}

/* The same for a sliding block (VkModel.swa; 0 without). */
static size_t kv_block_bytes_swa(const VkModel *m) {
    const size_t es = m->kvt == VK_KV_F32 ? 4 : m->kvt == VK_KV_F16 ? 2 : 1;
    return m->swa ? (size_t)m->pos_elems_swa * VK_KV_BS * es : 0;
}

/* vk_model_create_split's failure message: msg, and when a buffer could not be made past a
 * limit (vk_buf_too_big), its size and that limit: refused past the hard one (maxBufferSize),
 * or failed by the driver past the advisory one (maxMemoryAllocationSize, then the likely
 * reason), since free memory is then not what failed. */
static void fail_msg(VkCtx *vk, char *err, size_t err_cap, const char *msg) {
    int hard = 0;
    const size_t big = vk_buf_too_big(vk, &hard);
    const char *why = NULL;
    const size_t lim = hard ? vk_max_buffer_hard(vk, &why) : vk_max_buffer(vk, &why);
    if (!err || !err_cap) return;
    if (big && hard)
        snprintf(err, err_cap, "%s: a buffer of %.2f GiB passes the device's largest buffer (%s, "
                 "%.2f GiB)", msg, (double)big / 1073741824.0, why, (double)lim / 1073741824.0);
    else if (big)
        snprintf(err, err_cap, "%s: the driver could not make a buffer of %.2f GiB, past the "
                 "largest allocation it promises (%s, %.2f GiB)", msg,
                 (double)big / 1073741824.0, why, (double)lim / 1073741824.0);
    else
        snprintf(err, err_cap, "%s", msg);
}

/* How the KV's n_kv_blocks blocks lie in buffers (VkModel.kv_nb): one buffer when it fits
 * vk_max_buffer, else buffers of the most blocks one holds, rounded down to a power of two
 * so the shaders find a block's buffer by a shift. The buffers themselves are made after
 * the pipelines (kv_alloc). 0, or -1 (*why and *lim the limit) when not even one block
 * fits a buffer. The KV splits at the advisory limit (maxMemoryAllocationSize), though
 * vk_buf_new would ask the driver for a larger buffer: a split gives the same bits and
 * costs nothing, so the KV never depends on a driver's goodwill. Other buffers do not
 * split, so they are asked for (and refused only past maxBufferSize). */
static int kv_split(VkModel *m, VkCtx *vk, const char **why, size_t *lim_out) {
    const size_t lim = vk_max_buffer(vk, why), bf = kv_block_bytes(m), bs = kv_block_bytes_swa(m);
    /* Sliding blocks (VkModel.swa) take the same shift, from the larger block of the two. */
    const size_t blk = bf > bs ? bf : bs;
    *lim_out = lim;
    m->kv_nb = m->kv_nb_swa = 1;
    m->kv_spb = m->n_kv_blocks > m->n_kv_blocks_swa ? m->n_kv_blocks : m->n_kv_blocks_swa;
    m->kv_shift = 0;
    if (blk == 0 ||
        ((size_t)m->n_kv_blocks * bf <= lim && (size_t)m->n_kv_blocks_swa * bs <= lim))
        return 0;
    if (blk > lim) return -1;
    int shift = 0;
    while (shift < 30 && ((size_t)2 << shift) * blk <= lim) shift++;
    m->kv_shift = shift;
    m->kv_spb = 1 << shift;
    m->kv_nb = (m->n_kv_blocks + m->kv_spb - 1) / m->kv_spb;
    m->kv_nb_swa = (m->n_kv_blocks_swa + m->kv_spb - 1) / m->kv_spb;
    if (m->kv_nb_swa < 1) m->kv_nb_swa = 1;
    return 0;
}

/* Buffer i of KV array a (0 K, 1 V, 2 K scales, 3 V scales, 4 to 7 the sliding blocks';
 * VkModel.kv_nb), or NULL. */
static VkBuf *kv_buf_at(const VkModel *m, int a, int i) {
    VkBuf *const first[8] = { m->kc, m->vc, m->kcs, m->vcs,
                              m->kc_swa, m->vc_swa, m->kcs_swa, m->vcs_swa };
    if (i == 0) return first[a];
    return m->kv_more[a] ? m->kv_more[a][i - 1] : NULL;
}

/* Whether the KV is in several buffers (kv_split): either kind's arrays. The shift alone does
 * not say so: a limit that holds one block but not two gives buffers of one block, shift 0. */
static int kv_split_on(const VkModel *m) { return m->kv_nb > 1 || m->kv_nb_swa > 1; }

/* What the KV shaders take for array a: the buffer's address when the KV is one buffer,
 * else the address of its buffers' addresses (kv_tab's row a). An array the cache does not
 * have (V with MLA, the scales unless 8-bit) is 0 as one buffer and a row of zeros as
 * several: never a table at address 0, which llvmpipe reads even where the shader tests the
 * argument first (kv_store.comp's vc). */
static uint64_t kv_arg(const VkModel *m, int a) {
    if (!kv_split_on(m)) return vk_buf_addr(kv_buf_at(m, a, 0));
    return vk_buf_addr(m->kv_tab) + (uint64_t)a * (uint64_t)m->kv_tab_w * 8u;
}

/* Makes the KV's buffers as kv_split laid them out: per array, kv_nb buffers of kv_spb
 * blocks (the last holds the rest), and with several, kv_tab. 0, or -1 when a buffer
 * could not be made. */
static int kv_alloc(VkModel *m) {
    const int q8 = m->kvt == VK_KV_Q8;
    VkBuf **dst[8] = { &m->kc, &m->vc, &m->kcs, &m->vcs,
                       &m->kc_swa, &m->vc_swa, &m->kcs_swa, &m->vcs_swa };
    for (int a = 0; a < 8; a++) {
        const int kind = a >= 4, k = a % 4;
        if ((kind && !m->swa) || (k == 1 && m->mla) || (k >= 2 && !q8)) continue;
        const size_t blk = kind ? kv_block_bytes_swa(m) : kv_block_bytes(m);
        const size_t per = k < 2 ? blk : blk / 16;   /* MLA's one row is K */
        const int nb = kind ? m->kv_nb_swa : m->kv_nb;
        const int all = kind ? m->n_kv_blocks_swa : m->n_kv_blocks;
        if (nb > 1 && !(m->kv_more[a] = (VkBuf **)calloc((size_t)nb - 1, sizeof(VkBuf *))))
            return -1;
        for (int i = 0; i < nb; i++) {
            const int n = i < nb - 1 ? m->kv_spb : all - i * m->kv_spb;
            VkBuf *b = scratch(m, (size_t)n * per);
            if (!b) return -1;
            if (i == 0) *dst[a] = b;
            else m->kv_more[a][i - 1] = b;
        }
    }
    if (!kv_split_on(m)) return 0;
    const int w = m->kv_nb > m->kv_nb_swa ? m->kv_nb : m->kv_nb_swa;
    m->kv_tab_w = w;
    uint64_t *tab = (uint64_t *)calloc((size_t)8 * (size_t)w, sizeof(uint64_t));
    if (!tab) return -1;
    for (int a = 0; a < 8; a++)
        for (int i = 0; i < (a < 4 ? m->kv_nb : m->kv_nb_swa); i++)
            tab[(size_t)a * (size_t)w + (size_t)i] = kv_buf_at(m, a, i)
                                                         ? vk_buf_addr(kv_buf_at(m, a, i)) : 0;
    m->kv_tab = upload(m, tab, (size_t)8 * (size_t)w * sizeof(uint64_t));
    free(tab);
    return m->kv_tab ? 0 : -1;
}

/* Buffer and byte offset of block blk's first byte in KV array a (kv_buf_at). */
static VkBuf *kv_block_at(const VkModel *m, int a, int blk, size_t per, size_t *off) {
    *off = (size_t)(blk % m->kv_spb) * per;
    return kv_buf_at(m, a, blk / m->kv_spb);
}

VkModel *vk_model_create_split(VkCtx *vk, const Config *cfg, const TransformerWeights *w,
                               const MoEConfig *mc, int l0, int l1, int n_slots, int max_seq,
                               int max_rows, int kv, int attn, int kv_blocks,
                               const DvHostFfn *host, char *err, size_t err_cap) {
    const int kb[2] = { kv_blocks, 0 };
    return vk_model_create_swa(vk, cfg, w, mc, l0, l1, n_slots, max_seq, max_rows, kv, attn, kb,
                               host, err, err_cap);
}

VkModel *vk_model_create_swa(VkCtx *vk, const Config *cfg, const TransformerWeights *w,
                             const MoEConfig *mc, int l0, int l1, int n_slots, int max_seq,
                             int max_rows, int kv, int attn, const int kv_blocks[2],
                             const DvHostFfn *host, char *err, size_t err_cap) {
    if (!vk || !cfg || !w || l0 < 0 || l0 >= l1 || l1 > cfg->n_layers ||
        (host && (!host->layers || !host->run))) {
        if (err && err_cap) snprintf(err, err_cap, "bad layer range %d-%d", l0, l1 - 1);
        return NULL;
    }
    /* A caller that lost the MoEConfig (a DvPartSpec built without .mc)
     * would size Qwen3's heads as dim/n_heads and skip the experts. */
    if (!mc && (w->moe_gate_w || w->nemo ||
                (w->qwen3moe_attn_q_norm && w->qwen3moe_attn_q_norm[l0]))) {
        if (err && err_cap) snprintf(err, err_cap, "this model needs its MoEConfig (DvPartSpec.mc)");
        return NULL;
    }
    const char *why = host ? vk_model_supported_split(cfg, w, mc, host->layers) : NULL;
    if (!why && w->q4 && (l0 != 0 || l1 != cfg->n_layers))
        why = "a Qwen4 part holds every layer (the hc streams and the n-gram embedding do not "
              "cross parts yet)";
    /* As the CPU's parts (cpu_backend.c's wide_range_why): Gemma 4's per-layer embeddings come
     * from the tokens, and a shared-KV layer reads a layer of its own part. */
    if (!why && cfg->ple_dim > 0 && l0 != 0)
        why = "Gemma 4's per-layer embeddings come from the tokens: its GPU part starts at layer 0";
    for (int l = l0; !why && l < l1; l++)
        if (config_kv_source(cfg, l) < l0)
            why = "a layer of the range reads the KV of a layer before it (Gemma 4's shared KV)";
    if (why) {
        if (err && err_cap) snprintf(err, err_cap, "%s", why);
        return NULL;
    }
    VkModel *m = (VkModel *)calloc(1, sizeof(*m));
    if (!m) return NULL;
    (void)vk_buf_too_big(vk, NULL);   /* fail_msg names this part's refusals only */
    m->vk = vk; m->cfg = cfg; m->w = w; m->host = host;
    m->n_slots = n_slots; m->max_seq = max_seq; m->max_rows = max_rows;
    m->max_blocks = (max_seq + VK_KV_BS - 1) / VK_KV_BS;
    m->paged = kv_blocks[0] > 0;
    m->n_kv_blocks = m->paged ? kv_blocks[0] : n_slots * m->max_blocks;
    m->dim = cfg->dim; m->hidden = cfg->hidden_dim; m->nq = cfg->n_heads; m->nk = cfg->n_kv_heads;
    m->hd = head_width(cfg, mc); m->kv_dim = m->hd * m->nk; m->vocab = cfg->vocab_size;
    m->qd = m->nq * m->hd;
    /* Per-layer shapes (Gemma 4): the scratch takes the widest layer's head width and KV
     * heads, and a slot position the sum of every layer's KV (part_shape). */
    const PartShape ps = part_shape(cfg, mc, l0, l1);
    m->hd = ps.hd; m->nk = ps.nk; m->kv_dim = ps.kvd; m->pos_elems = (int)ps.pos_elems;
    m->qd = m->nq * m->hd;
    /* Sliding blocks when the host asks for them and the part has both kinds of layer: the
     * full blocks then hold the other layers' elements only. */
    m->swa = m->paged && kv_blocks[1] > 0 && !(mc && mc->has_mla) && ps.pos_elems_swa > 0 &&
             ps.pos_elems_swa < ps.pos_elems;
    if (m->swa) {
        m->n_kv_blocks_swa = kv_blocks[1];
        m->pos_elems_swa = (int)ps.pos_elems_swa;
        m->pos_elems -= m->pos_elems_swa;
    }
    if (mc && mc->has_linear_attn) {
        m->q35 = mc->q35_block_heads ? 2 : 1;
        m->nkh = mc->ssm_group_count; m->nv = mc->ssm_time_step_rank;
        m->ss = mc->ssm_state_size; m->ck = mc->ssm_conv_kernel;
        m->vd = mc->ssm_inner_size; m->conv = 2 * m->nkh * m->ss + m->vd;
        for (int l = l0; l < l1; l++) m->n_lin += q35_lin(mc, l);
    }
    for (int l = l0; mc && mc->sconv_layers && l < l1; l++) m->n_sc += moe_layer_is_sconv(mc, l);
    if (m->n_sc > 0) m->sc_k = w->nemo->conv_len;
    if (mc && mc->has_mla) {
        m->mla = 1;
        m->mla_lora = mc->kv_lora_rank; m->mla_rope = mc->qk_rope_head_dim;
        m->mla_nope = mc->qk_nope_head_dim; m->mla_v = mc->v_head_dim;
        m->mla_ql = mc->q_lora_rank > 0 ? mc->q_lora_rank : 0;
        m->mla_scale = mla_kq_scale(cfg, mc);
    }
    m->ple = -1;
    if (w->q4) {
        m->q4 = w->q4;
        m->q4_hc = w->q4->hc; m->lr = w->q4->low_rank; m->wide = m->q4_hc * m->dim;
        m->ple = w->q4->ple_layer;   /* a Qwen4 part holds every layer (q4_supported) */
        m->ple_w = m->ple >= 0 ? w->q4->n_heads * w->q4->row_dim : 0;
        for (int l = l0; w->q4->qsa && mc->qsa_ratio > 0 && l < l1; l++)
            m->qsa_layers += !q35_lin(mc, l);
        if (m->qsa_layers > 0) {
            m->qsa_d = mc->qsa_dim; m->qsa_h = mc->qsa_heads; m->qsa_ratio = mc->qsa_ratio;
            m->qsa_top = mc->qsa_top_k / mc->qsa_ratio;
            m->qsa_stride = mc->qsa_top_k + mc->qsa_ratio - 1;
            m->qsa_rot = mc->attn_rope_dim;
        }
    }
    if (mc && mc->is_moe) {
        m->ne = mc->num_experts;
        m->top_k = mc->num_experts_per_tok;
        m->ehid = mc->expert_hidden_dim;
        m->gating = mc->expert_gating_func == MOE_GATING_SIGMOID ? 1
                    : mc->expert_gating_func == MOE_GATING_SOFTMAX_WEIGHT ? 2 : 0;
        m->norm_topk = mc->expert_weights_norm != 0;
        m->wscale = mc->expert_weights_scale;
        m->n_grp = mc->n_expert_groups > 1 ? mc->n_expert_groups : 0;
        m->n_grp_used = mc->n_group_used;
    }
    m->l0 = l0;
    m->kq_probed[0] = m->kq_probed[1] = -1;
    m->n_layers = l1 - l0;
    m->first = l0 == 0;
    m->last = l1 == cfg->n_layers;
    m->g4_pw = cfg->ple_dim > 0 ? cfg->n_layers * cfg->ple_dim : 0;   /* a first part's */
    /* Recordings name this model's buffers: a key from another model (or a
     * freed one at the same address) must never match. */
    m->gen = vk_model_gen_next();
    m->L = (Layer *)calloc((size_t)m->n_layers, sizeof(Layer));
    if (!m->L) FAIL("out of memory");

    const uint32_t local[1] = { LOCAL };
    if (getenv("DAVROS_VK_MV_ROWS")) MV_ROWS_CM = atoi(getenv("DAVROS_VK_MV_ROWS"));
    if (getenv("DAVROS_VK_CM_SMALL")) CM_SMALL_ROWS = atoi(getenv("DAVROS_VK_CM_SMALL"));
    /* matvec rows per workgroup (a power of two); LOCAL / rpw threads per
     * row, at least NC (8) so each input row of a chunk has a thread to
     * finish it. */
    m->rpw = 8;   /* A10G sweep: 8 best at 4 rows, within 2% of 4 at 1 row */
    if (getenv("DAVROS_VK_MV_RPW")) m->rpw = (uint32_t)atoi(getenv("DAVROS_VK_MV_RPW"));
    if (m->rpw < 1 || m->rpw > LOCAL / 8 || (m->rpw & (m->rpw - 1))) m->rpw = 8;
    const uint32_t mv[2] = { LOCAL, m->rpw };
    m->p_matvec = vk_pipe_new(vk, VKS_MATVEC, VKS_MATVEC_LEN, 48, mv, 2);
    m->p_matmul = vk_pipe_new(vk, VKS_MATMUL, VKS_MATMUL_LEN, 48, NULL, 0);
    m->mv_rows_q8 = vk_has_coopmat(vk) ? MVQ_ROWS_CM : MVQ_ROWS_TILED;
    const int tuned_mv = vk_dev_tune(vk_vendor_id(vk), vk_device_id(vk)).mv_rows_q8;
    if (vk_has_coopmat(vk) && tuned_mv > 0) m->mv_rows_q8 = tuned_mv;
    if (getenv("DAVROS_VK_MV_Q8_ROWS")) m->mv_rows_q8 = atoi(getenv("DAVROS_VK_MV_Q8_ROWS"));
    if (m->mv_rows_q8 > MVQ_ROWS_TILED) m->mv_rows_q8 = MVQ_ROWS_TILED;
    /* matvec_q8 splits k by lane, so it needs full subgroups of a known
     * size: the smallest the device can require (DAVROS_VK_MVQ_SG
     * overrides). Intel's Iris Xe offers 8 to 32; at 32 lanes the 16-row
     * pass spills registers (1.26 s per step for SmolLM2-1.7B against 56 ms
     * at 8, 2026-11-15). NVIDIA has only 32. Without subgroup size control
     * Q8_0 takes the f32-activation kernels. */
    uint32_t sg_lo, sg_hi;
    vk_subgroup_range(vk, &sg_lo, &sg_hi);
    m->mvq_sg = sg_lo;
    if (getenv("DAVROS_VK_MVQ_SG")) m->mvq_sg = (uint32_t)atoi(getenv("DAVROS_VK_MVQ_SG"));
    if (vk_has_idot(vk) && m->mv_rows_q8 > 0 && m->mvq_sg > 0 && MVQ_LOCAL % m->mvq_sg == 0) {
        const char *ew = getenv("DAVROS_VK_MVQ_WR");
        for (int i = 0; i < MVQ_N; i++) {
            m->mvq_wr[i] = MVQ_WR[i];
            if (ew && *ew) {
                int v = atoi(ew);
                if (v == 1 || v == 2 || v == 4 || v == 8) m->mvq_wr[i] = (uint32_t)v;
                ew = strchr(ew, ',');
                ew = ew ? ew + 1 : "";
            }
            const uint32_t spec[4] = { MVQ_LOCAL, m->mvq_wr[i], 1u << i, MVQ_KC };
            m->p_matvec_q8[i] = vk_pipe_new_sg(vk, VKS_MATVEC_Q8, VKS_MATVEC_Q8_LEN, 48, spec, 4, m->mvq_sg);
            vk_pipe_set_name(m->p_matvec_q8[i], "matvec_q8");
            m->p_matvec_kq[i] = vk_pipe_new_sg(vk, VKS_MATVEC_KQ, VKS_MATVEC_KQ_LEN, 48, spec, 4,
                                               m->mvq_sg);
            vk_pipe_set_name(m->p_matvec_kq[i], "matvec_kq");
            if (!m->p_matvec_q8[i] || !m->p_matvec_kq[i])
                FAIL("could not create the integer-dot pipelines");
            if (vk_q5k_native(vk)) {
                m->p_matvec_kq5[i] = vk_pipe_new_sg(vk, VKS_MATVEC_KQ5, VKS_MATVEC_KQ5_LEN, 48,
                                                    spec, 4, m->mvq_sg);
                vk_pipe_set_name(m->p_matvec_kq5[i], "matvec_kq5");
                if (!m->p_matvec_kq5[i]) FAIL("could not create the integer-dot pipelines");
            }
        }
        m->p_quant = vk_pipe_new(vk, VKS_QUANT_Q8, VKS_QUANT_Q8_LEN, (uint32_t)sizeof(PQuant), local, 1);
        vk_pipe_set_name(m->p_quant, "quant_q8");
        if (!m->p_quant) FAIL("could not create the integer-dot pipelines");
        m->p_rms_q8 = vk_pipe_new(vk, VKS_RMS_Q8, VKS_RMS_Q8_LEN, (uint32_t)sizeof(PRmsQ8),
                                  local, 1);
        vk_pipe_set_name(m->p_rms_q8, "rms_q8");
        if (!m->p_rms_q8) FAIL("could not create the integer-dot pipelines");
        const char *eq = getenv("DAVROS_VK_Q8MM");
        if (vk_has_coopmat_s8(vk) && (eq ? strcmp(eq, "cm") == 0 : 1)) {
            /* "WM,WN,TM,TN,KB", for tuning: each at least 1, at most 32
             * subgroups of 32; anything else keeps the default. */
            uint32_t sh[6];
            memcpy(sh, Q8CM_SHAPE, sizeof(sh));
            const char *et = getenv("DAVROS_VK_Q8CM_SHAPE");
            if (et && sscanf(et, "%u,%u,%u,%u,%u", &sh[1], &sh[2], &sh[3], &sh[4], &sh[5]) == 5 &&
                sh[1] && sh[2] && sh[3] && sh[4] && sh[5] && sh[1] * sh[2] <= 32)
                sh[0] = sh[1] * sh[2] * 32;
            else
                memcpy(sh, Q8CM_SHAPE, sizeof(sh));
            /* Its shared arrays (matmul_q8_cm.comp): the quants of BM input
             * and BN weight rows (16 bytes per block half, one padding unit
             * per row), their scales, and a 16 x 16 f32 matrix per subgroup. */
            uint32_t in_rows = sh[1] * sh[3] * 16;   /* the shader's BM */
            uint32_t w_rows = sh[2] * sh[4] * 16;    /* and BN */
            size_t cm_shared = (size_t)16 * (sh[5] * 2 + 1) * (in_rows + w_rows) +
                               (size_t)4 * sh[5] * (in_rows + w_rows) +
                               (size_t)sh[1] * sh[2] * 1024;
            if (cm_shared <= vk_shared_bytes(vk)) {
                m->q8mm_bm = w_rows;   /* as matmul_q8's tile: weight rows, then input rows */
                m->q8mm_bn = in_rows;
                m->p_matmul_q8 = vk_pipe_new(vk, VKS_MATMUL_Q8_CM, VKS_MATMUL_Q8_CM_LEN, 48, sh, 6);
                vk_pipe_set_name(m->p_matmul_q8, "matmul_q8_cm");
                if (!m->p_matmul_q8) FAIL("could not create the int8 cooperative-matrix pipeline");
            }
            /* matmul_kq_cm.comp (2026-12-01) for Q4_K, Q6_K and Q5_K (spec 6 =
             * WT) in KQCM_SHAPE's shapes (Q5_K in Q4_K's, its layout plus a
             * plane of high bits), or in matmul_q8_cm's where a
             * type's own does not fit in shared memory (no wide Q6_K
             * pipeline then) or DAVROS_VK_Q8CM_SHAPE names another. A
             * K-quant pipeline needs more than Q8_0's, so it never exists
             * without it. */
            static const char *const kq_names[4] = { "matmul_kq_cm_q4k", "matmul_kq_cm_q6k",
                                                     "matmul_kq_cm_q6w", "matmul_kq_cm_q5k" };
            m->kq_epi = m->p_matmul_q8 ? vk_kq_epi(vk) : 0;
            int own = memcmp(sh, Q8CM_SHAPE, sizeof(sh)) == 0;
            for (int i = 0; m->p_matmul_q8 && i < 4; i++) {
                /* Q5_K's pipeline only where the device keeps Q5_K: elsewhere no weight
                 * takes it, and a driver that could not build it would refuse every model. */
                if (i == 3 && !vk_q5k_native(vk)) continue;
                uint32_t t = i == 0 ? WT_Q4K : i == 3 ? WT_Q5K : WT_Q6K;
                const uint32_t *ks = own ? KQCM_SHAPE[i == 3 ? 0 : i] : sh;
                const size_t room = vk_shared_bytes(vk);
                const int cs = kq_cs_alias(t);
                if (kq_shared_bytes(ks, t, cs) > room) ks = sh;
                if ((i == 2 && ks == sh) || kq_shared_bytes(ks, t, cs) > room) continue;
                /* Q4_K's and Q5_K's min term: a super-block a stage at most, a thread per
                 * input row. */
                if (t != WT_Q6K && (ks[5] > 8 || ks[1] * ks[3] * 16 > ks[0])) continue;
                const uint32_t spec[10] = { ks[0], ks[1], ks[2], ks[3], ks[4], ks[5], t,
                                            m->kq_epi, 1, (uint32_t)cs };
                VkPipe *pp = vk_pipe_new(vk, VKS_MATMUL_KQ_CM, VKS_MATMUL_KQ_CM_LEN, 48, spec,
                                         10);
                vk_pipe_set_name(pp, kq_names[i]);
                m->p_matmul_kq_cm[i] = pp;
                if (!pp) FAIL("could not create the int8 cooperative-matrix pipeline");
            }
            /* Q4_K's best shape differs by GPU (kq_shape_probe): unless a
             * shape other than Q8CM_SHAPE was named, the probe picks it once
             * the part is up. */
            m->kq_probe = own && (m->p_matmul_kq_cm[0] || m->p_matmul_kq_cm[3]);
        }
        if (!m->p_matmul_q8 && (eq ? eq[0] == '1' : !vk_has_coopmat(vk))) {
            uint32_t q8mm[4] = { LOCAL, Q8MM_BM, Q8MM_BN, Q8MM_KB };
            /* "BM,BN,KB", for tuning: BM and BN multiples of 16 (the
             * thread layout), KB at least 1; anything else keeps the
             * default, as a parse failure does. */
            const char *et = getenv("DAVROS_VK_Q8MM_TILE");
            if (et && (sscanf(et, "%u,%u,%u", &q8mm[1], &q8mm[2], &q8mm[3]) != 3 || q8mm[1] == 0 ||
                       q8mm[1] % 16 || q8mm[2] == 0 || q8mm[2] % 16 || q8mm[3] == 0)) {
                q8mm[1] = Q8MM_BM; q8mm[2] = Q8MM_BN; q8mm[3] = Q8MM_KB;
            }
            /* matmul_q8.comp's shared arrays: Wq, Xq (16 bytes per block
             * half and row, plus a padding row) and Ws, Xs. Without room
             * for them the f32/f16 matmuls take its steps. */
            size_t q8mm_shared = (size_t)q8mm[3] * 2 * 16 * (q8mm[1] + 1 + q8mm[2] + 1) +
                                 (size_t)q8mm[3] * 4 * (q8mm[1] + q8mm[2]);
            if (q8mm_shared <= vk_shared_bytes(vk)) {
                m->q8mm_bm = q8mm[1];
                m->q8mm_bn = q8mm[2];
                m->p_matmul_q8 = vk_pipe_new(vk, VKS_MATMUL_Q8, VKS_MATMUL_Q8_LEN, 48, q8mm, 4);
                vk_pipe_set_name(m->p_matmul_q8, "matmul_q8");
                if (!m->p_matmul_q8) FAIL("could not create the integer-dot pipelines");
                m->q8mm_split = vk_idot_emulated(vk);
                if (!getenv("DAVROS_VK_MV_Q8_ROWS") && m->mv_rows_q8 > MVQ_ROWS_Q8MM)
                    m->mv_rows_q8 = MVQ_ROWS_Q8MM;
            }
        }
    }
    if (vk_has_coopmat(vk)) {
        /* matmul_cm.comp shapes: {LOCAL, WM, WN, TM, TN, BK}. Large: 128 x
         * 128 tiles (prefill). Small: 16 x 64 tiles in 4 subgroups, for batches
         * of up to CM_SMALL_ROWS rows (more workgroups, less padding). */
        uint32_t big[6] = VK_CM_BIG;
        const uint32_t small[6] = { 128, 1, 4, 1, 1, 32 };
        const char *eb = getenv("DAVROS_VK_CM_BIG");   /* "WM,WN,TM,TN,BK", for tuning */
        if (eb && sscanf(eb, "%u,%u,%u,%u,%u", &big[1], &big[2], &big[3], &big[4], &big[5]) == 5)
            big[0] = big[1] * big[2] * 32;
        m->cm_bm = big[1] * big[3] * 16;
        m->cm_bn = big[2] * big[4] * 16;
        m->p_matmul_cm = vk_pipe_new(vk, VKS_MATMUL_CM, VKS_MATMUL_CM_LEN, 48, big, 6);
        m->p_matmul_cm_s = vk_pipe_new(vk, VKS_MATMUL_CM, VKS_MATMUL_CM_LEN, 48, small, 6);
        vk_pipe_set_name(m->p_matmul_cm, "matmul_cm");
        vk_pipe_set_name(m->p_matmul_cm_s, "matmul_cm_s");
        if (!m->p_matmul_cm || !m->p_matmul_cm_s) FAIL("could not create the cooperative-matrix pipelines");
    }
    m->p_rms    = vk_pipe_new(vk, VKS_RMSNORM, VKS_RMSNORM_LEN, 36, local, 1);
    m->p_rope   = vk_pipe_new(vk, VKS_ROPE, VKS_ROPE_LEN, (uint32_t)sizeof(PRope), local, 1);
    /* Layers of a second attention shape (Gemma 4's sliding ones: another head width and KV
     * head count) take kind 1 pipelines (Layer.kind, layer_shape); kind 0 is the model's own
     * width with the global layers' KV heads. */
    const int hd0 = head_width(cfg, mc), nk0 = cfg->kv_heads_global > 0 ? cfg->kv_heads_global
                                                                        : cfg->n_kv_heads;
    int hd1 = 0, nk1 = 0;
    for (int l = l0; l < l1 && !hd1; l++)
        if (layer_hd(cfg, mc, l) != hd0 || layer_nk(cfg, mc, l) != nk0) {
            hd1 = layer_hd(cfg, mc, l);
            nk1 = layer_nk(cfg, mc, l);
        }
    m->kvt = kv_kind(kv, ps.q8_hd);
    if (kv == VK_KV_Q8 && m->kvt != VK_KV_Q8)
        fprintf(stderr, "[GPU] 8-bit KV needs a head width that is a multiple of 32 "
                "(this model: %d): F16 KV\n", ps.q8_hd);
    /* The KV's buffers (kv_split), before the pipelines: a split KV is the KV shaders'
     * KV_SPLIT constant, the last of each one's constants and given only when it splits,
     * so a part whose KV is one buffer makes exactly the pipelines it did before. */
    {
        const char *why = NULL;
        size_t lim = 0;
        if (kv_split(m, vk, &why, &lim) != 0) {
            if (err && err_cap)
                snprintf(err, err_cap, "one KV block of %zu bytes is larger than the device's "
                         "largest buffer (%s, %zu bytes)", kv_block_bytes(m), why, lim);
            vk_model_free(m);
            return NULL;
        }
    }
    const uint32_t kvs = kv_split_on(m) ? (uint32_t)m->kv_shift + 1u : 0u;
    m->kv_split_c = (int)kvs;
    const uint32_t nkvs = kvs ? 1u : 0u;
    /* Gemma 2's attention soft-cap as the attention pipelines' CAP (its float's bits). */
    uint32_t cap = 0;
    memcpy(&cap, &cfg->attn_softcap, sizeof(cap));
    const uint32_t kv_spec[5] = { LOCAL, (uint32_t)m->kvt, (uint32_t)hd0, cap, kvs };
    /* kv_store has ids 0, 1 and 4 (KV_SPLIT); a constant id a shader lacks is ignored. */
    m->p_kv     = vk_pipe_new(vk, VKS_KV_STORE, VKS_KV_STORE_LEN, (uint32_t)sizeof(PKv), kv_spec,
                              kvs ? 5 : 2);
    m->p_attn   = vk_pipe_new(vk, VKS_ATTN, VKS_ATTN_LEN, (uint32_t)sizeof(PAttn), kv_spec,
                              4 + nkvs);
    /* G as a spec constant sizes shared arrays: groups above 8 get no GQA
     * pipeline (vk_model_set_attention refuses them). */
    const uint32_t gqa_g = m->nq / nk0 <= ATTN_GQA_MAXG ? (uint32_t)(m->nq / nk0) : 1u;
    const uint32_t gqa_spec[6] = { LOCAL, gqa_g, (uint32_t)m->kvt, (uint32_t)hd0, cap, kvs };
    m->p_attn_gqa = vk_pipe_new(vk, VKS_ATTN_GQA, VKS_ATTN_GQA_LEN, (uint32_t)sizeof(PAttn),
                                gqa_spec, 5 + nkvs);
    if (hd1) {
        const uint32_t spec_s[5] = { LOCAL, (uint32_t)m->kvt, (uint32_t)hd1, cap, kvs };
        const uint32_t g1 = m->nq / nk1 <= ATTN_GQA_MAXG ? (uint32_t)(m->nq / nk1) : 1u;
        const uint32_t gqa_s[6] = { LOCAL, g1, (uint32_t)m->kvt, (uint32_t)hd1, cap, kvs };
        m->p_attn_s = vk_pipe_new(vk, VKS_ATTN, VKS_ATTN_LEN, (uint32_t)sizeof(PAttn), spec_s,
                                  4 + nkvs);
        m->p_attn_gqa_s = vk_pipe_new(vk, VKS_ATTN_GQA, VKS_ATTN_GQA_LEN, (uint32_t)sizeof(PAttn),
                                      gqa_s, 5 + nkvs);
        vk_pipe_set_name(m->p_attn_s, "attn_s");
        vk_pipe_set_name(m->p_attn_gqa_s, "attn_gqa_s");
        if (!m->p_attn_s || !m->p_attn_gqa_s) FAIL("could not create the compute pipelines");
    }
    m->p_attn_reduce = vk_pipe_new(vk, VKS_ATTN_REDUCE, VKS_ATTN_REDUCE_LEN, (uint32_t)sizeof(PAttnReduce), local, 1);
    vk_pipe_set_name(m->p_attn_reduce, "attn_reduce");
    const char *arows = getenv("DAVROS_VK_ATTN_ROWS");
    m->attn_rows_min = arows ? atoi(arows)
                             : vk_dev_tune(vk_vendor_id(vk), vk_device_id(vk)).attn_rows_min;
    /* attn_rows takes one shape: a part with two has none (its prompt rows take attn). */
    if ((m->hd == 64 || m->hd == 128) && !ps.mixed) {
        const uint32_t rows_spec[5] = { LOCAL, (uint32_t)m->kvt, (uint32_t)m->hd, cap, kvs };
        m->p_attn_rows = vk_pipe_new(vk, VKS_ATTN_ROWS, VKS_ATTN_ROWS_LEN, (uint32_t)sizeof(PAttn),
                                     rows_spec, 4 + nkvs);
        vk_pipe_set_name(m->p_attn_rows, "attn_rows");
        if (!m->p_attn_rows) FAIL("could not create the compute pipelines");
        /* Split-K partials for long prompt runs, when the context can reach the split; without
         * room the runs stay unsplit. DAVROS_VK_ROWS_SPLIT=0 turns it off (A/B); "ctx,chunk"
         * moves the threshold and the chunk (a multiple of 32), for the tests. Only head
         * attention runs attn_rows (plan_attn_rows), so a part made with GQA has none, and a
         * later switch to head runs its prompt blocks unsplit. */
        const int rs_off = rows_split_conf(&ROWS_SPLIT_CTX, &ROWS_CHUNK, &ROWS_SPLIT_WGS);
        if (max_seq >= ROWS_SPLIT_CTX && !rs_off &&
            attn_at_create(attn, m->nq, m->nk) == VK_ATTN_HEAD)
            m->rows_part = scratch(m, (size_t)m->max_rows * (size_t)m->nq * ROWS_MAX_SPLIT *
                                      (size_t)(m->hd + 2) * 4);
    }
    m->attn_split = -1;   /* auto: each row's chunks by its own context (forward_begin_x) */
    if (getenv("DAVROS_VK_ATTN_SPLIT")) m->attn_split = atoi(getenv("DAVROS_VK_ATTN_SPLIT"));
    vk_pipe_set_name(m->p_attn_gqa, "attn_gqa");
    m->attn_kind = m->mla ? VK_ATTN_HEAD : attn_at_create(attn, m->nq, min_kv_heads(cfg));
    m->p_silu   = vk_pipe_new(vk, VKS_SILU_MUL, VKS_SILU_MUL_LEN, (uint32_t)sizeof(PSilu), local,
                              1);
    m->p_qk_norm = vk_pipe_new(vk, VKS_QK_NORM, VKS_QK_NORM_LEN, (uint32_t)sizeof(PQkNorm), local, 1);
    vk_pipe_set_name(m->p_qk_norm, "qk_norm");
    if (m->n_sc > 0 && !m->q35) {
        m->p_q35_conv = vk_pipe_new(vk, VKS_Q35_CONV, VKS_Q35_CONV_LEN, (uint32_t)sizeof(PQ35Conv),
                                    local, 1);
        if (!m->p_q35_conv) FAIL("could not create the compute pipelines");
        vk_pipe_set_name(m->p_q35_conv, "q35_conv");
    }
    if (m->q35) {
        const uint32_t ss_spec[2] = { (uint32_t)m->ss, (uint32_t)m->ss };
        m->p_q35_conv = vk_pipe_new(vk, VKS_Q35_CONV, VKS_Q35_CONV_LEN, (uint32_t)sizeof(PQ35Conv),
                                    local, 1);
        m->p_q35_delta = vk_pipe_new(vk, VKS_Q35_DELTA, VKS_Q35_DELTA_LEN,
                                     (uint32_t)sizeof(PQ35Delta), ss_spec, 2);
        m->p_q35_gate = vk_pipe_new(vk, VKS_Q35_GATE, VKS_Q35_GATE_LEN, (uint32_t)sizeof(PQ35Gate),
                                    local, 1);
        if (!m->p_q35_conv || !m->p_q35_delta || !m->p_q35_gate)
            FAIL("could not create the compute pipelines");
        vk_pipe_set_name(m->p_q35_conv, "q35_conv");
        vk_pipe_set_name(m->p_q35_delta, "q35_delta");
        vk_pipe_set_name(m->p_q35_gate, "q35_gate");
    }
    if (m->q4) {
        m->p_hc_norm = vk_pipe_new(vk, VKS_HC_NORM, VKS_HC_NORM_LEN, (uint32_t)sizeof(PHcNorm),
                                   local, 1);
        m->p_hc_elem = vk_pipe_new(vk, VKS_HC_ELEM, VKS_HC_ELEM_LEN, (uint32_t)sizeof(PHcElem),
                                   local, 1);
        m->p_ple_gate = vk_pipe_new(vk, VKS_PLE_GATE, VKS_PLE_GATE_LEN,
                                    (uint32_t)sizeof(PPleGate), local, 1);
        m->p_ple_conv = vk_pipe_new(vk, VKS_PLE_CONV, VKS_PLE_CONV_LEN,
                                    (uint32_t)sizeof(PPleConv), local, 1);
        if (!m->p_hc_norm || !m->p_hc_elem || !m->p_ple_gate || !m->p_ple_conv)
            FAIL("could not create the compute pipelines");
        vk_pipe_set_name(m->p_hc_norm, "hc_norm");
        vk_pipe_set_name(m->p_hc_elem, "hc_elem");
        vk_pipe_set_name(m->p_ple_gate, "ple_gate");
        vk_pipe_set_name(m->p_ple_conv, "ple_conv");
        if (m->qsa_layers > 0) {
            const uint32_t sel_spec[5] = { LOCAL, (uint32_t)m->kvt, (uint32_t)hd0,
                                           QSA_SEL_MAX, kvs };
            m->p_qsa_store = vk_pipe_new(vk, VKS_QSA_STORE, VKS_QSA_STORE_LEN,
                                         (uint32_t)sizeof(PQsaStore), local, 1);
            m->p_qsa_pick = vk_pipe_new(vk, VKS_QSA_PICK, VKS_QSA_PICK_LEN,
                                        (uint32_t)sizeof(PQsaPick), local, 1);
            m->p_attn_sel = vk_pipe_new(vk, VKS_ATTN_SEL, VKS_ATTN_SEL_LEN,
                                        (uint32_t)sizeof(PAttnSel), sel_spec, 4 + nkvs);
            if (!m->p_qsa_store || !m->p_qsa_pick || !m->p_attn_sel)
                FAIL("could not create the compute pipelines");
            vk_pipe_set_name(m->p_qsa_store, "qsa_store");
            vk_pipe_set_name(m->p_qsa_pick, "qsa_pick");
            vk_pipe_set_name(m->p_attn_sel, "attn_sel");
        }
    }
    m->gpu_moe = gpu_experts(m, l0, l1);
    m->st_lead = m->st_copy = -1;
    m->c_open = -1;
    m->submit_fmas = vk_device_is_host_memory(vk) ? SUBMIT_FMAS_HOST_MEM : 0;
    /* Streaming runs the host layers' experts with the GPU's MoE kernels:
     * the model must be one whose experts the GPU could hold. */
    const char *gpu_moe_why = mc && mc->is_moe ? moe_supported(cfg, w, mc, NULL) : "not MoE";
    m->st_ok = stream_wanted(m, gpu_moe_why);
    /* The hot-expert cache runs its experts on the same kernels. */
    int cache_ok = host && host->run_partial && host->cache_bytes > 0 && !gpu_moe_why;
    m->moe_pipes = m->gpu_moe || m->st_ok || cache_ok;
    if (m->moe_pipes) {
        m->p_moe_route = vk_pipe_new(vk, VKS_MOE_ROUTE, VKS_MOE_ROUTE_LEN, (uint32_t)sizeof(PMoeRoute), local, 1);
        m->p_moe_sort = vk_pipe_new(vk, VKS_MOE_SORT, VKS_MOE_SORT_LEN, (uint32_t)sizeof(PMoeSort), local, 1);
        m->p_moe_mm = vk_pipe_new(vk, VKS_MOE_MM, VKS_MOE_MM_LEN, (uint32_t)sizeof(PMoeMm), NULL, 0);
        m->p_moe_combine = vk_pipe_new(vk, VKS_MOE_COMBINE, VKS_MOE_COMBINE_LEN, (uint32_t)sizeof(PMoeCombine), local, 1);
        vk_pipe_set_name(m->p_moe_route, "moe_route"); vk_pipe_set_name(m->p_moe_sort, "moe_sort");
        vk_pipe_set_name(m->p_moe_mm, "moe_mm"); vk_pipe_set_name(m->p_moe_combine, "moe_combine");
        m->p_moe_mv = vk_pipe_new(vk, VKS_MOE_MV, VKS_MOE_MV_LEN, (uint32_t)sizeof(PMoeMm),
                                  NULL, 0);
        const char *mv = getenv("DAVROS_VK_MOE_MV");
        m->moe_mv_on = !(mv && mv[0] == '0');
        vk_pipe_set_name(m->p_moe_mv, "moe_mv");
        m->p_moe_bias = vk_pipe_new(vk, VKS_MOE_BIAS, VKS_MOE_BIAS_LEN, (uint32_t)sizeof(PMoeBias),
                                    local, 1);
        vk_pipe_set_name(m->p_moe_bias, "moe_bias");
        if (!m->p_moe_route || !m->p_moe_sort || !m->p_moe_mm || !m->p_moe_combine ||
            !m->p_moe_mv || !m->p_moe_bias)
            FAIL("could not create the MoE pipelines");
    }
    if (m->mla) {
        /* The MLA layers' sorts and per-head stacks run on the MoE kernels (record_mla). */
        const uint32_t mla_spec[3] = { LOCAL, (uint32_t)m->kvt, kvs };
        m->p_attn_mla = vk_pipe_new(vk, VKS_ATTN_MLA, VKS_ATTN_MLA_LEN, (uint32_t)sizeof(PAttnMla),
                                    mla_spec, 2 + nkvs);
        m->p_mla_row = vk_pipe_new(vk, VKS_MLA_ROW, VKS_MLA_ROW_LEN, (uint32_t)sizeof(PMlaRow),
                                   local, 1);
        if (!m->moe_pipes) {
            m->p_moe_sort = vk_pipe_new(vk, VKS_MOE_SORT, VKS_MOE_SORT_LEN,
                                        (uint32_t)sizeof(PMoeSort), local, 1);
            m->p_moe_mm = vk_pipe_new(vk, VKS_MOE_MM, VKS_MOE_MM_LEN, (uint32_t)sizeof(PMoeMm),
                                      NULL, 0);
            m->p_moe_mv = vk_pipe_new(vk, VKS_MOE_MV, VKS_MOE_MV_LEN, (uint32_t)sizeof(PMoeMm),
                                      NULL, 0);
            const char *mv = getenv("DAVROS_VK_MOE_MV");
            m->moe_mv_on = !(mv && mv[0] == '0');
        }
        vk_pipe_set_name(m->p_attn_mla, "attn_mla");
        vk_pipe_set_name(m->p_mla_row, "mla_row");
        if (!m->p_attn_mla || !m->p_mla_row || !m->p_moe_sort || !m->p_moe_mm || !m->p_moe_mv)
            FAIL("could not create the MLA pipelines");
    }
    m->p_add    = vk_pipe_new(vk, VKS_ADD, VKS_ADD_LEN, 24, local, 1);
    m->p_scale  = vk_pipe_new(vk, VKS_SCALE, VKS_SCALE_LEN, (uint32_t)sizeof(PScale), local, 1);
    vk_pipe_set_name(m->p_scale, "scale");
    m->p_lora_a = vk_pipe_new(vk, VKS_LORA_A, VKS_LORA_A_LEN, (uint32_t)sizeof(PLoraA), local, 1);
    m->p_lora_b = vk_pipe_new(vk, VKS_LORA_B, VKS_LORA_B_LEN, (uint32_t)sizeof(PLoraB), local, 1);
    m->p_steer  = vk_pipe_new(vk, VKS_STEER, VKS_STEER_LEN, (uint32_t)sizeof(PSteer), local, 1);
    vk_pipe_set_name(m->p_lora_a, "lora_a"); vk_pipe_set_name(m->p_lora_b, "lora_b");
    vk_pipe_set_name(m->p_steer, "steer");
    for (int l = l0; l < l1; l++) {
        const int t[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l],
                           w->w1_type[l], w->w2_type[l], w->w3_type[l] };
        const int nin[7] = { m->dim, m->dim, m->dim, m->qd, m->dim, m->hidden, m->dim };
        for (int i = 0; i < 7; i++)
            if (t[i] == WEIGHT_TYPE_TRELLIS && nin[i] > m->tr_wide) m->tr_wide = nin[i];
    }
    if (m->tr_wide > 0) {
        if (getenv("DAVROS_VK_TR_MV_ROWS")) TR_MV_ROWS = atoi(getenv("DAVROS_VK_TR_MV_ROWS"));
        /* The row in shared memory where it fits (beside the reductions'
         * 256 bytes), else in the output row. */
        const uint32_t sn = (uint32_t)m->tr_wide * 4u + 1024u <= vk_shared_bytes(vk) ? (uint32_t)m->tr_wide : 1u;
        const uint32_t rht_spec[2] = { LOCAL, sn };
        /* The table in shared memory where it fits beside part[8][LOCAL]. */
        const uint32_t tabn = 4096u * 4u + 8u * LOCAL * 4u + 1024u <= vk_shared_bytes(vk) ? 4096u : 1u;
        uint32_t rpw = TR_RPW;
        if (getenv("DAVROS_VK_TR_RPW")) rpw = (uint32_t)atoi(getenv("DAVROS_VK_TR_RPW"));
        if (rpw < 1 || rpw > LOCAL / 8 || (rpw & (rpw - 1))) rpw = TR_RPW;
        m->tr_rpw = rpw;
        uint32_t wr = TR_WR;
        if (getenv("DAVROS_VK_TR_WR")) wr = (uint32_t)atoi(getenv("DAVROS_VK_TR_WR"));
        if (wr < 1 || wr > rpw || rpw % wr || LOCAL / (rpw / wr) < 8) wr = 1;
        const uint32_t mv_spec[4] = { LOCAL, rpw, tabn, wr };
        m->p_tr_rht = vk_pipe_new(vk, VKS_TRELLIS_RHT, VKS_TRELLIS_RHT_LEN, (uint32_t)sizeof(PTrRht), rht_spec, 2);
        m->p_tr_mv = vk_pipe_new(vk, VKS_TRELLIS_MV, VKS_TRELLIS_MV_LEN, (uint32_t)sizeof(PTrMv), mv_spec, 4);
        const uint32_t dq_spec[2] = { LOCAL, tabn };
        m->p_tr_dq = vk_pipe_new(vk, VKS_TRELLIS_DQ, VKS_TRELLIS_DQ_LEN, (uint32_t)sizeof(PTrDq), dq_spec, 2);
        vk_pipe_set_name(m->p_tr_rht, "trellis_rht");
        vk_pipe_set_name(m->p_tr_mv, "trellis_mv");
        vk_pipe_set_name(m->p_tr_dq, "trellis_dq");
        if (!m->p_tr_rht || !m->p_tr_mv || !m->p_tr_dq) FAIL("could not create the trellis pipelines");
    }
    vk_pipe_set_name(m->p_matvec, "matvec");
    vk_pipe_set_name(m->p_matmul, "matmul"); vk_pipe_set_name(m->p_rms, "rmsnorm");
    vk_pipe_set_name(m->p_rope, "rope"); vk_pipe_set_name(m->p_kv, "kv_store");
    vk_pipe_set_name(m->p_attn, "attn"); vk_pipe_set_name(m->p_silu, "silu_mul");
    vk_pipe_set_name(m->p_add, "add");
    if (!m->p_matvec || !m->p_matmul || !m->p_rms || !m->p_qk_norm || !m->p_rope || !m->p_kv ||
        !m->p_attn || !m->p_attn_gqa || !m->p_attn_reduce || !m->p_silu || !m->p_add ||
        !m->p_scale || !m->p_lora_a || !m->p_lora_b || !m->p_steer)
        FAIL("could not create the compute pipelines");
    int dim = m->dim, hid = m->hidden, kvd = m->kv_dim, qd = m->qd;
    for (int i = 0, nl = 0, nx = 0, ns = 0; i < m->n_layers; i++) {
        Layer *y = &m->L[i];
        int l = l0 + i;   /* the model's layer */
        const int q5 = vk_q5k_native(m->vk);
        y->lin = q35_lin(mc, l);
        if (y->lin) y->li = nl++;
        y->sc = moe_layer_is_sconv(mc, l);
        if (y->sc) y->si = ns++;
        y->qsa = m->qsa_layers > 0 && !y->lin;
        if (y->qsa) y->qi = nx++;
        if ((y->lin && upload_linear(m, y, l, q5) != 0) ||
            (y->sc && upload_sconv(m, y, l, q5) != 0))
            FAIL("out of device memory uploading the weights");
        y->tq = map_type(w->wq_type[l], q5); y->tk = map_type(w->wk_type[l], q5);
        y->tv = map_type(w->wv_type[l], q5); y->to = map_type(w->wo_type[l], q5);
        y->t1 = map_type(w->w1_type[l], q5); y->t2 = map_type(w->w2_type[l], q5);
        y->t3 = map_type(w->w3_type[l], q5);
        /* A native Q5_K weight runs only on matvec_kq5 and matmul_kq_cm_q5k; a tuning
         * variable that drops either (DAVROS_VK_MV_Q8_ROWS, DAVROS_VK_Q8MM,
         * DAVROS_VK_Q8CM_SHAPE, DAVROS_VK_MVQ_SG) would hand it to kernels that read Q4_K. */
        if (q5 && (!m->p_matvec_kq5[0] || !m->p_matmul_kq_cm[3]) &&
            (y->tq == WT_Q5K || y->tk == WT_Q5K || y->tv == WT_Q5K || y->to == WT_Q5K ||
             y->t1 == WT_Q5K || y->t2 == WT_Q5K || y->t3 == WT_Q5K || y->tqkv == WT_Q5K ||
             y->tz == WT_Q5K || y->ta == WT_Q5K || y->tb == WT_Q5K || y->tout == WT_Q5K ||
             (y->sc && (y->tsin == WT_Q5K || y->tsout == WT_Q5K))))
            FAIL("Q5_K kept native needs matvec_kq5 and matmul_kq_cm_q5k, which this part "
                 "did not build");
        /* The layer's own attention shape (Gemma 4: per-layer widths and KV heads); kind 1
         * when it is the second one the part's pipelines were made for. A Gated DeltaNet
         * layer has no attention and no KV (kvd 0, so kv_ofs skips it). */
        y->hd = layer_hd(cfg, mc, l);
        y->nk = layer_nk(cfg, mc, l);
        y->qd = m->nq * y->hd;
        y->kvd = y->lin || y->sc || config_kv_source(cfg, l) != l ? 0 : y->nk * y->hd;
        y->kv_src = config_kv_source(cfg, l) != l ? config_kv_source(cfg, l) - l0 : -1;
        y->kind = m->p_attn_s && y->hd == hd1 && y->nk == nk1;
        if (!y->kind && (y->hd != hd0 || y->nk != nk0))
            FAIL("more than two attention shapes among the layers");
        /* With sliding blocks each kind counts its own layers. */
        y->kv_kind = m->swa && config_layer_is_swa(cfg, l);
        y->kv_ofs = 0;
        for (int j = 0; j < i; j++)
            if (m->L[j].kv_kind == y->kv_kind) y->kv_ofs += m->L[j].kvd;
        y->hid = w->ffn_dim ? w->ffn_dim[l] : hid;
        /* Qwen3.5's wq is [Q | gate], twice the query width. */
        const int wqd = m->q35 ? 2 * y->qd : y->qd;
        if (m->mla) {
            if (upload_mla(m, y, l, q5) != 0) FAIL("out of device memory uploading MLA's weights");
        } else if (!y->lin && !y->sc) {
            y->wq = upload_proj(m, y, 0, w->wq[l], w->wq_type[l], y->tq, dim, wqd,
                                tscale(w->sq, l));
            if (y->kvd > 0)
                y->wk = upload_proj(m, y, 1, w->wk[l], w->wk_type[l], y->tk, dim, y->kvd,
                                    tscale(w->sk, l));
            /* No attn_v (Gemma 4's global layers): V is K's projection (record_step). */
            if (w->wv[l] && y->kvd > 0)
                y->wv = upload_proj(m, y, 2, w->wv[l], w->wv_type[l], y->tv, dim, y->kvd,
                                    tscale(w->sv, l));
            y->wo = upload_proj(m, y, 3, w->wo[l], w->wo_type[l], y->to, y->qd, dim,
                                tscale(w->so, l));
        }
        if (w->g4 && w->g4->out_scale && w->g4->out_scale[l]) y->out_scale = *w->g4->out_scale[l];
        y->moe = m->ne > 0 && moe_layer_is_moe(mc, l);
        if (y->moe && host_layer(m->host ? m->host->layers : NULL, l)) {
            /* The MoE split: the host runs this layer's FFN from the mmap. */
        } else if (y->moe) {
            int g13 = w->expert_w13_quant_per_layer[l], g2 = w->expert_w2_quant_per_layer[l];
            y->te13 = expert_type(g13);
            y->te2 = expert_type(g2);
            y->router = upload(m, w->moe_gate_w[l], (size_t)m->ne * (size_t)dim * 4);
            y->e1 = upload_experts(m, w->moe_w1[l], g13, m->ne, dim, m->ehid, &y->s13);
            y->e3 = upload_experts(m, w->moe_w3[l], g13, m->ne, dim, m->ehid, &y->s13);
            y->e2 = upload_experts(m, w->moe_w2[l], g2, m->ne, m->ehid, dim, &y->s2);
            if (!y->router || !y->e1 || !y->e2 || !y->e3) FAIL("out of device memory uploading the experts");
            const size_t ne = (size_t)m->ne, eh = (size_t)m->ehid;
            if (w->moe_gate_b && w->moe_gate_b[l]) y->rb = upload(m, w->moe_gate_b[l], ne * 4);
            if (w->moe_probs_b && w->moe_probs_b[l]) {
                y->psb = upload(m, w->moe_probs_b[l], ne * 4);
                if (!y->psb) FAIL("out of device memory uploading the expert selection bias");
            }
            if (w->moe_b1 && w->moe_b1[l]) y->eb1 = upload(m, w->moe_b1[l], ne * eh * 4);
            if (w->moe_b3 && w->moe_b3[l]) y->eb3 = upload(m, w->moe_b3[l], ne * eh * 4);
            if (w->moe_b2 && w->moe_b2[l]) y->eb2 = upload(m, w->moe_b2[l], ne * (size_t)dim * 4);
            if ((w->moe_gate_b && w->moe_gate_b[l] && !y->rb) ||
                (w->moe_b1 && w->moe_b1[l] && !y->eb1) || (w->moe_b3 && w->moe_b3[l] && !y->eb3) ||
                (w->moe_b2 && w->moe_b2[l] && !y->eb2))
                FAIL("out of device memory uploading the expert biases");
            if (has_shared(w, mc, l)) {
                /* The shared expert: three dense projections (upload_w's forms), and its
                 * gate's row as the router's, F32. */
                const int sh = mc->shared_expert_hidden_dim;
                const int s1 = shared_type(w->shared_w1_type_per_layer[l]);
                const int s3 = shared_type(w->shared_w3_type_per_layer[l]);
                const int s2 = shared_type(w->shared_w2_type_per_layer[l]);
                y->tsh1 = map_type(s1, q5); y->tsh3 = map_type(s3, q5); y->tsh2 = map_type(s2, q5);
                if (q5 && (!m->p_matvec_kq5[0] || !m->p_matmul_kq_cm[3]) &&
                    (y->tsh1 == WT_Q5K || y->tsh3 == WT_Q5K || y->tsh2 == WT_Q5K))
                    FAIL("Q5_K kept native needs matvec_kq5 and matmul_kq_cm_q5k, which this "
                         "part did not build");
                y->sh1 = upload_w(m, w->moe_shared_w1[l], s1, y->tsh1, dim, sh);
                y->sh3 = upload_w(m, w->moe_shared_w3[l], s3, y->tsh3, dim, sh);
                y->sh2 = upload_w(m, w->moe_shared_w2[l], s2, y->tsh2, sh, dim);
                if (w->moe_shared_gate && w->moe_shared_gate[l])
                    y->shg = upload(m, w->moe_shared_gate[l], (size_t)dim * 4);
                if (!y->sh1 || !y->sh3 || !y->sh2 ||
                    (w->moe_shared_gate && w->moe_shared_gate[l] && !y->shg))
                    FAIL("out of device memory uploading the shared expert");
                m->shid = sh;
                m->wt_mask |= 1u << y->tsh1 | 1u << y->tsh3 | 1u << y->tsh2;
            }
            if (g4_moe(w) && upload_g4_moe(m, y, l) != 0)
                FAIL("out of device memory uploading Gemma 4's dense branch and expert scales");
        } else {
            y->w1 = upload_proj(m, y, 4, w->w1[l], w->w1_type[l], y->t1, dim, y->hid,
                                 tscale(w->s1, l));
            y->w2 = upload_proj(m, y, 5, w->w2[l], w->w2_type[l], y->t2, y->hid, dim,
                                 tscale(w->s2, l));
            y->w3 = upload_proj(m, y, 6, w->w3[l], w->w3_type[l], y->t3, dim, y->hid,
                                 tscale(w->s3, l));
        }
        /* Qwen4: the hyper-connection mixers are the norms (upload_q4). */
        if (!m->q4) {
            y->rms_att = upload(m, w->rms_att_weight[l], (size_t)dim * 4);
            y->rms_ffn = upload(m, w->rms_ffn_weight[l], (size_t)dim * 4);
        }
        /* MLA's rms_attn_sub_norm is its latent's norm (upload_mla's mla_n). */
        if (!m->mla && w->rms_attn_sub_norm && w->rms_attn_sub_norm[l])
            y->sub_att = upload(m, w->rms_attn_sub_norm[l], (size_t)qd * 4);
        if (w->rms_ffn_sub_norm && w->rms_ffn_sub_norm[l])
            y->sub_ffn = upload(m, w->rms_ffn_sub_norm[l], (size_t)y->hid * 4);
        if (w->rms_post_att_weight && w->rms_post_att_weight[l])
            y->post_att = upload(m, w->rms_post_att_weight[l], (size_t)dim * 4);
        if (w->rms_post_ffn_weight && w->rms_post_ffn_weight[l])
            y->post_ffn = upload(m, w->rms_post_ffn_weight[l], (size_t)dim * 4);
        if (w->bq && w->bq[l]) y->bq = upload(m, w->bq[l], (size_t)y->qd * 4);
        const float *qn = qk_norm(w, mc, l, 0), *kn = qk_norm(w, mc, l, 1);
        if (qn) y->qn = upload(m, qn, (size_t)y->hd * 4);
        if (kn) y->kn = upload(m, kn, (size_t)y->hd * 4);
        if (w->bk && w->bk[l]) y->bk = upload(m, w->bk[l], (size_t)y->kvd * 4);
        if (w->bv && w->bv[l]) y->bv = upload(m, w->bv[l], (size_t)y->kvd * 4);
        if (w->bo && w->bo[l]) y->bo = upload(m, w->bo[l], (size_t)dim * 4);
        if (w->attn_sinks && w->attn_sinks[l])
            y->sinks = upload(m, w->attn_sinks[l], (size_t)m->nq * 4);
        if (cfg->ple_dim > 0) {
            const Gemma4Weights *g4 = w->g4;
            const int pd = cfg->ple_dim;
            y->tpg = map_type(g4->gate_type[l], q5);
            y->tpp = map_type(g4->proj_type[l], q5);
            y->pg = upload_w(m, g4->gate[l], g4->gate_type[l], y->tpg, dim, pd);
            y->pp = upload_w(m, g4->proj[l], g4->proj_type[l], y->tpp, pd, dim);
            y->ppn = upload(m, g4->post_norm[l], (size_t)dim * 4);
            if (!y->pg || !y->pp || !y->ppn)
                FAIL("out of device memory uploading the per-layer embedding tail");
            m->wt_mask |= 1u << y->tpg | 1u << y->tpp;
        }
        if (y->lin)
            m->wt_mask |= 1u << y->tqkv | 1u << y->tz | 1u << y->ta | 1u << y->tb | 1u << y->tout;
        else if (y->sc)
            m->wt_mask |= 1u << y->tsin | 1u << y->tsout;
        else if (!m->mla)   /* MLA's types: upload_mla */
            m->wt_mask |= 1u << y->tq | (y->wk ? 1u << y->tk : 0u) | (y->wv ? 1u << y->tv : 0u) |
                          1u << y->to;
        /* Experts: moe_mm, one kernel; Gemma 4's dense branch beside them: these. */
        const int dense = !y->moe || y->rsc;
        if (dense) m->wt_mask |= 1u << y->t1 | 1u << y->t2 | 1u << y->t3;
        const int lt[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l],
                            w->w1_type[l], w->w2_type[l], w->w3_type[l] };
        for (int k = 0; k < (dense ? 7 : 4); k++) m->q5k_n += lt[k] == WEIGHT_TYPE_Q5K;
        if (y->sc) {
            const NemoShortConv *C = &w->nemo->layers[l].conv;
            m->q5k_n += (C->in_type == WEIGHT_TYPE_Q5K) + (C->out_type == WEIGHT_TYPE_Q5K);
        }
        m->q5k_own = q5;
        if ((!y->lin && !y->sc && !m->mla &&
             (!y->wq || (y->kvd > 0 && !y->wk) || (y->kvd > 0 && w->wv[l] && !y->wv) ||
              !y->wo)) ||
            (!y->moe && (!y->w1 || !y->w2 || !y->w3)) ||
            (!m->q4 && (!y->rms_att || !y->rms_ffn)) ||
            (qn && !y->qn) || (kn && !y->kn) || (w->bo && w->bo[l] && !y->bo) ||
            (w->attn_sinks && w->attn_sinks[l] && !y->sinks) ||
            (w->rms_post_att_weight && w->rms_post_att_weight[l] && !y->post_att) ||
            (w->rms_post_ffn_weight && w->rms_post_ffn_weight[l] && !y->post_ffn))
            FAIL("out of device memory uploading the weights");
    }
    if (m->g4_pw > 0) {
        /* Gemma 4's per-layer embedding projection and its slices' norm, the norm's weight
         * with gemma4_ple_rows' 1 / sqrt(2). */
        const Gemma4Weights *g4 = w->g4;
        const int pd = cfg->ple_dim;
        m->tg4_mp = map_type(g4->model_proj_type[0], vk_q5k_native(vk));
        m->g4_mp = upload_w(m, g4->model_proj[0], g4->model_proj_type[0], m->tg4_mp, dim,
                            m->g4_pw);
        float *pn = (float *)malloc((size_t)pd * sizeof(float));
        for (int i = 0; pn && i < pd; i++) pn[i] = g4->proj_norm[i] * (1.0f / sqrtf(2.0f));
        m->g4_pn = pn ? upload(m, pn, (size_t)pd * 4) : NULL;
        free(pn);
        if (!m->g4_mp || !m->g4_pn)
            FAIL("out of device memory uploading the per-layer embedding projection");
        m->wt_mask |= 1u << m->tg4_mp;
    }
    if (m->last) {
        /* Qwen4 has no output norm: the head's mixer is it (record_q4_head). */
        if (!m->q4) m->rms_final = upload(m, w->rms_final_weight, (size_t)dim * 4);
        if (w->wcls_raw && w->wcls_raw_type == GGUF_TYPE_Q8_0) {
            /* The CPU classifier is the Q8_0 table itself (2026-11-15): the
             * same weights on the GPU, half the bytes of an F16 copy. */
            m->wcls = upload_q8_0(m, w->wcls_raw, dim, m->vocab);
            m->tcls = WT_Q8_0;
        } else if (w->wcls_raw && w->wcls_raw_type == GGUF_TYPE_Q6_K) {
            m->wcls = upload_w(m, w->wcls_raw, WEIGHT_TYPE_Q6K, WT_Q6K, dim, m->vocab);
            m->tcls = WT_Q6K;
        } else if (w->wcls_raw && w->wcls_raw_type == GGUF_TYPE_Q4_K) {
            m->wcls = upload_w(m, w->wcls_raw, WEIGHT_TYPE_Q4K, WT_Q4K, dim, m->vocab);
            m->tcls = WT_Q4K;
        } else {
            m->wcls = upload_cls(m);
            m->tcls = WT_F16;
        }
        m->wt_mask |= 1u << m->tcls;
        if ((!m->q4 && !m->rms_final) || !m->wcls)
            FAIL("out of device memory uploading the classifier");
    }
    if (m->q4 && upload_q4(m) != 0) FAIL("out of device memory uploading the weights");
    /* RoPE tables as the CPU's (qwen3moe_run_state.c): partial rotary (Phi-3) covers the
     * first rot dims only; LongRoPE takes the long factors when the model's context
     * (Config.seq_len, which sizes the CPU's states) passes the original one, the short ones
     * (rope_freq_factors) otherwise, so a part and the CPU rotate alike whatever context the
     * part was fitted to. */
    m->rot = rope_rot(cfg, mc, head_width(cfg, mc));
    const float *ff = cfg->rope_factors_long && cfg->seq_len > cfg->rope_orig_ctx_len
                          ? cfg->rope_factors_long : cfg->rope_freq_factors;
    float *fr = (float *)malloc((size_t)(m->rot / 2) * sizeof(float));
    if (!fr) FAIL("out of memory");
    g_host->rope_freqs(fr, m->rot, cfg->rope_theta, ff, cfg->rope_n_freq_factors);
    m->freq = upload(m, fr, (size_t)(m->rot / 2) * 4);
    free(fr);
    if (w->rope_freq_swa) {
        m->freq_swa = upload(m, w->rope_freq_swa, (size_t)(swa_width(cfg, mc) / 2) * 4);
        if (!m->freq_swa) FAIL("out of device memory (RoPE table)");
    }
    /* The YaRN ramp's bounds, attention.c's expression for the CPU's pass (over the rotated
     * dims, as qwen3moe_attention.c's q3_rope_rotate). */
    if (cfg->rope_yarn_ext_factor != 0.0f) {
        const float pi = 3.14159265358979323846f, log_base = logf(cfg->rope_theta);
        float hdf = (float)m->rot;
        float ctx = (float)cfg->rope_orig_ctx_len;
        float start = floorf(hdf * logf(ctx / (cfg->rope_yarn_beta_fast * 2.0f * pi)) /
                             (2.0f * log_base));
        float end = ceilf(hdf * logf(ctx / (cfg->rope_yarn_beta_slow * 2.0f * pi)) /
                          (2.0f * log_base));
        m->yarn_corr[0] = start < 0.0f ? 0.0f : start > hdf - 1.0f ? hdf - 1.0f : start;
        m->yarn_corr[1] = end < 0.0f ? 0.0f : end > hdf - 1.0f ? hdf - 1.0f : end;
    }
    /* MLA's own RoPE table over its rope width (mla_run_state.c: no frequency factors) and
     * YaRN bounds (mla_attention.c's yarn_corr_dims over rope). */
    if (m->mla) {
        const int rd = m->mla_rope;
        float *mf = (float *)malloc((size_t)(rd / 2) * sizeof(float));
        if (!mf) FAIL("out of memory");
        g_host->rope_freqs(mf, rd, cfg->rope_theta > 0.0f ? cfg->rope_theta : 10000.0f, NULL, 0);
        m->mla_freq = upload(m, mf, (size_t)(rd / 2) * 4);
        free(mf);
        if (!m->mla_freq) FAIL("out of device memory (RoPE table)");
        const float pi = 3.14159265358979323846f, log_base = logf(cfg->rope_theta);
        const float rdf = (float)rd, ctx = (float)cfg->rope_orig_ctx_len;
        float start = floorf(rdf * logf(ctx / (cfg->rope_yarn_beta_fast * 2.0f * pi)) /
                             (2.0f * log_base));
        float end = ceilf(rdf * logf(ctx / (cfg->rope_yarn_beta_slow * 2.0f * pi)) /
                          (2.0f * log_base));
        m->mla_corr[0] = start < 0.0f ? 0.0f : start > rdf - 1.0f ? rdf - 1.0f : start;
        m->mla_corr[1] = end < 0.0f ? 0.0f : end > rdf - 1.0f ? rdf - 1.0f : end;
    }
    /* Absorbed MLA keeps one row a position, K and V at once: no V cache. */
    if (kv_alloc(m) != 0) FAIL("out of device memory (KV cache)");
    if (kv_split_on(m)) {
        const char *why = NULL;
        const double lim = (double)vk_max_buffer(vk, &why) / 1048576.0;
        printf("[GPU] %s, layers %d-%d: KV in %d buffers of up to %d blocks (%.1f MiB each; the "
               "device's largest buffer, %s, is %.1f MiB)\n", vk_device_name(vk), l0, l1 - 1,
               m->kv_nb, m->kv_spb, (double)m->kv_spb * (double)kv_block_bytes(m) / 1048576.0,
               why, lim);
    }
    size_t R = (size_t)max_rows;
    m->x = scratch(m, R * dim * 4); m->xb = scratch(m, R * dim * 4); m->q = scratch(m, R * (size_t)m->qd * 4);
    m->k = scratch(m, R * kvd * 4); m->v = scratch(m, R * kvd * 4); m->att = scratch(m, R * (size_t)m->qd * 4);
    m->hb = scratch(m, R * hid * 4); m->hb2 = scratch(m, R * hid * 4);
    if (m->mla) {
        /* record_mla's rows (VkModel.mla's comment) and mpick: entry r * nq + h is head h.
         * Its (row, head) entries sort into the MoE sort buffers (below). */
        const size_t nq = (size_t)m->nq, kw = (size_t)(m->mla_lora + m->mla_rope);
        const size_t E = R * nq;
        m->mq = scratch(m, E * (size_t)(m->mla_nope + m->mla_rope) * 4);
        m->mqn_s = scratch(m, E * (size_t)m->mla_nope * 4);
        m->mqa_s = scratch(m, E * kw * 4);
        m->mla_in = scratch(m, R * kw * 4);
        m->mlat = scratch(m, E * (size_t)m->mla_lora * 4);
        if (m->mla_ql > 0) m->mqr = scratch(m, R * (size_t)m->mla_ql * 4);
        int *pk = (int *)malloc(E * sizeof(int));
        if (!pk) FAIL("out of memory");
        for (size_t i = 0; i < E; i++) pk[i] = (int)(i % nq);
        m->mpick = upload(m, pk, E * 4);
        free(pk);
        if (!m->mq || !m->mqn_s || !m->mqa_s || !m->mla_in || !m->mlat ||
            (m->mla_ql > 0 && !m->mqr) ||
            !m->mpick)
            FAIL("out of device memory (MLA scratch)");
    }
    if (m->n_sc > 0) {
        /* sconv_state_bytes per slot: scs. */
        m->scs = scratch(m, (size_t)n_slots * (size_t)m->n_sc * (size_t)(m->sc_k - 1) *
                                (size_t)dim * 4);
        m->sbcx = scratch(m, R * 3 * (size_t)dim * 4);
        m->sco = scratch(m, R * (size_t)dim * 4);
        if (!m->scs || !m->sbcx || !m->sco) FAIL("out of device memory (short-conv state)");
    }
    if (m->q35) {
        /* q35_state_bytes per slot: these two. */
        const size_t ns = (size_t)n_slots * (size_t)m->n_lin;
        m->rs = scratch(m, ns * (size_t)m->nv * (size_t)m->ss * (size_t)m->ss * 4);
        m->cs = scratch(m, ns * (size_t)(m->ck - 1) * (size_t)m->conv * 4);
        m->sqkv = scratch(m, R * (size_t)m->conv * 4);
        m->sconv = scratch(m, R * (size_t)m->conv * 4);
        m->sz = scratch(m, R * (size_t)m->vd * 4); m->score = scratch(m, R * (size_t)m->vd * 4);
        m->sbeta = scratch(m, R * (size_t)m->nv * 4); m->salpha = scratch(m, R * (size_t)m->nv * 4);
        m->qg = scratch(m, R * 2 * (size_t)qd * 4);
        m->rb_snap = scratch(m, q35_state_bytes(mc, l0, l1) * (size_t)n_slots);
        m->rb_rec = scratch(m, (size_t)n_slots * (size_t)m->n_lin * VK_Q35_RB_ROWS *
                                   (size_t)(m->conv + 2 * m->nv) * 4);
        m->rb_p0 = (int *)calloc((size_t)n_slots * 6, sizeof(int));
        if (m->rb_p0) {
            m->rb_n = m->rb_p0 + n_slots; m->rb_pos = m->rb_n + n_slots;
            m->rb_rows = m->rb_pos + n_slots; m->rb_step = m->rb_rows + n_slots;
            m->rb_snapped = m->rb_step + n_slots;
            for (int sl = 0; sl < n_slots; sl++) m->rb_step[sl] = -1;
        }
        if (!m->rs || !m->cs || !m->sqkv || !m->sconv || !m->sz || !m->score || !m->sbeta ||
            !m->salpha || !m->qg || !m->rb_snap || !m->rb_rec || !m->rb_p0)
            FAIL("out of device memory (recurrent state or scratch)");
    }
    if (m->g4_pw > 0) {
        /* Gemma 4's per-layer embeddings: the step's token rows (host-staged), the rows the
         * projection and they make, and each layer's gate. */
        m->g4_tok = vk_buf_new(vk, R * (size_t)m->g4_pw * 4, VK_BUF_UPLOAD);
        m->g4_ple = scratch(m, R * (size_t)m->g4_pw * 4);
        m->g4_gate = scratch(m, R * (size_t)cfg->ple_dim * 4);
        if (!m->g4_tok || !m->g4_ple || !m->g4_gate)
            FAIL("out of device memory (per-layer embedding scratch)");
        m->device_bytes += vk_buf_size(m->g4_tok);
    }
    if (m->q4) {
        /* The step's streams and mixer scratch; the n-gram embedding's rows and each slot's
         * conv ring ((k - 1) ngram + 1 rows, ple_conv.comp), zeroed: a position past a gap
         * in its slot reads a ring row its sequence never wrote. */
        const size_t W = (size_t)m->wide, lr = (size_t)m->lr, hc = (size_t)m->q4_hc;
        m->res = scratch(m, R * W * 4); m->xn = scratch(m, R * W * 4);
        m->lo = scratch(m, R * (lr + hc) * 4); m->lrb = scratch(m, R * lr * 4);
        m->gate = scratch(m, R * W * 4); m->inj = scratch(m, R * hc * 4);
        if (!m->res || !m->xn || !m->lo || !m->lrb || !m->gate || !m->inj)
            FAIL("out of device memory (hyper-connection scratch)");
        if (m->qsa_layers > 0) {
            /* The indexer's keys a layer and slot, and the step's rows' scratch. */
            const size_t L = (size_t)m->qsa_layers, S = (size_t)n_slots, d = (size_t)m->qsa_d;
            const size_t nb = (size_t)max_seq / (size_t)m->qsa_ratio + 1;
            m->qsa_raw = scratch(m, L * S * (size_t)max_seq * d * 4);
            m->qsa_pool = scratch(m, L * S * nb * d * 4);
            m->qsa_kr = scratch(m, R * d * 4);
            m->qsa_q = scratch(m, R * (size_t)m->qsa_h * d * 4);
            m->qsa_score = scratch(m, R * nb * 4);
            m->qsa_sel = scratch(m, R * (size_t)m->qsa_stride * 4);
            m->qsa_nsel = scratch(m, R * 4);
            if (!m->qsa_raw || !m->qsa_pool || !m->qsa_kr || !m->qsa_q || !m->qsa_score ||
                !m->qsa_sel || !m->qsa_nsel)
                FAIL("out of device memory (sparse attention indexer)");
        }
        if (m->ple >= 0) {
            const size_t kr = (size_t)(m->q4->conv_k - 1) * (size_t)m->q4->ngram + 1;
            m->pkey = scratch(m, R * W * 4); m->pval = scratch(m, R * dim * 4);
            m->pgv = scratch(m, R * W * 4); m->pcn = scratch(m, R * W * 4);
            m->ple_hist = scratch(m, (size_t)n_slots * kr * W * 4);
            m->pemb = vk_buf_new(vk, R * (size_t)m->ple_w * 4, VK_BUF_UPLOAD);
            m->q4_tok = (int *)calloc((size_t)n_slots * Q4_TOKS, sizeof(int));
            /* The draft undo's copies of both rings (rb_ple, rb_tok). */
            m->rb_ple = scratch(m, (size_t)n_slots * (kr + VK_Q35_RB_ROWS) * W * 4);
            m->rb_tok = (int *)calloc((size_t)n_slots * (Q4_TOKS + VK_Q35_RB_ROWS), sizeof(int));
            if (!m->pkey || !m->pval || !m->pgv || !m->pcn || !m->ple_hist || !m->pemb ||
                !m->q4_tok || !m->rb_ple || !m->rb_tok)
                FAIL("out of device memory (n-gram embedding scratch)");
            m->device_bytes += vk_buf_size(m->pemb);
            const size_t hb = (size_t)n_slots * kr * W * 4;
            VkBuf *z = vk_buf_new(vk, hb, VK_BUF_UPLOAD);
            void *zp = z ? vk_buf_map(z) : NULL;
            if (zp) memset(zp, 0, hb);
            int zok = zp && vk_begin(vk) == 0;
            if (zok) vk_copy(vk, z, 0, m->ple_hist, 0, hb);
            zok = zok && vk_submit_wait(vk) == 0;
            vk_buf_free(vk, z);
            if (!zok) FAIL("could not clear the n-gram conv history");
        }
    }
    if (m->tr_wide > 0) {
        m->xr = scratch(m, TR_REGIONS * R * (size_t)m->tr_wide * 4);
        if (!m->xr) FAIL("out of device memory (trellis scratch)");
        /* Prompt steps dequantize one trellis matrix at a time: to F16
         * for matmul_cm, to F32 for the f32 matmuls (mm_tr). */
        const size_t es = m->p_matmul_cm ? 2 : 4;
        size_t big = 0;
        for (int i = 0; i < m->n_layers; i++)
            for (int j = 0; j < 7; j++) {
                const VkTr *t = m->L[i].tr[j];
                if (t && (size_t)t->n * (size_t)t->d * es > big) big = (size_t)t->n * (size_t)t->d * es;
            }
        if (max_rows > TR_MV_ROWS) {
            m->trh = scratch(m, big);
            if (!m->trh) FAIL("out of device memory (trellis scratch)");
        }
    }
    /* moe_sort's buffers: the experts' (row, pick) entries, and MLA's (row, head) ones
     * (record_mla), at the larger of the two counts. */
    if (m->moe_pipes || m->mla) {
        const size_t Ee = m->moe_pipes ? R * (size_t)m->top_k : 0;
        const size_t Em = m->mla ? R * (size_t)m->nq : 0;
        const size_t Es = Ee > Em ? Ee : Em, ns = (size_t)(m->ne > m->nq ? m->ne : m->nq);
        const int tl = m->moe_pipes ? moe_tiles((int)Ee, m->ne) : 0;
        const int tm = m->mla ? moe_tiles((int)Em, m->nq) : 0;
        m->eid = scratch(m, Es * 4); m->exr = scratch(m, Es * 4); m->eer = scratch(m, Es * 4);
        m->eofs = scratch(m, (ns + 1) * 4);
        m->etl = scratch(m, (size_t)(tl > tm ? tl : tm) * 4);
        if (!m->eid || !m->exr || !m->eer || !m->eofs || !m->etl)
            FAIL("out of device memory (MoE scratch)");
    }
    if (m->moe_pipes) {
        /* Per (row, pick) entry: the expert's hidden pair and its output. */
        size_t E = R * (size_t)m->top_k;
        m->rlog = scratch(m, R * (size_t)m->ne * 4);
        m->pick = scratch(m, E * 4); m->wgt = scratch(m, E * 4);
        m->eh = scratch(m, E * (size_t)m->ehid * 4); m->eh2 = scratch(m, E * (size_t)m->ehid * 4);
        m->ey = scratch(m, E * (size_t)dim * 4);
        if (m->shid > 0) {
            m->shy = scratch(m, R * dim * 4);
            m->shl = scratch(m, R * 4);
            if (!m->shy || !m->shl) FAIL("out of device memory (MoE scratch)");
        }
        if (m->g4moe) {
            m->g4a = scratch(m, R * dim * 4);
            m->g4b = scratch(m, R * dim * 4);
            if (!m->g4a || !m->g4b) FAIL("out of device memory (MoE scratch)");
        }
        if (!m->rlog || !m->pick || !m->wgt || !m->eid || !m->exr || !m->eer || !m->eofs ||
            !m->etl || !m->eh ||
            !m->eh2 || !m->ey)
            FAIL("out of device memory (MoE scratch)");
    }
    if (m->p_quant) {
        size_t wide = (size_t)(hid > dim ? hid : dim);
        size_t rq = m->p_matmul_q8 || R < (size_t)m->mv_rows_q8 ? R : (size_t)m->mv_rows_q8;
        if ((size_t)qd > wide) wide = (size_t)qd;   /* att, Qwen3's wide heads */
        if ((size_t)m->vd > wide) wide = (size_t)m->vd;   /* Qwen3.5's recurrence output */
        if ((size_t)m->wide > wide) wide = (size_t)m->wide;   /* Qwen4's streams (xn) */
        if ((size_t)m->ple_w > wide) wide = (size_t)m->ple_w;   /* its n-gram rows */
        m->xq = scratch(m, rq * wide + rq * (wide / 32) * 8);   /* codes, scales, sums */
        if (!m->xq) FAIL("out of device memory (KV cache or scratch)");
    }
    /* Logits are written to device memory and copied out in one transfer:
     * a shader writing straight to host-visible memory goes over PCIe
     * element by element (3.7 ms per step for Qwen2.5's 152k vocabulary on
     * an A10G). A part that does not end the model hands on its hidden
     * states the same way. */
    if (m->last) {
        m->logits = scratch(m, (R < LOGIT_ROWS ? R : LOGIT_ROWS) * (size_t)m->vocab * 4);
        m->logits_host = vk_buf_new(vk, R * (size_t)m->vocab * 4, VK_BUF_READBACK);
    }
    /* The MoE split reads each host layer's rows back here too. */
    if (!m->last || m->host) m->hidden_host = vk_buf_new(vk, R * (size_t)dim * 4, VK_BUF_READBACK);
    /* x rows, then pos, slot, attn_rows blocks (2 per row at most) and
     * attn's row map, R ints each but blocks; then the rows' block tables
     * (stage_tables): R offsets, and max_blocks entries for each slot a step
     * may hold. */
    m->tbl_off = R * (size_t)dim * 4 + 5 * R * 4;
    const size_t tbl_seqs = (size_t)(n_slots < max_rows ? n_slots : max_rows);
    /* With sliding blocks their tables follow, in a region of the same size. */
    m->tbl_swa = (R + tbl_seqs * (size_t)m->max_blocks) * 4;
    m->meta = vk_buf_new(vk, m->tbl_off + (m->swa ? 2 : 1) * m->tbl_swa, VK_BUF_UPLOAD);
    if (!m->freq || !m->kc || (!m->vc && !m->mla) || !m->x || !m->xb || !m->q || !m->k || !m->v ||
        !m->att || !m->hb || !m->hb2 || (m->last && (!m->logits || !m->logits_host)) ||
        ((!m->last || m->host) && !m->hidden_host) || !m->meta)
        FAIL("out of device memory (KV cache or scratch)");
    if (m->attn_kind == VK_ATTN_GQA && vk_model_set_attention(m, VK_ATTN_GQA) != 0)
        FAIL("out of device memory (attention scratch)");
    m->device_bytes += vk_buf_size(m->logits_host) + vk_buf_size(m->hidden_host) + vk_buf_size(m->meta);
    if (m->kq_probe) {
        kq_shape_probe(m, WT_Q4K, 0, "matmul_kq_cm_q4k");
        kq_shape_probe(m, WT_Q5K, 3, "matmul_kq_cm_q5k");
    }
    kq_cs_probe(m);
    /* Per part, as cu_model's "[GPU] <device>, layers a-b:" line (auto's probe parts too). */
    if (m->q5k_n)
        printf("[GPU] %s, layers %d-%d: %d Q5_K projection%s %s\n", vk_device_name(vk), l0,
               l0 + m->n_layers - 1, m->q5k_n, m->q5k_n == 1 ? "" : "s",
               m->q5k_own ? "in their own format (native Q5_K)" : "as a Q8_0 copy");
    if (host && host->stream_rows) *host->stream_rows = stream_setup(m);
    if (host) m->ov_rows = overlap_setup(m);
    const char *cwhy = NULL;
    if (host && cache_setup(m, &cwhy) != 0) FAIL(cwhy);
    vk_busy_reset(vk);   /* /metrics counts steps, not the weight upload */
    return m;
}

size_t vk_model_device_bytes(const VkModel *m) { return m ? m->device_bytes : 0; }
int vk_model_kq_probed(const VkModel *m, int q5k) { return m ? m->kq_probed[q5k != 0] : -1; }
int vk_model_q5k_form(const VkModel *m, int *own) {
    if (own) *own = m ? m->q5k_own : 0;
    return m ? m->q5k_n : 0;
}

int vk_model_device_lost(VkModel *m) { return m ? vk_device_lost(m->vk) : 0; }

/* The parts' layers with Qwen4's indexer among [l0, l1): the full ones of a model with
 * one (mc->qsa_ratio set only for Qwen4's files). */
static int qsa_layer_count(const MoEConfig *mc, int l0, int l1) {
    int n = 0;
    for (int l = l0; mc && mc->qsa_ratio > 0 && mc->qsa_dim > 0 && l < l1; l++)
        n += !q35_lin(mc, l);
    return n;
}

/* The bytes a position adds to a part's indexer keys: a raw key a layer (qsa_raw; the
 * pooled keys, max_seq / ratio + 1 blocks a slot, are in q4_dev_bytes). */
static size_t qsa_bytes_per_pos(const MoEConfig *mc, int layers) {
    return (size_t)layers * (size_t)(layers > 0 ? mc->qsa_dim : 0) * 4;
}

size_t vk_model_kv_bytes_per_pos(const Config *cfg, const MoEConfig *mc, int l0, int l1, int kv) {
    if (!cfg || l0 < 0 || l1 <= l0) return 0;
    const PartShape ps = part_shape(cfg, mc, l0, l1);
    /* K and V a position, or MLA's one row that is both (record_mla). */
    const size_t copies = mc && mc->has_mla ? 1 : 2;
    return copies * ps.pos_elems * kv_sixteenths(kv_kind(kv, ps.q8_hd)) / 16 +
           qsa_bytes_per_pos(mc, qsa_layer_count(mc, l0, l1));
}

size_t vk_model_kv_bytes_per_pos_swa(const Config *cfg, const MoEConfig *mc, int l0, int l1,
                                     int kv) {
    if (!cfg || l0 < 0 || l1 <= l0 || (mc && mc->has_mla)) return 0;
    const PartShape ps = part_shape(cfg, mc, l0, l1);
    if (ps.pos_elems_swa == 0 || ps.pos_elems_swa == ps.pos_elems) return 0;
    return 2 * ps.pos_elems_swa * kv_sixteenths(kv_kind(kv, ps.q8_hd)) / 16;
}

size_t vk_model_swa_fixed_bytes(const Config *cfg, const MoEConfig *mc, int l0, int l1,
                                int n_slots, int max_seq, int max_rows) {
    if (vk_model_kv_bytes_per_pos_swa(cfg, mc, l0, l1, VK_KV_F16) == 0) return 0;
    /* meta's second tables region (vk_model_create_swa). */
    const size_t R = (size_t)max_rows, seqs = (size_t)n_slots < R ? (size_t)n_slots : R;
    return (R + seqs * (((size_t)max_seq + VK_KV_BS - 1) / VK_KV_BS)) * 4;
}

int vk_model_kv_kind(const VkModel *m) { return m ? m->kvt : VK_KV_F16; }

/* The device bytes upload_proj makes for projection src (n inputs, d
 * rows) of loader type t: the shaders' type as map_type picks it (q5k:
 * vk_q5k_native's answer), at its
 * device layout (Q8_0 as quants then scales, Q6_K split, ternary rows
 * padded to 16 bytes and the scale, a trellis matrix by tr_layout). */
static size_t proj_dev_bytes(const void *src, int t, int q5k, int n, int d) {
    const int wt = map_type(t, q5k);
    if (wt == WT_TERN) return (size_t)d * ((packed_bytes((size_t)n) + 15) & ~(size_t)15) + 16;
    if (wt == WT_TR) {
        const TrMatrix *tm = (const TrMatrix *)src;
        VkTr tr;
        memset(&tr, 0, sizeof(tr));
        return tr_rht_factor(tm->n, &tr.a, &tr.p) == 0 ? tr_layout(&tr, tm) : 0;
    }
    return device_weight_bytes(wt, n, d);
}

/* What upload_linear uploads for Qwen3.5's linear layer l. */
/* An MLA layer's attention weights as upload_mla stores them (q5k as proj_dev_bytes). */
static size_t mla_dev_bytes(const TransformerWeights *w, const MoEConfig *mc, int l, int dim,
                            int nq, int q5k) {
    const int lora = mc->kv_lora_rank, rope = mc->qk_rope_head_dim, nope = mc->qk_nope_head_dim;
    const int vd = mc->v_head_dim, ql = mc->q_lora_rank > 0 ? mc->q_lora_rank : 0;
    const int qw = nope + rope;
    size_t b = 0;
    if (ql > 0) {
        b += proj_dev_bytes(w->mla_wq_a[l], w->mla_wq_a_type[l], q5k, dim, ql);
        b += (size_t)ql * 4;
        b += proj_dev_bytes(w->mla_wq_b[l], w->mla_wq_b_type[l], q5k, ql, nq * qw);
    } else {
        b += proj_dev_bytes(w->mla_wq[l], w->mla_wq_type[l], q5k, dim, nq * qw);
    }
    b += proj_dev_bytes(w->mla_wkv_a[l], w->mla_wkv_a_type[l], q5k, dim, lora + rope);
    b += (size_t)lora * 4;
    b += (size_t)nq * device_weight_bytes(mla_stack_type(w->mla_wk_b_type[l]), nope, lora);
    b += (size_t)nq * device_weight_bytes(mla_stack_type(w->mla_wv_b_type[l]), lora, vd);
    b += proj_dev_bytes(w->wo[l], w->wo_type[l], q5k, nq * vd, dim);
    return b;
}

static size_t q35_linear_dev_bytes(const TransformerWeights *w, const MoEConfig *mc, int l,
                                   int dim, int q5k) {
    const int ss = mc->ssm_state_size, nv = mc->ssm_time_step_rank, vd = mc->ssm_inner_size;
    const int conv = 2 * mc->ssm_group_count * ss + vd;
    const int n[5] = { dim, dim, dim, dim, vd }, d[5] = { conv, vd, nv, nv, dim };
    size_t b = 0;
    for (int k = 0; k < 5; k++)
        b += device_weight_bytes(map_type(w->q35_ssm_type[k][l], q5k), n[k], d[k]);
    return b + ((size_t)conv * (size_t)mc->ssm_conv_kernel + 2 * (size_t)nv + (size_t)ss) * 4;
}

/* What vk_model_create_split uploads for layer l: its projections (every
 * layer's FFN as dense matrices, or its experts and router, or none for
 * a host FFN layer), norms, biases and QK-norm weights. q5k: as
 * proj_dev_bytes. es: the bytes an
 * element of a trellis matrix's prompt-step copy takes; *tr_big grows to
 * the largest such copy and *tr_wide to the widest trellis input. */
static size_t layer_dev_bytes(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                              int l, int host, int q5k, size_t es, size_t *tr_big,
                              int *tr_wide) {
    const int dim = cfg->dim, hd = layer_hd(cfg, mc, l);
    const int hid = w->ffn_dim ? w->ffn_dim[l] : cfg->hidden_dim;   /* as Layer.hid */
    const int qd = hd * cfg->n_heads, kvd = hd * layer_nk(cfg, mc, l);
    const int moe = mc && moe_layer_is_moe(mc, l);
    const void *src[7] = { w->wq[l], w->wk[l], w->wv[l], w->wo[l], w->w1[l], w->w2[l], w->w3[l] };
    const int ty[7] = { w->wq_type[l], w->wk_type[l], w->wv_type[l], w->wo_type[l],
                        w->w1_type[l], w->w2_type[l], w->w3_type[l] };
    const int nin[7] = { dim, dim, dim, qd, dim, hid, dim };
    const int q35 = mc && mc->has_linear_attn, lin = q35_lin(mc, l);
    const int dout[7] = { q35 ? 2 * qd : qd, kvd, kvd, dim, hid, dim, hid };
    size_t b = 0;
    /* Step 1: the projections, as upload_proj stores them (a Gated
     * DeltaNet layer's: upload_linear's). */
    if (lin) b += q35_linear_dev_bytes(w, mc, l, dim, q5k);
    if (moe_layer_is_sconv(mc, l)) {   /* upload_sconv's */
        const NemoShortConv *C = &w->nemo->layers[l].conv;
        b += device_weight_bytes(map_type(C->in_type, q5k), dim, 3 * dim);
        b += device_weight_bytes(map_type(C->out_type, q5k), dim, dim);
        b += (size_t)dim * (size_t)w->nemo->conv_len * 4;
    }
    const int mla = mc && mc->has_mla;
    if (mla) b += mla_dev_bytes(w, mc, l, dim, cfg->n_heads, q5k);
    for (int i = 0; i < 7; i++) {
        if (ty[i] == WEIGHT_TYPE_TRELLIS && nin[i] > *tr_wide) *tr_wide = nin[i];
        /* No attn_v: V from K (Gemma 4); none of the four on a Gated DeltaNet layer, no K or
         * V on a layer that reads another's KV; a MoE layer's dense branch only on Gemma 4's
         * GPU layers (upload_g4_moe). */
        if ((i >= 4 && moe && (host || !g4_moe(w))) || !src[i] || (i < 4 && (lin || mla)) ||
            ((i == 1 || i == 2) && config_kv_source(cfg, l) != l))
            continue;
        b += proj_dev_bytes(src[i], ty[i], q5k, nin[i], dout[i]);
        if (ty[i] == WEIGHT_TYPE_TRELLIS) {
            const TrMatrix *tm = (const TrMatrix *)src[i];
            size_t copy = (size_t)tm->n * (size_t)tm->d * es;
            if (copy > *tr_big) *tr_big = copy;
        }
    }
    /* Step 2: the routed experts (upload_experts), unless the host runs
     * this layer's FFN. */
    if (moe && !host) {
        const size_t ne = (size_t)mc->num_experts;
        const int eh = mc->expert_hidden_dim;
        const int a = expert_type(w->expert_w13_quant_per_layer[l]);
        const int c = expert_type(w->expert_w2_quant_per_layer[l]);
        b += ne * (size_t)dim * 4;
        b += 2 * ne * device_weight_bytes(a, dim, eh) + ne * device_weight_bytes(c, eh, dim);
        if (w->moe_gate_b && w->moe_gate_b[l]) b += ne * 4;
        if (w->moe_probs_b && w->moe_probs_b[l]) b += ne * 4;
        if (w->moe_b1 && w->moe_b1[l]) b += ne * (size_t)eh * 4;
        if (w->moe_b3 && w->moe_b3[l]) b += ne * (size_t)eh * 4;
        if (w->moe_b2 && w->moe_b2[l]) b += ne * (size_t)dim * 4;
        if (g4_moe(w)) b += ne * 4 + 4 * (size_t)dim * 4;   /* esc; rsc, pre2, pn1, pn2 */
        if (has_shared(w, mc, l)) {   /* as record_moe's upload of it */
            const int sh = mc->shared_expert_hidden_dim;
            b += proj_dev_bytes(NULL, shared_type(w->shared_w1_type_per_layer[l]), q5k, dim, sh);
            b += proj_dev_bytes(NULL, shared_type(w->shared_w3_type_per_layer[l]), q5k, dim, sh);
            b += proj_dev_bytes(NULL, shared_type(w->shared_w2_type_per_layer[l]), q5k, sh, dim);
            if (w->moe_shared_gate && w->moe_shared_gate[l]) b += (size_t)dim * 4;
        }
    }
    /* Step 3: the norms (Qwen4's mixers are its norms: q4_dev_bytes), biases and QK-norm
     * weights. */
    if (!w->q4) b += 2 * (size_t)dim * 4;
    /* MLA keeps its latent's norm in rms_attn_sub_norm (mla_dev_bytes counts it). */
    if (!mla && w->rms_attn_sub_norm && w->rms_attn_sub_norm[l]) b += (size_t)qd * 4;
    if (w->rms_ffn_sub_norm && w->rms_ffn_sub_norm[l]) b += (size_t)hid * 4;
    if (w->rms_post_att_weight && w->rms_post_att_weight[l]) b += (size_t)dim * 4;
    if (w->rms_post_ffn_weight && w->rms_post_ffn_weight[l]) b += (size_t)dim * 4;
    if (w->bq && w->bq[l]) b += (size_t)qd * 4;
    if (w->bk && w->bk[l]) b += (size_t)kvd * 4;
    if (w->bv && w->bv[l]) b += (size_t)kvd * 4;
    if (w->bo && w->bo[l]) b += (size_t)dim * 4;
    if (w->attn_sinks && w->attn_sinks[l]) b += (size_t)cfg->n_heads * 4;
    if (qk_norm(w, mc, l, 0)) b += (size_t)hd * 4;
    if (qk_norm(w, mc, l, 1)) b += (size_t)hd * 4;
    if (cfg->ple_dim > 0) {   /* the per-layer embedding tail (inp_gate, proj, post_norm) */
        const Gemma4Weights *g4 = w->g4;
        b += proj_dev_bytes(g4->gate[l], g4->gate_type[l], q5k, dim, cfg->ple_dim);
        b += proj_dev_bytes(g4->proj[l], g4->proj_type[l], q5k, cfg->ple_dim, dim);
        b += (size_t)dim * 4;
    }
    return b;
}

/* What upload_q4 uploads for Qwen4 (a part holds every layer), and its step scratch for R
 * rows, n-gram rows and n_slots slots' conv rings, as vk_model_create_split makes them;
 * the indexer's pooled keys for max_seq positions too (its raw keys are per position:
 * vk_model_kv_bytes_per_pos). */
static size_t q4_dev_bytes(const Config *cfg, const MoEConfig *mc, const Qwen4Weights *q,
                           int q5k, size_t R, int n_slots, int max_seq) {
    const size_t W = (size_t)q->hc * (size_t)cfg->dim, lr = (size_t)q->low_rank;
    const size_t hc = (size_t)q->hc, dim = (size_t)cfg->dim;
    size_t b = 0;
    for (int j = 0; j <= 2 * cfg->n_layers; j++) {
        const int head = j == 2 * cfg->n_layers;
        const Qwen4Mixer *x = head ? &q->head : j % 2 ? &q->ffn[j / 2] : &q->attn[j / 2];
        b += W * 4;
        b += proj_dev_bytes(x->down, x->down_type, q5k, (int)W, (int)(lr + (head ? 0 : hc)));
        b += proj_dev_bytes(x->up, x->up_type, q5k, (int)lr, (int)W);
    }
    b += R * (3 * W + 2 * lr + 2 * hc) * 4;   /* res, xn, gate; lo, lrb; inj */
    if (q->ple_layer >= 0) {
        const size_t pw = (size_t)q->n_heads * (size_t)q->row_dim;
        const size_t kr = (size_t)(q->conv_k - 1) * (size_t)q->ngram + 1;
        b += proj_dev_bytes(q->key, q->key_type, q5k, (int)pw, (int)W);
        b += proj_dev_bytes(q->value, q->value_type, q5k, (int)pw, (int)dim);
        b += (3 + (size_t)q->conv_k) * W * 4;               /* the norms and conv taps */
        b += R * (3 * W + dim + pw) * 4;                     /* pkey, pgv, pcn, pval, pemb */
        b += (size_t)n_slots * kr * W * 4;                   /* the conv rings */
        b += (size_t)n_slots * (kr + VK_Q35_RB_ROWS) * W * 4;   /* their undo copies */
    }
    const int ql = q->qsa ? qsa_layer_count(mc, 0, cfg->n_layers) : 0;
    for (int l = 0; ql > 0 && l < cfg->n_layers; l++) {
        const Qwen4Indexer *ix = &q->qsa[l];
        if (q35_lin(mc, l)) continue;
        b += proj_dev_bytes(ix->k_proj, ix->k_type, q5k, cfg->dim, mc->qsa_dim);
        b += proj_dev_bytes(ix->q_proj, ix->q_type, q5k, cfg->dim, mc->qsa_heads * mc->qsa_dim);
        b += 2 * (size_t)mc->qsa_dim * 4;                   /* the two norms */
    }
    if (ql > 0) {
        const size_t d = (size_t)mc->qsa_dim, nb = (size_t)max_seq / (size_t)mc->qsa_ratio + 1;
        const size_t stride = (size_t)mc->qsa_top_k + (size_t)mc->qsa_ratio - 1;
        b += (size_t)ql * (size_t)n_slots * nb * d * 4;     /* the pooled keys */
        b += R * (d + (size_t)mc->qsa_heads * d + nb + stride + 1) * 4;   /* kr, q, score, sel */
    }
    return b;
}

/* The classifier as the last part stores it: a Q8_0, Q6_K or Q4_K table
 * as the file has it, anything else as F16 (upload_cls). */
static size_t head_dev_bytes(const TransformerWeights *w, int dim, int vocab) {
    const int t = !w->wcls_raw ? -1 : w->wcls_raw_type;
    if (t == GGUF_TYPE_Q8_0) return device_weight_bytes(WT_Q8_0, dim, vocab);
    if (t == GGUF_TYPE_Q6_K) return device_weight_bytes(WT_Q6K, dim, vocab);
    if (t == GGUF_TYPE_Q4_K) return device_weight_bytes(WT_Q4K, dim, vocab);
    return (size_t)vocab * (size_t)dim * 2;
}

size_t vk_model_fixed_bytes(const VkCtx *vk, const Config *cfg, const TransformerWeights *w,
                            const MoEConfig *mc, int l0, int l1, int n_slots, int max_seq,
                            int max_rows, int attn, const unsigned char *host, int host_bufs) {
    if (!cfg || !w || l0 < 0 || l1 <= l0 || l1 > cfg->n_layers || max_seq < 1 || max_rows < 1 ||
        n_slots < 1)
        return 0;
    const size_t R = (size_t)max_rows, dim = (size_t)cfg->dim, hid = (size_t)cfg->hidden_dim;
    const PartShape ps = part_shape(cfg, mc, l0, l1);
    const size_t V = (size_t)cfg->vocab_size, hd = (size_t)ps.hd;
    const size_t nq = (size_t)cfg->n_heads, qd = hd * nq, kvd = (size_t)ps.kvd;
    const int last = l1 == cfg->n_layers;
    /* Step 1: the weights, the head on the last part, the RoPE table. */
    size_t total = 0, tr_big = 0;
    int tr_wide = 0;
    const size_t es = vk_has_coopmat(vk) ? 2 : 4;
    for (int l = l0; l < l1; l++)
        total += layer_dev_bytes(cfg, w, mc, l, host_layer(host, l), vk_q5k_native(vk), es, &tr_big,
                                 &tr_wide);
    if (last) total += (w->q4 ? 0 : dim * 4) + head_dev_bytes(w, cfg->dim, cfg->vocab_size);
    if (w->q4) total += q4_dev_bytes(cfg, mc, w->q4, vk_q5k_native(vk), R, n_slots, max_seq);
    if (cfg->ple_dim > 0 && l0 == 0) {
        /* Gemma 4's per-layer embeddings: the projection and its norm, the step's token
         * rows, its rows and a layer's gate (vk_model_create_split). */
        const size_t pd = (size_t)cfg->ple_dim, pw = (size_t)cfg->n_layers * pd;
        const Gemma4Weights *g4 = w->g4;
        total += proj_dev_bytes(g4->model_proj[0], g4->model_proj_type[0], vk_q5k_native(vk),
                                cfg->dim, (int)pw);
        total += pd * 4 + 2 * R * pw * 4 + R * pd * 4;
    }
    total += (size_t)rope_rot(cfg, mc, head_width(cfg, mc)) / 2 * 4;
    if (w->rope_freq_swa) total += (size_t)swa_width(cfg, mc) / 2 * 4;   /* freq_swa (Gemma 3, 4) */
    /* Step 2: the step scratch for R rows, as vk_model_create_split makes
     * it. The 8-bit input codes are taken at R rows wherever the device
     * has integer dots (an upper bound: without an int8 matmul the part
     * quantizes at most mv_rows_q8 rows at a time). */
    total += R * (2 * dim + 2 * qd + 2 * kvd + 2 * hid) * 4;
    if (tr_wide > 0) {
        const char *e = getenv("DAVROS_VK_TR_MV_ROWS");
        total += TR_REGIONS * R * (size_t)tr_wide * 4;
        if (max_rows > (e ? atoi(e) : TR_MV_ROWS)) total += tr_big;
    }
    /* A MoE part makes the expert scratch whenever it may run experts:
     * its own, or a split's streamed or cached ones (taken as always). */
    /* The sort buffers (eid, exr, eer, eofs, the tile list) at the larger of the experts' and
     * MLA's entry counts, as vk_model_create_split makes them. */
    const int mla = mc && mc->has_mla, moe = mc && mc->is_moe;
    if (moe || mla) {
        const size_t Ee = moe ? R * (size_t)mc->num_experts_per_tok : 0, Em = mla ? R * nq : 0;
        const size_t ne = moe ? (size_t)mc->num_experts : 0, Es = Ee > Em ? Ee : Em;
        const size_t ns = ne > nq ? ne : nq;
        const int tl = moe ? moe_tiles((int)Ee, (int)ne) : 0;
        const int tm = mla ? moe_tiles((int)Em, (int)nq) : 0;
        total += 3 * Es * 4 + (ns + 1) * 4 + (size_t)(tl > tm ? tl : tm) * 4;
    }
    if (mla) {   /* record_mla's rows and mpick */
        const size_t E = R * nq, lora = (size_t)mc->kv_lora_rank;
        const size_t rope = (size_t)mc->qk_rope_head_dim;
        const size_t nope = (size_t)mc->qk_nope_head_dim;
        total += E * (nope + rope + nope + lora + rope + lora + 1) * 4 + R * (lora + rope) * 4;
        if (mc->q_lora_rank > 0) total += R * (size_t)mc->q_lora_rank * 4;
        total += (size_t)mc->qk_rope_head_dim / 2 * 4;   /* mla_freq */
    }
    if (moe) {
        const size_t E = R * (size_t)mc->num_experts_per_tok, ne = (size_t)mc->num_experts;
        total += R * ne * 4 + 2 * E * 4;   /* rlog, pick, wgt */
        total += E * (2 * (size_t)mc->expert_hidden_dim + dim) * 4;
        int shared = 0;
        for (int l = l0; l < l1; l++) shared |= !host_layer(host, l) && has_shared(w, mc, l);
        if (shared) total += R * (dim + 1) * 4;   /* shy, shl */
        int g4 = 0;
        for (int l = l0; l < l1; l++) g4 |= !host_layer(host, l) && g4_moe(w);
        if (g4) total += 2 * R * dim * 4;   /* g4a, g4b */
    }
    /* Qwen3.5: each slot's recurrent state and conv history, the linear
     * layers' scratch and the full layers' [Q | gate] rows. */
    size_t q35vd = 0;
    if (mc && mc->has_linear_attn) {
        const size_t conv = 2 * (size_t)mc->ssm_group_count * (size_t)mc->ssm_state_size +
                            (size_t)mc->ssm_inner_size;
        q35vd = (size_t)mc->ssm_inner_size;
        /* The state, its draft-undo snapshot and the undo's row record. */
        size_t lin = 0;
        for (int l = l0; l < l1; l++) lin += (size_t)q35_lin(mc, l);
        total += 2 * q35_state_bytes(mc, l0, l1) * (size_t)n_slots;
        total += (size_t)n_slots * lin * VK_Q35_RB_ROWS *
                 (conv + 2 * (size_t)mc->ssm_time_step_rank) * 4;
        total += R * (2 * conv + 2 * q35vd + 2 * (size_t)mc->ssm_time_step_rank + 2 * qd) * 4;
    }
    /* LFM2: each slot's short-conv history and the conv layers' rows (sbcx, sco). */
    if (mc && mc->sconv_layers) {
        size_t sc = 0;
        for (int l = l0; l < l1; l++) sc += (size_t)moe_layer_is_sconv(mc, l);
        total += (size_t)n_slots * sc * (size_t)(w->nemo->conv_len - 1) * dim * 4;
        total += R * 4 * dim * 4;
    }
    if (!vk || vk_has_idot(vk)) {
        size_t wide = hid > dim ? hid : dim;
        if (qd > wide) wide = qd;
        if (q35vd > wide) wide = q35vd;
        if (w->q4 && (size_t)w->q4->hc * dim > wide) wide = (size_t)w->q4->hc * dim;
        if (w->q4 && (size_t)w->q4->n_heads * (size_t)w->q4->row_dim > wide)
            wide = (size_t)w->q4->n_heads * (size_t)w->q4->row_dim;
        total += R * wide + R * (wide / 32) * 8;
    }
    /* Step 3: attention's split-K partials made at create: attn_rows' for
     * a head part whose context reaches its split, GQA's when create takes
     * the GQA kernel (attn_at_create). NB: a switch to GQA after create
     * (vk_model_set_attention) takes those partials from what the part
     * leaves free, and the part keeps head attention without room. */
    int rctx, rchunk, rwgs;
    const int gqa = !mla && attn_at_create(attn, cfg->n_heads, min_kv_heads(cfg)) == VK_ATTN_GQA;
    if ((hd == 64 || hd == 128) && !ps.mixed && !rows_split_conf(&rctx, &rchunk, &rwgs) &&
        max_seq >= rctx && !gqa)
        total += R * nq * ROWS_MAX_SPLIT * (hd + 2) * 4;
    if (gqa)
        total += R * nq * ATTN_MAX_SPLIT * (hd + 2) * 4;
    /* Step 4: the logits on the device and the step's upload buffer, and
     * the readbacks where host memory is the device's (host_bufs). */
    if (last) total += (R < LOGIT_ROWS ? R : LOGIT_ROWS) * V * 4;
    /* The block tables after them (vk_model_create_split's meta). */
    const size_t tbl_seqs = (size_t)n_slots < R ? (size_t)n_slots : R;
    const size_t max_blocks = ((size_t)max_seq + VK_KV_BS - 1) / VK_KV_BS;
    total += R * dim * 4 + 5 * R * 4 + (R + tbl_seqs * max_blocks) * 4;
    if (host_bufs) {
        if (last) total += R * V * 4;
        if (!last || host) total += R * dim * 4;
    }
    return total;
}
VkCtx *vk_model_ctx(const VkModel *m) { return m ? m->vk : NULL; }

/* GQA's split-K partials (228 MiB for 512 rows of Qwen2.5-7B) exist only
 * once the part takes the GQA kernel: the first switch to it allocates
 * them, and fails, leaving the kind as it was, when they do not fit. */
int vk_model_set_attention(VkModel *m, int kind) {
    if (!m || (kind != VK_ATTN_HEAD && kind != VK_ATTN_GQA)) return -1;
    if (kind == VK_ATTN_GQA && m->mla) return -1;   /* attn_mla.comp is MLA's only kernel */
    if (kind == VK_ATTN_GQA && m->nq / min_kv_heads(m->cfg) > ATTN_GQA_MAXG) return -1;
    if (kind == VK_ATTN_GQA && !m->attn_part) {
        m->attn_part = scratch(m, (size_t)m->max_rows * (size_t)m->nq * ATTN_MAX_SPLIT *
                                  (size_t)(m->hd + 2) * 4);
        if (!m->attn_part) return -1;
    }
    m->attn_kind = kind;
    return 0;
}

int vk_model_attention(const VkModel *m) { return m ? m->attn_kind : VK_ATTN_HEAD; }

void vk_model_profile_report(VkModel *m, FILE *f) {
    if (!m) return;
    VkPipe *ps[] = { m->p_matvec, m->p_matmul, m->p_matmul_cm, m->p_matmul_cm_s, m->p_rms, m->p_rope, m->p_kv, m->p_attn, m->p_attn_gqa, m->p_attn_reduce, m->p_silu, m->p_add, m->p_quant, m->p_attn_rows, m->p_qk_norm,
                     m->p_attn_s, m->p_attn_gqa_s, m->p_scale,
                     m->p_moe_route, m->p_moe_sort, m->p_moe_mm, m->p_moe_combine, m->p_moe_mv,
                     m->p_moe_bias,
                     m->p_tr_rht, m->p_tr_mv, m->p_tr_dq, m->p_matmul_q8, m->p_rms_q8,
                     m->p_matmul_kq_cm[0], m->p_matmul_kq_cm[1], m->p_matmul_kq_cm[2],
                     m->p_matmul_kq_cm[3],
                     m->p_matvec_q8[0], m->p_matvec_q8[1], m->p_matvec_q8[2], m->p_matvec_q8[3],
                     m->p_matvec_q8[4],
                     m->p_matvec_kq[0], m->p_matvec_kq[1], m->p_matvec_kq[2], m->p_matvec_kq[3],
                     m->p_matvec_kq[4], m->p_matvec_kq5[0], m->p_matvec_kq5[1],
                     m->p_matvec_kq5[2], m->p_matvec_kq5[3], m->p_matvec_kq5[4],
                     m->p_q35_conv, m->p_q35_delta, m->p_q35_gate };
    vk_profile_report(m->vk, ps, (int)(sizeof(ps) / sizeof(ps[0])), f);
}

/* x = rmsnorm(x) * w in place for rows rows of n (BitNet's attention and FFN sub-norms, as
 * attention.c and ffn.c apply them), then a barrier. */
static void sub_norm(VkModel *m, VkBuf *x, const VkBuf *w, int n, int rows) {
    PRms p = { vk_buf_addr(x), vk_buf_addr(w), vk_buf_addr(x), (uint32_t)n, (uint32_t)rows,
               m->cfg->rms_norm_eps };
    vk_dispatch(m->vk, m->p_rms, &p, (uint32_t)rows, 1, 1);
    vk_barrier(m->vk);
}

/* Quantizes rows x n of x into xq for the matmuls that read x next, when
 * one of them runs on 8-bit activations (need: reads_xq of their weight
 * types), then a barrier. Call it after x is written and before those
 * matmuls; mm() uses xq only for the buffer quantized last (m->xq_of). */
static void quant_x(VkModel *m, const VkBuf *x, int n, int rows, int need) {
    m->xq_of = NULL;
    if (!need) return;
    PQuant p = { vk_buf_addr(x), vk_buf_addr(m->xq), (uint32_t)n, (uint32_t)rows };
    uint32_t blocks = (uint32_t)rows * (uint32_t)(n / 32);
    vk_dispatch(m->vk, m->p_quant, &p, (blocks + LOCAL - 1) / LOCAL, 1, 1);
    vk_barrier(m->vk);
    m->xq_of = x;
}

/* m->xb = rmsnorm(m->x) * w for rows rows of m->dim, then a barrier, and
 * with need (reads_xq of the matmuls that read xb next) xb quantized into
 * xq as quant_x() does. Where the device has the 8-bit path the two run
 * as one dispatch, rms_q8.comp, whose outputs have the bits of rmsnorm's
 * and quant_q8's; otherwise rmsnorm, then quant_x(). */
static void norm_x(VkModel *m, const VkBuf *w, int rows, int need) {
    float eps = m->cfg->rms_norm_eps;
    if (need && m->p_rms_q8) {
        PRmsQ8 p = { vk_buf_addr(m->x), vk_buf_addr(w), vk_buf_addr(m->xb), vk_buf_addr(m->xq),
                     (uint32_t)m->dim, (uint32_t)rows, eps };
        vk_dispatch(m->vk, m->p_rms_q8, &p, (uint32_t)rows, 1, 1);
        vk_barrier(m->vk);
        m->xq_of = m->xb;
        return;
    }
    PRms p = { vk_buf_addr(m->x), vk_buf_addr(w), vk_buf_addr(m->xb), (uint32_t)m->dim,
               (uint32_t)rows, eps };
    vk_dispatch(m->vk, m->p_rms, &p, (uint32_t)rows, 1, 1);
    vk_barrier(m->vk);
    quant_x(m, m->xb, m->dim, rows, need);
}

/* A block's input in xb for rows rows: norm_x() by w, or under Qwen4 the block's mixer
 * output, which record_q4_mix left in xb (then only its 8-bit copy, as quant_x). */
static void block_in(VkModel *m, const VkBuf *w, int rows, int need) {
    if (m->q4) quant_x(m, m->xb, m->dim, rows, need);
    else norm_x(m, w, rows, need);
}

/* The kernel mm() runs for a step of `rows` rows with weights of type wt
 * (Q8_0 meaning: activations quantized by quant_x). Each kernel gives a
 * row the same bits whatever the step's other rows; a step that crosses
 * from one kernel to the next does not (vk_model_same_kernel_rows). */
enum { MM_Q8, MM_Q8MM, MM_KQ, MM_VEC, MM_CM_S, MM_CM, MM_TILED, MM_TR };

/* p_matmul_kq_cm's entry for K-quant type wt (Q6_K's narrow one). */
static int kq_pipe(int wt) { return wt == WT_Q4K ? 0 : wt == WT_Q6K ? 1 : 3; }
static int mm_kernel(const VkModel *m, int wt, int rows) {
    /* Trellis: its own kernel on the codes, else F16 tiles (mm_tr). */
    if (wt == WT_TR) return rows <= TR_MV_ROWS ? MM_TR : mm_kernel(m, m->p_matmul_cm ? WT_F16 : WT_F32, rows);
    if (wt == WT_Q8_0 && m->p_quant && rows <= m->mv_rows_q8) return MM_Q8;
    if (wt == WT_Q8_0 && m->p_matmul_q8) return MM_Q8MM;
    /* K-quants on 8-bit activations up to the same bound (2026-11-30), and
     * past it on int8 cooperative matrices where they exist (2026-12-01). */
    int kq = wt == WT_Q4K || wt == WT_Q6K || wt == WT_Q5K;
    if (kq && m->p_matvec_kq[0] && rows <= m->mv_rows_q8) return MM_KQ;
    if (kq && m->p_matmul_kq_cm[kq_pipe(wt)]) return MM_Q8MM;
    if (rows <= (m->p_matmul_cm ? MV_ROWS_CM : 16)) return MM_VEC;
    if (m->p_matmul_cm && rows <= CM_SMALL_ROWS) return MM_CM_S;
    return m->p_matmul_cm ? MM_CM : MM_TILED;
}

/* Whether a matmul of weight type wt over a step of rows rows reads 8-bit
 * activations (quant_x's xq). */
static int reads_xq(const VkModel *m, int wt, int rows) {
    int k = mm_kernel(m, wt, rows);
    return k == MM_Q8 || k == MM_Q8MM || k == MM_KQ;
}

/* out (+)= W x for rows rows of x, on the kernel mm_kernel picks for
 * krows rows (rows, or more for one pass of a longer run: the classifier's
 * passes run the kernel of the step's whole run of wanted rows, so a
 * row's bits do not depend on which pass it lands in). */
static void mm(VkModel *m, VkBuf *w, int wt, VkBuf *x, VkBuf *out, int n, int d, int rows,
               int krows, int acc) {
    PMatmul p = { vk_buf_addr(w), vk_buf_addr(x), vk_buf_addr(out), (uint32_t)n, (uint32_t)d,
                  (uint32_t)rows, (uint32_t)wt, (uint32_t)acc, 0 };
    /* Without x in xq (no quant_x for it) every type takes the f32/f16
     * kernels, as F32 weights would. */
    int k = mm_kernel(m, m->xq_of == x ? wt : WT_F32, krows);
    switch (k) {
    case MM_Q8:
    case MM_KQ: {
        int i = 0;
        while ((1 << i) < rows && i < MVQ_N - 1) i++;
        uint32_t per_wg = m->mvq_wr[i] * (MVQ_LOCAL / m->mvq_sg);
        p.x = vk_buf_addr(m->xq);
        VkPipe *pv = k == MM_Q8 ? m->p_matvec_q8[i]
                   : wt == WT_Q5K ? m->p_matvec_kq5[i] : m->p_matvec_kq[i];
        vk_dispatch(m->vk, pv, &p,
                    ((uint32_t)d + per_wg - 1) / per_wg, 1, 1);
        break;
    }
    case MM_Q8MM: {
        uint32_t gx = ((uint32_t)d + m->q8mm_bm - 1) / m->q8mm_bm;
        uint32_t gy = ((uint32_t)rows + m->q8mm_bn - 1) / m->q8mm_bn;
        VkPipe *pp = wt == WT_Q8_0 ? m->p_matmul_q8 : m->p_matmul_kq_cm[kq_pipe(wt)];
        if (wt == WT_Q6K && m->p_matmul_kq_cm[2] && gx * gy >= KQ_WIDE_WGS)
            pp = m->p_matmul_kq_cm[2];
        p.x = vk_buf_addr(m->xq);
        /* matmul_q8 on emulated integer dots: its weight-row tiles over dispatches of at
         * most Q8MM_EMU_DISPATCH_FMAS (p.pad: the first tile). */
        uint32_t step = gx;
        if (pp == m->p_matmul_q8 && m->q8mm_split) {
            const double per = (double)m->q8mm_bm * m->q8mm_bn * gy * (double)n;
            step = per >= Q8MM_EMU_DISPATCH_FMAS ? 1u : (uint32_t)(Q8MM_EMU_DISPATCH_FMAS / per);
        }
        for (uint32_t x0 = 0; x0 < gx; x0 += step) {
            p.pad = x0;
            vk_dispatch(m->vk, pp, &p, gx - x0 < step ? gx - x0 : step, gy, 1);
        }
        break;
    }
    case MM_VEC:
        vk_dispatch(m->vk, m->p_matvec, &p, (d + m->rpw - 1) / m->rpw, 1, 1);
        break;
    case MM_CM_S:
        vk_dispatch(m->vk, m->p_matmul_cm_s, &p, (uint32_t)(d + 63) / 64, (uint32_t)(rows + 15) / 16, 1);
        break;
    case MM_CM:
        vk_dispatch(m->vk, m->p_matmul_cm, &p, ((uint32_t)d + m->cm_bn - 1) / m->cm_bn,
                    ((uint32_t)rows + m->cm_bm - 1) / m->cm_bm, 1);
        break;
    default: {
        /* Row tiles over dispatches of at most MOE_MM_DISPATCH_FMAS each (a 256-row step's
         * projection on a UHD 630 took up to 434 ms in one). */
        uint32_t gy = (uint32_t)(rows + 63) / 64;
        double per = 64.0 * (double)n * (double)d;
        uint32_t step = per >= MOE_MM_DISPATCH_FMAS ? 1u : (uint32_t)(MOE_MM_DISPATCH_FMAS / per);
        for (uint32_t y0 = 0; y0 < gy; y0 += step) {
            p.pad = y0;
            vk_dispatch(m->vk, m->p_matmul, &p, (uint32_t)(d + 63) / 64,
                        gy - y0 < step ? gy - y0 : step, 1);
        }
    }
    }
}

/* Whether every matmul of the part runs the same kernel at a and at b
 * rows: the weight types it holds (wt_mask), and when the GPU routes, the
 * MoE router's f32 matvec up to 16 rows and the experts' moe_mv against
 * moe_mm. The host's experts give a row the same bits at any row count. */
static int same_kernels(const VkModel *m, int a, int b) {
    for (int wt = WT_F32; wt <= WT_Q5K; wt++)
        if ((m->wt_mask >> wt & 1u) && mm_kernel(m, wt, a) != mm_kernel(m, wt, b)) return 0;
    /* A streamed step runs the host layers' experts on the GPU. */
    int sr = stream_at(m);
    if (sr > 0 && (a >= sr) != (b >= sr)) return 0;
    int gpu_routes = m->gpu_moe || (sr > 0 && a >= sr);
    if (!gpu_routes) return 1;
    /* The router's f32 matvec up to 16 rows, and the experts on moe_mv up to MOE_MV_ENTRIES
     * entries (rows x top-k), moe_mm past: decode rows and prompt rows of one MoE layer then
     * differ in their last bits, as Q8_0's matvec and matmul rows do. */
    int mv_a = m->moe_mv_on && a * m->top_k <= MOE_MV_ENTRIES;
    int mv_b = m->moe_mv_on && b * m->top_k <= MOE_MV_ENTRIES;
    return (a <= 16) == (b <= 16) && mv_a == mv_b;
}

int vk_model_same_kernel_rows(const VkModel *m, int rows) {
    if (!m || rows < 1) return rows;
    int r = rows;
    while (r < m->max_rows && same_kernels(m, rows, r + 1)) r++;
    return r;
}

/* part_kernels' name for mm_kernel's kernel k on weight type wt: the
 * pipeline's own name less "matmul_" where several pipelines share k. */
static const char *mm_kernel_name(const VkModel *m, int k, int wt) {
    static const char *const names[] = { "q8_dot", NULL, "kq_dot", "matvec", "cm_small", "cm",
                                         "tiled", "tr_mv" };
    if (k != MM_Q8MM) return names[k];
    /* Q6_K's wide pipeline takes the steps of KQ_WIDE_WGS workgroups or more (mm). */
    if (wt == WT_Q6K && m->p_matmul_kq_cm[2]) return "kq_cm_q6k+kq_cm_q6w";
    const VkPipe *pp = wt == WT_Q8_0 ? m->p_matmul_q8 : m->p_matmul_kq_cm[kq_pipe(wt)];
    const char *n = vk_pipe_name(pp);
    return strncmp(n, "matmul_", 7) == 0 ? n + 7 : n;
}

/* A switch's value ("on", "off:<why>") into v, which it returns. */
static const char *vk_switch(const VkCtx *vk, int on, int which, char *v, size_t cap) {
    if (on) return "on";
    snprintf(v, cap, "off:%s", vk_kernel_why(vk, which));
    return v;
}

void vk_model_kernels(const VkModel *m, char *buf, size_t cap) {
    static const char *const wt_names[] = { "f32", "f16", "q8_0", "q4_k", "q6_k", "tr", "tern",
                                            "q5_k" };
    if (!cap) return;
    buf[0] = '\0';
    if (!m) return;
    char v[40];
    const VkCtx *vk = m->vk;
    dv_kernels_add(buf, cap, "coopmat",
                   vk_switch(vk, vk_has_coopmat(vk), VK_WHY_COOPMAT, v, sizeof(v)));
    dv_kernels_add(buf, cap, "int8_coopmat",
                   vk_switch(vk, vk_has_coopmat_s8(vk), VK_WHY_COOPMAT_S8, v, sizeof(v)));
    dv_kernels_add(buf, cap, "idot", vk_switch(vk, vk_has_idot(vk), VK_WHY_IDOT, v, sizeof(v)));
    /* What a prompt step of max_rows rows runs each weight type on. */
    for (int wt = WT_F32; wt <= WT_Q5K; wt++) {
        if (!(m->wt_mask >> wt & 1u)) continue;
        char key[24];
        snprintf(key, sizeof(key), "prompt_%s", wt_names[wt]);
        dv_kernels_add(buf, cap, key, mm_kernel_name(m, mm_kernel(m, wt, m->max_rows), wt));
    }
    /* The routed experts on the GPU (its own layers', streamed ones'): moe_mv
     * up to MOE_MV_ENTRIES entries a step, moe_mm past it. */
    if (m->gpu_moe || stream_at(m) > 0) {
        dv_kernels_add(buf, cap, "experts_prompt",
                       m->moe_mv_on && m->max_rows * m->top_k <= MOE_MV_ENTRIES ? "moe_mv"
                                                                               : "moe_mm");
        if (m->gpu_moe)
            dv_kernels_add(buf, cap, "experts_decode",
                           m->moe_mv_on && m->top_k <= MOE_MV_ENTRIES ? "moe_mv" : "moe_mm");
    }
}

/* Before the matmuls of one phase that read x (rows of n): rotates x for
 * each trellis projection of y among idx[0..cnt) into an xr region of its
 * own (one rotation for projections that share their signs), then a
 * barrier. Sets m->tr_region for them. Call it after x is written, as
 * quant_x. */
static void tr_rotate(VkModel *m, const Layer *y, const int *idx, int cnt, const VkBuf *x, int n, int rows) {
    int next = 0, any = 0;
    for (int c = 0; c < cnt; c++) {
        const VkTr *t = y->tr[idx[c]];
        if (!t) continue;
        int reg = -1;
        for (int e = 0; e < c && reg < 0; e++)
            if (y->tr[idx[e]] && y->tr[idx[e]]->rot == t->rot) reg = m->tr_region[idx[e]];
        if (reg < 0) {
            reg = next++;
            PTrRht p = { vk_buf_addr(x), vk_buf_addr(m->xr) + (uint64_t)reg * m->max_rows * m->tr_wide * 4,
                         vk_buf_addr(t->buf) + t->signs, t->p > 2 ? vk_buf_addr(t->buf) + t->bt : 0,
                         (uint32_t)n, (uint32_t)t->a, (uint32_t)t->p, 0, t->norm };
            vk_dispatch(m->vk, m->p_tr_rht, &p, (uint32_t)rows, 1, 1);
            any = 1;
        }
        m->tr_region[idx[c]] = reg;
    }
    if (any) vk_barrier(m->vk);
}

/* out (+)= W xr for a trellis W, its input rotated by tr_rotate into
 * region reg: trellis_mv per row group for few rows, else each group
 * dequantized into trh (the previous matmul that read it finished first)
 * and a matmul: F16 for cooperative matrices, which round their inputs to
 * f16 anyway, else F32, so the f32 matmuls see the CPU's weights (with F16
 * a 24-row Qwen3-0.6B TR3 step missed the CPU by 1e-3 on an Iris Xe and a
 * UHD 630, and by 9e-6 with F32). */
static void mm_tr(VkModel *m, const VkTr *t, int reg, VkBuf *out, int rows, int acc) {
    const uint64_t base = vk_buf_addr(t->buf);
    const uint64_t xr = vk_buf_addr(m->xr) + (uint64_t)reg * m->max_rows * m->tr_wide * 4;
    if (mm_kernel(m, WT_TR, rows) == MM_TR) {
        for (int g = 0; g < t->n_groups; g++) {
            PTrMv p = { base + t->g[g].codes, xr, vk_buf_addr(out), base + t->g[g].scales,
                        t->g[g].has_map ? base + t->g[g].map : 0, base + t->g[g].table, (uint32_t)t->n,
                        (uint32_t)t->d, (uint32_t)rows, (uint32_t)t->g[g].k, (uint32_t)t->g[g].rows,
                        (uint32_t)acc };
            uint32_t blocks = ((uint32_t)t->g[g].rows + m->tr_rpw - 1) / m->tr_rpw;
            vk_dispatch(m->vk, m->p_tr_mv, &p, blocks < TR_MAX_WG ? blocks : TR_MAX_WG, 1, 1);
        }
        return;
    }
    if (m->trh_used) vk_barrier(m->vk);
    const int wt = m->p_matmul_cm ? WT_F16 : WT_F32;
    for (int g = 0; g < t->n_groups; g++) {
        PTrDq p = { base + t->g[g].codes, vk_buf_addr(m->trh), base + t->g[g].scales,
                    t->g[g].has_map ? base + t->g[g].map : 0, base + t->g[g].table, (uint32_t)t->n,
                    (uint32_t)t->g[g].k, (uint32_t)t->g[g].rows, (uint32_t)(wt == WT_F32) };
        uint32_t items = (uint32_t)t->g[g].rows * (uint32_t)(t->n / 8), wgs = (items + LOCAL - 1) / LOCAL;
        vk_dispatch(m->vk, m->p_tr_dq, &p, wgs < TR_MAX_WG ? wgs : TR_MAX_WG, 1, 1);
    }
    vk_barrier(m->vk);
    PMatmul p = { vk_buf_addr(m->trh), xr, vk_buf_addr(out), (uint32_t)t->n, (uint32_t)t->d,
                  (uint32_t)rows, (uint32_t)wt, (uint32_t)acc, 0 };
    switch (mm_kernel(m, wt, rows)) {
    case MM_CM_S:
        vk_dispatch(m->vk, m->p_matmul_cm_s, &p, (uint32_t)(t->d + 63) / 64, (uint32_t)(rows + 15) / 16, 1);
        break;
    case MM_CM:
        vk_dispatch(m->vk, m->p_matmul_cm, &p, ((uint32_t)t->d + m->cm_bn - 1) / m->cm_bn,
                    ((uint32_t)rows + m->cm_bm - 1) / m->cm_bm, 1);
        break;
    case MM_VEC:
        vk_dispatch(m->vk, m->p_matvec, &p, (t->d + m->rpw - 1) / m->rpw, 1, 1);
        break;
    default:
        vk_dispatch(m->vk, m->p_matmul, &p, (uint32_t)(t->d + 63) / 64, (uint32_t)(rows + 63) / 64, 1);
    }
    m->trh_used = 1;
}

/* Projection i of layer y: the trellis path or mm(). */
static void mmw(VkModel *m, const Layer *y, int i, VkBuf *w, int wt, VkBuf *x, VkBuf *out, int n, int d, int rows,
                int acc) {
    if (y->tr[i]) mm_tr(m, y->tr[i], m->tr_region[i], out, rows, acc);
    else mm(m, w, wt, x, out, n, d, rows, rows, acc);
}

/* A KV scale buffer's address, 0 without one (F16 and F32 KV). */
static uint64_t kv_addr(const VkBuf *b) { return b ? vk_buf_addr(b) : 0; }

/* The block tables of the rows from slot_addr's (stage_tables): the same row offset into the
 * tables' row offsets, so a segment's rows (forward_groups' r0) find their own. swa: the
 * sliding tables (VkModel.swa). */
static uint64_t tbl_addr(const VkModel *m, uint64_t slot_addr, int swa) {
    const uint64_t slot0 = vk_buf_addr(m->meta) + (uint64_t)m->max_rows * (uint64_t)m->dim * 4 +
                           (uint64_t)m->max_rows * 4;
    return vk_buf_addr(m->meta) + m->tbl_off + (swa ? m->tbl_swa : 0) + (slot_addr - slot0);
}

static void add_bias(VkModel *m, VkBuf *x, VkBuf *b, int rows, int width) {
    PAdd p = { vk_buf_addr(x), vk_buf_addr(b), (uint32_t)(rows * width), (uint32_t)width };
    vk_dispatch(m->vk, m->p_add, &p, (uint32_t)((rows * width + LOCAL - 1) / LOCAL), 1, 1);
}

/* x *= s (op 0) or x = s * tanh(x / s) (op 1) over n elements (scale.comp), then a barrier. */
static void scale_rows(VkModel *m, VkBuf *x, int n, int op, float s) {
    PScale p = { vk_buf_addr(x), (uint32_t)n, (uint32_t)op, s };
    vk_dispatch(m->vk, m->p_scale, &p, (uint32_t)((n + LOCAL - 1) / LOCAL), 1, 1);
    vk_barrier(m->vk);
}

/* x += y over n elements (add.comp), then a barrier. */
static void add_rows(VkModel *m, VkBuf *x, const VkBuf *y, int n) {
    PAdd p = { vk_buf_addr(x), vk_buf_addr(y), (uint32_t)n, 0 };
    vk_dispatch(m->vk, m->p_add, &p, (uint32_t)((n + LOCAL - 1) / LOCAL), 1, 1);
    vk_barrier(m->vk);
}

int vk_model_forward(VkModel *m, const int *tokens, const int *pos, const int *slot,
                     const unsigned char *want, int n, float *logits) {
    int fd = -1;
    if (vk_model_forward_begin(m, tokens, pos, slot, want, n, &fd) != 0) return -1;
#if !defined(_WIN32)   /* Windows: no sync_file export, the step waited in submit */
    if (fd >= 0) {
        /* The caller wants a synchronous step: wait on the sync_file here. */
        struct pollfd pf = { fd, POLLIN, 0 };
        int r;
        do r = poll(&pf, 1, 60 * 1000);
        while (r < 0 && errno == EINTR);
        close(fd);
        if (r <= 0) return -1;
    }
#endif
    return vk_model_forward_end(m, logits);
}

/* One grouped expert matmul (moe_mm.comp) over the step's E sorted
 * entries: x rows (gathered through exr when gather) times expert eid[i]'s
 * weights in w (stride bytes apart), into out rows (scattered back to entry
 * order through eer when scatter). moe_mm takes the tiles of the last
 * moe_sort_rec. */
static void moe_mm(VkModel *m, uint64_t w, int wt, size_t stride, const VkBuf *x, VkBuf *out,
                   int n, int d, int E, int gather, int scatter) {
    PMoeMm p = { w, vk_buf_addr(x), vk_buf_addr(out), vk_buf_addr(m->eid), vk_buf_addr(m->exr),
                 vk_buf_addr(m->eer), (uint64_t)stride, (uint32_t)n, (uint32_t)d, (uint32_t)E, (uint32_t)wt,
                 (uint32_t)gather, (uint32_t)scatter, vk_buf_addr(m->etl), 0 };
    uint32_t gx = (uint32_t)(d + 63) / 64;
    /* A few entries (decode: rows x top-k), each its own workgroup row on moe_mv; more on
     * moe_mm's 32-entry tiles. The two can differ in a pick's last bits (moe_mv.comp), a kernel
     * boundary for same_kernels(). DAVROS_VK_MOE_MV=0: moe_mm only. */
    if (E <= MOE_MV_ENTRIES && m->moe_mv_on) {
        vk_dispatch(m->vk, m->p_moe_mv, &p, gx, (uint32_t)E, 1);
        return;
    }
    /* The tiles over dispatches of at most MOE_MM_DISPATCH_FMAS each (a tile counted full);
     * how many tiles hold entries is the device's to know, so every dispatch up to the bound
     * is recorded and a tile past the last returns at once. */
    double per_tile = 32.0 * (double)n * (double)d;
    int step = per_tile >= MOE_MM_DISPATCH_FMAS ? 1 : (int)(MOE_MM_DISPATCH_FMAS / per_tile);
    for (int t0 = 0; t0 < m->etl_n; t0 += step) {
        int nt = m->etl_n - t0 < step ? m->etl_n - t0 : step;
        p.t0 = (uint32_t)t0;
        vk_dispatch(m->vk, m->p_moe_mm, &p, gx, (uint32_t)nt, 1);
    }
}

/* moe_sort.comp over E entries of picks at pick (k a row) for ne experts, into the step's
 * eid / exr / eer / eofs and moe_mm's tile list. */
static void moe_sort_rec(VkModel *m, uint64_t pick, int E, int ne, int k) {
    m->etl_n = moe_tiles(E, ne);
    PMoeSort ps = { pick, vk_buf_addr(m->eid), vk_buf_addr(m->exr), vk_buf_addr(m->eer),
                    vk_buf_addr(m->eofs), vk_buf_addr(m->etl), (uint32_t)E, (uint32_t)ne,
                    (uint32_t)k, (uint32_t)m->etl_n };
    vk_dispatch(m->vk, m->p_moe_sort, &ps, 1, 1, 1);
}

/* out's sorted entries (scatter: entry-order rows) += their expert's row of b (moe_bias.comp). */
static void moe_bias(VkModel *m, VkBuf *out, uint64_t b, int E, int d, int scatter) {
    PMoeBias p = { vk_buf_addr(out), b, vk_buf_addr(m->eid), vk_buf_addr(m->eer), (uint32_t)E,
                   (uint32_t)d, (uint32_t)scatter };
    vk_dispatch(m->vk, m->p_moe_bias, &p, (uint32_t)(((size_t)E * d + LOCAL - 1) / LOCAL), 1, 1);
}

/* A MoE layer's FFN for n rows of xb (normed), added into x (2026-11-19):
 * the router's logits (one matmul over the F32 router), the top-k picks
 * and weights per row, the (row, pick) entries grouped by expert, then
 * gate and up for every entry from its row of xb, SiLU, down, and the
 * picks' outputs weighted into x in pick order. Every expert's weights
 * are read once per step for all the rows that picked it. */
/* A MoE layer's router and experts on the device: the router [ne][dim]
 * F32, then gate (e1), up (e3) and down (e2) of every expert at their
 * strides, as upload_experts lays them out. */
typedef struct {
    uint64_t router, e1, e3, e2;
    int te13, te2;
    size_t s13, s2;
    uint64_t rb, eb1, eb3, eb2;   /* biases (GPT-OSS), 0: none */
    uint64_t sy, sg;              /* the shared expert's output and gate logits, 0: none */
    uint64_t esc;                 /* per-expert weight scale (Gemma 4), 0: none */
    uint64_t rx, out;             /* the router's input and the sum's target, 0: xb and x */
    int set;                      /* 1: the sum overwrites out (Gemma 4's routed branch) */
    uint64_t sel;                 /* selection-only bias (DeepSeek-V3), 0: none */
} ExpSet;

static void record_moe_set(VkModel *m, const ExpSet *y, int n);

/* The shared expert of GPU MoE layer y for n rows of xb (record_step's norm_x quantized it
 * into xq where the gate and up projections read 8-bit activations): shy = w2 . (act(w1 .
 * xb) * (w3 . xb)) and, with a gate (Qwen2-MoE), shl = shg . xb per row, in f32 as the
 * router's logits. moe_combine adds sigmoid(shl) * shy after the routed sum, the CPU's
 * order (moe_ffn.c shared_expert_weight). Ends without a barrier: record_moe_set's first
 * one orders these writes before its combine. */
static void record_shared(VkModel *m, const Layer *y, int n) {
    const int dim = m->dim, sh = m->shid;
    mm(m, y->sh1, y->tsh1, m->xb, m->hb, dim, sh, n, n, 0);
    mm(m, y->sh3, y->tsh3, m->xb, m->hb2, dim, sh, n, n, 0);
    if (y->shg) {
        PMatmul pg = { vk_buf_addr(y->shg), vk_buf_addr(m->xb), vk_buf_addr(m->shl),
                       (uint32_t)dim, 1, (uint32_t)n, WT_F32, 0, 0 };
        if (n <= 16) vk_dispatch(m->vk, m->p_matvec, &pg, 1, 1, 1);
        else vk_dispatch(m->vk, m->p_matmul, &pg, 1, ((uint32_t)n + 63) / 64, 1);
    }
    vk_barrier(m->vk);
    PSilu ps = { vk_buf_addr(m->hb), vk_buf_addr(m->hb2), (uint32_t)(n * sh),
                 (uint32_t)m->cfg->act_type, 0, 0 };
    vk_dispatch(m->vk, m->p_silu, &ps, (uint32_t)((n * sh + LOCAL - 1) / LOCAL), 1, 1);
    vk_barrier(m->vk);
    quant_x(m, m->hb, sh, n, reads_xq(m, y->tsh2, n));
    mm(m, y->sh2, y->tsh2, m->hb, m->shy, sh, dim, n, n, 0);
}

static void record_moe(VkModel *m, const Layer *y, int n) {
    ExpSet es = { vk_buf_addr(y->router), vk_buf_addr(y->e1), vk_buf_addr(y->e3),
                  vk_buf_addr(y->e2), y->te13, y->te2, y->s13, y->s2, kv_addr(y->rb),
                  kv_addr(y->eb1), kv_addr(y->eb3), kv_addr(y->eb2), 0, 0, 0, 0, 0, 0,
                  kv_addr(y->psb) };
    if (y->sh1) {
        record_shared(m, y, n);
        es.sy = vk_buf_addr(m->shy);
        es.sg = kv_addr(y->shg) ? vk_buf_addr(m->shl) : 0;
    }
    record_moe_set(m, &es, n);
}

/* Gemma 4 26B-A4B's FFN of GPU layer y for n rows of x, gemma4_moe_ffn's order: the dense
 * GeGLU branch of ffn_norm(x), normed by post_norm_1, into g4a; the router on rms(x) *
 * router_scale / sqrt(dim) (rsc, its rows in g4b) and the GELU experts on pre_norm_2(x)
 * (xb), their weighted sum (each weight times its expert's scale) over g4b, normed by
 * post_norm_2; then x += post_ffw_norm(g4a + g4b), and x *= layer_output_scale (the
 * dense layers' tail in record_step). */
static void record_g4_moe(VkModel *m, const Layer *y, int n) {
    static const int GU[2] = { 4, 6 }, DOWN[1] = { 5 };
    const int dim = m->dim, hid = y->hid;
    /* The dense branch, as record_step's dense FFN. */
    norm_x(m, y->rms_ffn, n, reads_xq(m, y->t1, n) || reads_xq(m, y->t3, n));
    tr_rotate(m, y, GU, 2, m->xb, dim, n);
    mmw(m, y, 4, y->w1, y->t1, m->xb, m->hb, dim, hid, n, 0);
    mmw(m, y, 6, y->w3, y->t3, m->xb, m->hb2, dim, hid, n, 0);
    vk_barrier(m->vk);
    PSilu ps = { vk_buf_addr(m->hb), vk_buf_addr(m->hb2), (uint32_t)(n * hid),
                 (uint32_t)m->cfg->act_type, 0, 0 };
    vk_dispatch(m->vk, m->p_silu, &ps, (uint32_t)((n * hid + LOCAL - 1) / LOCAL), 1, 1);
    vk_barrier(m->vk);
    quant_x(m, m->hb, hid, n, reads_xq(m, y->t2, n));
    tr_rotate(m, y, DOWN, 1, m->hb, hid, n);
    mmw(m, y, 5, y->w2, y->t2, m->hb, m->g4a, hid, dim, n, 0);
    vk_barrier(m->vk);
    sub_norm(m, m->g4a, y->pn1, dim, n);
    /* The routed branch: the router's rows, then the experts' input (f32: moe_mm reads no
     * 8-bit activations). */
    PRms pr = { vk_buf_addr(m->x), vk_buf_addr(y->rsc), vk_buf_addr(m->g4b), (uint32_t)dim,
                (uint32_t)n, m->cfg->rms_norm_eps };
    vk_dispatch(m->vk, m->p_rms, &pr, (uint32_t)n, 1, 1);
    norm_x(m, y->pre2, n, 0);
    ExpSet es = { vk_buf_addr(y->router), vk_buf_addr(y->e1), vk_buf_addr(y->e3),
                  vk_buf_addr(y->e2), y->te13, y->te2, y->s13, y->s2, 0, 0, 0, 0, 0, 0,
                  vk_buf_addr(y->esc), vk_buf_addr(m->g4b), vk_buf_addr(m->g4b), 1, 0 };
    record_moe_set(m, &es, n);
    /* The two branches into x. */
    sub_norm(m, m->g4b, y->pn2, dim, n);
    add_rows(m, m->g4a, m->g4b, n * dim);
    sub_norm(m, m->g4a, y->post_ffn, dim, n);
    add_rows(m, m->x, m->g4a, n * dim);
    if (y->out_scale != 0.0f) scale_rows(m, m->x, n * dim, 0, y->out_scale);
}

static void record_moe_set(VkModel *m, const ExpSet *y, int n) {
    const Config *cfg = m->cfg;
    int dim = m->dim, k = m->top_k, E = n * k;
    /* The router in f32 (matvec or the tiled matmul, never matmul_cm's f16
     * inputs): a rounded logit can change which experts a row picks. */
    PMatmul pg = { y->router, y->rx ? y->rx : vk_buf_addr(m->xb), vk_buf_addr(m->rlog),
                   (uint32_t)dim, (uint32_t)m->ne, (uint32_t)n, WT_F32, 0, 0 };
    if (n <= 16)
        vk_dispatch(m->vk, m->p_matvec, &pg, ((uint32_t)m->ne + m->rpw - 1) / m->rpw, 1, 1);
    else
        vk_dispatch(m->vk, m->p_matmul, &pg, ((uint32_t)m->ne + 63) / 64, ((uint32_t)n + 63) / 64, 1);
    vk_barrier(m->vk);
    PMoeRoute pr = { vk_buf_addr(m->rlog), vk_buf_addr(m->pick), vk_buf_addr(m->wgt), (uint32_t)n,
                     (uint32_t)m->ne, (uint32_t)k, (uint32_t)m->gating, (uint32_t)m->norm_topk,
                     m->wscale, y->rb, y->esc, y->sel, (uint32_t)m->n_grp,
                     (uint32_t)m->n_grp_used };
    vk_dispatch(m->vk, m->p_moe_route, &pr, (uint32_t)n, 1, 1);   /* a workgroup per row */
    vk_barrier(m->vk);
    moe_sort_rec(m, vk_buf_addr(m->pick), E, m->ne, k);
    vk_barrier(m->vk);
    moe_mm(m, y->e1, y->te13, y->s13, m->xb, m->eh, dim, m->ehid, E, 1, 0);
    moe_mm(m, y->e3, y->te13, y->s13, m->xb, m->eh2, dim, m->ehid, E, 1, 0);
    vk_barrier(m->vk);
    if (y->eb1 || y->eb3) {
        if (y->eb1) moe_bias(m, m->eh, y->eb1, E, m->ehid, 0);
        if (y->eb3) moe_bias(m, m->eh2, y->eb3, E, m->ehid, 0);
        vk_barrier(m->vk);
    }
    PSilu pa = { vk_buf_addr(m->eh), vk_buf_addr(m->eh2), (uint32_t)(E * m->ehid),
                 (uint32_t)cfg->act_type, 0, 0 };
    vk_dispatch(m->vk, m->p_silu, &pa, (uint32_t)((E * m->ehid + LOCAL - 1) / LOCAL), 1, 1);
    vk_barrier(m->vk);
    moe_mm(m, y->e2, y->te2, y->s2, m->eh, m->ey, m->ehid, dim, E, 0, 1);
    vk_barrier(m->vk);
    if (y->eb2) { moe_bias(m, m->ey, y->eb2, E, dim, 1); vk_barrier(m->vk); }
    PMoeCombine pc = { y->out ? y->out : vk_buf_addr(m->x), vk_buf_addr(m->ey),
                       vk_buf_addr(m->wgt), y->sy, y->sg, (uint32_t)n, (uint32_t)dim,
                       (uint32_t)k, (uint32_t)y->set };
    vk_dispatch(m->vk, m->p_moe_combine, &pc, (uint32_t)((n * dim + LOCAL - 1) / LOCAL), 1, 1);
    vk_barrier(m->vk);
}

/* Before a unit of record_step's work of about fmas multiply-adds, on a step that may cut
 * (m->cut_on): when the open submit holds work and the unit would take it past
 * m->submit_fmas, submits it, waits for it and begins the next, so no submit runs past the
 * budget by more than one unit. The kernels and their order stay as recorded; the wait orders
 * everything before the cut with everything after, as the barrier it replaces did. Nonzero
 * when that failed (m->cut_failed): nothing is open to record into, so record_step returns
 * and the step fails unsubmitted. */
static int submit_cut(VkModel *m, double fmas) {
    if (!m->cut_on) return 0;
    if (m->sub_work > 0 && m->sub_work + fmas > m->submit_fmas) {
        m->sub_work = 0;
        if (vk_submit_wait_spin(m->vk, SUBMIT_SPIN_NS) != 0 || vk_begin(m->vk) != 0) {
            m->cut_failed = 1;
            return -1;
        }
        /* A barrier's first scope takes in every earlier submission on the queue: the next
         * recording's reads after the last one's writes, by the spec and not by the wait. */
        vk_barrier(m->vk);
    }
    m->sub_work += fmas;
    return 0;
}

/* A layer's attention half for n rows: its projections and its scores and values over the
 * step's positions (step_ctx), in multiply-adds. */
static double attn_fmas(const VkModel *m, int n) {
    double proj = (double)m->dim * (m->qd + 2.0 * m->kv_dim) + (double)m->qd * m->dim;
    return proj * n + 2.0 * m->qd * m->step_ctx;
}

/* Layer y's FFN half for n rows: the dense FFN, or n x top-k experts and the router. */
static double ffn_fmas(const VkModel *m, const Layer *y, int n) {
    if (y->moe)
        return (double)n * ((double)m->dim * m->ne + 3.0 * m->dim * m->ehid * m->top_k +
                            3.0 * m->dim * m->shid + (m->g4moe ? 3.0 * m->dim * m->hidden : 0));
    return 3.0 * (double)m->dim * y->hid * n;
}

/* Qwen3.5's [Q | gate] rows (qg, q35_gate.comp): mode 0 copies each head's Q
 * into q, mode 1 gates attention's output (att *= sigmoid(gate)); then a
 * barrier. */
static void q35_gate(VkModel *m, const Layer *y, int n, int mode) {
    PQ35Gate p = { vk_buf_addr(m->qg), vk_buf_addr(mode ? m->att : m->q), (uint32_t)n,
                   (uint32_t)m->nq, (uint32_t)y->hd, (uint32_t)mode };
    const uint32_t e = (uint32_t)n * (uint32_t)y->qd;
    vk_dispatch(m->vk, m->p_q35_gate, &p, (e + LOCAL - 1) / LOCAL, 1, 1);
    vk_barrier(m->vk);
}

/* Qwen4's conv ring rows a slot (ple_hist's kr: the dilated conv's reach plus the row). */
static size_t ple_ring_rows(const VkModel *m) {
    return (size_t)(m->q4->conv_k - 1) * (size_t)m->q4->ngram + 1;
}

/* Byte offset in rb_ple of slot sl's ring copy (row 0) or its row j's recorded conv input
 * (row 1 + j). */
static size_t rb_ple_at(const VkModel *m, int sl, int row) {
    const size_t kr = ple_ring_rows(m), per = kr + VK_Q35_RB_ROWS;
    return ((size_t)sl * per + (row ? kr + (size_t)row - 1 : 0)) * (size_t)m->wide * 4;
}

/* Qwen4's n-gram embedding layer's conv inputs (pcn) of armed slots' rows into their records
 * (rb_ple after the ring copy), as q35_rb_record does for a linear layer. */
static void q4_rb_record(VkModel *m) {
    const size_t rb = (size_t)m->wide * 4;
    int any = 0;
    if (!m->rb_on) return;
    for (int sl = 0; sl < m->n_slots; sl++) {
        if (m->rb_step[sl] < 0) continue;
        for (int j = 0; j < m->rb_rows[sl]; j++)
            vk_copy(m->vk, m->pcn, ((size_t)m->rb_step[sl] + (size_t)j) * rb, m->rb_ple,
                    rb_ple_at(m, sl, 1 + j), rb);
        any = 1;
    }
    if (any) vk_barrier(m->vk);
}

/* The draft undo's step half (vk_model_seq_arm): rb_step[s] is the first row of armed slot
 * s in this step (-1: none, plan_rb()), rb_rows[s] its rows. Layer y's qkv, beta and alpha of
 * those rows into the slot's record (rb_rec [slot][li][row][conv + 2 nv]). */
static void q35_rb_record(VkModel *m, const Layer *y) {
    const size_t cw = (size_t)m->conv, nv = (size_t)m->nv, rw = (cw + 2 * nv) * 4;
    int any = 0;
    if (!m->rb_on) return;
    for (int sl = 0; sl < m->n_slots; sl++) {
        if (m->rb_step[sl] < 0) continue;
        const size_t r0 = (size_t)m->rb_step[sl], cnt = (size_t)m->rb_rows[sl];
        const size_t base =
            (((size_t)sl * (size_t)m->n_lin + (size_t)y->li) * VK_Q35_RB_ROWS) * rw;
        for (size_t j = 0; j < cnt; j++) {
            const size_t at = base + j * rw;
            vk_copy(m->vk, m->sqkv, (r0 + j) * cw * 4, m->rb_rec, at, cw * 4);
            vk_copy(m->vk, m->sbeta, (r0 + j) * nv * 4, m->rb_rec, at + cw * 4, nv * 4);
            vk_copy(m->vk, m->salpha, (r0 + j) * nv * 4, m->rb_rec, at + (cw + nv) * 4, nv * 4);
        }
        any = 1;
    }
    if (any) vk_barrier(m->vk);
}

/* The draft undo's snapshot: armed slots' rs and cs regions into rb_snap, and Qwen4's conv
 * ring into rb_ple, at the start of the step that runs their drafts (before its first layer
 * reads them). The token ring was copied at seq_arm: begin writes it before this. */
static void q35_rb_snapshot(VkModel *m) {
    const size_t rsb = (size_t)m->n_lin * (size_t)m->nv * (size_t)m->ss * (size_t)m->ss * 4;
    const size_t csb = (size_t)m->n_lin * (size_t)(m->ck - 1) * (size_t)m->conv * 4;
    int any = 0;
    for (int sl = 0; sl < m->n_slots; sl++) {
        if (m->rb_step[sl] < 0) continue;
        vk_copy(m->vk, m->rs, (size_t)sl * rsb, m->rb_snap, (size_t)sl * (rsb + csb), rsb);
        vk_copy(m->vk, m->cs, (size_t)sl * csb, m->rb_snap, (size_t)sl * (rsb + csb) + rsb, csb);
        if (m->ple >= 0) {
            const size_t hb = ple_ring_rows(m) * (size_t)m->wide * 4;
            vk_copy(m->vk, m->ple_hist, (size_t)sl * hb, m->rb_ple, rb_ple_at(m, sl, 0), hb);
        }
        m->rb_snapped[sl] = 1;
        any = 1;
    }
    if (any) vk_barrier(m->vk);
}

/* For the step about to run (n rows at pos, slot): each armed slot's first row and row count
 * (rb_step, rb_rows), or rb_step -1. A slot armed with drafts its step does not hold (the
 * rows past p0 + n, or none of them) gets no snapshot: its settle then fails, unless every
 * draft is kept. Qwen4's armed rows' tokens go into rb_tok after the ring copy seq_arm made
 * (tokens NULL: a part past the first, which holds no n-gram layer). Returns whether any slot
 * is armed. */
static int plan_rb(VkModel *m, const int *tokens, const int *pos, const int *slot, int n) {
    int any = 0;
    m->rb_on = 0;
    if (!m->q35) return 0;   /* rb_* exist for Qwen3.5 parts only */
    for (int sl = 0; sl < m->n_slots; sl++) m->rb_step[sl] = -1;
    for (int r = 0; r < n; r++) {
        const int sl = slot[r];
        if (sl < 0 || sl >= m->n_slots || m->rb_n[sl] <= 0) continue;
        if (m->rb_step[sl] < 0) {
            m->rb_step[sl] = r;
            m->rb_pos[sl] = pos[r];
            m->rb_rows[sl] = 0;
        }
        m->rb_rows[sl]++;
    }
    for (int sl = 0; sl < m->n_slots; sl++) {
        if (m->rb_n[sl] <= 0) continue;
        const int ok = m->rb_step[sl] >= 0 && m->rb_rows[sl] <= VK_Q35_RB_ROWS &&
                       m->rb_pos[sl] + m->rb_rows[sl] == m->rb_p0[sl] + m->rb_n[sl] &&
                       m->rb_p0[sl] > m->rb_pos[sl];
        if (!ok) { m->rb_step[sl] = -1; continue; }
        for (int j = 0; m->ple >= 0 && tokens && j < m->rb_rows[sl]; j++)
            m->rb_tok[(size_t)sl * (Q4_TOKS + VK_Q35_RB_ROWS) + Q4_TOKS + (size_t)j] =
                tokens[m->rb_step[sl] + j];
        any = 1;
    }
    m->rb_on = any;
    return any;
}

/* A Gated DeltaNet layer for n rows (qwen35_attention.c's
 * q35_linear_attn_forward): x += out . gated_norm(recurrence(conv(qkv))).
 * The conv and the recurrence carry each slot's history and state across
 * steps in cs and rs (q35_conv.comp, q35_delta.comp); a row at position 0
 * starts from zeros, so no host op resets a slot. */
static void record_linear(VkModel *m, const Layer *y, int n, uint64_t pos_addr,
                          uint64_t slot_addr) {
    const Config *cfg = m->cfg;
    const int dim = m->dim;
    /* Step 1: the input norm and the four projections from it. */
    block_in(m, y->rms_att, n,
             reads_xq(m, y->tqkv, n) || reads_xq(m, y->tz, n) || reads_xq(m, y->ta, n) ||
                 reads_xq(m, y->tb, n));
    mm(m, y->lqkv, y->tqkv, m->xb, m->sqkv, dim, m->conv, n, n, 0);
    mm(m, y->lz, y->tz, m->xb, m->sz, dim, m->vd, n, n, 0);
    mm(m, y->lb, y->tb, m->xb, m->sbeta, dim, m->nv, n, n, 0);
    mm(m, y->la, y->ta, m->xb, m->salpha, dim, m->nv, n, n, 0);
    vk_barrier(m->vk);
    q35_rb_record(m, y);
    /* Step 2: the causal conv1d + SiLU, a thread per channel. */
    PQ35Conv pc = { vk_buf_addr(m->sqkv), vk_buf_addr(m->sconv), vk_buf_addr(m->cs),
                    vk_buf_addr(y->lconv), pos_addr, slot_addr, (uint32_t)n,
                    (uint32_t)m->conv, (uint32_t)m->ck, (uint32_t)y->li, (uint32_t)m->n_lin, 0 };
    vk_dispatch(m->vk, m->p_q35_conv, &pc, (uint32_t)(m->conv + LOCAL - 1) / LOCAL, 1, 1);
    vk_barrier(m->vk);
    /* Step 3: the recurrence and the gated norm, a workgroup per v-head. */
    PQ35Delta pd = { vk_buf_addr(m->sconv), vk_buf_addr(m->sz), vk_buf_addr(m->sbeta),
                     vk_buf_addr(m->salpha), vk_buf_addr(m->rs), vk_buf_addr(m->score),
                     vk_buf_addr(y->lssm_a), vk_buf_addr(y->ldtb), vk_buf_addr(y->lnorm),
                     pos_addr, slot_addr, (uint32_t)n, (uint32_t)m->nkh, (uint32_t)m->nv,
                     (uint32_t)y->li, (uint32_t)m->n_lin,
                     (uint32_t)(m->q35 == 2), (uint32_t)(m->q4 != NULL), cfg->rms_norm_eps };
    vk_dispatch(m->vk, m->p_q35_delta, &pd, (uint32_t)m->nv, 1, 1);
    vk_barrier(m->vk);
    /* Step 4: x += out . core. */
    quant_x(m, m->score, m->vd, n, reads_xq(m, y->tout, n));
    mm(m, y->lout, y->tout, m->score, m->x, m->vd, dim, n, n, 1);
    vk_barrier(m->vk);
}

/* An LFM2 short-conv layer for n rows (nemotron_h.c's shortconv_rows): [b | c | x] =
 * in_proj(rmsnorm(x)), then x += out_proj(c * conv(b * x)). q35_conv.comp's gated mode runs
 * the conv a thread a channel and carries each slot's history in scs; a row at position 0
 * starts from zeros, so no host op resets a slot. */
static void record_sconv(VkModel *m, const Layer *y, int n, uint64_t pos_addr,
                         uint64_t slot_addr) {
    const int dim = m->dim;
    block_in(m, y->rms_att, n, reads_xq(m, y->tsin, n));
    mm(m, y->sc_in, y->tsin, m->xb, m->sbcx, dim, 3 * dim, n, n, 0);
    vk_barrier(m->vk);
    PQ35Conv pc = { vk_buf_addr(m->sbcx), vk_buf_addr(m->sco), vk_buf_addr(m->scs),
                    vk_buf_addr(y->sc_conv), pos_addr, slot_addr, (uint32_t)n, (uint32_t)dim,
                    (uint32_t)m->sc_k, (uint32_t)y->si, (uint32_t)m->n_sc, 1 };
    vk_dispatch(m->vk, m->p_q35_conv, &pc, (uint32_t)(dim + LOCAL - 1) / LOCAL, 1, 1);
    vk_barrier(m->vk);
    quant_x(m, m->sco, dim, n, reads_xq(m, y->tsout, n));
    mm(m, y->sc_out, y->tsout, m->sco, m->x, dim, dim, n, n, 1);
    vk_barrier(m->vk);
}

/* A layer's attention for n rows: x += the attention block's output. */

/* A per-head stack (k_b or v_b: head h's d x n matrix at h x stride) over the (row, head)
 * entries mla_sort_rec grouped by head: out[r][h] = W_h . x[r][h] for every row and head,
 * x and out [rows][nq][width]. */
static void mla_heads_mm(VkModel *m, const VkBuf *w, int wt, size_t stride, const VkBuf *x,
                         VkBuf *out, int nin, int d, int n) {
    const int E = n * m->nq;
    /* Gather and scatter on the entry itself: x's and out's rows are the entries (r * nq +
     * h), which moe_sort's er holds for each sorted entry (its xr is the row r). */
    const uint64_t eer = vk_buf_addr(m->eer);
    PMoeMm p = { vk_buf_addr(w), vk_buf_addr(x), vk_buf_addr(out), vk_buf_addr(m->eid), eer, eer,
                 (uint64_t)stride, (uint32_t)nin, (uint32_t)d, (uint32_t)E, (uint32_t)wt, 1, 1,
                 vk_buf_addr(m->etl), 0 };
    const uint32_t gx = (uint32_t)(d + 63) / 64;
    if (E <= MOE_MV_ENTRIES && m->moe_mv_on) {
        vk_dispatch(m->vk, m->p_moe_mv, &p, gx, (uint32_t)E, 1);
        return;
    }
    double per_tile = 32.0 * (double)nin * (double)d;
    int step = per_tile >= MOE_MM_DISPATCH_FMAS ? 1 : (int)(MOE_MM_DISPATCH_FMAS / per_tile);
    for (int t0 = 0; t0 < m->etl_n; t0 += step) {
        int nt = m->etl_n - t0 < step ? m->etl_n - t0 : step;
        p.t0 = (uint32_t)t0;
        vk_dispatch(m->vk, m->p_moe_mm, &p, gx, (uint32_t)nt, 1);
    }
}

/* An absorbed MLA layer's attention for n rows (mla_absorbed_forward_rows' order): x +=
 * wo . v_b(attention over the latent cache of q_abs = k_b . q_nope and q_pe). The KV row of
 * a position is [rmsnorm(c) | rope(k_pe)] (kv_store with one head of lora + rope); each head's
 * k_b and v_b run as moe_mm "experts" over the step's (row, head) entries, sorted by head once
 * a step (moe_sort on mpick, h for entry r * nq + h). */
static void record_mla(VkModel *m, const Layer *y, int n, uint64_t pos_addr,
                       uint64_t slot_addr) {
    const Config *cfg = m->cfg;
    const int dim = m->dim, nq = m->nq, lora = m->mla_lora, rope = m->mla_rope;
    const int nope = m->mla_nope, vd = m->mla_v, qw = nope + rope, kw = lora + rope;
    const float eps = cfg->rms_norm_eps;
    /* Step 1: the input norm, the KV compression and the query (or its LoRA). Both matmuls
     * on xb run first, on the 8-bit rows block_in left in xq, before the query LoRA's
     * quant_x of mqr replaces them. */
    block_in(m, y->rms_att, n,
             reads_xq(m, m->mla_ql > 0 ? y->tqa : y->tqn, n) || reads_xq(m, y->tml, n));
    mm(m, y->mla_l, y->tml, m->xb, m->mla_in, dim, kw, n, n, 0);
    if (m->mla_ql > 0) {
        mm(m, y->mqa, y->tqa, m->xb, m->mqr, dim, m->mla_ql, n, n, 0);
        vk_barrier(m->vk);
        sub_norm(m, m->mqr, y->mqa_n, m->mla_ql, n);
        quant_x(m, m->mqr, m->mla_ql, n, reads_xq(m, y->tqn, n));
        mm(m, y->mqn, y->tqn, m->mqr, m->mq, m->mla_ql, nq * qw, n, n, 0);
    } else {
        mm(m, y->mqn, y->tqn, m->xb, m->mq, dim, nq * qw, n, n, 0);
    }
    vk_barrier(m->vk);
    /* Step 2: the latent's norm (in place on each row's first lora), then RoPE on q_pe (each
     * head's last rope of qw) and k_pe (the row's last rope of kw), NORM pairs with YaRN. */
    PMlaRow pm = { vk_buf_addr(m->mla_in), vk_buf_addr(y->mla_n), 0, (uint32_t)n,
                   (uint32_t)lora, (uint32_t)kw, 0, 0, 0, eps, 0 };
    vk_dispatch(m->vk, m->p_mla_row, &pm, (uint32_t)n, 1, 1);
    PRope ro = { vk_buf_addr(m->mq) + (uint64_t)nope * 4, vk_buf_addr(m->mla_in) +
                 (uint64_t)lora * 4, pos_addr, vk_buf_addr(m->mla_freq), (uint32_t)n,
                 (uint32_t)nq, 1u, (uint32_t)rope, 0u,
                 cfg->rope_freq_scale > 0.0f ? cfg->rope_freq_scale : 1.0f,
                 cfg->rope_yarn_ext_factor, cfg->rope_yarn_attn_factor, m->mla_corr[0],
                 m->mla_corr[1], (uint32_t)rope, (uint32_t)qw, (uint32_t)kw };
    vk_dispatch(m->vk, m->p_rope, &ro, (uint32_t)n, 1, 1);
    vk_barrier(m->vk);
    /* Step 3: the cache row [c | k_pe] at each row's position. */
    PKv pk = { vk_buf_addr(m->mla_in), vk_buf_addr(m->mla_in), kv_arg(m, 0), kv_arg(m, 1),
               pos_addr, tbl_addr(m, slot_addr, 0), (uint32_t)n, 1u, (uint32_t)kw,
               (uint32_t)m->max_seq, (uint32_t)y->kv_ofs, (uint32_t)m->pos_elems, 0, 0 };
    vk_dispatch(m->vk, m->p_kv, &pk, (uint32_t)n, 1, 1);
    /* Step 4: q_abs = k_b[h] . q_nope[h] into each entry's first lora of mqa_s, and q_pe
     * copied after it; the entries sorted by head once for both stacks. */
    /* Each entry's q_nope compact (the stacks read rows of their input width), q_pe after
     * where q_abs goes. */
    PMlaRow pc = { vk_buf_addr(m->mq), 0, vk_buf_addr(m->mqn_s), (uint32_t)(n * nq),
                   (uint32_t)nope, (uint32_t)qw, 0, (uint32_t)nope, 0, 0.0f, 1u };
    vk_dispatch(m->vk, m->p_mla_row, &pc, (uint32_t)(n * nq), 1, 1);
    PMlaRow pe = { vk_buf_addr(m->mq), 0, vk_buf_addr(m->mqa_s), (uint32_t)(n * nq),
                   (uint32_t)rope, (uint32_t)qw, (uint32_t)nope, (uint32_t)kw, (uint32_t)lora,
                   0.0f, 1u };
    vk_dispatch(m->vk, m->p_mla_row, &pe, (uint32_t)(n * nq), 1, 1);
    moe_sort_rec(m, vk_buf_addr(m->mpick), n * nq, nq, 1);
    vk_barrier(m->vk);
    mla_heads_mm(m, y->mkb, y->tkb, y->skb, m->mqn_s, m->mlat, nope, lora, n);
    vk_barrier(m->vk);
    PMlaRow pa_ = { vk_buf_addr(m->mlat), 0, vk_buf_addr(m->mqa_s), (uint32_t)(n * nq),
                    (uint32_t)lora, (uint32_t)lora, 0, (uint32_t)kw, 0, 0.0f, 1u };
    vk_dispatch(m->vk, m->p_mla_row, &pa_, (uint32_t)(n * nq), 1, 1);
    vk_barrier(m->vk);
    /* Step 5: the attention, a workgroup per (row, head), into each entry's latent sum. */
    PAttnMla pa = { vk_buf_addr(m->mqa_s), kv_arg(m, 0), pos_addr, tbl_addr(m, slot_addr, 0),
                    vk_buf_addr(m->mlat), (uint32_t)n, (uint32_t)nq, (uint32_t)kw,
                    (uint32_t)lora, (uint32_t)m->max_seq, (uint32_t)y->kv_ofs,
                    (uint32_t)m->pos_elems, m->mla_scale };
    vk_dispatch(m->vk, m->p_attn_mla, &pa, (uint32_t)n, (uint32_t)nq, 1);
    vk_barrier(m->vk);
    /* Step 6: each head's v_b over its latent sum into att, then x += wo . att. */
    mla_heads_mm(m, y->mvb, y->tvb, y->svb, m->mlat, m->att, lora, vd, n);
    vk_barrier(m->vk);
    quant_x(m, m->att, nq * vd, n, reads_xq(m, y->to, n));
    if (cfg->residual_scale > 0.0f) {
        mm(m, y->wo, y->to, m->att, m->xb, nq * vd, dim, n, n, 0);
        vk_barrier(m->vk);
        scale_rows(m, m->xb, n * dim, 0, cfg->residual_scale);
        add_rows(m, m->x, m->xb, n * dim);
        return;
    }
    mm(m, y->wo, y->to, m->att, m->x, nq * vd, dim, n, n, 1);
    vk_barrier(m->vk);
}
/* Qwen4's indexer on full layer y (qwen4_qsa_rows, the CUDA module's record_qsa): every
 * row's raw key into its slot's keys, the blocks the rows complete pooled, then each row's
 * queries normed and rotated, its blocks scored and picked (qsa_pick.comp: none while the
 * row's blocks fit the budget), and the rows with picks attend to those cells only
 * (attn_sel.comp over att's dense rows). xb holds the block's input (the mixer's output). */
static void record_qsa(VkModel *m, const Layer *y, int n, float scale, uint64_t pos_addr,
                       uint64_t slot_addr) {
    const int d = m->qsa_d, S = m->n_slots;
    const size_t nb = (size_t)m->max_seq / (size_t)m->qsa_ratio + 1;
    const uint64_t raw = vk_buf_addr(m->qsa_raw) + (uint64_t)y->qi * S * m->max_seq * d * 4;
    const uint64_t pool = vk_buf_addr(m->qsa_pool) + (uint64_t)y->qi * S * nb * d * 4;
    const float eps = m->cfg->rms_norm_eps;
    mm(m, y->xk, y->txk, m->xb, m->qsa_kr, m->dim, d, n, n, 0);
    mm(m, y->xq, y->txq, m->xb, m->qsa_q, m->dim, m->qsa_h * d, n, n, 0);
    vk_barrier(m->vk);
    PQsaStore ps = { vk_buf_addr(m->qsa_kr), raw, pool, vk_buf_addr(y->xkn), vk_buf_addr(m->freq),
                     pos_addr, slot_addr, (uint32_t)n, (uint32_t)d, (uint32_t)m->qsa_ratio,
                     (uint32_t)m->max_seq, (uint32_t)m->qsa_rot, 0, eps };
    vk_dispatch(m->vk, m->p_qsa_store, &ps, (uint32_t)n, 1, 1);
    vk_barrier(m->vk);
    ps.mode = 1;
    vk_dispatch(m->vk, m->p_qsa_store, &ps, (uint32_t)n, 1, 1);
    /* The query heads' norm and NEOX rotation (qk_norm and rope with no K heads; their K
     * address is q's, never read). */
    PQkNorm pq = { vk_buf_addr(m->qsa_q), vk_buf_addr(m->qsa_q), vk_buf_addr(y->xqn),
                   vk_buf_addr(y->xqn), (uint32_t)n, (uint32_t)m->qsa_h, 0, (uint32_t)d, eps, 0,
                   vk_buf_addr(m->qsa_q) };
    vk_dispatch(m->vk, m->p_qk_norm, &pq, (uint32_t)n, (uint32_t)m->qsa_h, 1);
    vk_barrier(m->vk);
    PRope ro = { vk_buf_addr(m->qsa_q), vk_buf_addr(m->qsa_q), pos_addr, vk_buf_addr(m->freq),
                 (uint32_t)n, (uint32_t)m->qsa_h, 0, (uint32_t)d, 1u, 1.0f, 0.0f, 1.0f,
                 m->yarn_corr[0], m->yarn_corr[1], (uint32_t)m->qsa_rot, 0, 0 };
    vk_dispatch(m->vk, m->p_rope, &ro, (uint32_t)n, 1, 1);
    vk_barrier(m->vk);
    PQsaPick pk = { vk_buf_addr(m->qsa_q), pool, pos_addr, slot_addr, vk_buf_addr(m->qsa_score),
                    vk_buf_addr(m->qsa_sel), vk_buf_addr(m->qsa_nsel), (uint32_t)n,
                    (uint32_t)m->qsa_h, (uint32_t)d, (uint32_t)m->qsa_ratio,
                    (uint32_t)m->qsa_top, (uint32_t)m->max_seq, (uint32_t)m->qsa_stride };
    vk_dispatch(m->vk, m->p_qsa_pick, &pk, (uint32_t)n, 1, 1);
    vk_barrier(m->vk);
    PAttnSel pa = { vk_buf_addr(m->q), kv_arg(m, 0), kv_arg(m, 1),
                    tbl_addr(m, slot_addr, 0),
                    vk_buf_addr(m->qsa_sel), vk_buf_addr(m->qsa_nsel), vk_buf_addr(m->att),
                    kv_arg(m, 2), kv_arg(m, 3), (uint32_t)n, (uint32_t)m->nq,
                    (uint32_t)y->nk, (uint32_t)m->max_seq, (uint32_t)y->kv_ofs,
                    (uint32_t)m->pos_elems, (uint32_t)m->qsa_stride, scale };
    vk_dispatch(m->vk, m->p_attn_sel, &pa, (uint32_t)n, (uint32_t)m->nq, 1);
}

/* ── LoRA adapters and steering on the part (row 5-93) ─────────────────────────
 *
 * vk_model_set_extras (before begin) uploads what the step's rows need and
 * fills the host-visible tables the recording reads by address; the
 * recording depends only on whether the step has adapters and steering
 * (step_key's bits), so a replay reads the next step's tables. lora_a.comp
 * and lora_b.comp follow lora_matmul.c: t = A x in f32 from the projection's
 * f32 input, then y += scale * B t, a row without an adapter never written;
 * one shrink and one expand for the targets that share an input. Ranks past
 * VK_LORA_KMAX are refused. */
#define VK_LORA_KMAX 256       /* lora_a.comp's and lora_b.comp's KMAX: ex_t's row stride */
#define VK_LORA_TARGETS 7

/* The input width n and output width d of target t at part layer y. */
static void lora_shape(const VkModel *m, const Layer *y, int t, int *n, int *d) {
    static const int in_dim[VK_LORA_TARGETS] = { 1, 1, 1, 0, 1, 1, 0 };
    const int w[VK_LORA_TARGETS] = { y->qd, y->kvd, y->kvd, m->dim, y->hid, y->hid, m->dim };
    *n = in_dim[t] ? m->dim : t == LORA_TARGET_O ? y->qd : y->hid;
    *d = w[t];
}

/* The adapter's bytes on the device: every module's A [rank][n] and B
 * [d][rank] as f16, for the part's layers. */
static size_t lora_dev_bytes(const VkModel *m, const LoRAWeights *l) {
    size_t b = 0;
    for (int i = 0; i < m->n_layers; i++)
        for (int t = 0; t < VK_LORA_TARGETS; t++) {
            const LoRAModule *mo = lora_target(l, (LoRaTargetBit)t, m->l0 + i);
            int n, d;
            lora_shape(m, &m->L[i], t, &n, &d);
            if (mo && mo->rank > 0) b += (size_t)mo->rank * (size_t)(n + d) * 2;
        }
    return b;
}

static void lora_dev_free(VkModel *m, VkLoraDev *e) {
    if (e->buf) m->device_bytes -= vk_buf_size(e->buf);
    vk_buf_free(m->vk, e->buf);
    memset(e, 0, sizeof(*e));
}

/* Entry k: l's A and B uploaded (the f32 arrays hold f16 values, so the
 * cast is exact), their addresses into ex_tab's entry k for every layer
 * and target. Returns 0, or -1 out of device memory. */
static int lora_dev_load(VkModel *m, int k, const LoRAWeights *l) {
    VkLoraDev *e = &m->lora_dev[k];
    const size_t bytes = lora_dev_bytes(m, l);
    uint16_t *h = (uint16_t *)malloc(bytes ? bytes : 2);
    VkBuf *b = h ? vk_buf_new(m->vk, bytes ? bytes : 2, 0) : NULL;
    if (!b) {
        free(h);
        return -1;
    }
    size_t at = 0;
    uint32_t *tab = (uint32_t *)vk_buf_map(m->ex_tab);
    for (int i = 0; i < m->n_layers; i++)
        for (int t = 0; t < VK_LORA_TARGETS; t++) {
            const LoRAModule *mo = lora_target(l, (LoRaTargetBit)t, m->l0 + i);
            uint32_t *ea = tab + (((size_t)i * VK_LORA_TARGETS + t) * 2 * m->n_slots + k) * 4;
            uint32_t *eb = ea + (size_t)m->n_slots * 4;
            memset(ea, 0, 16);
            memset(eb, 0, 16);
            if (!mo || mo->rank <= 0) continue;
            int n, d;
            lora_shape(m, &m->L[i], t, &n, &d);
            const size_t na = (size_t)mo->rank * n, nb = (size_t)d * mo->rank;
            const uint64_t a = vk_buf_addr(b) + at * 2, bb = a + na * 2;
            for (size_t j = 0; j < na; j++) h[at + j] = float_to_half(mo->A[j]);
            /* B [d][rank] goes in transposed, [rank][d] (lora_b.comp reads it by output). */
            for (int o = 0; o < d; o++)
                for (int k = 0; k < mo->rank; k++)
                    h[at + na + (size_t)k * d + o] =
                        float_to_half(mo->B[(size_t)o * mo->rank + k]);
            at += na + nb;
            uint32_t sc;
            memcpy(&sc, &mo->scale, 4);
            const uint32_t va[4] = { (uint32_t)a, (uint32_t)(a >> 32), (uint32_t)mo->rank, 0 };
            const uint32_t vb[4] = { (uint32_t)bb, (uint32_t)(bb >> 32), (uint32_t)mo->rank, sc };
            memcpy(ea, va, 16);
            memcpy(eb, vb, 16);
        }
    const int rc = bytes ? vk_upload(m->vk, b, 0, h, bytes) : 0;
    free(h);
    if (rc != 0) {
        vk_buf_free(m->vk, b);
        return -1;
    }
    e->id = l->id;
    e->buf = b;
    m->device_bytes += vk_buf_size(b);
    return 0;
}

/* The entry holding l, loading it into the least recently used entry no
 * row of this step took yet (used < ex_clock) when none does; -1 out of
 * memory. A step's rows have at most n_slots adapters. */
static int lora_dev_find(VkModel *m, const LoRAWeights *l) {
    int victim = -1;
    for (int k = 0; k < m->n_slots; k++) {
        if (m->lora_dev[k].id == l->id) return k;
        if (m->lora_dev[k].used == m->ex_clock) continue;
        if (victim < 0 || m->lora_dev[k].used < m->lora_dev[victim].used) victim = k;
    }
    if (victim < 0) return -1;
    lora_dev_free(m, &m->lora_dev[victim]);
    return lora_dev_load(m, victim, l) == 0 ? victim : -1;
}

/* The step's tables, made at the first step with extras: ex_tab
 * [layer][target][A, B][n_slots] uvec4, ex_row [max_rows], ex_steer
 * [max_rows][2] uvec4 (host visible). */
static int extras_alloc(VkModel *m) {
    if (m->ex_tab) return 0;
    const size_t tab = (size_t)m->n_layers * VK_LORA_TARGETS * 2 * m->n_slots * 16;
    m->lora_dev = (VkLoraDev *)calloc((size_t)m->n_slots, sizeof(VkLoraDev));
    m->steer_dev = (VkSteerDev *)calloc(STEER_MAX_VECTORS + 1, sizeof(VkSteerDev));
    m->ex_tab = vk_buf_new(m->vk, tab, VK_BUF_UPLOAD);
    m->ex_row = vk_buf_new(m->vk, (size_t)m->max_rows * 4, VK_BUF_UPLOAD);
    m->ex_steer = vk_buf_new(m->vk, (size_t)m->max_rows * 32, VK_BUF_UPLOAD);
    m->ex_t = vk_buf_new(m->vk, (size_t)m->max_rows * 3 * VK_LORA_KMAX * 4, 0);
    if (!m->lora_dev || !m->steer_dev || !m->ex_tab || !m->ex_row || !m->ex_steer || !m->ex_t)
        return -1;
    memset(vk_buf_map(m->ex_tab), 0, tab);
    return 0;
}

/* The device copy of v ([n_layers][dim] then {has, inv_norm2} per layer),
 * kept for the part's life: vectors are never freed while parts exist. */
static const VkSteerDev *steer_dev_find(VkModel *m, const SteerVec *v) {
    for (int i = 0; i < m->n_steer_dev; i++)
        if (m->steer_dev[i].v == v) return &m->steer_dev[i];
    if (m->n_steer_dev >= STEER_MAX_VECTORS + 1 || v->dim != m->dim) return NULL;
    const size_t nl = (size_t)v->n_layers, bytes = nl * (size_t)v->dim * 4 + nl * 8;
    unsigned char *h = (unsigned char *)malloc(bytes);
    VkBuf *b = h ? vk_buf_new(m->vk, bytes, 0) : NULL;
    if (!b) {
        free(h);
        return NULL;
    }
    memcpy(h, v->v, nl * (size_t)v->dim * 4);
    uint32_t *meta = (uint32_t *)(h + nl * (size_t)v->dim * 4);
    for (size_t l = 0; l < nl; l++) {
        meta[2 * l] = v->has[l];
        memcpy(&meta[2 * l + 1], &v->inv_norm2[l], 4);
    }
    const int rc = vk_upload(m->vk, b, 0, h, bytes);
    free(h);
    if (rc != 0) {
        vk_buf_free(m->vk, b);
        return NULL;
    }
    VkSteerDev *e = &m->steer_dev[m->n_steer_dev++];
    e->v = v;
    e->buf = b;
    m->device_bytes += vk_buf_size(b);
    return e;
}

int vk_model_set_extras(VkModel *m, const DvRowExtras *ex, int n) {
    if (!m) return -1;
    m->lora_on = m->steer_on = 0;
    if (!ex) return 0;
    if (n > m->max_rows || !vk_model_extras(m, NULL) || extras_alloc(m) != 0) return -1;
    int *row = (int *)vk_buf_map(m->ex_row);
    uint32_t *st = (uint32_t *)vk_buf_map(m->ex_steer);
    m->ex_clock++;
    for (int r = 0; r < n; r++) {
        row[r] = -1;
        memset(st + (size_t)r * 8, 0, 32);
        const LoRAWeights *l = ex[r].lora;
        if (l) {
            if (l->rank > VK_LORA_KMAX) {
                fprintf(stderr, "[vulkan] a LoRA adapter of rank %d: a part takes rank %d at "
                        "most\n", l->rank, VK_LORA_KMAX);
                return -1;
            }
            const int k = lora_dev_find(m, l);
            if (k < 0) return -1;
            m->lora_dev[k].used = m->ex_clock;
            row[r] = k;
            m->lora_on = 1;
        }
        /* steer_apply's rule: nothing for a scale of 0 or an empty range. */
        const SteerUse *u = &ex[r].steer;
        if (!u->v || u->scale == 0.0f || u->l1 < 0 || u->l1 < u->l0) continue;
        const VkSteerDev *d = steer_dev_find(m, u->v);
        if (!d) return -1;
        const uint64_t a = vk_buf_addr(d->buf), meta = a + (uint64_t)u->v->n_layers * u->v->dim * 4;
        uint32_t sc;
        memcpy(&sc, &u->scale, 4);
        const uint32_t e[8] = { (uint32_t)a, (uint32_t)(a >> 32), sc, (uint32_t)u->mode,
                                (uint32_t)(u->l0 < 0 ? 0 : u->l0), (uint32_t)u->l1,
                                (uint32_t)meta, (uint32_t)(meta >> 32) };
        memcpy(st + (size_t)r * 8, e, 32);
        m->steer_on = 1;
    }
    return 0;
}

unsigned vk_model_extras(const VkModel *m, const char *why[2]) {
    /* Each reason names both features, so one string serves both. */
    const char *no = !m ? "no Vulkan part"
                   : m->host ? "LoRA adapters and steering do not run on a Vulkan MoE split "
                               "part (host FFN) yet"
                   : m->q4 || m->q35 ? "LoRA adapters and steering do not run on Qwen3.5 or "
                                       "Qwen4 (nor on the CPU)"
                   : m->n_sc ? "LoRA adapters and steering do not run on LFM2 (nor on the CPU)"
                   : m->g4_pw > 0 || m->w->g4 ? "LoRA adapters and steering do not run on a "
                                                "Vulkan Gemma 4 part yet"
                   : m->mla ? "LoRA adapters and steering do not run on a Vulkan MLA "
                              "(DeepSeek-V2/V3) part yet"
                   : NULL;
    if (why) why[0] = why[1] = no;
    return no ? 0u : (unsigned)(DV_STEP_LORA | DV_STEP_STEER);
}

/* LoRA for targets ts[0..nt) of part layer i, all reading x (rows rows), into ys[]: the
 * shrink (lora_a.comp) into ex_t, a barrier, the expand (lora_b.comp). A barrier first too:
 * the expand adds into what the projections just wrote. None after (the caller's next one
 * orders it). */
static void lora_group(VkModel *m, int i, const int *ts, int nt, const VkBuf *x, VkBuf *const *ys,
                       int rows) {
    PLoraA a;
    PLoraB b;
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    a.x = vk_buf_addr(x);
    a.slot = b.slot = vk_buf_addr(m->ex_row);
    a.t = b.t = vk_buf_addr(m->ex_t);
    a.n_slots = b.n_slots = (uint32_t)m->n_slots;
    int n = 0, d = 0;
    uint32_t dsum = 0;
    for (int j = 0; j < nt; j++) {
        lora_shape(m, &m->L[i], ts[j], &n, &d);
        a.tab[j] = b.tab[j] = vk_buf_addr(m->ex_tab) +
                              ((uint64_t)i * VK_LORA_TARGETS + ts[j]) * 2 * m->n_slots * 16;
        b.y[j] = vk_buf_addr(ys[j]);
        b.d[j] = (uint32_t)d;
        dsum += (uint32_t)d;
    }
    a.n = (uint32_t)n;
    b.nt = (uint32_t)nt;
    vk_barrier(m->vk);
    vk_dispatch(m->vk, m->p_lora_a, &a, (uint32_t)rows, 8u * (uint32_t)nt, 1);
    vk_barrier(m->vk);
    vk_dispatch(m->vk, m->p_lora_b, &b, (dsum + LOCAL - 1) / LOCAL, (uint32_t)rows, 1);
}

/* Steering after part layer i for rows rows of x; a barrier after. */
static void record_steer(VkModel *m, int i, int rows) {
    PSteer p = { vk_buf_addr(m->x), vk_buf_addr(m->ex_steer), (uint32_t)m->dim, (uint32_t)rows,
                 (uint32_t)(m->l0 + i) };
    vk_dispatch(m->vk, m->p_steer, &p, (uint32_t)rows, 1, 1);
    vk_barrier(m->vk);
}

static void record_attn(VkModel *m, const Layer *y, int l, int n, int split, int chunk,
                        uint64_t pos_addr, uint64_t slot_addr) {
    const Config *cfg = m->cfg;
    const int dim = m->dim;
    /* The layer's own shape (Gemma 4's layers differ in head width and KV heads). A layer that
     * reads an earlier layer's KV (kv_src) computes Q alone: its K stays as it is (the rope
     * below rotates it unread) and its attention reads the source's cells. */
    const int qd = y->qd, kvd = y->kvd, hd = y->hd, nk = y->nk, own_kv = y->kv_src < 0;
    const Layer *kl = own_kv ? y : &m->L[y->kv_src];   /* the layer whose KV it reads */
    const int kv_ofs = kl->kv_ofs, kk = kl->kv_kind;
    /* Its kind's blocks: the sliding layers' own (VkModel.swa, KV arrays 4 to 7), else the
     * part's. */
    const int ka = kk ? 4 : 0;
    const uint32_t pe = (uint32_t)(kk ? m->pos_elems_swa : m->pos_elems);
    const float scale = cfg->attn_scale > 0.0f ? cfg->attn_scale : 1.0f / sqrtf((float)hd);
    static const int QKV[3] = { 0, 1, 2 }, O[1] = { 3 };
    block_in(m, y->rms_att, n,
             reads_xq(m, y->tq, n) || (y->wk && reads_xq(m, y->tk, n)) ||
                 (y->wv && reads_xq(m, y->tv, n)));
    tr_rotate(m, y, QKV, !own_kv ? 1 : y->wv ? 3 : 2, m->xb, dim, n);
    /* Qwen3.5: wq gives each head's Q and its output gate, split here. */
    mmw(m, y, 0, y->wq, y->tq, m->xb, m->q35 ? m->qg : m->q, dim, m->q35 ? 2 * qd : qd, n, 0);
    if (own_kv) mmw(m, y, 1, y->wk, y->tk, m->xb, m->k, dim, kvd, n, 0);
    if (y->wv) mmw(m, y, 2, y->wv, y->tv, m->xb, m->v, dim, kvd, n, 0);
    /* LoRA's q, k and v deltas, before the biases, norms and RoPE (attention.c's order). */
    if (m->lora_on) {
        static const int T_QKV[3] = { LORA_TARGET_Q, LORA_TARGET_K, LORA_TARGET_V };
        VkBuf *ys[3] = { m->q, m->k, m->v };
        lora_group(m, l, T_QKV, 3, m->xb, ys, n);
    }
    vk_barrier(m->vk);
    if (m->q35) q35_gate(m, y, n, 0);
    /* A layer without attn_v (Gemma 4's global ones) takes V from K's projection, before
     * K's norm and RoPE (qwen3moe_attention.c's order). */
    if (own_kv && !y->wv) {
        vk_copy(m->vk, m->k, 0, m->v, 0, (size_t)n * (size_t)kvd * 4);
        vk_barrier(m->vk);
    }
    if (y->bq) { add_bias(m, m->q, y->bq, n, qd); add_bias(m, m->k, y->bk, n, kvd); add_bias(m, m->v, y->bv, n, kvd); vk_barrier(m->vk); }
    if (y->qn) {   /* both norms or neither (the loader's pair) */
        /* Gemma 4's V norm (no weight) rides along as nv more heads. */
        const uint32_t nv = cfg->v_norm && own_kv ? (uint32_t)nk : 0u;
        PQkNorm pq = { vk_buf_addr(m->q), vk_buf_addr(m->k), vk_buf_addr(y->qn), vk_buf_addr(y->kn), (uint32_t)n,
                       (uint32_t)m->nq, (uint32_t)nk, (uint32_t)hd, cfg->rms_norm_eps, nv,
                       vk_buf_addr(m->v) };
        vk_dispatch(m->vk, m->p_qk_norm, &pq, (uint32_t)n, (uint32_t)m->nq + (uint32_t)nk + nv,
                    1);
        vk_barrier(m->vk);
    }
    const int swa = config_layer_is_swa(cfg, m->l0 + l);
    /* Gemma 3's sliding layers: their own base over the whole head, no scaling
     * (qwen3moe_attention.c's q3_rope_rotate). */
    const int own = swa && m->freq_swa;
    /* Qwen3.5 rotates its partial width in NEOX pairs, unscaled (rope_apply_neox_partial);
     * LFM2 its whole head, unscaled (nemotron_h.c's attn_rows). */
    const int plain = own || m->q35 || m->n_sc;
    PRope ro = { vk_buf_addr(m->q), vk_buf_addr(m->k), pos_addr,
                 vk_buf_addr(own ? m->freq_swa : m->freq), (uint32_t)n,
                 (uint32_t)m->nq, (uint32_t)nk, (uint32_t)hd,
                 m->q35 ? 1u : (uint32_t)cfg->rope_layout,
                 plain ? 1.0f : cfg->rope_freq_scale > 0.0f ? cfg->rope_freq_scale : 1.0f,
                 plain ? 0.0f : cfg->rope_yarn_ext_factor,
                 plain ? 1.0f : cfg->rope_yarn_attn_factor, m->yarn_corr[0],
                 m->yarn_corr[1], (uint32_t)(own ? hd : m->rot), 0, 0 };
    /* SmolLM3's NoPE layers leave Q and K unrotated (qwen3moe_attention.c's q3_rope). */
    if (!config_layer_is_nope(cfg, m->l0 + l)) {
        vk_dispatch(m->vk, m->p_rope, &ro, (uint32_t)n, 1, 1);
        vk_barrier(m->vk);
    }
    if (own_kv) {
        PKv pk = { vk_buf_addr(m->k), vk_buf_addr(m->v), kv_arg(m, ka), kv_arg(m, ka + 1),
                   pos_addr, tbl_addr(m, slot_addr, kk), (uint32_t)n, (uint32_t)nk, (uint32_t)hd,
                   (uint32_t)m->max_seq, (uint32_t)kv_ofs, pe, kv_arg(m, ka + 2),
                   kv_arg(m, ka + 3) };
        vk_dispatch(m->vk, m->p_kv, &pk, (uint32_t)n, 1, 1);
        vk_barrier(m->vk);
    }
    PAttn pa = { vk_buf_addr(m->q), kv_arg(m, ka), kv_arg(m, ka + 1), pos_addr,
                 tbl_addr(m, slot_addr, kk),
                 vk_buf_addr(m->att), (uint32_t)n, (uint32_t)m->nq, (uint32_t)nk,
                 swa ? (uint32_t)cfg->swa_window : 0u,
                 (uint32_t)m->max_seq, (uint32_t)kv_ofs, pe, scale, 0, 0,
                 vk_buf_addr(m->attn_part), 0, kv_arg(m, ka + 2), kv_arg(m, ka + 3),
                 kv_addr(y->sinks) };
    VkPipe *p_attn = y->kind ? m->p_attn_s : m->p_attn;
    VkPipe *p_gqa = y->kind ? m->p_attn_gqa_s : m->p_attn_gqa;
    if (m->attn_kind == VK_ATTN_GQA && split > 1) {
        /* split-K: (row, KV head, chunk) workgroups, then combine */
        pa.n_split = (uint32_t)split;
        pa.chunk = (uint32_t)chunk;
        vk_dispatch(m->vk, p_gqa, &pa, (uint32_t)n, (uint32_t)nk, (uint32_t)split);
        vk_barrier(m->vk);
        PAttnReduce pr2 = { vk_buf_addr(m->attn_part), vk_buf_addr(m->att), (uint32_t)n, (uint32_t)m->nq,
                            (uint32_t)hd, (uint32_t)split, 0 };
        vk_dispatch(m->vk, m->p_attn_reduce, &pr2, (uint32_t)n, (uint32_t)m->nq, 1);
    } else if (m->attn_kind == VK_ATTN_GQA) {   /* one workgroup per KV head, K/V read once per group */
        vk_dispatch(m->vk, p_gqa, &pa, (uint32_t)n, (uint32_t)nk, 1);
    } else if (m->n_blocks > 0) {
        /* Prompt runs in blocks on attn_rows, the other rows on attn
         * through the row map (meta, written by begin). */
        uint64_t blocks = slot_addr + (uint64_t)m->max_rows * 4;
        pa.map = blocks;
        if (m->rows_split > 0) {
            /* Chunks of the context across workgroups, then attn_reduce over the
             * blocks' rows (the rest rows go to attn below, untouched by it). */
            PAttn pb = pa;
            pb.chunk = (uint32_t)ROWS_CHUNK;
            pb.n_split = (uint32_t)m->rows_split;
            pb.part = vk_buf_addr(m->rows_part);
            vk_dispatch(m->vk, m->p_attn_rows, &pb, (uint32_t)m->n_blocks, (uint32_t)m->nq,
                        (uint32_t)m->rows_split);
            vk_barrier(m->vk);
            PAttnReduce pr2 = { vk_buf_addr(m->rows_part), vk_buf_addr(m->att), (uint32_t)n,
                                (uint32_t)m->nq, (uint32_t)m->hd, (uint32_t)m->rows_split,
                                blocks };
            vk_dispatch(m->vk, m->p_attn_reduce, &pr2, (uint32_t)m->n_blocks * ROWS_QB,
                        (uint32_t)m->nq, 1);
        } else {
            vk_dispatch(m->vk, m->p_attn_rows, &pa, (uint32_t)m->n_blocks, (uint32_t)m->nq, 1);
        }
        if (m->n_rest > 0) {
            pa.map = blocks + (uint64_t)m->max_rows * 8;
            vk_dispatch(m->vk, p_attn, &pa, (uint32_t)m->n_rest, (uint32_t)m->nq, 1);
        }
    } else {
        vk_dispatch(m->vk, p_attn, &pa, (uint32_t)n, (uint32_t)m->nq, 1);
    }
    vk_barrier(m->vk);
    /* Qwen4's sparse attention: rows past the indexer's budget attend to their picked cells
     * only, over the dense output just written. */
    if (y->qsa) {
        record_qsa(m, y, n, scale, pos_addr, slot_addr);
        vk_barrier(m->vk);
    }
    if (m->q35) q35_gate(m, y, n, 1);
    if (y->sub_att) sub_norm(m, m->att, y->sub_att, qd, n);
    quant_x(m, m->att, qd, n, reads_xq(m, y->to, n));
    tr_rotate(m, y, O, 1, m->att, qd, n);
    /* LoRA's o delta goes where wo's product does, before the bias (and Gemma's norm). */
    static const int T_O[1] = { LORA_TARGET_O };
    if (y->post_att || cfg->residual_scale > 0.0f) {
        /* Gemma: x += rmsnorm(wo . att + bo); Granite: x += residual_scale * (wo . att + bo);
         * qwen3moe_attention.c's order. */
        mmw(m, y, 3, y->wo, y->to, m->att, m->xb, qd, dim, n, 0);
        if (m->lora_on) lora_group(m, l, T_O, 1, m->att, &m->xb, n);
        vk_barrier(m->vk);
        if (y->bo) { add_bias(m, m->xb, y->bo, n, dim); vk_barrier(m->vk); }
        if (y->post_att) sub_norm(m, m->xb, y->post_att, dim, n);
        if (cfg->residual_scale > 0.0f) scale_rows(m, m->xb, n * dim, 0, cfg->residual_scale);
        add_rows(m, m->x, m->xb, n * dim);
    } else {
        mmw(m, y, 3, y->wo, y->to, m->att, m->x, qd, dim, n, 1);    /* x += wo . att */
        if (m->lora_on) lora_group(m, l, T_O, 1, m->att, &m->x, n);
        vk_barrier(m->vk);
        if (y->bo) { add_bias(m, m->x, y->bo, n, dim); vk_barrier(m->vk); }
    }
}

/* ── Qwen4's hyper-connections and n-gram embedding (the CUDA module's record_q4_*) ──── */

static void hc_elem(VkModel *m, int mode, const VkBuf *a, const VkBuf *b, const VkBuf *c,
                    uint32_t n) {
    PHcElem p = { vk_buf_addr(a), b ? vk_buf_addr(b) : 0, c ? vk_buf_addr(c) : 0, 0, n,
                  (uint32_t)m->dim, (uint32_t)m->q4_hc, (uint32_t)m->lr,
                  (uint32_t)m->q4_hc, (uint32_t)mode };
    vk_dispatch(m->vk, m->p_hc_elem, &p, (n + LOCAL - 1) / LOCAL, 1, 1);
    vk_barrier(m->vk);
}

/* out's streams = rmsnorm(x's streams) by gamma's, n rows of hc * dim (out may be x). */
static void hc_norm(VkModel *m, const VkBuf *x, const VkBuf *g, const VkBuf *out, int n) {
    PHcNorm p = { vk_buf_addr(x), vk_buf_addr(g), vk_buf_addr(out), (uint32_t)m->dim,
                  (uint32_t)m->q4_hc, (uint32_t)(n * m->q4_hc), m->cfg->rms_norm_eps };
    vk_dispatch(m->vk, m->p_hc_norm, &p, (uint32_t)(n * m->q4_hc), 1, 1);
    vk_barrier(m->vk);
}

/* Mixer j (2l: layer l's attention, 2l + 1: its FFN, 2 n_layers: the head's) over n rows of
 * src [n][hc * dim] (res, or the head's gathered rows in gate): the block's input into xb,
 * and with an injection the logits into inj (qwen4.c hc_mix); without one (the head's)
 * down has no injection rows. The matmuls run the kernel of krows rows (the head's: every
 * wanted row of the step, as the classifier). */
static void record_q4_mix(VkModel *m, int j, const VkBuf *src, int n, int krows, int inject) {
    const int nd = m->lr + (inject ? m->q4_hc : 0);
    hc_norm(m, src, m->mix_norm[j], m->xn, n);
    quant_x(m, m->xn, m->wide, n, reads_xq(m, m->tmix_down[j], krows));
    mm(m, m->mix_down[j], m->tmix_down[j], m->xn, m->lo, m->wide, nd, n, krows, 0);
    vk_barrier(m->vk);
    PHcElem pa = { vk_buf_addr(m->lo), vk_buf_addr(m->lrb), vk_buf_addr(m->inj), 0,
                   (uint32_t)(n * nd), (uint32_t)m->dim, (uint32_t)m->q4_hc, (uint32_t)m->lr,
                   (uint32_t)(inject ? m->q4_hc : 0), HC_ACT };
    vk_dispatch(m->vk, m->p_hc_elem, &pa, (uint32_t)(n * nd + LOCAL - 1) / LOCAL, 1, 1);
    vk_barrier(m->vk);
    quant_x(m, m->lrb, m->lr, n, reads_xq(m, m->tmix_up[j], krows));
    mm(m, m->mix_up[j], m->tmix_up[j], m->lrb, m->gate, m->lr, m->wide, n, krows, 0);
    vk_barrier(m->vk);
    hc_elem(m, HC_MIX, m->xn, m->gate, m->xb, (uint32_t)(n * m->dim));
    m->xq_of = NULL;
}

/* The n-gram embedding at its layer (qwen4.c ple_apply): the step's decoded table rows
 * (pemb) through key and value, the gate against the streams, and the dilated conv, all
 * added to res. */
static void record_q4_ple(VkModel *m, int n, uint64_t pos_addr, uint64_t slot_addr) {
    const int W = m->wide;
    quant_x(m, m->pemb, m->ple_w, n, reads_xq(m, m->tple_key, n) || reads_xq(m, m->tple_val, n));
    mm(m, m->ple_key, m->tple_key, m->pemb, m->pkey, m->ple_w, W, n, n, 0);
    mm(m, m->ple_val, m->tple_val, m->pemb, m->pval, m->ple_w, m->dim, n, n, 0);
    vk_barrier(m->vk);
    PPleGate pg = { vk_buf_addr(m->pkey), vk_buf_addr(m->res), vk_buf_addr(m->pval),
                    vk_buf_addr(m->ple_nk), vk_buf_addr(m->ple_nq), vk_buf_addr(m->pgv),
                    (uint32_t)m->dim, (uint32_t)m->q4_hc, (uint32_t)(n * m->q4_hc),
                    m->cfg->rms_norm_eps };
    vk_dispatch(m->vk, m->p_ple_gate, &pg, (uint32_t)(n * m->q4_hc), 1, 1);
    vk_barrier(m->vk);
    hc_norm(m, m->pgv, m->ple_nc, m->pcn, n);
    PPleConv pc = { vk_buf_addr(m->res), vk_buf_addr(m->pgv), vk_buf_addr(m->pcn),
                    vk_buf_addr(m->ple_hist), vk_buf_addr(m->ple_conv), pos_addr, slot_addr,
                    (uint32_t)n, (uint32_t)W, (uint32_t)m->q4->conv_k,
                    (uint32_t)m->q4->ngram };
    vk_dispatch(m->vk, m->p_ple_conv, &pc, (uint32_t)(W + LOCAL - 1) / LOCAL, 1, 1);
    vk_barrier(m->vk);
    q4_rb_record(m);
}

/* Qwen4's layer l up to its FFN's input (qwen4.c qwen4_forward_rows step 3): the n-gram
 * embedding where it is, the attention block from its mixer's output with x zeroed first
 * (so the block's x += leaves its output there) combined into the streams, then the FFN's
 * mixer into xb and x zeroed. The FFN (the device's, or the host's under the MoE split)
 * then leaves its output in x, and record_q4_post folds it in. */
static void record_q4_pre(VkModel *m, Layer *y, int l, int n, int split, int chunk,
                          uint64_t pos_addr, uint64_t slot_addr) {
    const uint32_t xn = (uint32_t)(n * m->dim);
    if (l == m->ple) record_q4_ple(m, n, pos_addr, slot_addr);
    record_q4_mix(m, 2 * l, m->res, n, n, 1);
    hc_elem(m, HC_ZERO, m->x, NULL, NULL, xn);
    if (y->lin) record_linear(m, y, n, pos_addr, slot_addr);
    else record_attn(m, y, l, n, split, chunk, pos_addr, slot_addr);
    hc_elem(m, HC_COMBINE, m->res, m->x, m->inj, (uint32_t)(n * m->wide));
    record_q4_mix(m, 2 * l + 1, m->res, n, n, 1);
    hc_elem(m, HC_ZERO, m->x, NULL, NULL, xn);
}

/* The FFN's output in x into the streams by the FFN mixer's injection (inj, which nothing
 * between the two writes). */
static void record_q4_post(VkModel *m, int n) {
    hc_elem(m, HC_COMBINE, m->res, m->x, m->inj, (uint32_t)(n * m->wide));
}

/* Gemma 4's per-layer embedding rows of the step (gemma4_ple_rows) into g4_ple: the
 * model-wide projection of the scaled embeddings x, each layer's slice RMS-normed (the norm's
 * weight carries the 1 / sqrt(2); its eps is rms_norm_eps x dim, the CPU's form of
 * llama.cpp's norm of proj / sqrt(dim)), plus the row's token embedding the host staged in
 * g4_tok, already scaled. Then a barrier. */
static void record_g4_ple(VkModel *m, int n) {
    const Config *cfg = m->cfg;
    const int pd = cfg->ple_dim, nl = cfg->n_layers;
    quant_x(m, m->x, m->dim, n, reads_xq(m, m->tg4_mp, n));
    mm(m, m->g4_mp, m->tg4_mp, m->x, m->g4_ple, m->dim, m->g4_pw, n, n, 0);
    vk_barrier(m->vk);
    PRms pr = { vk_buf_addr(m->g4_ple), vk_buf_addr(m->g4_pn), vk_buf_addr(m->g4_ple),
                (uint32_t)pd, (uint32_t)(n * nl), cfg->rms_norm_eps * (float)m->dim };
    vk_dispatch(m->vk, m->p_rms, &pr, (uint32_t)(n * nl), 1, 1);
    vk_barrier(m->vk);
    add_rows(m, m->g4_ple, m->g4_tok, n * m->g4_pw);
}

/* Gemma 4's per-layer embedding tail of layer y, part layer l, for n rows of x
 * (gemma4_layer_tail before its output scale): gate = GELU(inp_gate . x) * ple[l], then
 * x += post_norm(proj . gate). Ends with a barrier. */
static void record_g4_tail(VkModel *m, const Layer *y, int l, int n) {
    const int dim = m->dim, pd = m->cfg->ple_dim;
    quant_x(m, m->x, dim, n, reads_xq(m, y->tpg, n));
    mm(m, y->pg, y->tpg, m->x, m->g4_gate, dim, pd, n, n, 0);
    vk_barrier(m->vk);
    PSilu ps = { vk_buf_addr(m->g4_gate), vk_buf_addr(m->g4_ple) + (uint64_t)l * pd * 4,
                 (uint32_t)(n * pd), 2u, (uint32_t)pd, (uint32_t)m->g4_pw };
    vk_dispatch(m->vk, m->p_silu, &ps, (uint32_t)((n * pd + LOCAL - 1) / LOCAL), 1, 1);
    vk_barrier(m->vk);
    quant_x(m, m->g4_gate, pd, n, reads_xq(m, y->tpp, n));
    mm(m, y->pp, y->tpp, m->g4_gate, m->xb, pd, dim, n, n, 0);
    vk_barrier(m->vk);
    sub_norm(m, m->xb, y->ppn, dim, n);
    add_rows(m, m->x, m->xb, n * dim);
}

/* Records one step, or with the MoE split one segment of it: the part's
 * layers from part layer `from` for n rows (x from meta's rows: the step's
 * input, or the host's FFN output), then (last part) the final norm and
 * the classifier for the rows that want logits (gathered to the front of
 * xb), copied to logits_host, or (any other part) x copied to
 * hidden_host. A layer whose FFN is the host's (m->host) ends the segment
 * after its attention: x goes to hidden_host and *stop gets the layer
 * (else -1). Returns the number of logits or hidden rows. Everything it
 * records besides buffer contents is a function of (n, want, split, chunk,
 * attn_kind, from): step_key names that set for the command-buffer cache
 * when from is 0 and the part has no host layers. */
/* The rows' hidden state at tap point l (a part layer index; n_layers: after
 * the last layer) into tap_host's regions of each tap of it: x as the layer
 * reads it, or Qwen4's streams' mean (into xb), or after the last layer
 * DV_TAP_HC_OUT's streams and DV_TAP_NORM_OUT's x through the final norm
 * (into xb). As the CUDA module's record_tap. */
static void record_tap(VkModel *m, int l, int n) {
    size_t at = 0;
    const size_t R = (size_t)m->max_rows;
    for (int j = 0; j < m->n_tap; j++) {
        const int t = m->tap[j];
        const size_t w = t == DV_TAP_HC_OUT ? (size_t)m->wide : (size_t)m->dim;
        if (t >= 0 ? t - m->l0 == l : l == m->n_layers) {
            const VkBuf *src = m->x;
            if (t >= 0 && m->q4) {
                hc_elem(m, HC_MEAN, m->res, NULL, m->xb, (uint32_t)(n * m->dim));
                src = m->xb;
            } else if (t == DV_TAP_HC_OUT) {
                src = m->res;
            } else if (t == DV_TAP_NORM_OUT) {
                PRms pz = { vk_buf_addr(m->x), vk_buf_addr(m->rms_final), vk_buf_addr(m->xb),
                            (uint32_t)m->dim, (uint32_t)n, m->cfg->rms_norm_eps };
                vk_dispatch(m->vk, m->p_rms, &pz, (uint32_t)n, 1, 1);
                vk_barrier(m->vk);
                src = m->xb;
            }
            vk_copy(m->vk, src, 0, m->tap_host, at * 4, (size_t)n * w * 4);
        }
        at += R * w;
    }
}

static int record_step(VkModel *m, int n, const unsigned char *want, int split, int chunk,
                       uint64_t pos_addr, uint64_t slot_addr, int from, int *stop) {
    const Config *cfg = m->cfg;
    int dim = m->dim;
    *stop = -1;
    m->trh_used = 0;
    if (m->st_lead >= 0) {
        /* A streamed step's later segment: x stays on the device, and the
         * segment opens with host layer `from`'s FFN, whose attention the
         * segment before ran. */
        record_stream_ffn(m, &m->L[from], from, n);
        from++;
    } else {
        /* No barrier orders this write of x after the previous step's
         * reads of it (its copies to hidden_host or into xb): the host's
         * wait does. The next begin needs the previous end (vk_model.h),
         * and the caller ends a step only after its fence signalled
         * (batch_core's stage_collect() after the exported fence fd,
         * vk_model_forward()'s poll, or vk_submit_wait()), so that step
         * has finished. Synchronization validation cannot see a wait on an
         * exported SYNC_FD fence and reports a write-after-read hazard
         * here; with DAVROS_VK_NO_FENCE_FD=1 the same submits are clean. */
        vk_copy(m->vk, m->meta, (size_t)m->seg_row0 * dim * 4, m->x, 0, (size_t)n * dim * 4);
        vk_barrier(m->vk);
        /* After a host layer with cached experts: their half of its FFN. */
        if (m->c_open >= 0) record_cached_half(m, m->c_open, m->seg_row0, n);
        /* Qwen4: every stream starts as the row's embedding; a later segment's rows are the
         * host's FFN output, which the streams take. */
        if (m->q4 && from == 0) hc_elem(m, HC_FILL, m->res, m->x, NULL, (uint32_t)(n * m->wide));
        else if (m->q4) record_q4_post(m, n);
        if (m->g4_pw > 0 && from == 0) record_g4_ple(m, n);
    }
    static const int GU[2] = { 4, 6 }, DOWN[1] = { 5 };
    for (int l = from; l < m->n_layers; l++) {
        Layer *y = &m->L[l];
        if (submit_cut(m, attn_fmas(m, n))) return 0;
        /* The copies read x as the layer's mixer or norm does: a barrier
         * after the previous layer's writes is already there. */
        if (m->n_tap) record_tap(m, l, n);
        if (m->q4) record_q4_pre(m, y, l, n, split, chunk, pos_addr, slot_addr);
        else if (y->lin) record_linear(m, y, n, pos_addr, slot_addr);
        else if (y->sc) record_sconv(m, y, n, pos_addr, slot_addr);
        else if (m->mla) record_mla(m, y, n, pos_addr, slot_addr);
        else record_attn(m, y, l, n, split, chunk, pos_addr, slot_addr);
        if (host_layer(m->host ? m->host->layers : NULL, m->l0 + l)) {
            /* Qwen4's host FFN reads its mixer's output (xb), the others x. */
            if (!m->st_on)
                vk_copy(m->vk, m->q4 ? m->xb : m->x, 0, m->hidden_host,
                        (size_t)m->seg_row0 * dim * 4, (size_t)n * dim * 4);
            /* The cached experts' input stays on the device (in xa's rows
             * of this group: the next segment's x is the host's). */
            if (!m->st_on && y->c_n)
                vk_copy(m->vk, m->q4 ? m->xb : m->x, 0, m->xa, (size_t)m->seg_row0 * dim * 4,
                        (size_t)n * dim * 4);
            *stop = l;
            return n;
        }
        if (submit_cut(m, ffn_fmas(m, y, n))) return 0;
        if (y->rsc) {
            record_g4_moe(m, y, n);
            continue;
        }
        block_in(m, y->rms_ffn, n,
                 !y->moe ? reads_xq(m, y->t1, n) || reads_xq(m, y->t3, n)
                         : y->sh1 && (reads_xq(m, y->tsh1, n) || reads_xq(m, y->tsh3, n)));
        if (y->moe) {
            record_moe(m, y, n);
            if (m->q4) record_q4_post(m, n);
            if (m->steer_on) record_steer(m, l, n);
            continue;
        }
        const int hid = y->hid;   /* Gemma 4's FFN widths differ by layer */
        tr_rotate(m, y, GU, 2, m->xb, dim, n);
        mmw(m, y, 4, y->w1, y->t1, m->xb, m->hb, dim, hid, n, 0);
        mmw(m, y, 6, y->w3, y->t3, m->xb, m->hb2, dim, hid, n, 0);
        /* LoRA's gate and up deltas, before the activation (ffn.c's order). */
        if (m->lora_on) {
            static const int T_GU[2] = { LORA_TARGET_GATE, LORA_TARGET_UP };
            VkBuf *ys[2] = { m->hb, m->hb2 };
            lora_group(m, l, T_GU, 2, m->xb, ys, n);
        }
        vk_barrier(m->vk);
        PSilu ps = { vk_buf_addr(m->hb), vk_buf_addr(m->hb2), (uint32_t)(n * hid),
                     (uint32_t)cfg->act_type, 0, 0 };
        vk_dispatch(m->vk, m->p_silu, &ps, (uint32_t)((n * hid + LOCAL - 1) / LOCAL), 1, 1);
        vk_barrier(m->vk);
        if (y->sub_ffn) sub_norm(m, m->hb, y->sub_ffn, hid, n);
        quant_x(m, m->hb, hid, n, reads_xq(m, y->t2, n));
        tr_rotate(m, y, DOWN, 1, m->hb, hid, n);
        static const int T_DOWN[1] = { LORA_TARGET_DOWN };
        if (y->post_ffn || cfg->residual_scale > 0.0f) {
            /* Gemma: x += rmsnorm(w2 . h); Granite: x += residual_scale * (w2 . h); ffn.c's
             * order. */
            mmw(m, y, 5, y->w2, y->t2, m->hb, m->xb, hid, dim, n, 0);
            if (m->lora_on) lora_group(m, l, T_DOWN, 1, m->hb, &m->xb, n);
            vk_barrier(m->vk);
            if (y->post_ffn) sub_norm(m, m->xb, y->post_ffn, dim, n);
            if (cfg->residual_scale > 0.0f)
                scale_rows(m, m->xb, n * dim, 0, cfg->residual_scale);
            add_rows(m, m->x, m->xb, n * dim);
        } else {
            mmw(m, y, 5, y->w2, y->t2, m->hb, m->x, hid, dim, n, 1);     /* x += w2 . h */
            if (m->lora_on) lora_group(m, l, T_DOWN, 1, m->hb, &m->x, n);
            vk_barrier(m->vk);
        }
        /* Gemma 4: the per-layer embedding's tail, then x *= layer_output_scale after the
         * FFN's residual (gemma4_layer_tail). */
        if (y->pg) record_g4_tail(m, y, l, n);
        if (y->out_scale != 0.0f) scale_rows(m, m->x, n * dim, 0, y->out_scale);
        if (m->steer_on) record_steer(m, l, n);
    }
    if (m->n_tap) {
        record_tap(m, m->n_layers, n);
        vk_barrier(m->vk);
    }
    /* A part that does not end the model: its rows' hidden states out. */
    if (!m->last) {
        vk_copy(m->vk, m->x, 0, m->hidden_host, (size_t)m->seg_row0 * dim * 4, (size_t)n * dim * 4);
        return n;
    }
    /* Final norm and classifier for the rows that want logits, LOGIT_ROWS
     * at a time: gather a pass's rows to the front of xb (row copies), one
     * matmul into logits, and its copy out to its place in logits_host. The
     * barrier after each pass orders the next one's writes of xb and
     * logits after this one's reads. Every pass runs the kernel of all
     * `wanted` rows, as one pass of them would. */
    int wanted = 0;
    for (int i = 0; i < n; i++) wanted += !want || want[i];
    int nw = 0, r = 0;
    while (r < n) {
        int pn = 0;
        for (; r < n && pn < LOGIT_ROWS; r++) {
            if (want && !want[r]) continue;
            /* Qwen4: the row's streams, whose mixer is the head's norm. */
            if (m->q4)
                vk_copy(m->vk, m->res, (size_t)r * m->wide * 4, m->gate,
                        (size_t)pn * m->wide * 4, (size_t)m->wide * 4);
            else
                vk_copy(m->vk, m->x, (size_t)r * dim * 4, m->xb, (size_t)pn * dim * 4,
                        (size_t)dim * 4);
            pn++;
        }
        if (pn == 0) break;
        if (submit_cut(m, (double)pn * m->dim * m->vocab)) return 0;
        vk_barrier(m->vk);
        if (m->q4) {
            record_q4_mix(m, 2 * m->n_layers, m->gate, pn, wanted, 0);
        } else {
            PRms pz = { vk_buf_addr(m->xb), vk_buf_addr(m->rms_final), vk_buf_addr(m->xb),
                        (uint32_t)dim, (uint32_t)pn, cfg->rms_norm_eps };
            vk_dispatch(m->vk, m->p_rms, &pz, (uint32_t)pn, 1, 1);
            vk_barrier(m->vk);
        }
        /* xb was rewritten since its quantization; a Q8_0 classifier reads
         * 8-bit activations like the projections (and the CPU's head). */
        quant_x(m, m->xb, dim, pn, reads_xq(m, m->tcls, wanted));
        mm(m, m->wcls, m->tcls, m->xb, m->logits, dim, m->vocab, pn, wanted, 0);
        vk_barrier(m->vk);
        /* Granite's logit scale, then Gemma's final soft-cap (forward.c's logits_finish). */
        if (cfg->logit_scale > 0.0f) scale_rows(m, m->logits, pn * m->vocab, 0, cfg->logit_scale);
        if (cfg->final_softcap > 0.0f)
            scale_rows(m, m->logits, pn * m->vocab, 1, cfg->final_softcap);
        vk_copy(m->vk, m->logits, 0, m->logits_host, (size_t)nw * m->vocab * 4,
                (size_t)pn * m->vocab * 4);
        vk_barrier(m->vk);
        nw += pn;
    }
    return nw;
}

/* The command-buffer cache key of a step (vk_begin_cached): the model,
 * rows, attention kind and split, and whether it runs adapters and
 * steering (their tables are data the recording reads). 0 (record, do not keep) unless every row
 * wants logits, since the logits gather depends on the want pattern, and
 * with a split-K count set by DAVROS_VK_ATTN_SPLIT, whose chunk length
 * follows the context (push constant) and so changes every step; the
 * automatic split's chunk is 0 (each row's own, in the shader). */
static uint64_t step_key(const VkModel *m, int n, const unsigned char *want, int split, int chunk) {
    if (n <= 0 || n > 0xffff || (split > 1 && chunk != 0)) return 0;
    for (int r = 0; m->last && want && r < n; r++)
        if (!want[r]) return 0;
    return (1ull << 63) | ((uint64_t)(m->attn_kind == VK_ATTN_GQA) << 62) |
           ((uint64_t)(m->lora_on != 0) << 61) | ((uint64_t)(m->steer_on != 0) << 60) |
           ((uint64_t)(m->gen & 0xffffffu) << 24) | ((uint64_t)split << 16) | (uint64_t)n;
}

/* Splits a step's rows for attention (per-head kernel only): runs of at
 * least m->attn_rows_min rows of one slot at consecutive positions (a prompt
 * chunk) go to attn_rows in blocks of up to ROWS_QB rows, as (first row,
 * rows) pairs at map; every other row goes to attn, listed after the
 * blocks at map + 2 * max_rows. A run ends after a row that wants logits
 * (want NULL: every row does): a prompt chunk's last row still closes its
 * run, but a decode row starts one of its own, so it takes attn whether or
 * not draft rows (which want logits too) follow it. Sets m->n_blocks (0:
 * no runs, attn takes every row in order, as it did before blocks) and
 * m->n_rest. The step's recording depends on the split, so a step with
 * blocks is not kept in the command-buffer cache. */
/* Writes the step's block tables into meta at tbl_off (common.glsl kv_block): R ints, row r's
 * offset from r to its entries, then each sequence's entries for blocks 0 .. its last row's
 * pos / VK_KV_BS. Rows of one sequence share entries: a run of rows with the same slot (and
 * table) reuses the run's, as plan_attn_rows' blocks do. table NULL: the fixed table, slot s's
 * block i being s x max_blocks + i. Returns -1 for a position or block id out of range. swa:
 * the sliding tables, into their region tbl_swa bytes on. */
static int stage_tables(VkModel *m, int n, const int *pos, const int *slot,
                        const int *const *table, int swa) {
    int *t = (int *)(void *)((char *)vk_buf_map(m->meta) + m->tbl_off + (swa ? m->tbl_swa : 0));
    const int R = m->max_rows, cap = (m->n_slots < R ? m->n_slots : R) * m->max_blocks;
    const int nkb = swa ? m->n_kv_blocks_swa : m->n_kv_blocks;
    int used = 0;   /* entries handed out, from int R of the region */
    for (int r = 0; r < n; r++) {
        const int nb = pos[r] / VK_KV_BS + 1;
        if (pos[r] < 0 || nb > m->max_blocks) return -1;
        /* A row after one of its sequence's rows shares (and may extend) their entries; the
         * rows before it in its run wrote blocks up to theirs already. */
        int share = -1;
        for (int q = r - 1; q >= 0 && share < 0; q--)
            if (slot[q] == slot[r] && (!table || table[q] == table[r])) share = q;
        int first, i0 = 0;
        if (share >= 0) {
            first = t[share] + share;
            if (share == r - 1) i0 = pos[r - 1] / VK_KV_BS + 1;
        } else {
            if (used + m->max_blocks > cap) return -1;
            first = R + used;
            used += m->max_blocks;
        }
        /* A sliding table's entries below the row's window less DV_SWA_MARGIN are not read
         * (the host gave them back: -1) and go up as they are. */
        const int lo = swa ? pos[r] + 1 - m->cfg->swa_window - DV_SWA_MARGIN : 0;
        const int live = lo > 0 ? lo / VK_KV_BS : 0;
        for (int i = i0; i < nb; i++) {
            const int b = table ? table[r][i] : slot[r] * m->max_blocks + i;
            if (i >= live && (b < 0 || b >= nkb)) return -1;
            t[first + i] = b;
        }
        t[r] = first - r;
    }
    return 0;
}

static void plan_attn_rows(VkModel *m, const int *pos, const int *slot, const unsigned char *want, int n,
                           int *map) {
    int *rest = map + 2 * m->max_rows;
    m->n_blocks = 0;
    m->n_rest = 0;
    m->rows_split = 0;
    int rows_wgs = 0, too_long = 0;
    if (!m->p_attn_rows || m->attn_kind != VK_ATTN_HEAD || m->attn_rows_min <= 0 || !want) return;
    for (int r = 0; r < n;) {
        int e = r + 1;
        while (e < n && slot[e] == slot[r] && pos[e] == pos[e - 1] + 1 && !want[e - 1]) e++;
        if (e - r >= m->attn_rows_min) {
            int ctx = pos[e - 1] + 1;
            int sp = (ctx + ROWS_CHUNK - 1) / ROWS_CHUNK;
            /* shortcut: contexts past ROWS_MAX_SPLIT chunks run unsplit, and so does every
             * block of their step (a split would cut them short); size the partials from
             * max_seq if long prompts at 8k+ need it. */
            too_long |= ctx >= ROWS_SPLIT_CTX && sp > ROWS_MAX_SPLIT;
            if (m->rows_part && ctx >= ROWS_SPLIT_CTX && sp <= ROWS_MAX_SPLIT && sp > m->rows_split)
                m->rows_split = sp;
            rows_wgs += ((e - r + ROWS_QB - 1) / ROWS_QB) * m->nq;
            for (int b = r; b < e; b += ROWS_QB) {
                map[2 * m->n_blocks] = b;
                map[2 * m->n_blocks + 1] = e - b < ROWS_QB ? e - b : ROWS_QB;
                m->n_blocks++;
            }
        } else {
            for (int i = r; i < e; i++) rest[m->n_rest++] = i;
        }
        r = e;
    }
    /* The split pays where the blocks' workgroups leave the GPU idle (a short chunk after a long
     * history); a whole 2048-row prompt has thousands and runs 3% slower split (T4). */
    if (rows_wgs >= ROWS_SPLIT_WGS || too_long) m->rows_split = 0;
}

int vk_model_forward_begin(VkModel *m, const int *tokens, const int *pos, const int *slot,
                           const unsigned char *want, int n, int *fence_fd) {
    return vk_model_forward_begin_x(m, tokens, NULL, pos, slot, want, n, fence_fd);
}

/* The host's wait for a step in flight (a DvWaitFn). */
static int fence_wait(void *arg, int64_t timeout_ns) {
    return vk_fence_wait((VkCtx *)arg, timeout_ns);
}

/* Submits a step's last (or only) command buffer as vk_submit_async does,
 * and without a sync_file offers the host the fence wait off this thread
 * (DvHost.wait_offload); if it does not take it, collect waits. */
static int submit_last(VkModel *m, int nw, int *fence_fd) {
    if (m->cut_failed) return -1;
    if (vk_submit_async(m->vk, fence_fd) != 0) return -1;
    m->pending_nw = nw;
    m->pending_fd = *fence_fd >= 0 || vk_has_wait_offload(m->vk);
    if (*fence_fd < 0 && vk_has_wait_offload(m->vk) && g_host && g_host->wait_offload)
        (void)g_host->wait_offload(fence_wait, m->vk);
    return 0;
}

/* How long the MoE split's device thread polls a segment's fence before
 * it blocks (vk_submit_wait_spin): a decode segment (one layer's attention)
 * takes about 0.3 ms on an RTX 3070 Ti, a 256-row prompt segment a few. */
#define SPLIT_SPIN_NS 20000000LL
/* The same for a streamed step's segments, which copy a layer's experts
 * (393 MB for Qwen3-30B-A3B, tens of ms over PCIe): past SPLIT_SPIN_NS the
 * blocking wait added about 10 ms to each on the RTX 3070 Ti (NVIDIA 595's
 * late wake-ups; the spin is sized for them). The thread has nothing else
 * to do meanwhile (the pool's fill ran before the wait), but it is a busy
 * core beside the pool's threads for the 30 to 90 ms a streamed layer
 * takes. */
#define STREAM_SPIN_NS 1000000000LL

/* A step of a MoE split part (m->host): one segment per host layer, each
 * submitted and waited for on this thread (polling its fence), then the
 * host's FFN of that layer on the rows read back (DvHostFfn.run, in
 * place) and written to meta for the next segment; the last segment (the
 * layers after the last host layer, and the head) is submitted as any step
 * and its fence returned. Segments are recorded every time (they are
 * short). In one group the GPU idles while the host runs the experts and
 * the host while the GPU runs attention; steps of 2 to ov_rows rows run in
 * two groups that overlap them (forward_groups). */
/* The MoE split's streamed steps (docs/design/moe-split.md, 2026-11-30).
 *
 * A prompt chunk of R rows picks most of a layer's experts (Qwen3-30B-A3B:
 * 128 picks of 128 experts at 16 rows), so the host reads nearly all of
 * each layer's expert bytes and runs them on its own cores, where a GPU
 * would run them in a fraction of the time if it had them. A streamed step
 * gives it them: for each host layer the host's threads put the layer's
 * router and every expert in their device form into a host staging buffer
 * (while the GPU runs the segment before), a copy moves it to st_dev, and
 * the GPU runs the layer's FFN there as it would a layer whose experts it
 * holds (record_moe_set); x never leaves the device. Two staging buffers
 * let the fill of layer l + 1 overlap the GPU's work on layer l. The bytes
 * cross PCIe every step, so it pays only from some row count on: the
 * device's fixed count for the model (dv_stream_rows_fixed), the host's, or
 * one measured at create (stream_setup). */

/* Where layer l's set sits in a staging buffer (bytes from its start). */
typedef struct StLay { size_t router, e1, e3, e2, s13, s2, bytes; int te13, te2; } StLay;

/* The router (F32) and the experts of layer l, aligned to 256 bytes. */
static StLay stream_layout(const VkModel *m, int l) {
    const TransformerWeights *w = m->w;
    StLay y;
    memset(&y, 0, sizeof(y));
    y.te13 = expert_type(w->expert_w13_quant_per_layer[l]);
    y.te2 = expert_type(w->expert_w2_quant_per_layer[l]);
    /* shortcut: a layer with a shared expert does not stream (its set holds no shared
     * expert, which runs with the layer's experts); stream it when a split model needs it.
     * Nor does Gemma 4's (its set holds no dense branch). */
    if (y.te13 < 0 || y.te2 < 0 || (w->moe_shared_w1 && w->moe_shared_w1[l]) || g4_moe(w))
        return y;
    y.s13 = device_weight_bytes(y.te13, m->dim, m->ehid);
    y.s2 = device_weight_bytes(y.te2, m->ehid, m->dim);
    size_t al = 256, ne = (size_t)m->ne, off = 0;
    y.router = off; off += (ne * (size_t)m->dim * 4 + al - 1) / al * al;
    y.e1 = off; off += (ne * y.s13 + al - 1) / al * al;
    y.e3 = off; off += (ne * y.s13 + al - 1) / al * al;
    y.e2 = off; off += ne * y.s2;
    y.bytes = off;
    return y;
}

/* Whether the part may stream: the host asked and can fill buffers, and
 * the GPU's MoE kernels run every layer's experts (gpu_moe_why NULL, as
 * moe_supported with no host layers says). */
static int stream_wanted(const VkModel *m, const char *gpu_moe_why) {
    const DvHostFfn *h = m->host;
    /* shortcut: Qwen4's layers do not stream (as on CUDA; every layer has a shared expert). */
    if (gpu_moe_why || !h || !h->stream_rows || *h->stream_rows == 0 || !h->par || m->ne <= 0 ||
        m->q4)
        return 0;
    for (int i = 0; i < m->n_layers; i++)
        if (host_layer(h->layers, m->l0 + i) && stream_layout(m, m->l0 + i).bytes == 0) return 0;
    return 1;
}

/* The fill of one staging buffer: item i < ne is expert i (gate, up and
 * down), item ne the router. */
typedef struct { const VkModel *m; int l; const StLay *y; unsigned char *dst; } StFill;

static void stream_fill_task(void *arg, int i0, int i1) {
    const StFill *f = (const StFill *)arg;
    const VkModel *m = f->m;
    const TransformerWeights *w = m->w;
    for (int e = i0; e < i1; e++) {
        if (e == m->ne) {
            memcpy(f->dst + f->y->router, w->moe_gate_w[f->l], (size_t)m->ne * (size_t)m->dim * 4);
            continue;
        }
        expert_to_device(f->dst + f->y->e1 + (size_t)e * f->y->s13,
                         (const unsigned char *)w->moe_w1[f->l][e], f->y->te13, m->dim, m->ehid);
        expert_to_device(f->dst + f->y->e3 + (size_t)e * f->y->s13,
                         (const unsigned char *)w->moe_w3[f->l][e], f->y->te13, m->dim, m->ehid);
        expert_to_device(f->dst + f->y->e2 + (size_t)e * f->y->s2,
                         (const unsigned char *)w->moe_w2[f->l][e], f->y->te2, m->ehid, m->dim);
    }
}

/* Part layer i's set into st_host[b], on the host's threads. */
static void stream_fill(VkModel *m, int i, int b) {
    StFill f = { m, m->l0 + i, &m->st_lay[i], (unsigned char *)vk_buf_map(m->st_host[b]) };
    m->host->par(m->host->ud, stream_fill_task, &f, m->ne + 1);
}

/* Records part layer i's FFN from the set in st_dev[st_lead] (copied in
 * from st_host[st_copy] first, unless st_copy is -1): the norm and the
 * GPU's MoE layer on it. */
static void record_stream_ffn(VkModel *m, const Layer *y, int i, int n) {
    const StLay *sl = &m->st_lay[i];
    uint64_t base = vk_buf_addr(m->st_dev[m->st_lead]);
    if (m->st_copy >= 0)
        vk_copy(m->vk, m->st_host[m->st_copy], 0, m->st_dev[m->st_lead], 0, sl->bytes);
    PRms pf = { vk_buf_addr(m->x), vk_buf_addr(y->rms_ffn), vk_buf_addr(m->xb), (uint32_t)m->dim,
                (uint32_t)n, m->cfg->rms_norm_eps };
    vk_dispatch(m->vk, m->p_rms, &pf, (uint32_t)n, 1, 1);
    vk_barrier(m->vk);
    ExpSet es = { base + sl->router, base + sl->e1, base + sl->e3, base + sl->e2,
                  sl->te13, sl->te2, sl->s13, sl->s2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    record_moe_set(m, &es, n);
}

/* The first host layer at or after part layer i, or -1. */
static int next_host_layer(const VkModel *m, int i) {
    for (; i < m->n_layers; i++)
        if (host_layer(m->host->layers, m->l0 + i)) return i;
    return -1;
}

/* A streamed step: the segments as forward_split cuts them, segment k
 * from the FFN of host layer h(k-1) to the attention of h(k), x staying
 * on the device.
 * Serial (one device buffer, or no transfer queue): while segment k runs
 * the host fills h(k)'s set into st_host[k & 1], and segment k + 1 copies
 * it to st_dev[0] before its FFN.
 * Overlapped (st_xfer): the host fills one layer ahead, and h(k)'s set
 * crosses PCIe on the transfer queue into st_dev[k & 1] while segment k
 * computes; segment k + 1 waits on the device for that copy. A device
 * buffer is written only after the segment that read it finished, and a
 * staging buffer refilled only after its copy finished.
 * The thread waits for each segment before the next; the last segment is
 * submitted as any step. */
static int forward_streamed(VkModel *m, int n, const unsigned char *want, int split, int chunk,
                            uint64_t pos_addr, uint64_t slot_addr, int *fence_fd) {
    int from = 0, stop = -1, nw = n, k = 0, ovl = m->st_xfer;
    if (ovl) {
        int h0 = next_host_layer(m, 0);
        if (h0 >= 0) {
            if (vk_xfer_wait(m->vk, 0) != 0) return -1;
            stream_fill(m, h0, 0);
        }
    }
    m->st_on = 1;
    for (;;) {
        if (vk_begin(m->vk) != 0) break;
        nw = record_step(m, n, want, split, chunk, pos_addr, slot_addr, from, &stop);
        if (ovl && k > 0) vk_xfer_after(m->vk, (k - 1) & 1);
        if (stop < 0) break;
        if (vk_submit_nowait(m->vk) != 0) break;
        int b = k & 1;
        if (ovl) {
            /* stop's set is in st_host[b]; fill the next one meanwhile. A
             * failure leaves the segment in flight: wait for it, so the next
             * step's begin and submit do not reset a pending command buffer
             * and fence. */
            int nx = -1;
            if (vk_xfer_copy(m->vk, b, m->st_host[b], m->st_dev[b], m->st_lay[stop].bytes) != 0 ||
                ((nx = next_host_layer(m, stop + 1)) >= 0 && vk_xfer_wait(m->vk, 1 - b) != 0)) {
                (void)vk_wait_spin(m->vk, 0);
                break;
            }
            if (nx >= 0) stream_fill(m, nx, 1 - b);
        } else {
            stream_fill(m, stop, b);
        }
        if (vk_wait_spin(m->vk, STREAM_SPIN_NS) != 0) break;
        m->st_lead = ovl ? b : 0;
        m->st_copy = ovl ? -1 : b;
        from = stop;
        k++;
    }
    m->st_on = 0;
    int ok = stop < 0 && submit_last(m, nw, fence_fd) == 0;
    m->st_lead = m->st_copy = -1;
    return ok ? 0 : -1;
}

/* The crossover probe's rows: x [n][dim] of seeded values in [-1, 1),
 * so each row routes to its own experts as real hidden states do (rows of
 * one token would all pick the same eight). */
static void probe_rows_fill(float *x, int n, int dim) {
    uint32_t st = 0x9e3779b9u;
    for (size_t i = 0; i < (size_t)n * (size_t)dim; i++) {
        st = st * 1664525u + 1013904223u;
        x[i] = (float)(st >> 8) / (float)(1u << 23) - 1.0f;
    }
}

/* The copy of part layer i's set from st_host[0] into st_dev[0] alone, on
 * the queue the streamed steps copy on, the best of 3: the PCIe rate they
 * get. Seconds, 0 on failure. */
static double probe_copy(VkModel *m, int i) {
    double best = 0;
    for (int k = 0; k < 3; k++) {
        double t0 = vk_now_ns();
        if (m->st_xfer) {
            if (vk_xfer_copy(m->vk, 0, m->st_host[0], m->st_dev[0], m->st_lay[i].bytes) != 0 ||
                vk_xfer_wait(m->vk, 0) != 0)
                return 0;
        } else {
            if (vk_begin(m->vk) != 0) return 0;
            vk_copy(m->vk, m->st_host[0], 0, m->st_dev[0], 0, m->st_lay[i].bytes);
            if (vk_submit_wait_spin(m->vk, STREAM_SPIN_NS) != 0) return 0;
        }
        double t = (vk_now_ns() - t0) * 1e-9;
        if (best == 0 || t < best) best = t;
    }
    return best;
}

/* One host layer i's FFN for n rows of x, the best of `rounds` after a
 * warm-up: on the host (*tc, DvHostFfn.run), the fill of a staging buffer
 * on the host's threads (*tf), and the GPU's MoE layer on the set already
 * in st_dev[0] (*tg; probe_copy put it there). Seconds; 0 when a run
 * failed. */
static void probe_layer(VkModel *m, int i, const float *x, float *xc, int n, int rounds,
                        double *tc, double *tf, double *tg) {
    size_t bytes = (size_t)n * (size_t)m->dim * 4;
    *tc = *tf = *tg = 0;
    for (int k = 0; k <= rounds; k++) {
        memcpy(xc, x, bytes);
        double t0 = vk_now_ns();
        double c = m->host->run(m->host->ud, m->l0 + i, xc, n) == 0 ? (vk_now_ns() - t0) * 1e-9 : 0;
        t0 = vk_now_ns();
        stream_fill(m, i, 0);
        double f = (vk_now_ns() - t0) * 1e-9;
        memcpy(vk_buf_map(m->meta), x, bytes);
        double g = 0;
        if (vk_begin(m->vk) == 0) {
            t0 = vk_now_ns();
            vk_copy(m->vk, m->meta, 0, m->x, 0, bytes);
            vk_barrier(m->vk);
            m->st_lead = 0;
            m->st_copy = -1;
            record_stream_ffn(m, &m->L[i], i, n);
            m->st_lead = m->st_copy = -1;
            if (vk_submit_wait_spin(m->vk, STREAM_SPIN_NS) == 0) g = (vk_now_ns() - t0) * 1e-9;
        }
        if (k == 0) continue;   /* the warm-up: pipelines, clocks, page cache */
        if (c > 0 && (*tc == 0 || c < *tc)) *tc = c;
        if (f > 0 && (*tf == 0 || f < *tf)) *tf = f;
        if (g > 0 && (*tg == 0 || g < *tg)) *tg = g;
    }
}

/* Where streaming starts to pay (the host's *stream_rows was -1: tuning): the
 * first host layer's FFN at 8, 16, 32, ... rows up to max_rows, on the
 * host against streamed. In a streamed step the host fills one layer's
 * set while the GPU works, so once the steps are under way a streamed
 * layer costs max(fill, copy, GPU) when the copies run on the transfer
 * queue beside compute, max(fill, copy + GPU) when they run in turn.
 * Returns the smallest row count from which that is below the host's time
 * at every count measured, or 0 (never). About 1 s for Qwen3-30B-A3B on an
 * RTX 3070 Ti. The doubling stops at a count where the host took over
 * STREAM_PROBE_STOP_S and streaming already won: the host's time grows
 * with the rows faster than the streamed one, so a slow host path (no
 * fused expert kernels: 18 s at 512 rows on arnold) would spend minutes
 * confirming it (row 5-169). */
#define STREAM_PROBE_STOP_S 0.5
static int stream_probe(VkModel *m) {
    int i = 0, from = 0;
    while (i < m->n_layers && !host_layer(m->host->layers, m->l0 + i)) i++;
    float *x = (float *)malloc((size_t)m->max_rows * (size_t)m->dim * 4);
    float *xc = (float *)malloc((size_t)m->max_rows * (size_t)m->dim * 4);
    enum { PROBE_N = 16 };
    int rows[PROBE_N], np = 0;
    double tc[PROBE_N], tf[PROBE_N], tg[PROBE_N], tcp = 0;
    /* The set in st_dev[0] for the GPU runs; the copy is timed after them,
     * once the GPU and its PCIe link are out of their idle states (a copy
     * timed first ran at 4 GB/s against 13 on the RTX 3070 Ti). */
    if (i < m->n_layers && x && xc) {
        stream_fill(m, i, 0);
        const double warm_copy = probe_copy(m, i);   /* slower than tcp: the stop errs late */
        probe_rows_fill(x, m->max_rows, m->dim);
        for (int n = 8; np < PROBE_N; n *= 2) {
            rows[np] = n < m->max_rows ? n : m->max_rows;
            probe_layer(m, i, x, xc, rows[np], 2, &tc[np], &tf[np], &tg[np]);
            const double gpu = m->st_xfer ? (warm_copy > tg[np] ? warm_copy : tg[np])
                                          : warm_copy + tg[np];
            const double ts = tf[np] > gpu ? tf[np] : gpu;
            const int won = tc[np] > 0 && ts > 0 && ts < tc[np];
            if (rows[np++] == m->max_rows || (won && tc[np - 1] > STREAM_PROBE_STOP_S)) break;
        }
        tcp = probe_copy(m, i);
    }
    if (tcp > 0) {
        char line[768];
        int len = snprintf(line, sizeof(line), "[moe-split] a prompt step's expert layer, ms on "
                           "the CPU / streamed to the GPU:");
        for (int k = 0; k < np; k++) {
            double gpu = m->st_xfer ? (tcp > tg[k] ? tcp : tg[k]) : tcp + tg[k];
            double ts = tf[k] > gpu ? tf[k] : gpu;
            if (len > 0 && (size_t)len < sizeof(line))
                len += snprintf(line + len, sizeof(line) - (size_t)len,
                                " %d rows %.1f/%.1f (fill %.1f, GPU %.1f)", rows[k], tc[k] * 1e3,
                                ts * 1e3, tf[k] * 1e3, tg[k] * 1e3);
            if (tc[k] > 0 && ts > 0 && ts < tc[k]) { if (!from) from = rows[k]; }
            else from = 0;
        }
        printf("%s; the copy %.1f ms (%.1f GB/s%s); streaming from %d rows%s\n", line, tcp * 1e3,
               (double)m->st_lay[i].bytes / tcp / 1e9,
               m->st_xfer ? ", beside compute" : ", in turn with compute", from,
               from ? "" : " (never)");
    }
    free(x);
    free(xc);
    return from;
}

/* Sets up streaming for a part with host layers that the host asked to
 * stream (*stream_rows != 0): the two staging buffers in host RAM and the
 * device buffer, each the size of the largest host layer's set. Returns
 * what *stream_rows becomes: 0 when the part cannot stream (no buffers),
 * else the host's count, the device's fixed one (DV_STREAM_FIXED), or the
 * probe's (-1). */
static int stream_setup(VkModel *m) {
    if (!m->st_ok) return 0;
    m->st_lay = (StLay *)calloc((size_t)m->n_layers, sizeof(StLay));
    if (!m->st_lay) return 0;
    size_t big = 0;
    for (int i = 0; i < m->n_layers; i++)
        if (host_layer(m->host->layers, m->l0 + i)) {
            m->st_lay[i] = stream_layout(m, m->l0 + i);
            if (m->st_lay[i].bytes > big) big = m->st_lay[i].bytes;
        }
    m->st_host[0] = vk_buf_new_xfer(m->vk, big, VK_BUF_HOST);
    m->st_host[1] = vk_buf_new_xfer(m->vk, big, VK_BUF_HOST);
    m->st_dev[0] = vk_buf_new_xfer(m->vk, big, 0);
    if (!m->st_host[0] || !m->st_host[1] || !m->st_dev[0] || !vk_buf_map(m->st_host[0]) ||
        !vk_buf_map(m->st_host[1])) {
        fprintf(stderr, "[moe-split] no room for the streamed prompt steps' buffers (%.0f MB on "
                "the device, %.0f MB of host RAM): prompts run the experts on the CPU\n",
                (double)big / 1e6, 2.0 * (double)big / 1e6);
        for (int k = 0; k < 2; k++) { vk_buf_free(m->vk, m->st_host[k]); m->st_host[k] = NULL; }
        vk_buf_free(m->vk, m->st_dev[0]);
        m->st_dev[0] = NULL;
        return 0;
    }
    m->device_bytes += big;
    /* A second device buffer lets a copy run beside the compute that reads
     * the first: only with a transfer queue, and only if it fits. */
    if (vk_has_xfer(m->vk)) m->st_dev[1] = vk_buf_new_xfer(m->vk, big, 0);
    m->st_xfer = m->st_dev[1] != NULL;
    if (m->st_xfer) m->device_bytes += big;
    const int asked = *m->host->stream_rows;
    if (asked == DV_STREAM_FIXED) {
        int i = 0;
        while (i < m->n_layers && !host_layer(m->host->layers, m->l0 + i)) i++;
        const int mx = i < m->n_layers && m->st_lay[i].te13 == WT_MXFP4;
        return dv_stream_rows_fixed(m->ne, m->top_k, mx, vk_device_is_host_memory(m->vk));
    }
    return asked < 0 ? stream_probe(m) : asked;
}

/* The row count from which a step streams now (0: never). */
static int stream_at(const VkModel *m) {
    if (!m->st_dev[0]) return 0;
    int r = *m->host->stream_rows;
    return r > 0 ? r : 0;
}

static int forward_streamed(VkModel *m, int n, const unsigned char *want, int split, int chunk,
                            uint64_t pos_addr, uint64_t slot_addr, int *fence_fd);

/* The MoE split's cache of hot experts (ROADMAP 5.4, rows 5-17 and 5-56).
 *
 * Each host layer keeps c_n of its experts in device memory, the ones its
 * rows picked most (hits, halved every CACHE_DECAY_STEPS steps). The host
 * routes every row as before (DvHostFfn.run_partial) but leaves the
 * cached picks out of its sum and reports every pick; the segment after
 * the layer opens with the cached half: the FFN norm of the rows' hidden
 * states after attention (xa, kept on the device), the picks mapped to
 * slots (c_pick, written by the host; -1 and weight 0 for the rest), the
 * grouped expert matmuls over the slots, and their weighted sum added to x
 * (which holds the host's half). A row gets the same experts and weights
 * as without the cache, with the cached picks' outputs from the GPU's
 * kernels and the sum in another order.
 *
 * A slot is refilled only at the start of a step, in the step's first
 * command buffer, before anything reads it: the step before has finished
 * (one step in flight; its end collected it), so no recorded dispatch can
 * read a slot while it changes. At most CACHE_REFILL_MAX slots a step, the
 * swaps with the largest hit gain past CACHE_SWAP_MARGIN. */

#define CACHE_DECAY_STEPS 256
#define CACHE_SWAP_MARGIN 2.0f

/* Whether host layer l may have cache slots: the host runs it partially. */
static int cache_layer(const DvHostFfn *h, int l) {
    return host_layer(h->layers, l) && h->partial_ok && h->partial_ok[l];
}

/* Gives each host layer cache slots (the host's cache_bytes split evenly)
 * and the cache's step buffers. 0, or -1 with *why (out of memory). No
 * cache without run_partial and cache_bytes, or where the GPU's MoE
 * kernels cannot run this model (moe_pipes off). */
static int cache_setup(VkModel *m, const char **why) {
    const DvHostFfn *h = m->host;
    if (h->cache_used) *h->cache_used = 0;
    /* The cached half's copies of x rows after dispatches need 16-byte
     * offsets (vk_copy): rows of a multiple of 4 floats. */
    if (!h->run_partial || h->cache_bytes == 0 || !m->moe_pipes || !m->p_moe_mm || m->ne <= 0 ||
        m->dim % 4 || !h->par)
        return 0;
    int nh = 0;
    for (int i = 0; i < m->n_layers; i++) nh += cache_layer(h, m->l0 + i);
    if (nh == 0) return 0;
    const TransformerWeights *w = m->w;
    size_t used = 0, R = (size_t)m->max_rows, E = R * (size_t)m->top_k, big = 0;
    /* The step buffers first (the picks, xa, and the staging of
     * CACHE_REFILL_MAX refills; host memory where the device has it, but
     * counted here as a device may map it from its own), then the slots
     * from what is left: the cache's bytes stay within cache_bytes. */
    for (int i = 0; i < m->n_layers; i++) {
        Layer *y = &m->L[i];
        int l = m->l0 + i;
        if (!host_layer(h->layers, l)) continue;
        y->te13 = y->te2 = -1;   /* no slots: the slot loop below skips it */
        if (!cache_layer(h, l)) continue;
        y->te13 = expert_type(w->expert_w13_quant_per_layer[l]);
        y->te2 = expert_type(w->expert_w2_quant_per_layer[l]);
        if (y->te13 < 0 || y->te2 < 0) continue;
        y->s13 = device_weight_bytes(y->te13, m->dim, m->ehid);
        y->s2 = device_weight_bytes(y->te2, m->ehid, m->dim);
        if (2 * y->s13 + y->s2 > big) big = 2 * y->s13 + y->s2;
    }
    size_t fixed = 2 * E * 4 + R * (size_t)m->dim * 4 + big * CACHE_REFILL_MAX;
    if (big == 0 || h->cache_bytes <= fixed) return 0;
    size_t room = h->cache_bytes - fixed;
    for (int i = 0; i < m->n_layers; i++) {
        Layer *y = &m->L[i];
        if (!cache_layer(h, m->l0 + i) || y->te13 < 0 || y->te2 < 0) continue;
        size_t per = 2 * y->s13 + y->s2, share = room / (size_t)nh;
        int n = (int)(share / per);
        if (n > m->ne) n = m->ne;
        if (n < 1) continue;
        y->c_e1 = vk_buf_new(m->vk, (size_t)n * y->s13, 0);
        y->c_e3 = vk_buf_new(m->vk, (size_t)n * y->s13, 0);
        y->c_e2 = vk_buf_new(m->vk, (size_t)n * y->s2, 0);
        y->slot_of = (int *)malloc((size_t)m->ne * sizeof(int));
        y->ex_of = (int *)malloc((size_t)n * sizeof(int));
        y->on_dev = (unsigned char *)calloc((size_t)m->ne, 1);
        y->hits = (float *)calloc((size_t)m->ne, sizeof(float));
        if (!y->c_e1 || !y->c_e3 || !y->c_e2 || !y->slot_of || !y->ex_of || !y->on_dev ||
            !y->hits) {
            *why = "out of device memory for the hot-expert cache";
            return -1;
        }
        for (int e = 0; e < m->ne; e++) y->slot_of[e] = -1;
        for (int k = 0; k < n; k++) y->ex_of[k] = -1;
        y->c_n = n;
        used += (size_t)n * per;
    }
    if (used == 0) return 0;
    m->c_pick = vk_buf_new(m->vk, E * 4, VK_BUF_UPLOAD);
    m->c_wgt = vk_buf_new(m->vk, E * 4, VK_BUF_UPLOAD);
    m->xa = vk_buf_new(m->vk, R * (size_t)m->dim * 4, 0);
    m->c_stage = vk_buf_new(m->vk, big * CACHE_REFILL_MAX, VK_BUF_HOST);
    m->c_hpick = (int *)malloc(E * sizeof(int));
    m->c_hwgt = (float *)malloc(E * sizeof(float));
    if (!m->c_pick || !m->c_wgt || !m->xa || !m->c_stage || !vk_buf_map(m->c_stage) ||
        !vk_buf_map(m->c_pick) || !vk_buf_map(m->c_wgt) || !m->c_hpick || !m->c_hwgt) {
        *why = "out of device memory for the hot-expert cache's step buffers";
        return -1;
    }
    used += vk_buf_size(m->c_pick) + vk_buf_size(m->c_wgt) + vk_buf_size(m->xa) +
            vk_buf_size(m->c_stage);
    m->device_bytes += used;
    m->c_want = 1;
    if (h->cache_used) *h->cache_used = used;
    return 0;
}

/* Part layer i's cache from run_partial's picks of rows [r0, r0 + rn):
 * the hit counts, and c_pick / c_wgt rows [r0, r0 + rn) as slots and
 * weights (-1 and 0 for the picks the host ran). */
static void cache_take_picks(VkModel *m, int i, int r0, int rn) {
    Layer *y = &m->L[i];
    int *cp = (int *)vk_buf_map(m->c_pick) + (size_t)r0 * m->top_k;
    float *cw = (float *)vk_buf_map(m->c_wgt) + (size_t)r0 * m->top_k;
    const int *hp = m->c_hpick + (size_t)r0 * m->top_k;
    const float *hw = m->c_hwgt + (size_t)r0 * m->top_k;
    for (int j = 0; j < rn * m->top_k; j++) {
        int e = hp[j], sl = e >= 0 && e < m->ne ? y->slot_of[e] : -1;
        cp[j] = sl;
        cw[j] = sl >= 0 ? hw[j] : 0.0f;
        if (e >= 0 && e < m->ne) y->hits[e] += 1.0f;
        m->c_pick_n++;
        m->c_hit_n += sl >= 0;
    }
}

/* The host's FFN of part layer i for rows [r0, r0 + rn) of hidden_host,
 * in place: run_partial leaving the layer's cached experts to the device
 * when it has some, else run. */
static int host_ffn_rows(VkModel *m, int i, float *xh, int r0, int rn) {
    Layer *y = &m->L[i];
    float *x = xh + (size_t)r0 * m->dim;
    if (!y->c_n) return m->host->run(m->host->ud, m->l0 + i, x, rn);
    int *hp = m->c_hpick + (size_t)r0 * m->top_k;
    float *hw = m->c_hwgt + (size_t)r0 * m->top_k;
    if (m->host->run_partial(m->host->ud, m->l0 + i, x, rn, y->on_dev, hp, hw) != 0) return -1;
    cache_take_picks(m, i, r0, rn);
    return 0;
}

/* Records the cached half of part layer i for rows [r0, r0 + rn): x
 * (holding the host's half) += the cached picks' weighted outputs, from
 * xa's rows [r0, r0 + rn) (the hidden states after attention). Uses xb,
 * the MoE scratch, and the cache's slots. Called at the start of the
 * group's next segment, after x has its rows. */
static void record_cached_half(VkModel *m, int i, int r0, int rn) {
    Layer *y = &m->L[i];
    const Config *cfg = m->cfg;
    int dim = m->dim, k = m->top_k, E = rn * k;
    /* Qwen4: xa holds the FFN mixer's output, the experts' input itself (no FFN norm). */
    if (m->q4) {
        vk_copy(m->vk, m->xa, (size_t)r0 * dim * 4, m->xb, 0, (size_t)rn * dim * 4);
    } else {
        PRms pf = { vk_buf_addr(m->xa) + (uint64_t)r0 * dim * 4, vk_buf_addr(y->rms_ffn),
                    vk_buf_addr(m->xb), (uint32_t)dim, (uint32_t)rn, cfg->rms_norm_eps };
        vk_dispatch(m->vk, m->p_rms, &pf, (uint32_t)rn, 1, 1);
    }
    vk_barrier(m->vk);
    uint64_t pick = vk_buf_addr(m->c_pick) + (uint64_t)r0 * k * 4;
    uint64_t wgt = vk_buf_addr(m->c_wgt) + (uint64_t)r0 * k * 4;
    moe_sort_rec(m, pick, E, y->c_n, k);
    vk_barrier(m->vk);
    moe_mm(m, vk_buf_addr(y->c_e1), y->te13, y->s13, m->xb, m->eh, dim, m->ehid, E, 1, 0);
    moe_mm(m, vk_buf_addr(y->c_e3), y->te13, y->s13, m->xb, m->eh2, dim, m->ehid, E, 1, 0);
    vk_barrier(m->vk);
    PSilu pa = { vk_buf_addr(m->eh), vk_buf_addr(m->eh2), (uint32_t)(E * m->ehid),
                 (uint32_t)cfg->act_type, 0, 0 };
    vk_dispatch(m->vk, m->p_silu, &pa, (uint32_t)((E * m->ehid + LOCAL - 1) / LOCAL), 1, 1);
    vk_barrier(m->vk);
    moe_mm(m, vk_buf_addr(y->c_e2), y->te2, y->s2, m->eh, m->ey, m->ehid, dim, E, 0, 1);
    vk_barrier(m->vk);
    PMoeCombine pc = { vk_buf_addr(m->x), vk_buf_addr(m->ey), wgt, 0, 0, (uint32_t)rn,
                       (uint32_t)dim, (uint32_t)k, 0 };
    vk_dispatch(m->vk, m->p_moe_combine, &pc, (uint32_t)((rn * dim + LOCAL - 1) / LOCAL), 1, 1);
    vk_barrier(m->vk);
}

/* Refill r's expert (c_ref_l, c_ref_s; slot_of already names it) in its
 * device form into c_stage's r-th place, on the host's threads. */
typedef struct { VkModel *m; unsigned char *st; size_t big; } CacheFill;

static void cache_fill_task(void *arg, int i0, int i1) {
    const CacheFill *f = (const CacheFill *)arg;
    const VkModel *m = f->m;
    const TransformerWeights *w = m->w;
    const DvHostFfn *h = m->host;
    for (int r = i0; r < i1; r++) {
        const Layer *y = &m->L[m->c_ref_l[r]];
        int l = m->l0 + m->c_ref_l[r], e = y->ex_of[m->c_ref_s[r]];
        unsigned char *d = f->st + (size_t)r * f->big;
        /* --expert-stream: the expert through the host's RAM cache (the
         * host just ran it: a hit), not the mapping it keeps cold. */
        const void *mt[3] = { w->moe_w1[l][e], w->moe_w3[l][e], w->moe_w2[l][e] };
        int ref = h->expert_get ? h->expert_get(h->ud, l, e, mt) : -2;
        if (ref == -2) {
            mt[0] = w->moe_w1[l][e]; mt[1] = w->moe_w3[l][e]; mt[2] = w->moe_w2[l][e];
        }
        expert_to_device(d, (const unsigned char *)mt[0], y->te13, m->dim, m->ehid);
        expert_to_device(d + y->s13, (const unsigned char *)mt[1], y->te13, m->dim, m->ehid);
        expert_to_device(d + 2 * y->s13, (const unsigned char *)mt[2], y->te2, m->ehid, m->dim);
        if (ref != -2) h->expert_put(h->ud, ref);
    }
}

/* The refills of this step, chosen and staged before its first command
 * buffer: from layer c_cursor on, each layer's hottest uncached expert
 * against its coldest slot (an empty slot first), when the hot one's hits
 * exceed the cold one's by CACHE_SWAP_MARGIN; up to CACHE_REFILL_MAX. The
 * experts' device forms go into c_stage (host memory: the step before has
 * finished, so no copy still reads it). */
static void cache_plan_refills(VkModel *m) {
    m->c_ref_n = 0;
    if (!m->c_want) return;
    if (++m->c_steps % CACHE_DECAY_STEPS == 0)
        for (int i = 0; i < m->n_layers; i++)
            for (int e = 0; m->L[i].c_n && e < m->ne; e++) m->L[i].hits[e] *= 0.5f;
    size_t big = vk_buf_size(m->c_stage) / CACHE_REFILL_MAX;
    unsigned char *st = (unsigned char *)vk_buf_map(m->c_stage);
    for (int t = 0; t < m->n_layers && m->c_ref_n < CACHE_REFILL_MAX; t++) {
        int i = (m->c_cursor + t) % m->n_layers;
        Layer *y = &m->L[i];
        if (!y->c_n) continue;
        int hot = -1, cold = -1;
        for (int e = 0; e < m->ne; e++)
            if (y->slot_of[e] < 0 && y->hits[e] > 0 && (hot < 0 || y->hits[e] > y->hits[hot]))
                hot = e;
        for (int k = 0; k < y->c_n; k++)
            if (y->ex_of[k] < 0) { cold = k; break; }
            else if (cold < 0 || y->hits[y->ex_of[k]] < y->hits[y->ex_of[cold]]) cold = k;
        if (hot < 0 || (y->ex_of[cold] >= 0 && y->hits[hot] < y->hits[y->ex_of[cold]] +
                                                               CACHE_SWAP_MARGIN))
            continue;
        if (y->ex_of[cold] >= 0) {
            y->slot_of[y->ex_of[cold]] = -1;
            y->on_dev[y->ex_of[cold]] = 0;
        }
        y->ex_of[cold] = hot;
        y->slot_of[hot] = cold;
        y->on_dev[hot] = 1;
        m->c_ref_l[m->c_ref_n] = i;
        m->c_ref_s[m->c_ref_n] = cold;
        m->c_ref_n++;
        m->c_fills++;
        m->c_cursor = (i + 1) % m->n_layers;
    }
    if (m->c_ref_n > 0) {
        CacheFill f = { m, st, big };
        m->host->par(m->host->ud, cache_fill_task, &f, m->c_ref_n);
    }
}

/* Records the staged refills into the command buffer begun for a step's
 * first segment, then a barrier: copies before anything of the step
 * reads the slots. */
static void cache_record_refills(VkModel *m) {
    if (m->c_ref_n == 0) return;
    size_t big = vk_buf_size(m->c_stage) / CACHE_REFILL_MAX;
    for (int r = 0; r < m->c_ref_n; r++) {
        Layer *y = &m->L[m->c_ref_l[r]];
        size_t o = (size_t)r * big, s = (size_t)m->c_ref_s[r];
        vk_copy(m->vk, m->c_stage, o, y->c_e1, s * y->s13, y->s13);
        vk_copy(m->vk, m->c_stage, o + y->s13, y->c_e3, s * y->s13, y->s13);
        vk_copy(m->vk, m->c_stage, o + 2 * y->s13, y->c_e2, s * y->s2, y->s2);
    }
    vk_barrier(m->vk);
    m->c_ref_n = 0;
}

/* The MoE split's two-group steps (ROADMAP 5.4, docs/design/moe-split.md).
 *
 * A step in one group takes turns: the GPU runs a layer's attention while
 * the host waits, then the host runs that layer's experts while the GPU
 * waits. With two groups of rows, [0, c) and [c, n), the GPU runs one
 * group's segment while the host runs the other group's FFN of the layer
 * before:
 *
 *   GPU   G0(0) G1(0) G0(1) G1(1) ... G0(K) G1(K)
 *   host    -   H0(1) H1(1) H0(2) ... H1(K)
 *
 * where Gg(k) is group g's segment k (from host layer k's FFN to host
 * layer k + 1's attention, as forward_split cuts them) and Hg(k) group g's
 * FFN of host layer k. A group's rows see the same layers in the same
 * order as in one group, so each row gets the bits the kernels give it at
 * its group's row count. One row cannot be split, and two groups read
 * more distinct experts than one (the picks of the two halves overlap), so
 * the part measures at create up to how many rows two groups pay
 * (ov_rows, overlap_probe). */

/* Group g's FFN of part layer i on the host: its rows of hidden_host, in
 * place, then into meta for its next segment. */
static int group_host_ffn(VkModel *m, int i, int r0, int rn) {
    float *xh = (float *)vk_buf_map(m->hidden_host);
    if (host_ffn_rows(m, i, xh, r0, rn) != 0) return -1;
    memcpy((float *)vk_buf_map(m->meta) + (size_t)r0 * m->dim, xh + (size_t)r0 * m->dim,
           (size_t)rn * m->dim * 4);
    return 0;
}

/* A step of n rows in the groups [0, c) and [c, n). The VkCtx holds one
 * submit at a time, so the thread submits a group's segment, runs the
 * other group's pending FFN, and waits for the segment before it records
 * the next. The last segment (the layers after the last host layer, and
 * the head) runs once for all n rows after both groups' last FFN, so the
 * logits rows come out in order at offsets vk_copy can write; it is
 * submitted as any step. */
static int forward_groups(VkModel *m, int n, int c, const unsigned char *want, int split, int chunk,
                          uint64_t pos_addr, uint64_t slot_addr, int *fence_fd) {
    const int r0[2] = { 0, c }, rn[2] = { c, n - c };
    int from = 0, pend = -1, stop = -1, prev = -1, first = 1;
    for (int last = next_host_layer(m, 0); last >= 0; last = next_host_layer(m, from)) {
        for (int g = 0; g < 2; g++) {
            if (vk_begin(m->vk) != 0) return -1;
            if (first) cache_record_refills(m);
            first = 0;
            m->seg_row0 = r0[g];
            /* Group g's segment opens with its cached half of the host
             * layer before (prev), whose host half ran on its rows. */
            m->c_open = prev >= 0 && m->L[prev].c_n ? prev : -1;
            (void)record_step(m, rn[g], NULL, split, chunk, pos_addr + 4u * (uint64_t)r0[g],
                              slot_addr + 4u * (uint64_t)r0[g], from, &stop);
            m->seg_row0 = 0;
            m->c_open = -1;
            if (vk_submit_nowait(m->vk) != 0) return -1;
            /* Wait whatever the host's run did: nothing stays in flight. */
            int ok = pend < 0 || group_host_ffn(m, g ? last : pend, r0[1 - g], rn[1 - g]) == 0;
            if (vk_wait_spin(m->vk, SPLIT_SPIN_NS) != 0 || !ok) return -1;
            pend = last;   /* group 1's FFN of last, once group 0's ran above */
        }
        prev = last;
        from = stop + 1;
    }
    if (pend >= 0 && group_host_ffn(m, pend, r0[1], rn[1]) != 0) return -1;
    if (vk_begin(m->vk) != 0) return -1;
    if (first) cache_record_refills(m);
    /* The last segment, both groups' rows: the cached half of the last host
     * layer for all n rows (xa and c_pick hold both groups'). */
    m->c_open = prev >= 0 && m->L[prev].c_n ? prev : -1;
    int nw = record_step(m, n, want, split, chunk, pos_addr, slot_addr, from, &stop);
    m->c_open = -1;
    return submit_last(m, nw, fence_fd);
}

/* Whether no slot has rows on both sides of row c: a row's attention
 * reads the KV its slot's other rows of the step write, and group 1 runs
 * each layer after group 0. */
static int slots_apart(const int *slot, int n, int c) {
    for (int i = 0; i < c; i++)
        for (int j = c; j < n; j++)
            if (slot[i] == slot[j]) return 0;
    return 1;
}

/* Where a step of n rows splits into two groups: the slot boundary
 * nearest n / 2 that keeps every slot's rows in one group and each
 * group on the step's kernels (same_kernels). 0: one group
 * (n above ov_rows, one slot, or attn_rows blocks this step, whose row
 * map is the whole step's).
 * shortcut: a step of one slot (one prompt chunk) is never split, though
 * causal order would allow cutting it; cut it at a multiple of ROWS_QB if
 * c1 prompt steps below the streaming threshold turn out to matter. */
static int group_cut(const VkModel *m, int n, const int *slot) {
    /* shortcut: Qwen4 runs one group (the streams res live across a step's segments at
     * the device's row offset 0, as x does not); give res a group offset if its split's
     * prompt steps turn out to need the overlap. */
    if (n < 2 || n > m->ov_rows || m->n_blocks > 0 || m->q4) return 0;
    /* Only where each group's rows run the kernels a step of all n rows
     * runs, so a row's bits do not depend on the cut (ROADMAP 3.18): on
     * the RTX 3070 Ti the matmuls change kernel at 8 rows, so a 9-row step
     * of 6 + 3 cannot be cut. */
    /* Group 1's rows sit at row offsets of meta and hidden_host, and a
     * copy after a dispatch needs 16-byte offsets (vk_copy). */
    if (m->dim % 4) return 0;
    int best = 0;
    for (int c = 1; c < n; c++)
        if (slot[c] != slot[c - 1] && (!best || abs(2 * c - n) < abs(2 * best - n)) &&
            slots_apart(slot, n, c) && same_kernels(m, c, n) && same_kernels(m, n - c, n))
            best = c;
    return best;
}

static int forward_split(VkModel *m, int n, const unsigned char *want, int split, int chunk,
                         uint64_t pos_addr, uint64_t slot_addr, const int *slot, int *fence_fd) {
    int sr = stream_at(m);
    if (sr > 0 && n >= sr)
        return forward_streamed(m, n, want, split, chunk, pos_addr, slot_addr, fence_fd);
    cache_plan_refills(m);
    int c = group_cut(m, n, slot);
    if (c > 0) return forward_groups(m, n, c, want, split, chunk, pos_addr, slot_addr, fence_fd);
    float *xh = (float *)vk_buf_map(m->hidden_host), *xin = (float *)vk_buf_map(m->meta);
    int from = 0, stop = -1, nw = n;
    m->c_open = -1;
    for (;;) {
        if (vk_begin(m->vk) != 0) return -1;
        cache_record_refills(m);
        nw = record_step(m, n, want, split, chunk, pos_addr, slot_addr, from, &stop);
        if (stop < 0) break;
        if (vk_submit_wait_spin(m->vk, SPLIT_SPIN_NS) != 0 ||
            host_ffn_rows(m, stop, xh, 0, n) != 0) {
            m->c_open = -1;
            return -1;
        }
        memcpy(xin, xh, (size_t)n * m->dim * 4);
        m->c_open = m->L[stop].c_n ? stop : -1;
        from = stop + 1;
    }
    m->c_open = -1;
    return submit_last(m, nw, fence_fd);
}

/* One whole step of n rows of seeded hidden states over the part, in one
 * group (cut 0) or two (rows [0, cut) and [cut, n)), at positions 0, 1, ...
 * of slot r for row r: seconds from begin to the end of its wait, 0 on a
 * failure. The KV it writes there is rewritten by any step that reaches a
 * position before a step reads it. */
static double probe_step(VkModel *m, int n, int cut) {
    char *meta = (char *)vk_buf_map(m->meta);
    int *posb = (int *)(meta + (size_t)m->max_rows * m->dim * 4), *slotb = posb + m->max_rows;
    uint64_t pos_addr = vk_buf_addr(m->meta) + (uint64_t)m->max_rows * m->dim * 4;
    uint64_t slot_addr = pos_addr + (uint64_t)m->max_rows * 4;
    for (int r = 0; r < n; r++) {
        posb[r] = 0;
        slotb[r] = r;
    }
    /* Position 0 of slot r: block r (the fixed table's slot r block 0 is r x max_blocks,
     * past a paged part's blocks). overlap_probe's steps hold at most 64 rows. */
    const int *probe_tbl[64];
    int probe_ids[64];
    for (int r = 0; r < n && r < 64; r++) {
        /* A sliding block too, when there are fewer of those. */
        const int nb = m->swa && m->n_kv_blocks_swa < m->n_kv_blocks ? m->n_kv_blocks_swa
                                                                      : m->n_kv_blocks;
        probe_ids[r] = r % nb;
        probe_tbl[r] = &probe_ids[r];
    }
    if (n > 64 || stage_tables(m, n, posb, slotb, m->paged ? probe_tbl : NULL, 0) != 0 ||
        (m->swa && stage_tables(m, n, posb, slotb, probe_tbl, 1) != 0))
        return 0;
    probe_rows_fill((float *)meta, n, m->dim);
    m->n_blocks = m->n_rest = 0;
    int fd = -1;
    double t0 = vk_now_ns();
    int rc;
    if (cut > 0) {
        rc = forward_groups(m, n, cut, NULL, 0, 0, pos_addr, slot_addr, &fd);
    } else {
        int keep = m->ov_rows;
        m->ov_rows = 0;
        rc = forward_split(m, n, NULL, 0, 0, pos_addr, slot_addr, slotb, &fd);
        m->ov_rows = keep;
    }
    if (rc != 0) return 0;
#if !defined(_WIN32)   /* Windows: no sync_file export, the step waited in submit */
    if (fd >= 0) {
        struct pollfd pf = { fd, POLLIN, 0 };
        int r;
        do r = poll(&pf, 1, 60 * 1000);
        while (r < 0 && errno == EINTR);
        close(fd);
        if (r <= 0) return 0;
    }
#endif
    double t = (vk_now_ns() - t0) * 1e-9;
    return vk_model_forward_end(m, NULL) == 0 ? t : 0;
}

/* Up to how many rows a step pays in two groups (forward_groups): whole
 * steps of 2, 4, 8, ... rows (one slot each; to 64, the part's max_rows
 * and n_slots, and below the streaming threshold) in one group and in
 * two, PROBE_PAIRS interleaved pairs at each count after a warm-up, the
 * median of each. Two groups must beat one by OVERLAP_MARGIN at a count
 * and at every smaller one. Whole steps, because the pieces alone mislead:
 * on floki's RTX 3070 Ti a segment and the host's experts timed apart
 * said two groups pay up to 8 rows, where serving ran c2 25% slower (the
 * host's threads and the device thread share cores, and the GPU's expert
 * kernels cost as much at half the rows). Returns the largest such count,
 * or 0 (never). About 1 to 2 s on Qwen3-30B-A3B. */
#define PROBE_PAIRS 5
#define OVERLAP_MARGIN 0.05

static int overlap_probe(VkModel *m) {
    int lim = m->max_rows < 64 ? m->max_rows : 64, sr = stream_at(m), best = 0;
    if (sr > 0 && sr - 1 < lim) lim = sr - 1;
    if (lim > m->n_slots) lim = m->n_slots;
    if (lim < 2 || next_host_layer(m, 0) < 0) return 0;
    char line[768];
    int len = snprintf(line, sizeof(line), "[moe-split] a step, ms in one group / two:");
    for (int n = 2; n <= lim; n *= 2) {
        double one[PROBE_PAIRS], two[PROBE_PAIRS];
        (void)probe_step(m, n, 0);
        (void)probe_step(m, n, n / 2);
        int ok = 1;
        for (int k = 0; k < PROBE_PAIRS && ok; k++) {
            int rev = k & 1;   /* alternate the order within a pair */
            two[k] = rev ? probe_step(m, n, n / 2) : 0;
            one[k] = probe_step(m, n, 0);
            if (!rev) two[k] = probe_step(m, n, n / 2);
            ok = one[k] > 0 && two[k] > 0;
        }
        if (!ok) break;
        qsort(one, PROBE_PAIRS, sizeof(double), cmp_dbl);
        qsort(two, PROBE_PAIRS, sizeof(double), cmp_dbl);
        double a = one[PROBE_PAIRS / 2], b = two[PROBE_PAIRS / 2];
        if (len > 0 && (size_t)len < sizeof(line))
            len += snprintf(line + len, sizeof(line) - (size_t)len, " %d rows %.1f/%.1f", n,
                            a * 1e3, b * 1e3);
        if (b > a * (1.0 - OVERLAP_MARGIN)) break;
        best = n;
    }
    printf("%s; two groups up to %d rows%s\n", line, best, best ? "" : " (never)");
    return best;
}

/* DAVROS_VK_MOE_GROUPS (tuning and tests): 0 runs every step in one
 * group, N >= 2 steps of 2 to N rows in two; unset, the host's cached
 * decision (DvHostFfn.groups_rows) or else measured (overlap_probe), and
 * only a measurement is written back for the host to cache (review
 * w8-place-3, F18: an override cached as one decided every later start). */
static int overlap_setup(VkModel *m) {
    /* Qwen4 runs one group (group_cut): no probe, whose two-group steps it cannot run. */
    if (m->q4) return 0;
    const char *e = getenv("DAVROS_VK_MOE_GROUPS");
    if (e && *e) {
        char *end;
        long v = strtol(e, &end, 10);
        if (*end == '\0' && v >= 0 && v <= m->max_rows) return v == 1 ? 0 : (int)v;
        fprintf(stderr, "[moe-split] DAVROS_VK_MOE_GROUPS=%s is not a row count from 0 to %d: "
                "measuring instead\n", e, m->max_rows);
    }
    int *g = m->host->groups_rows;
    if (g && *g >= 0 && *g <= m->max_rows && *g != 1) return *g;
    int r = overlap_probe(m);
    if (g) *g = r;
    return r;
}

void vk_model_set_tables(VkModel *m, const int *const *table) {
    if (m) m->step_table = table;
}

int vk_model_kv_blocks(const VkModel *m) { return m && m->paged ? m->n_kv_blocks : 0; }

/* Tests: every byte of every KV buffer 0xff, which is a NaN as an F16 or F32 element and as an
 * 8-bit element's scale: a kernel that reads a position no step wrote then gives NaN, where the
 * zeros a fresh buffer holds would hide the read. Returns 0, or -1. */
int vk_model_test_kv_fill(VkModel *m) {
    if (!m) return -1;
    VkBuf *const first[8] = { m->kc, m->vc, m->kcs, m->vcs,
                              m->kc_swa, m->vc_swa, m->kcs_swa, m->vcs_swa };
    for (int a = 0; a < 8; a++) {
        const int nb = a >= 4 ? m->kv_nb_swa : m->kv_nb;
        for (int i = 0; i < nb && first[a]; i++) {
            VkBuf *b = i ? m->kv_more[a][i - 1] : first[a];
            const size_t n = vk_buf_size(b);
            unsigned char *ff = (unsigned char *)malloc(n);
            if (!ff) return -1;
            memset(ff, 0xff, n);
            const int rc = vk_upload(m->vk, b, 0, ff, n);
            free(ff);
            if (rc != 0) return -1;
        }
    }
    return 0;
}
int vk_model_kv_buffers(const VkModel *m) { return m ? m->kv_nb : 0; }

int vk_model_kv_buffers_swa(const VkModel *m) { return m && m->swa ? m->kv_nb_swa : 0; }

int vk_model_kv_split(const VkModel *m) { return m && m->kv_tab ? m->kv_split_c : 0; }

int vk_model_kv_blocks_swa(const VkModel *m) { return m && m->swa ? m->n_kv_blocks_swa : 0; }

void vk_model_set_tables_swa(VkModel *m, const int *const *table) {
    if (m) m->step_table_swa = table;
}

/* The whole block, one region a buffer (a block is pos_elems x VK_KV_BS contiguous
 * elements; K's [hd / 4][pos][4] would need a region per 4 dims for the first n
 * positions alone): its rows past n are written before anything reads them. One submit,
 * waited on, before the part's next step. */
int vk_model_kv_block_copy(VkModel *m, int src, int dst, int n) {
    if (!m || !m->paged || m->swa || m->pending_nw > 0 || src < 0 || dst < 0 ||
        src >= m->n_kv_blocks ||
        dst >= m->n_kv_blocks || src == dst || n < 1 || n > VK_KV_BS)
        return -1;
    const size_t blk = kv_block_bytes(m);
    if (vk_begin(m->vk) != 0) return -1;
    for (int i = 0; i < 4; i++) {
        if (!kv_buf_at(m, i, 0)) continue;   /* MLA's one row is K; F16 has no scales */
        /* Codes es bytes an element; scales one f16 per 32 elements. The two blocks may
         * be in different buffers (kv_split). */
        const size_t bytes = i < 2 ? blk : blk / 16;
        size_t so, doff;
        VkBuf *sb = kv_block_at(m, i, src, bytes, &so), *db = kv_block_at(m, i, dst, bytes, &doff);
        vk_copy(m->vk, sb, so, db, doff, bytes);
    }
    return vk_submit_wait(m->vk);
}

static int forward_begin(VkModel *m, const int *tokens, const float *x, const int *pos,
                         const int *slot, const unsigned char *want, int n, int *fence_fd);

/* forward_begin, after which the next step runs no adapter or steering
 * unless vk_model_set_extras says so again. */
int vk_model_forward_begin_x(VkModel *m, const int *tokens, const float *x, const int *pos,
                             const int *slot, const unsigned char *want, int n, int *fence_fd) {
    const int rc = forward_begin(m, tokens, x, pos, slot, want, n, fence_fd);
    if (m) m->lora_on = m->steer_on = 0;
    return rc;
}

static int forward_begin(VkModel *m, const int *tokens, const float *x, const int *pos,
                         const int *slot, const unsigned char *want, int n, int *fence_fd) {
    *fence_fd = -1;
    if (!m || n <= 0 || n > m->max_rows || (m->first ? !tokens : !x)) return -1;
    m->pending_nw = 0;
    m->tap_n = m->n_tap ? n : 0;
    /* A step whose layers together pass the submit budget runs as several submits
     * (submit_cut); the estimate takes every layer whole, the head's pass included. */
    m->step_ctx = 0;
    int wanted = 0;
    for (int r = 0; r < n; r++) {
        m->step_ctx += (double)pos[r] + 1;
        wanted += !want || want[r];
    }
    m->sub_work = 0;
    m->cut_failed = 0;
    double work = (double)wanted * m->dim * m->vocab;
    for (int l = 0; l < m->n_layers; l++) work += attn_fmas(m, n) + ffn_fmas(m, &m->L[l], n);
    m->cut_on = m->submit_fmas > 0 && !m->host && work > m->submit_fmas;
    int dim = m->dim;
    /* Host side: embeddings (or the previous part's rows), positions, slots
     * into the mapped meta buffer. */
    char *meta = (char *)vk_buf_map(m->meta);
    float *xh = (float *)meta;
    int *posb = (int *)(meta + (size_t)m->max_rows * dim * 4);
    int *slotb = posb + m->max_rows;
    if (!m->first) memcpy(xh, x, (size_t)n * dim * 4);
    float *pemb = m->ple >= 0 ? (float *)vk_buf_map(m->pemb) : NULL;
    float *g4t = m->g4_pw > 0 ? (float *)vk_buf_map(m->g4_tok) : NULL;
    for (int r = 0; r < n; r++) {
        if (m->first) {
            int t = tokens[r];
            if (t < 0 || t >= m->vocab) memset(xh + (size_t)r * dim, 0, (size_t)dim * 4);
            else embed_row(m, xh + (size_t)r * dim, t);
            if (pemb) stage_ngram(m, pemb + (size_t)r * m->ple_w, t, pos[r], slot[r]);
            if (g4t) g4_tok_row(m, g4t + (size_t)r * m->g4_pw, t);
        }
        posb[r] = pos[r];
        slotb[r] = slot[r];
    }
    uint64_t pos_addr = vk_buf_addr(m->meta) + (uint64_t)m->max_rows * dim * 4;
    uint64_t slot_addr = pos_addr + (uint64_t)m->max_rows * 4;
    /* A paged model reads the host's tables, which a step must carry. */
    const int *const *tbl = m->step_table, *const *tsw = m->step_table_swa;
    m->step_table = m->step_table_swa = NULL;
    for (int r = 0; r < n; r++)
        if (slot[r] < 0 || slot[r] >= m->n_slots) return -1;
    if ((m->paged && !tbl) || stage_tables(m, n, pos, slot, m->paged ? tbl : NULL, 0) != 0)
        return -1;
    if (m->swa && (!tsw || stage_tables(m, n, pos, slot, tsw, 1) != 0)) return -1;
    plan_attn_rows(m, pos, slot, want, n, slotb + m->max_rows);

    /* GQA split-K: auto, each row cut into chunks by its own context
     * (attn_gqa.comp, chunk 0: the smallest multiple of 128 positions that
     * keeps it within ATTN_MAX_SPLIT chunks), so a row's split depends on
     * neither the step's other rows nor the part's context, which auto fits
     * to free memory (row 5-141); the step runs as many chunks as its
     * widest row needs, and a row's chunks past its own add nothing.
     * DAVROS_VK_ATTN_SPLIT=k (tuning): k chunks sized by the longest row,
     * at least 128 positions each. */
    int split = 0, chunk = 0;
    if (m->attn_kind == VK_ATTN_GQA && m->attn_split != 0) {
        int max_ctx = 0;
        for (int r = 0; r < n; r++) if (pos[r] + 1 > max_ctx) max_ctx = pos[r] + 1;
        if (m->attn_split < 0) {
            for (int r = 0; r < n; r++) {
                int c = pos[r] + 1, per = (c + 128 * ATTN_MAX_SPLIT - 1) / (128 * ATTN_MAX_SPLIT);
                int k = (c + per * 128 - 1) / (per * 128);
                if (k > split) split = k;
            }
        } else {
            int by_len = (max_ctx + 127) / 128;
            split = m->attn_split < by_len ? m->attn_split : by_len;
            if (split > ATTN_MAX_SPLIT) split = ATTN_MAX_SPLIT;
            chunk = (max_ctx + split - 1) / split;
        }
        if (split <= 1) split = chunk = 0;
    }
    /* Steps where every row wants logits (decode) recur with the same
     * recording: replay it instead of recording 400 dispatches again. */
    if (m->host)
        return forward_split(m, n, want, split, chunk, pos_addr, slot_addr, slot, fence_fd);
    /* Armed draft rows (vk_model_seq_arm) record what an undo needs: such a step is recorded
     * afresh, never replayed. */
    const int armed = plan_rb(m, m->first ? tokens : NULL, pos, slot, n);
    uint64_t key = m->n_blocks > 0 || armed ? 0 : step_key(m, n, want, split, chunk);
    if (m->cut_on) key = 0;   /* a replay would run only the last cut's recording */
    int rep = vk_begin_cached(m->vk, key);
    if (rep < 0) return -1;
    int nw = n, stop;
    if (armed) q35_rb_snapshot(m);
    if (rep == 0) nw = record_step(m, n, want, split, chunk, pos_addr, slot_addr, 0, &stop);
    return submit_last(m, nw, fence_fd);
}

/* Draft rows' undo for Qwen3.5's recurrent state (row 5-215). A MoE split part refuses (a
 * disarm too): forward_split records nothing to undo from. */
int vk_model_seq_arm(VkModel *m, int slot, int p0, int n) {
    if (!m || !m->q35 || m->host || slot < 0 || slot >= m->n_slots || n < 0 ||
        n >= VK_Q35_RB_ROWS)
        return -1;
    m->rb_p0[slot] = p0;
    m->rb_n[slot] = n;
    m->rb_snapped[slot] = 0;
    /* Qwen4's token ring before the step: begin overwrites it at each row's position. */
    if (n > 0 && m->ple >= 0)
        memcpy(m->rb_tok + (size_t)slot * (Q4_TOKS + VK_Q35_RB_ROWS),
               m->q4_tok + (size_t)slot * Q4_TOKS, Q4_TOKS * sizeof(int));
    return 0;
}

/* Qwen4's two rings of slot as rows [0, rows) of its armed step alone leave them (queued on
 * the open command buffer for the conv ring): the copies taken before the step, then each
 * replayed row's conv input and token at its position, the step's own writes. */
static void q4_rb_restore(VkModel *m, int slot, int rows) {
    const size_t kr = ple_ring_rows(m), rb = (size_t)m->wide * 4;
    vk_copy(m->vk, m->rb_ple, rb_ple_at(m, slot, 0), m->ple_hist, (size_t)slot * kr * rb, kr * rb);
    vk_barrier(m->vk);
    int *tok = m->q4_tok + (size_t)slot * Q4_TOKS;
    const int *rec = m->rb_tok + (size_t)slot * (Q4_TOKS + VK_Q35_RB_ROWS);
    memcpy(tok, rec, Q4_TOKS * sizeof(int));
    for (int r = 0; r < rows; r++) {
        const int p = m->rb_pos[slot] + r;
        vk_copy(m->vk, m->rb_ple, rb_ple_at(m, slot, 1 + r), m->ple_hist,
                ((size_t)slot * kr + (size_t)p % kr) * rb, rb);
        if (rec[Q4_TOKS + r] >= 0 && rec[Q4_TOKS + r] < m->vocab)   /* as stage_ngram */
            tok[p % Q4_TOKS] = rec[Q4_TOKS + r];
    }
}

/* One step that replays rows [0, rows) of slot's record from its snapshot, through each
 * linear layer's conv and recurrence (the step's own kernels, so the same bits), writing
 * the slot's rs and cs; the outputs land in scratch nobody reads. Qwen4's rings go back to
 * their copies with the replayed rows' entries written over, as the step wrote them. 0, or
 * -1. */
static int q35_rb_replay(VkModel *m, int slot, int rows) {
    const size_t rsb = (size_t)m->n_lin * (size_t)m->nv * (size_t)m->ss * (size_t)m->ss * 4;
    const size_t csb = (size_t)m->n_lin * (size_t)(m->ck - 1) * (size_t)m->conv * 4;
    const size_t cw = (size_t)m->conv, nv = (size_t)m->nv, rw = (cw + 2 * nv) * 4;
    char *meta = (char *)vk_buf_map(m->meta);
    int *posb = (int *)(meta + (size_t)m->max_rows * m->dim * 4), *slotb = posb + m->max_rows;
    for (int r = 0; r < rows; r++) { posb[r] = m->rb_pos[slot] + r; slotb[r] = slot; }
    const uint64_t pos_addr = vk_buf_addr(m->meta) + (uint64_t)m->max_rows * m->dim * 4;
    const uint64_t slot_addr = pos_addr + (uint64_t)m->max_rows * 4;
    if (vk_begin(m->vk) != 0) return -1;
    vk_copy(m->vk, m->rb_snap, (size_t)slot * (rsb + csb), m->rs, (size_t)slot * rsb, rsb);
    vk_copy(m->vk, m->rb_snap, (size_t)slot * (rsb + csb) + rsb, m->cs, (size_t)slot * csb, csb);
    if (m->ple >= 0) q4_rb_restore(m, slot, rows);
    vk_barrier(m->vk);
    for (int i = 0; i < m->n_layers; i++) {
        const Layer *y = &m->L[i];
        if (!y->lin) continue;
        const size_t base =
            (((size_t)slot * (size_t)m->n_lin + (size_t)y->li) * VK_Q35_RB_ROWS) * rw;
        for (int r = 0; r < rows; r++) {
            const size_t at = base + (size_t)r * rw;
            vk_copy(m->vk, m->rb_rec, at, m->sqkv, (size_t)r * cw * 4, cw * 4);
            vk_copy(m->vk, m->rb_rec, at + cw * 4, m->sbeta, (size_t)r * nv * 4, nv * 4);
            vk_copy(m->vk, m->rb_rec, at + (cw + nv) * 4, m->salpha, (size_t)r * nv * 4, nv * 4);
        }
        vk_barrier(m->vk);
        PQ35Conv pc = { vk_buf_addr(m->sqkv), vk_buf_addr(m->sconv), vk_buf_addr(m->cs),
                        vk_buf_addr(y->lconv), pos_addr, slot_addr, (uint32_t)rows,
                        (uint32_t)m->conv, (uint32_t)m->ck, (uint32_t)y->li, (uint32_t)m->n_lin,
                        0 };
        vk_dispatch(m->vk, m->p_q35_conv, &pc, (uint32_t)(m->conv + LOCAL - 1) / LOCAL, 1, 1);
        vk_barrier(m->vk);
        PQ35Delta pd = { vk_buf_addr(m->sconv), vk_buf_addr(m->sz), vk_buf_addr(m->sbeta),
                         vk_buf_addr(m->salpha), vk_buf_addr(m->rs), vk_buf_addr(m->score),
                         vk_buf_addr(y->lssm_a), vk_buf_addr(y->ldtb), vk_buf_addr(y->lnorm),
                         pos_addr, slot_addr, (uint32_t)rows, (uint32_t)m->nkh, (uint32_t)m->nv,
                         (uint32_t)y->li, (uint32_t)m->n_lin, (uint32_t)(m->q35 == 2),
                         (uint32_t)(m->q4 != NULL), m->cfg->rms_norm_eps };
        vk_dispatch(m->vk, m->p_q35_delta, &pd, (uint32_t)m->nv, 1, 1);
        vk_barrier(m->vk);
    }
    return vk_submit_wait(m->vk);
}

int vk_model_seq_settle(VkModel *m, int slot, int keep) {
    if (!m || !m->q35 || slot < 0 || slot >= m->n_slots) return -1;
    const int n = m->rb_n[slot];
    m->rb_n[slot] = 0;
    if (n <= 0 || keep >= n) return 0;   /* nothing armed, or every draft kept */
    /* A step that took no snapshot of the slot (plan_rb found its drafts elsewhere) has
     * nothing to replay from. */
    if (!m->rb_snapped[slot]) return -1;
    m->rb_snapped[slot] = 0;
    if (keep < 0) keep = 0;
    /* The slot's rows before its drafts (its decode row) and the kept drafts. */
    return q35_rb_replay(m, slot, m->rb_p0[slot] - m->rb_pos[slot] + keep);
}

/* After a step's end: tap_host's regions side by side in tap_rows. */
static void taps_gather(VkModel *m) {
    const float *src = (const float *)vk_buf_map(m->tap_host);
    const size_t R = (size_t)m->max_rows;
    size_t at = 0, col = 0;
    for (int j = 0; j < m->n_tap; j++) {
        const size_t w = m->tap[j] == DV_TAP_HC_OUT ? (size_t)m->wide : (size_t)m->dim;
        for (int r = 0; r < m->tap_n; r++)
            memcpy(m->tap_rows + (size_t)r * m->tap_w + col, src + at + (size_t)r * w, w * 4);
        at += R * w;
        col += w;
    }
}

int vk_model_set_taps(VkModel *m, const int *tap, int n) {
    if (!m || m->pending_fd || n < 0 || n > DFLASH_MAX_TAPS || (n && !tap)) return -1;
    if (m->tap_host) vk_buf_free(m->vk, m->tap_host);
    free(m->tap_rows);
    m->tap_host = NULL;
    m->tap_rows = NULL;
    m->n_tap = m->tap_w = m->tap_n = m->taps_ok = 0;
    if (n == 0) return 0;
    if (m->host) return -1;   /* the MoE split's segments: not yet */
    int w = 0;
    for (int j = 0; j < n; j++) {
        const int t = tap[j];
        if (t >= 0 ? t < m->l0 || t >= m->l0 + m->n_layers
                   : !m->last || (t == DV_TAP_HC_OUT ? !m->q4 : t != DV_TAP_NORM_OUT || m->q4))
            return -1;
        w += t == DV_TAP_HC_OUT ? m->wide : m->dim;
    }
    const size_t bytes = (size_t)m->max_rows * (size_t)w * 4;
    m->tap_host = vk_buf_new(m->vk, bytes, VK_BUF_READBACK);
    m->tap_rows = (float *)malloc(bytes);
    if (!m->tap_host || !m->tap_rows) {
        if (m->tap_host) vk_buf_free(m->vk, m->tap_host);
        free(m->tap_rows);
        m->tap_host = NULL;
        m->tap_rows = NULL;
        return -1;
    }
    memcpy(m->tap, tap, (size_t)n * sizeof(int));
    m->n_tap = n;
    m->tap_w = w;
    m->gen = vk_model_gen_next();   /* recordings kept before the taps lack them (step_key) */
    return 0;
}

const float *vk_model_end_taps(const VkModel *m) {
    return m && m->taps_ok ? m->tap_rows : NULL;
}

float *vk_model_forward_end_view(VkModel *m) {
    if (!m) return NULL;
    int failed = m->pending_fd && vk_submit_collect(m->vk) != 0;
    m->pending_fd = 0;
    m->end_failed = failed;
    m->taps_ok = !failed && m->n_tap > 0 && m->tap_n > 0;
    if (m->taps_ok) taps_gather(m);
    float *l = m->pending_nw <= 0 || failed ? NULL
             : (float *)vk_buf_map(m->last ? m->logits_host : m->hidden_host);
    m->pending_nw = 0;
    return l;
}

int vk_model_step_failed(const VkModel *m) { return !m || m->end_failed; }

double vk_model_submit_budget(const VkModel *m) { return m ? m->submit_fmas : 0; }

void vk_model_set_submit_budget(VkModel *m, double fmas) {
    if (m) m->submit_fmas = fmas > 0 ? fmas : 0;
}

int vk_model_forward_end(VkModel *m, float *logits) {
    if (!m) return -1;
    int failed = m->pending_fd && vk_submit_collect(m->vk) != 0;
    m->pending_fd = 0;
    m->taps_ok = !failed && m->n_tap > 0 && m->tap_n > 0;
    if (m->taps_ok) taps_gather(m);
    if (failed) {
        m->pending_nw = 0;
        return -1;
    }
    if (m->pending_nw > 0 && logits)
        memcpy(logits, vk_buf_map(m->last ? m->logits_host : m->hidden_host),
               (size_t)m->pending_nw * (m->last ? m->vocab : m->dim) * sizeof(float));
    m->pending_nw = 0;
    return 0;
}

/* ── KV by position (DvBackendOps kv_read / kv_write, ABI DV_ABI_KV_IO) ──
 * The canonical layout (backend.h DvKvIo): per position, per layer, K then
 * V, each [nk][hd] in the cache's type, Q8 as an f16 scale then 32 codes
 * per 32 elements. The device keeps per (slot, layer, head) V as
 * [pos][hd] and K as [hd / 4][pos][4] (kv_store.comp), Q8 with its scales
 * apart (K's [hd / 32][pos], V's [pos][hd / 32]). kv_io moves only the
 * positions asked for: in each head, V's codes and scales are one run each,
 * K's one run per 4 dims and per scale block; every head's runs of one
 * buffer go down or up together, one submit per staging buffer's worth
 * (vk_runs_io). On the host each head's runs lie packed as a region of
 * p1 - p0 positions in the device's order, which kv_row_copy reorders.
 * (Review w8-api8c-3 F8: copying each head's whole max_seq region made a
 * checkpoint cost n_layers x nk x 2 submits of max_seq positions, 0.4 to
 * 1.5 GiB for SmolLM2-1.7B at 2k to 8k context, whatever the prompt.) */

/* Bytes of one element of the cache's type (Q8: its code). */
static size_t kv_code_bytes(int kvt) { return kvt == VK_KV_F32 ? 4 : kvt == VK_KV_F16 ? 2 : 1; }

/* The element offset of K's (d, pos) in a head's region of seq positions
 * ([hd / 4][seq][4]). */
static size_t k_at(int seq, int d, int pos) {
    return ((size_t)(d / 4) * (size_t)seq + (size_t)pos) * 4u + (size_t)(d % 4);
}

/* Head h of layer l in block blk: the element offset in kc / vc of its VK_KV_BS positions
 * (common.glsl kv_head_base). */
static size_t head_base(const VkModel *m, int blk, int l, int h) {
    const Layer *y = &m->L[l];
    return ((size_t)blk * (size_t)m->pos_elems + (size_t)y->kv_ofs + (size_t)h * (size_t)y->hd) *
           VK_KV_BS;
}

/* The canonical bytes of n elements of the cache's type. */
static size_t kv_row_bytes(const VkModel *m, size_t n) {
    return m->kvt == VK_KV_Q8 ? n / 32u * 34u : n * kv_code_bytes(m->kvt);
}

int vk_model_kv_info(const VkModel *m, int *type, size_t *bytes_per_pos) {
    /* Qwen3.5's and LFM2's state is not a per-position quantity: no checkpoint of it. MLA's one row
     * (K = V) has no export form yet. A paged model's slots name no KV. */
    if (!m || m->q35 || m->n_sc || m->mla || m->paged) return -1;
    *type = m->kvt;
    *bytes_per_pos = 2u * kv_row_bytes(m, (size_t)m->pos_elems);
    return 0;
}

/* One head's packed region on the host: K or V of seq positions, its codes
 * and (Q8) scales in the device's order. */
typedef struct {
    unsigned char *reg;
    uint16_t      *sc;
    int            seq;
    int            is_k;
    int            hd;              /* the layer's head width */
} KvHead;

/* Copies one canonical row (hd elements of the head at position pos of
 * its region) between the region and the canonical buffer: to out when
 * out is set, else from in. */
static void kv_row_copy(const VkModel *m, const KvHead *r, int pos, unsigned char *out,
                        const unsigned char *in) {
    const size_t es = kv_code_bytes(m->kvt), seq = (size_t)r->seq;
    const int hd = r->hd, is_k = r->is_k;
    unsigned char *reg = r->reg;
    if (m->kvt != VK_KV_Q8) {
        for (int d = 0; d < hd; d++) {
            size_t at = is_k ? k_at(r->seq, d, pos) : (size_t)pos * (size_t)hd + (size_t)d;
            if (out) memcpy(out + (size_t)d * es, reg + at * es, es);
            else memcpy(reg + at * es, in + (size_t)d * es, es);
        }
        return;
    }
    /* Q8 words hold four codes: K's word (8b + g) of a head at (8b + g) x
     * seq + pos, V's at pos x hd / 4 + 8b + g; scales K (b, pos) at b x
     * seq + pos, V at pos x hd / 32 + b. */
    for (int b = 0; b < hd / 32; b++) {
        const size_t blk = (size_t)b * 34u;
        size_t si = is_k ? (size_t)b * seq + (size_t)pos
                         : (size_t)pos * (size_t)(hd / 32) + (size_t)b;
        if (out) memcpy(out + blk, &r->sc[si], 2);
        else memcpy(&r->sc[si], in + blk, 2);
        for (int g = 0; g < 8; g++) {
            size_t w = is_k ? ((size_t)(8 * b + g)) * seq + (size_t)pos
                            : (size_t)pos * (size_t)(hd / 4) + (size_t)(8 * b + g);
            if (out) memcpy(out + blk + 2 + 4 * g, reg + 4 * w, 4);
            else memcpy(reg + 4 * w, in + blk + 2 + 4 * g, 4);
        }
    }
}

/* The runs of positions [p0, p1) of slot sl in one of the device's four KV
 * buffers, every (layer, head) in order, into runs: K's codes (what 0),
 * V's (1), K's scales (2), V's (3). Returns how many. The host side holds
 * them packed in that order: each head's K codes as [hd / 4][n][4], V's
 * as [n][hd], K's scales as [hd / 32][n], V's as [n][hd / 32]. */
static size_t kv_runs(const VkModel *m, int what, int sl, int p0, int p1, VkRun *runs) {
    const size_t es = kv_code_bytes(m->kvt), bs = VK_KV_BS;
    size_t c = 0;
    for (int l = 0; l < m->n_layers; l++)
        for (int h = 0; m->L[l].kvd > 0 && h < m->L[l].nk; h++) {   /* kvd 0: no KV */
            const size_t hd = (size_t)m->L[l].hd;
            /* K's codes and scales: per group, the positions of each block in turn (the
             * host keeps them consecutive); V's: each block's positions, all dims. */
            const size_t groups = what == 0 ? hd / 4 : what == 2 ? hd / 32 : 1;
            for (size_t g = 0; g < groups; g++)
                for (int a = p0; a < p1;) {
                    const int blk = sl * m->max_blocks + a / VK_KV_BS, q = a % VK_KV_BS;
                    const int b = p1 - a < VK_KV_BS - q ? p1 : a + (VK_KV_BS - q);
                    /* The block's buffer (kv_split) and its head's place there. */
                    runs[c].buf = kv_buf_at(m, what, blk / m->kv_spb);
                    const size_t n = (size_t)(b - a);
                    const size_t base = head_base(m, blk % m->kv_spb, l, h);
                    /* In elements; the head's scales start at base / 16 bytes. */
                    if (what == 0) {
                        runs[c].off = (base + (g * bs + (size_t)q) * 4u) * es;
                        runs[c].bytes = n * 4u * es;
                    } else if (what == 1) {
                        runs[c].off = (base + (size_t)q * hd) * es;
                        runs[c].bytes = n * hd * es;
                    } else if (what == 2) {
                        runs[c].off = base / 16u + (g * bs + (size_t)q) * 2u;
                        runs[c].bytes = n * 2u;
                    } else {
                        runs[c].off = base / 16u + (size_t)q * (hd / 32) * 2u;
                        runs[c].bytes = n * (hd / 32) * 2u;
                    }
                    c++;
                    a = b;
                }
        }
    return c;
}

/* With per-layer shapes (Gemma 4) the heads and width are the widest layer's; the
 * canonical layout keeps each layer's own (vk_model.h). */
int vk_model_qsa_sel(VkModel *m, int rows, int *sel, int *nsel, int *stride) {
    if (!m || m->qsa_layers == 0 || rows < 1 || rows > m->max_rows) return -1;
    *stride = m->qsa_stride;
    if (vk_download(m->vk, m->qsa_nsel, 0, nsel, (size_t)rows * 4) != 0 ||
        vk_download(m->vk, m->qsa_sel, 0, sel, (size_t)rows * m->qsa_stride * 4) != 0)
        return -1;
    return 0;
}

int vk_model_kv_shape(const VkModel *m, int *l0, int *l1, int *n_kv_heads, int *head_dim) {
    if (!m) return -1;
    *l0 = m->l0;
    *l1 = m->l0 + m->n_layers;
    *n_kv_heads = m->nk;
    *head_dim = m->hd;
    return 0;
}

/* Both directions: into out (device to host), or from in. A write sends
 * only [p0, p1): the runs hold no other position. */
static int kv_io(VkModel *m, int slot, int p0, int p1, unsigned char *out,
                 const unsigned char *in) {
    int type;
    size_t bpp;
    /* A paged model's slots name no KV (the host's tables do). */
    if (m->paged || vk_model_kv_info(m, &type, &bpp) != 0 || slot < 0 || slot >= m->n_slots ||
        p0 < 0 || p1 <= p0 || p1 > m->max_seq || (!out && !in))
        return -1;
    /* Step 1: the packed regions, every head's in order (each layer's heads of its own
     * width), and the runs. */
    const int n = p1 - p0, q8 = m->kvt == VK_KV_Q8;
    const size_t heads = (size_t)m->n_layers * (size_t)m->nk, hd = (size_t)m->hd;
    const size_t elems = (size_t)n * (size_t)m->pos_elems, es = kv_code_bytes(m->kvt);
    unsigned char *kc = (unsigned char *)malloc(elems * es);
    unsigned char *vc = (unsigned char *)malloc(elems * es);
    uint16_t *ks = q8 ? (uint16_t *)malloc(elems / 32u * 2u) : NULL;
    uint16_t *vs = q8 ? (uint16_t *)malloc(elems / 32u * 2u) : NULL;
    /* kv_runs: a run per head, group and block the positions touch. */
    const size_t pieces = (size_t)((p1 - 1) / VK_KV_BS - p0 / VK_KV_BS + 1);
    VkRun *runs = (VkRun *)malloc(heads * (hd / 4 > 0 ? hd / 4 : 1) * pieces * sizeof(VkRun));
    int rc = kc && vc && runs && (!q8 || (ks && vs)) ? 0 : -1;
    VkBuf *buf[4] = { m->kc, m->vc, m->kcs, m->vcs };   /* the runs name their own */
    void *host[4] = { kc, vc, ks, vs };
    /* Step 2: a read brings the runs down. */
    for (int w = 0; out && rc == 0 && w < (q8 ? 4 : 2); w++)
        rc = vk_runs_io(m->vk, buf[w], runs, kv_runs(m, w, slot, p0, p1, runs), host[w], 0);
    /* Step 3: each canonical row from or to its head's packed region. A position holds
     * each layer's K then V (kv_row_bytes of its heads x width); reg counts the elements
     * of the regions before this head. */
    size_t reg = 0, lay = 0;
    for (int l = 0; rc == 0 && l < m->n_layers; l++) {
        const Layer *y = &m->L[l];
        if (y->kvd == 0) continue;   /* a layer that reads another's KV */
        const size_t row = kv_row_bytes(m, (size_t)y->hd), half = (size_t)y->nk * row;
        for (int h = 0; h < y->nk; h++) {
            for (int is_k = 1; is_k >= 0; is_k--) {
                KvHead r = { (is_k ? kc : vc) + reg * es,
                             q8 ? (is_k ? ks : vs) + reg / 32u : NULL, n, is_k, y->hd };
                for (int pos = 0; pos < n; pos++) {
                    const size_t at = (size_t)pos * bpp + lay + (is_k ? 0 : half) +
                                      (size_t)h * row;
                    kv_row_copy(m, &r, pos, out ? out + at : NULL, in ? in + at : NULL);
                }
            }
            reg += (size_t)n * (size_t)y->hd;
        }
        lay += 2u * half;
    }
    /* Step 4: a write sends them up. */
    for (int w = 0; in && rc == 0 && w < (q8 ? 4 : 2); w++)
        rc = vk_runs_io(m->vk, buf[w], runs, kv_runs(m, w, slot, p0, p1, runs), host[w], 1);
    free(runs);
    free(kc);
    free(vc);
    free(ks);
    free(vs);
    return rc;
}

int vk_model_kv_read(VkModel *m, int slot, int p0, int p1, void *dst) {
    if (!m || m->q35 || m->n_sc || m->mla) return -1;
    return kv_io(m, slot, p0, p1, (unsigned char *)dst, NULL);
}

int vk_model_kv_write(VkModel *m, int slot, int p0, int p1, const void *src) {
    if (!m || m->q35 || m->n_sc || m->mla) return -1;
    return kv_io(m, slot, p0, p1, NULL, (const unsigned char *)src);
}
