# Design: Nemotron-H on the GPU (row 5-295; ROADMAP 5.2)

Written 2026-12-24 as a design only (no code), on master 7ebdf34ed, after LFM2 dense went onto
Vulkan and CUDA (row 5-271). Nemotron-H (`nemotron_h_moe`) is the most-downloaded family the GPU
modules still refuse; `vk_model_supported` and `cu_model_supported` refuse it at
`mc->is_nemotron_h` unless `MoEConfig.sconv_layers` marks it LFM2.

## The model

Nemotron-3.5-Bolt-74B-A9B (the one file davros runs, `/scratch/davros/nemotron` on werk, 22.0 GB):
88 layers of three kinds by the per-layer arrays, as `transformer/nemotron_h.h` reads them.

| kind | layers | what runs | weights |
|---|---|---|---|
| Mamba-2 (`NEMO_MAMBA`) | 40 | `[z, xBC, dt] = in_proj xn`, causal depthwise conv (4 taps) + SiLU on xBC, the SSD scan per head, gated grouped RMSNorm, `out_proj` | ssm_in / ssm_out NVFP4 with an F32 tensor scale; conv taps, conv bias, dt bias, A, D and the group norm F32 |
| attention (`NEMO_ATTN`) | 8 | 32 query heads of 128 over 2 KV heads, no RoPE (`rope.scaling.finetuned` false), no QK norm | Q8_0 |
| latent MoE (`NEMO_MOE`) | 40 | sigmoid router over 240 to 496 experts (top 9, a selection bias, renormalized, scale 5), `lat = latent_down xn` (4096 to 1024), each expert `down(relu2(up lat))` in the latent space, `latent_up` back to 4096, plus a shared expert `down_sh(relu2(up_sh xn))` | experts and shared expert IQ2_XXS; latent projections Q8_0; router F32 |

d_inner 8192, d_state 128, 8 groups, 128 heads of 64, conv over 8192 + 2 x 8 x 128 = 10240
channels; embedding and head Q8_0, 131072 tokens. By bytes: the routed experts are 17.1 GB of
the 22.0 (IQ2_XXS at 2.06 bits), the Mamba projections 2.5 GB (NVFP4 at 4.5 bits), everything
else under 2.5 GB.

## Where LFM2 leaves the GPU modules

Row 5-271 built most of what a hybrid stack needs on both devices, so this design reuses it:

- The loader fills the standard per-layer arrays from the hybrid stack's layers as zero-copy
  views (`lfm2_layer_views`), so the GPU's attention, FFN and KV code take an LFM2 attention
  layer as any other. Nemotron-H's attention layers fit the same views (Q8_0 wq .. wo, no norms
  beyond `attn_norm`, no RoPE).
- `MoEConfig.sconv_layers` tells the modules which layers hold no KV before they see the
  weights (`kv_bytes_per_pos` has none). Nemotron-H needs the same, with a second mask for the
  latent-MoE layers (no mixer, an FFN only); a single `uint64_t` does not hold 88 layers, so the
  masks become a per-layer kind array in `MoEConfig` (or a small fixed array of 128 bits each,
  which keeps `MoEConfig` a plain value type that the modules can copy).
- A per-slot recurrent state beside the KV: Vulkan's `scs` and CUDA's `scs` hold LFM2's conv
  history per slot and per conv layer; Qwen3.5's `cs` and `rs` hold a conv history and a 128 x
  128 state per v-head. Mamba-2's state is the same two pieces, a conv history of (d_conv - 1)
  x 10240 floats and an SSD state of 128 heads x 64 x 128 floats, per layer and slot: 40 layers
  x (30720 + 1048576) x 4 bytes = 172 MB a slot. That bounds `--parallel` on a 24 GB card (four
  slots take 0.69 GB beside 22 GB of weights) and must enter `vk_model_fixed_bytes` and
  `cu_model_fixed_bytes` per slot, as Qwen3.5's does.
- The causal conv: `q35_conv.comp` and `cu_q35_conv` take a conv of up to 8 taps over a row's
  channels with per-slot history; LFM2 added a gated mode. Mamba-2's conv is the plain mode
  plus a per-channel bias before the SiLU, a one-line addition (a bias pointer, 0 for none).

## What is new

### NVFP4 projections (in_proj, out_proj)

Neither module reads NVFP4. Two options:

1. Convert to Q8_0 at upload (the path every unsupported dense type takes, `vk_to_q8_0`,
   `dv_to_q8_0`). in_proj (4096 x 18560) and out_proj (8192 x 4096) of 40 layers grow from 2.5
   GB to 4.7 GB; with 17.1 GB of experts that is 24.4 GB, past the RTX PRO 4000's 24 GB with no
   room for KV, scratch or the head. It also changes the bits: an E2M1 x UE4M3 weight held as
   Q8_0 rounds once more (8-bit codes with an F16 scale per 32), so the KL against llama.cpp's
   CPU base moves.
2. NVFP4 kept native: a GEMV and a prompt GEMM over 36-byte blocks of 64 weights (four UE4M3
   scales, 32 bytes of nibbles; `math/matmul_nvfp4.h` has the CPU's layout and the E2M1 table),
   and the tensor's F32 scale on the output. The CUDA kernel is `cu_gemv`'s Q4_K shape with a
   16-entry table lookup in place of the 4-bit unpack; Vulkan's is `matvec_kq`'s with the same
   change. Prompt steps: dequantize to F16 into the tile, as `matmul_kq_cm` does for K-quants.

Option 2 is the one that fits: the model only fits a 24 GB card with its weights as they are.
It is also what llama.cpp does (its CUDA and Vulkan backends read NVFP4 natively).

### The SSD scan

Per head h (group g = h / 16), per row t, with dt_h = softplus(dt[h] + dt_b[h]) and dA =
exp(dt_h A[h]): `S_h = S_h dA + (dt_h x_h) B_g^T`, `y_h = S_h C_g + D[h] x_h`. S_h is 64 x 128
floats. This is the Gated DeltaNet's recurrence without the delta rule's read-before-write
(Qwen3.5's `q35_delta` reads `S k` before the update), so the kernel is simpler:

- A workgroup (block) per head and slot, a thread per column of the head's 128-wide state (S's
  64 rows in registers, 64 floats a thread), the step's rows of that slot in order, as
  `cu_q35_delta`'s layout and its row-order rule (rows of a slot together, `ord` on CUDA).
- y needs a reduction over the 128 columns per row of x (64 outputs a row): a shared-memory
  tree per row, or each thread holding S transposed (a row of 128 per thread, 64 threads a
  head) so that y_h[i] = sum_j S[i][j] C[j] stays in one thread and the update is a rank-1
  outer product each thread does for its row. The second avoids the reduction; it reads B and
  C (128 floats each) from shared memory, which every thread of the head shares.
- Prompt chunks: the row scan is correct for any length; CUDA's chunked form (row 5-276,
  `q35_chunk`) cut Qwen3.5's long-prompt time by 1.08 to 1.9x there and is a later step here.
- Then `y = SiLU(z) y` and the RMSNorm over each of the 8 groups of 1024 (times ssm_norm), a
  workgroup per row: a new small kernel, or `rms_norm` over a [rows x 8][1024] view.

### The latent MoE

The experts are the existing routed-expert path with three differences:

1. The experts' input is `lat` (1024), not the row (4096), and their output goes through
   `latent_up` before the residual: two dense Q8_0 GEMVs around `record_moe`.
2. The experts are non-gated: `down(relu2(up lat))`, one up projection, no gate. Both modules'
   expert kernels assume gate and up (SwiGLU or GeGLU), and the dense paths refuse a gateless
   FFN outright (`vk_model.c` and `cu_model.c` return "a gateless FFN (Phi-2) is not on the GPU
   path yet"). The sort, the routing and the combine stay; the expert GEMM runs once for up
   instead of twice. The activation needs a new mode: `silu_mul.comp` and CUDA's `silu_mul`
   kernel always multiply by u (act 0 SiLU, 1 ReLU², 2 GeLU-tanh, 3 GPT-OSS's clamped SwiGLU),
   so ReLU² on one input is a new mode (a `u` address of 0 meaning no multiply, say).
3. IQ2_XXS experts. Neither module's expert path reads IQ2_XXS (its dense path converts it to
   Q8_0 at upload). Converting the 17.1 GB of experts to Q8_0 would take 70 GB: they must stay
   native. llama.cpp's IQ2_XXS dot (a grid lookup of 8-byte codewords, `iq2xxs_grid` and
   `ksigns_iq2xs`) runs on both GPU APIs; the expert GEMV and the expert prompt GEMM need it.

The router is the existing sigmoid router with a selection bias (DeepSeek-V3's, row 5-10), top
9, renormalized, scale 5: `moe_router_select` on the CPU, `moe_route.comp` and CUDA's router
kernel already take these options, up to 512 experts and top 16 (`CU_MOE_MAXE`, `CU_MOE_MAXK`,
Vulkan's `MOE_MAXE` and `MOE_MAXK`), so 240 to 496 experts at top 9 need no change there.

The shared expert is a dense non-gated ReLU² FFN on xn (5376 wide, IQ2_XXS): the shared-expert
path (Qwen2-MoE, row 5-232) with the same non-gated change, its weights converted to Q8_0 at
upload (0.46 GB to 1.9 GB, which the card has not got either) or IQ2_XXS native on the dense
GEMV as well.

## What does not fit, and the MoE split

22 GB of weights on a 24 GB card leaves under 2 GB for the head's F16 copy (1.07 GB at 131072 x
4096; keep it Q8_0: 0.57 GB), the KV of 8 attention layers (2 KV heads x 128 x 2 x 2 bytes x 8
layers = 8 KB a position: 2048 positions x 4 slots = 67 MB) and the per-slot Mamba state (172 MB
a slot). It fits with one to four slots; the 74B model on a smaller card needs the MoE split
(`--cpu-moe`: the routed experts on the host, every Mamba, attention, latent and shared weight
on the GPU, 4.9 GB). The split's host FFN (`engine/host_ffn.c`) runs gate/up/down experts; a
latent MoE layer hands it the latent row and takes the expert sum back before `latent_up`, so
`DvHostFfn` needs a latent mode or the host runs the whole latent FFN (latent_down, experts,
latent_up, shared expert) on the CPU from the mmap, which is simpler and moves 8 KB a row each
way.

The CPU/GPU layer split stays refused for Nemotron-H as for LFM2 and Qwen3.5 (the CPU's parts
hold no recurrent state; that is its own cross-family row).

## Order of work (one commit per device step, each with its tests)

1. Loader and masks: Nemotron-H's attention layers into the standard views (as
   `lfm2_layer_views`), the per-layer kind array in `MoEConfig`, `kv_bytes_per_pos` and the
   modules' `part_shape` counting the 8 attention layers only. CPU bits unchanged (greedy and
   kl --save, as row 5-271 showed for LFM2).
2. A tiny fixture (`tools/mktiny_nemotron.py`): 6 layers (Mamba-2, MoE, attention, Mamba-2,
   MoE, Mamba-2), d_inner 512, d_state 128, 2 groups, 8 heads, 16 experts top 2 with a
   selection bias, latent 128, NVFP4 Mamba projections and IQ2_XXS experts (gguf-py writes
   both), Q8_0 elsewhere; `DAVROS_TEST_NEMOTRON_MODEL` and the `model_fork` child in
   test_vk_model and test_cu_model.
3. NVFP4 on CUDA: GEMV, prompt GEMM, the tensor scale; test_cu_ops against the CPU's
   `matmul_nvfp4` bit for bit on F32 activations, and the 8-bit activation form against
   `ggml_vec_dot_nvfp4_q8_0`'s.
4. The Mamba-2 mixer on CUDA: conv with bias (the plain `cu_q35_conv` + bias), the SSD scan
   kernel, the gated group norm; per-slot state in the arena, `fixed_bytes` per slot,
   test_cu_ops against `mamba2_forward_runs` on random weights (rows of several slots, a
   chunked prompt, a slot at position 0), the tiny's whole-model parts.
5. The latent MoE on CUDA: non-gated experts, IQ2_XXS expert GEMV and GEMM, latent_down and
   latent_up around them, the shared expert; test_cu_ops for the IQ2_XXS expert kernels
   against `moe_experts_forward_rows`.
6. The same three steps on Vulkan (NVFP4 matvec/matmul, `q35_conv.comp` with bias, an
   `ssd_scan.comp`, the group norm, the latent MoE with IQ2_XXS experts).
7. The real model on thor (RTX PRO 4000, 24 GB): greedy = CPU on 3 chat prompts per device, KL
   40 x 512 chat-wrapped against llama.cpp's CPU base beside llama.cpp's own CUDA and Vulkan
   KL, TPOT/TTFT against llama.cpp at an identical config (c1/c4, `--parallel 4`, which the
   per-slot state allows), whole and as the MoE split.

Steps 3 to 5 are each about the size of row 5-300 (Q5_K experts on CUDA); step 6 about LFM2's
Vulkan step plus the IQ2_XXS and NVFP4 kernels. A first READY can be steps 1 to 5 (CUDA whole
and the split), with Vulkan after.

## Risks

- IQ2_XXS on the GPU is the bulk of the work and of the time: 17 of the 22 GB, read at every
  step. llama.cpp's CUDA IQ2_XXS mmvq reaches about 60% of the card's bandwidth; a first version
  here will be slower, and the decode TPOT target (llama.cpp's) depends on it.
- The SSD scan's state is 0.5 MB a head and slot at F32 (64 x 128 x 128 heads x 4 bytes = 4 MB
  a layer and slot): a decode step reads and writes 40 x 4 MB = 168 MB a slot, which at 672 GB/s
  is 0.25 ms a slot, beside about 4 GB of weights a token (6 ms). Keeping the state in F32 is
  what the CPU does; an F16 state would halve the traffic and change bits (KL).
- Speculative decoding needs an undo of rejected draft rows for the Mamba state (Qwen3.5's
  `seq_arm` / `seq_settle` keep a snapshot of the state and replay the kept rows); without it a
  Nemotron-H part drafts nothing, as LFM2 drafts nothing today.
- The expert count differs by layer (240, 304, 368, 432 and 496): both modules size the
  router's and the sort's scratch by one `MoEConfig.num_experts`, so a part must take the
  largest and each layer pass its own count to the router and the sort.
