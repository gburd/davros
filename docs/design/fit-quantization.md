# Fit-to-host quantization: design (ROADMAP 5.12)

Owner direction (2026-11-22): davros quantizes a model at load time to fit the host. A user
points davros at a model in high precision and says how much memory it may use (or lets davros
find out); davros picks a code for every tensor so the model fits with the least damage, writes
the result once, and serves it. The method comes from LookAtMyQuant (`~/src/lookatmyquant`, MIT,
Shin Megami Boson): measure how much each tensor hurts the output when compressed, then choose
codes with a multiple-choice knapsack under a size budget. Its best results use its own trellis
codes; davros adds those as CPU and GPU kernels. This is a required feature.

## What LookAtMyQuant does, and what of it davros takes

LookAtMyQuant is a Python/PyTorch research compiler:

1. **Measure** (`compiler.py measure`): quantize one item (a matrix, an embedding bucket, a KV
   layer) at one option, leave the rest exact, and record the KL divergence to the original
   model's next-token distribution on held-out windows. Every item at every option: 2,312
   measurements for SmolLM2-360M, about 50 minutes on an L40S. Options with only one width
   measured are predicted from the other matrices of the same role (KL ratio per code is
   nearly constant).
2. **Allocate** (`compiler.py allocate`, `knapsack()`): a target prices each option (stored
   bits; or bits read per decoded token for a laptop or server shape) and sets a budget; dynamic
   programming over a discretized cost picks one option per item for the least summed KL.
3. **Build** (`quantize.py`): quantize to the plan, one matrix at a time with cross-term
   targets so later matrices absorb earlier error, then score perplexity and KL.

Its codes: Lloyd-Max scalars (`lm4`..`lm8`), and bitshift **trellis codes** (`tr1`..`tr4`,
QTIP-style): a randomized Hadamard transform (RHT) of each matrix's input columns makes the
weights close to i.i.d. Gaussian; each row is then a path through a trellis of 2^12 states,
state `s_t = (s_{t-1} * 2^k + b_t) mod 2^12`, emitting `table[s_t]` times the row's scale; `k`
bits a weight. The tables are fixed per (L=12, k, seed) and fitted once on Gaussians
(`cache/codes/trellis_L12_k*_T256_s0_ema.pt`). The encoder is a Viterbi search per row.
`--trellis-rows` runs the path along rows so a decoder reads only its row. The packed format
`opgraph-packed-1` (`compiler_artifact.py`: `pack_trellis`, little-endian k-bit symbol
streams per row, column j's state is the 12 bits at bit (N-1-j)k) and the Metal kernels
(`runtime_mlx/fast_q35.py`: one gather a weight, or a wider table that yields 2-3 weights a
gather) and CUDA (`runtime_cuda/inkling`) runtimes decode it.

`gguf_compiler.py` is the same compiler restricted to llama.cpp's tensor types
(Q2_K..Q8_0, IQ3_XXS, IQ4_XS, BF16), measured on llama.cpp's own quantizations; its plans are
`llama-quantize --tensor-type` commands.

davros takes the method and the trellis format, in C, at load time:

| LookAtMyQuant | davros |
|---|---|
| KL per item, measured on a GPU over hours | a **sensitivity table**: read from a LookAtMyQuant measurement file when given; otherwise computed at load by davros (cheap proxy, below), cached |
| knapsack over options | the same knapsack in C (`src/quant/plan.c`), budget from the host |
| llama.cpp types or its own codes | davros's native types (Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q2_K, F16) **and** trellis tr1..tr4 |
| PyTorch quantizers | C quantizers: llama.cpp's reference K-quant quantizers ported, importance-weighted; a C Viterbi encoder for trellis |
| packed file read by its runtimes | a GGUF with new tensor types for trellis rows, read by davros's CPU, Vulkan and CUDA kernels; also davros reads `opgraph-packed-1` files directly |

## The mode

```
davros --model Qwen3-8B/            # a safetensors directory, BF16
       --fit auto                   # or --fit 6GB, --fit-target disk|ram|vram
       --fit-cache ~/.cache/davros/fit
       --fit-sens results.json      # optional: a LookAtMyQuant measurement file
       --fit-codes kquant|trellis|all
```

1. **Source.** The highest-precision weights available: safetensors (BF16/F16/F32) with
   `config.json` and the tokenizer files (ROADMAP 5.10), or a BF16/F16/F32 GGUF. A quantized
   source is accepted only with a warning (requantizing compounds error) and only toward
   larger or equal types unless `--fit-allow-requant`.
2. **Budget.** `--fit auto` asks the placement code for what the run needs besides weights (KV
   for `--ctx-size` x `--parallel`, scratch, the compute buffers per device) and takes the rest
   of the device's free memory, less a margin; with several devices, per device (the plan
   prices each tensor on the device placement puts it on). `--fit 6GB` is an absolute budget.
   `--fit-target` picks what the budget counts (disk = stored bytes; ram/vram = resident).
3. **Sensitivity.** In order of preference:
   a. a LookAtMyQuant measurement file (`--fit-sens`), mapped from HF names to GGUF names;
   b. davros's own measurement, `davros --fit-measure` (an offline command, minutes to hours):
      KL to the source on a calibration text per item and option, LookAtMyQuant's protocol, on
      the CPU or GPU, cached next to the source;
   c. at load, a proxy computed in seconds to minutes: per tensor and option, the
      reconstruction error weighted by an importance vector (the mean squared activation of
      each input column on a short built-in calibration text, llama.cpp's imatrix), scaled by
      a per-role prior fitted once from LookAtMyQuant's published measurements
      (`results/batch/*.json`: KL per role and code for SmolLM2, Gemma, Qwen3.5). The proxy is
      labelled as such in the log and `/v1/config`.
4. **Plan.** The knapsack over every tensor's options, minimizing summed sensitivity within the
   budget. Embeddings and the output head, norms and small tensors have floors (F16 or Q8_0).
5. **Quantize.** Every tensor to its option, multithreaded on the SIMD pool (trellis Viterbi is
   the slow part: measure it; the GPU encodes if present).
6. **Cache.** Write the result as a GGUF into `--fit-cache`, named by a hash of the source's
   identity (file hashes, or size + mtime + header for speed, verified by hash when written),
   the plan, the davros quantizer version and the codebooks; the next start with the same
   source and budget loads it directly. The plan is embedded as metadata so `davros --fit-show`
   prints it.
7. **Serve** the cached GGUF as any other.

## Trellis codes in davros

- **Format.** New GGUF tensor types in davros's private range (documented, rejected by other
  readers): `DV_TR{1,2,3,4}` = k bits a weight, rows of N columns packed as LookAtMyQuant's
  `pack_trellis`; per row an F16 or F32 scale; per matrix the RHT seed (input-column signs) and a
  table id (the codebook is part of davros, like K-quant grids, keyed by L, k, seed, fit).
  Bit-exact with `opgraph-packed-1` so its files convert without re-encoding.
- **Decode.** `y = W x` with `W = diag(scale) T(states) H S` where H S is the RHT of the input:
  rotate x once per matrix (a fast Walsh-Hadamard, O(n log n), plus the Paley factor for
  non-power-of-two widths), then a trellis GEMV: per row, walk the bit stream, `state = ((state
  << k) | next_k_bits) & 4095`, accumulate `table[state] * x'[j]`. LookAtMyQuant's trick: a
  table indexed by `12 + (g-1)k` stream bits returns g weights a gather (k=1: 3, k=2,3: 2).
- **CPU kernels**: scalar reference; AVX2 (gathers from a 4096-entry F16/F32 table, or the
  wider multi-weight table in L2), AVX-512, NEON; batched rows (prefill) dequantize a row block
  to F16/Q8_0 tiles and use the existing GEMMs.
- **GPU kernels**: Vulkan (table in shared memory, one subgroup per row block) and CUDA
  (table in shared memory or constant cache; port of `runtime_cuda/inkling/gemv.py`'s design),
  RHT as a kernel; prefill through dequantize-to-F16 tiles plus cooperative matrix / cuBLAS.
- **Encoder**: C Viterbi with the `(2^k, 2^(L-k))` predecessor trick from `opgraph/codes.py`;
  back-pointers `T x 2^(L-k)` bytes per row block; SIMD over states; multithreaded over rows;
  a GPU encoder (Vulkan/CUDA) when a GPU is present.
- **Tests**: decode against LookAtMyQuant's own Python reference on random matrices (bit-exact
  states and values); encode error equal to `opgraph/codes.py`'s Viterbi on the same input;
  perplexity of a SmolLM2/Qwen model at tr2/tr3/tr4 against LookAtMyQuant's published runs.

## Work, in order (each a worker with a reviewer)

1. **Foundation (wave 3a)**: safetensors + `config.json` + HF tokenizer loading for the
   families davros runs (ROADMAP 5.10's first part); C quantizers for Q8_0, Q6_K, Q5_K, Q4_K,
   Q3_K, Q2_K (llama.cpp's reference algorithms, with importance weights); a requantize path
   (any source type -> any of these) with round-trip tests against llama.cpp's
   `llama-quantize` output (bit-exact where llama.cpp's algorithm is deterministic).
2. **Fit mode (wave 3b)**: budget from placement, the proxy sensitivity and the imatrix pass,
   the knapsack, the cache, `--fit*` flags, `/v1/config`, reading LookAtMyQuant measurement
   files. Measured: perplexity and KL against the source and against llama.cpp's stock mixes
   at equal size (Q4_K_M, Q3_K_M, Q2_K) on SmolLM2-1.7B, Qwen2.5-1.5B/7B, Llama-3.2-1B.
3. **Trellis codes (wave 3c, parallel with 3b once 3a's quantizer interface exists)**: the
   format, the C encoder, CPU kernels, then Vulkan and CUDA kernels; added to the fit mode's
   options; reading `opgraph-packed-1` files. Measured against Q-types at equal size, and decode
   speed against Q4_K/Q3_K on CPU and GPU.
4. **`--fit-measure`**: davros's own KL measurement, so the best plans do not need a GPU farm.

## Open questions (for the owner when they matter)

- Whether `--fit auto` should become the default when the source is high precision (it changes
  what a plain `--model` does).
- How much load time is acceptable for the first run (the cache makes later runs instant).
