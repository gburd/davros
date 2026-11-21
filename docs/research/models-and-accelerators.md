# davros: model coverage and accelerator backends

Status: research report, 2026-11-08. It changes no code. Items marked **UNVERIFIED** were not
checked against a primary source or by running code.

davros code is cited as `path:line` at commit `79f0f91`, before the rename (`7f5de79`) that made
the binary `davros` and `src/config/pz_config.c` `davros_config.c`; line numbers in other files
are unchanged or within a few lines. External sources are cited as `repo@commit:path:line` or as a URL. They were cloned or
fetched into `/scratch/davros/refs/` (specs and headers under `/scratch/davros/refs/specs/`):

| Short name | Source | Commit / version |
|---|---|---|
| llama.cpp | github.com/ggml-org/llama.cpp (shallow) | `7d7f028` (2026-11-08) |
| vLLM | github.com/vllm-project/vllm (shallow) | `83630ab` (2026-11-08) |
| level-zero | github.com/oneapi-src/level-zero (loader v1.35.0, spec v1.20.41) | `7fc3468` |
| linux | github.com/torvalds/linux (uapi headers, `drivers/dma-buf/sync_file.c`, `drivers/accel/ivpu/*`) | `fa4ad79` |
| Vulkan-Docs | github.com/KhronosGroup/Vulkan-Docs `chapters/synchronization.adoc`, `capabilities.adoc` | `fa30d4e` |
| OpenCL | KhronosGroup/OpenCL-Headers `CL/cl_ext.h`; OpenCL-Docs `api/opencl_runtime_layer.asciidoc` | `82f6031`; `fdffbd7` |
| HIP | github.com/ROCm/HIP `include/hip/hip_runtime_api.h` | `cfdae69` |
| IREE | github.com/iree-org/iree `runtime/src/iree/hal/semaphore.h`, `iree/async/primitive.h` | `9b906db` |
| ONNX Runtime | github.com/microsoft/onnxruntime `include/onnxruntime/core/session/*.h` | `3e68363` |
| OpenVINO | github.com/openvinotoolkit/openvino `src/bindings/c/include/openvino/c/*.h` | `f1d5558` |
| NPU driver | github.com/intel/linux-npu-driver; intel/level-zero-npu-extensions | `a7d2e50`; `2452755` |
| compute-runtime | github.com/intel/compute-runtime `level_zero/include/level_zero/*` | `9e866e5` |
| XDNA | github.com/amd/xdna-driver README | `2bc39e0` |
| LiteRT | github.com/google-ai-edge/LiteRT | `bf49eb6` |
| safetensors | github.com/huggingface/safetensors | `9f28a04` |
| transformers | github.com/huggingface/transformers (SigLIP) | `de35c2b` |
| whisper.cpp | github.com/ggml-org/whisper.cpp README | `f92e1e4` |
| libxtc | `/home/gburd/ws/libxtc` | `8946240` |
| libxtc-examples | `/home/gburd/ws/libxtc-examples` | `dbe7913` |
| CUDA docs | docs.nvidia.com/cuda/cuda-runtime-api (EXECUTION, EVENT, STREAM, EXTRES__INTEROP pages), docs.nvidia.com/cuda/eula | fetched 2026-11-08 |
| Apple docs | developer.apple.com documentation JSON for MTLSharedEvent, MTLSharedEventListener, addCompletedHandler, makeBuffer(bytesNoCopy:), MLComputeUnits, MLState, MLModel | fetched 2026-11-08 |

Three read-only probes were built under `/scratch/davros/refs/probe/`. They compile davros
sources directly from the tree and change nothing in it:

- `tokprobe.c` encodes llama.cpp's tokenizer test strings and compares the ids with llama.cpp's
  expected output.
- `tmplprobe.c` renders llama.cpp's chat-template corpus with davros's Jinja engine.
- `ct_dbg.cpp` is a copy of `chat_template.cpp` that prints the exception message.

Effort scale used below: **S** = under 1 engineer-week, **M** = 1 to 4 weeks, **L** = more than a month.

---

## 0. Summary

1. davros runs eight model families with measured or reference-checked output: SmolLM2
   (llama), Qwen2.5, dense Qwen3, Mamba-1, BitNet b1.58 I2_S, Falcon3-1.58bit, the Qwen3.5
   hybrid in PrismML Q2_0, and DeepSeek-V2-Lite (old GGUF layout). The docs say other
   "llama/mistral/gemma/phi" files "load but are untested". Reading the code shows that most of
   them either fail to load (Phi-3, Mixtral, new-format DeepSeek, Qwen3.5 in any quant other than
   Q2_0) or load and give wrong output without any error (Gemma, Mistral-Nemo-style
   `key_length != dim/n_heads`, every SentencePiece vocabulary).
2. Four correctness problems block wider model support no matter which backend comes next:
   - **SentencePiece/WordPiece tokenization is broken.** The llama-spm, phi-3 and bert-bge test
     vocabularies match llama.cpp on 1 of 46 strings.
   - **Unknown BPE pre-tokenizers fall back to the default one.** deepseek-llm, deepseek-v3,
     command-r, starcoder and qwen35 match on 41 to 45 of 46 or 50 strings.
   - **The Jinja engine fails on 29 of llama.cpp's 75 reference templates**, including gpt-oss,
     Gemma 4 and Kimi-K2.
   - **The vision encoder cannot reproduce SigLIP/CLIP.** It uses RMSNorm, drops biases and uses
     a gated SiLU FFN, and the extractor writes the gate weights as zeros.
3. For accelerator fences, libxtc's model in `xtc_accel.h` (each runtime hands over a pollable
   sync_file) holds in practice for **Vulkan** (`VK_KHR_external_fence_fd` SYNC_FD), **OpenCL
   with `cl_khr_external_semaphore_sync_fd`**, raw **DRM syncobj** devices (AMD XDNA), **IREE**
   exported timepoints and Android **LiteRT**. **CUDA, HIP, Level Zero (GPU and NPU), Metal,
   Core ML, OpenVINO and ONNX Runtime export no fd.** Their completion arrives as a host
   callback or a blocking wait. On Linux, a host callback that writes an `eventfd` turns these
   into a pollable fd without a waiter thread. On macOS, where `XTC_HAVE_ACCEL` is never
   defined, the FUTURE exec kind is the only route.
4. Proposed abstraction: a small C vtable per device. Each submit covers **a contiguous range of
   layers for a batch of rows**, which is the same unit davros already ships to remote workers
   in Phase 28 (`include/distributed/dist_plan.h`). Each layer is described by a static recipe
   of about 25 coarse ops instead of a general graph IR. Completion maps one-to-one onto
   `xtc_batch_exec_t` (SYNC / FENCE / FUTURE).
5. Proposed order:
   1. Fix the CPU correctness gaps and the static scratch buffers (davros is not reentrant
      today). S to M.
   2. Add the backend vtable and wrap the CPU path in it. M.
   3. **Vulkan** as the first GPU backend: portable, pollable fences on Mesa, CI on lavapipe, and
      runs on wixi's Arc iGPU (Lunar Lake). M to L.
   4. **Metal**. M to L.
   5. **CUDA**, with HIP built from the same sources. L.
   6. Intel NPU through **OpenVINO** as an experimental prefill or small-model backend on wixi.
      M to L.

   Defer Core ML/ANE, Hexagon, XDNA, ONNX Runtime and IREE.

---

## 1. Model support today, verified from code

### 1.1 Architecture dispatch

`config_from_gguf()` (`src/core/gguf_loader.c:194`) reads `<arch>.embedding_length`,
`block_count`, `attention.head_count`, `head_count_kv`, `feed_forward_length`,
`context_length`, `vocab_size`, `rope.freq_base`, `layer_norm_rms_epsilon` and the
`rope.scaling.*` keys for whatever `general.architecture` string the file carries. It never
rejects an unknown architecture. `weights_from_gguf()` (`gguf_loader.c:1290`) has four special
loaders and one generic loader:

| `general.architecture` | Loader | Attention path | FFN path |
|---|---|---|---|
| `deepseek2` | `weights_from_gguf_deepseek2` (`:623`) | `mla_attention.c` | dense first `leading_dense_block_count` layers, then routed + shared MoE |
| `mamba` | `weights_from_gguf_mamba` (`:1245`) | none (`mamba.c` block replaces attn+FFN, `forward.c:94-97`) | none |
| `qwen35` | `weights_from_gguf_qwen35` (`:941`) | `qwen35_attention.c` (Gated DeltaNet + gated full attention every `full_attention_interval`) | dense SwiGLU |
| `qwen3moe` | `weights_from_gguf_qwen3moe` (`:1105`) | `qwen3moe_attention.c` (GQA + QK-norm, own head_dim) | routed MoE, no shared experts |
| anything else | generic (`:1347-1694`) | `attention.c` GQA (or `qwen3moe_attention` when `qwen3` has `key_length != dim/n_heads`, `:411-421`, `:1356-1366`) | dense SwiGLU or ReLU² |

Behaviour of the generic loader:

- It loads `attn_norm`, `ffn_norm`, the optional `attn_q_norm`/`attn_k_norm`,
  `attn_q/k/v/output`, `ffn_gate/up/down`, optional Q/K/V biases (`:1584-1596`), optional BitNet
  sub-norms, `output_norm` and an untied or tied `output`.
- Any other tensor in the file is ignored without a warning.
- A missing required tensor fails the load (`LOAD_PROJ`, `:1500-1506`).
- `LOAD_PROJ` never compares `t->dims` with the expected shape. Only I2_S has a size check
  (`:1512`), so a tensor of the wrong shape is read as if it were right.
- `head_dim` is `dim / n_heads` (`include/core/config.h:50-52`) for every architecture except
  `qwen3`, `qwen35`, `qwen3moe` and `deepseek2`, which read `attention.key_length`.

What that means per family. "From code" means the result was inferred by reading the loader and
was not run.

| Family (GGUF arch) | Expected behaviour today | Why |
|---|---|---|
| Llama 2 / TinyLlama (`llama`, SPM vocab) | loads, tokenizes wrong | SentencePiece path broken (1.6) |
| Llama 3.x (`llama`, llama-bpe) | loads; rope frequency factors ignored; untested | `rope_freqs.weight` (llama.cpp@7d7f028:src/models/llama.cpp:66; written by conversion/llama.py:299-327) is never read; size of the effect at short context UNVERIFIED |
| Mistral 7B v0.x (`llama`, SPM) | loads, tokenizes wrong | SPM |
| Mistral-Nemo, Ministral (`llama`, head_dim 128, dim 5120, 32 heads) | loads, wrong attention (from code) | head_dim taken as 160 (config `unsloth/Mistral-Nemo-Instruct-2407`: hidden 5120, heads 32, head_dim 128) |
| Mixtral (`llama` + experts) | fails: `missing tensor blk.0.ffn_gate.weight` (from code) | generic loader has no MoE |
| Gemma 2/3 (`gemma2`, `gemma3`) | **verified** 2026-11-20, PPL +0.09 % (Gemma 2 2B Q8_0), +0.28 % (Gemma 3 1B Q8_0), ctx 1024 | embedding scale, GeGLU, post-norms, soft-caps, SWA layers and `rope.freq_base_swa` (wip/w1-models); CPU only |
| Gemma 1 (`gemma`), Gemma 3n (`gemma3n`) | refused | not implemented |
| Embedding encoders (`bert`, `nomic-bert`), decoder embedders (Qwen3-Embedding, `pooling_type`) | **verified** 2026-11-20: cosine ≥ 0.9996 against llama-embedding (bge-small F16, nomic-embed-text Q8_0, Qwen3-Embedding-0.6B Q8_0) | `transformer/encoder.c`, `embed.c`; `POST /v1/embeddings`, `--embed`; CPU |
| GPT-OSS (`gpt-oss`) | runs 2026-11-20 (gpt-oss-20b MXFP4): greedy = llama.cpp on 2 of 4 prompts, the rest part at near-ties; PPL vs llama.cpp with F32 KV: +0.27 % (ctx 256), +0.63 % (512), −1.7 % (1024) | MXFP4 experts (`transformer/mxfp4_dot.c`), sinks, SWA 128, biases, clamped SwiGLU, NEOX; CPU only |
| Phi-3/3.5/4-mini (`phi3`) | **verified** 2026-11-20, PPL −0.47 % (Phi-3.5-mini Q4_K_M), −0.15 % (Phi-4-mini Q4_K_M), ctx 1024; greedy ids at `--ctx-size 512` (short factors, as llama.cpp's default n_ctx 512): Phi-4-mini 24/24 on 4/4 prompts, Phi-3.5-mini 3/4 | fused `attn_qkv` / gate+up split at load, partial rotary, LongRoPE, `rope.scaling.attn_factor`, `gpt-4o` pre-tokenizer (wip/w1-models); CPU only; PhiMoE refused |
| Qwen2 / 2.5 (`qwen2`) | **verified**, PPL −0.49 % (0.5B Q8_0) | biases loaded since 2026-10-19 |
| Qwen3 dense (`qwen3`) | **verified**, PPL −0.70 % (0.6B Q8_0) | wide-head path |
| Qwen3-MoE (`qwen3moe`) | loads a synthetic fixture; real model untested | decision-log 2026-07-24 |
| Qwen3.5 / 3.6 (`qwen35`) | **verified** on Ternary-Bonsai-27B Q2_0 only; any other quant fails | loader requires Q2_0 for every tensor (`gguf_loader.c:920-934, 999-1008`) |
| DeepSeek-V2-Lite (`deepseek2`, legacy layout) | coherent output; no PPL measurement | see 1.8 |
| DeepSeek-V2 full / V3 / R1 / Kimi-K2, and any current llama.cpp conversion | fails to load (from code) | see 1.4 |
| BitNet b1.58 (`bitnet-b1.58`, I2_S) | **verified**, PPL −39.7 % vs bitnet.cpp (lower) | I2_S repack |
| Falcon3-1.58bit (`llama`, I2_S) | tested end to end (README "Models") | |
| Mamba-1 (`mamba`) | **verified**, PPL −0.03 % plus numpy reference | |
| Anything with an unknown arch string | runs the dense path if the tensor names match | no rejection |

### 1.2 Attention variants

| Variant | Status | Code |
|---|---|---|
| MHA / GQA / MQA | yes; `kv_mul = n_heads / n_kv_heads` | `attention.c:70-160` |
| Independent head_dim | `qwen3`, `qwen3moe`, `qwen35` only | `gguf_loader.c:387,412-421,438` |
| QK-norm (RMS, per head) | yes | `qwen3moe_attention.c`, generic `attention.c` via `q35_attn_q_norm` |
| MLA (DeepSeek-V2) | V2-Lite shape only (1.4) | `mla_attention.c` |
| Gated output (Qwen3.5) | yes | `qwen35_attention.c:1-30` |
| Linear attention, Gated DeltaNet | yes (Qwen3.5) | `qwen35_attention.c` |
| SSM, Mamba-1 selective scan | yes | `transformer/mamba.c` |
| Mamba-2 / SSD, RWKV, short-conv (LFM2) | no | |
| Model-defined sliding window (per-layer SWA, Gemma/Cohere2/GPT-OSS/Mistral v0.1) | Gemma 2/3 (window and integer pattern; the KV keeps the whole context); not the others | `Config.swa_window`, `qwen3moe_attention.c` |
| Chunked attention (Llama 4 iRoPE) | no | llama.cpp llama4.cpp:8-27 |
| Attention sinks (GPT-OSS) | yes | llama.cpp openai-moe.cpp:42,101; `qwen3moe_attention.c` q3_softmax_sink |
| Attention logit soft-capping | yes (Gemma 2), and final-logit soft-capping | `Config.attn_softcap`, `final_softcap` |
| Context overflow window | yes, but this is a StreamingLLM-style ring with a pinned prefix, not model SWA | `kv_cache/sliding_window.c:3-48` |
| Bidirectional (encoder) attention | no | |
| Tiled online-softmax kernel | opt-in, F32 KV only | `attention.c:90-95`, `attn_tiled.c` |

KV cache formats: F32 (default), int8, int4 (asymmetric) and disk-backed (`--kv-offload`). There
are **four separate KV layouts**:

- the generic one, `[layer][kv_head][pos][head_dim]` (`include/core/run_state.h:17-19`);
- `k_rope_cache` for MLA (`core/mla_run_state.c`);
- `q35_key_cache` plus the recurrent state (`qwen35_run_state.c`);
- `qwen3moe_key_cache` (`qwen3moe_run_state.c`).

Any device backend has to handle all four, or they have to be unified first.

### 1.3 RoPE

| Variant | Status | Code / source |
|---|---|---|
| NORM (interleaved pairs) vs NEOX (rotate-half), chosen per arch | yes, from a copy of llama.cpp's table | `math/rope.c:94-108` |
| YaRN (`rope.scaling.type = yarn`) with DeepSeek mscale | yes | `gguf_loader.c:287-318`, `rope.c:22-47`, `mla_attention.c:135-147` |
| Linear scaling (`factor` without yarn) | yes (freq_scale = 1/factor, ext_factor 0) | `gguf_loader.c:300-301` |
| Partial rotary (`rope.dimension_count < head_dim`) | Qwen3.5 and MLA only; the generic path rotates the whole head | `qwen35_attention.c:50-60` |
| Per-dimension frequency factors (`rope_freqs.weight`, Llama 3.x) | no | llama.cpp ggml-cpu/ops.cpp:6189-6196 |
| LongRoPE (Phi-3 `rope_factors_long/short`, chosen by context length) | yes: long set when the allocated context exceeds `rope.scaling.original_context_length` (4096 for Phi-3.5/Phi-4-mini). davros's default context comes from free RAM and is usually longer, so pass `--ctx-size 4096` or less for the short set; output on short prompts differs between the two. llama-server's default (the training context) also picks the long set | llama.cpp phi3.cpp:54-55; llama-model.cpp:2899-2908; `qwen3moe_run_state.c` |
| M-RoPE / IMROPE (Qwen2-VL, Qwen3-VL, Qwen3.5) | text-only equivalent for Qwen3.5 (sections ignored); no multimodal positions | `qwen35_attention.c:50-56`; llama.cpp include/llama.h:84-91 |
| NoPE layers (SmolLM3, Llama 4, Cohere2) | no | llama.cpp smollm3.cpp:5-7, llama4.cpp:26-27, cohere2.cpp:4-6 |
| Separate SWA rope base (`rope.freq_base_swa`) | yes (Gemma 3) | llama.cpp gemma3.cpp:9; `TransformerWeights.rope_freq_swa` |

### 1.4 DeepSeek / MLA details

The loader expects the **legacy** tensor `blk.N.attn_kv_b.weight` (`gguf_loader.c:791`) and a
single `attn_q.weight` (`:789`). Current llama.cpp conversion produces something else:

- It splits `kv_b_proj` into `attn_k_b` (transposed) and `attn_v_b` (llama.cpp
  conversion/deepseek.py:439-456). The model code says "only old legacy GGUF files will have
  the unsplit wkv_b tensor" (src/models/deepseek2.cpp:108).
- It writes `head_count_kv = 1` (conversion/deepseek.py:331-332).
- It writes `attention.key_length = kv_lora_rank + rope` and `key_length_mla = nope + rope`
  (conversion/deepseek.py:355-359).

davros reads `attention.key_length` as `nope + rope` (`gguf_loader.c:475-477`), so a fresh
conversion has the wrong metadata and a missing tensor.

Models with `q_lora_rank > 0` (DeepSeek-V2 full and V3: `q_lora_rank 1536` in
huggingface.co/deepseek-ai/DeepSeek-V2 and DeepSeek-V3 `config.json`) have `attn_q_a`/`attn_q_b`
(llama.cpp deepseek2.cpp:93-104). davros does not load those.

Two more limits, from code:

- The KV stride is `dim / n_heads` (`mla_attention.c:133`), and `q_full` is written into `s->hb`,
  which has `hidden_dim` floats (`mla_attention.c:225`, `core/run_state.c:63`). That works for
  V2-Lite (2048/16 = 128 = nope). For V2 full (5120/128 = 40 < nope = 128;
  q_rows = 128·192 = 24576 > intermediate 12288) both buffers would overflow, if loading got
  that far.
- There is no MLA weight absorption and the KV cache holds decompressed K/V, not the 576-wide
  latent, so the memory advantage of MLA is lost.

Routing:

- Softmax or sigmoid gating, top-k, optional renormalization and scale, from GGUF keys
  (`gguf_loader.c:332-352`, `moe_router.c:85-133`).
- No `exp_probs_b` bias (aux-loss-free routing) and no group-limited top-k. llama.cpp does both
  (llama.cpp src/llama-graph.cpp:2320-2356; keys `expert_group_count` /
  `expert_group_used_count`, src/llama-arch.cpp:237-238).
- DeepSeek-V3 uses `topk_method: noaux_tc`, `n_group 8`, `topk_group 4`, `scoring_func sigmoid`
  (DeepSeek-V3 `config.json`).
- MTP layers are skipped by the converter (`skip_mtp = True`, conversion/deepseek.py:246).

### 1.5 Norms, activations, MoE

- **Norms:** RMSNorm only (`math/rmsnorm*.c`). That includes the QK-norm, BitNet sub-norms and
  Qwen3.5's gated RMSNorm. There is no LayerNorm and no bias on a norm, and no
  post-attention/post-FFN norms.
- **Activations:** SiLU-gated (SwiGLU) and ReLU² (`config.h:15`, `ffn.c:77-82`). No GELU,
  GELU-erf, GEGLU, non-gated MLP, or SwiGLU-OAI with clamp (llama.cpp
  src/llama-graph.h:63-72 lists the set llama.cpp supports).
- **MoE:**
  - routed + shared experts, leading dense layers, per-layer per-projection quant types;
  - a fused two-dispatch expert kernel for Q4_K/Q6_K/Q5_0/Q5_1/Q8_0 (`moe_experts.c:41-66`);
  - at most 512 experts (`core/moe_config.c:49`, `moe_ffn.c:23`).
- **Missing MoE pieces:**
  - MoE inside the generic loader (Mixtral, Llama 4, OLMoE, Granite-MoE, GPT-OSS);
  - shared-expert gate (`ffn_gate_inp_shexp`, llama.cpp llama-arch.cpp:629);
  - expert biases (GPT-OSS `ffn_*_exps.bias`, openai-moe.cpp:51-54);
  - interleaved MoE step (Llama 4).
- **Bug (from code):** the legacy MoE expert path dequantizes through
  `dequant_expert_weight()` (`moe_ffn.c:50-75`). That function handles Q2_K..Q8_0 and IQ4_NL,
  and its `default:` branch copies the raw bytes as if they were F32 (`moe_ffn.c:68`). The
  loader accepts IQ2/IQ3/IQ1/IQ4_XS expert tensors (`quant_bytes_for_elems`,
  `gguf_loader.c:519-524`), and those types are not in the fused set, so an IQ-quantized MoE
  GGUF reaches the default branch: it reads `n_elems·4` bytes from a smaller buffer and computes
  with garbage.

### 1.6 Tokenizers (measured)

`tokenizer_load_from_gguf()` treats `tokenizer.ggml.model == "gpt2"` as BPE and **everything
else** ("llama", "bert", "t5", "rwkv", "gemma4", ...) as "SPM", which means a scores array
(`tokenizer_gguf.c:142-143, 186-213`). Encoding is the same for both kinds: GPT-2
byte-to-unicode mapping, then greedy best-score merges (`tokenizer_encode.c:498-576`). There is
no SentencePiece `▁` space substitution, no `<0xHH>` byte fallback on encode (decode does
handle it, `tokenizer_decode.c:121-138`), no WordPiece, and no Unigram Viterbi.

BPE pre-tokenizers: `default`, `gpt2`, `llama3`, `qwen2` and `smollm` families
(`pretokenize.c:333-345`). Unknown names fall back to `default`. llama.cpp has 67 pre-tokenizer
types (llama.cpp src/llama-vocab.h:11-77) and 9 vocab types (include/llama.h:73-81). In
llama.cpp, `gemma4` is a BPE vocab (src/llama-vocab.cpp:2413-2414).

Probe method: `/scratch/davros/refs/probe/tokprobe.c` loads llama.cpp's vocab-only test GGUFs
(`llama.cpp@7d7f028:models/ggml-vocab-*.gguf`) and encodes each `.inp` string with
`tokenizer_encode()`. Special tokens are not added, matching `tests/test-tokenizer-0.cpp:201`.
The ids are compared with the `.out` file. davros's `gguf_read_header()` rejects these
truncated files because the data region lies past EOF (`gguf_reader.c:299`), so the probe
appends 64 zero bytes.

| Vocab file (`tokenizer.ggml.model` / `pre`) | Token-exact strings |
|---|---|
| gpt-2 (gpt2 / gpt-2) | 46/46 |
| qwen2 (gpt2 / qwen2) | 46/46 |
| mpt (gpt2 / mpt) | 46/46 |
| llama-bpe (gpt2 / llama-bpe) | 45/46 (one Vietnamese string) |
| falcon (gpt2 / falcon) | 45/46 |
| qwen35 (gpt2 / qwen35) | 45/50 |
| command-r, deepseek-llm, deepseek-coder, starcoder, refact (gpt2 / unknown to davros) | 41/46 each |
| gemma-4 (gemma4) | 12/45 |
| llama-spm (llama) | 1/46 |
| phi-3 (llama) | 1/46 |
| bert-bge (bert) | 1/46 |

Example: llama-spm, `"Hello world"`. llama.cpp gives `15043 3186`; davros gives
`10994 31937 11526`. davros's `--verbose` dump has been compared byte-for-byte with
`llama-tokenize` only for BPE vocabularies (decision-log 2026-07-16).

### 1.7 Chat templates (measured)

davros has a C++17 Jinja subset (`src/tokenizer/chat_template.cpp`). Its fallback formats are
ChatML, Llama-3, DeepSeek, Mistral and raw (`api/chat_compile.c:10-14, 193-197`).

Probe method: `tmplprobe.c` renders every template in `llama.cpp@7d7f028:models/templates/` (75
files) with messages system/user/assistant/user. A template passes if the output contains the
assistant and final-user text.

Result: **46/75 pass**. 19 return NULL. 10 render but lose message text.

- The 19 NULLs include gpt-oss-120b, Gemma-4-31B, Kimi-K2 Instruct/Thinking, Kimi-K3, Apertus,
  Command-R tool-use, Hermes 2/3 tool-use, Solar-Open, Reka-Edge, LFM3, GigaChat3,
  functionary-v3.2 and llm-jp.
- The 10 that lose text include Cohere2MoE, Nemotron-Nano-v2, MiniCPM5, firefunction-v2 and
  translategemma.
- The NULLs come from a parse exception in `chat_template_apply()`, which is swallowed at
  `chat_template.cpp:1451`. `ct_dbg.cpp` shows the message is "call-arg parse stalled" or
  "filter-arg parse stalled". The exact construct behind it is UNVERIFIED.
- The missing-text cases probably need structured content or a `tools` variable. UNVERIFIED.

llama.cpp's own engine is `common/jinja/` (lexer, parser, runtime, caps), MIT licensed. It is a
possible reference for the planned C port.

### 1.8 Verification status per architecture

Sources: `docs/reports/ACCURACY_PARITY_2026-10-19.md`, `docs/ai/decision-log.md`, `README.md`
"Models", `benchmark_results/deepseek_h2h_2026-10-29/`.

| Model | Evidence | Strength |
|---|---|---|
| SmolLM2-135M F16 (llama) | PPL 63.5784 vs llama.cpp 63.5728 (+0.01 %); golden "Paris" check in CI (`tests/golden_regression.sh`) | strong |
| SmolLM2-1.7B Q4_K_M | PPL −0.05 % | strong |
| Qwen2.5-0.5B Q8_0 | PPL −0.49 % | strong |
| Qwen3-0.6B Q8_0 | PPL −0.70 % | strong |
| Mamba-130m F16 | PPL −0.03 % + numpy reference (`tools/mamba_reference.py`) | strong |
| BitNet b1.58 2B-4T I2_S | PPL 253.0 vs bitnet.cpp 419.8 (−39.7 %); the report attributes the gap to activation handling | measured; the gap is not explained by a reference |
| Qwen3.5 (Ternary-Bonsai-27B Q2_0) | token-for-token greedy match vs PrismML llama.cpp fork (decision-log 2026-07-16) | medium (one model, one prompt set, no PPL) |
| DeepSeek-V2-Lite-Chat Q4_K_S | coherent 200-token output; greedy text differs from llama.cpp's in the first sentence (`deepseek_v2_lite_pz/t4/run1.txt` vs `deepseek_v2_lite_llamacpp/t4/run1.txt`) | weak; no PPL |
| Qwen3-8B Q4_K_M | coherent output, speed RCA (decision-log 2026-07-31) | weak |
| Falcon3-3B-1.58bit I2_S | tested end to end (README) | weak |
| Qwen3-30B-A3B (qwen3moe) | synthetic in-memory fixture only (`tests/test_gguf_loader_qwen3moe.c`) | none on a real file |
| Vision (SigLIP + projector) | `tests/test_vision_e2e.c` checks pixel range only | none; 1.10 shows it cannot match |

### 1.9 Quantization types and kernels

GGML types are listed from llama.cpp@7d7f028:ggml/include/ggml.h:391-436. davros's enum is in
`include/core/gguf_reader.h:27-60`. The dense loader policy is `LOAD_PROJ`
(`gguf_loader.c:1500-1570`). The DeepSeek dense layers and Mamba use `load_proj_typed`
(`:595-617`).

Column key: "Dequant" means F32 dequantization in `core/gguf_quant.c`. The kernel columns name
the fused zero-copy kernel used on the generic dense path, in MoE experts, and for the LM head.
"x86 SIMD / NEON" says which hand-written vector code the kernel has.

| ID | Type | Dequant | Generic dense path | MoE experts | LM head | x86 SIMD / NEON |
|---|---|---|---|---|---|---|
| 0 | F32 | yes | native (`tn_vec_dot`) | F32 | via BF16 | AVX2/512 / auto only |
| 1 | F16 | yes | fused `matmul_f16.c` | dequant | BF16 copy | AVX2/512 / none |
| 2 | Q4_0 | yes | **dequant to F32 (8× RAM)** | dequant | BF16 copy | none |
| 3 | Q4_1 | yes | dequant | n/a in `dequant_expert_weight` → **garbage path** | BF16 | none |
| 6, 7 | Q5_0, Q5_1 | yes | dequant (zero-copy only in DS2/Mamba via `load_proj_typed`) | fused (`q8_0_act.c`) | BF16 | AVX2 + VNNI / none |
| 8 | Q8_0 | yes | dequant (same as Q5_0) | fused | BF16 | AVX2/512 + VNNI / none |
| 9 | Q8_1 | yes | dequant | garbage path | BF16 | none |
| 10 | Q2_K | yes | dequant | fused matvec (legacy path, `matmul_q2k.c`) | BF16 | AVX2 / none |
| 11 | Q3_K | yes | dequant | dequant | BF16 | none |
| 12 | Q4_K | yes | fused `matmul_q4k.c` + x8 repack `matmul_q4k_x8.c` | fused | **raw** (`wcls_raw`) | AVX2, 256-bit VNNI / none |
| 13 | Q5_K | yes | dequant (`matmul_q5k.c` exists but nothing calls it) | dequant | BF16 | none in use |
| 14 | Q6_K | yes | fused `matmul_q6k.c` | fused | **raw** | AVX2 / none |
| 15 | Q8_K | yes | dequant | garbage path | BF16 | none |
| 16-23, 29 | IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M | yes | dequant | IQ4_NL dequant; others **garbage path** | BF16 | none |
| 24-28 | I8, I16, I32, I64, F64 | no | rejected | — | — | — |
| 30 | BF16 | yes | dequant to F32 (2× RAM) | dequant | zero-copy | AVX2/512 for LM head |
| 34, 35 | TQ1_0, TQ2_0 | **no** (not in the enum) | — | — | — | — |
| 36 | I2_S (bitnet.cpp) | repack | ternary kernels | ternary | ternary | AVX2, AVX-512, VNNI, LUT-AVX512BW / **NEON + dotprod** |
| 39 | MXFP4 | **no** | — | — | — | — |
| 40 | NVFP4 | **no** | — | — | — | — |
| 41 | Q1_0 | **no** | — | — | — | — |
| 42 | Q2_0 | PrismML group-128 only | fused `matmul_q2_0*.c` (Qwen3.5 only) | — | raw | AVX2, AVX-512 VNNI / none |
| 43 | F8_E4M3 | **no** | — | — | — | — |

The tables show three problems.

- **ARM has no vector kernels for GGUF k-quants or legacy quants.** NEON code exists only for
  the packed ternary kernels (`simd_dispatch.c:112-121, 290-300`;
  `ternary_matmul_packed_neon.c`, `_dotprod.c`). On Apple Silicon, Q4_K runs the scalar
  fallback (`matmul_q4k.c:355-393`). This matters for Metal too, because the CPU path is the
  parity reference and the fallback for unsupported ops.
- **Q2_0 group size mismatch.** Mainline ggml's `block_q2_0` has 64 elements per block
  (llama.cpp ggml/src/ggml-common.h:187). davros hardcodes PrismML's 128-element layout
  (`gguf_quant.c:253-254`, `gguf_reader.c:170,186`) and skips the size check for Q2_0
  (`gguf_reader.c:313`). A mainline Q2_0 file would decode wrong without any error.
- **The Q8_0/Q5 integer kernels are not reachable from the generic dense loader.**
  `tn_dense_matmul_dispatch` has `WEIGHT_TYPE_Q8_0/Q5_0/Q5_1` cases
  (`transformer/dense_matmul_dispatch.h:50-58`), but `LOAD_PROJ` never sets them. It is a small
  fix, and it would also change the Q8_0 parity numbers in the accuracy report, which were
  measured with F32-dequantized weights.

### 1.10 Multimodal

- **Format and coverage.** Weights come from a custom `.bin` written by
  `tools/extract_multimodal.py`, which has adapters for Moondream2, SmolVLM, LLaVA-1.5 and
  Qwen2-VL. There is no llama.cpp `mmproj` GGUF support. `gguf_reader.c:216,291` only flags
  vision tensors.
- **Encoder (`multimodal/vision_encoder.c`):**
  - RMSNorm with eps 1e-6 (`:159, :174, :186`);
  - Q/K/V/O without biases (`:66-69`);
  - gated FFN `silu(w1·x) * (w3·x)` (`:105-126`);
  - single-threaded, because `tp` is unused (`:129`).
- **Extractor:** writes `w3` as zeros for SigLIP and LLaVA (`tools/extract_multimodal.py:158-159,
  234, 310`), so the FFN branch always contributes zero.
- **What SigLIP actually is:** biased `nn.Linear` for q/k/v/out and fc1/fc2, `nn.LayerNorm`, and
  `gelu_pytorch_tanh` in a non-gated MLP (transformers@de35c2b:src/transformers/models/siglip/modeling_siglip.py:270,314-331;
  configuration_siglip.py:53). davros's encoder cannot reproduce it.
- **Projector:** SiLU stands in for GELU (`vision_projector.c:46-50`).
- **Injection into the LLM:** image embeddings go in through `transformer_forward(-1, ..., mc = NULL)`
  (`vision_bridge.c:37`). With `mc = NULL`, MoE, MLA, hybrid and SSM models skip their
  architecture paths.
- **Not present:** audio input, and image or video output.

Status: experimental, never compared with a reference, and from the code above it cannot match
one. Rewrite it (block B21 in section 2) or remove it from the README feature list.

### 1.11 Embeddings, reranking and serving surface

- `rag/embedder.c:67-78` mean-pools the final normed hidden state of the loaded causal LM.
  davros has no encoder models, no CLS or last-token pooling, and no `/v1/embeddings` or
  rerank endpoint (routes at `api/http_server.c:1008-1046`).
- Multi-file GGUF (`split.count`, llama.cpp src/llama-model-loader.cpp:601-620) is not
  supported, because davros has no `split.*` handling. Large models (DeepSeek-V3, Kimi-K2,
  GPT-OSS-120B) ship split.

### 1.12 Reentrancy (prerequisite for concurrent devices)

The forward path keeps per-call scratch in `static` storage:

- `qwen3moe_attention.c:60-63` and `qwen35_attention.c:87-90, 205-211` (Q/K/V and conv buffers);
- `moe_ffn.c:31-48` (dequant, batch and Q8K buffers);
- `moe_router.c:49` (`static int visited[512]`).

Two forward passes therefore cannot run at once, whether on two devices or on CPU plus a
device. The Phase 23 scheduler works because it runs a single scheduler thread. All of this
state has to move into `RunState` or a per-backend context before CPU and GPU work can overlap.

---

## 2. Target models and the building blocks they need

Sources:

- llama.cpp lists 173 architecture names (llama.cpp@7d7f028:src/llama-arch.cpp:9-182) and 177
  model files in `src/models/`.
- vLLM registers 127 text-generation and 130 multimodal architectures
  (vllm@83630ab:vllm/model_executor/models/registry.py:73-221, 357-674), plus embedding models
  (`:223-275`) and sequence classifiers (`:327-355`).

The table keeps the families that appear in both registries and have wide use. Each entry
names its llama.cpp arch line and vLLM registry line.

### 2.1 Building blocks

| # | Block | Effort | Depends on | Needed by |
|---|---|---|---|---|
| B1 | SentencePiece BPE (`▁`, byte fallback, `add_space_prefix`), Unigram (T5), WordPiece (BERT); test with llama.cpp's `ggml-vocab-*.gguf` + `.inp/.out` files | M | — | Llama 2, Mistral v0.x, Gemma 1-3, Phi-3, BERT, T5 |
| B2 | Table-driven pre-tokenizer regexes (deepseek-llm, deepseek-v3, command-r, starcoder, qwen35, tekken, gpt-4o/o200k, llama4, kimi-k2, glm4, gemma4 ...) | M | — | DeepSeek, Command-R, Mistral-Nemo/Small (tekken), GPT-OSS (o200k; llama.cpp llama-vocab.cpp:2674-2678), Llama 4, Kimi |
| B3 | Jinja coverage: fix the two parse stalls, add `tools`, structured content, keyword args; CI over llama.cpp's 75-template corpus | M | — | gpt-oss, Gemma 4, Kimi, Command-R, Hermes, every tool-calling model |
| B4 | `key_length`/`value_length` for every arch; shape checks in `LOAD_PROJ`; reject unknown archs and unused tensors | S | — | Mistral-Nemo/Ministral/Small, Gemma 3, Llama 4, everything new |
| B5 | Fused tensors: split `attn_qkv` and `ffn_up` (gate‖up) at load | S | B4 | Phi-3/3.5/4-mini, GLM-4, Phi-2 |
| B6 | Per-layer attention config: SWA window and pattern (`attention.sliding_window`, `sliding_window_pattern`), separate SWA KV ring per layer, `rope.freq_base_swa`, NoPE layers, chunked attention | M | B4, KV unification | Gemma 2/3/4, Cohere2/Command-A, GPT-OSS, Llama 4, SmolLM3, Mistral v0.1, Granite-SWA |
| B7 | Logit soft-capping (attention and final), `query_pre_attn_scalar`, embedding scale √d, residual/logit/attention scales | S | — | Gemma 2/3, Grok, Granite (llama.cpp granite.cpp:7-10, 197, 219), Command-R logit scale (command-r.cpp:4) |
| B8 | Post-attention / post-FFN norms | S | — | Gemma 2/3/4, OLMo2/3 (olmo2.cpp:43-50), GLM-4 |
| B9 | GELU (tanh, erf), GEGLU, non-gated MLP, SwiGLU-OAI with clamp | S | — | Gemma, BERT, StarCoder2, Phi-2, GPT-OSS, DeepSeek-V4 (`swiglu_clamp_*`) |
| B10 | LayerNorm (with or without bias); output and norm biases; parallel attn+FFN residual | S | — | BERT family, Command-R (LLM_NORM + parallel FFN, command-r.cpp:68-117), StarCoder2, Falcon, Phi-2, GPT-OSS (`attn_output.bias`) |
| B11 | RoPE extras: `rope_freqs` factors, LongRoPE short/long, partial rotary in the generic path, M-RoPE sections | S-M | — | Llama 3.1-3.3 and 4, Phi-3/3.5/4-mini, Granite, Mistral-3, GLM-4.5 (`rope.dimension_sections`), Qwen2/2.5/3-VL |
| B12 | Attention sinks | S | B6 | GPT-OSS, DeepSeek-V4, MiMo-2 (llama.cpp models with `attn_sinks`) |
| B13 | Generic MoE in the dense loader: stacked `*_exps`, shared-expert gate, expert biases, interleave step, per-arch gating defaults | M | B4 | Mixtral, Llama 4, Qwen2-MoE, OLMoE, Granite-MoE, GPT-OSS, MiniMax-M2, Hunyuan-MoE, ERNIE-4.5-MoE |
| B14a | DeepSeek-V3 routing: sigmoid + `exp_probs_b` + group-limited top-k | S | — | DeepSeek-V3/R1, Kimi-K2, GLM-4.5 (`FFN_EXP_PROBS_B`), MiniMax-M2, Nemotron-H-MoE, LFM2-MoE (40 llama.cpp model files load `ffn_exp_probs_b`) |
| B14b | MLA rework: `q_lora` (`attn_q_a`/`q_a_norm`/`q_b`), split `k_b`/`v_b`, absorbed attention over a latent KV cache, metadata from `key_length_mla`/`value_length_mla` | M-L | KV unification | DeepSeek-V2/V3/R1, Kimi-K2, GLM-4.7-Flash/MLA variants, MiniCPM3 |
| B14c | MTP / NextN heads as a speculative draft | M | B14b, existing Phase 18 spec decode | DeepSeek-V3, GLM-4.5 (`NEXTN_*`), Nemotron-H, EXAONE-4 |
| B15 | FP8 E4M3 weights (GGUF type 43; safetensors `F8_E4M3` + `weight_scale_inv`, 128×128 blocks) | M | B23 | DeepSeek-V3 native, Qwen3-FP8, many 2026 checkpoints |
| B16 | MXFP4 kernel (block of 32, E8M0 scale, ggml-common.h:214) | S-M | B13 | GPT-OSS 20B/120B (`quant_method: mxfp4`, `openai/gpt-oss-20b` config) |
| B17 | Mamba-2 / SSD scan, group norm, hybrid layer schedule (attention vs SSM per layer) | M-L | KV unification | Falcon-H1, Granite-4 hybrid, Nemotron-H, Zamba2, Jamba (Mamba-1 + attention + MoE) |
| B18 | RWKV-6/7 | L | B1 (RWKV tokenizer) | RWKV family (low priority) |
| B19 | Gated DeltaNet in any quant (decouple from Q2_0), Qwen3-Next and Qwen3.5-MoE (shared expert FF length, `attention.recurrent_layers`) | M | B13 | Qwen3-Next, Qwen3.5/3.6 (all non-Bonsai GGUFs), Kimi-Linear |
| B20 | Encoder stack: bidirectional attention, token-type embeddings, pooling (mean/CLS/last), `/v1/embeddings` and `/v1/rerank` | M | B1, B9, B10 | BERT, bge-m3 (XLM-R), nomic-bert (RoPE + SwiGLU), ModernBERT, Qwen3-Embedding/Reranker (causal + last-token pooling) |
| B21 | Vision: SigLIP/CLIP encoder done properly (B9, B10), load llama.cpp `mmproj` GGUF, projectors (LLaVA MLP, Gemma 3, Pixtral, Qwen2.5-VL window attention + M-RoPE) | L | B9, B10, B11 | Gemma 3, Qwen2.5/3-VL, Mistral-3/Pixtral, LLaVA, SmolVLM |
| B22 | Whisper: log-mel frontend, conv stem, encoder-decoder cross-attention | L | B9, B10, B20 | Whisper, Voxtral (vLLM registry.py:656, 672) |
| B23 | Kernels: zero-copy Q4_0/Q8_0/Q5 in the generic loader; NEON for Q4_K/Q6_K/Q8_0/F16; Q3_K/Q5_K/BF16 fused; IQ fused; fix the MoE dequant default; detect Q2_0 group from tensor size | S (wiring) to L (IQ, NEON) | — | all quantized models; every ARM host |

Not in scope: diffusion LMs (llama.cpp `dream`, `llada`), TTS (`qwen3tts`, `pockettts`),
DeepSeek-V3.2/V4 sparse attention (indexer, hyper-connections; llama.cpp deepseek32.cpp,
deepseek4.cpp), and Gemma 4 per-layer embeddings plus shared-KV layers (gemma4.cpp:11-24).
Revisit those when the blocks above are done.

### 2.2 Families, mapped to blocks

| Family | llama.cpp arch / vLLM class (line) | Blocks | Notes |
|---|---|---|---|
| Llama 3.1-3.3 | `llama` (arch:11) / LlamaForCausalLM (reg:156) | B11, B2 already ok | close to working; the most-used open dense family |
| Llama 4 Scout/Maverick | `llama4` (arch:12) / Llama4ForCausalLM (:157) | B6 (chunked), B11 (NoPE pattern), B13, attention temperature tuning (llama4.cpp:15-17), B2 | MoE every other layer |
| Mistral 7B, Mixtral | `llama` / MistralForCausalLM (:180), MixtralForCausalLM (:182) | B1, B13, B6 (v0.1 SWA) | |
| Mistral-Nemo, Small 3.x, Ministral-3 | `llama`/`mistral3` (arch:157) / Ministral3ForCausalLM (:179) | B4, B2 (tekken), B11 (YaRN beta keys, mistral3 uses `rope.scaling.yarn_beta_*`) | |
| Qwen2 / 2.5 | `qwen2` (arch:34) / Qwen2ForCausalLM (:200) | — | verified |
| Qwen3 dense / MoE | `qwen3`, `qwen3moe` (arch:38,40) / (:202,:203) | real-file test for MoE | |
| Qwen3-Next, Qwen3.5/3.6 (+MoE) | `qwen3next`, `qwen35`, `qwen35moe` (arch:42,45,46) / (:118, :204, :205) | B19, B13 | |
| Qwen2.5-VL / Qwen3-VL | `qwen2vl`, `qwen3vl` / (:603, :628) | B21, B11 | L |
| DeepSeek-V3 / R1, Kimi-K2 | `deepseek2` (arch:88) / DeepseekV3ForCausalLM (:94) | B14a, B14b, B15, B2 (deepseek-v3), split GGUF, CPU expert offload | 671B; needs offload before it is useful |
| GPT-OSS 20B/120B | `gpt-oss` (arch:138) / GptOssForCausalLM (:128) | B6 (SWA 128, alternating, `openai/gpt-oss-20b` config), B12, B13 (expert biases), B16, B9 (OAI SwiGLU, `swiglu_limit 7.0`), B11 (YaRN factor 32), B2 (o200k), B3 | small-active-parameter MoE; a good CPU+GPU target |
| Gemma 2 / 3 | `gemma2`, `gemma3` (arch:62,63) / (:113,:114) | B1, B4, B6, B7, B8, B9 | Gemma 3 4B: head_dim 256, SWA 1024 pattern 6, linear rope factor 8 (`unsloth/gemma-3-4b-it` config) |
| Gemma 3n / 4 | `gemma3n`, `gemma4` (arch:64,65) | above + per-layer embeddings, shared KV | L, later |
| Phi-3 / 3.5 / 4-mini | `phi3` (arch:51) / Phi3ForCausalLM (:197) | B1, B5, B11 (LongRoPE; `microsoft/Phi-3-mini-128k-instruct` has `long_factor`) | |
| Command-R / R7B / A | `command-r`, `cohere2` (arch:76,77) / (:87,:88) | B10, B7, B6 (cohere2 SWA + NoPE on global layers), B2, B3 | |
| Granite 3.x / 4 | `granite`, `granitehybrid` (arch:114,116) / (:131,:133) | B7 (scales), B13; hybrid needs B17 | |
| OLMo 2 / 3 | `olmo2` (arch:81) / Olmo2ForCausalLM (:791) | B8 | small; a good test of B8 |
| SmolLM3 | `smollm3` (arch:137) | B11 (NoPE every 4th layer, `HuggingFaceTB/SmolLM3-3B` `no_rope_layers`) | |
| GLM-4.5 / 4.6 (glm4moe) | `glm4moe` (arch:96) / (:124) | B14a, B13, B8, B11 (partial rope), B14c | |
| MiniMax-M2 | `minimax-m2` (arch:152) / (:169) | B13, B14a | |
| Falcon-H1, Nemotron-H, Granite-4-H, Jamba, Mamba-2 | (arch:74,104,116,73,71) / (:110,:187,:133,:146,:166) | B17 (+B13 for Jamba/Nemotron-H-MoE) | |
| LFM2 | `lfm2` (arch:139) / (:152) | short-conv blocks, B14a for MoE | M |
| RWKV-7 | `rwkv7` (arch:112) | B18 | low |
| BERT, bge-m3, nomic, ModernBERT | `bert`, `nomic-bert`, `modern-bert` (arch:23-25) / BertModel (:225), BgeM3EmbeddingModel (:228), NomicBertModel (:247), ModernBertModel (:246), XLMRobertaModel (:258) | B20 | high value for the RAG feature davros already has |
| SigLIP / CLIP encoders | mtmd `siglip.cpp` / SiglipModel (:270), CLIPModel (:260) | B21 | |
| Whisper | mtmd `whisper-enc.cpp` / WhisperForConditionalGeneration (:672) | B22 | |

### 2.3 File formats beyond GGUF

**Safetensors and Hugging Face directories.**

- File layout: an 8-byte little-endian header length N, then an N-byte JSON header mapping
  tensor names to `dtype`, `shape` and `data_offsets` relative to the data region. An optional
  `__metadata__` map holds strings only (safetensors@9f28a04:README.md:76-83).
- dtypes include `F8_E4M3`, `F8_E5M2`, `F8_E8M0`, `F4`, `F6_*`, `BF16`, `F16` and the integer
  types (`safetensors/src/tensor.rs:813-862`).
- A model directory also has `config.json`, `tokenizer.json` or `tokenizer.model`,
  `generation_config.json` and, when sharded, `model.safetensors.index.json` (vLLM reads that
  file, vllm@83630ab:vllm/model_executor/model_loader/weight_utils.py:623).

What davros would need:

1. A general JSON parser. `api/json_parse.c` only extracts fixed request fields. Effort S-M.
2. An HF-tokenizer `tokenizer.json` reader (vocab, merges, pre-tokenizer regex, normalizer,
   added tokens). This is B1/B2 plus about S.
3. Per-architecture name maps from HF names to the internal layout. llama.cpp keeps these in
   `gguf-py/gguf/tensor_mapping.py` (MIT); reuse the tables. Effort M.
4. RoPE layout. llama.cpp permutes Q/K for `llama`-family archs at conversion
   (conversion/llama.py:177-182). Loading HF weights directly means running those archs with the
   NEOX layout and skipping the permute; `rope_layout_parse` already exists (`rope.c:112-117`).
   Effort S.
5. mmap zero-copy for BF16/F16/FP8 tensors, which safetensors' offsets allow.

Total for the core loader: M. Each architecture then needs its config-key and tensor mapping,
S each.

Quantized checkpoints:

| Format | On-disk form | Options for davros |
|---|---|---|
| FP8 (DeepSeek-V3 style) | `weight` E4M3 + `weight_scale_inv` per 128×128 block; `quantization_config {quant_method: fp8, fmt: e4m3, weight_block_size: [128,128]}` (DeepSeek-V3 `config.json`) | Native FP8 kernel with block scales (B15). x86 has no FP8 dot; widen to BF16/F16 per block in the kernel. GPUs with FP8 MMA (Hopper+, MI300+; UNVERIFIED per-SKU) can use it directly. M |
| MXFP4 (GPT-OSS) | `*_blocks` + `*_scales` (E8M0), group 32; attention, router, embeddings and head stay BF16 (`openai/gpt-oss-20b` `modules_to_not_convert`) | Repack into ggml `block_mxfp4` (llama.cpp conversion/gpt_oss.py:49-62) and use one kernel for both formats (B16). S once B16 exists |
| NVFP4 | E2M1 values + UE4M3 per-16 scales + global scale (ggml-common.h:221-227; llama.cpp conversion/llama.py:184 `_repack_nvfp4`) | Same approach as MXFP4. S-M. Native benefit only on Blackwell (UNVERIFIED) |
| AWQ | `qweight`/`qzeros` int32-packed 4-bit, `scales` F16, group 128, asymmetric (`Qwen/Qwen2.5-7B-Instruct-AWQ` config: bits 4, group_size 128, zero_point true); vLLM `auto_awq.py` | Repack at load into a new davros "Q4 group-128 + zero" type, or into Q4_1-style blocks with re-grouping (lossy unless the groups align; 128 → 32 keeps the same scale per 4 blocks, so it is exact). S-M |
| GPTQ | `qweight`/`qzeros`/`scales`/`g_idx` (vLLM `auto_gptq.py:397-450`); act-order permutes the input channels | Repack like AWQ; with act-order, permute the columns at load (exact). M |
| bitsandbytes NF4 / int8 | NF4 lookup table + absmax per 64 | Dequant at load or an NF4 kernel (IQ4_NL is a similar LUT format). vLLM supports bnb on NVIDIA only (vllm docs/features/quantization/README.md:86-97). Low priority |
| compressed-tensors / llm-compressor | W8A8, W4A16 schemes | Covered by the AWQ/GPTQ/FP8 paths case by case. UNVERIFIED |

Recommendation: keep GGUF as the primary format. Add the safetensors loader after the backend
core, starting with BF16 and FP8, because those are the formats new releases ship in on day one.
AWQ/GPTQ repack comes after that.

---

## 3. Accelerator backends

### 3.1 How completion can reach a libxtc event loop

libxtc parks a fiber on a pollable fd (`xtc_accel_wait_fence`, libxtc@8946240:src/inc/xtc_accel.h:128;
FENCE exec kind, `xtc_batch.h:53`), or on an `xtc_future_t` that any thread may resolve
(`xtc_promise_set` "May be called from any thread", `xtc_future.h:66-76`; FUTURE kind,
`xtc_batch.h:54`), or runs a blocking closure on its pool (`xtc_accel_run_blocking`,
`xtc_accel.h:143`; BLOCKING kind).

Limits:

- The FENCE kind is native-only and cannot run under the simulator
  (libxtc docs/KNOWN_ISSUES.md:1330-1337).
- `XTC_HAVE_ACCEL` is defined only when Linux DRM/dma-buf headers are present
  (meson.build:205-215). On macOS, Windows and the BSDs, `xtc_accel_wait_fence` returns
  `XTC_E_NOSYS`. FUTURE and BLOCKING work everywhere.
- While a message is pending in the caller's mailbox, `xtc_accel_wait_fence` polls every
  50 µs, backing off to 1 ms (man/man3/xtc_accel.3).

libxtc-examples measured a persistent waiter thread at about 13-19 µs per op and a thread per
op at about 50-100 µs (13_gpu_batching/README.md:28-32).

A sync_file fd reports `EPOLLIN` once its fence has signalled (linux@fa4ad79:drivers/dma-buf/sync_file.c:197-210).
`eventfd` is also pollable, and `xtc_accel.h:45-51` lists "a CUDA event bridged to an eventfd"
as a valid input. That gives a general pattern for Linux: **a runtime host callback that only
does `write(efd, &one, 8)` turns a callback-style runtime into a FENCE-kind fd with no waiter
thread.** The callback must stay tiny: CUDA host functions block their stream until they return
and may not call CUDA APIs (CUDA Runtime API, cudaLaunchHostFunc), and OpenCL callbacks "should
return promptly" and must not call blocking OpenCL APIs (OpenCL-Docs@fdffbd7:api/opencl_runtime_layer.asciidoc:13028-13031).

| Runtime | Completion object | Exports a pollable fd? | Best libxtc mapping |
|---|---|---|---|
| Vulkan | `VkFence`, timeline `VkSemaphore` | **Yes**: `vkGetFenceFdKHR` with `VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT` (Vulkan-Docs `synchronization.adoc:2345-2386`); binary semaphores too (`:4012-4020`). Driver-dependent | FENCE |
| OpenCL | `cl_event` | **If** `cl_khr_external_semaphore_sync_fd` is present (OpenCL-Headers `cl_ext.h:2089-2100`; export via `clGetSemaphoreHandleForTypeKHR`, `:2048`). Otherwise `clSetEventCallback` → eventfd | FENCE |
| CUDA | `cudaEvent_t`, stream | **No.** External semaphores are import-only (`cudaImportExternalSemaphore`; handle types OpaqueFd, TimelineSemaphoreFd, ... in CUDA Runtime API "External Resource Interoperability") | FENCE via `cudaLaunchHostFunc` → eventfd; or FUTURE via a waiter thread doing `cudaEventSynchronize` |
| HIP | `hipEvent_t` | **No** (`hipImportExternalSemaphore` import only, HIP `hip_runtime_api.h:1375-1379, 3680`) | `hipLaunchHostFunc` (`:7275`) → eventfd; or waiter |
| Level Zero (GPU and NPU) | `ze_event`, `ze_fence`, counter-based events | **No** in spec v1.20 (level-zero@7fc3468:include/ze_api.h; external semaphores import-only, `zeDeviceImportExternalSemaphoreExt` `:15570`). `zeCommandListAppendHostFunction` (`:18172`, new in spec 1.20) can write an eventfd; the nix level-zero 1.18.3 headers lack it, and support in floki's runtime is UNVERIFIED | waiter thread with `zeEventHostSynchronize` → `xtc_promise_set` (what 14_hetero_batching does), or host function → eventfd |
| Metal | `MTLCommandBuffer`, `MTLSharedEvent` | **No** fd. `addCompletedHandler` runs on a driver thread after completion; `MTLSharedEvent notify(_:atValue:block:)` through an `MTLSharedEventListener` dispatch queue (Apple docs) | FUTURE: handler calls `xtc_promise_set` |
| Core ML | `MLModel` prediction | No; async `predictionFromFeatures:options:completionHandler:` (Apple MLModel docs) | FUTURE |
| OpenVINO | `ov_infer_request` | No; `ov_infer_request_start_async` + `ov_infer_request_set_callback` (openvino@f1d5558:src/bindings/c/include/openvino/c/ov_infer_request.h:260-290) | FUTURE (callback → promise) or callback → eventfd |
| ONNX Runtime | `OrtSession` | No; `RunAsync` with `RunAsyncCallbackFn` (onnxruntime@3e68363:onnxruntime_c_api.h:1117-1124, 5120-5125) | FUTURE |
| IREE | `iree_hal_semaphore` timepoints | **Yes**: `iree_hal_semaphore_export_timepoint` with `IREE_HAL_EXTERNAL_TIMEPOINT_TYPE_ASYNC_PRIMITIVE`, "a platform-native handle (fd, HANDLE, Mach port) usable with io_uring, kqueue, IOCP" (iree@9b906db:hal/semaphore.h:215-234, 405-410; async/primitive.h:67-79) | FENCE |
| AMD XDNA (kernel uapi) | DRM syncobj per hardware context (`amdxdna_drm_create_hwctx.syncobj_handle`, linux `include/uapi/drm/amdxdna_accel.h:84-97`) | **Yes** in principle: `DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD` with `EXPORT_SYNC_FILE` (`drm.h:937,1262`) or `DRM_IOCTL_SYNCOBJ_EVENTFD` (`drm.h:1001-1017,1315`). Whether XRT exposes the syncobj, and how per-command `seq` maps to timeline points, is UNVERIFIED | FENCE |
| Intel NPU (kernel uapi) | `DRM_IVPU_SUBMIT`, `DRM_IVPU_BO_WAIT` (blocking with timeout) (`ivpu_accel.h:15-28, 459-480`); no syncobj in the ivpu uapi | Possibly: the job's done-fence is added to each BO's reservation (`drivers/accel/ivpu/ivpu_job.c:897`) and ivpu supports PRIME export (`ivpu_drv.c:613-640`), so `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` (`include/uapi/linux/dma-buf.h:90-119`) on an exported BO could produce a sync_file. UNVERIFIED, and the Level Zero user driver hides the BOs | FUTURE through L0/OpenVINO |
| Qualcomm Hexagon (FastRPC dspqueue) | dspqueue packets | No; packet callback or blocking `dspqueue_read` with timeout (llama.cpp ggml-hexagon/htp-drv.cpp:49-75; ggml-hexagon.cpp:1730-1738) | FUTURE |
| Android LiteRT | `LiteRtEvent` | Yes: `LiteRtEventTypeSyncFenceFd` (LiteRT@bf49eb6:litert/c/litert_event_type.h:25-31) | FENCE |
| Huawei CANN | `aclrtStream` | llama.cpp only uses `aclrtSynchronizeStream` (ggml-cann.cpp:2197-2218); fd UNVERIFIED | BLOCKING |

Vulkan SYNC_FD details that matter for an implementation:

- A fence may only be exported once its signal operation is pending or done
  (VUID-VkFenceGetFdInfoKHR-handleType-01454, `synchronization.adoc:2416-2420`).
- Exporting with copy transference resets the fence (`:3048-3050`).
- `pFd` may be `-1` if the fence had already signalled (`:2375-2377`); treat that as done.
- Export: submit, then `vkGetFenceFdKHR`, then hand the fd to libxtc.

ggml's multi-device code enables its SYNC_FD path only on Mesa drivers (RADV, Intel ANV, NVK;
llama.cpp ggml-vulkan/ggml-vulkan-comm.cpp:293-311). Behaviour on NVIDIA's and AMD's proprietary
drivers is UNVERIFIED.

### 3.2 Per backend

#### CUDA (NVIDIA)

- **Programming model:** streams and kernels in CUDA C++ (nvcc or NVRTC); cuBLAS/cuBLASLt for
  GEMM; CUDA Graphs to replay a decode step.
- **Completion:** see 3.1.
- **Memory:**
  - discrete VRAM;
  - pinned host memory with `cudaMallocHost`, or `cudaHostRegister` on an existing mapping. ggml
    registers its mmap read-only (llama.cpp ggml-cuda/ggml-cuda.cu:5680-5695);
  - managed memory (`cudaMallocManaged`, enabled in ggml by `GGML_CUDA_ENABLE_UNIFIED_MEMORY`,
    ggml-cuda.cu:187-200; docs/build.md:318);
  - integrated parts such as Jetson and GB10 are UMA (UNVERIFIED for specific SKUs).
- **Minimal davros backend:**
  - device enumeration and memory query;
  - VRAM buffers and pinned staging;
  - quantized GEMV kernels for the GGUF types in use (Q4_K, Q6_K, Q8_0, F16) plus I2_S;
  - RMSNorm, RoPE, SiLU-mul, softmax and attention over the KV cache (flash-decoding style);
  - cuBLAS for prefill GEMM after dequantizing tiles to F16/BF16;
  - event plus host-function completion.
- **Licensing:** the CUDA Toolkit is proprietary. The EULA lists `libcudart(_static)`,
  `libcublas(_static)`, `libcublasLt(_static)` and `libnvrtc` as redistributable with
  applications (docs.nvidia.com/cuda/eula, Attachment A). Linking from MIT code is allowed;
  shipping those libraries brings their EULA terms. Build it as a separate shared module (see 4.6).
- **Platforms:** Linux and Windows. No macOS. CUDA on FreeBSD and illumos is UNVERIFIED (assume
  none).
- **How llama.cpp does it:** `ggml/src/ggml-cuda/` has 288 files and about 49.8k lines:
  - `mmq.cu` (int8 MMA quantized matmul) and `mmvq` (mat-vec);
  - `fattn*.cu` (flash attention);
  - 121 template-instance files;
  - cuBLAS for float GEMMs (`ggml-cuda.cu:1788-1815`);
  - graph capture and launch (`:3113-3142`);
  - cross-stream events (`:2979-2985`, `:5193-5215`).

  HIP builds the same `.cu` sources (`ggml-hip/CMakeLists.txt:60-70`, `vendors/hip.h`), and so
  does MUSA.

#### ROCm / HIP (AMD)

- **Programming model and completion:** the same as CUDA, through HIP's mirrored API
  (`hipEventQuery` `:3568`, `hipLaunchHostFunc` `:7275`).
- **Memory:** discrete GPUs, plus APUs with unified memory. ggml calls `hipMallocManaged`
  followed by a coarse-grain advise (`ggml-cuda.cu:191-200`).
- **Licensing:** HIP is MIT, hipBLAS is MIT, rocBLAS is MIT-style and hipBLASLt is MIT (GitHub
  license API / LICENSE.md in each repo).
- **Platforms:** Linux: Ubuntu 22.04/24.04, RHEL 8.10-10.1, SLES 15 SP7, Debian 12/13, Oracle
  Linux 8-10 (rocm.docs.amd.com install-on-linux system requirements, ROCm 7.14 page). Windows
  through the HIP SDK, a subset (rocm.docs.amd.com install-on-windows).
- **Minimal backend:** if the CUDA backend is written in the HIP-compatible subset, HIP comes
  nearly free. That is ggml's approach.

#### Metal (Apple)

- **Programming model:**
  - command queues and buffers, compute encoders, and MSL kernels compiled at run time from
    source or from an embedded metallib (llama.cpp ggml-metal/ggml-metal-device.m:353, 464-518);
  - the host side needs Objective-C (or metal-cpp, which is C++). For davros that is one `.m`
    translation unit, a language-policy decision against the "100 % C" goal in
    `docs/ai/project-overview.md`.
- **Completion:** see 3.1. ggml uses `MTLSharedEvent` signal/wait and
  `waitUntilSignaledValue` (`ggml-metal-device.m:1447-1500`) and splits command-buffer encoding
  across `n_cb` threads (`ggml-metal-context.m:488-518`).
- **Memory:**
  - UMA. `MTLStorageModeShared` is "allocated in system memory" and shared by CPU and GPU (Apple
    docs);
  - `makeBuffer(bytesNoCopy:length:...)` wraps a page-aligned existing allocation (Apple docs).
    ggml uses it to map the model file with no copy (`ggml-metal-device.m:2188, 2257`;
    `ggml-metal.cpp:813-821`, `buffer_from_host_ptr`);
  - residency sets on macOS 15+ (`ggml-metal-device.m:19`).
- **Licensing:** a system framework, so nothing to redistribute.
- **Platforms:** macOS and iOS only. libxtc runs there on kqueue but without
  `XTC_HAVE_ACCEL`, so the backend uses FUTURE.
- **Minimal backend:** a shared buffer over the mmap; MSL kernels for GEMV per quant type,
  norm, RoPE, attention and SiLU; one command buffer per layer range; completion handler →
  promise.
- **How llama.cpp does it:** `ggml-metal/` has 56 files and about 34.8k lines:
  - `ggml-metal.cpp` (backend interface);
  - `-device.m` (device, buffers, events, pipelines);
  - `-context.m` (encoding);
  - `-ops.cpp` (op encoders);
  - `-fusion.cpp`;
  - `kernels/*.metal` (41 files).

  It does not use Metal Performance Shaders (no MPS references in `ggml-metal/`).

#### Vulkan

- **Programming model:** compute pipelines from SPIR-V. GLSL is compiled by `glslc` at build
  time; ggml has 155 `.comp` shaders (`ggml-vulkan/CMakeLists.txt:9`,
  `vulkan-shaders/`). Explicit queues, descriptor sets and push constants. Cooperative matrix
  (`VK_KHR_cooperative_matrix`, NV coopmat2) for tensor cores (`ggml-vulkan.cpp:96-139`).
- **Completion:** `VkFence` and timeline semaphores (`ggml-vulkan.cpp:902-963`). ggml waits with
  `waitForFences` and then spin-polls (`:339-350`). For davros, export a SYNC_FD (3.1).
- **Memory:**
  - discrete or UMA. ggml prefers host-visible device-local memory on UMA so tensors can be
    used in place (`ggml-vulkan-buffers.cpp:223-246`);
  - imports host pointers with `VK_EXT_external_memory_host` (`:373`;
    `buffer_from_host_ptr` at `ggml-vulkan.cpp:16396`).
- **Licensing:**
  - Vulkan-Headers: Apache-2.0 or MIT per file (LICENSE.md);
  - Vulkan-Loader: Apache-2.0 for most files (LICENSE.txt);
  - glslang/shaderc licenses are mixed; UNVERIFIED in detail, and only needed at build time.
- **Platforms:** Linux, Windows and Android natively; macOS through MoltenVK (ggml documents it,
  docs/build.md:569-571); FreeBSD through Mesa (UNVERIFIED for compute); illumos UNVERIFIED.
  llama.cpp runs Vulkan CI on the llvmpipe/lavapipe CPU driver on GitHub runners
  (`.github/workflows/build-vulkan.yml:99-112`), which davros can copy.
- **Minimal backend:** instance, device and queue selection; buffer import or alloc; about 15
  shaders (GEMV per quant type, RMSNorm, RoPE, attention, elementwise, MoE gather); fence export.
- **How llama.cpp does it:** `ggml-vulkan/` has 170 files and about 41k lines.

#### SYCL / Level Zero (Intel GPU)

- **Programming model:**
  - SYCL is C++ (DPC++) on top of Level Zero. ggml-sycl uses oneDNN matmul and oneDNN flash
    attention (`ggml-sycl.cpp:52, 105, 161-176`), `sycl::malloc_host` staging (`:861`) and
    event `.wait()` (`:892`);
  - Level Zero itself is a C API: command lists (immediate or regular), queues, events, fences,
    and modules created from SPIR-V or native binaries. A C-only davros could drive Level Zero
    directly with kernels compiled offline to SPIR-V. The toolchain for that (clang
    `-target spirv64` from OpenCL C, or `ocloc`) is UNVERIFIED.
- **Completion:** see 3.1. The Intel extension `ZEX_intel_experimental_event_sync_mode` offers
  low-power and interrupt-based host waits (compute-runtime@9e866e5:level_zero/include/level_zero/ze_intel_gpu.h:171-193),
  but those are still blocking calls.
- **Memory:**
  - `zeMemAllocHost`, `Shared` and `Device` (`ze_api.h:7641-7747`);
  - dma-buf import and export for memory (`ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF`, `:449`);
  - Lunar Lake's Arc iGPU is UMA. 14_hetero_batching uses `CL_MEM_USE_HOST_PTR` to avoid a
    driver crash on readback (libxtc-examples 14_hetero_batching/README.md "Driver notes").
- **Licensing:** Level Zero loader MIT, compute-runtime MIT, oneDNN Apache-2.0, oneMath
  Apache-2.0. intel/llvm's license is reported as NOASSERTION by GitHub (UNVERIFIED; LLVM
  projects are normally Apache-2.0 with LLVM exception).
- **Platforms:** Linux and Windows.
- **How llama.cpp does it:** `ggml-sycl/` has 177 files and about 52.4k lines, and the widest
  quant coverage of any GPU backend in `docs/ops/SYCL.csv`.

#### OpenCL

- **Programming model:** C API with OpenCL C kernels compiled at run time. Universal, and a good
  fit for davros's C99 rule.
- **Completion:** see 3.1. 13_gpu_batching notes that "OpenCL does not portably export a
  sync_file fd, so FUTURE is the portable path" (README.md:33). The extension above fixes that
  where a driver provides it. Which drivers do (Intel NEO, rusticl) is UNVERIFIED.
- **Memory:** UMA on mobile and iGPUs (`CL_MEM_USE_HOST_PTR`), discrete elsewhere; SVM in 2.0+.
- **Licensing:** Khronos headers and ICD loader are Apache-2.0.
- **Platforms:** Linux, Windows, Android, macOS (deprecated by Apple; UNVERIFIED citation),
  FreeBSD through pocl or rusticl (UNVERIFIED).
- **How llama.cpp does it:** `ggml-opencl/` has 276 files and about 98.6k lines including
  kernels. It is tuned for Qualcomm Adreno (`ggml-opencl.cpp:21-27, 279-330`), and its docs list
  Windows 11 Arm64 Snapdragon and Linux WSL2 Intel as supported hosts
  (docs/backend/OPENCL.md:35-39).

#### Intel NPU (Lunar Lake "AI Boost", wixi)

Correction 2026-11-15: earlier drafts put this NPU on floki. floki is an Alder Lake i7-12800H
(Iris Xe and an RTX 3070 Ti) with no NPU; the Lunar Lake host is wixi (Core Ultra 7 258V),
which runs WSL2 today, where `/dev/accel` does not exist.

- **Stack:**
  - kernel `intel_vpu` (drivers/accel/ivpu) exposing `/dev/accel/accel*`;
  - user-mode driver `libze_intel_npu.so` (Level Zero) plus the driver compiler
    `libnpu_driver_compiler.so` (linux-npu-driver@a7d2e50:docs/overview.md:15-33);
  - work is submitted as **graphs**: `zeGraphCreate` takes OpenVINO "ngraph lite" IR or a
    precompiled blob (`ZE_GRAPH_FORMAT_NGRAPH_LITE` / `NATIVE`, level-zero-npu-extensions@2452755:ze_graph_ext.h:64-65),
    then `appendGraphExecute` (`:348`);
  - compiled graphs are cached in `~/.cache/ze_intel_npu_cache` (overview.md:97-101).

  There is no public way to write NPU kernels by hand, so a davros NPU backend means building a
  graph, in practice through OpenVINO: `ov_core_read_model_from_memory_buffer`,
  `ov_core_compile_model` (openvino `ov_core.h:190-211`), then the infer-request async API.
- **Constraints observed by llama.cpp's OpenVINO backend:**
  - the NPU runs a **static graph** with a fixed prefill chunk (default 256), stateless only;
    `-np > 1` is not supported;
  - Q4_0 is the main quant, and Q6_K is requantized to Q4_0_128;
  - it was validated on a Core Ultra 5 238V (Lunar Lake) with NPU driver 1.38.0;
  - Llama-3.x, Qwen2.5/3, Phi-3/4-mini, Mistral and Gemma-3-4B pass on NPU; Qwen3.5 fails;

  (llama.cpp docs/backend/OPENVINO.md:64-68, 100-145, 716-721, 797-803).
- **Completion:** see 3.1.
- **Memory:** UMA. The ivpu uapi has `BO_CREATE_FROM_USERPTR` (`ivpu_accel.h:28`).
- **Licensing:** driver MIT, OpenVINO Apache-2.0.
- **Platforms:** Linux and Windows.
- **What already ran:** libxtc-examples 14 ran only a Level Zero copy chain on the NPU,
  not inference. Its README says this outright, and says the current backends were not re-run
  on hardware after their last change.

#### Apple Neural Engine (Core ML)

- **Access:** there is no public ANE API. Core ML runs `.mlpackage`/`.mlmodelc` models with
  `MLComputeUnits` set to `.all` or `.cpuAndNeuralEngine` (Apple MLComputeUnits docs). Stateful
  models (`MLState`, macOS 15+) can hold a KV cache (Apple MLState docs).
- **Getting a model in:** models have to be converted offline with coremltools (Python,
  BSD-3-Clause). GGUF cannot be fed directly.
- **Prior art:** whisper.cpp uses Core ML only for the Whisper encoder (whisper.cpp README.md:178-201).
- **Not checked:** ANE operator, precision (fp16) and shape limits, and whether it helps LLM
  decode, which is bandwidth-bound. Both UNVERIFIED.
- **Fit:** vision and audio encoders, not decode.

#### Qualcomm Hexagon NPU

Two routes:

1. **Direct HTP, as `ggml-hexagon` does:**
   - FastRPC sessions and `dspqueue` request/response queues (`htp-drv.cpp:44-104`;
     `ggml-hexagon.cpp:1730-1813`);
   - `rpcmem_alloc2` shared buffers and `fastrpc_mmap` (`:440, :480`);
   - DSP-side kernels in C with HVX/HMX (`ggml-hexagon/htp/*.c`, 125 files and about 65k lines);
   - built with Hexagon SDK 6.7 in Qualcomm's toolchain containers
     (docs/backend/snapdragon/README.md).
2. **QNN/QAIRT through LiteRT.** The SDK is downloaded from Qualcomm's software center
   (LiteRT `litert/vendors/qualcomm/doc/QAIRT_SDK.md:10-13`). License terms UNVERIFIED (assume
   proprietary).

- **Platforms:** Android, Linux on Snapdragon and Windows on Snapdragon.
- **Memory:** shared, UMA.
- **Relevance:** low for davros's current users.

#### AMD XDNA (Ryzen AI NPU)

- **Kernel:** the `amdxdna` driver is mainline since Linux 6.14; the out-of-tree build needs
  6.10+. The XRT shim library comes from the xdna-driver repo (xdna-driver@2bc39e0:README.md:24-46).
- **uapi:** hardware contexts with a syncobj, `EXEC_CMD` returning `seq`, `WAIT_CMD`
  (`amdxdna_accel.h:84-97, 264-290, 718-760`).
- **Programming routes:** IREE-AMD-AIE (MLIR compiler and HAL driver; Linux and Windows CI,
  nod-ai/iree-amd-aie README.md:1-2, 42-120), or Ryzen AI Software with ONNX Runtime VitisAI
  (amd/RyzenAI-SW README; Windows-centric).
- **Licensing:** XRT userspace Apache-2.0, kernel driver GPL-2.0, firmware binary-only
  (`LICENSE.amdnpu`).
- **Why it matters:** it is the only NPU with a documented path from its kernel uapi to a
  pollable fd, which makes it a clean libxtc FENCE case. The XRT details are UNVERIFIED.

#### ONNX Runtime as a meta-backend

- **API:** C API; execution providers for CUDA, TensorRT, ROCm/MIGraphX, OpenVINO, QNN, CoreML,
  DirectML and VitisAI; `RunAsync` with a callback; an EP plugin API with `OrtSyncStream` and
  sync notifications (`onnxruntime_ep_c_api.h:139-191`). MIT.
- **Costs:**
  - every model has to be an ONNX graph, so davros would need an exporter per architecture;
  - KV cache becomes graph I/O;
  - ORT's 4-bit format (contrib `MatMulNBits`, UNVERIFIED name and layout) is not GGUF, so
    weights must be converted;
  - a large dependency.

  It overlaps OpenVINO for Intel and adds little that the native backends would not.

#### IREE as a meta-backend

- **What it is:** an MLIR compiler plus a C runtime HAL with local-task (CPU), Vulkan, CUDA,
  HIP, Metal and external drivers (amdxdna). It has the best fence story of any option here
  (3.1). Apache-2.0.
- **Costs:** models must be compiled ahead of time from MLIR (StableHLO, torch or ONNX), and
  there is no GGUF quant support. It does not suit a GGUF-first engine except as the route to
  XDNA.

### 3.3 Quant coverage in ggml's GPU backends

Rows in `llama.cpp@7d7f028:docs/ops/<backend>.csv` where `MUL_MAT` with the given `type_a` is
supported. The counts are test cases, not formats, so compare them only within a column.

| Backend | q4_0 | q4_K | q6_K | q8_0 | iq2_xxs | mxfp4 | nvfp4 | q2_0 | tq1_0/tq2_0 |
|---|---|---|---|---|---|---|---|---|---|
| CPU | 48 | 64 | 13 | 50 | 46 | 46 | 45 | 47 | 13 / 13 |
| CUDA | 41 | 40 | 10 | 42 | 40 | 40 | 0 | 0 | 0 |
| Metal | 74 | 72 | 11 | 75 | 72 | 72 | 0 | 0 | 0 (TQ2_0 appears in Metal's get_rows/cpy lists, `ggml-metal-device.m:1929`) |
| Vulkan | 45 | 42 | 11 | 46 | 42 | 43 | 42 | 44 | 0 (Vulkan has `mul_mat_vec_tq2_0` shaders, `ggml-vulkan.cpp:2965`; the CSV may predate them, UNVERIFIED) |
| SYCL | 137 | 139 | 62 | 132 | 100 | 107 | 64 | 101 | 0 |
| OpenCL | 121 | 105 | 55 | 116 | 0 | 80 | 0 | 0 | 0 |
| Hexagon | 93 | 95 | 48 | 88 | 0 | 70 | 0 | 64 | 0 |

Ternary formats (TQ1_0/TQ2_0, I2_S, PrismML Q2_0-128) are mostly absent from ggml's GPU
backends. That is the one area where davros's own kernels would cover something ggml lacks.

---

## 4. A backend abstraction for davros

### 4.1 Unit of work: a layer range, not an op

davros's forward pass is a loop of fused per-layer C functions (`forward.c:82-106`), and it
already ships a contiguous layer range to another process or host and continues with the reply
(`forward.c:85-91`; `include/distributed/dist_plan.h:4-14`). Making "run layers [a, b) for n rows"
the backend unit:

- keeps the existing fused CPU code as the CPU backend unchanged;
- makes the Phase 28 RPC worker the first non-CPU backend with no new concept;
- matches what NPUs accept (a compiled graph per chunk);
- maps one submit to one `xtc_batch` device op, so continuous batching across devices works as
  14_hetero_batching shows.

### 4.2 Interface sketch (C99)

```c
/* include/backend/backend.h -- sketch, not final */
typedef struct dv_backend dv_backend;
typedef struct dv_buffer  dv_buffer;

typedef enum { DV_WAIT_SYNC, DV_WAIT_FD, DV_WAIT_FUTURE } dv_wait_kind;
typedef struct {
    dv_wait_kind  kind;
    int           fd;       /* DV_WAIT_FD: pollable sync_file or eventfd; backend owns it */
    xtc_future_t *future;   /* DV_WAIT_FUTURE: resolved from any thread via xtc_promise_set */
    void         *token;    /* backend-private, passed back to release() */
} dv_wait;

typedef struct {
    uint32_t size, version;             /* same versioning idiom as xtc_batch_opts_t */
    char     name[32];                  /* "cpu", "vulkan0", "metal0", "npu0" */
    uint64_t mem_total, mem_free;       /* 0 = shares host RAM */
    int      uma;                       /* host pointers usable without copy */
    uint64_t gguf_types[1];             /* bit i set = native GEMV for GGUF type i (0..63) */
    uint64_t ops;                       /* DV_OP_* bits this backend implements */
    int      max_rows;                  /* 0 = dynamic; static-graph NPUs set the chunk size */
    int      can_export_fd;             /* completion can be DV_WAIT_FD */
} dv_caps;

typedef struct {                        /* one step: layers [l0,l1) for n rows */
    int l0, l1, n_rows;
    const int *pos;                     /* [n_rows] positions */
    const int *seq_slot;                /* [n_rows] KV slot per row (Phase 23 slots) */
    dv_buffer *x_in, *x_out;            /* [n_rows][dim] hidden state */
} dv_step;

typedef struct dv_backend_vt {
    int  (*caps)(dv_backend *, dv_caps *);
    int  (*buf_alloc)(dv_backend *, size_t bytes, unsigned flags, dv_buffer **);
    int  (*buf_from_host)(dv_backend *, void *ptr, size_t bytes, dv_buffer **); /* mmap import; NULL = unsupported */
    void (*buf_free)(dv_backend *, dv_buffer *);
    int  (*upload)(dv_backend *, dv_buffer *, size_t off, const void *src, size_t n);
    int  (*download)(dv_backend *, void *dst, const dv_buffer *, size_t off, size_t n);
    /* Place one layer's tensors (repack, upload or import) and build its recipe or graph. */
    int  (*load_layer)(dv_backend *, const dv_layer_desc *, int layer);
    int  (*kv_alloc)(dv_backend *, const dv_kv_desc *);       /* KV for the layers it owns */
    int  (*submit)(dv_backend *, const dv_step *, dv_wait *out); /* async; fills out */
    void (*release)(dv_backend *, dv_wait *);                  /* after the wait completes */
    void (*destroy)(dv_backend *);
} dv_backend_vt;
```

`dv_wait` maps one-to-one onto `xtc_batch_exec_t` (libxtc `xtc_batch.h:66-72`):

- `DV_WAIT_SYNC` → `XTC_BATCH_EXEC_SYNC`
- `DV_WAIT_FD` → `XTC_BATCH_EXEC_FENCE` with `fence_fd = fd`
- `DV_WAIT_FUTURE` → `XTC_BATCH_EXEC_FUTURE`

The batch scheduler (`api/batch_scheduler.c`) becomes one `xtc_batch_create_async` group per
device. `submit` runs the device op for the ready rows, and `collect` samples or hands rows to
the next device's group.

How each backend reports completion:

| Backend | Completion |
|---|---|
| CPU | `DV_WAIT_SYNC` (the thread pool runs inside `submit`), or `DV_WAIT_FUTURE` from a dedicated compute thread so the loop never blocks |
| Vulkan | `DV_WAIT_FD` (SYNC_FD export); `DV_WAIT_FUTURE` where export is unsupported |
| CUDA / HIP | `DV_WAIT_FD` via host function → eventfd on Linux; `DV_WAIT_FUTURE` elsewhere |
| Level Zero / OpenVINO | `DV_WAIT_FUTURE` via callback or a waiter thread |
| Metal | `DV_WAIT_FUTURE` via completion handler |

### 4.3 Placement and offload policy

- **Default:** full offload when weights plus KV fit in `mem_free` with a margin. Otherwise
  layer split. llama.cpp offloads the last `-ngl` layers plus the output
  (`i_gpu_start = n_layer + 1 - n_gpu_layers`, llama.cpp src/llama-model.cpp:1766-1774); copy that
  rule and its `--n-gpu-layers N|auto|all` CLI (common/arg.cpp:2781-2797). Add a `--fit` mode
  later (`arg.cpp:2860-2914`).
- **MoE:** attention and shared experts on the device, routed experts on the CPU (`--cpu-moe`,
  `--n-cpu-moe N`, and a GPU cache for hot experts, `--moe-cache-mib`; arg.cpp:2731-2756). This
  is how DeepSeek-V3-class models run on one GPU. davros's expert-hit tracking
  (`moe_ffn.c:114-115`, the "Expert Utilisation Summary" in benchmark logs) can drive which
  experts to keep on the device.
- **Per-tensor override:** a regex mapped to a device, like `-ot` (arg.cpp:2725-2729). One
  generic mechanism; the options above are presets of it.
- **UMA devices** (Metal, Arc iGPU, Strix/Lunar Lake NPUs, Jetson): `buf_from_host` over the
  existing mmap, so nothing is copied, as ggml does with `buffer_from_host_ptr` for Metal,
  Vulkan, SYCL and OpenCL (`ggml-metal.cpp:899`, `ggml-vulkan.cpp:16396`,
  `ggml-sycl.cpp:7760`, `ggml-opencl.cpp:17719`).
- **KV cache:** lives on the device that owns the layer. Prerequisite: merge the four KV layouts
  (1.2) into one descriptor (per layer: `n_kv_heads`, `k_dim`, `v_dim`, window, dtype, or
  recurrent state size).
- **The CPU SIMD path as a backend:** `submit` calls `transformer_layer_forward()` for
  [l0, l1) (`forward.c:446-454`). Weights stay where `weights_from_gguf()` puts them. After
  1.12 is fixed, the CPU backend can run concurrently with a device.

### 4.4 Op coverage: fused functions or an op graph

| Option | Pros | Cons |
|---|---|---|
| A. Keep fused per-layer C functions, one implementation per backend | Fastest CPU code today; no new IR | Cost grows as architecture families × backends (5 attention families today, about 15 after section 2); NPUs need a graph anyway; parity testing only works layer by layer |
| B. General graph IR (ggml-style: 102 ops in llama.cpp ggml.h:496-609, allocator, scheduler that splits by `supports_op`, `ggml-backend-impl.h:214-221`) | Proven; per-op tests | Rebuilding ggml; large |
| C. **Static per-architecture recipe of about 25 coarse ops**, built once at load | One description drives CPU, GPU and NPU; GPU backends fuse adjacent ops; NPU backends translate the recipe to OpenVINO IR; per-op parity tests | New code (M); the CPU path has to be checked op by op against today's fused path |

Recommendation: **C**. The CPU backend keeps the current fused functions as a fast path, and the
recipe interpreter is used where no fused path exists. That is also the way to add the section 2
architectures without writing a sixth attention file.

Starting op list:

- matmul(quant type);
- matmul-id (MoE gather);
- RMSNorm, LayerNorm;
- RoPE(layout, scaling, factors, partial);
- attention(GQA, MLA-absorbed, window, sinks, softcap);
- SiLU-mul, GELU-mul, ReLU², SwiGLU-OAI;
- add, scale, softmax, top-k router;
- get-rows (embedding);
- SSM scan, conv1d-causal, delta-net step;
- copy-to-KV.

### 4.5 Write kernels or link libraries

| Choice | License | Fit |
|---|---|---|
| Write davros kernels (CUDA C, MSL, GLSL→SPIR-V, OpenCL C) | own (MIT) | Full control; ternary/I2_S on GPU is unique. Scale: ggml-cuda about 50k lines, ggml-vulkan about 41k, ggml-metal about 35k (counted at 7d7f028) |
| Port ggml kernels (MIT) | MIT, attribution in NOTICE | Fastest route to correct Q4_K/Q6_K/Q8_0/IQ kernels; same block layouts as GGUF |
| Link ggml as a "compat" backend through its C API (`ggml-backend.h`) | MIT | Broad coverage immediately (CUDA, HIP, Metal, Vulkan, SYCL, OpenCL, Hexagon, OpenVINO, CANN); reduces davros to a front end over ggml for those devices. An owner decision, given the from-scratch goal |
| cuBLAS / hipBLAS / hipBLASLt for prefill GEMM | NVIDIA EULA (redistributable components); MIT for AMD | Prefill only; decode GEMV over quantized weights is bandwidth-bound and needs custom kernels anyway (that is why ggml has `mmvq`/`mmq`) |
| Metal Performance Shaders | system framework | ggml does not use it; F16/F32 only (UNVERIFIED for quantized types) |
| oneDNN | Apache-2.0 | Intel GPU GEMM and flash attention (ggml-sycl uses both) |
| FlashAttention | BSD-3-Clause | CUDA C++ templates; Ampere/Hopper (UNVERIFIED per version); prefill attention |
| FlashInfer | Apache-2.0 | CUDA C++ header-only plus JIT; paged decode attention |

Licensing notes:

- davros is MIT except `src/math/ternary_matmul_lut_avx512bw.c`, which is LGPL-3.0-or-later
  (`NOTICE`). A GPU port of that LUT algorithm would be a derivative and has to stay
  LGPL-3.0-or-later, or be written independently.
- Every library above is compatible with MIT source distribution.
- CUDA libraries carry the NVIDIA EULA when shipped.

Recommendation:

1. Port ggml's quantized GEMV and dequant kernels for the formats davros uses (Q4_K, Q6_K, Q8_0,
   F16, later IQ4 and MXFP4) into davros's Vulkan and Metal backends, with attribution.
2. Write ternary/I2_S kernels in-house.
3. Use cuBLAS/hipBLAS for prefill GEMM on CUDA/HIP.
4. Keep the "link ggml" option as a fallback if the per-backend effort is not staffed.

### 4.6 Packaging

ggml loads backends as shared modules (`GGML_BACKEND_DL`, `ggml-backend-impl.h:248-277`). Do the
same: build `libdavros-backend-{vulkan,metal,cuda,openvino}.so` and `dlopen` them at start. Then
the main binary stays one portable, MIT-only executable (`make dist`), and proprietary runtimes
are loaded only where they are installed.

### 4.7 Testing

- **Per-op parity:** each recipe op on each backend against the CPU reference, using normalized
  MSE like ggml's `test-backend-ops` (default threshold 1e-7, llama.cpp
  tests/test-backend-ops.cpp:326, 1265-1267). Loosen it per op only with a recorded reason
  (fp16 accumulation, int8 activation quantization).
- **Per-layer parity:** reuse the `DBG_DUMP` hidden-state dumps that already exist
  (`core/debug.h`, used throughout `forward.c`) to diff the CPU and device runs layer by layer
  on one prompt.
- **End to end:** perplexity within 0.5 % of the CPU backend on the
  `ACCURACY_PARITY_2026-10-19.md` text, plus KL divergence of the token distributions (llama.cpp
  `tools/perplexity/perplexity.cpp:175-191`). Exact greedy-token equality is too strict across
  backends because floating-point reduction order differs; report top-1 agreement.
- **CI:**
  - Vulkan on lavapipe on ubuntu runners (llama.cpp `build-vulkan.yml:99-112`);
  - Metal on the existing macOS job (`.github/workflows/ci.yml:79-81`); whether GitHub macOS
    runners expose a usable Metal device is UNVERIFIED;
  - Level Zero and NPU as a manual gate on wixi;
  - CUDA on a self-hosted or cloud runner when that backend exists.
- **Concurrency:** extend 14_hetero_batching's self-test idea. A fake backend that completes
  through each `dv_wait` kind, run under libxtc's simulator where possible (FUTURE kind only).

---

## 5. Prioritized roadmap

| Step | Work | Effort | Why now |
|---|---|---|---|
| 0a | Loader hygiene: B4 (key_length everywhere, shape checks, refuse unknown arch/tensors), Q2_0 group detection, MoE dequant default fix, Q8_0/Q5 zero-copy in the generic loader, refuse Qwen3.5 non-Q2_0 with a clear message until B19 | S | Today these give wrong output without an error; cheap to fix |
| 0b | Tokenizers B1 + B2, with llama.cpp's vocab tests as unit tests (the probe in 1.6 is a ready harness) | M | Blocks Llama 2, Mistral, Gemma, Phi-3, BERT, DeepSeek |
| 0c | Jinja B3, with llama.cpp's 75-template corpus as tests | M | Blocks gpt-oss, Gemma 4, Kimi, tool calling |
| 0d | Reentrancy (1.12) and KV-layout unification | M | Prerequisite for any concurrent device |
| 1 | Models, CPU first: Llama 3.x (B11), Mixtral/Llama 4-light (B13), Gemma 2/3 (B6-B9), Phi-3/4-mini (B5, B11), GPT-OSS (B6, B9, B12, B13, B16), OLMo2/Granite/Command-R (B7, B8, B10), embeddings (B20) | M each, about L in total | Covers most of what users download; every block is a CPU reference for later backends |
| 2 | Backend core: `dv_backend` vtable, CPU backend wrapper, layer-range submit, recipe for the dense family, xtc_batch async integration, parity harness, `dlopen` packaging | M | Needed before the first GPU backend |
| 3 | **Vulkan** backend (dense family first: Q4_K, Q6_K, Q8_0, F16, I2_S; then MoE gather) | M-L | Portable across NVIDIA/AMD/Intel GPUs on Linux and Windows, and runs on wixi's Arc iGPU (Xe2 support in Mesa ANV is UNVERIFIED); pollable SYNC_FD on Mesa matches libxtc's FENCE path; CI without GPU hardware via lavapipe |
| 4 | **Metal** backend | M-L | Apple users; UMA plus `bytesNoCopy` over the mmap avoids copies; first needs NEON kernels for k-quants (B23) so the CPU reference and fallback on Mac are usable |
| 5 | DeepSeek-V3/R1/Kimi-K2: B14a/B14b/B15, split GGUF, MoE CPU offload with GPU attention | L | Depends on steps 2-4 to be practical; a strong use of davros's MoE CPU work |
| 6 | **CUDA** backend (HIP from the same sources); cuBLAS for prefill | L | Servers; highest performance per device, but proprietary toolchain and no native fd |
| 7 | **Intel NPU via OpenVINO** on wixi: compile the recipe for a small dense model (Qwen3-0.6B / Llama-3.2-1B, Q4_0) or prefill chunks only; FUTURE completion | M-L, experimental | Hardware is available; llama.cpp shows these models pass on a Lunar Lake NPU; static-graph limits keep it as an offload device, not the main path |
| 8 | Safetensors + config.json loader; FP8 and MXFP4 import; AWQ/GPTQ repack | M + S-M | New releases ship in safetensors first |
| 9 | Vision done properly (B21, mmproj GGUF), then Whisper (B22) | L each | The current vision code has to be rewritten first |
| Deferred | Core ML/ANE (encoders only), Hexagon (Android is not a target), XDNA (watch it; it has a real fd path), ONNX Runtime and IREE (no GGUF quant support; need per-model graph export), RWKV, DeepSeek-V3.2/V4 sparse attention, Gemma 4 extras | — | Low value or high cost for current users |

Why Vulkan before Metal and CUDA:

- It reaches the most hardware with one backend.
- It is the only GPU API with a documented pollable fence, which matches libxtc's design.
- It can be tested in CI without GPUs.
- It runs on the Lunar Lake machine available now.

Metal is second because Apple users cannot use Vulkan without MoltenVK, and the davros CPU path
is weak on ARM until B23 lands. CUDA is third: the speed is highest, but so are the toolchain
and licensing costs, and the backend has the most competition. If an Apple development machine
is available, steps 3 and 4 can run in parallel because they share the backend core and the
ported kernel logic.

---

## 6. Unverified items and gaps

- Behaviour of Gemma, Phi-3, Mistral-Nemo, Mixtral, Llama 3.x and new-format DeepSeek GGUFs in
  davros was inferred from reading the loader. No such file was run.
- How much ignoring `rope_freqs` changes Llama 3.x output at short context.
- Root cause of the 29 Jinja failures, beyond the exception text.
- Vulkan SYNC_FD export on NVIDIA and AMD proprietary drivers, on MoltenVK, and on Windows.
- Which OpenCL drivers implement `cl_khr_external_semaphore_sync_fd`.
- Whether wixi's compute-runtime implements `zeCommandListAppendHostFunction`.
- The ivpu dma-buf → sync_file path; the XDNA syncobj point semantics and XRT exposure.
- ANE operator and precision limits; Core ML performance for LLM decode.
- Qualcomm QAIRT / Hexagon SDK license terms.
- Whether GitHub macOS runners give Metal GPU access.
- Mesa ANV and Vulkan compute status on Lunar Lake Xe2.
- License specifics of glslang/shaderc and intel/llvm.
- Performance claims of any kind for GPU backends. None were measured for this report.
