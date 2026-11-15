# ds4 (DwarfStar) evaluation against davros

Date: 2026-11-15.  Read-only review of ~/src/ds4 and davros master `36b1dbf`.

Source tree: ~/src/ds4 (origin https://github.com/antirez/ds4.git, per `.git/config`).
The local copy has no git objects (`.git` holds only config, description, and info), so I
could not read history, commit counts, or tags.  Everything below comes from reading files;
nothing was built or run.  "Inferred" marks conclusions I drew rather than read.

## 1. What ds4 is

**Purpose.**  "DwarfStar aims to be the best way to run a few excellent large language models
on consumer hardware" with "a small native inference engine optimized first for DeepSeek V4
Flash" plus GLM 5.2/5.3, GLM 5.3 Flash, DeepSeek V4 PRO, and Qwen3.8 Flash Next.  It is
"deliberately narrow, not a general GGUF runner: you need to use the GGUF files the project
produces" (README.md, opening paragraphs).  Model support is "intentionally opportunistic": a
model "may be removed when a better replacement arrives" (README.md, Supported hardware).
AGENT.md:3 calls `ds4.c` "a DeepSeek V4 Flash specific inference engine".  Lead author is
Salvatore Sanfilippo (antirez) (README.md, "How to use this project?" and Logo sections).
The README says it was built "with strong assistance from AI coding agents" (README.md, AI
full disclosure).

**License.**  MIT, copyright "The ds4.c authors", "The ggml authors", and "DeepSeek"
(LICENSE:1-5).  `licenses/Apache-2.0.txt` covers some vendored material (inferred: likely
third_party/iris or tokenizer data; not checked).  It does not link GGML but retains GGUF
quant layouts, CPU quant/dot logic, and some kernels from llama.cpp (README.md,
Acknowledgements); CUDA vendors llama.cpp's mmq prefill tier under `cuda/mmq/` (Makefile:53-55).

**Size (wc -l, this snapshot).**

| Area | Lines |
| --- | ---: |
| `ds4.c` (loader, tokenizer, CPU reference, Metal graph scheduling, sessions, KV payloads; AGENT.md:33) | 89,775 |
| `ds4_metal.m` + `metal/*.metal` | 54,440 + 37,931 |
| `ds4_cuda.cu` + per-model `.cuh` + `cuda/` (incl. vendored mmq) | 36,457 + ~3,800 + 37,341 |
| ROCm (`ds4_rocm*.cu` + `rocm/`) | ~1,000 + 32,248 |
| `ds4_server.c` (HTTP server) | 23,203 |
| `ds4_agent.c` (native coding agent TUI) | 13,635 |
| `ds4_distributed.c` (pipeline / network) | 8,437 |
| `ds4_tp.c` + `ds4_tp.h` (tensor parallel) | 3,960 + 350 |
| `ds4_eval.c` + cases | 4,998 + 1,118 |
| `ds4_cli.c`, `ds4_web.c`, `ds4_kvstore.c`, `ds4_image.c`, `ds4_bench.c` | 2,438, 1,454, 1,352, 1,204, 1,062 |
| `ds4_engram.c`, `ds4_ssd.c`, `ds4_prompt_prefix.c`, `ds4_layer_pack.c` | 680, 215, 249, ~150 |
| Expert hotlist tables (`ds4_streaming_hotlist*.inc`) | 19,843 |
| `tests/` (163 files; C only) | 41,469 C |
| `gguf-tools/` (quantizers, converters, imatrix) | 18,669 |

Top-level C/CUDA/ObjC alone totals 284,404 lines.  Measured the same way for both trees
(C, C++, CUDA, Objective-C, Metal, GLSL and `.inc` files, excluding tests, tools and vendored
code): ds4 holds 394k lines, davros's `src/` and `include/` 86k at 36b1dbf.  ds4 is about 4.6x
larger while covering far fewer model families.

**Build targets.**  `make` on macOS builds the Metal binaries `ds4`, `ds4-server`,
`ds4-bench`, `ds4-eval`, `ds4-agent` (Makefile:78, 80-83).  On Linux: `make cuda-spark`
(sm_121, DGX Spark/GB10), `make cuda-generic` (`CUDA_ARCH=native`), `make cuda CUDA_ARCH=sm_N`,
`make strix-halo` / `make rocm` (gfx1151, hipBLAS/hipBLASLt/rocBLAS), and `make cpu`
(`-DDS4_NO_GPU`) (Makefile:398-436, 924-943).  C99 with `-O3 -ffast-math -march=native`
(Makefile:15); "Do not introduce C++" (AGENT.md, Quality Rules), although the vendored mmq
and the CUDA/ROCm files are C++ by necessity (Makefile:66 builds mmq with `-std=c++17`).

**Maturity.**  "Very fast changing. Consider it beta quality" (README.md, Status).  The
release gate `QA_BEFORE_RELEASES.md` is 19 sections and ~147 KB covering Metal, PRO, GLM, SSD
streaming, CUDA/Spark, ROCm, distributed, disk KV, server APIs, agent, downloads, power,
speed regression, V4.1, and Qwen3.8 (QA_BEFORE_RELEASES.md section headings), run on named
hosts (two M5 Max Macs, two DGX Sparks over 200 Gb/s RoCE, a Strix Halo;
QA_BEFORE_RELEASES.md:17-38).  CONTRIBUTING.md requires correctness and speed checks for any
backend-touching PR, and "the only acceptable regression speed is when an important
correctness bug is fixed".  Testing is integration-heavy against model weights (official
DeepSeek continuation logprob vectors, long-context recall, tool-call quality;
CONTRIBUTING.md:40-52).  No CI configuration is present in the tree (inferred from the
directory listing: no `.github/`, no `.forgejo/`).

## 2. Models it runs, and models it cannot run

### What it runs

The loader recognises exactly four model families and seven fixed shapes, compiled in as
constant tables (ds4.c:526-541, shapes at ds4.c:602, 640, 677, 715, 759, 803, 842).  A GGUF
must match one of these shapes field by field or it is rejected: for DeepSeek4 the loader
compares ~22 metadata values against `DS4_SHAPE_FLASH` and `DS4_SHAPE_PRO` and otherwise dies
with "unsupported DeepSeek4 shape" (ds4.c:6510-6540).  Shape values such as
`n_layer = 43`, `n_embd = 4096`, `n_vocab = 129280` sit in the table, not read from the file
(ds4.c:602-612).  Some files are pinned further, e.g. Vision Experimental must carry source
revision `e46e16bf...` (ds4.c:6705-6722).  Architecture strings checked: `deepseek4` (implied
by the `deepseek4.*` keys), `deepseek41`, `deepseek41-dspark`, `deepseek4-vision`, `glm-dsa`,
`glm5-next`, `glm5-next-vision`, `qwen4exp`, and `clip` (grep of `ds4_streq(arch, ...)` in
ds4.c).

| Model | GGUF targets (download_model.sh) | Backends (docs) |
| --- | --- | --- |
| DeepSeek V4 Flash (0731) | `ds4f-q2` (~81 GiB), `ds4f-q2-q4`, `ds4f-q4`, `ds4f-mxfp4` | Metal, CUDA (incl. Ada, multi-GPU, in-process TP), ROCm (docs/MODELS.md "DeepSeek V4"; docs/CUDA_MULTI_GPU.md) |
| DeepSeek V4 Flash Vision Experimental | `ds4f-vision-q2`, `-q2-q4`, `-mxfp4`, encoder | Metal, single-GPU CUDA, ROCm (docs/MODELS.md "Vision") |
| DeepSeek V4 PRO (0813) | `pro-q2-imatrix` (512 GB resident or SSD streaming), `pro-q4-split` (pipeline) | Metal primarily (docs/MODELS.md table; QA section 5 "Metal PRO Path") |
| DeepSeek V4.1 Flash (1017) | `ds41f-q2` 341 GiB file / 152 GiB main weights, `ds41f-q4`, `ds41f-mxfp4`; all include 189 GiB Engram tables | Metal (text + vision); CUDA text (Spark, SSD streaming or 2-Spark resident shards); ROCm single-host text with SSD streaming; no pipeline; vision Metal-only (docs/MODELS.md "DeepSeek V4.1 Flash") |
| GLM 5.3 Flash | `glm53-q2` (90 GiB), `glm53-q4` (178 GiB); `glm53-fp8` packaged but "inference not implemented" | Metal, CUDA, ROCm; built-in MTP (docs/MODELS.md "GLM 5.3 Flash") |
| Full GLM 5.3, GLM 5.2 | `glm53-full-q2` (~197 GiB), `glm-antirez-iq2xxs/q2/q4`, `glm-unsloth-q4` | Metal, CUDA, ROCm (docs/MODELS.md "Full GLM 5.3 and GLM 5.2") |
| Qwen3.8 Flash Next (+ "mini" shape) | `qwen38-q2` 137 GiB file (41.73 GiB main/MTP + 95.37 GiB BF16 n-grams on disk), `qwen38-q4k` | Metal and single-GPU CUDA incl. Spark; no TP, no pipeline, SSD streaming Metal-only, no ROCm (docs/QWEN38_FLASH_NEXT.md:322-327) |

Vision encoders are separate GGUFs per model (DeepSeek encoder, GLM 5.3 encoder, and
llama.cpp's Q8_0 mmproj for Qwen3.8; docs/MODELS.md "Vision").

**Weight formats.**  GGUF only, with tensor types F32, F16, BF16, Q4_0, Q4_1, Q8_0, Q2_K,
Q4_K, Q5_K, Q6_K, Q8_K, IQ2_XXS, MXFP4, I8, I32 (enum at ds4.c:2452-2466).  In practice the
supported mixes are the project's own recipes: Flash Q2 is IQ2_XXS gate/up + Q2_K down for
routed experts with Q8 projections and shared experts (docs/MODELS.md "DeepSeek V4"); MXFP4
keeps DeepSeek's released MXFP4 experts unrequantised.  "Use a tested artifact, not an
arbitrary combination of supported tensor types" (docs/MODELS.md "Full GLM 5.3 and GLM 5.2").

### What it cannot run

ds4 is far narrower than davros on model coverage.  docs/MODELS.md opens: "DwarfStar is not a
general GGUF runner ... other GGUFs may have unsupported tensor layouts, metadata, or
quantization mixes."  Because every shape is a compile-time table entry (ds4.c:602-880), the
following are all excluded (each line inferred from the shape tables plus the family enum,
none of these names appears as a supported architecture):

- Dense Llama 1/2/3/3.x, SmolLM, TinyLlama, and any `llama` architecture GGUF.
- Qwen2, Qwen2.5, Qwen3 dense and Qwen3 MoE (only the specific Qwen3.8 Flash Next shapes).
- Gemma 1/2/3, Phi 2/3/4, Mistral, Mixtral, DeepSeek V2/V3/R1, Kimi, Command-R, Falcon, etc.
- BitNet b1.58 / ternary (no TQ1_0/TQ2_0/I2_S tensor types in the enum at ds4.c:2452-2466).
- Mamba/SSM and RWKV (GLM 5.3's recurrent KDA layers are supported, but only inside the GLM
  5.3 shape; docs/MODELS.md "GLM 5.3 Flash").
- Embedding and reranker models; there is no embeddings endpoint in docs/SERVER.md (checked
  in section 4 below).
- Small models.  The smallest supported resident footprint is Qwen3.8 Q2 at 41.73 GiB of
  main weights, recommended for 64 GB Macs (README.md "Models, images, and speculation").
- Any other GGUF of a supported family with a different quant mix (docs/MODELS.md), and
  GLM 5.3 FP8 even though the project packages it ("inference not implemented",
  docs/MODELS.md GLM 5.3 table).
- Safetensors / HF checkpoints at runtime.  Conversion from safetensors exists only as
  offline Python tools (`gguf-tools/*_quantize.py`, `deepseek41_vision.py`, etc.;
  docs/MODELS.md links "conversion ... to build the GGUFs from safetensors").
- Other quant families: IQ1/IQ3/IQ4, Q3_K, Q5_0/Q5_1, TQ*, FP8 weights (not in the enum).

davros, by contrast, reads shape, tokenizer, and quant type from GGUF metadata and runs dense
Llama-family, Qwen, BitNet ternary, and DeepSeek-style MoE/MLA models down to SmolLM2-135M
(davros AGENTS.md "Project Overview"; docs/ai/engineering-rules.md "No hardcoding").  ds4 runs
models davros cannot hold at all (V4 Flash, V4.1 Flash with Engram, GLM 5.x, PRO), and
davros runs nearly everything else.

## 3. Backends and hardware

**Metal (primary).**  "Metal, the primary target, on Macs with 64 GB (for Qwen Flash next)
and 96 GB or more (for DeepSeek and GLM)" (README.md, Supported hardware).  The production
path is "whole-model Metal graph inference" (AGENT.md, Goals).  `ds4_metal.m` (54k lines) plus
27 `.metal` files (38k lines).  "The same build supports M3 and M5 Macs. Hardware-specific
fast paths are selected automatically" (docs/METAL.md "Build and run"); docs/QWEN38_FLASH_NEXT.md
(around line 329) adds M6 using M5 dispatch defaults.  Memory guidance runs from 64 GB (Flash
Q2 with SSD streaming) to 512 GB (PRO Q2) (docs/METAL.md "Choose a model").  Model loading is
mmap-backed with no eager copy of the GGUF (AGENT.md, Goals).

**CUDA.**  Build for GB10 / DGX Spark (`sm_121a`, Blackwell kernels, `make cuda-spark`),
`sm_120a` (consumer Blackwell; both enable `DS4_CUDA_HAVE_MXF4`), or any `CUDA_ARCH`
(Makefile:41-50, 415-427; docs/DGX_SPARK.md "Build and run").  Ada (`sm_89`, L40S 48 GB) is a
named, tested target: "Ada Lovelace is supported, including 48 GB L40S cards"; Flash kernels
"do not require Blackwell's native FP4 instructions" (docs/CUDA_MULTI_GPU.md).  Kernel guards
go down to `__CUDA_ARCH__ >= 700/750/800` (grep of ds4_cuda.cu), so Volta/Turing/Ampere may
compile, but the docs only name Spark, Blackwell, and Ada (inferred: other archs untested).
Links cuBLAS and vendors llama.cpp's mmq for prefill (Makefile:53-58).  The DGX Spark is "our
main goal" (README.md; spelled "gaol" there).
- Multi-GPU layer placement: `--cuda --gpu-devices 0,1,2,3 --gpu-vram auto` places whole
  layers per GPU from free VRAM, up to `DS4_MAX_GPUS 16` (docs/CUDA_MULTI_GPU.md "Normal layer
  placement"; ds4_gpu_mgpu.h:31).  A monotonic packer assigns embedding, layers, and output
  head to devices in forward order (ds4_layer_pack.h:22-50).
- In-process tensor parallel: `--cuda-tensor-parallel` pairs GPUs, splits routed experts
  50/50 inside each pair, replicates attention, routers, and shared experts, and
  vocabulary-shards the output head; pairs also own successive layer ranges (so TP inside
  pairs, pipeline across pairs).  Tested: 4x L40S with Q2, 8x L40S with Q4
  (docs/CUDA_MULTI_GPU.md "Flash tensor parallelism").
- Uses `cudaHostRegister(...Mapped|ReadOnly)` and `cudaMallocManaged` for some tiers
  (ds4_cuda.cu:873-875, 3153, 3214).

**ROCm.**  Strix Halo only in practice: `ROCM_ARCH ?= gfx1151`, Radeon 8060S, 128 GB
Framework Desktop (Makefile:60; docs/STRIX_HALO.md).  Needs HIP, hipBLAS, hipBLASLt, rocBLAS,
rocWMMA, hipCUB; GPU-visible memory depends on `amdgpu.gttsize`/TTM boot settings, and some
128 GB configs expose only ~62 GB (docs/STRIX_HALO.md "GPU-visible memory").  Runs Flash
(resident and pipeline), V4.1 Q2 with SSD streaming ("large prefills are not yet tuned ...
can be slow"), GLM 5.2/5.3 with SSD streaming, vision for GLM 5.3 and Flash Vision Exp
(docs/STRIX_HALO.md).  Qwen3.8 is not supported on ROCm (docs/QWEN38_FLASH_NEXT.md:325).

**CPU.**  There is a CPU build (`make cpu`, `-DDS4_NO_GPU`, Makefile:388-393, 924-943) but it
is a reference, not a backend people should run: "Keep the CPU backend CPU-only and use it
only as reference/debug code" (AGENT.md, Goals); "The CPU backend is a reference/debug path,
not the production performance target ... executing the CPU path on Metal can crash the
system because of a kernel bug in macOS" (CONTRIBUTING.md:75-77); "CPU code is a correctness
reference, not a general inference backend" (docs/QWEN38_FLASH_NEXT.md:327).  `--threads`
means "CPU helper threads for host-side/reference work" (ds4_help.c:171).  Several features
are switched off on the CPU backend (e.g. MTP needs `backend != DS4_BACKEND_CPU`,
ds4.c:65016-65042).  This is the largest gap against davros, whose primary target is CPU
(AVX2..AMX, NEON, scalar).

**NPU.**  None.  No ANE/CoreML, OpenVINO, Vulkan, OpenCL, SYCL, or Level Zero code or docs
(grep of docs/*.md, README.md, ds4.h; no such files in the tree).

**Placement and CPU+GPU cooperation.**  ds4 does not split compute between CPU and GPU.  The
layer packer can classify layers as `DS4_LAYER_PACK_CPU` "spill" (ds4_layer_pack.h:8, 44-46),
but the engine refuses to open such a layout: "this PR refuses to open multi-tier engines with
CPU spill because the execution-side wiring (CPU<->GPU boundary materialization) lands in the
follow-up" (ds4.c:72822-72828); docs: "Startup refuses a layout that would require unsupported
CPU execution" (docs/CUDA_MULTI_GPU.md).  The CPU's role is I/O and orchestration: SSD expert
reads with 9 (max 18) `pread` worker threads on Metal (ds4_metal.m:13759-13771, 13780-13830),
Engram row reads on a separate uncached fd (ds4_engram.h:44-80), and `dispatch_apply` readers
on macOS (ds4.c:59818).  Across machines, models are placed by network TP (2 ranks) or by
layer-range pipeline (N hosts) (docs/DISTRIBUTED.md; section 4).  davros has a vtable
direction toward "a layer range for a batch of rows" per backend (davros docs/ROADMAP.md
Stage 5) and today runs CPU or one Vulkan device, plus `--remote-layers` pipeline over TCP
(davros src/cli/args.c:164-169).

## 4. Features ds4 has (unique, or that davros lacks)

Each entry: what it is, how it works, what it buys, and where davros stands.

**4.1 SSD streaming of routed experts, with hotlists.**  `--ssd-streaming` keeps a bounded
cache of routed experts in memory and reads missing experts from the GGUF; non-routed weights
stay resident (docs/SSD_STREAMING.md).  Loading is explicit (allocated buffers plus `pread`,
not mmap faults); missing experts load while the shared expert and the cached experts
compute, and prefill loads layer N+1 while layer N runs (AGENT.md, Goals).  On Metal a pool
of 9 `pread` threads (max 18, `DS4_METAL_STREAMING_EXPERT_PREAD_THREADS`) fills per-expert
gate/up/down buffers (ds4_metal.m:13759-13830, 13711, 16870-16895).  CUDA sorts the selected
experts in file order and merges adjacent reads for prefill (docs/SSD_STREAMING.md "CUDA
expert reads").  Cache size: automatic plan from model, non-routed bytes, per-expert bytes
and a memory limit (`ds4_ssd_auto_cache_plan`, ds4_ssd.h:24-31), or a byte/slot budget
(`--ssd-streaming-cache-experts 32GB|4000`), plus `--ssd-streaming-full-layers N`.  Hotlists
are compiled-in `(layer, expert)` tables "sorted by hits/weight", generated from routing
profiles, for Flash, PRO, and GLM 5.2 (ds4_streaming_hotlist.inc:1-3,
ds4_streaming_hotlist_glm52.inc); they preload the cache at startup with a priority from list
rank (ds4.c:23007-23050), and `--ssd-streaming-cold` skips that.  A built-in profiler can write
a new hotlist file (ds4.c:1714-1743, 1936).  Buys: 145-197 GiB models on a 128 GB Mac at
4-19 t/s decode (section 6).  davros: no expert streaming; it has `--kv-offload <dir>` for KV on
disk (davros src/cli/args.c:82-84) and mmap weights.

**4.2 Engram tables (DeepSeek V4.1) and disk-only n-grams (Qwen3.8).**  V4.1 adds hashed
n-gram embedding tables: 2 layers, 4-gram history, 8 heads, 24 columns per token, 256-dim
rows stored as 256 E4M3 bytes + 8 E8M0 scales (264 B/row) (ds4_engram.h:8-16, 44-47).  The
rows are read with `pread` on "a separate uncached file descriptor, never an mmap"
(`F_NOCACHE`/`F_RDAHEAD 0` on macOS, `POSIX_FADV_RANDOM|NOREUSE` on Linux; ds4.c:2932-2937),
with deduplicated reads, temporary storage bounded at 384 KiB, a worker-thread prefetch API,
and an optional background warm into the page cache that stops under memory pressure
(ds4_engram.h:66-90).  The tables are 189 GiB per V4.1 GGUF and "never loaded as a resident
table" (docs/MODELS.md "DeepSeek V4.1 Flash").  Qwen3.8 carries 95.37 GiB of BF16 n-grams read
the same way (`pread(m->ngram_fd ...)`, ds4.c:59723; README.md).  This is model-specific: only
V4.1 and Qwen3.8 have such tables.  davros: none, and no model it runs needs it.

**4.3 KV cache: model-native compression, plus a disk KV store.**  The KV compression is
DeepSeek V4's own architecture, not a general quantizer: raw sliding-window rows plus
compressed rows emitted on ratio boundaries by a streaming compressor, with an indexer that
selects top-k compressed rows for ratio-4 layers (ds4.c:14380-14405, 14777, 14962), and the
non-RoPE part stored through an E4M3 FP8 round trip (ds4.c:3840-3843; rocm/ds4_rocm_fp8_kv.cuh).
`ds4_kvstore.[ch]` is the disk checkpoint store: one file per checkpoint, named by SHA-1 of the
rendered byte prefix; header carries quant bits, model id, reason (cold, continued, evict,
shutdown, agent system/session), token count, hits, and ctx size; default budget 4096 MB; hit
counts decay with a 6 h half-life; checkpoint boundaries trim and align to 2048 tokens so
compressor rows finalize as in a cold prompt (ds4_kvstore.h:11-28, 37-56; ds4_kvstore.c:29-55).
Payloads have their own ABI version (ds4.h:645-648).  Buys: resumable long agent sessions
across server restarts and slot reuse (docs/SERVER.md "Disk KV cache").  davros: `--kv-type
i8` and `--kv-offload` (args.c:79-84), an in-memory `PrefixCache` and an F32-only
`PromptStore` (davros ROADMAP 3.3b); no persistent checkpoint store with an eviction policy.

**4.4 Prompt prefix reuse.**  The server tries, in order: exact token prefix of the live slot;
a rendered-text prefix of the live checkpoint; text-prefix snapshots on disk; cold prefill.
Text prefixes are needed because "BPE may merge across the byte boundary", so it rebuilds the
prompt as exact checkpoint tokens plus a freshly tokenized suffix (ds4_server.c:13404-13416;
`ds4_kvstore_build_prompt_from_exact_prefix_and_text_suffix`, ds4_kvstore.h).  Separately,
`--prefix-file` (ds4_prompt_prefix.[ch]) preloads fixed `USER:`/`ASSISTANT:` turns before the
conversation (README.md "Output and power").  davros: token-prefix match in the slot scheduler;
the text-prefix fallback is the idea worth copying.

**4.5 Tensor parallel over RDMA between two Macs (or two Sparks).**  Two ranks, each holding
half the routed experts.  Rank 0 mirrors every `ds4_session_sync()`/`ds4_session_eval()` to
rank 1 over a TCP control socket so both run the same graph; inside each token, partial block
outputs are exchanged through a registered memory slab with RDMA SEND/RECV over Thunderbolt
or RoCE, or a full-duplex TCP fallback (ds4_tp.h:3-15; `IBV_WR_SEND`, `IBV_WR_RDMA_WRITE` at
ds4_tp.c:1169, 1514).  libibverbs / macOS `librdma.dylib` are `dlopen`ed, so there is no link
dependency (ds4_tp.c:846-849).  A hello exchange aborts mismatched pairs (ds4_tp.h).  No
authentication or encryption (docs/DISTRIBUTED.md).  Buys: resident Flash Q4/MXFP4 or GLM 5.3
Q4 across two 128 GB Macs, 50-53 t/s decode for Flash MXFP4 (section 6).

**4.6 Pipeline parallel across hosts.**  Each process maps only its layer range (inclusive,
`N:output` includes the head); activations go stage to stage over TCP and intermediate
workers forward directly to the next stage; `--dist-prefill-window` chunks in flight let long
prefills overlap stages; `--dist-activation-bits 32|16|8` trades wire size for precision; a
lost worker invalidates the route and the coordinator replays the saved token prefix to
rebuild state (docs/DISTRIBUTED.md "Pipeline parallelism", "Tuning and recovery").  davros:
`--remote-layers` / `--rpc-worker` is the same idea (davros src/cli/args.c:164-169, dist_worker.c),
but its `dp->failed` is sticky with no reconnect (libcmc evaluation, 2026-11-13; ROADMAP 3.13).  ds4's prefix
replay on reconnect, prefill windowing, and reduced-precision activations are ahead.

**4.7 Multi-GPU CUDA, including Ada / L40S.**  Layer placement over up to 16 GPUs with
`--gpu-vram auto`, and in-process TP that pairs GPUs, splits experts in each pair, and
pipelines pairs (section 3; docs/CUDA_MULTI_GPU.md).  Buys 126 aggregate t/s on 8x L40S with
16 rows.  davros: one Vulkan device today.

**4.8 Speculative decoding.**  Three model-native mechanisms, all opt-in: DSpark, a separate
support GGUF (5.6 GiB for V4 Flash, 8.04 GiB for V4.1) that proposes up to five tokens, with
confidence pruning (`--dspark-confidence`, 0.4 on one Spark), back-off when drafting is
unproductive, and verifier batching; GLM 5.3's built-in MTP block (up to two tokens per
cycle); and Qwen3.8's built-in MTP with an adaptive second chained draft (docs/SPECULATIVE_DECODING.md).
Two sampling modes: default "opportunistic" (accept matching greedy drafts even at temp > 0,
"deliberately more deterministic") and `--mtp-exact-sampling` (standard ratio acceptance)
(docs/SPECULATIVE_DECODING.md "Sampling and reproducibility").  Off during session batching
except Qwen on Metal (docs/SERVER.md).  Buys about 1.5-1.6x on predictable code, nothing or a
small loss on prose (section 6).  davros: draft-model speculative decoding exists
(`--draft-model`, `--spec-length`; davros src/speculative/), no MTP heads.

**4.9 Vision.**  Per-model encoder GGUFs (DeepSeek Vision Exp encoder, GLM 5.3 encoder,
llama.cpp's Qwen3-VL mmproj), PNG/JPEG, OpenAI data URIs and Anthropic base64, max 16 images
and 64 MiB body, remote URLs refused; works with SSD streaming and two-Mac TP (coordinator
encodes, sends projected tokens) (docs/MODELS.md "Vision"; docs/SERVER.md "Images").  davros
has a vision pipeline (src/multimodal/) slated for rewrite (ROADMAP Stage 5).

**4.10 Native coding agent (`ds4-agent`, 13.6k lines).**  Runs the engine in-process with no
HTTP hop, keeps token history and live model state together, and uses the model's native tool
format (README.md "Native coding agent").  Tools found by grep in ds4_agent.c: `bash`,
`bash_status`, `bash_stop`, `read`, `edit`, `list`, `search`, `more`, `view_image`,
`google_search`, `visit_page`; the web tools drive Chrome through the DevTools protocol
(ds4_web.c, 1,454 lines, 29 Chrome/CDP references).  Sessions persist with their KV payload in
`~/.ds4/kvcache` (`/save`, `/list`, `/switch`, `/del`, `/strip`), `/hints on|off`.  davros has
an agent loop with command execution and user approval (src/agent/), without KV-backed session
save/resume or web tools (inferred from file names).

**4.11 Tool calling and tool text.**  For DeepSeek, the server keeps the sampled DSML tool
blocks and issues unguessable tool IDs; when a client replays those IDs the server reuses the
exact sampled bytes instead of re-rendering JSON, which keeps the KV prefix valid; the replay
map is bounded (`--tool-memory-max-ids`) and stored in cache files (docs/SERVER.md "Tool
history and debugging").  `ds4_tool_text.h` escapes only the tool body's own closing
delimiter, and streaming never splits an escape (ds4_tool_text.h:8-40).  Tools work on Chat,
Responses, and Anthropic APIs (docs/SERVER.md).  davros: `tools`/`tool_choice` is still open
work (ROADMAP Stage 3.4).

**4.12 Thinking levels.**  Named modes NONE/LOW/MEDIUM/HIGH/MAX (ds4.h:26-33) and for V4.1 a
numeric `--think-level 1..100` (`--think` = 75, `--think-max` = 100, 0 off); changing level
rebuilds the cached prefix (README.md "Output and power").  Server maps `reasoning_effort`,
`think:false`, and Qwen `chat_template_kwargs.enable_thinking` (docs/SERVER.md; ds4_server.c:1114).
Reasoning is returned separately in each API's native form.  davros: `--reasoning` with
`<think>` tags (args.c:54); reasoning-content parsing is ROADMAP 3.10.

**4.13 Directional steering.**  A flat f32 matrix with one unit direction per layer (Flash
43x4096, GLM 5.3 45x4096, Qwen 48x2560); at run time `y = y - scale * d * dot(d, y)` after the
FFN output (default) and/or attention output; `/steer F` changes scale without rebuilding KV;
works with MTP, server session batching, and TP; `dir-steering/tools/build_direction.py`
builds a direction from paired prompt lists (dir-steering/README.md).  davros: none.

**4.14 Eval harness (`ds4-eval`).**  Embedded capability regression suites run against a
GGUF: `core` (fixed subsets of GPQA Diamond, SuperGPQA, AIME 2025, COMPSEC) and `hard`
(MMLU-Pro, OlympiadBench, LiveBench, NIST Juliet-derived), with traces, `--regrade-trace`,
`--retry-incomplete` (ds4_eval.c:10-19; README.md "Capability Evaluation"; EVAL_DATA.md).
Plus `ds4_test --logprob-vectors` against official DeepSeek continuation vectors, a
long-context recall test, and tool-call quality checks (CONTRIBUTING.md:40-52).  davros:
perplexity only (src/eval/perplexity.c) plus golden "Paris".

**4.15 Speed bench.**  `ds4-bench` sweeps context frontiers (`--ctx-start/--ctx-max/
--step-incr` or `--step-mul`), measures each added prefill interval and a fixed greedy probe,
restores a memory snapshot between probes, and writes CSV; `plot_speed.py` renders the SVGs;
`session_concurrency_bench.c` and `serve_concurrency_bench.py` cover serving
(docs/PERFORMANCE.md; speed-bench/ listing).  davros: `tools/bench_serve.py` (serving against
other engines, which ds4 lacks), no context-frontier sweep.

**4.16 Layer packing and memory sizing.**  `ds4_compute_layer_placement()` packs embedding,
layers, and output head onto devices in forward order, monotonic and contiguous, from
per-device budgets net of cuBLAS workspace, scratch, logits, MTP, steering, and a safety
margin (ds4_layer_pack.h:12-50).  Startup prints the layout and the memory plan and refuses
layouts that do not fit, with a memory guard users are told not to bypass (docs/SSD_STREAMING.md;
docs/METAL.md).  `ds4_ssd_memory_lock_acquire` locks memory for the cache (ds4_ssd.h:33-35).
davros: `--kv-ram-fraction` and a context shrink on the GPU (`src/cli/main.c`); no per-device
packer.

**4.17 Web UI.**  None found.  `ds4_web.c` is the agent's browser tool (above), and the only
HTML strings in ds4_server.c are test fixtures (ds4_server.c:20652, 20760).

**4.18 Server API surface.**  `GET /v1/models[/{id}]`, `POST /v1/chat/completions`,
`/v1/responses` (with continuations), `/v1/completions`, `/v1/messages` (Anthropic); SSE
streaming, tools, reasoning; no embeddings, no `/metrics`, no health endpoint (docs/SERVER.md
"APIs"; grep of path strings in ds4_server.c).  Client recipes for Pi, OpenCode, Codex CLI,
Claude Code (docs/CLIENTS.md).  davros has chat/completions/models plus cancel, config,
update, watermark (grep of src/api) and `/metrics`, `/ready`, `/debug/runtime`; it lacks
`/v1/messages` and `/v1/responses`.

**4.19 MXFP4 / FP4 on Blackwell.**  The MXFP4 GGUFs keep DeepSeek's released MXFP4 experts
unrequantized.  With `sm_120a`/`sm_121a` the build defines `DS4_CUDA_HAVE_MXF4` and uses
native FP4 matrix instructions with FP4 activations for batched expert work; decode and
other architectures use Q8 activations; Metal and ROCm have MXFP4 paths too (Makefile:43-46;
docs/MODELS.md "DeepSeek V4").  davros: no MXFP4.

**4.20 Quantization and imatrix tooling.**  `gguf-tools/deepseek4-quantize.c` is a C
safetensors-to-GGUF quantizer writing q8_0, q8_K, q4_K, q2_K, and iq2_xxs from a small local
`quants.[ch]`; `imatrix/` holds the calibration dataset and instructions for routed-expert
importance collected with ds4 itself; `quality-testing/` compares GGUF variants against
official continuations (gguf-tools/README.md; gguf-tools/imatrix/README.md).  Per-model Python
converters exist for V4.1, GLM 5.3, and Qwen3.8.  davros: `--calibrate`, no quantizer.

**4.21 Other.**  `--power N` trades throughput for lower sustained GPU load on DeepSeek V4
(README.md); a process-wide instance lock (section 5); `--trace` records rendering, cache
decisions, and tool-parser events (docs/SERVER.md).

## 5. Server and concurrency model

**Threads.**  Plain pthreads, blocking I/O.  The header comment states the design: "each
client connection is handled by a small blocking thread that parses one request, then queues
a job to a resident session worker.  A model coordinator batches decode-ready sessions and
serializes bounded prefill quanta" (ds4_server.c:10-16).  The main thread runs a blocking
`accept()` loop and spawns one detached `client_main` thread per connection with no cap on
connections (ds4_server.c:16105-16131; no client limit found by grep).  Sockets get
`SO_RCVTIMEO`/`SO_SNDTIMEO` (ds4_server.c:15436-15437) with a 10 s I/O timeout and a 2 s send
stall timeout (ds4_server.c:37-38).  Without `--batched-session` there is one `worker_main`
thread and one resident session; with `--batched-session N` there is one `slot_worker_main`
thread per slot plus one `decode_worker_main` coordinator thread (ds4_server.c:16053-16084).
Inference is serialized by `inference_mu` (ds4_server.c, decode_worker_main ~13363).  A
process-wide `flock` instance lock prevents two engines on one host (ds4.c:62775, 62912;
AGENT.md, Safety).

**Batching.**  Fixed slot count chosen at start, each with its own preallocated KV; requests
queue when all slots are busy; idle slots can be cached to disk before reuse, active ones are
never evicted (docs/SERVER.md "Multiple sessions").  The decode coordinator waits up to
2000 us (`DS4_SERVER_DECODE_COALESCE_US`) for more slots to become decode-ready, then runs one
`ds4_sessions_eval_batch()` over all ready slots, with greedy-speculative rows grouped
separately (ds4_server.c:13290-13360).  This is iteration-level batching over a fixed set of
slots (inferred: a simple form of continuous batching; no paged KV, no preemption).  Whether
the batch is "native" depends on backend and model: Metal resident Flash, V4.1 (2-8 rows),
GLM 5.3 (up to 2051 visible tokens), Qwen3.8 resident, and CUDA multi-GPU Flash TP batch
natively; single-GPU CUDA (including Spark), GLM 5.2, and SSD-streaming V4.1 run an "ordered
fallback" that "executes the rows separately.  It provides concurrency and scheduling
fairness, not the aggregate speedup" (docs/SERVER.md table).  CUDA network TP batches only from
five ready sessions (docs/DGX_SPARK.md).  MTP/DSpark speculation is off while session batching
is active, except Qwen3.8 on Metal (docs/SERVER.md; ds4_server.c:16035-16038).

**Prefill vs decode.**  "Long prefills yield to active decoders in bounded intervals,
normally 128 tokens" (`--mixed-prefill-quantum`); with nothing decoding, prefill runs in
chunks of at least 2048 (docs/SERVER.md; ds4_server.c:12431-12440, GLM 5.3 floor 1024).  So
decode has priority and prefill is chunked, which is the same policy davros's decode-first row
packing aims for.

**Crash recovery.**  None at the process level.  On a batch error every member session is
invalidated and each request gets an error (ds4_server.c:13369-13371, 13385-13395).  There is
no supervisor, no engine restart with HTTP up, and no watchdog (inferred from the thread
layout above; I found no restart path).  `ds4_die()` (308 call sites in ds4.c) exits the
process.  Durability comes from the disk KV cache: checkpoints are written on cold, continued,
evict, and shutdown events, so a restarted server can resume long conversations without full
prefill (ds4_kvstore.h:20-28; docs/SERVER.md "Disk KV cache").

**Against davros.**  davros `--server` runs HTTP on libxtc fibers on one loop, a supervised
`engine` proc under a ONE_FOR_ONE root supervisor, request procs monitored by listener and
engine, a device thread per device driving the SIMD pool, connection caps via `xtc_res`,
bounded mailboxes, per-connection deadlines, and engine restart with HTTP still up
(davros docs/design/libxtc-architecture.md section 0 and 3.1; ROADMAP "Done" ab33a33).  ds4
uses a thread per connection and an unbounded accept loop, which is fine for a local
single-user tool and weaker under many slow clients.  On fault containment, admission control,
and slow-client isolation davros is ahead.  ds4's lead is elsewhere: disk-persistent
prefix/KV checkpoints with an eviction policy, a mature tool-replay layer, and native batched
kernels for very large MoE models on Metal and multi-GPU CUDA.  Both engines use a single
model executor with decode-first, chunked prefill; neither uses paged KV.

## 6. Performance claims from its docs

All numbers below are ds4's own recorded figures; I ran nothing.  They are for very large
sparse MoE models (V4 Flash activates a small fraction of its weights per token) on unified
memory or big GPUs, so they do not compare directly with davros's dense 1.7B numbers.

**DeepSeek V4 Flash Q2 (~81 GiB), single host** (docs/PERFORMANCE.md "Recorded Flash Q2
baseline"; 2048-token intervals, 128 greedy tokens per frontier):

| Machine | Context | Prefill t/s | Decode t/s |
| --- | ---: | ---: | ---: |
| M5 Max 128 GB | 2048 | 790.18 | 39.35 |
| M5 Max 128 GB | 16384 | 572.53 | 36.14 |
| M5 Max 128 GB | 32768 | 557.04 | 34.36 |
| M5 Max 128 GB | 65536 | 398.50 | 27.64 |
| DGX Spark | 2048 | 825.76 | 18.05 |
| DGX Spark | 16384 | 872.44 | 15.10 |
| DGX Spark | 65536 | 822.98 | 13.84 |

Spark three-run medians at 9216 ctx: 823-931 t/s prefill, 16.0-19.3 t/s decode
(QA_BEFORE_RELEASES.md:1328-1336).  Strix Halo ROCm Flash IQ2: 16.26 t/s decode ordinary
(QA_BEFORE_RELEASES.md:1491); gfx1151 tuned prefill 232-293 t/s (speed-bench/gfx1151-prefill-results.md:15-16).

**Speculative decoding (DSpark, Flash 0731 Q2).**  Single Spark, 256 tokens: C hash-table
prompt 19.72 -> 31.41 t/s at temp 0, 19.53 -> 29.98 at temp 1; unpredictable prose 19.53 ->
18.81 (slower) (QA_BEFORE_RELEASES.md:1340-1346).  M5 DSpark: 62.95 t/s on the C prompt
temp 0 (QA_BEFORE_RELEASES.md:1410).  Strix Halo bypass after four low-acceptance cycles
limits loss to 1.1% (speed-bench/gfx1151-prefill-results.md:51-54).

**Multi-GPU and multi-host.**
- 8x L40S CUDA TP, Flash Q4: 1524.84 t/s prefill (2048), 46.93 t/s decode single stream,
  126.0 aggregate t/s with 16 decode rows (QA_BEFORE_RELEASES.md:1492-1493;
  docs/CUDA_MULTI_GPU.md "Serve multiple users"); release floor 110 aggregate t/s
  (QA_BEFORE_RELEASES.md:1498).
- Two M5 Max over Thunderbolt RDMA TP, GLM 5.2 IQ2_XXS: ~214 t/s prefill, ~16.7 t/s decode
  (QA_BEFORE_RELEASES.md:1488); Flash MXFP4 TP ordinary 53.19/50.93 t/s, with DSpark
  45.99-50.76 t/s (QA_BEFORE_RELEASES.md:1427-1434).
- Two DGX Sparks over 200 Gb/s RoCE, V4.1 Q2: 21.8 t/s single session; 411 t/s fresh 32K
  prefill, 314 t/s 8K append; ~28 aggregate t/s with eight sessions (docs/DGX_SPARK.md
  "DeepSeek V4.1 Flash"; QA_BEFORE_RELEASES.md:2129-2145).

**SSD streaming.**  M5 Max 128 GB: GLM 5.3 Flash Q4_K (177.77 GiB) 121 t/s prefill, 11.9 /
14.9 t/s generation; Flash Vision Exp MXFP4 (145 GiB) 300 t/s prefill, 11.9 / 19.3 t/s
generation (docs/SSD_STREAMING.md "M5 Max measurements").  Full GLM 5.3 IQ2_XXS (196.58 GiB):
16-token append 30.8 s -> 2.9 s after caching short tool-result prompts, generation 4.09 ->
5.11 t/s.  Spark V4.1 Q2 SSD: 3,241-token prefill 93-96 t/s (up from 49-54), 384 t/s for a
32K initial prefill with a 64 GiB cache budget (docs/DGX_SPARK.md).

**Other models.**  GLM 5.3 Flash Q4 on M3 Ultra: 437.62 t/s prefill, 24.74 t/s decode;
GLM 5.3 Flash Q2 on Spark: 531.39 / 14.35 t/s (QA_BEFORE_RELEASES.md:1487, 1490).  Qwen3.8
Flash Next on Spark: Q2 516/745 t/s prefill, 22.6 t/s decode; on M5 Max: 1492 t/s prefill,
48.7 t/s decode at 32K (QA_BEFORE_RELEASES.md:2260-2283).

**Method.**  ds4-bench sweeps context frontiers with a fixed greedy non-EOS probe and
restores a memory snapshot between probes (docs/PERFORMANCE.md "Context sweeps").  The docs
ask for alternating run order and say "one favorable run is not a speed result"
(docs/PERFORMANCE.md opening), and tell readers to report individual latency and aggregate
throughput separately for multi-session runs ("Ordered fallback is not native batching").
There is a `speed-bench/serve_concurrency_bench.py` and `session_concurrency_bench.c`
(directory listing) for serving sweeps, but no recorded comparison against llama.cpp, vLLM,
or SGLang in the docs I read.

## 7. What davros should take from it

Ranked by value to davros per unit of work, given davros's goals (a general engine, CPU
first, libxtc showing supervision and fault containment; davros docs/ROADMAP.md opening).
Sizes: S (days), M (one to two weeks), L (more).  "Fit" says how the feature maps onto the
libxtc model in davros docs/design/libxtc-architecture.md.

A constraint from davros's own measurements applies to several items.  Routing a per-token
reply through the libxtc loop cost about 150-200 us per token on EC2, and the fix was for the
device thread to do the I/O itself (davros `docs/ai/change-trace.md`, 2026-11-14, `--rpc-worker`).  Also,
`xtc_aio_pread` uses io_uring only when the host has it and offloads to the blocking pool
otherwise (libxtc src/inc/xtc_aio.h header comment), and davros configures libxtc with
`--with-io-backend=epoll` (libxtc-architecture.md section 0), so today xtc_aio file reads
are blocking-pool reads.  Anything on the per-token or per-layer critical path should stay on
the device thread; libxtc fits the control plane and work with a budget of a whole layer or
more.

1. **Disk KV checkpoint store with an eviction policy, plus text-prefix fallback matching**
   (4.3, 4.4).  M + S.  Extends Stage 3.3b (block prefix cache; replaces `PrefixCache` and
   the F32-only `PromptStore`).  Take the file-per-checkpoint layout keyed by a hash of the
   rendered prefix, the reason codes, hit counts with a half-life, boundary trim/align, the
   payload ABI version, and the "exact prefix tokens + re-tokenized text suffix" rebuild.
   Fit: good.  A supervised `kvstore` proc owns the directory and the budget, writes go
   through the blocking pool or `xtc_aio_pwrite`, and the engine sends it "checkpoint slot
   N" messages.  It also gives the libxtc story a user-visible payoff: after an engine
   restart, slots reload from checkpoints instead of re-prefilling.

2. **Pipeline-parallel robustness from ds4_distributed** (4.6).  S-M.  Extends the
   `--remote-layers` work.  Reconnect a lost worker and replay the saved token prefix to
   rebuild its KV (fixes davros's sticky `dp->failed`), `--dist-prefill-window` style
   chunks in flight across stages, and optional 16/8-bit activations on the wire.  Fit:
   good.  Reconnect with backoff is the same pattern as the update/config `svr_child`
   keepers; the activation frame write stays on the device thread, per the lesson above.

3. **Anthropic `/v1/messages`, `/v1/responses`, and exact tool-call replay** (4.11, 4.18).
   M.  Extends Stage 3.0 and 3.4.  Exact replay matters for agents: re-rendering tool JSON
   changes bytes and breaks the prefix match, so keeping the sampled bytes behind a bounded
   tool-ID map keeps the KV hit.  Fit: HTTP-layer only, on fibers; parsing of large bodies
   on the blocking pool as already planned.

4. **Capability regression harness and logprob-vector tests** (4.14).  M.  Extends Stage 1
   (correctness).  davros checks perplexity and one golden answer; a `davros-eval` with
   fixed GPQA/AIME-style subsets, trace regrading, and top-logprob comparison against
   llama.cpp or HF reference vectors per model family would catch tokenizer, template, and
   kernel drift (the open SPM/WPM tokenizer bug is the kind it finds).  Fit: CLI only.

5. **Per-device layer packer with budgets** (4.16).  S.  Extends Stage 5's backend vtable
   ("unit of work: a layer range for a batch of rows").  ds4's monotonic contiguous packer
   with budgets net of workspace and safety margin is small (ds4_layer_pack.c is ~150
   lines) and matches that unit.  Unlike ds4, davros should allow the CPU tier to execute
   its layers, since the CPU is davros's main backend.  Fit: placement runs at load; each
   device keeps its own device thread.

6. **Context-frontier speed sweep** (4.15).  S.  Tools.  Prefill per added interval and a
   fixed greedy probe at each frontier, with snapshot restore between probes, as CSV.  It
   complements `tools/bench_serve.py`, which measures serving but not long-context decay.

7. **MTP heads and the two sampling modes** (4.8).  M.  Extends Stage 3.7 (speculative
   decoding in the server).  For models that ship MTP layers (DeepSeek V3, GLM, Qwen3-Next;
   inferred from ds4's GLM/Qwen use and the public configs), plus ds4's adaptive back-off
   when acceptance drops and its explicit opportunistic vs exact sampling choice.  Fit:
   verification is a multi-row step on the device thread; the scheduler policy stays in
   the engine proc.

8. **Thinking levels and per-API reasoning mapping** (4.12).  S.  Extends Stage 3.10.

9. **MXFP4 weights** (4.19).  M.  Extends Stage 5.  GPT-OSS is on davros's Stage 5 list and
   ships MXFP4 experts (inferred from the public release, not from ds4), so a CPU MXFP4 dot
   kernel is needed regardless; ds4's Metal/ROCm MXFP4 code and half LUT are a reference.

10. **SSD streaming of routed experts with hotlists** (4.1).  L.  Needs batched MoE (Stage
    3.1) and a GPU MoE path (Stage 5) first, because its value is running MoE models larger
    than RAM or VRAM.  On CPU, davros already maps weights, so the page cache gives a crude
    form of this (inferred); explicit streaming beats it only with a sized cache, hotlist
    preload, and reads overlapped with shared-expert compute.  Fit, split by deadline:
    (a) layer prefetch for prefill and the startup hotlist warm have a whole-layer budget
    and fit an `expert_prefetch` proc issuing `xtc_aio_pread`; (b) decode-time misses are
    known only after the router runs and must land within the shared-expert compute window,
    so they belong to a small pread pool owned by the device thread, as in ds4 (9 threads on
    Metal), not to the loop.

11. **Directional steering** (4.13).  S.  One rank-1 projection per layer with a per-row
    scale.  Cheap, but no user has asked for it; low priority.

12. **Multi-GPU in-process tensor parallel** (4.7).  L.  Stage 5, after CUDA/HIP.  Fit: one
    device thread per GPU, exchanges between device threads, the loop sees only step
    completion.

13. **Network TP over RDMA** (4.5).  L.  Last.  It pays off only for MoE models split 50/50
    across two hosts with a 200 Gb/s or Thunderbolt link.  Fit: hello, session mirroring,
    and reconnect as `xtc_net` procs; the per-layer partial-sum exchange must stay on the
    device thread, busy-polling the verbs completion queue (inferred: a completion-channel
    fd could be waited on with `xtc_proc_wait_fd`, but a loop wake per layer would cost more
    than the exchange).  ds4's `dlopen` of libibverbs with TCP fallback is the right
    packaging.

**Do not take.**
- Compile-time shape tables and pinned checkpoint revisions (ds4.c:602-880, 6705-6722):
  they contradict davros's "no hardcoding" rule (docs/ai/engineering-rules.md).
- Thread per connection with an unbounded accept loop and `ds4_die()` exits
  (ds4_server.c:16105-16131): davros's fiber HTTP, `xtc_res` caps, and supervised restart
  are already better.
- Treating the CPU path as reference only: the CPU is davros's main target.
- Engram tables: specific to DeepSeek V4.1, which davros does not plan to run.
- The agent's Chrome-driving web tools (ds4_web.c): a large attack surface for a server
  engine; if davros wants agent tools, start from its existing approval flow.
- A custom quantizer and imatrix pipeline: llama.cpp's tools already produce the GGUFs
  davros runs.

**Where ds4 is narrower than davros.**  Four model families in seven fixed shapes, all very
large MoE, only from the project's own GGUFs; no CPU inference worth running; no Vulkan, no
NPU, no Windows or BSD (Makefile handles only Darwin and Linux, Makefile:4-8); a server with
no supervision, no admission control, and no metrics; and at 394k lines of engine code
(about half of it in four files over 20k lines each), it is about 4.6x davros's size.

## Limits of this review

I read docs, headers, the server's thread and batching code, and selected parts of `ds4.c`,
`ds4_metal.m`, and `ds4_tp.c`.  I did not read the CUDA/ROCm kernels, `ds4_distributed.c` in
depth, or `ds4_agent.c` beyond its tool names.  I built and ran nothing, so every speed figure
is ds4's own record.  The local tree has no git history, so I could not date it or count
commits.
