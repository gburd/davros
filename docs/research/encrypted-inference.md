# Encrypted inference (FHE): building blocks for davros (2026-12-01)

What exists today for davros to serve a model on fully homomorphically encrypted tokens, in the
shape of Belfort's Bel-0 (Llama 3.1 8B under CKKS, the server never holds a decryption key), and
what each building block costs. It backs ROADMAP Stage 6. Sources are the projects' own
repositories, documentation and papers (arXiv, IACR ePrint), read on 2026-12-01; dates on
repositories come from their release tags. "Not found" means a search found no primary source;
"not checked" means it was not looked at. Inferences are labelled.

Bel-0 itself: Belfort, "Introducing Bel-0" (2026, https://bel.belfortlabs.com/about, PDF
https://bel.belfortlabs.com/about/Introducing-Bel-0.pdf). It runs Llama 3.1 8B under CKKS on
8x B200 at 4.8 s to the first token (128-token prompt) and 1.7 tok/s, including the output head
and token selection under encryption; the evaluation keys are about 45 GB per secret key, the
context is capped at 513 tokens, and its GPU library (Cyclops) is not public. Jeremy Kun's
verification with his own key: https://www.jeremykun.com/2026/11/30/belfort-fhe-llama/ .
Discussion: https://news.ycombinator.com/item?id=50707490 .

## Summary

What a C server can use today:

- **Server-side GPU CKKS with bootstrapping, under licences compatible with davros (MIT).**
  FIDESlib (MIT, CUDA, OpenFHE-compatible C++ API), Cheddar (MIT, CUDA, C++), and HEonGPU
  (Apache-2.0, CUDA, C++).  All three are C++/CUDA, so davros would reach them through an
  `extern "C"` shim built as a dlopen'd module.  None has a C API.  All are NVIDIA only.
- **CPU CKKS with bootstrapping:** OpenFHE (BSD-2, C++, v1.6.1 of 2026-10-09).  Its official
  GPU path is FIDESlib, not OpenFHE itself.  OpenFHE is also the natural client-side library
  for key generation and encryption, since FIDESlib is bit-exact with a patched OpenFHE 1.6.1.
- **The only GPU CKKS stack that also targets HIP and Vulkan:** Poulpy (Rust, Apache-2.0).  Its
  CubeCL GPU backend first shipped on crates.io on 2026-10-30.  Poulpy has no C API, so davros
  would have to write a Rust `cdylib` with `extern "C"` entry points.
- **Compiler:** HEIR (Apache-2.0) emits C++ for OpenFHE or Go for Lattigo.  It also has Cheddar
  and Poulpy targets.  It has softmax and tricyclic attention layouts, but I found no end-to-end
  transformer or LLM example in the repository.
- **The only open-source Llama 3 8B CKKS code:** Cerium (CMU, Apache-2.0, v1.0.0 of
  2026-09-28).  It is a research prototype: a Python DSL generates CUDA.  The released Llama
  benchmark encrypts the prefill of the 32 blocks only.  It decrypts block 31's output and runs
  the final norm, the LM head, and token selection in plaintext PyTorch.

What is not usable from C, or not open:

- Bel-0's Cyclops, and CryptoLab's HEaaN/HEaaN2.  HEaaN is the library under Sylph and the
  ICLR 2025 encryption-friendly LLM work.  Its public LLM and statistics SDKs are binary
  Docker images or `.so` files under a non-commercial licence.
- Microsoft SEAL has no CKKS bootstrapping, and its C wrapper is documented as internal to .NET.
- Phantom-FHE is GPL-3.0 and its CKKS has no bootstrapping.
- Lattigo is pure Go with no GPU support.
- Zama's TFHE-rs and Concrete ML are TFHE, not CKKS.  Commercial use needs a Zama patent
  licence.  Concrete ML's LLM demo encrypts one GPT-2 block in about 14 minutes on a 196-core
  CPU.
- Server-side encrypted sampling with published code: only NEXUS's GPU argmax (GPL-3.0),
  which MOAI reused over a 128,256-entry vocabulary at 2.5 s.
- No published work proves the correctness of an LLM-scale CKKS computation.
- No non-interactive FHE work does encrypted MoE routing.

## 1. CKKS libraries

| Library | Language | Licence | CKKS bootstrapping | GPU | Latest release | C caller path |
|---|---|---|---|---|---|---|
| OpenFHE | C++ | BSD-2 | yes | via FIDESlib; HEXL (AVX-512) on CPU | v1.6.1, 2026-10-09 | C++ shim |
| Lattigo | Go | Apache-2.0 | yes | none | v6.2.0, 2026-02-02 | cgo c-shared (not checked) |
| SEAL | C++ | MIT | no | none | v4.7.3, 2026-11-28 | SEAL_C exists but internal |
| HEaaN / HEaaN2 | C++ (binary) | proprietary | yes | NVIDIA | not public | binary SDK, non-commercial |
| Phantom-FHE | CUDA C++ | GPL-3.0 | no | NVIDIA | no tags; last push 2025-01-01 | C++ shim, GPL |
| FIDESlib | CUDA C++ | MIT | yes | NVIDIA, sm_70 to sm_120 | v2.2.0, 2026-10-16 | C++ shim |
| Cheddar | CUDA C++ | MIT | yes | NVIDIA, Pascal+ | v0.1, 2026-01-14; last commit 2026-04-09 | C++ shim |
| HEonGPU | CUDA C++ | Apache-2.0 | yes | NVIDIA | v2.1.1, 2026-11-02 | C++ shim |
| Cerium | Python DSL to CUDA | Apache-2.0 | yes | NVIDIA, cc 80 to 120 | v1.0.0, 2026-09-28 | not designed for embedding |
| Poulpy | Rust | Apache-2.0 | yes | CUDA, HIP, Metal, Vulkan (CubeCL) | 0.10.0, 2026-11-01 | Rust cdylib shim |
| HEIR | MLIR compiler | Apache-2.0 | via backends | via Cheddar target | v2026.12.01 | emits C++ or Go |
| TFHE-rs | Rust | BSD-3-Clause-Clear + patent terms | TFHE, not CKKS | CUDA, HPU | tfhe-rs-1.8.2, 2026-10-19 | C API |
| Concrete ML | Python | BSD-3-Clause-Clear + patent terms | TFHE, not CKKS | not checked | v1.9.0, 2025-04-10 | none |

### OpenFHE

- C++, BSD-2-Clause.  The schemes include CKKS "(includes approximate bootstrapping)", scheme
  switching between CKKS and FHEW/TFHE, functional bootstrapping, and threshold CKKS.
  https://github.com/openfheorg/openfhe-development (README).
- Current release v1.6.1, published 2026-10-09.
  https://github.com/openfheorg/openfhe-development/releases/tag/v1.6.1
- GPU: the project's own performance guide says "OpenFHE supports multiple hardware
  acceleration backends.  The released one is based on the Intel HEXL library for Intel
  processors with AVX-512."
  https://github.com/openfheorg/openfhe-development/blob/main/docs/static_docs/Best_Performance.md
- The project's curated list names FIDESlib as the official GPU backend and
  openfhe-gpu-public (J.P. Morgan) as a prototype.  https://github.com/openfheorg/awesome-openfhe
- Bindings exist for Python, Rust (FairMath), WASM, Julia, and R (same list).  I found no C API.
- CKKS noise flooding against IND-CPA-D, with a noise-estimation execution mode, is documented
  in-tree.  See section 4.
  https://github.com/openfheorg/openfhe-development/blob/main/src/pke/examples/CKKS_NOISE_FLOODING.md
- C caller: an `extern "C"` shim over `CryptoContext`.  OpenFHE is the natural client-side
  library (keygen and encrypt) if the server uses FIDESlib.

### Lattigo

- Go, Apache-2.0.  `ckks/bootstrapping` supports real and complex CKKS, batch bootstrapping of
  sparsely packed ciphertexts, and arbitrary-precision bootstrapping.  The library also has
  `ckks/minimax`, `ckks/comparison` (sign, max, step), `ckks/inverse`, and a multiparty package.
  It is pure Go with WASM builds.  https://github.com/tuneinsight/lattigo (README)
- v6.2.0, published 2026-02-02.  The README says v6 is "fast-evolving" with
  backward-incompatible changes within the major version.  External contributions require a CLA.
- GPU: none.
- C caller: no C API in the repository.  A Go `-buildmode=c-shared` wrapper would be needed
  (not checked against Lattigo docs).  The Go runtime would then live inside a davros module.
- An end-to-end key-recovery attack was implemented on Lattigo v6.2.0 (section 4,
  ePrint 2026/2490).

### Microsoft SEAL

- C++, MIT.  v4.7.3 published 2026-11-28.  https://github.com/microsoft/SEAL
- No CKKS bootstrapping: the README never mentions it, and `native/src/seal/evaluator.h` and
  `ckks.h` contain no "bootstrap".  Projects that need it patch SEAL: NEXUS ships "a modified
  (bootstrapping-friendly) version of Microsoft SEAL version 4.1"
  (https://github.com/zju-abclab/NEXUS), and MOAI's CPU code uses SEAL plus FHE-MP-CNN for
  bootstrapping (arXiv 2611.13641, section 6).
- A C wrapper exists (`native/src/seal/c`, CMake option `SEAL_BUILD_SEAL_C`), but the README
  says it "is meant to be used only by the .NET library, not by end-users".

### HEaaN, HEaaN2, HEaaN.STAT (CryptoLab)

- Not open source.  heaan.io advertises CODE.HEAAN / HEaaN2 with GPU CKKS bootstrapping:
  6.97 ms on an RTX 5090 and 15.59 ms on an A100, at ring degree 2^16, logQ about 1721, Hamming
  weight 1024, 19-bit precision, 128-bit security.  https://heaan.io (read 2026-12-01)
- HEaaN Encrypted LLM Experience: Llama2-7B under HEaaN CKKS, shipped as Docker image
  `cryptolabinc/heaan-encrypted-llm-experience:1.0.0`, with a C++ API (`HEaaN::Context` and so
  on).  It is "licensed under CryptoLab's Software License Agreement, strictly for
  non-commercial purposes", and that licence excludes joint research with a commercial entity.
  https://llm-doc.iheaan.com/ , https://llm-doc.iheaan.com/license.md ,
  https://llm-doc.iheaan.com/heaan-api-for-encrypted-llm/heaan-library.md
- HEaaN.Stat SDK: a Python library on HEaaN, under the same non-commercial licence.  The
  Docker Hub image `cryptolabinc/heaan-stat` was last updated 2024-10-25.
  https://stat-doc.iheaan.com/ , https://hub.docker.com/r/cryptolabinc/heaan-stat
- Sylph runs on "HEaaN2 FHE library [47]" ("CryptoLab, HEaaN2 library, 2025").
  (arXiv 2601.18511v2, section 5.4)
- The ICLR 2025 encryption-friendly LLM repository vendors `libHEaaN.so` and its headers as
  binaries (section 2).
- The licence of HEaaN2 itself: not checked.

### Phantom-FHE

- CUDA, GPL-3.0.  The README lists BGV, BFV, and CKKS "(without bootstrapping)".  The roadmap
  item "support bootstrapping for BFV/BGV/CKKS" is unchecked, and FHEW/TFHE and scheme
  switching are marked "will not be open-sourced".  Tested on A100, 3080Ti/3090Ti/4090, and
  AGX Xavier.  No tags.  Last push 2025-01-01.  https://github.com/encryptorion-lab/phantom-fhe
- MOAI_GPU vendors a copy of Phantom under `thirdparty/phantom-fhe` and states it uses Phantom
  "for CKKS encryption and bootstrapping" (arXiv 2611.13641, section 6).  So that copy is
  extended.  Not checked how.
- GPL-3.0 matters for davros (MIT): a davros module linking Phantom would be GPL.  This is an
  inference, not legal advice.

### FIDESlib

- CUDA C++, MIT.  It describes itself as "a server-side CKKS GPU library fully interoperable
  with OpenFHE".  v2.2.0 tag commit 2026-10-16.  https://github.com/CAPS-UMU/FIDESlib
- Features from the README: Add, Mult, Rotate, RotateHoisted, Bootstrap (dense, sparse,
  SlotsToCoeffs-first, iterative), Chebyshev series, hybrid key switching with configurable
  digits, multi-GPU over NCCL, sparse plaintext compression, and server-to-client ciphertext
  unload and serialization.  It is bit-exact with a patched OpenFHE 1.6.1 (it needs non-FMA
  OpenFHE builds).  CUDA 12/13, `sm_70` to `sm_120`.
- API shape: C++ classes mirroring OpenFHE (`api/CryptoContext.hpp`, `Ciphertext.hpp`,
  `CCParams.hpp`).  The build produces `fideslib.so`.  It links OpenFHE's static libraries.
- Paper: an ISPASS 2025 poster (citation in the README).  HEIR lists a FIDESlib backend
  as "in progress" (HEIR `docs/content/en/docs/Design/ml_with_heir.md`).
- C caller: an `extern "C"` shim inside a CUDA module.  In my reading it is the closest fit to
  davros's CUDA backend among the open libraries.

### Cheddar

- C++/CUDA, MIT.  CKKS only, 32-bit execution with "enhanced rational rescaling", and
  bootstrapping in `src/extension` (`BootContext`, `EvalMod`, `LinearTransform`, `Hoist.cu`).
  It needs an NVIDIA GPU (Pascal or later) with at least 16 GB and CUDA 11.8+.
  https://github.com/scale-snu/cheddar-fhe ; paper ASPLOS 2026, arXiv 2407.13055.
- Only tag v0.1 (2026-01-14).  Last commit on the default branch 2026-04-09.
- The README says its client-side encrypt/decrypt helpers "should only be used for test
  purposes".  It gives IND-CPA security against honest-but-curious parties only.
- HEIR has a Cheddar dialect and target, opt-in and Linux x86_64 only, pinned to commit
  `307b49cb` (HEIR `bazel/extensions.bzl`, `lib/Dialect/Cheddar`).  Orion has a Cheddar backend.
- C caller: C++ shim.

### HEonGPU (not in the brief; found on ckks.org's software list)

- CUDA C++, Apache-2.0.  CKKS with regular, slim, bit, and gate bootstrapping, plus BFV, TFHE,
  and collective (multiparty) bootstrapping.  v2.1.1 tag commit 2026-11-02.
  https://github.com/Alisah-Ozcan/HEonGPU ; listed at https://ckks.org/software/
- Performance relative to FIDESlib and Cheddar: not checked.

### Cerium (CMU-CAOS, arXiv 2512.11269, SOSP 2026)

What the repository contains (https://github.com/CMU-CAOS/Cerium, created 2026-09-26, tag
v1.0.0 2026-09-28):

- `cerium/compiler`: frontend, optimization passes, partitioning, and CUDA code generation.
- `cerium/runtime`: CKKS evaluation, memory manager, CUDA, and NCCL, with pybind wrappers.
- `cerium/python`: the DSL.
- Benchmarks for 32K-slot bootstrapping, ResNet-20, BERT-Base, and Llama 3.1-8B.
- Built in Docker: Ubuntu 22.04, CUDA 13.3, GCC 12, SEAL 4.1.1, NCCL 2.30.7, Python 3.12.
- The README warns: "a research prototype built for benchmarking.  It is not intended for
  production use."
- Licence: Apache-2.0 per `LICENSE.txt`.  It also bundles code from microsoft-EVA and
  microsoft-SEAL, and Meta Llama code under the Llama Community License.  GitHub reports
  "NOASSERTION" for this reason.

What its Llama benchmark encrypts:

- `benchmarks/llama/llama_runner.py` generates the secret key in-process and encrypts the packed
  prompt.  It runs blocks `block_start..block_end` under encryption, then calls
  `encryptor.decrypt_and_decode` and writes `fhe_outputs/sample{N}_block{end}.pkl`.
- `get_token.sh` then runs the plaintext model on CPU.  In
  `llama_models/models/llama3/model.py`, the block-31 output is replaced with the decrypted FHE
  output, and the final RMSNorm, the LM head, and the argmax run in the clear.
- So the released code covers encrypted prefill of the 32 transformer blocks only, with no
  encrypted decode, LM head, or sampling.  This matches the paper's "Llama3-8B prefill"
  framing.

Numbers from the paper:

| Workload | Result |
|---|---|
| Bootstrap, 1x B200 | 14.5 ms |
| Bootstrap, 8x B200 | 7.5 ms |
| Llama3-8B 128-token prefill, 8x B200 | 43 s (241 s on 1x B200) |
| Llama3-8B 128-token prefill, 8x H100 | 62 s |
| Llama3-8B 128-token prefill, 8x A100 | 111 s |
| Bootstraps per Llama3-8B prefill | 5,890 |
| Encoded weights, before compression | 112 TB |
| Encoded weights, after periodic plaintext compression | 982 GB (119x smaller) |

- The paper also gives evaluation keys "in ML workloads ... typically on the order of
  10-50 GB".  (arXiv 2512.11269, Table 1, sections 2.2, 6.1, and 6.5.4; arXiv version updated 2026-10-18.)
- The earlier Cerium version that Sylph cites reported 134 s on 8x B200 and 295 s on 8x H100
  (arXiv 2601.18511v2, Table 1).
- Threat model, as the paper states it: the model architecture is public.  The input size, the
  number of generated tokens, and the model identity are out of scope.  Integrity is out of
  scope (section 2.1).

### Poulpy

- Rust, Apache-2.0.  https://github.com/poulpy-fhe/poulpy (README)
- It uses a bivariate (base 2^-K over the torus) representation instead of RNS.  It claims key
  switching with a number of DFTs linear in the number of limbs.
- Crates:
  - `poulpy-ckks`: leveled CKKS "including polynomial evaluation and bootstrappings".
  - `poulpy-blas`: encrypted matrix arithmetic (JKLS).
  - `poulpy-libm`: exp, log, roots, comparisons, and slot reductions planned per input interval.
  - CPU backends for scalar, AVX2, AVX-512/IFMA, and NEON.
  - `poulpy-gpu-portable` on CubeCL with CUDA, HIP, Metal, Vulkan, and wgpu features.
- Example: an encrypted ResNet-20 on the CPU or GPU.  No transformer example.
- Releases: `poulpy-ckks` 0.10.0 on 2026-11-01.  `poulpy-gpu-portable` first published
  2026-10-30, 0.10.0 on 2026-11-01.  https://crates.io/crates/poulpy-ckks ,
  https://crates.io/crates/poulpy-gpu-portable
- HEIR has a Poulpy emitter (`lib/Target/Poulpy/PoulpyEmitter.cpp`).  Belfort says it
  co-authored Poulpy (Bel-0 paper, p. 35).  The README credits PhantomZone and Ideal Rings Lab.
- C caller: no C API or FFI crate in the tree.  davros would write a Rust `cdylib`.  It is the
  only open CKKS stack here with HIP and Vulkan GPU paths, which match davros's existing
  backend set.  Its GPU CKKS performance relative to FIDESlib or Cheddar: not checked.

### Google HEIR

- MLIR-based FHE compiler, Apache-2.0.  Releases are tagged daily; the latest is v2026.12.01.
  https://github.com/google/heir ; arXiv 2508.11095
- Backend table in the README: OpenFHE (BGV, BFV, CKKS), Lattigo (BGV, BFV, CKKS), tfhe-rs and
  Jaxite (CGGI).  `lib/Target` also has Cheddar, Poulpy, SCIFR (Cornami), SimFHE, and Verilog.
- Frontend: torch-mlir, onnx-mlir, and StableHLO lowered into `linalg`.  Users annotate secret
  inputs, approximation degree, and range bounds.
- LLM ops: there is a `SoftmaxToCgfSoftmax` pass and a Lattigo CKKS softmax example.  The
  `ml_with_heir` design page lists bicyclic and tricyclic layouts "for parallelized multi-head
  self-attention", HALO loop-aware bootstrapping, Orbit ILP placement, hoisted rotations, and
  KeyMemRT key-memory management.  (`docs/content/en/docs/Design/ml_with_heir.md` in the repo.)
- I found no Llama, GPT, BERT, or attention example among the repository's 3,252 files.  So
  HEIR has LLM building blocks but no LLM pipeline.
- Output for OpenFHE is human-readable C++ with separate client helper functions (same page),
  which a davros module could compile.

### Zama TFHE-rs and Concrete ML

- TFHE-rs: Rust, with Rust, C, and WASM APIs, for boolean, shortint, and integer TFHE (not
  CKKS).  It has CUDA and HPU backends.  Latest release tfhe-rs-1.8.2, 2026-10-19.
  https://github.com/zama-ai/tfhe-rs
- Licence: BSD-3-Clause-Clear with "NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT
  RIGHTS".  The README says the code is free "only for development, research, prototyping, and
  experimentation purposes" and commercial use needs Zama's patent licence.  It also says "all
  Zama's technologies are patented".
- Concrete ML: Python, same licence terms, v1.9.0 (2025-04-10).  Its LLM demo runs GPT-2 with
  one attention head encrypted in 166.38 s, or one full GPT-2 multi-head attention block in
  862.97 s, on a 196-core AWS hp7c, after quantization.  It encrypts "a user-defined part" of
  the model, not a whole LLM.
  https://github.com/zama-ai/concrete-ml/tree/main/use_case_examples/llm
- Relevance: a TFHE side path for comparisons (ROSETTA, section 2) would point here or at
  OpenFHE's scheme switching.  Not a CKKS LLM path.

## 2. Open FHE-LLM and FHE-transformer implementations

| Work | Model | Latency | Hardware | Encrypted scope | Code / licence |
|---|---|---|---|---|---|
| Sylph (arXiv 2601.18511v2, 2026-06-17) | Llama-3-8B | prefill 20 s (128 tok); decode 18 s/tok | 8x RTX PRO 6000 | all blocks; see notes | not found; HEaaN2 is proprietary |
| Sylph, same paper | Llama-3-8B | prefill 26 s; decode 12 s/tok | 4x B200 | same | same |
| Cerium (arXiv 2512.11269) | Llama3.1-8B | prefill 43 s (128 tok); no decode | 8x B200 | 32 blocks; LM head and argmax in clear | Apache-2.0, released |
| MOAI (ePrint 2025/991, ICLR 2026; arXiv 2611.13641) | BERT-base; Llama-3-8B | BERT 2.36 min/input amortized over 256; Llama 8-tok 224.53 s, 1-tok 26.94 s | 1 GPU (H200 / A100) | Llama incl. LM head and argmax, from microbenchmarks | SEAL and Phantom based; no top-level licence |
| NEXUS (ePrint 2024/136, NDSS 2025) | BERT-based | 37.3 s, 164 MB traffic | GPU | incl. secure argmax | GPL-3.0; last commit 2024-09-20 |
| THOR (ePrint 2024/1881, CCS 2025) | BERT-base, 128 tok | 10 min | 1 A100 | all layers | not found |
| Powerformer (ePrint 2024/1429, ACL 2025) | BERT-base, distilled | 45% less than prior SOTA | GPU | all layers | numpy-only release; no licence |
| Encryption-friendly LLM (arXiv 2410.02486, ICLR 2025) | 2-layer BERT-style + LoRA | inference 26.5 s; fine-tune 61 s | 1 RTX 4090 (code assumes 8) | inference and LoRA fine-tuning | no licence; binary HEaaN |
| Orion (arXiv 2311.03470, ASPLOS 2025) | CNNs, ResNet-50, YOLO-v1 | ResNet-20 618 s on CPU (Bel-0 fig. 5) | CPU; Cheddar GPU backend | CNNs, not transformers | MIT, active (2026-11-24) |
| Tricycle (ePrint 2025/1200, CCS 2026) | BERT-Base, 128 tok | 100.5 s | 1 GPU | all layers | code not checked; in HEIR |
| HEaaN Encrypted LLM Experience | Llama2-7B | chart only | NVIDIA GPUs | not checked | binary, non-commercial |

Notes per work:

- **Sylph** (CryptoLab and SNU; arXiv 2601.18511v2).
  - Llama-3-8B with 128 encrypted tokens: prefill 20 s on 8x RTX PRO 6000 and 26 s on 4x B200.
    Decode 18 s/token on 8x RTX PRO 6000 and 12 s/token on 4x B200.
  - Heterogeneous prompt (3,968 public tokens plus 128 encrypted): prefill 64 s, decode 22 s on
    8x RTX PRO 6000 (Table 1).
  - Per-layer decode time drops from 0.98 s on 1 GPU to 0.56 s on 8 (Table 6).
  - Weight memory goes from 13.0 GiB (16-bit) to 52.0 GiB packed or 58.0 GiB as NTT plaintexts
    (Table 5).
  - Figure 3 shows the LM head in the pipeline.  The text I read does not describe token
    selection, so whether argmax or sampling runs encrypted is "not found".  Bel-0 says earlier
    prototypes returned encrypted logits to the client (Bel-0 paper, p. 21).
  - No code link in the paper.  It runs on proprietary HEaaN2.
- **MOAI**.
  - The Llama-3-8B numbers are "aggregate microbenchmarks" (Appendix H.2, Tables 10 and 12), not
    an end-to-end run.  Sylph calls MOAI's larger runs estimates because they exceed GPU memory
    (arXiv 2601.18511v2, Table 1 note).
  - Code: https://github.com/dtc2025ag/MOAI (CPU, SEAL) and
    https://github.com/dtc2025ag/MOAI_GPU (Phantom; tested on H200 and A100).  Neither has a
    top-level LICENSE file; only the vendored SEAL and Phantom licences are present.
- **NEXUS**: first non-interactive transformer protocol; introduces SIMD slot folding and secure
  argmax.  Repository https://github.com/zju-abclab/NEXUS (GPL-3.0, modified SEAL 4.1,
  `cuda/src/argmax.cu`).  MOAI notes that NEXUS does not implement RoPE or SwiGLU
  (arXiv 2611.13641, Appendix H.2).
- **THOR**: the MOAI authors state "THOR does not provide an open-source CPU implementation"
  and take THOR's GPU numbers from its paper (arXiv 2611.13641, reproducibility statement).  I
  found no THOR repository.
- **Powerformer**: replaces softmax and LayerNorm with power and linear functions by
  distillation.  The repository https://github.com/thrudgelmir/Powerformer describes
  BPMax/BatchLN experiments and says "Since a private GPU-based HE library is used, the results
  displayed are implemented in numpy".  I could not open the ePrint PDF (it sits behind a
  Cloudflare challenge) to confirm the paper links this repository.
- **Encryption-friendly LLM Architecture**: replaces softmax with a Gaussian kernel and uses
  LoRA.  Results (Table 2): inference 26.5 s versus 61.84 s with full fine-tuning and softmax,
  and fine-tuning 61.03 s versus 423.55 s, on a single GPU for 2 layers at 128 tokens.  The
  repository https://github.com/Donghwan-Rho/Encryption-friendly_LLM_Architecture has no
  licence, ships `libHEaaN.so`, and "need[s] to work on 8 GPUs".
- **Orion**: PyTorch-to-FHE compiler with automatic bootstrap placement; README lists Lattigo
  and Cheddar backends.  No transformer files in the repository.
  https://github.com/baahl-nyu/orion
- **Others, abstracts read, code not checked**:
  - SoK, ePrint 2026/935 (Al Badawi, Alexandru, Polyakov, Vaikuntanathan).  It counts 21 CKKS
    LLM frameworks, of which only 5 are model-preserving.  It releases POLARIS, an open-source
    OpenFHE reference for the BERT family, and puts the gap to plaintext at about four orders
    of magnitude.
  - ROSETTA, ePrint 2026/2047, CCS 2026: hybrid CKKS/TFHE decoding.
  - THEMIS, ePrint 2026/2264: BERT-base, 2.07x faster than MOAI.
  - ELLMo, ePrint 2026/198: BERT-Tiny, by FIDESlib's authors.
  - Euston, ePrint 2026/046.
- **Unvetted community repositories** (from a GitHub search, not reviewed):
  `skethz/WhiteMamba` (FIDESlib on B200) and `m13253246268-ship-it/kestrel-fhe-relay`, which
  describes "a pure-C11 RNS-CKKS FHE inference chain".

## 3. Techniques Bel-0 names, as public literature describes them

Bel-0 itself gives no algorithms beyond its paper (Bel-0 paper, pp. 20-21).

### Fitted polynomial approximations (softmax, SwiGLU/SiLU, RMSNorm, argmax)

- **Sylph** is the closest public match to Bel-0's per-layer fitting.
  - It measures activation ranges per non-linear site after outlier mitigation.  The
    mitigation prepends attention-sink tokens as a static KV prefix and fuses QuaRot-style
    orthogonal rotations into the v, o, and down projections.  Together these cut the
    non-linear input range "from approximately 2400 to below 40".  RMSNorm inputs alone go from
    2243.97 to 7.65.
  - It then sizes polynomials to those ranges: SiLU drops from degree 83 to 31, saving 2 levels
    and making it 1.55x faster.
  - It finds 12 bits of precision matches FP16 perplexity (6.13).
  - It scales ciphertexts by 1/B before a 20-bit bootstrap (B = 128, leaving 13 effective bits).
  - (arXiv 2601.18511v2, sections 3.1 to 3.4, Tables 2, 3, and 7.)
- **Softmax**: Sylph builds on Cho, Hanrot, Kim, Park, and Stehlé, "Fast and accurate
  homomorphic Softmax evaluation", CCS 2024.  That method uses a wide main track and a slim,
  deep auxiliary track with normalize-and-square.  Sylph adds a sum-of-squares "slim polynomial
  evaluation" for sparsely packed ciphertexts.  (Same paper, section 2.3 and Algorithm 1.)
- **Inverse square root (RMSNorm)**: Remez fits via Sollya plus Newton steps
  (arXiv 2410.02486, section 5.1); polynomial approximation plus Newton iterations in Sylph's
  auxiliary track.
- **Large-interval evaluation**: Cheon, Kim, and Park, IEEE TIFS 2022, cited as [22] in Sylph.
- **Sign and comparison** (the basis of max and argmax): Lee, Lee, No, and Kim, composite
  minimax approximation of the sign function, ePrint 2020/834.  Lattigo ships
  `ckks/minimax` and `ckks/comparison`.
- **Model changes instead of approximation**: Gaussian kernel in place of softmax
  (arXiv 2410.02486), and power functions in place of softmax and LayerNorm (Powerformer).
  Bel-0 says it uses Llama's original weights, so these do not apply to its design.

### Bootstrap placement

- Orion automates bootstrap placement and scale management (arXiv 2311.03470).
- HALO (ASPLOS 2025) adds loop-aware placement, and Orbit (ePrint 2026/213, USENIX Security
  2026) jointly optimizes rescale and bootstrap placement by ILP.  HEIR adopts both (HEIR
  ml_with_heir page).
- Sylph fuses SlotToCoeff/CoeffToSlot format conversions into bootstrapping.  It bootstraps the
  softmax only "in the narrow auxiliary track" (Figure 2), which matches Bel-0's "refreshes only
  the data that needs it".
- MaMBo (Bae, Cheon, Hanrot, Park, and Stehlé, ePrint 2024/1284, CRYPTO 2024) fuses
  plaintext-ciphertext matrix multiplication into bootstrapping.
- Cerium's Llama prefill uses 5,890 bootstraps (arXiv 2512.11269, section 6.1).  Bel-0 says "a
  handful" per layer.

### Packing that cuts rotations in ciphertext x plaintext matmul

- Diagonal method and BSGS: Halevi and Shoup, "Faster Homomorphic Linear Transformations in
  HElib", ePrint 2018/244, CRYPTO 2018.
- JKLS matrix multiplication: Jiang, Kim, Lauter, and Song, CCS 2018 (cited in Sylph [26]).
- BLAS reduction: Bae et al. (ePrint 2024/1284) reduce PC-MM with precomputation to "a single
  floating-point PP-MM of the same dimensions".  Sylph uses it for PCMM at ring degree 256 in
  the coefficient encoding (Table 4).
- Matrix-vector product (decode): Rhombus, ePrint 2024/1611, CCS 2024.  Sylph uses it for PCMv
  at ring degree 4096.
- Ciphertext-ciphertext matmul: Park, ePrint 2025/448, EUROCRYPT 2025, for large matrices.
  Cheon, Kang, and Lee, ePrint 2025/1957, CRYPTO 2026, batch the small per-head attention
  matmuls.
- Rotation-free layouts: MOAI's column and diagonal packing removes rotations in PC-MM
  (ePrint 2025/991).  Tricycle's tricyclic encodings give batched matmul at optimal depth for
  multi-head attention (ePrint 2025/1200).  THEMIS runs slot-encoded PCMM "as an exact integer
  GEMM over ciphertext coefficients" (ePrint 2026/2264).
- Weight storage: Cerium's periodic plaintext compression takes Llama's encoded weights from
  112 TB to 982 GB (arXiv 2512.11269, section 6.5.4).

### Encrypted argmax and sampling over a 128k vocabulary

- NEXUS "secure Argmax" (ePrint 2024/136); GPU code at `cuda/src/argmax.cu` in
  https://github.com/zju-abclab/NEXUS.
- MOAI runs NEXUS's argmax over R^128256 for Llama-3-8B in 2.5 s on one GPU, after an LM-head
  matrix-vector product of 0.86 s and a bootstrap of 0.47 s (arXiv 2611.13641, Table 10).
  This is the only published per-token cost of encrypted token selection over Llama 3's
  vocabulary that I found.
- Cutmax (Avitan, Baruch, Drucker, Zimerman, and Goldberg, arXiv 2509.08383, 2025-09-10)
  offers an HE-friendly argmax plus the first HE-compatible nucleus (top-p) sampling.  Both are
  polynomial, with "latency reductions of 24x-35x over baselines".  Code: not checked.
- Tyche (Folkerts and Tsoutsos, ePrint 2024/1087) offers three probabilistic selection
  algorithms for generative models under FHE; random-multiplication argmax scales best.
- Bel-0's own token-selection method: not public.

### Evaluation key size (Bel-0: about 45 GB per secret key)

- Typical size: "on the order of 10-50 GB" for ML workloads (Cerium, arXiv 2512.11269,
  section 2.2).
- Hierarchical rotation keys: Lee, Lee, Kim, and No, ePrint 2022/532, ASIACRYPT 2023.  The
  client sends a small key set and the server derives the rest.  For ResNet-18 the client
  upload drops from 115.7 GB to 2.91 GB and keygen from 145.1 s to 3.74 s, "without any
  changes in any homomorphic operations".  This bears directly on Bel-0's 45 GB upload.
- Choosing fewer rotation keys: ARK, ePrint 2024/1948.  HEaaN's LLM SDK exposes the
  memory-for-speed trade as `-r` (rotation key count) and `-b` (bootstrap batch), with
  recommended settings for 16, 24, and 48 GB GPUs
  (https://llm-doc.iheaan.com/in-depth-usage/inference-with-encrypted-llm.md).
- Algorithm-level reductions:
  - Halevi and Shoup (ePrint 2018/244) report 33% to 50% smaller keys, or about 25x smaller at a
    2x to 4x runtime cost.
  - Park (ePrint 2025/448) reduces CC-MM keys "from 1 960 MB to 1.57 MB".
- Key switching cost and hoisting:
  - Key decomposition: Kim, Lee, Seo, and Song, ePrint 2023/413, CRYPTO 2023, make
    decomposition linear in the level.
  - Batched decomposition key switching (ePrint 2026/1340) hoists modulus lowering across
    rotations.
  - Hybrid key switching with a configurable number of digits is a FIDESlib parameter
    (README).
  - Hoisted rotations are rewritten by HEIR, and HEIR integrates KeyMemRT
    (arXiv 2601.18445) for key memory (HEIR ml_with_heir page).
- Word size: Bel-0 credits 32-bit arithmetic for small keys (Bel-0 paper, p. 21).  Cheddar is the
  open library built on 32-bit words (README).
- Seed-expanded (compressed) public keys for CKKS: not checked.  TFHE-rs lists "ciphertext and
  server key compression" for TFHE (README).

## 4. Threat model points for a server design

### What FHE hides, and what it does not

- Bel-0 says the server still sees the request time, network address, and size, and that the
  client software must be trusted (Bel-0 paper, p. 26).
- Cerium explicitly leaves out of scope the input size, the number of generated tokens, the
  model identity, anything inferable from the size or structure of the computation, and
  integrity (arXiv 2512.11269, section 2.1).
- The model weights are plaintext on the server in all the systems above, so FHE protects the
  user's data, not the model, from the operator.  Cerium also puts model stealing by the
  client out of scope.
- Bel-0's design keeps logits away from the client, which it presents as model protection
  (p. 21).
- Inference: in Bel-0's appendix, the client "stops the request at the end of the answer".  So
  the server observes output length, and that observation is a client reaction to decrypted
  data.  This is the same channel class as the reaction attack below.

### Correctness and verifiable FHE

- Bel-0: "No proof of correct computation" (p. 26).
- Cascudo et al., ePrint 2025/286, CRYPTO 2025, give succinct arguments for CKKS computations,
  including key switching and rescaling.  Their follow-up, "Batch, Pack, and Prove", ePrint
  2026/2878, ASIACRYPT 2026, is evaluated "on a generic neural network architecture".
- Other verifiable FHE work:
  - Atapoor et al., ePrint 2024/032 (lattice SNARKs).
  - HasteBoots, ePrint 2025/261: proves TFHE bootstrapping in seconds.
  - Lasagne, ePrint 2026/857: BGV/BFV.  It cites prior schemes taking hours for a 2^20-gate
    circuit.
  - Laminate, ePrint 2025/2285: BGV/BFV.
- Attacks on lightweight checksum-based verifiable HE appear in ePrint 2026/3092 and 2026/3047.
- Proof of an LLM-scale CKKS inference: not found.

### IND-CPA-D and CKKS key recovery

- Li and Micciancio (ePrint 2020/1533, EUROCRYPT 2021) recover the secret key passively when
  decryptions of CKKS results are shared.  The attack ran against HEAAN, SEAL, HElib, and
  PALISADE.  The paper defines IND-CPA-D.
- Countermeasure: noise flooding at decryption (Li, Micciancio, Schultz, and Sorrell,
  ePrint 2022/816, CRYPTO 2022).  OpenFHE implements it with a noise-estimation pass:
  sigma = sqrt(12 tau) 2^(s/2) ct.t, where tau is the expected number of adversarial queries
  and s is the statistical security.  This is for real-number CKKS only.
  (https://github.com/openfheorg/openfhe-development/blob/main/src/pke/examples/CKKS_NOISE_FLOODING.md)
- The flooding noise needed for provable security "is very high" (ePrint 2024/424).
  Implementation gaps led to attacks by Guo et al. at USENIX Security 2024, which
  application-aware HE answers with OpenFHE countermeasures (Alexandru, Al Badawi, Micciancio,
  and Polyakov, ePrint 2024/203, CIC 2026).
- Reduced-noise provable bounds: Ogilvie, ePrint 2025/1618, ASIACRYPT 2025.
- Checri et al., ePrint 2026/203, show that no scheme whose homomorphic addition is linear
  (covering basic BFV, BGV, CKKS, and TFHE) can be CPAD secure.
- Reaction attack: Bian, Choe, Kim, and Lee, ePrint 2026/2490, accepted to IEEE S&P 2027.  A
  malicious evaluator recovers the full ternary secret key from a client's 1-bit validity
  reactions, using public CoeffToSlot keys, in O(entropy) queries.  It was implemented end to
  end on Lattigo v6.2.0 with standard presets, and fresh randomization of every query "evade[s]
  trivial detection".

What this implies for a davros FHE server (my inference from the above):

- The server is the adversary these attacks model.  Any server-visible behaviour that depends
  on a client decryption leaks.  That includes stopping at end-of-sequence, retrying on garbage,
  the next turn's length, and error reports.
- A malicious or compromised server can choose ciphertexts to probe this channel.
- The client should decode only discrete token ids.  It should never send back or log raw
  decrypted CKKS values.  It should apply OpenFHE-style noise flooding before decoding, and
  treat any output it cannot parse as a possible attack rather than a retry.
- Per-user keys need key rotation (re-keying) on a schedule tied to the flooding budget tau.
  That means re-uploading tens of GB of evaluation keys unless hierarchical keys
  (ePrint 2022/532) are used.

## 5. MoE under FHE

- Bel-0's FAQ: data-dependent routing would leak, and evaluating every expert removes the gain.
  Bel-1 is dense (Bel-0 paper, p. 34).
- SecMoE (arXiv 2601.06790, 2026-01-11) is a two-party interactive protocol, not
  non-interactive FHE.  It "obliviously selects the extracted parameters" and computes one
  encrypted entry ("Select-Then-Compute").  It reaches a 63x larger model at 15.2x the runtime,
  with 5 experts.
- CipherGenome (arXiv 2609.35883, 2026-09-27) keeps the router, attention, and embedding on a
  trusted client.  It outsources the expert projections of a 15.1B-parameter genome MoE under
  module-LWE, and the client evaluates the non-linearity and re-encrypts each layer.  The
  server sees routing; per-layer padding cuts routing-inference accuracy from 54.9% to 8.9%.
  Interactive, not FHE end to end.
- Non-interactive FHE with encrypted routing for an LLM MoE: not found.  I searched arXiv
  (abstracts with homomorphic or encrypted plus "mixture of experts") and ePrint (MoE
  homomorphic, experts in titles) on 2026-12-01.  As far as published work goes, the options
  are evaluating every expert and masking with an encrypted gate, or leaking routing.
