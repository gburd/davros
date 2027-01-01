# Releasing davros

How davros's release artefacts are built, checked and published.  The pipeline is
[`.github/workflows/release.yml`](../.github/workflows/release.yml); it runs
[`tools/release/build-all.sh`](../tools/release/build-all.sh), which builds each artefact in a
container of its distro from the recipes in [`packaging/`](../packaging/README.md), and
[`tools/release/check-all.sh`](../tools/release/check-all.sh), which installs and runs each one.

## TL;DR — cut a release

```bash
# 1. Pick the version (SemVer, see below) and move the notes in CHANGELOG.md:
#    "## [Unreleased]"  ->  keep an empty "## [Unreleased]" on top, then
#    "## [0.3.0] - YYYY-MM-DD" with the entries that were under Unreleased,
#    and update the link references at the bottom:
#      [Unreleased]: https://codeberg.org/gregburd/davros/compare/v0.3.0...HEAD
#      [0.3.0]: https://codeberg.org/gregburd/davros/compare/v0.2.0...v0.3.0
#    Write the release's notes, docs/release-notes/0.3.0.md: a page for readers.
python3 tools/changelog.py check            # format lint (also runs in CI)
python3 tools/changelog.py notes v0.3.0     # what the release page will show
git commit -m "Release v0.3.0" CHANGELOG.md docs/release-notes/0.3.0.md
# 2. Build and check every artefact on a Linux host with podman (or CONTAINER=docker):
git tag -a v0.3.0 -m "davros v0.3.0"
sh tools/release/build-all.sh v0.3.0 /scratch/davros-v0.3.0
sh tools/release/check-all.sh /scratch/davros-v0.3.0 models/smollm2.gguf \
    models/smollm2-q8_0.gguf models/smollm2-q4_k_m.gguf models/gpt-oss-20b-MXFP4.gguf
# 3. Push the tag: the workflow rebuilds, rechecks and publishes the GitHub release.
git push origin v0.3.0
# 4. Attach the files from step 2 (minus the *.log files) to the Codeberg release by hand.
```

The workflow: refuses a tag that has no `CHANGELOG.md` section or whose notes are too long, runs the full test suite (gcc +
clang), builds each artefact in its own job (a failing distro does not stop the others), checks
them all in fresh containers, and publishes a release with every artefact, `install.sh` and
`SHA256SUMS`, and the output of `tools/changelog.py notes` as its notes.  A tag with a pre-release part
(`v1.0.0-rc1`) publishes as a prerelease.  `workflow_dispatch` builds and checks `HEAD` without
publishing.  Codeberg has no CI for davros; `build-all.sh` exists so the owner builds the same
files from the tag on any Linux host.

## Versioning and the changelog

- **Versions** follow [Semantic Versioning 2.0](https://semver.org/): `MAJOR.MINOR.PATCH`, tags
  `vX.Y.Z`, release candidates `vX.Y.Z-rcN`. The binary embeds
  `git describe --tags --match 'v[0-9]*' --abbrev=12` (`davros --version` → `davros v1.0.0` on the
  tag, `v1.0.0-5-g0123456789ab` between releases, with `-dirty` for uncommitted changes); a source
  tarball carries the same string in its VERSION file. The update notifier compares it with the
  latest release.
- **`CHANGELOG.md`** (repo root) follows [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/):
  newest first, one `## [Unreleased]` section on top, sections in the order `Changed / Deprecated /
  Removed / Added / Fixed / Security`, written for users (what changed and which flag/API), not a commit
  list. **Every user-facing change adds its line under `[Unreleased]` in the same commit.**
  Breaking changes and deprecations always get an entry, with the removal release named.
- How to write entries (wording, breaking changes, deprecations, security, curation):
  [`docs/ai/changelog-guidance.md`](ai/changelog-guidance.md).
- **Release notes** are `docs/release-notes/<version>.md`, one page written for people who do not
  know the project: what is new, what to do before upgrading, known limits.  A release candidate
  without a file of its own takes its release's.  Without either, the notes are the changelog
  section.  GitHub refuses notes of more than 125,000 characters, and davros's update check reads
  at most 2 MiB of the release list, so a long section needs the page.
- `tools/changelog.py check` lints the format (CI job `changelog`); `tools/changelog.py notes <tag>`
  is what the release workflow publishes, so the GitHub release page, the update banner's link and
  the web UI's "Release notes" link all show the same curated text.

## What gets shipped

[`packaging/README.md`](../packaging/README.md) has the full matrix: the source tarball
(`davros-<v>.tar.xz`, with a VERSION file and libxtc, built by `make dist-src` or
`tools/release/source-tarball.sh`) and its `.sha256sum`; the portable glibc binary tarball
(`davros-<v>-x86_64-unknown-linux-gnu.tar.gz`, `make dist`); a fully static musl binary tarball
(`davros-<v>-x86_64-unknown-linux-musl.tar.gz`); `.deb`, `.rpm`, `.apk` and Arch `.pkg.tar.zst`
packages with `davros-vulkan.so`; the Homebrew formula `davros.rb`; `install.sh`; and
`SHA256SUMS` over all of them (`sha256sum -c --ignore-missing SHA256SUMS`).  The CUDA, HIP and
OpenVINO modules are not packaged.

`install.sh` finds the newest release through the release list (every release so far is a
prerelease, which `/releases/latest` skips) and expects exactly the asset and directory names
above: **renaming an asset means changing `install.sh` and `tools/test_install.sh` in the same
commit** (engineering-rules DoD #6).

**Naming (Phase 39, 2026-10-21):** `<project>-<version>-<target triple>` — the convention ripgrep
and the Rust/LLVM toolchains use. The version drops the tag's leading `v`; the triple says arch,
vendor and libc (`-gnu`: glibc, with libstdc++/libgcc linked statically), so future aarch64, musl
or macOS builds get their own names without breaking download scripts. Before the fork, Project
Zero 0.1.0 shipped `adaptive_ai_engine-<version>-x86_64-linux.tar.gz` and 0.2.0 shipped
`project-zero-<version>-x86_64-unknown-linux-gnu.tar.gz` (binary `pz`). **The notes of the first
davros release must call out the new project, binary, asset, config-path and `DAVROS_*`
environment names.**

## The portable build (`make dist`)

`make release` uses `-march=native` and is **not** distributable — on the
AVX-512-VNNI CI runner it would bake in AVX-512 and `SIGILL` on older CPUs. The
distribution build is therefore separate:

```bash
make dist CC=gcc      # -> ./davros (portable)
```

Design — **per-TU multiversioning** (leverages the existing `simd_dispatch`):

- The bulk compiles at a portable baseline: **`-march=x86-64-v2`** (SSE4.2/POPCNT,
  ~2009+ CPUs). Override with `make dist DIST_MARCH="-march=x86-64-v3"` to raise
  the floor to AVX2.
- Each SIMD kernel TU carries its **own** ISA flag (`-mavx2/-mfma/-mf16c`,
  `-mavx512*`, `-mavx512vnni`, `-mavxvnni`) via the per-file rules in the
  Makefile, so AVX2 / AVX-512 / VNNI are **selected at runtime** by CPUID
  (`tn_simd_init` / `tn_cpu_features_detect`), not at compile time.
- `src/math/simd_dispatch.c` stays at the baseline (no SIMD in the always-run
  startup path) but is compiled with `-DTN_FORCE_DISPATCH_ALL` so every runtime
  branch is present even though the dispatcher TU itself emits no AVX.
- On Linux AArch64 `make dist` builds at **`-march=armv8-a -mtune=neoverse-n1`**
  and compiles the directly-called model kernels twice, at that baseline and with
  `-march=armv8-a+dotprod` (math/kernel_copies.h); the binary runs the dotprod
  copy where the kernel reports it (HWCAP) and the baseline copy elsewhere, so
  one binary runs on a Raspberry Pi 4 (Cortex-A72) and uses SDOT on a Graviton
  or Cortex-X core.  `TN_CPU_DISABLE=dotprod` runs the baseline copy anywhere.
- The model kernels the forward pass calls directly (the Makefile's
  `KERNEL_TUS`: matmul_q*, matmul_f16, q8_0_act, parallel_matmul, ...) choose
  their SIMD path at compile time, so the portable build compiles each of them
  three times: at the baseline, with the AVX2 flags and with the AVX-512 flags,
  renamed by `include/math/kernel_copies.h`. `src/math/kernel_dispatch.c`
  defines the public names and calls the copy the CPU runs, chosen once before
  `main`. `davros --version` prints it (`Model kernels: AVX-512`), as do the
  start-up `Active:` line and `GET /v1/config` (`runtime.model_kernels`), and
  `TN_CPU_DISABLE=avx512f` or `=avx2` steps it down for a test.
  `make check-dist-isa` (part of `make test`) fails when a TU that picks an AVX2
  or AVX-512 path at compile time would be built only at the baseline.
- No copy gets an AVX-512 VNNI flag, because the AVX-512 one also runs on CPUs
  without VNNI (Skylake-X). A VNNI kernel in one of those files carries a target
  attribute and a run-time check, or lives in a file of its own that is built
  with the flag; `make check-dist-isa` fails on one gated on the compile-time
  macro. `make check-dist-vnni` builds the portable binary, links its objects
  into `tests/portable/vnni_reach.c` and, on a CPU with VNNI, fails when the
  Q2_0 or Q4_K row kernels are not the VNNI ones (elsewhere it prints
  "skipped").  It then runs with VNNI turned off, where the public entries must
  give the other path's results.  Gate 1 runs both on a host with VNNI.
- Before `main`, `src/core/isa_check.c` compares the features the build's
  global flags use with the CPU and exits 1 with a message naming any that are
  missing, instead of a `SIGILL` later.
- Linking: `-static-libstdc++ -static-libgcc` (the chat-template engine,
  `src/tokenizer/chat_template.cpp`, is C++), so the only runtime deps are
  `libc` / `libm` (verify with `ldd`). That needs `libstdc++.a`: Fedora and RHEL
  ship it in `libstdc++-static`, and `make dist` stops at once naming it when the
  link cannot find it. The release tarball is built in `ubuntu:22.04` (glibc
  2.35) and runs on glibc ≥ 2.35; the musl tarball is fully static.

CMake parity: `cmake -DDAVROS_DIST=ON` produces the same portable binary (the
Makefile remains canonical for releases).

## Minimum-CPU envelope

| Workload | Floor | Notes |
|----------|-------|-------|
| Every model (BitNet, GGUF quantized and dense) | **x86-64-v2** (~2009+) | below AVX2 every kernel runs its scalar path |
| SIMD model kernels | **AVX2 + FMA + F16C** (Haswell 2013+) | the AVX2 copy of the direct-call kernels |
| Best throughput | AVX-512 / **VNNI** auto-detected | the AVX-512 copy; VNNI and AMX kernels check the CPU themselves |

AVX2 gives ~15× over scalar for ternary matmul, so the binary keeps full runtime
dispatch — a scalar-only portable build would be unacceptably slow.

The start-up check and the kernel copies are for gcc and clang builds. An MSVC
build (Windows x64) compiles every file, the check included, with CMake's
`/arch:AVX2` (`ENABLE_AVX2`, on by default), so it runs only on CPUs with AVX2.

## Supported models (documented & verified)

| Model | Format | Source | Golden output (`--temperature 0`) |
|-------|--------|--------|-----------------------------------|
| SmolLM2-135M-Instruct | F16 dense GGUF (271 MB) | `bartowski/SmolLM2-135M-Instruct-GGUF` | "The capital of France is **Paris**." |
| BitNet-b1.58-2B-4T | ternary `.bin` (1.1 GB) | `microsoft/bitnet-b1.58-2B-4T` → `tools/convert_hf_bitnet.py` | "…**Paris**" |
| DeepSeek-V2-Lite-Chat | Q4_K_S / Q2_K GGUF (MoE+MLA) | HuggingFace GGUF | "…**Paris**." / Germany→"**Berlin**" |

Runtime variation flags: `--simd {auto,avx2,avx512f,vnni,scalar}`,
`--classifier {auto,bf16,int8,int4,auto-fast}`, `--threads N`. See `README.md`.

## Verification (run before tagging)

```bash
make test CC=gcc && make test CC=clang        # every tests/*.c, ASan/UBSan, mock weights
make dist CC=gcc
file ./davros                      # ELF x86-64
ldd  ./davros                      # only libc/libm/ld (no libstdc++/libgcc)
./davros --version                 # prints version + detected backend, exit 0
for b in scalar avx2 avx512f vnni; do TN_FORCE_BACKEND=$b ./davros --version; done
for c in "" avx512f avx2; do TN_CPU_DISABLE=$c ./davros --version | grep 'Model kernels'; done

# Real-model golden output (network permitting):
curl -fsSL -o models/smollm2.gguf \
  https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-f16.gguf
./davros --model models/smollm2.gguf \
  --prompt "What is the capital of France?" --max-tokens 30 --temperature 0 --threads 2 | grep -i paris
```

`tools/release/check-all.sh` runs these checks on every artefact (the version, `--help`, each
SIMD tier, the static link, the Vulkan module of each package and, with a model, the golden
prompt); the release workflow runs it after the builds, and skips only the golden prompt and the
dist leg when the HuggingFace download fails.  Its dist leg runs the glibc tarball's binary beside
a `make release` build of the source tarball, on the same CPU and compiler, on every model given:
the greedy text must be the same and the decode rate within 10% (`DIST_MIN_RATIO`), so a kernel
the portable build left at the baseline fails the release.  Give it one model per weight family
(F16, Q8_0, Q4_K and, on a host with the memory, GPT-OSS's MXFP4); the workflow gives SmolLM2-135M
in F16, Q8_0 and Q4_K_M.

## Release-candidate gates

A release candidate passes eight gates (gate 5 in two parts), each run on the candidate's commit.
A step counts only when its own result line shows it ran: a count (`N passed, 0 failed`, `N/N
tests passed`) or the device it ran on.  A skipped step is not a pass, and a gate whose host is
down is "not run", never carried over from an earlier commit.

| Gate | Host | What runs |
|---|---|---|
| 1. Tests | x86-64 Linux with AVX-512, 16 cores, gcc and clang | `make release`, `make test` and `make debug` with each compiler at 0 warnings; the golden prompt; `tests/golden_regression.sh`; every `tests/e2e_*.sh` that needs no GPU; `make release VULKAN=1` and `test_vk_ops` on llvmpipe; `make check-dst DST_SEEDS=50` with each compiler; `make check-eval`; `make check-dist-vnni`; the fuzz corpus replay with each compiler; ten minutes of libFuzzer on every target |
| 2. Packages | Linux with podman; then an x86-64 host with AVX and no AVX2 | `tools/release/build-all.sh` for every format and `tools/release/check-all.sh` on the result, its dist leg on SmolLM2-135M in F16, Q8_0 and Q4_K_M and on GPT-OSS-20B; then the glibc and musl tarballs on the AVX-only host: `--version` reports the baseline model kernels and the golden prompt answers on SmolLM2-135M F16 and Q8_0 and on SmolLM2-1.7B Q4_K_M |
| 3. NVIDIA GPU | CUDA and Vulkan with cooperative matrices (an A10G) | `make release CUDA=1`, `test_cu_ops`, `test_cu_model` (the device draft part included) and `test_enc_device`; `make release VULKAN=1` with the test binaries built at the release flags (a sanitized binary cannot load the NVIDIA driver): `test_vk_ops` ten times, `test_vk_model` on six models; every e2e script that takes a device, on `cuda` and on `vulkan` |
| 4. Mesa and other toolchains | Fedora with podman and an Intel GPU | the HIP module in a ROCm container at 0 warnings with no undefined `cuda*` symbol; `make dist` in a Fedora container and the checks under "Verification"; `tests/e2e_safetensors.sh`, `e2e_fit.sh` and `e2e_mamba_reference.sh`; `test_vk_ops`, `test_vk_model` and the device e2e scripts on llvmpipe and on the Intel GPU |
| 5. Windows | Windows 11 with an Intel Arc GPU and NPU | MSVC and clang-cl builds at 0 warnings, `ctest` and the golden prompt with each; the same two builds with `-DDAVROS_VULKAN=ON` and the OpenVINO module; `test_vk_ops` and `test_vk_model` on the Arc; the e2e scripts under Git Bash (`tests/windows/e2e_env.sh`) on the CPU, the Arc and the NPU |
| 5b. Windows, a second toolchain | Windows Server 2022, Visual Studio 2022 Build Tools | MSVC and clang-cl builds at 0 warnings, `ctest` twice in each build directory (the second run takes the tests in ctest's cost order), the golden prompt with each.  It has no GPU and no NPU: a pass here does not stand in for gate 5 |
| 6. BSD and illumos | FreeBSD (clang), illumos (gcc) | on FreeBSD `gmake release` at 0 warnings, the golden prompt and `gmake test`, once for the host's own CPU and once for the AVX2 code; on illumos `gmake release` |
| 7. Agent models on a GPU | CUDA and Vulkan, 24 GB | the CUDA tests of gate 3 at the card's architecture; one build with both modules; for GPT-OSS-20B, Gemma 3, Gemma 4, Qwen3.5, Qwen3.6-35B-A3B, Qwen3-Coder-30B and Qwen4-35B-A3B, three greedy chat replies on `--device cuda` and on `--device vulkan` against the CPU's, and llama.cpp's the same way: equal, or for each parting the first token that differs and the two best tokens of both sides.  Facts for a ruling, not a verdict |
| 8. Agent benchmark | the GPU host of gate 7 | `tools/bench_serve.py --prompt-set agent` against llama.cpp with identical config, the config table written before the run: every turn answered by both servers |

### Running the gates

The scripts are in `tools/release/gates/`.  A driver runs on your machine and takes the host as
an ssh destination; it launches, leases and tears down nothing.  The tree a gate tests is `git
archive` of the commit and of its libxtc (`third_party/libxtc` must be initialised), never a
worktree's files.  Run a driver detached: a gate takes from twenty minutes to four hours.

```bash
G=tools/release/gates
setsid nohup bash $G/gate.sh 1 <commit> user@linux-avx512 > /dev/null 2>&1 &
setsid nohup bash $G/gate.sh 3 <commit> user@nvidia-host  > /dev/null 2>&1 &
setsid nohup bash $G/gate.sh 6 <commit> user@freebsd-host > /dev/null 2>&1 &
GATE5B_MODELS=<dir> setsid nohup bash $G/gate5b.sh <commit> Administrator@win-server \
    > /dev/null 2>&1 &
```

Each writes `gate-logs/gate<N>-<sha>.out` (`GATE_OUT` names another directory): a line a step
(`PASS`, `FAIL`, `XFAIL`, `SKIP` or `INFO`), a `WALL` line, then `GATE<N>-END`.  `SKIP` means the
step did not run.  `XFAIL` is a known failure that names its row.  `floors.txt` keeps the least
count of tests each platform accepts (result lines of `make test`, the tests run under
ThreadSanitizer, binaries run by `gmake test`, ctest's total): a run under its floor is a `FAIL`, so a tree that lost a test cannot pass; raise
a floor in the commit that adds tests.  The leg's logs are fetched into
`gate-logs/gate<N>-<sha>/`.  `gate.sh`'s
header lists its environment (`GATE_DIR`, `GATE_MODELS`, `GATE_FILES`, `GATE_ENV`,
`GATE_SSH_OPTS`, `GATE_MIN`); each leg's header lists its own.  The driver polls the host by ssh
once a minute, and every five minutes while the leg's last line is `INFO timing` (gate 2's decode
rates, gate 8): do not log in then either.

| Gate | Script | What the host needs beyond ssh |
|---|---|---|
| 1 | `gate.sh 1` (`gate1-leg.sh`, `matrix.sh`) | Ubuntu 24.04 with sudo for apt; it downloads its models.  `e2e_encoders` wants files no public URL has: `encoders/` (ModernBERT embed and rerank, typed-decisions) and `encoders-api/` in the directory `GATE_MODELS` names; without them it is a `SKIP` line |
| 2 | `gate.sh 2` (`gate2-leg.sh`), then `gate2-avx.sh` by hand | podman.  A candidate is a tagged commit; a commit without a release tag gets `GATE2_TAG` in the leg's own clone only, since the `.rpm`, `.apk` and Arch recipes take a tag's version and not `git describe`'s.  `gate.sh` fetches the two tarballs; copy them with `gate2-avx.sh` to the AVX-only host and run it there with `GATE2_MODELS`, a directory with `smollm2.gguf`, `smollm2-q8_0.gguf` and `smollm2-1.7b-q4_k_m.gguf` |
| 3 | `gate.sh 3` (`gate3-leg.sh`, `cuda-leg.sh`) | Ubuntu 24.04 with the NVIDIA driver and sudo for apt.  `GATE_MODELS` brings `mla-tiny.gguf` (`tools/mktiny_mla.py`), `Qwen3-4B-DFlash-bf16.gguf` and `encoders/`.  `GATE3_ARCH` for a card that is not sm_86 |
| 4 | `gate.sh 4` (`gate4-leg.sh`) | `GATE4_MODELS`, the two container images (`GATE4_HIP_IMAGE`, `GATE4_DIST_IMAGE`), `E2E_PYTHON`; nothing else may use the Intel GPU meanwhile |
| 5 | `gate5.sh <commit> <windows> <linux>` (`gate5/`) | on Windows: Visual Studio with clang-cl, the OpenVINO runtime (`GATE5_OPENVINO`), Python (`GATE5_PYTHON`), Git for Windows, ssh with PowerShell as its shell, and no sleep during the run.  The Linux host compiles the commit's shaders and packs the Vulkan headers (Windows has no glslc there).  `GATE5_MODELS` |
| 5b | `gate5b.sh <commit> <windows>` (`gate5b/`) | a fresh Windows Server 2022 started with `gate5b/userdata.ps1` as its user data (put your public key in it); the gate installs the Build Tools itself.  `GATE5B_MODELS` with `smollm2.gguf` and `smollm2-q8_0.gguf`: the run copies both into the tree's `models` directory before ctest, where `test_server_procs` reads them |
| 6 | `gate.sh 6` (`gate6-leg.sh`, POSIX sh) | FreeBSD: sudo for `pkg`, and name resolution (a cloud image can boot with an empty `/etc/resolv.conf`: `sudo resolvconf -u`).  `GATE6_BUILDS` (default `native avx2`; `avx2` needs an AVX-512 host).  illumos: gcc and gmake |
| 7 | `gate.sh 7` (`gate7-leg.sh`, `cuda-leg.sh`, `greedy.sh`) | a `gate-env.sh` in `GATE_FILES` (`gate-env.example.sh` says what it sets: the CUDA and Vulkan make variables, the model directory, llama.cpp's `llama-server` built for both devices); libfaketime; the models of `greedy-models.txt`.  Build `llama-server` after gate 3 has run on the host: its apt step moves `/usr/local/cuda` to CUDA 13.0.  llama.cpp for CUDA also needs `nvml.h` (the package `cuda-nvml-dev-13-0`), which gate 3 does not install |
| 8 | `gate.sh 8` (`gate8-leg.sh`) | gate 7's `gate-env.sh` with `LLAMA_BUILD`, the llama.cpp build its config table names; vLLM's benchmark library (`GATE8_VLLM`) |

`greedy.sh` asks every prompt with the prompt cache off and starts every server at noon UTC of
`GREEDY_DATE` (libfaketime), because a reply that reuses a cached prefix depends on what was
asked before it and GPT-OSS's chat template writes the date into the prompt.  It fails a reply
that reused cached tokens or came from a server on another day.

## Versioning

- SemVer. A tag with a pre-release part (`v1.0.0-rc1`) publishes as a **prerelease**.
- The tag (`vX.Y.Z`) is the version embedded in the binary (`--version`), via
  `git describe` (or the source tarball's VERSION file) → `-DDAVROS_VERSION` (Makefile / CMake).

## Maintaining published releases (standing rules, 2026-10-22)

Sources: SemVer 2.0 §3 ("once a versioned package has been released, the contents of that version
MUST NOT be modified; any modifications MUST be released as a new version"), Keep a Changelog 1.1
(`[YANKED]`), GitHub release immutability, OpenSSF coordinated-vulnerability-disclosure guide.

1. **A published release never changes.** Never replace or delete its assets, never move, delete
   or re-push its tag, never rebuild it. Users' checksums, `install.sh` and reproducibility depend
   on that. Any fix ships as a **new version**.
2. **Only the release notes may be edited**, and only to *add* a dated notice at the top
   (superseded by vX, known issues, security advisory link). Never rewrite or remove the
   original notes.
3. **Every fix that lands is triaged against the releases people use** (the latest release, and
   any release `SECURITY.md` lists as supported):
   - security issue reachable in a shipped feature, data loss, or a crash on supported
     hardware → a release within `SECURITY.md`'s timeline (critical: 14 days). A patch release
     (`x.y.Z`) when the fix is small; when `[Unreleased]` already holds a release's worth of
     tested work, the next minor release *is* the fix — don't hold it back for features;
   - anything else → rolls into the next planned release.
   Record the triage outcome in `docs/ai/decision-log.md`.
4. **Security fixes**: coordinate through a private GitHub Security Advisory (draft → fix →
   publish with the release), request a CVE when the impact warrants it, list them under
   `### Security` in the changelog, credit the reporter, and add a notice to every affected
   release's notes (rule 2).
5. **A broken release** (wrong or unusable artifact, build that crashes on supported CPUs, a
   security hole with no quick fix): publish the fixed version first, then mark the bad one
   `## [x.y.z] - date [YANKED]` in `CHANGELOG.md` and add a notice to its notes. Keep its assets
   unless they are malicious or must go for legal reasons — deleting breaks checksums and history.
6. **Supported versions** are stated in `SECURITY.md` (pre-1.0: the latest release and `master`;
   no backports to older 0.x releases). Change the table when that policy changes.
7. **Before tagging** (in addition to "Verification" above): every workflow green on the tag
   commit — CI (incl. macOS, golden, installer) **and** the Independent Security Audit;
   `CHANGELOG.md` section promoted and `tools/changelog.py check` clean; artefacts built only from
   the tag (`release.yml`, or `tools/release/build-all.sh` for the Codeberg copy).
8. **After publishing**: download the live assets on a clean machine, verify `SHA256SUMS`, run
   `install.sh --version <v>` and `davros --version`; then add the superseded notice (rule 2) to
   the previous release when this one fixes something users of it should know about.
9. **Deprecations** follow the changelog guidance: announce in release N, remove no earlier than
   N+1 and name that release in the deprecation (Project Zero's `adaptive_ai_engine` alias was
   deprecated in 0.2.0 and removed in 0.3.0), and say so in both releases' notes.

## Hardening note

Third-party Actions are avoided (the release is cut with the preinstalled `gh`
CLI); first-party `actions/*` are GitHub-owned. For maximum supply-chain
hardening, pin every `uses:` to a 40-char commit SHA:
`gh api repos/<owner>/<action>/commits/<tag> -q .sha`.
