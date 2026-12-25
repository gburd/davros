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
#    "## [1.0.0] - 2026-12-30" with the entries that were under Unreleased,
#    and update the link references at the bottom:
#      [Unreleased]: https://codeberg.org/gregburd/davros/compare/v1.0.0...HEAD
#      [1.0.0]: https://codeberg.org/gregburd/davros/compare/v0.2.0...v1.0.0
python3 tools/changelog.py check            # format lint (also runs in CI)
python3 tools/changelog.py notes v1.0.0     # preview the release notes
git commit -m "Release v1.0.0" CHANGELOG.md
# 2. Build and check every artefact on a Linux host with podman (or CONTAINER=docker):
git tag -a v1.0.0 -m "davros v1.0.0"
sh tools/release/build-all.sh v1.0.0 /scratch/davros-v1.0.0
sh tools/release/check-all.sh /scratch/davros-v1.0.0 models/smollm2.gguf \
    models/smollm2-q8_0.gguf models/smollm2-q4_k_m.gguf models/gpt-oss-20b-MXFP4.gguf
# 3. Push the tag: the workflow rebuilds, rechecks and publishes the GitHub release.
git push origin v1.0.0
# 4. Attach the files from step 2 (minus the *.log files) to the Codeberg release by hand.
```

The workflow: refuses a tag that has no `CHANGELOG.md` section, runs the full test suite (gcc +
clang), builds each artefact in its own job (a failing distro does not stop the others), checks
them all in fresh containers, and publishes a release with every artefact, `install.sh` and
`SHA256SUMS`, and that changelog section as its notes.  A tag with a pre-release part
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
