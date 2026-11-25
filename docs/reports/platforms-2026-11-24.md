# davros on FreeBSD, riscv64 and illumos (2026-11-24)

First builds of davros off Linux and macOS (ROADMAP Stage 4 items 2 and 4, branch wip/w4-plat).
Every platform builds with plain `make`/`gmake`: the Makefile detects the OS and CPU and sets
the feature macros, libraries, `-march` and sanitizers.

| | nuc | lixr | lixi |
|---|---|---|---|
| OS | FreeBSD 15.1-RELEASE-p2 | Bianbu (Ubuntu) Linux 6.18, riscv64 | illumos (solnix), SunOS 5.11 |
| CPU | i7-8809G, 4 cores / 8 threads, AVX2 | SpacemiT X100, 8 cores (+8 A100), RVV 1.0, VLEN 256, Zvfh | i9-12900H, 20 threads, AVX-VNNI |
| Compiler | clang 19.1.7 (base), libc++ | gcc 15.2, clang 21.1 | gcc 15.3 |
| libxtc I/O backend | kqueue | epoll | solaris (event ports) |
| Sanitizers in `make test` | ASan + UBSan | ASan + UBSan | UBSan (trap mode); no ASan runtime |
| GPU | Radeon RX Vega M GH, RADV (Mesa from pkg) | none | none |

## Results

| Check | nuc (FreeBSD) | lixr (riscv64) | lixi (illumos) |
|---|---|---|---|
| `make release` | pass, 0 warnings | gcc and clang pass, 0 warnings | pass, 0 warnings |
| `make test` | 139 binaries pass (clang ASan) | gcc and clang: 139 pass each (about 8 h under ASan) | 139 pass (31 min) |
| `make debug` | pass | gcc pass | not run (no ASan) |
| golden Paris | pass | pass (RVV and scalar) | pass |
| golden_regression | 27/28 (see below) | not run | 28/28 |
| e2e (matrix CPU list) | all pass | not run | all pass |
| `gmake VULKAN=1` | pass, 0 warnings | n/a | n/a |
| test_vk_ops | 83/83 | | |
| test_vk_model | 135M Q8_0 376/376, Q4_K_M 542/542; 1.7B Q8_0, Q4_K_M pass | | |
| `--device vulkan --server` | Paris (135M Q8_0, 1.7B Q4_K_M) | | |
| e2e_gpu_split (135M F16) | 16/16 | | |

The e2e list is the matrix's (the scripts under `tests/`): `golden_regression`,
`e2e_utf8`, `e2e_parallel`, `e2e_api_concurrency`, `e2e_completions`, `e2e_engine_restart`,
`e2e_server_io`, `e2e_json_mode`, `e2e_remote_layers`, `e2e_sampling_api` and
`e2e_crash_dump`. On illumos the scripts need GNU `timeout` and `seq`, which the
host lacks: they ran with nix's coreutils on PATH. The full matrix on Linux (arnold, clang)
still passes after the changes.

golden_regression on FreeBSD fails one string. FreeBSD's libm (`expf`, `sinf`, `powf`) rounds
differently from glibc's in the last bit. That moves the logprobs by about 1e-3, so the `/agent`
check's 16-token reply flips at token 7, where the model's top two choices are close: "the city
of Paris, a city of culture, history, and art" against glibc's "a city of 2.5 million
inhabitants". Every other golden prompt matches. This is not a davros bug; the check's expected
string is libm-specific.

## Decode speed: GPU against CPU on the nuc

Single request through the server, 128 tokens with `ignore_eos`, temperature 0. Each round
starts one server per mode, alternating GPU and CPU; the first request of a server is warm-up.
Six rounds, two requests each. The GPU runs `--device vulkan --gpu-layers all`; the CPU runs 8
threads. Load before the run was 0.4, with nothing else on the host.

| Model | GPU tok/s (sd) | CPU tok/s (sd) | GPU / CPU |
|---|---|---|---|
| SmolLM2-135M Q8_0 | 189.4 (5.3) | 159.4 (0.6) | 1.19 |
| SmolLM2-135M Q4_K_M | 196.7 (8.0) | 194.5 (0.4) | 1.01 |
| SmolLM2-1.7B Q8_0 | 34.4 (0.7) | 14.3 (0.3) | 2.41 |
| SmolLM2-1.7B Q4_K_M | 40.1 (0.8) | 24.2 (0.1) | 1.66 |

The startup placement probe picks the GPU alone for both sizes ("GPU alone 205 tok/s, CPU alone
179" on 135M Q8_0; 43 against 27 on 1.7B Q4_K_M). The Vega M has no integer dot product path
in davros's Q8 shaders (`matvec_q8 skipped` in test_vk_ops: the driver lacks subgroup size
control), so it runs the F32-activation kernels.

## RVV kernels on lixr

`src/math/matmul_rvv.c` holds RVV 1.0 row kernels for Q8_0, Q4_K, Q6_K and F16. That file
alone is built with `-march=rv64gcv_zvfhmin`; the rest of the binary stays RV64GC and checks
`riscv_hwprobe` (falling back to `AT_HWCAP`) before taking the vector path. The Q8_0, Q4_K and
Q6_K dots reproduce the scalar kernels' integer sums, so they give the same bits; the unit tests
check that, and a planted wrong scale fails them.

A/B on one binary, RVV against `TN_FORCE_BACKEND=scalar`, interleaved, 6 rounds each, 64 tokens,
temperature 0, pinned to the X100 cores (`taskset -c 0-7`):

| Model | Threads | RVV tok/s (sd) | scalar tok/s (sd) | Speed-up |
|---|---|---|---|---|
| SmolLM2-135M F16 | 1 | 11.89 (0.04) | 2.26 (0.00) | 5.3x |
| SmolLM2-135M Q8_0 | 1 | 12.52 (0.00) | 5.51 (0.00) | 2.3x |
| SmolLM2-135M Q4_K_M | 1 | 4.87 (0.00) | 3.52 (0.01) | 1.4x |
| SmolLM2-135M Q8_0 | 8 | 50.87 (0.94) | 28.25 (0.40) | 1.8x |
| SmolLM2-135M Q4_K_M | 8 | 23.80 (0.38) | 18.21 (0.26) | 1.3x |
| SmolLM2-1.7B Q8_0 | 8 | 6.00 (0.02) | 2.77 (0.01) | 2.2x |
| SmolLM2-1.7B Q4_K_M | 8 | 5.92 (0.03) | 1.98 (0.01) | 3.0x |

The 135M Q4_K_M file comes from davros's own `--quantize` of the F16 model. 180 of its 272
tensors have rows that are not a multiple of 256, so they fell back to Q5_0, and after the Q4_K
and Q6_K kernels, `tn_dot_q5_0_q8_0`'s scalar path takes 67% of its decode (perf). lixr's idle
load average is about 3 (the wifi IRQ thread); the spreads above are the measured ones.

Update 2026-11-25: every quant type now has an RVV kernel, and all of them run about twice as
fast as the ones above (SmolLM2-1.7B Q4_K_M 7.4 tok/s, Q8_0 7.8 on 8 threads); see
[rvv-2026-11-25.md](rvv-2026-11-25.md).

## What changed

- Makefile: `OS_DEFS` (FreeBSD `__BSD_VISIBLE` and `_XOPEN_SOURCE=700`, for libc++'s
  `isascii`; SunOS `__EXTENSIONS__`), `-lrt` on FreeBSD, `-lrt -lsocket -lnsl` on illumos,
  `MARCH_NATIVE` (`-march=rv64gc` on riscv64, which has no `-march=native`), `SAN` (UBSan in trap
  mode on illumos), and FreeBSD's `VK_HEADERS`/`VK_LOADER` defaults of /usr/local.
- chat_template.cpp: `tn_parse_double()` replaces float `std::from_chars`, which FreeBSD's libc++
  deletes. It scans from_chars's grammar for the extent and lets strtod convert, with the
  locale's decimal point.
- file_backed.c: ZFS refuses `posix_fallocate`, so the file is sized with ftruncate there
  (`--kv-offload` failed to start on FreeBSD and illumos).
- vk.c: the fence waiter builds on FreeBSD (eventfd).
- Tests: several fixes for bugs that Linux defaults hid (docs/ai/mistakes.md 2026-11-24), and
  `tests/lsan.supp` for riscv64 LSan, which does not scan thread-specific data.

## Known gaps

- test_server_procs skips its three contained-fault cases on FreeBSD under ASan. After libxtc's
  recovery `siglongjmp` leaves the handler, the fiber's stack keeps the redzone poison of the
  skipped frames, and the at-exit hook reports a stack-buffer-overflow. A non-ASan build passes
  them, and so does unpoisoning the fiber stack in libxtc's recovery path, so the fix belongs in
  libxtc.
- libxtc's `xtc_accel_wait_fence` is NOSYS on FreeBSD, because its configure enables accel only
  with the Linux DRM headers. The engine therefore waits for the GPU on the device thread there;
  the fence fd itself is pollable.
- The CLI (`--prompt`) does not take `--device vulkan` on any OS, so GPU numbers here are
  server numbers.
- `--engines 2` KV-refusal and the `--kv-offload` mapping check in e2e_parallel need Linux
  procfs and skip elsewhere.
