# CPU prompt processing and decode against llama.cpp, 2026-11-29

davros trailed llama.cpp in prompt processing on every CPU host measured on 2026-11-27, and in
single-request decode on the Xeon (ROADMAP "Where davros stands", priority 7, item 3.2). This
round replaced the prompt GEMMs on aarch64 (NEON with dotprod) and on Intel AMX, and changed two
things on the decode path. Every kernel gives each result the same bits as the one it replaced, so
text and perplexity do not move. Raw data: [`benchmark_results/cpu_2026-11-29/`](../../benchmark_results/cpu_2026-11-29/).

| | |
|---|---|
| wixa | Cortex-X1C, 8 cores (asimddp, no i8mm or SVE), 16 GB; WSL2 VM on Windows ARM64; gcc 14.4. davros and llama.cpp on cpus 4-7, 4 threads |
| floki | i7-12800H (AVX2, AVX-VNNI), 62 GB; gcc. 6 threads, one per P-core (cpus 0, 2, ..., 10). Shared with other agents |
| c7i | EC2 `c7i.8xlarge` (hound, us-east-2a): Xeon Platinum 8488C, 16 cores / 32 threads, AMX and AVX-512 VNNI, 64 GB, Ubuntu 24.04, gcc 13, THP off. 16 threads on cpus 0-15 (one per core) |
| davros | master `8f400a28` against `wip/w7-cpu` (`28d35261` for the final tables), `make release` |
| llama.cpp | `7d7f028`, CPU build with `GGML_NATIVE=ON` |
| Models | SmolLM2-1.7B-Instruct Q8_0 and Q4_K_M; Qwen2.5-1.5B-Instruct Q4_K_M on wixa |

## Method

`tools/bench_pp` runs a fixed 512-token prompt through `transformer_forward_multi_ex` in 128-row
passes (as the CLI's prefill did), then decodes 32 or 128 tokens one at a time, and prints a hash
of the prompt's last logits. The A/B runs master and the branch interleaved, one round each per
model, 6 rounds, under the host's benchmark lock; `llama-bench -p 512 -n 32 -d 0,512` runs in the
same loop. Decode is compared at the same depth: bench_pp decodes after its prompt, so its tg32
is against llama-bench's `tg32 @ d512`. On every host the hash of the branch equals master's in
every round.

## Prompt processing (pp512, tokens/s, mean of 6 rounds)

| Host, model | master | branch | llama.cpp |
|---|---|---|---|
| wixa, SmolLM2-1.7B Q8_0 | 97.7 | 121.2 | 143.4 |
| wixa, Qwen2.5-1.5B Q4_K_M | 52.3 | 107.2 | 109.0 |
| c7i, SmolLM2-1.7B Q8_0 | 669.0 | 734.0 (860.3 in 512-row passes) | 874.4 |
| c7i, SmolLM2-1.7B Q4_K_M | 367.1 | 690.9 (781.2 in 512-row passes) | 887.3 |
| c7i 2026-11-30, SmolLM2-1.7B Q8_0 | 819.7 (877.6) | 930.4 (1007.6) | |
| c7i 2026-11-30, SmolLM2-1.7B Q4_K_M | 408.7 (370.6) | 836.6 (945.9) | |
| floki, SmolLM2-1.7B Q8_0 (median) | 132.5 | 130.2 | 121.4 |
| floki, SmolLM2-1.7B Q4_K_M (median) | 150.7 | 151.3 | 152.1 |

Where AMX runs, the CLI and the server's single-sequence paths take 512-row passes (on wixa and
floki the pass size made no difference), so the c7i numbers in parentheses are what
`davros --prompt`, the REPL, `--agent`, a server without `--parallel` and the server's exclusive
jobs (best_of, mcts, images, `/v1/completions` echo with logprobs) see. The batch core
(`--parallel N`) keeps `--max-batched-tokens 128`, and `--perplexity` its own 64-row passes.
floki's rows are medians of 6 rounds whose load rose from 1.7 to 6.3 (other agents' jobs; single
rounds swung by 2x for all three engines). The branch does not change the AVX2 prompt kernels.

The two `c7i 2026-11-30` rows are a second c7i.8xlarge, after the review fixes: 6 interleaved
rounds, 128-row passes and in parentheses 512-row passes, llama.cpp not rerun
(`c7i-2026-11-30/pp-ab.txt`). This host measured every cell 9-27% above the first one, so
compare within a host. The branch's 128-row Q4_K_M rounds spread from 749 to 856 tok/s (one low
round) and master's 128-row Q8_0 from 788 to 834; the other cells' rounds are within 2%. The
logits hash is equal for master and the branch in every round.

## Decode (tokens/s, mean of 6 rounds)

| Host, model | master | branch | llama.cpp | depth |
|---|---|---|---|---|
| wixa, SmolLM2-1.7B Q8_0 | 14.8 | 14.9 | 14.3 | 512 |
| wixa, Qwen2.5-1.5B Q4_K_M | 24.2 | 25.4 | 25.6 | 512 |
| c7i, SmolLM2-1.7B Q8_0 | 55.3 | 57.9 | 54.9 | 512 |
| c7i, SmolLM2-1.7B Q4_K_M | 71.9 | 72.2 | 60.3 | 512 |
| c7i, SmolLM2-1.7B Q8_0 (2026-11-30) | 55.3 | 60.7 | 73.5 (first host, depth 0) | 16 |
| floki, SmolLM2-1.7B Q8_0 | 29.2 | 30.3 | | 16 |
| floki, SmolLM2-1.7B Q4_K_M | 47.1 | 47.3 | | 16 |

wixa's llama.cpp decode column comes from a separate 3-round `llama-bench -d 512` run under
the same lock (the A/B loop's llama-bench then ran at depth 0). At depth 512 davros decodes at or
above llama.cpp on both hosts but Qwen2.5 Q4_K_M on wixa (25.4 against 25.6). At a short
context llama.cpp is still 20% ahead on the Xeon's Q8_0: it reads Q8_0 weights repacked for
AMX/VNNI (`--repack 0` takes it to 55.8), while davros streams the GGUF rows.

The branch's short-context Q8_0 gain is the four-row prefetch in the Q8_0 GEMV. The c7i
short-context row is a second c7i.8xlarge on 2026-11-30 (llama.cpp not rerun there), 6
interleaved rounds: master 55.2 to 55.3 in every round, the branch 60.6 to 60.8
(`c7i-2026-11-30/tg-ab.txt`). The first host's final A/B measured 58.4 to 60.7 in 3 rounds
(`c7i/ab-final.txt`): master's figure differs between the two hosts, the branch's does not. On
floki (AVX-VNNI, 6 rounds at load 1-5) the prefetch gave 29.2 to 30.3, Q4_K_M (which does not
use it) 47.1 to 47.3. With the plain AVX2 form of the GEMV forced (`DAVROS_Q8A_VNNI=0`, the
kernel of an AVX2 CPU without VNNI), floki on 2026-11-30 (6 P-core threads, 6 interleaved
rounds, load 2.2 to 5.0) gave 26.9 to 28.3 (+5.1%; the branch ahead in 5 rounds by 0.9 to 2.8,
level in one; `floki/ab-floki-avx2.txt`), and the second c7i 54.8 to 59.1 (+7.9%, 6 rounds, no
overlap; `c7i-2026-11-30/avx2-ab.txt`). The plain KV stores do not change decode: 55.5 to
56.0 on the c7i in 3 rounds, and BitNet below.

## Serving on the c7i (bench_serve, Q8_0, 512 in / 128 out, 16 slots, 2 rounds)

Output tokens/s at concurrency 1 / 4 / 16; TPOT and TTFT p50.

| engine | c1 | c4 | c16 | TPOT c1 | TTFT c1 |
|---|---|---|---|---|---|
| davros master | 40.7 | 70.4 | 94.9 | 18.6 ms | 787 ms |
| davros branch | 43.0 | 74.5 | 101.9 | 17.8 ms | 728 ms |
| llama.cpp | 43.6 | 63.2 | 75.8 | 17.8 ms | 678 ms |

On this host llama.cpp measured 3-15% below the 2026-11-19 c7i
([serve-l4-c7i](serve-l4-c7i-2026-11-19.md)): compare within the run. A 512-row
`--max-batched-tokens` gave 43.1 / 76.3 / 110.9 tok/s but took c4's TTFT p50 from 1.07 to 1.82 s,
so the default stays.

## Serving on wixa (bench_serve, SmolLM2-1.7B Q8_0, 256 in / 64 out, 16 slots, 4 threads, 2 rounds)

| engine | c1 | c4 | c16 | TPOT c4 | TTFT c4 |
|---|---|---|---|---|---|
| davros master | 9.2 | 15.6 | 17.3 | 182 ms | 4.98 s |
| davros branch | 10.1 | 19.0 | 22.5 | 155 ms | 3.70 s |
| llama.cpp | 9.9 | 20.3 | 21.3 | 81 ms | 7.47 s |

This stands in for the Apple M4 row of the ROADMAP (62.5 against 88.4 tok/s at c16), which this
round did not rerun. On aarch64 davros now serves as much as llama.cpp at 4 and 16 requests. Its
time per token at c4 is twice llama.cpp's because it starts prompts sooner: a waiting prompt's
chunk shares the step with the decoding rows, where llama.cpp holds it back (its TTFT at c4 is
2x davros's). `bench_pp --batch` decodes 4 and 16 sequences at 47.7 and 84.2 tok/s on the same
cores, so the batched NEON decode itself is not the limit.

## What changed

- **NEON prompt GEMMs** (Q8_0, Q4_K, Q6_K). The old tiles reduced each token's `sdot` sums across
  lanes. With four tokens' activations interleaved in 4-byte groups (llama.cpp's q8_0_4x4 and
  q4_K_8x4 layouts, applied to the activations so the GGUF rows stay in place), one
  `vdotq_laneq_s32` gives the four tokens' exact sums. Per core at 128 tokens: Q8_0 108 to 144,
  Q4_K 45 to 113, Q6_K 30 to 64 GOP/s. The Q4_K and Q6_K float steps stay scalar, per run of 16
  blocks, because a vector accumulation of the same expression rounds differently under FMA
  contraction. NEON forms of the two activation quantizers (the Q8K one was a quarter of the
  Q4_K GEMM once the tile was in). The tiles are compiled where `__ARM_FEATURE_DOTPROD` is
  defined: gcc and clang under `-march=native` on a dotprod CPU (`make release`, CMake Release).
  MSVC ARM64 does not define it, with or without `/arch:armv8.2`, so the Windows ARM64 build
  keeps the previous kernels, as does a CMake build without `-march`.
- **AMX Q4_K and Q6_K** from 16 tokens. Q4_K builds its B tiles from the x8 repack per unit, Q6_K
  from the GGUF rows (codes as q - 32), and both read the Q8K activations in place as the A tile.
  Per core: Q4_K 130 to 404, Q6_K 97 to 236 GOP/s.
- **Plain KV stores** on AVX-512 (the non-temporal stores took 1.0 ms of a 128-row pass's layer).
  The stores were made in 2026-03 for BitNet decode (keep KV writes from evicting weights from
  L3). Re-measured on the c7i on 2026-11-30, BitNet b1.58 2B (I2_S), 16 threads, 6 interleaved
  rounds, the branch against itself with master's `attention.c`: decode 83.3 (non-temporal)
  against 83.2 tok/s (plain) at depth 16 and 67.6 against 67.5 at depth 512, sd 0.5 to 1.1 tok/s
  and the per-round differences of both signs; prompt 95.8 against 97.0 tok/s. Within noise, so
  plain stores everywhere (`c7i-2026-11-30/bitnet-ab.txt`).
- **512-row prefill passes** where AMX runs, in `generate_ex`: the CLI and the server's
  single-sequence paths.
- **Prefetch** of the four rows of the Q8_0 decode GEMV, 384 bytes ahead.

## Where the time goes now

- c7i Q8_0 pp512: the AMX tile runs about 2.7 TOP/s on 16 threads; at 128-row passes a quarter of
  the cycles are pool workers waiting between dispatches. At 2048 tokens attention is 40% of
  prefill (13.7 ms of a 512-row pass's layer): the row path does one 64-wide dot and one saxpy per
  key. A probe that shares each V row between four query rows, with the row path's bits, saved
  20% at 512 rows and nothing at 128; a tiled form with the same bits is not built.
- wixa Q8_0 pp512 is 85% of llama.cpp: its `sdot` lane tile is the 8 x 4 one llama.cpp uses; the
  rest is the pool's per-dispatch cost and the attention (a quarter of a chunk's time).
- c7i Q8_0 decode at short context: the GEMV reads 115 GB/s on 16 threads; llama.cpp's AMX-packed
  weights read faster.

## Checks

- Each new kernel has a test that compares the batched result with per-token by `memcmp`, and a
  planted bug that fails it: `test_q8a_tokens` (lane index), `test_q4k_batch_tokens` (the high
  sub-block's scale; the AMX mins), `test_q4k_matmul` (the NEON quantizer's rounding),
  `test_q6k_matmul` (the Q6_K lane scale; the AMX float order).
- The AMX kernels run only on an AMX CPU; elsewhere `test_q8a_tokens`, `test_q4k_batch_tokens`
  and `test_q6k_matmul` test the AVX2, VNNI or NEON paths with the same shapes. For any change to
  `q8_0_amx.c`, `q4k_amx.c` or `q6k_amx.c`, run the three on an AMX host (a c7i) with
  `DAVROS_REQUIRE_AMX=1`, which fails them when the tiles are not in use.
- c7i, 2026-11-30, after the review fixes, `DAVROS_REQUIRE_AMX=1`, gcc 13 and clang 18, each with
  `-O3 -march=native` objects and with the ASan/UBSan debug build: `test_q8a_tokens` 11/11,
  `test_q4k_batch_tokens` 14/14, `test_q6k_matmul` 19/19 (all "AMX tiles: yes"),
  `test_q4k_x8_matmul` 89/89, `test_q4k_matmul` 33/33, `test_forward_batch` 93/93,
  `test_moe_experts` 134/134, and `test_prefill_chunked` 8/8 on SmolLM2-1.7B Q8_0 (its
  600-token prompt crosses a 512-row pass).
- c7i, gcc 13 and clang 18: release, test (146 binaries), debug, `make dist` (0 warnings),
  golden Paris, golden_regression 29/0, every e2e script 0 failures (e2e_gpu_split skipped: no
  Vulkan), `make check-dst` 50 seeds. clang's first `make test` lost 2 of 78 in
  test_update_check's timing at J=32; it passed 5 of 5 alone and in a full rerun.
- wixa (aarch64, gcc 14, ASan): every test binary run one at a time; 145 of 148 pass. The three
  agent-tool tests (test_cmd_exec, _gaps, _rlimits) fail the same way on master there: NixOS has
  no `/bin` or `/usr/bin` utilities, which is all the tool trusts.
- Perplexity on 4080 tokens of wikitext-2 test (16 chunks of 512), c7i: Q8_0 11.2193 master and
  branch (llama.cpp 11.2302), Q4_K_M 11.6028 both (llama.cpp 11.5651).

## Not done

- Q4_0 prompt GEMM on NEON: not started. The AVX2 one is on master from wip/w7-formats (2-row x
  4-token tiles, `06fa1622`), unchanged by this branch: its logits hash on Qwen2.5-0.5B Q4_0
  equals master's on AVX2 and on NEON (where it still runs the row dot).
- Tiled prompt attention with the row path's bits (item 3): probe only.
- xtc_par against thread_pool.c and xtc_thread_set_cpus (lead, 2026-11-29): not started. The
  libxtc v2026.11.29 bump is on master; this branch's kernels still dispatch on thread_pool.c.
- Apple M4: no Mac this round; wixa stands in for aarch64.
- Q8_0 weights repacked for the AMX decode path (the short-context decode gap): not started.
