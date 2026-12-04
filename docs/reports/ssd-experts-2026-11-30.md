# MoE experts streamed from SSD (`--expert-stream`), 2026-11-30

ROADMAP 5.8 (ds4 §4.1). Branch `wip/w7-ssd`. Host: floki (i7-12800H, 6 P-cores used,
12 threads pinned to CPUs 0-11; 62 GB RAM; WD SN850X NVMe under btrfs on dm-crypt;
Linux 6.18). Every number here is decode tok/s after a short prompt, greedy, under
`/scratch/davros/aws/benchlock.sh floki`, with the model file dropped from the page cache
(`posix_fadvise DONTNEED`) before each run and a 20 s quiet wait. Raw rows, the scripts
and the matrix log: [ssd-experts-2026-11-30/](ssd-experts-2026-11-30/); per-run logs on
werk in `/scratch/davros/w7-ssd/results/runs/`.

**The streamed figures in the tables up to the io_uring section are of buffered reads.** The
cache opens the file with `XTC_FS_DIRECT`, but libxtc v2026.11.29 never set O_DIRECT on Linux
with glibc (libxtc report 30: its `os_file.c` tested `O_DIRECT`, which glibc defines only under
`_GNU_SOURCE`), so every expert read went through the page cache and left its bytes there too.
The cache checks the fd's flags and says "buffered reads" when O_DIRECT is not set. libxtc
v2026.12.03 fixed report 30, so the reads are direct now; the section "Direct reads" below has
the figures with them.

## What it does

- The routed experts stay in the GGUF. The ones each layer picks are read into a bounded
  cache of slots in RAM (`memory/expert_cache.c`, one expert's gate, up and down per slot),
  and the fused expert kernels run on the slots. Eviction is CLOCK with a saturating use
  count; slots in use are pinned.
- Reads run on libxtc. A private loop on one thread runs one fiber per matrix being read,
  each parked in `xtc_aio_pread`, so a layer's misses are in flight together. Each slot has
  an `xtc_gate`: the forward pass drains it (a fiber parks, a thread blocks) for at most
  2 s, then serves an expert whose read has not finished from the mapping. The file is
  opened with `XTC_FS_DIRECT`, and the reads bypass the page cache only when the fd's flags
  say O_DIRECT; today they do not (above), so each read goes through the page cache. The
  epoll build offloads the reads to the blocking pool; `make XTC_IO_BACKEND=uring` submits
  them natively.
- The tensors every token reads from the mapping (attention, router, norms, head: 0.9 GiB
  on Qwen3-30B-A3B, about 3.0 GB on Qwen3-235B-A22B) are moved into anonymous memory at the same
  address (`mapped_file_make_resident`, mremap). Left as file pages, the kernel drops them
  under the cache's memory and faults them back 4 KiB at a time. Before this fix,
  Qwen3-30B-A3B in a 5 GiB cgroup read 53 GB from disk for 23 GB of expert reads. The
  token embedding and output tables the loader has already decoded into its own buffers
  are not copied (the measured runs below copied them: 0.2 GB more on the 235B, whose
  plan line said 3.24 GiB).
- With every slot pinned, a failed read or a read past the 2 s bound, an expert is served
  from the mapping: the same bytes. Greedy text equals the mapped run's in the runs below
  (md5 of the generated text, both models, every cache size, read-ahead on and off, the
  master binary). That is a sample, not a property: the review found that cold, in an
  11 GiB cap, Qwen3-30B-A3B's greedy text differs by one near-tie token between runs on
  the mapped path too (2 of 3 mapped runs, 1 of 3 streamed).
- `--expert-cache-mb N` sets the cache (0: free memory after the load less 20%, less the
  kept tensors and the KV cache). A size that does not fit beside the kept tensors in the
  memory the process may take is refused at start with the figures. `--expert-prefetch on`
  runs the next layer's router on this layer's input and reads its picks ahead, without
  evicting anything used since the last sweep.
- Flag names: ds4 calls this `--ssd-streaming` with `--ssd-streaming-cache-experts`.
  llama.cpp has no counterpart: it relies on mmap (or `--no-mmap`, which needs the model in
  RAM).

## Qwen3-30B-A3B Q4_K_M (17.3 GiB file, 16.3 GiB routed experts)

The run's cgroup is capped at cache + 3 GiB (`systemd-run --user --scope -p MemoryMax=
-p MemorySwapMax=0`), which covers RSS and the page cache the run charges. The mapped
davros and llama.cpp runs get the same cap, so each row compares the engines with the
same memory. Two rounds (r4, r5). Other processes' CPU before each run was 57-174% of one
CPU (floki's desktop, tailscale and unison; idle) in r5. In r4, the load rose to 10-17
from these runs' own I/O wait and dm-crypt decrypt threads; no other job ran.

| Memory | davros mmap | davros `--expert-stream` | hits | disk read, r5 (stream / mmap) | llama.cpp mmap | llama.cpp mmap `--repack 0` |
|---|---:|---:|---:|---:|---:|---:|
| 5 GiB (cache 2 GiB) | 3.06 / 2.77 | **5.66 / 5.49** | 44% | 23.8 / 51.4 GiB | OOM-killed | 0.36 / 0.32 |
| 7 GiB (cache 4 GiB) | 4.81 / 5.46 | **5.20 / 7.54** | 59% | 18.0 / 37.3 GiB | OOM-killed | 0.22 / 0.21 |
| 11 GiB (cache 8 GiB) | 4.79 / 7.01 | **11.19 / 13.79** | 74% | 12.4 / 31.9 GiB | OOM-killed | 2.31 / 2.88 |
| 15 GiB (cache 12 GiB) | 12.35 / **17.32** | 11.88 / 15.82 | 77% | 11.2 / 22.6 GiB | 0.98 / 1.11 | 5.83 / 6.03 |

Each cell is r4 / r5. Other references, same rounds:

- Warm, no cap, the model cached: master 23.38 / 21.71, this branch without the flag
  23.60 / 21.64 (the default path's A/B: no regression), llama.cpp mmap 21.47 / 20.25,
  llama.cpp `--no-mmap` 16.22 / 15.37 (it must read the whole file first; no cap).
- `--expert-prefetch on`, 4 GiB cache: 5.65 / 7.87 tok/s against 5.20 / 7.54 without (4-9%),
  hits 69% / 67% against 59%; it reads more (20.0 GiB against 18.0).
- llama.cpp's default load repacks the weights into anonymous memory for its CPU kernels,
  so below the model's size its cgroup kills it. With `--repack 0` it runs from the
  mapping, at 4-12% of davros's mapped speed in 5 and 7 GiB.

Where streaming helps: with caches of 2-8 GiB (12-50% of the experts) it decodes 1.1-2.3x
faster than the mapped run in the same memory, and reads 2-3x fewer bytes. It reads each
picked expert in 3 large reads (buffered, through the page cache) instead of faulting it in
4 KiB at a time under memory pressure, and the attention weights, kept in anonymous memory,
no longer fall out of the page cache. At 12 GiB (74% of the experts) the
mapped run is 4-9% faster. My guess: in a 15 GiB cap the page cache keeps more of the
experts than the 12 GiB cache does (about 78% of the file fits beside the rest of the
process), and a page-cache hit costs the mapped run nothing, while the cache's misses wait
for the disk.

Per read, from the cache's counters (r5): a 2.9 MiB expert took 10-21 ms from hand-off to
done, and while the forward pass waited for reads they came in at 3,900-4,140 MiB/s
(24-48 reads in flight, SN850X under dm-crypt).

## Qwen3-235B-A22B Q2_K (85.7 GB file, 76.6 GiB routed experts; floki has 62 GB)

Merged from unsloth's 2-shard Q2_K (davros reads one GGUF; `gguf_merge.py` in the tools
dir, checked tensor by tensor against the shards). No cgroup cap: the model does not fit
either way. 16 decode tokens. About 16 GB of another project's postgres was resident on
floki throughout, which is why the auto budget found 13.5 GiB. Round 2 (r2) is the clean
one: other processes' CPU was 96-137% before each run, except 307% before the 24 GiB run.

| Mode | r2 tok/s | r1 tok/s (noisy: others 93-437%) | hits | disk read (r2) |
|---|---:|---:|---:|---:|
| `--expert-stream`, cache 8 GiB | 1.42 | 1.37 | 35% | 70.3 GiB |
| `--expert-stream`, cache 16 GiB | 1.51 | 1.30 | 45% | 65.8 GiB |
| `--expert-stream`, cache 24 GiB | 1.78 | 1.05 | 52% | 56.5 GiB |
| `--expert-stream`, cache 16 GiB, `--expert-prefetch on` | **1.81** | **1.88** | 59% | 67.0 GiB |
| davros mmap | 0.67 | 1.55 | | 162.5 GiB |
| llama.cpp mmap | 0.52 | 0.35 | | |
| llama.cpp mmap `--repack 0` | 0.39 | 0.47 | | |

The mapped runs differ 2x between the two rounds (0.67 and 1.55 tok/s; 166 and 124 GiB
read), for a reason I have not found. The streamed runs differ much less. On this model
read-ahead pays: 59% hits against 45% at the same 16 GiB. A token whose experts all miss
reads 4.8 GiB (94 layers x 8 experts x 6.5 MiB). While the forward pass waits, the reads
come in at 4,770-6,690 MiB/s, so decode is disk-bound near 2 tok/s on this drive.

ds4 on the same host: not possible. ds4 refuses `--ssd-streaming` on the CPU (ds4.c:433-443
and 74034: Metal, CUDA and ROCm only), and it runs only DeepSeek V4, GLM 5.x and Qwen3.8,
none of which davros runs yet. Its CUDA streaming path on floki's 8 GB RTX 3070 Ti with
one of its own models remains the only possible ds4 point. Not started: that comparison.

## io_uring

`make XTC_IO_BACKEND=uring` (liburing 2.14) against the default epoll build, Qwen3-30B-A3B,
interleaved, `abio.sh`. Only round 3 is clean (others' CPU 153-237%); rounds 1 and 2 ran
next to another job (400-1800%).

| Cache | epoll (blocking pool) | io_uring | per-read time epoll / uring |
|---|---:|---:|---:|
| 2 GiB | 3.56 | 2.63 | 18 / 52 ms |
| 8 GiB | 12.12 | 9.07 | |

io_uring is slower here and reads 12-20% more bytes (26.6 against 23.8 GiB at 2 GiB). These
were buffered reads (libxtc report 30), so my first explanation, that btrfs over dm-crypt
punts every direct read to an io-wq worker, does not apply as stated. A buffered read that
misses the page cache is punted too, which is the likelier cause, unverified. libxtc caps
io-wq workers at 4 per ring; raising the cap to 32 for the expert loop's ring
(`xtc_runtime_set_iowq_workers` around its `xtc_loop_create`) did not close the gap. The
extra bytes are not explained yet: the inblock count includes the punted reads' readahead.
The default build stays on epoll. Both builds need measuring again once direct reads work.

## Direct reads (libxtc v2026.12.03, measured 2026-12-04)

master `63aa365a` (libxtc v2026.12.03: the expert fd carries O_DIRECT and `xtc_fs_dio_align`
reports the kernel's alignment) against a twin whose only change is `MoeStreamOpts.direct = 0`
in `src/cli/main.c`, so it opens the file buffered. Both arms read each expert's three matrices
in one `xtc_aio_preadn`. floki under the bench lock, Qwen3-30B-A3B Q4_K_M, `--expert-stream`,
a cgroup of cache + 3 GiB, cold file, 64 tokens, 12 threads on CPUs 0-11, 15 s quiet wait, 3
rounds with the arm order alternating, others' CPU 62-143% before each run, the backup not
running. Raw rows: [ssd-experts-2026-11-30/ab555.tsv](ssd-experts-2026-11-30/ab555.tsv) and
`ab555.tsv.detail`, script `ab555.sh`.

| Cache (cap) | buffered, tok/s | direct, tok/s | per read, buffered / direct | rate while waiting, buffered / direct |
|---|---:|---:|---:|---:|
| 2 GiB (5 GiB) | 5.33, 5.40, 5.39 | 7.10, 7.15, 7.16 (+33%) | 7.4-7.5 / 5.6-5.7 ms | 3.45-3.50 / 4.77-4.79 GiB/s |
| 4 GiB (7 GiB) | 7.80, 7.73, 7.76 | 10.17, 10.12, 10.10 (+30%) | 9.6-9.8 / 8.1 ms | 3.25-3.27 / 4.44-4.46 GiB/s |
| 8 GiB (11 GiB) | 15.55, 15.72, 15.49 | 17.72, 17.60, 17.72 (+14%) | 17.8-18.0 / 17.0-17.3 ms | 3.50-3.52 / 4.17-4.28 GiB/s |
| 12 GiB (15 GiB) | 16.99, 15.97, 16.86 | 16.99, 17.06, 17.22 (+1%) | 18.0-18.2 / 18.0-18.1 ms | 3.38-3.45 / 3.52-3.56 GiB/s |

The percentages compare medians. Both arms read the same experts (hits 48, 67, 84 and 86% at
the four sizes, within 0.3 points) and about the same bytes from disk (direct 0-3% fewer).
The gain is largest where the cache is small and the run waits on reads; at 12 GiB the cache
holds most of what a token picks, and the two arms are within their spread. A direct read
skips the page-cache copy and the cgroup's reclaim of the pages it fills, and leaves no second
copy of the expert behind: with direct reads on arnold, 43 of TinyMixtral's 348 MiB of experts
were left in the page cache after a run, against all 348 buffered. Before v2026.12.03 a scratch
libxtc with the report 30 fix gave 7.11-7.14 and 17.24-17.55 tok/s at 2 and 8 GiB (raw rows on
floki in `/scratch/davros/w7-ssd-review/ab-dio.tsv`), the same as the release. The mapped and
llama.cpp columns of the first table do not depend on how the cache reads and were not
measured again; io_uring with direct reads was not measured.

## Hotlists (`--expert-hotlist`, measured 2026-12-04)

A run with `--expert-hotlist FILE` and no FILE writes how often each expert was picked; a run
with the file reads those experts into the cache at start, most picked first, until it is full.
floki under the bench lock, Qwen3-30B-A3B Q4_K_M, direct reads, cgroups of cache + 3 GiB, cold
file, 12 threads on CPUs 0-11, 3 rounds with the arm order alternating. Each size's hotlist was
recorded on another prompt ("Explain how a refrigerator keeps food cold, step by step.", 64
tokens, 3693 experts picked) than the measured one (the lighthouse story). Raw rows and scripts:
[ab557.tsv](ssd-experts-2026-11-30/ab557.tsv) (CLI runs) and
[ttft557.tsv](ssd-experts-2026-11-30/ttft557.tsv) (the first request after a server start).

| Cache (cap) | preloaded | start, cold / hot | first prompt (25 tokens), cold / hot | decode tok/s, cold / hot | hits, cold / hot |
|---|---:|---:|---:|---:|---:|
| 2 GiB (5 GiB) | 696 in 0.4 s | 1.4-1.6 / 1.9 s | 1.72-1.74 / 1.60-1.62 s | 7.16-7.17 / 7.14-7.20 | 48.0 / 48.3% |
| 4 GiB (7 GiB) | 1392 in 0.8 s | 1.4 / 2.2-2.3 s | 1.81-1.82 / 1.49-1.51 s | 10.04-10.19 / 10.13-10.21 | 67.4 / 68.4% |
| 8 GiB (11 GiB) | 2785 in 1.6 s | 1.4-1.5 / 3.1 s | 2.02 / 1.06-1.09 s | 17.62-17.88 / 17.04-17.46 | 84.1 / 88.8% |

The hotlist moves the reads a cold cache makes during the first prompt to the start, where they
run 64 at a time (2785 experts, 7.9 GiB, in 1.6 s: about 5 GiB/s). A server answers its first
request 7-48% sooner; a CLI run that starts, answers one prompt and exits saves about what the
preload costs (ab557: 12.4 against 12.5 s wall at 2 GiB, 7.5 against 8.4 s at 8 GiB). Decode
speed is the same within the spread at 2 and 4 GiB and 1-3% lower at 8 GiB. The hot 8 GiB runs
miss less (3041 reads against 4295 after the preload) but read 4.4 GiB more from disk in all
(18.2 against 13.8 GiB, the preload included). Hits over a whole run rise by 0.3-4.7 points.

Why decode is slower at 8 GiB, measured afterwards (ab557b, ab557c, ab557d, same setup, 8 GiB):

| Arm | decode-run tok/s (3 rounds) | reads in the 1-token run | reads in the 64-token run | decode's reads |
|---|---:|---:|---:|---:|
| master 420f27d9, no flag | 17.67, 17.00, 17.69 | | 4295 | |
| this branch, no flag | 17.77, 17.71, 17.65 | 2889 | 4295 | 1406 |
| hotlist, 2785 preloaded | 17.31, 17.45, 16.84 | 1517 | 3041 | 1524 |
| hotlist cut to 696 | 16.95, 16.78, 16.89 | 2474 | 4082 | 1608 |

The 1-token runs give the prompt's reads; the decode's are the difference. Without the flag the
branch reads exactly what master reads and decodes as fast. With a hotlist, the prompt reads
fewer experts, and the decode reads 8-14% more: the cache holds preloaded experts the prompt
never used, CLOCK takes free slots first and those preloaded ones only after their sweep, so
experts this prompt does use get evicted sooner. Starting the preloaded experts at a CLOCK count
of 0 instead of 1 (ab557d) did not change it (3066 reads against 3041), and a smaller preload
(the 696 arm) was worse, so the change is left as is and stated in the CHANGELOG. Raw
rows: [ab557b.tsv](ssd-experts-2026-11-30/ab557b.tsv),
[ab557c.tsv](ssd-experts-2026-11-30/ab557c.tsv),
[ab557d.tsv](ssd-experts-2026-11-30/ab557d.tsv); the ab557d rounds ran with others' CPU at
74-159% and their spread is wider (16.2-17.9).

## Tests

- `tests/test_expert_cache.c` (77 checks). The cache alone over a file of known bytes:
  the cache reads direct exactly when an O_DIRECT open of the file gives an fd with
  O_DIRECT (not with today's libxtc on Linux, so no test runs a direct read yet); misses
  land at unaligned offsets; a second acquire hits; every slot pinned serves the next expert
  from the mapping; a read failed by the `davros.expert_cache.fail_read` injection point
  serves from the mapping and is retried later; a read held at the `read_done` injection
  point is served from the mapping after the 2 s bound and fills the slot once let go; a
  read-ahead fills an unpinned slot. Then a three-layer qwen3moe model with Q8_0 experts,
  written to a GGUF and loaded as the CLI loads it: what is kept resident (the attention,
  not the experts or the decoded embedding); an explicit budget past the free memory is
  refused; a 5-row batched prefill and 4 decode steps give the same logits, bit for bit,
  through a three-slot cache (read-ahead on and off, every read failed) as from the
  mapping. Planted bugs caught: slot matrices placed without the alignment offset
  (7 failures), pinned slots evicted (7), trusting the direct open (1), an unbounded drain
  (the test hangs), no gate leave (1), the decoded embedding kept (1), the budget check out
  (1).
- `tests/test_mmap.c`: `mapped_file_make_resident` keeps the bytes at the same address and
  no longer follows a rewrite of the file. The case fails when the move is skipped.
- `tests/e2e_expert_stream.sh` (15 checks): the CLI's greedy text through a four-expert
  cache, with and without read-ahead, equals the mapped run. A server with `--parallel 4`
  gives each of four concurrent chat requests the mapped server's text. `GET /v1/config`
  reports `runtime.expert_stream` (on, slots, direct). A 3-slot server with `--parallel 4`
  says a step can pin more experts than the cache holds. A `--serve-model` model beside the
  streamed one is read in at open. A dense model, `--device`, `--fit` and
  `DAVROS_MOE_FUSED=0` are refused.
- Matrix on an EC2 c7i.4xlarge (hound, `i-056d324fb29696466`, torn down with its key and
  SG): gcc and clang release, test (147 binaries) and debug PASS with no compiler warnings;
  golden Paris; golden_regression 29/29; e2e_utf8, parallel, api_concurrency, completions,
  engine_restart, server_io, json_mode, remote_layers, sampling_api and crash_dump all pass;
  e2e_gpu_split skipped (no Vulkan there); `make check-dst CC=gcc` 50 seeds pass. The
  matrix's own check-dst step links clang's DST objects against the gcc build's C++ object
  and fails on `__ubsan_vptr_type_cache`. The same failure reproduces on the base commit
  `263d6d55`, so it is in the script, not the branch.

## Limits

- CPU only, one GGUF file. `--device`, `--fit`, `--imatrix-collect`, `--remote-layers`,
  `--rpc-worker`, Hugging Face directories, Nemotron-H, expert types the fused kernels
  do not run and `DAVROS_MOE_FUSED=0` are refused at start.
- Buffered reads until libxtc report 30 is fixed: each expert read also leaves its bytes
  in the page cache, charged to the same cgroup as the cache.
- A model file truncated or rewritten while davros runs kills the process with SIGBUS,
  as it does without `--expert-stream`. The kept tensors and every expert served from the
  mapping (all slots pinned, a failed or slow read) are read through the mapping, and so
  are some routed-expert pages in normal operation (the review's SIGBUS was a fused kernel
  reading a routed expert at its mapped address). A failed read is served from the
  mapping too, so it does not turn a truncation into an error. `mapped_file_open`'s
  `flock(LOCK_SH)` is advisory and stops only writers that take the lock.
- The minimum cache is top-k + 1 experts, enough for one row of one forward pass. A
  batched step pins every expert any of its rows picked, and `--engines N` runs N steps at
  once; picks that find every slot pinned are read from the mapping (in the review's
  `--engines 2` run with 5 slots, 1257 of 4312). davros says so at start when the cache is
  below engines x the experts one step can pick.
- A VRAM expert cache (ds4's CUDA path) is not started. Neither are hotlists (preloading the
  cache from a routing profile) or sorting a prefill's reads in file order.
- Prefill is not measured separately here: the CLI reports decode tok/s only.
- `--expert-prefetch` predicts from this layer's normalized input. Measured gains are 4-9%
  (30B, 4 GiB) and 20% (235B, 16 GiB, the clean round); it stays opt-in.

## Text for the lead

ROADMAP 5.8 (replace the paragraph):

> 8. **SSD expert streaming** (ds4 §4.1; **done 2026-11-30 on the CPU**,
> [report](reports/ssd-experts-2026-11-30.md)). `--expert-stream`: the routed experts stay in
> the GGUF and each layer's picks are read into a bounded RAM cache (CLOCK, pinned while in
> use) by fibers on a private libxtc loop, each in `xtc_aio_pread`; the tensors every
> token reads are kept resident (mremap). `--expert-cache-mb`, `--expert-prefetch on`
> (next layer's router on this layer's input). Greedy text unchanged. The reads are
> buffered until libxtc report 30 (O_DIRECT never set on Linux/glibc) is fixed; with them,
> Qwen3-30B-A3B Q4_K_M in 5/7/11 GiB on floki: 5.5/7.5/13.8 tok/s against 2.8/5.5/7.0
> mapped and 0.3/0.2/2.9 for llama.cpp `--repack 0` (its default repack is OOM-killed
> below the model's size), and a scratch libxtc with direct reads was 13-29% faster again.
> Qwen3-235B-A22B Q2_K (85.7 GB on 62 GB RAM): 1.8 tok/s with a 16 GiB cache and
> read-ahead, against 0.7-1.6 mapped and 0.4-0.5 for llama.cpp. Open: direct reads (libxtc
> report 30) and the figures again with them, a VRAM cache beside a GPU, hotlists, sorted
> prefill reads, io_uring slower than the blocking pool on btrfs/dm-crypt (libxtc gap), the
> ds4 comparison (ds4 streams only on Metal/CUDA/ROCm and only its own models).

ROADMAP feature matrix row "MoE experts streamed from SSD": davros column N → Y (CPU).

README (features list): "Mixture-of-experts models larger than RAM run with
`--expert-stream`: the routed experts are read from the GGUF into a bounded cache
(`--expert-cache-mb`) as each token picks them."

ROADMAP 5.8, 2026-12-04 (row 5-55, direct reads measured): in the paragraph above, replace
"The reads are buffered until libxtc report 30 (O_DIRECT never set on Linux/glibc) is fixed.
With buffered reads," by "With buffered reads (libxtc before v2026.12.03),", replace "a
scratch libxtc with direct reads was 13-29% faster again" by "with libxtc v2026.12.03 the
reads are direct, and 2/4/8/12 GiB caches decode at 7.1/10.1/17.7/17.1 tok/s against
5.4/7.8/15.5/16.9 buffered (+33/+30/+14/+1%)", and drop "direct reads (libxtc report 30) and
the figures again with them;" from Open.

## libxtc gaps

0. **`XTC_FS_DIRECT` sets nothing on Linux with glibc, and `xtc_fs_dio_align` never asks
   the kernel** (libxtc report 30, filed separately). davros checks the fd's flags and reads
   buffered until it is fixed; it does not set O_DIRECT itself.
1. **io_uring file reads are slower than the blocking pool** (davros
   `src/memory/expert_cache.c`, `read_fiber`). Measured with buffered reads (gap 0). With
   24-48 reads in flight, a 2.9 MiB read took 52 ms against 18 ms on the blocking pool, and
   decode ran 26% slower (2.63 against 3.56 tok/s), with 12-20% more bytes read. My guess:
   a buffered read that misses the page cache is punted to io-wq. Raising the ring's
   bounded io-wq cap from 4 to 32 did not change it. Asks: a
   per-loop way to set the io-wq caps (today `xtc_runtime_set_iowq_workers` is
   process-global and read at ring creation, so davros sets it around `xtc_loop_create` and
   restores it); and libxtc's own measurement of native file reads on a file system that
   punts, to say when `XTC_IO_BACKEND=uring` should prefer the pool for file I/O.
2. **No vectored or batched submit for a group of reads.** A layer's misses are top-k x 3
   reads. davros spawns one fiber per read so they overlap, because `xtc_aio_pread` parks
   its caller. A `xtc_aio_submit_many(ops, n)` (or an `xtc_aio` op with a completion
   callback or a future) would read a layer's experts without a fiber each.
3. `xtc_bdev` is not used. It works on whole devices or files with sector-aligned spans,
   while the experts lie at arbitrary offsets inside one GGUF on a file system. Opening the
   file with `XTC_FS_DIRECT` and widening each read to `xtc_fs_dio_align` covers it, once
   gap 0 is fixed.

## Backend ABI

No ops added; the number stays master's (11 after w7-vk). `TransformerWeights` gains one
pointer, `expert_stream`, which DvBuild's size check covers: a module built before this
branch is refused with "rebuild the module", as for any struct change. The CHANGELOG
entry says so.
