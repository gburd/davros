# libxtc `--enable-sched-policy` on and off, 2026-11-18

`xtc_batch` and `xtc_sched`'s lane policies exist only in a libxtc configured with
`--enable-sched-policy`. The option also changes the run-queue path of every loop, whether a
policy is set or not, and libxtc has not measured that path on and off (its reply to report 18,
item 18.4). Before davros's batch core moves onto `xtc_batch`, this measures what the option
costs davros with no policy set: libxtc's own microbenchmarks, the CPU server and the GPU
server. Raw data and scripts: `benchmark_results/sched_policy_2026-11-18/` (`run.sh`,
`layout.sh`, `steps.sh`, `summarize.py`; the results directory is on floki and copied to
`data/` with the console logs and both matrix logs).

| | |
|---|---|
| Host | floki: i7-12800H (6 P-cores with HT on CPUs 0-11, 8 E-cores on 12-19), 62 GB, RTX 3070 Ti Laptop 8 GB (driver 595.71.05), Linux 6.18.60, gcc 14.4.0. Governor powersave, deep idle states on, turbo on. Shared with three other workers |
| davros | `wip/x22-batch` 6ff2b13 (master 7b0da7e plus the `XTC_SCHED_POLICY` make option), `make release VULKAN=1 CC=gcc`, built twice: `XTC_SCHED_POLICY=0` and `=1`. The binaries differ only in libxtc |
| libxtc | v2.2.0 as vendored (`third_party/libxtc`), `--with-tls=none --with-accel=auto --with-io-backend=epoll`, with and without `--enable-sched-policy`. No policy is installed by davros in either build |
| Model | SmolLM2-1.7B-Instruct Q8_0 |
| Client | `tools/bench_serve.py` (vLLM's request functions, streaming `/v1/completions`, `ignore_eos`), pinned to CPUs 12-19 |
| Order | off then on in odd rounds, on then off in even ones; every run waits for a 1-minute load below 4 and records the load, the busy share of the server's and the client's CPUs, and (from CPU round 4) `/proc/stat` before and after |
| Lock | every run under `/scratch/davros/aws/benchlock.sh floki` |

## Results

### libxtc's microbenchmarks

`bench_micro` (each cell the minimum of 9 runs) pinned to CPU 2, and `bench_hop` on CPUs
0-11; 6 rounds, load 1.9-3.9. Round 5's "on" run had 29% of CPUs 0-11 busy with other work and
is 15-70% slower in every cell; the paired column leaves it out.

| cell | off median | on median | on/off, paired median of 5 rounds | range |
|---|---|---|---|---|
| fiber_switch (`xtc_yield`) | 61.5 ns | 63.9 ns | +3.0% | +0.1 .. +7.6% |
| timer_set_fire | 235.7 ns | 244.8 ns | +2.5% | +0.7 .. +7.1% |
| chan_mpmc | 21.6 ns | 22.7 ns | +3.7% | 0.0 .. +8.0% |
| amutex_lock | 21.7 ns | 22.9 ns | +2.4% | -2.1 .. +3.1% |
| proc_send_recv | 604 ns | 598 ns | -2.6% | -3.7 .. +3.4% |
| malloc_free (control: no libxtc code) | 4.62 ns | 4.67 ns | -3.8% | -14.5 .. +3.4% |
| bench_hop 2 loops x 64, same loop | 4.51 M/s | 4.52 M/s | see raw data | overlapping |
| bench_hop 2 loops x 64, cross loop | 2.45 M/s | 2.46 M/s | | overlapping |
| bench_hop 16 loops x 64, cross loop | 6.98 M/s | 7.71 M/s | | overlapping |

The other ten cells (locks, deque, slab, chash, cskip) move between -3% and +1.5% at the
paired median. The fiber switch and the timer, the two cells that go through the loop's
dispatch, are slower in all five clean rounds, by about 2 ns per loop step. That is under
libxtc's own release gate (`scripts/perf-gate.sh`: 10% on the micro cells), and the off and on
ranges overlap.

Where the 2 ns comes from: the option puts `struct xtc_sched_state` (512 bytes) at the head of
`struct xtc_loop`, so every hot loop field moves 8 cache lines. A third build with that struct
moved to the tail of `struct xtc_loop` (`layout.sh`, 4 rounds) is no faster: fiber_switch off
57.3, on 59.2, moved 60.9 ns. So the cost is the code on the step path the option adds,
`__xtc_sched_freeze`'s acquire load each step and the `policy.select == NULL` test before each
pop, not the layout. This was not narrowed further.

What a loop step is worth at the server: a GPU c16 run on the "on" build (`steps.sh`: 32
requests, 64 output tokens) took 3090 libxtc loop steps (`tasks_run` over every loop,
`/debug/loops`) for 2048 output tokens, 1.5 steps per token. At 2 ns a step that is 3 ns per
token, against a TPOT of about 38 ms.

### GPU server (the RTX, `--device vulkan:1`), c16

4 threads, `--parallel 16`, 2048 positions per slot; 64 requests of 512 prompt tokens and 128
output tokens at concurrency 16. The GPU was idle and under 70 C before each run.

| round | off tok/s | on tok/s | on/off | TPOT p50 off / on | TTFT p50 off / on | TTFT p99 off / on |
|---|---|---|---|---|---|---|
| 1 | 386.4 | 383.4 | -0.8% | 37.7 / 38.1 ms | 396 / 402 ms | 3459 / 3475 ms |
| 2 | 301.8 | 296.1 | -1.9% | 41.2 / 46.4 ms | 513 / 479 ms | 4129 / 5158 ms |
| 3 | 377.2 | 379.0 | +0.5% | 38.5 / 38.5 ms | 406 / 405 ms | 3526 / 3488 ms |
| 4 | 381.0 | 391.2 | +2.7% | 37.8 / 37.4 ms | 402 / 391 ms | 3472 / 3376 ms |
| 5 | 377.9 | 375.2 | -0.7% | 38.5 / 38.9 ms | 407 / 406 ms | 3505 / 3525 ms |
| 6 | 375.4 | 375.4 | 0.0% | 38.7 / 38.9 ms | 407 / 407 ms | 3546 / 3518 ms |
| mean | 366.6 (sd 32.0) | 366.7 (sd 35.1) | -0.0% (paired mean) | | | |

Round 2 is slow on both sides (the GPU at 68-69 C held a lower clock). The engine's own
scheduling latency, the time a device sat idle while work waited
(`davros_device_idle_with_work_seconds_total` over the wall time), is 0.01-0.02% in every run
on both builds, and the mean gap between GPU steps 2.4-3.5 ms on both.

(2026-11-19 note: that counter starts when the engine hears a step finished, after the fence
wake-up and the collect, so it is the engine's scheduling latency, not the GPU's idle time;
`davros_gpu_step_gap_seconds` is the GPU's. The tok/s, TPOT and TTFT comparisons stand.)

### CPU server, c1 and c16

6 threads on CPUs 0-11, `--parallel 16`; 256 prompt tokens and 64 output tokens, 8 requests at
c1 and 16 at c16 (sized so a round fits the lock's 20 minutes).

| | off tok/s mean (sd) | on tok/s mean (sd) | paired on/off per round | TPOT p50 off / on |
|---|---|---|---|---|
| c1 | 12.2 (0.9) | 11.4 (1.6) | -19.8, +6.4, +0.1, +17.8, -16.8, -24.7% | 38.5 / 40.0 ms |
| c16 | 13.4 (1.6) | 14.4 (2.0) | -7.9, -6.7, +7.6, +45.6, +14.5, -3.0% | 732 / 628 ms |

These do not resolve a difference of a few percent. The load stayed under 4 before each run
but rose to 5-9 during most of them (other workers' builds), and the `/proc/stat` snapshots of
rounds 4-6 show 1.4 to 2.5 cores of other processes on the server's CPUs 0-11 in every run.
The swings are in both directions and as large as 46% for a change that adds 2 ns to a loop
step; the CPU server's step is a forward pass of tens of milliseconds, which no libxtc loop
step is part of.

### The option on, the rest of the definition of done

- arnold, clang, `XTC_SCHED_POLICY=1` for every build: `make release`, `make test` (119 test
  binaries), `make debug` pass; gcc release, golden Paris, `golden_regression` 26/26,
  `e2e_parallel` 10/10, `e2e_api_concurrency` 6/6, `e2e_completions` 8/8,
  `e2e_engine_restart` 9/9, `e2e_server_io` 23/23, `e2e_json_mode` 17/17,
  `e2e_remote_layers` 18/18, `e2e_sampling_api` 41/41, `e2e_crash_dump` 4/4.
- `make check-dst CC=clang CXX=clang++ XTC_SCHED_POLICY=1 DST_SEEDS=100` on arnold: 100 seeds
  pass, 100 distinct schedules (the simulated libxtc built with the option).
- floki, gcc, `XTC_SCHED_POLICY=1` for every build: `make release`, `make test` (119 test
  binaries), `make debug` pass; golden Paris, `golden_regression` 26/26, `e2e_parallel` 10/10,
  `e2e_api_concurrency` 6/6, `e2e_completions` 8/8, `e2e_engine_restart` 9/9,
  `e2e_server_io` 23/23, `e2e_json_mode` 17/17, `e2e_remote_layers` 18/18,
  `e2e_sampling_api` 41/41, `e2e_crash_dump` 4/4; `make check-dst DST_SEEDS=100` (gcc, the
  simulated libxtc built with the option) 100 seeds pass.
- floki gcc `make release VULKAN=1` with and without the option: 0 warnings each.
- Neither matrix ran `e2e_gpu_split` (it skips without a `VULKAN=1` build); the GPU runs above
  used the `VULKAN=1` binaries with the option on and off.

## Verdict

No cost above noise for davros. With no policy installed the option adds about 2 ns to each
libxtc loop step (3% of a fiber switch), consistent across rounds and within libxtc's own
release threshold; at the server level the GPU c16 run, where the engine's scheduling latency
shows most, is unchanged (366.6 against 366.7 tok/s, same TTFT, TPOT and device idle time),
and the CPU runs are too noisy on a shared host to show anything either way. The option breaks
nothing in the gcc or clang matrix or the simulation.

What follows for davros: the batch core does not move onto `xtc_batch` yet. With the option
measured, the remaining misfits are in the API (recharge and preempt only from the owner loop,
additive charges against shared KV blocks, one operation per step), and they are written up
for libxtc as report 20 (`/tmp/libxtc-reports/20-batch-fit-for-a-paged-kv-scheduler.md`).

## Caveats

- One host, shared with three other workers; the governor, turbo and idle states were not
  pinned (no root), so the micro cells move 5-10% between rounds. The CPU leg in particular
  should be repeated on a quiet host before anyone quotes a CPU number from it.
- The CPU runs are short (8 and 16 requests, 64 output tokens) to fit the lock window.
- No policy was installed: this is the cost of the option itself. A loop that runs an
  `xtc_batch` group or a lane policy pays the policy's own selection on top.
