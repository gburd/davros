# `--isolate-engine` beyond placement single (row 2-19): design

Status: design only, 2026-12-04. The owner's decision of 2026-12-01 was "`--isolate-engine`
implies `--placement single`; revisit when libxtc can pass fds". libxtc v2026.12.03 passes fds
(`xtc_xproc_send_fd`, `xtc_xproc_parent_send_fd`), and davros already uses that for the step
buffers (an unnamed memfd per part). Nothing here is built until the owner rules.

## What isolation runs today

The device module runs in a child process. The parent keeps a proxy `DvBackendOps`
(`src/backend/isolate.c`, `px_*`). Each part has a shared-memory object for one step's inputs
and outputs: tokens, hidden states, positions, slots, the want mask, and the output rows or
logits. A step is one request and one reply over the xproc channel:

1. `px_begin` copies the step's inputs into the part's shared memory and sends `ISO_BEGIN`.
2. The child's device thread runs `ops->begin`, waits for the GPU itself
   (`dv_fence_wait_ms` on the module's fence fd, or the module's own wait), runs `ops->end`,
   and copies the output into shared memory.
3. The reply comes back, and `px_begin` returns with `*fence_fd = -1` ("already finished").
   `px_end` only points at the output.

So the parent's device thread is blocked for the whole GPU step. In process, `begin` returns at
once with a pollable fence, and the engine hands the fence to its waiter proc
(`fence_waiter_main`, engine.c). Meanwhile the engine builds the next step (sampling, the
grammar, admitting requests) and, under `--placement data` or `layers`, runs other parts.
That lost overlap is the 5 to 9% serving cost the CHANGELOG quotes for the flag (RTX 3070 Ti,
SmolLM2-1.7B Q8_0, `--parallel 8`).

## A. CPU/GPU overlap inside placement single (needs no change to the rule)

The child returns from `ISO_BEGIN` as soon as `ops->begin` has submitted the step, and sends a
second message when the step is done. The parent turns that second message into something the
engine already waits on:

- **The fence.** The child creates an eventfd (Linux) or a pipe (elsewhere) per part, passes
  its read end to the parent once, at part creation (`xtc_xproc_parent_send_fd`, the parent's
  `IsoHdr` reply), and writes to it when the step's GPU work and the output copy are done.
  `px_begin` returns that fd's dup as `*fence_fd`, so the engine parks its waiter on it through
  `xtc_accel_wait_fence`, exactly as for a Vulkan sync_file. A GPU sync_file itself cannot be
  forwarded: the output copy into shared memory runs on the child's CPU after the GPU is done,
  so the parent must wait for the copy, not only for the GPU.
- **The reply.** `ISO_BEGIN` gets two replies: "submitted" (rc, so a refused step fails at
  once) and "done" (rc, output rows). `px_end` reads the done reply, which by then has arrived,
  because the fence fired after the child sent it.
- **The step timeout.** Today the parent bounds the ISO_BEGIN reply by `--step-timeout` plus
  slack. With the fence, the engine's own watchdog (`fence_since`, the hang watchdog) bounds
  the wait, and `px_end` keeps the reply's bound. A child that dies between the two replies is
  seen by the relay as today, and the waiter's fence must then fire: the relay writes to the
  parent's own end of the eventfd. That needs the parent to keep a write end, so the pair is
  made in the PARENT and the write end is passed to the child (`xtc_xproc_send_fd` with the
  part's create request, as for the memfd), not the other way round.
- **Shared memory.** One step in flight per part, as now: the engine already holds a part
  until its stage is collected, so a second step's inputs cannot overwrite the first's output.

Cost: a second frame per step on the channel and one eventfd write and poll (not measured;
measure ISO_BEGIN's round trip first). In return the parent's device thread is free
during the GPU step, which is where the 5 to 9% went. Expected gain: most of that 5 to 9%,
unmeasured.

ABI: none. The proxy ops already implement `begin` with a fence out-parameter; the change is
inside isolate.c and its child. Protocol: `ISO_BEGIN` gains its second reply, and
`ISO_PART_CREATE` carries the eventfd's write end. Both sides are one binary, so the protocol
needs no version.

Tests: e2e_isolate_engine as it is (every fault case must still restart cleanly, and
child-drop must still be caught by the step timeout); a check that the parent's device thread
is free during a step (a `DAVROS_TEST_STALL_MS` step in the child while /metrics shows the
device thread idle and the engine admitting a second request); the CUDA leg's isolate run; and
the A/B against the in-process run on floki's RTX and a T4.

## B. Placements other than single (need the owner's ruling)

Each needs what A builds (an asynchronous step with a pollable completion), then:

- **`--placement layers`** (the two-group pipeline over a device list): several parts in the
  child, each with its own shared memory, already supported (2-18). The pipeline begins part p
  of group 1 while part q of group 0 runs, so the child must run two steps at once: today its
  one device thread serializes every request. It needs a device thread per part (or per
  device) in the child, and the relay must route a reply by part, not by "the one request in
  flight" (`IsoCall` holds one request today). Protocol: a request id per part and a reply
  queue per part. Cost: a thread per part in the child, and the relay's single-call lock
  becomes a lock per part.
- **`--placement data`** (the CPU and the GPU each run whole steps for different requests):
  the CPU part runs in the parent, the GPU part in the child. With A, nothing else is needed,
  because the GPU part's step no longer blocks the parent. The owner's 2026-12-01 concern was
  that "data and layers would run the CPU beside a child that cannot overlap with it (no fence
  crosses the process boundary)". A removes exactly that.
- **`--placement auto`**: picks single, data or layers by measurement, so it follows once data
  and layers work. Its cache key already includes the module's name (`cpu-isolated` for the
  tests' CPU-in-a-child), so an isolated run does not reuse an in-process run's decision.
- **The MoE split (`--cpu-moe`, `--n-cpu-moe`, `-ot exps=CPU`)**: the GPU part calls the host's
  experts back in the middle of a step (`DvHost` host FFN callbacks, `run_picks`). In a child,
  that call would cross the process boundary for every MoE layer of every step: the hidden
  states (rows x dim floats) to the parent, the experts' outputs back. It needs a second shared
  memory region per part for those rows and a request from the CHILD to the parent
  (`xtc_xproc_parent_send`, which exists) that the parent's host FFN serves on its pool while
  the child waits. Cost: two channel messages per MoE layer per step (48 layers for
  Qwen3-30B-A3B), not measured; if a round trip costs 10 us (a guess), that is about 1 ms a
  step.
  ABI: none (the callbacks are DvHost's, and the child's DvHost would point at a proxy).
- **Tensor parallel (`--tensor-parallel`, row 5-38)**: the TP group's parts are created with
  `part_create_tp` on several devices of one module, and their all-reduce runs inside the
  module. In one child that is the module's own business, so it needs only `part_create_tp`
  in the proxy ops (an `ISO_PART_CREATE_TP` with the device list) and the step protocol
  unchanged. It does not need A. Untested: davros has no multi-CUDA-GPU host after hound's
  expiry.

## Order, if the owner approves

A first (it stands alone and is in scope now), then data (A is all it needs), then the MoE
split (the child-to-parent call), then layers (a thread per part in the child). Tensor
parallel is independent of these and waits for a host with two CUDA GPUs.
