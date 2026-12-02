# Vulkan barrier audit, 2026-12-02 (ROADMAP 5.2, row 5-102)

The Khronos synchronization validation layer does not see davros's shader accesses: every
shader reaches its buffers through buffer device addresses, which syncval does not track (a
planted dispatch-write then copy-read hazard with no barrier is not reported; a copy-copy one is).
`tests/vk_barrier_audit.sh` checks shader ordering another way: in a build without NDEBUG,
`DAVROS_VK_BARRIER_SKIP=<file:line>` leaves one `vk_barrier()` call site out, and the script runs
the Vulkan tests once per site. A site counts as caught when the runs' failures differ from those
of the runs with every barrier in place.

## Result on a Tesla T4 (NVIDIA 595.112.07)

`test_vk_ops`, and `test_vk_model` on SmolLM2-135M Q8_0, SmolLM2-135M TR3 (`davros --quantize
--type TR3`), Qwen2.5-0.5B-Instruct Q8_0 (q/k/v biases) and TinyMixtral-4x248M (MoE); then
Qwen3-0.6B Q8_0 for QK-norm, and `tests/e2e_embeddings.sh` on the device with bge-small-en-v1.5
for the encoder, and `test_backend_split` on TinyMixtral for the MoE split's streamed steps.
34 sites: 28 caught, 5 uncaught, 1 not reached (below). An Intel UHD 630
under Mesa ANV catches none of them: it runs a command buffer's dispatches in order, so the audit
needs a GPU that overlaps them.

Uncaught, and why:

| site | orders | why no test fails without it |
|---|---|---|
| `vk_model.c` MoE, after `p_silu` | silu's in-place write of `eh` before the down projection's read | not found; 5 rounds on TinyMixtral. A read-after-write that should fail; the window may be too small on this GPU |
| `vk_model.c` classifier, after the row gather | the copies `x -> xb` before the final rmsnorm reads `xb` | not found; 5 rounds. Also a read-after-write; NVIDIA may order a copy before the next dispatch in one queue |
| `vk_model.c` classifier, after the logits copy | the next pass's matmul write of `logits` after this pass's copy reads it | a write-after-read: a whole gather, norm and matmul would have to finish before one copy |
| `host_read` (vk.c, each submit's last barrier) | shader and transfer writes before host reads | the spec requires it; host-coherent memory after a fence wait shows the writes on every driver tested |
| `vk_encoder.c` first barrier of a submit | the previous submit's writes before this one's reads, across `rec_flush()`'s fence wait | the same: required by the spec, not observable after a wait |
| `vk_model.c` stream probe (not reached) | the probe's copy into the streamed buffer before its timed FFN | the probe runs only when the host asks for it (`stream_rows < 0`) and only times the FFN: its output is discarded, so no result can change |

The streamed FFN's barrier (`record_stream_ffn()`, the copy of a layer's experts before its
norm) is caught by `test_backend_split`, whose streamed logits must equal the whole model's bit for
bit; `e2e_moe_split` misses it (its log-probability tolerance is 0.25, and the race moved the
first token's by 0.22).

None of the five is evidence that a barrier can go. The write-after-read, `host_read` and
encoder barriers are what the specification requires; the two read-after-write sites are races
this GPU did not lose.

## Orderings the audit cannot see

Ordering that comes from the host, not from a barrier, stays in place when a barrier is skipped:

- record_step()'s first copy into `x` has no barrier after the previous step's reads of `x`: the
  host waits for that step's fence before it records the next (the comment at the copy).
- The server waits for a step's fence by polling the exported SYNC_FD file; syncval cannot see
  that wait (80 false write-after-read reports in `e2e_multi_gpu`, none with
  `DAVROS_VK_NO_FENCE_FD=1`).
- The encoder waits for every submit (`rec_flush()`), so its submits never overlap.

## Running it

```sh
AUDIT_MODELS="models/smollm2-q8_0.gguf models/tinymixtral.gguf" tests/vk_barrier_audit.sh
```

The encoder's two sites are not in the script's tests: run `tests/e2e_embeddings.sh` with
`E2E_DEVICE=vulkan`, `DAVROS_EMBED_MODEL` set to an embedding GGUF and
`DAVROS_VK_BARRIER_SKIP=src/gpu/vk_encoder.c:<line>` from a `build-audit/` build of `davros`
and the module. The script exits 1 on this hardware because of the five uncaught sites above.

It builds in `build-audit/` (`-O2`, no NDEBUG, no sanitizers), so `./build` keeps its variant.
`ROUNDS=n` repeats the sites that are not caught.
