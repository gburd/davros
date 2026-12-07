# F16 KV subnormals on Mesa ANV, 2026-12-07 (ROADMAP 5.2, row 5-155)

The Vulkan F16 KV cache, the default, stores each K and V element as `float16_t`. On an Intel
UHD 630 (Mesa ANV 26.2.7), an element whose f16 would be subnormal (magnitude below 2^-14, about
6.1e-5) reads back as 0, because no shader declares a denorm execution mode. A Tesla T4 keeps
those elements. This report measures what the flush costs the logits. It costs nothing that can
be measured, so `kv_store.comp` keeps its plain conversion.

## Method

A scratch probe built from row 5-144's `test_vk_kvkl` runs every chunk from position 0, one row
a step, with f32 activations, and scores every position with KL(F32 cache || arm). The text is
wikitext-2's test split, cut into chunks of 512 tokens in each model's own tokenizer. The arms:

- **CPU keep:** the CPU's F32 cache, with every stored K and V element rounded to f16 (round to
  nearest even, saturated at 65504, subnormals kept). This is the T4's behaviour.
- **CPU flush:** the same, with any result below 2^-14 stored as 0. This is ANV's behaviour.
- **UHD:** the UHD 630's F16 KV part against its own F32 KV part, as the engine runs it.

The CPU arms isolate the flush from everything else the GPU does differently. The probe's f16
rounding matched IEEE half precision on 20,015 test values. The confidence intervals are paired
bootstrap intervals (2000 draws) over positions and over whole chunks, because positions within a
chunk are correlated.

## Result: Qwen2.5-0.5B Q8_0, 40 chunks (20,480 positions)

| arm | mean KL | median KL | top-1 agreement |
|---|---|---|---|
| CPU keep (T4) | 2.92e-6 | 9.50e-7 | 99.893% |
| CPU flush (ANV) | 2.76e-6 | 9.56e-7 | 99.917% |
| UHD 630, F16 KV | 2.89e-6 | 9.49e-7 | 99.907% |

Flush minus keep is -1.6e-7 nats, with a 95% interval of [-3.7e-7, -1.7e-8] over positions and
[-4.1e-7, +8e-9] over chunks. The flush is no worse than keeping the subnormals, and may be very
slightly better, which fits elements this small contributing rounding noise rather than signal.
The UHD sits with the keep arm (UHD minus keep -3e-8, interval including 0). The top-1 token
changed at 11 of 20,480 positions: 3 where keep agreed with the F32 cache and flush did not, and
8 the other way. The largest single-position cost was 9.0e-5 nats. Of the elements stored,
0.0032% of K and 0.019% of V had subnormal f16 values.

## Other models (CPU arms, 2 chunks, 1,024 positions)

| model (Q8_0) | K subnormal | V subnormal | flush minus keep, mean KL (95% CI over chunks) |
|---|---|---|---|
| Llama-3.2-1B | 0.0028% | 0.027% | -1.9e-8 ([-3.5e-8, -3.5e-9]) |
| SmolLM2-1.7B | 0.0045% | 0.016% | -2.7e-9 ([-3.2e-8, +2.6e-8]) |
| Qwen2.5-0.5B | 0.0031% | 0.018% | -8.1e-8 ([-1.5e-7, -1.1e-8]) |

Each mean KL is below 3e-6 in both arms, and the flush never raises it. Qwen3 stores its cache
through `qwen3moe_attention.c`, which the probe's hook does not cover, so Qwen3 has no CPU result
here.

## Decision

Asking for `DenormPreserve` on `kv_store.comp` would add an execution mode, and a variant that
must be checked on both NVIDIA drivers, to recover a difference the logits do not show. It is not
taken. Logs: `/scratch/davros/w8-vk8/f16kl/` (the probe, the hook, `f16kl-qwen25.txt` and the
census under `c7i/`).
