# Quantizing models with davros

davros writes quantized GGUF files itself, with llama.cpp's quantizers and
mixes: from the same source file, type, overrides and importance matrix the
output is byte-identical to `llama-quantize`'s (llama.cpp 7d7f028).

## Quantize a model

```sh
davros --quantize SmolLM2-1.7B-Instruct-bf16.gguf smollm2-q4_k_m.gguf --type Q4_K_M
```

The source is a GGUF in F32, F16 or BF16, or a Hugging Face checkpoint
directory (safetensors, `config.json` and the tokenizer files):

```sh
davros --quantize SmolLM2-1.7B-Instruct/ smollm2-q4_k_m.gguf --type Q4_K_M
```

From a directory the tensors are the same bytes as llama-quantize writes
from the BF16 GGUF `convert_hf_to_gguf.py` makes of it; the metadata lacks
the converter's naming keys (`general.basename`, `general.size_label`, ...).
Each tensor is converted a slab of rows at a time (64 MiB of F32), so the
memory a run needs does not grow with the largest tensor. Options:

| Option | Meaning |
|---|---|
| `--type T` | Q4_K_M (also `Q4_K`), Q4_K_S, Q5_K_M (`Q5_K`), Q5_K_S, Q6_K, Q3_K_S, Q3_K_M (`Q3_K`), Q3_K_L, Q2_K, Q2_K_S, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, F16, BF16, F32 |
| `--tensor-type name=TYPE` | tensors with `name` as one or more whole dot-separated parts of their name get TYPE (`output` is `output.weight`, not `blk.0.attn_output.weight`; `attn_q` is every layer's `attn_q.weight`; `blk.1` or `blk.1.` is layer 1 alone; `ffn_down` is the dense projection, the experts are `ffn_down_exps`; repeatable, the first match wins). Not regular expressions; llama-quantize searches its pattern as a regex anywhere in the name, so there `output` also takes every `attn_output`. The run prints the tensors each pattern took and warns about a pattern that took none |
| `--imatrix file` | an importance matrix (below); Q2_K_S needs one |
| `--pure` | every quantized tensor gets `--type` (no mix) |
| `--allow-requantize` | accept an already quantized source tensor (quality suffers) |
| `--threads N` | threads to quantize on; the output does not depend on N |

The `_S`, `_M` and `_L` mixes give some tensors more bits than `--type`
(attn_v and ffn_down in some layers, the output head Q6_K), as
llama-quantize does. A tensor whose rows are not a whole number of blocks
falls back to a type that fits (printed).

## Importance matrices

An importance matrix records, for every input column of every weight
matrix, the mean squared activation on a calibration text. The quantizers
use it to spend precision where the model's inputs are large.

```sh
davros --model SmolLM2-1.7B-Instruct-bf16.gguf --imatrix-collect calibration.txt \
       --imatrix-out smollm2.imatrix.gguf --ppl-ctx 512
davros --quantize SmolLM2-1.7B-Instruct-bf16.gguf smollm2-q4_k_m.gguf --type Q4_K_M \
       --imatrix smollm2.imatrix.gguf
```

`--imatrix-collect` follows `llama-imatrix`: the text is cut into chunks of
`--ppl-ctx` tokens (`--ppl-chunks N` takes the first N), each run from
position 0 with BOS first. The file is llama.cpp's GGUF imatrix, so
`llama-quantize --imatrix` reads it, and `--imatrix` reads llama-imatrix's
GGUF and older `.dat` files. It measures on the CPU's batched forward pass.
On a mixture-of-experts model each routed expert gets its own statistics
(the stacked `ffn_*_exps` tensors hold one set and one count per expert, as
llama-imatrix writes them), and so does a shared expert (`ffn_*_shexp`); the
run prints how many experts the text reached. An expert no token picked
keeps a count of 0, and the quantizer gives it flat weights. MLA models
(DeepSeek-V2) are not measured yet.

## Trellis codes (TR1..TR4)

`--type TR1` .. `TR4` writes the attention and FFN projections as
LookAtMyQuant's row trellis codes at 1 to 4 bits a weight (QTIP-style:
the input columns are rotated by a randomized Hadamard transform, each row
is a path through a 4096-state trellis that emits a value from a fixed
table, plus one scale per row); the embedding and output head get Q8_0.
These are davros-only tensor types (`DV_TRELLIS`): other GGUF readers,
llama.cpp included, refuse the file. They run on the CPU and, with
`--device vulkan` or `--device cuda`, on the GPU.

```sh
davros --quantize SmolLM2-1.7B-Instruct-f16.gguf smollm2-tr3.gguf --type TR3 \
       --calib wiki.train.raw --calib-chunks 32
```

With `--calib text` each matrix is encoded by block LDLQ: the source
model runs over `--calib-chunks` chunks of 512 tokens of the text and each
projection's error is weighted by its inputs' second moments. Without it
the codes minimize the plain error, which loses much more at 2 and 3 bits
(SmolLM2-1.7B TR2: perplexity 10181 without, 17.0 with). The measurement
holds n x n floats per input (SmolLM2-1.7B: 0.25 GiB a layer), so it runs a
range of layers at a time, as many as a quarter of free RAM holds.
Encoding is slow: SmolLM2-1.7B takes about 50 minutes on 16 threads. Decode
is slower than the K-quants: SmolLM2-1.7B TR3 12.7 tok/s on 8 threads of an
i7-12800H against 34 for Q3_K_M. On an RTX 3070 Ti a one-row decode step takes
10.6 ms of GPU time on Vulkan and 12.3 ms on CUDA against 8.7 and 7.2 for
Q3_K_M, and a 16-row step 35.6 and 23.7 ms against 23.8 and 23.6. These are
GPU step times, not served throughput, which has not been measured yet.
On a GPU driven by nouveau (NVK) with runtime power management on, trellis and
other weights can fail on long steps. This is not a trellis bug: nouveau
powers an idle GPU down after 5 s and moves its memory to system RAM, steps
then run 2.5-7x slower, and nouveau kills a step it suspends mid-run or one
that runs past 10 s (kernel log: `nouveau_do_suspend`, a FECS context-switch
timeout, `gr: TRAP ... SKED`, a read fault at address 0, `job timeout`).
davros warns about this when it opens such a device. The fix is
`echo on > /sys/bus/pci/devices/<the GPU>/power/control` as root, or booting
with `nouveau.runpm=0`.
`--tensor-type name=TR2` sets one role; a tensor a trellis code cannot hold
(a width with no Hadamard construction, a non-projection) falls back to
Q8_0 and is reported.

## Fit a model to the host

`--fit` quantizes a high-precision model at load so it fits a memory
budget, choosing a type for every weight matrix with the least predicted
damage (the method of LookAtMyQuant: measure each tensor's sensitivity,
then pick types with a knapsack). The result is written once to a cache
and reused on the next start.

```sh
davros --model SmolLM2-1.7B-Instruct/ --fit auto --server        # free RAM, less KV and a margin
davros --model SmolLM2-1.7B-Instruct/ --fit 1.1GB --fit-target disk
davros --fit-show ~/.cache/davros/fit/fit-1a2b3c4d5e6f7a8b.gguf     # print a fitted file's plan
```

The source is a BF16, F16 or F32 GGUF or a Hugging Face directory; a
quantized source is refused (requantizing compounds the error).

| Option | Meaning |
|---|---|
| `--fit auto\|SIZE` | the budget: `6GB`, `6gb`, `6G`, `6000MB`, `5.5GiB`, a byte count; or `auto` |
| `--fit-target ram\|vram\|disk` | what the budget counts: resident bytes in RAM (default), on the GPU, or the file's bytes |
| `--fit-cache DIR` | where fitted files go (default `$XDG_CACHE_HOME/davros/fit`, else `~/.cache/davros/fit`) |
| `--fit-cache-mb N` | MiB the fitted files in the cache may take, least recently used evicted first (default 4x the source) |
| `--fit-sens FILE[,FILE]` | LookAtMyQuant measurement files (`compiler.py measure` or `gguf_compiler.py measure`) for the tensors they cover |
| `--fit-imatrix FILE` | the importance matrix; by default one is measured at load on a built-in text and cached beside the plans |
| `--fit-calib TEXT` | encode the plan's trellis tensors by block LDLQ on 32 chunks of 512 tokens of the text, as `--quantize --calib` does; without it they get the per-row encoder. Dense models only (a MoE source is refused). Lower error, about 4x the write time (SmolLM2-360M: 805 s against 184 s). A text shorter than 32 chunks is used with a warning; on about 2 chunks LDLQ came out worse than the per-row encoder. Ignored, with a note, for `--fit-codes kquant` |
| `--fit-codes kquant\|trellis\|all` | the types to choose from: `kquant` Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, F16 (Q4_0..Q5_1 for rows that are not whole 256-blocks); `trellis` and `all` (the same) add TR2, TR3 and TR4 for the projections that run on the CPU: the trellis codes decode on the CPU only and 3-4x slower than the K-quants |

`auto` takes free RAM (or, with `--device`, 85% of the GPU's memory; with
`--gpu-layers` below the layer count, a budget for each), less the KV
cache of `--ctx-size` (default 4096) x `--parallel` positions at
`--kv-type`, the logits and step buffers, and a margin of 10% of the free
RAM.

With `--device` a GPU, both forms plan for the device the tensors run on:
each tensor is priced as that device holds it (the GPU holds Q2_K, Q3_K,
Q5_K and Q4_0..Q5_1 as Q8_0, but CUDA and HIP keep Q4_0 and Q5_0 as they
are), no tensor gets a trellis code (the GPU module
refuses a model with any), and with `--gpu-layers` a size is shared
between the CPU's layers and the GPU's.

The output head, and a tied token embedding (which is the head), keep at
least Q6_K, as llama.cpp's mixes do; an untied embedding may take any
K-quant down to Q2_K, as llama.cpp's Q3_K_M and Q2_K mixes give it.
Norms and biases stay F32.

Mixture-of-experts models: each layer's routed experts are one stacked
tensor per projection, so all experts of a layer share a type, and the
layer's gate and up experts are planned as one choice (davros reads a
layer only when the two match). The router (`ffn_gate_inp`) stays F32 and a
shared expert (`ffn_*_shexp`) keeps at least Q6_K. The proxy scores each
expert on its own rows and importance weights and weighs it by how often
the router picked it on the calibration text, so a rarely used expert
counts for less. The routed experts take their own prior, by projection and
depth, fitted on Qwen3-MOE-4x0.6B's routing-fixed `--fit-measure`
(`tools/fit_priors.py --moe`) and put on the dense prior's scale by that
model's attention tensors. On TinyMixtral-4x248M, which the fit did not
see, it moves bytes from the experts to attention at the Q2_K size: KL to
the F32 model 0.117, against 0.136 with the dense prior and 0.168 for
llama.cpp's Q2_K mix.

Sensitivity, best first: davros's own measurement (`--fit-measure`, below)
when the source has one; with `--fit-sens`, each tensor's KL from
LookAtMyQuant's file.
Its own codes (`lm4`, `tr3`, ...) are mapped to the K-quant of the same
nominal bits, and `/v1/config` marks the plan `approximate`. Tensors the file
does not cover, or all of them without `--fit-sens`, use davros's proxy: the
importance-weighted relative squared error of quantizing the tensor at
each type, times a per-role and per-depth prior fitted from LookAtMyQuant's
SmolLM2-360M measurements (`tools/fit_priors.py`). The proxy quantizes every
tensor at every type once, on all CPU threads.

The cache file is named for the source, the target, the codes and the
budget (`fit-SmolLM2-1.7B-Instruct-ram-kquant-1100MB-<key>.gguf`); the key,
a hash of the source's identity, the budget, the target, the devices, the
code family, the sensitivity files, the importance matrix and the quantizer
version, alone decides a hit. A file is renamed into place only when
complete, and checked before use (a GGUF whose tensors span the file, with
this version's `davros.fit.key`); a damaged one is rebuilt with a `[fit]
... unusable` line. The plan is stored in the file's `davros.fit.*` keys.

`--fit auto`'s budget moves with free RAM, so it is rounded down to one of
16 steps between the smallest and the largest plan, and a start whose
budget lands in a step with no file of its own takes the file of the step
above when that plan's cost fits, or of the step below. With ample room the
plan is the largest one, whatever the free RAM. In RAM and VRAM the plan
offers F16 only to rows Q8_0 does not fit, so a BF16 source is not rewritten
at the same size (`--fit-target disk` keeps F16).

`--fit-cache-mb N` caps what the fitted files in the cache take (default 4x
the source); after each start the least recently used go first, never the
one in use, each with a `[fit] evicted` line. The imatrix measured at load
is cached as `imatrix-<source>-v<version>.gguf`, written through a temp file.

`GET /v1/config` reports the fit as `features.fit`: `budget`, `target`,
`codes`, `calib` (the `--fit-calib` text when the file's trellis tensors
were encoded with it, else null), `sensitivity` (`proxy`,
`measured+proxy`, `lookatmyquant`, or
`lookatmyquant+proxy`;
for a cached file, what the file holds), `approximate`, `source`, `file`,
`cached`, `plan` (tensors per type), `seconds` and `cache_mb`.

### Measure the sensitivities (`--fit-measure`)

```sh
davros --model SmolLM2-360M/ --fit-measure calibration.txt --ppl-chunks 4 --threads 12
davros --model SmolLM2-360M/ --fit 230MB --fit-target disk     # plans from the measurement
```

`--fit-measure` measures what the proxy estimates, LookAtMyQuant's way: for
every tensor the fit plans and every type `--fit-codes` offers it, that
tensor alone is quantized (as `--fit` writes it, with the importance
matrix) and the rest stays at the source's precision, and the mean KL
divergence of the model's next-token distribution from the source's is
taken over every position of `--ppl-chunks N` (default 2) chunks of
`--ppl-ctx` tokens (default 512) of the text. Use 4 or more: against
LookAtMyQuant's SmolLM2-360M measurements, 1 chunk ranked the tensors at
Spearman 0.899 overall and 0.547 at Q2_K, 4 chunks at 0.909 and 0.722. It runs on the CPU; each
measurement reruns only the layers from the tensor's own. The run prints
the KL floor (the KL of a rerun with nothing quantized; it is 0 to rounding
on the CPU) and its progress.

On a MoE model the routing is fixed, as LookAtMyQuant's `--fix-routing`
does: a reference pass with nothing quantized records every position's
chosen experts in every layer, and each measurement pass runs those
experts again. Only the choice is fixed: the experts' weights come from
that pass's own router logits, normalized as the model does, so a tensor
that moves a router still pays for the changed mix. Without it, a tensor
upstream of a router would also be charged for the experts the router
then switches to, which is not its own error. The progress line says what
share of the experts each item's passes would have chosen differently
(`routing fixed: 6.64% of picks would differ`).

The result is a measurement file in LookAtMyQuant's record format
(`davros-sens-<source>-<codes>-<imatrix>-<text>-<chunks>x<ctx>-m<version>.json`,
the text by its content) next to the source (inside a Hugging Face
directory, beside a GGUF), or in `--fit-cache` when that directory is not
writable. It is written after every tensor as a `.partial` file: a run that
is stopped resumes from it and measures only the tensors left, and the file
is renamed when complete. Another text, `--ppl-chunks` or `--ppl-ctx` is
another file, measured from the start. `--fit` uses the newest complete
file of its source, code family and importance matrix, on any text, for the
tensors it covers (the embedding, the head and shared experts keep the
proxy) and says so in its log; the file's content is part of the cache key,
so a new measurement makes a new plan. A file can also be given to
`--fit-sens`.

Measured quality against llama.cpp's stock mixes at the same file size:
`docs/reports/fit-2026-11-23.md`; `--fit-measure`, MoE sources and `--fit-calib`:
`docs/reports/fit-moe-measure-2026-11-26.md`.
