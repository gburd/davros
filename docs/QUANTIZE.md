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
| `--tensor-type name=TYPE` | tensors whose name contains `name` get TYPE (repeatable; the first match wins). Plain substrings, not regular expressions |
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
GGUF and older `.dat` files. It measures dense models on the CPU; MoE
experts are not measured yet.

## Trellis codes (TR1..TR4)

`--type TR1` .. `TR4` writes the attention and FFN projections as
LookAtMyQuant's row trellis codes at 1 to 4 bits a weight (QTIP-style:
the input columns are rotated by a randomized Hadamard transform, each row
is a path through a 4096-state trellis that emits a value from a fixed
table, plus one scale per row); the embedding and output head get Q8_0.
These are davros-only tensor types (`DV_TRELLIS`): other GGUF readers,
llama.cpp included, refuse the file. They run on the CPU; `--device
vulkan` and `--device cuda` refuse them for now.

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
Encoding is slow: SmolLM2-1.7B takes about 50 minutes on 16 threads, and decode is about 4x slower than the K-quants for now (SmolLM2-1.7B TR3 7 tok/s against 27 for Q3_K_M).
`--tensor-type name=TR2` sets one role; a tensor a trellis code cannot hold
(a width with no Hadamard construction, a non-projection) falls back to
Q8_0 and is reported.
