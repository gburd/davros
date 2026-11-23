# Quantizing models with davros

davros writes quantized GGUF files itself, with llama.cpp's quantizers and
mixes: from the same source file, type, overrides and importance matrix the
output is byte-identical to `llama-quantize`'s (llama.cpp 7d7f028).

## Quantize a model

```sh
davros --quantize SmolLM2-1.7B-Instruct-bf16.gguf smollm2-q4_k_m.gguf --type Q4_K_M
```

The source is a GGUF in F32, F16 or BF16 (`convert_hf_to_gguf.py` writes
one from a Hugging Face checkpoint). Options:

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
