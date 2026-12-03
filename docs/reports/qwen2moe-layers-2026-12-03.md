# Qwen1.5-MoE Q4_K_M against llama.cpp, layer by layer (2026-12-03, ROADMAP 5.9, row 5-117)

davros scores Qwen1.5-MoE-A2.7B-Chat Q4_K_M at wikitext-2 PPL 9.1818 over 8 chunks of 1024
tokens, and llama.cpp 9.1497: +0.35%. At Q8_0 the gap is +0.16% (8.9149 against 8.9011). This
note finds where that difference comes from. It is not a wrong op: davros computes every layer
of this model as llama.cpp does, to the rounding of the quantized dot products, and the gap is
the routing's sensitivity to that rounding, of the same size as llama.cpp's own run-to-run
spread across its settings.

Host: c7i.8xlarge (Sapphire Rapids, 16 threads). llama.cpp 2d4f848, CPU build, `--no-repack`
unless stated. Model: RichardErkhov/Qwen_-_Qwen1.5-MoE-A2.7B-Chat-gguf (Q4_K_M: Q4_K with Q6_K
attn_v and shared-expert down, and routed-expert down in Q8_0 on 12 layers and Q5_0 on 12; Q8_0)
and qwp4w3hyb/Qwen1.5-MoE-A2.7B-Chat-iMat-GGUF (F16).

## How

Two scratch tools (kept in `/scratch/davros/w8-models8/r5/`, not committed). On the llama.cpp
side, an eval callback writes every layer's `ffn_inp` (after attention and its residual) and
`l_out` (after the FFN), and every row's logits, for one batch of token ids. On the davros side,
a program runs the same ids through the batched forward (the perplexity path) a layer at a time
and writes the same tensors. With teacher forcing, each half-layer starts from llama.cpp's own
input, so a layer's error is its own and does not accumulate from the layers before it.

## Results

Per op, teacher-forced (153 wikitext tokens; and the 1024 tokens of perplexity chunk 6, the one
with the largest gap): the attention half agrees with llama.cpp to a relative L2 error of about
2e-5 per row when llama.cpp keeps an F32 KV cache (1e-3 with its default F16 cache), and the FFN
half to about 1.4e-4 (the largest row 6e-3), in every one of the 24 layers, with no signed bias.
The logits from llama.cpp's last hidden state agree exactly (KL 0, top-1 1024/1024).

Against an exact reference: a numpy Qwen2-MoE FFN in float64 from the file's dequantized weights
(softmax top-4 without renormalization, SwiGLU experts, sigmoid-gated shared expert), given
llama.cpp's `ffn_inp`. llama.cpp's FFN output and davros's both differ from it by a relative
1.3e-2 to 2e-2 per row (median), by the same amount to three digits in each layer tested
(0, 3, 5, 12, 20, 23). That is the Q8_K and Q8_0 quantization of the activations, which both
engines do the same way; neither is closer to the exact FFN.

Free-running, the small per-layer differences grow through the layers: by the last layer the
hidden states differ by a relative 6e-2 on average, and the logits by a mean KL of 0.0065 with
50 of 1024 top-1 tokens different. llama.cpp against itself does the same: its run with flash
attention off and an F32 KV cache against its default run (flash attention on, F16 KV) differs
by a mean KL of 0.0099 and 9 of 153 top-1 tokens, more than davros against the first of those
on the same tokens (0.0067, 7 of 153). A mixture of experts amplifies
small differences: a row whose top-4 router scores are close picks another expert.

Perplexity, per token over the same 8 chunks (4088 scored tokens; difference to llama.cpp with
flash attention off and an F32 KV cache, with its standard error):

| run | PPL | mean NLL difference | t |
|---|---|---|---|
| llama.cpp, flash attention off, F32 KV | 9.1603 | | |
| davros | 9.1818 | +0.00234 (se 0.00183) | +1.28 |
| llama.cpp, flash attention off, F16 KV | 9.1532 | -0.00078 (se 0.00181) | -0.43 |
| llama.cpp, default settings | 9.1556 | -0.00052 (se 0.00180) | -0.29 |
| llama.cpp, weights repacked | 9.1641 | +0.00041 (se 0.00181) | +0.23 |

(These logits come from one chunk a batch. llama-perplexity puts two chunks in each batch and
reports 9.1493 with flash attention off and F32 KV, 9.1560 with F16 KV and 9.1497 by default; I
did not find why its F32-KV number differs from the one-chunk run's 9.1603. Over all these runs
llama.cpp's own PPL on this file spans 9.1493 to 9.1641, 0.16%.) davros sits 0.23% above the
one-chunk F32-KV run, within 1.3 standard errors. Most of davros's difference comes from chunk 6
(+0.0165 nats; t 2.7 within that chunk alone), the chunk where every run differs most.

With exact weights the engines agree: on the F16 file, davros scores 14.6820, llama.cpp 14.6805
with flash attention off and F32 KV (+0.010%) and 14.6769 by default (+0.035%), and greedy text
is 4 of 4 equal. (This file has no `tokenizer.ggml.pre`, so both engines tokenize wikitext
differently from the quantized files, and its PPL is not comparable with theirs. davros refused
this file before 2026-12-03: its router is F16. That is fixed, see the CHANGELOG.)

## Conclusion

There is no layer or op to fix: the +0.35% is the expert routing turning the quantized kernels'
rounding into different expert picks on near-tied rows, in a direction that happens to cost
davros a little on this text. The same mechanism moves llama.cpp's own score by up to 0.16%
between its settings and batch layouts. Closing it further would mean matching llama.cpp's summation order inside
the Q4_K, Q5_0 and Q8_0 dot products bit for bit, which no other model needs.
