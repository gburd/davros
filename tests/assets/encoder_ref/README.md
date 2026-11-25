# llama.cpp reference outputs for the encoder paths

Recorded on arnold with llama.cpp 7d7f028 (`llama-server -fa off`, CPU, F32 GGUFs
converted with its `convert_hf_to_gguf.py --outtype f32`):

| File | Model | Server flags |
|---|---|---|
| `embed_modernbert_llamacpp.json` | nomic-ai/modernbert-embed-base | `--embeddings` |
| `rerank_gte_llamacpp.json` | Alibaba-NLP/gte-reranker-modernbert-base | `--reranking` |
| `systemone_llamacpp.json` | convaiinnovations/laya `typed-decisions` | none |
| `tokenize_xlmr_llamacpp.json` | BAAI/bge-reranker-v2-m3 (Q8_0) | `--embeddings`, `/tokenize` without `add_special` |
| `embed_bge_m3.json` | BAAI/bge-m3 | `--embeddings` (CLS pooling) |
| `rerank_bge_v2_m3.json` | BAAI/bge-reranker-v2-m3 | `--reranking` |

Each `*_requests.json` / `embed_inputs.txt` holds the request bodies, in the
order of the `[status, body]` pairs in the matching `*_llamacpp.json`.
`systemone_llamacpp.json` ends with two more pairs: a chat completion
(refused, 501) and a request without `state` (400). The embedding file holds
`/tokenize` (with `add_special`) and `/v1/embeddings` for each input line.
tests/e2e_encoders.sh compares davros against these.

`-fa off` because llama.cpp's CPU flash attention rounds K and V to F16:
with it on, its own decision probabilities move by up to 2e-3 against the
exact attention davros computes.

The XLM-R files (2026-11-25) also hold a `"hf"` member: the same outputs from
transformers 5.24 in float32 on the CPU (bge-m3's normalized CLS row,
bge-reranker-v2-m3's logit per document, in request order). llama.cpp's CPU
GELU rounds its input to F16 for a tanh table, which puts its values 5e-4
(embeddings) and 2.4e-2 (rerank scores) from transformers'; davros computes
the exact erf GELU, so e2e_encoders.sh holds it to the `"hf"` values and
uses llama.cpp's for token ids, usage, order and a loose bound. Inputs:
`xlmr_embed_inputs.txt` (the last line runs past 512 tokens) and
`xlmr_rerank_requests.json`.
