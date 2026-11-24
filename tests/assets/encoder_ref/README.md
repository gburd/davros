# llama.cpp reference outputs for the encoder paths

Recorded on arnold with llama.cpp 7d7f028 (`llama-server -fa off`, CPU, F32 GGUFs
converted with its `convert_hf_to_gguf.py --outtype f32`):

| File | Model | Server flags |
|---|---|---|
| `embed_modernbert_llamacpp.json` | nomic-ai/modernbert-embed-base | `--embeddings` |
| `rerank_gte_llamacpp.json` | Alibaba-NLP/gte-reranker-modernbert-base | `--reranking` |
| `systemone_llamacpp.json` | convaiinnovations/laya `typed-decisions` | none |

Each `*_requests.json` / `embed_inputs.txt` holds the request bodies, in the
order of the `[status, body]` pairs in the matching `*_llamacpp.json`.
`systemone_llamacpp.json` ends with two more pairs: a chat completion
(refused, 501) and a request without `state` (400). The embedding file holds
`/tokenize` (with `add_special`) and `/v1/embeddings` for each input line.
tests/e2e_encoders.sh compares davros against these.

`-fa off` because llama.cpp's CPU flash attention rounds K and V to F16:
with it on, its own decision probabilities move by up to 2e-3 against the
exact attention davros computes.
