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
| `rerank_qwen3.json` | Qwen/Qwen3-Reranker-0.6B | `--reranking` |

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

`rerank_qwen3.json` (2026-12-01) holds llama.cpp's answers to `rerank_requests.json` for
Qwen3-Reranker-0.6B as `"llamacpp"`, and as `"hf"` the scores transformers 5.5 computes in
float32 on the CPU the way the model card does (the rerank template, the last position's "yes"
and "no" logits, a softmax over the two, p("yes")), per document in request order. llama.cpp's
scores sit up to 1.2e-4 from those; davros's F32 file within 1.1e-6.

`systemone_maxlen_laya.json` (2026-12-01) holds three `/v1/systemone` requests on made-up
states (a text state and a conversation list, each past typed-decisions' `max_len` of 1024
tokens, and a short one) with laya 0.4.15's answers under PyTorch fp32 on the CPU
(`Agent.system_one`, probabilities unrounded): its `input_tokens` (1024 per question when a
state is cut) and probabilities. llama.cpp does not cut at `max_len`; davros does when the file
carries `modern-bert.decision.max_len`, which `tools/convert_laya.sh` writes.

`embed_neobert.json` and `embed_eurobert.json` (2026-12-07) hold `xlmr_embed_inputs.txt`'s six
inputs through chandar-lab/NeoBERT (MIT) and EuroBERT/EuroBERT-210m (Apache-2.0): the token ids
with add_special (`"tokens"`), `"hf"` (transformers 5.5 float32 on the CPU, each input alone, the
normalized CLS row for NeoBERT as its model card does, the normalized mean of the last hidden
state for EuroBERT) and `"llamacpp"` (llama.cpp 7d7f028 `--embeddings -fa off` on its converter's
F32 GGUFs). transformers 5.x runs both models' remote code with uninitialized weights and RoPE
buffers, so the reference reloads the checkpoint after `from_pretrained` and recomputes the RoPE
buffers; a float64 forward written from the published code agrees with it to 2e-7. EuroBERT's
GGUF comes from the converter's `EuroBertModel` (the checkpoint without `lm_head.weight`,
`classifier_pooling` mean, a sentence-transformers mean pooling config). llama.cpp agrees with
transformers on EuroBERT (2e-7) but not on NeoBERT (0.76): NeoBERT's fused QKV rows are per head,
`[q_h | k_h | v_h]`, which llama.cpp's converter keeps and its graph splits as `[Q | K | V]`.
