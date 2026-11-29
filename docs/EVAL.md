# Capability evaluation

davros has three checks of what a model computes, beyond the golden "Paris" answer and
`--perplexity`:

- **Top-logprob vectors** (`--eval-vectors`, `make check-eval`): the next-token distribution at
  fixed positions of fixed prompts, against llama.cpp's on the same file. It catches tokenizer,
  chat template and kernel drift that the golden answer and a perplexity number average away.
- **Question sets**: not yet in this tree.
- **Context-frontier sweep**: not yet in this tree.

## Top-logprob vectors

### Running

```sh
make check-eval                                  # every fixture whose model is on this host
make check-eval EVAL=tests/eval/smollm2-135m-instruct-q8_0.json
./davros --model models/smollm2-q8_0.gguf --eval-vectors tests/eval/smollm2-135m-instruct-q8_0.json
```

`tests/check_eval.sh` finds each fixture's model by its file name (the fixture's `model`) under
`models/` (symlinks resolved) or in `EVAL_MODELS_DIRS` (default `/scratch/davros/models`), and
skips a fixture whose model is not there. `EVAL_THREADS` sets `--threads` (4).

The output has one line per case and one for all of them:

```
case         tokens   decode                        prefill
                      KL mean KL max  top-1         KL mean KL max  top-1
capital      ok       0.00201 0.00762  15/16    0.00201 0.00762  15/16
  capital: top-1 differs at pos 15 (reference margin 0.172)
...
all                   0.00239 0.05584 167/172   0.00239 0.05584 167/172
RESULT: PASS
```

- **tokens**: davros renders and tokenizes the case as its server does (a `text` case as
  `/v1/completions` feeds a string prompt: BOS when the GGUF's `add_bos_token` says so, no
  template; a `messages` case through the model's chat template, as `/v1/chat/completions`) and
  must produce the prompt ids llama.cpp produced. `DIFF@i` names the first differing index.
  `ok-bos`: the ids match after llama.cpp's first one, a BOS that `llama-server` puts before a
  chat prompt whose template writes none (it tokenizes the rendered text with `add_special`;
  davros, vLLM and transformers do not). The fixture marks such a case `"reference_bos": 1`, and
  the logits are still compared on llama.cpp's ids, BOS included.
- **decode / prefill**: llama.cpp's own ids (prompt and its greedy continuation) go through
  davros's decode path (one token a forward pass, as generation's steps) and its prompt path
  (32 rows a batched pass, as prefill; the Nemotron-H stack through its rows path). A model with
  no batched path shows `-` there. Feeding the reference's ids keeps a tokenizer difference out
  of the logit comparison.
- **KL**: KL(llama.cpp || davros) in nats over llama.cpp's top-k tokens plus one bucket for the
  rest of the vocabulary. That is a lower bound of the full KL, which misses only mass both
  engines put outside llama.cpp's top k (k = 10 in the fixtures here).
- **top-1**: rows where davros's most likely token (over the whole vocabulary) is llama.cpp's.
  A disagreement line gives llama.cpp's margin between its top-1 and davros's pick: a small
  margin is a near tie that rounding flips; `inf` means davros picked a token outside llama.cpp's
  top k.

A case and the whole run pass when the mean KL, the largest KL and the top-1 share are within the
fixture's `limits`; the exit status is 0 then, 1 otherwise, 130 after Ctrl-C.

### What the numbers mean

Two engines computing the same model in different orders do not agree to the bit. Q8_0 and
K-quant weights use integer dot products with activations quantized per block in both engines,
but each engine quantizes the activations its own way and sums in its own order, so a mean KL of
a few thousandths and a top-1 that flips on near ties (margins below about 0.2 nats) are what
two correct engines show. Drift in a kernel, a RoPE variant, a template or a tokenizer shows up
as a mean KL an order of magnitude higher, a top-1 flip at a wide margin, or `DIFF` in the
tokens column. Set the limits a fixture carries from what a known-good build measures, with room
for the rounding above (the defaults are mean 0.01, max 0.1, top-1 90%).

A mixture-of-experts model whose router sits on near ties shows a few rows with a large KL in
both engines' orders: TinyMixtral-4x248M's top-2 expert choice has margins of 7e-4 in
probability at its worst rows, and one expert flip moves that row's KL to about 0.44, whichever
of davros's two expert paths (`DAVROS_MOE_FUSED=0` or not) runs, at different rows. Its fixture
carries wider limits (mean 0.03, max 0.6, top-1 80%: its `unicode` case agrees on 30 of 36
rows, 34 with the unfused expert path).

### Fixtures

`tests/eval/<model>.json`, one per model file, written by `tools/eval_vectors.py` from the
cases in `tests/eval/cases.json` (short texts written for this repo: a fact, code, non-ASCII
text, numbers, two chats, and a 370-token passage). Each case stores the prompt's ids, llama.cpp's
greedy continuation, and llama.cpp's top-k log-probabilities after every `every`-th prompt
position and after each generated token; a fixture is about 30 KB.

```sh
python3 tools/eval_vectors.py --llama-server /path/to/llama-server \
    --model models/smollm2-q8_0.gguf --family llama \
    --out tests/eval/smollm2-135m-instruct-q8_0.json --threads 4
```

The script starts `llama-server` (CPU), tokenizes each case with `/tokenize` (chat cases are
rendered by `/apply-template` first, and the count is checked against `/v1/chat/completions`'
`prompt_tokens`), and reads each prompt row from a one-token `/completion` with `n_probs`, which
llama.cpp computes as the softmax of the raw logits before sampling. `llama-server` reports no
probabilities for a token whose text ends inside a UTF-8 character (the first byte token of a
CJK character); such rows are left out.

The format (`"format": "davros-logprob-vectors/1"`):

| Key | Meaning |
|---|---|
| `family`, `model`, `model_sha256_16MiB` | GGUF architecture, the model file's name, SHA-256 of its first 16 MiB |
| `reference` | the engine and build the vectors came from |
| `vocab`, `top_k` | the vocabulary size (a model with another is refused) and the alternatives per row |
| `limits` | `mean_kl`, `max_kl`, `top1` (share of rows) |
| `cases[]` | `name`; `text` or `messages`; `prompt_tokens` (how many of `tokens` are the prompt); `tokens`; `rows` |
| `rows[]` | `[pos, id0, lp0, id1, lp1, ...]`: the distribution of the token after `tokens[0..pos]`, most likely first |

Each new model family gets a fixture when it lands (ROADMAP 1.8).
