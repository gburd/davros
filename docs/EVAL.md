# Capability evaluation

davros has four checks of what a model computes, beyond the golden "Paris" answer and
`--perplexity`:

- **Top-logprob vectors** (`--eval-vectors`, `make check-eval`): the next-token distribution at
  fixed positions of fixed prompts, against llama.cpp's on the same file. It catches tokenizer,
  chat template and kernel drift that the golden answer and a perplexity number average away.
- **Question sets** (`tools/eval_sets.py`): fixed 100-question subsets of MMLU and GSM8K, asked
  through `/v1/chat/completions` of davros and of llama-server, graded automatically, with a
  trace per question.
- **Context-frontier sweep** (`tools/frontier.py`): prefill of each added interval of one long
  document, decode speed at each context length and a fixed recall probe, as CSV, for davros
  and llama-server.
- **KL divergence** (`tools/kl_divergence`): one backend's logits against another's (the CPU, a
  GPU module, another build, or llama.cpp) on the same tokens, in `llama-perplexity
  --kl-divergence`'s file format and statistics.

## Top-logprob vectors

### Running

```sh
make check-eval                                  # every fixture whose model is on this host
make check-eval EVAL=tests/eval/smollm2-135m-instruct-q8_0.json
./davros --model models/smollm2-q8_0.gguf --eval-vectors tests/eval/smollm2-135m-instruct-q8_0.json
```

The DoD matrix (`/scratch/davros/matrix.sh`) runs the fixtures of the models in `models/`
(SmolLM2-135M, and SmolLM2-1.7B where it is linked): `EVAL_MODELS_DIRS= bash tests/check_eval.sh
tests/eval/smollm2-135m-instruct-q8_0.json tests/eval/smollm2-1.7b-instruct-q8_0.json`, about
6 minutes at 4 threads (most of it the 1.7B model's 3.6k-token recall case, through both paths).
Where `/scratch/davros/models` has Llama-3.2-1B it also runs that fixture (the generic attention
path and a chat template that writes the day) and `tests/e2e_eval_now.sh`, which checks the
day: the fixture passes as recorded and fails on its chat prompts with `now` a day later.

`tests/check_eval.sh` finds each fixture's model by the SHA-256 of the file's first 16 MiB (the
fixture's `model_sha256_16MiB`), so a file under another name is found and another quant of the
same model is not. It hashes each file of `models/` (links followed) and each `*.gguf` in the
directories of `EVAL_MODELS_DIRS` (colon-separated, default `/scratch/davros/models`; set and
empty, `models/` only) once, and skips a fixture whose model is not there. It exits 1 when a
fixture fails and 2 when every fixture was skipped, so a run that checked nothing does not pass.
`EVAL_THREADS` sets `--threads` (4). `--eval-vectors` itself warns when the model file's head
hash is not the fixture's.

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
  template; a `messages` case through the model's chat template, as `/v1/chat/completions`, or
  for a GGUF without one in the server's built-in format: chatml unless the vocabulary has
  Llama 3's or Mistral's markers, as llama-server falls back) and
  must produce the prompt ids llama.cpp produced. `DIFF@i` names the first differing index, a
  line after the table gives both ids there, and the case is failed without its logits being
  compared (they would be scored on llama.cpp's ids, so a prompt davros renders otherwise would
  pass unseen). A template that calls `strftime_now()` (Llama 3.2, Granite 3.3, SmolLM3,
  gpt-oss) writes the day into the prompt; it renders the fixture's `now`, the day llama.cpp
  rendered ("chat template date: ..." in the header). A fixture without `now` renders today,
  with a warning when the template reads the clock.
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

The exit status is 0 when the run is within the fixture's `limits` (below), 1 otherwise, 130
after Ctrl-C.

### What the numbers mean

Two engines computing the same model in different orders do not agree to the bit. Q8_0 and
K-quant weights use integer dot products with activations quantized per block in both engines,
but each engine quantizes the activations its own way and sums in its own order, so a mean KL of
a few thousandths and a top-1 that flips on near ties (margins below about 0.2 nats) are what
two correct engines show. Drift in a kernel, a RoPE variant, a template or a tokenizer shows up
as a mean KL an order of magnitude higher, a top-1 flip at a wide margin, or `DIFF` in the
tokens column. Set the limits a fixture carries from what a known-good build measures, with room
for the rounding above (the defaults are mean 0.01, max 0.1, top-1 90%).

How far apart two correct builds are depends on the model, so each fixture records a noise floor
next to its limits: llama.cpp against itself, the same build run with and without `--no-repack`
(which changes how its CPU kernels lay out and sum the weights). The fixtures here were written
with `--no-repack` and their limits are three times that floor, with the defaults above as the
lowest, rounded up to two digits:

| Model | noise floor mean / max KL | limits mean / max |
|---|---|---|
| SmolLM2-135M/1.7B | 0 (no Q8_0 repack on x86) | 0.01 / 0.15, from the host spread (below) |
| Llama-3.2-1B, Mistral-7B Q4_K_M, Qwen2.5-1.5B, Qwen3-0.6B, Gemma-2-2B | - | 0.01 / 0.1 |
| Qwen2.5-0.5B-Instruct Q4_0 | 0.0018 / 0.146 | 0.01 / 0.44 |
| Gemma-3-1B-it Q8_0 | 0 / 0 | 0.01 / 0.1 |
| Mamba-130M F16 (no chat template: chat cases in llama-server's chatml) | - | 0.01 / 0.1 |
| Phi-3.5-mini-instruct Q4_K_M | 0.0021 / 0.044 | 0.01 / 0.14 |
| Phi-4-mini-instruct Q4_K_M | 0.0039 / 0.092 | 0.012 / 0.28 |
| TinyMixtral-4x248M Q4_K_M | - | 0.03 / 0.6 (top-1 80%) |
| DeepSeek-V2-Lite-Chat Q4_K_S | 0.0132 / 1.015 | 0.04 / 3.1 |
| GPT-OSS-20B MXFP4 | 0.0066 / 0.166 | 0.02 / 0.5 |
| Qwen3-30B-A3B Q4_K_M | 0.0093 / 0.469 | 0.028 / 1.41 |
| Gemma-4-26B-A4B-it UD-Q4_K_M (6 cases, `enable_thinking` false; 75 of 141 rows, below) | 0.0017 / 0.038 on the kept rows | 0.01 / 0.12 |
| Gemma-3n-E2B-it Q8_0 (6 cases; llama.cpp with the reference's std over n, below; floor from an F32 KV cache without flash attention: no Q8_0 repack on x86) | 0.0017 / 0.030 | 0.01 / 0.1 without the 2 largest rows |
| Phi-2, SmolLM3-3B, Qwen3.5-0.8B, StarCoder2-3B, OLMo-2-1B, Gemma-1.1-2B, Falcon-7B, Granite-3.3-2B, Granite-4.0-H-Micro, Falcon-H1-0.5B (Q8_0) | 0 (no Q8_0 repack on x86) | 0.01 / 0.1 |

(`-`: the fixture predates the noise-floor field.) What davros measures against each, and the
one that failed with gcc at an older base (Qwen3-30B-A3B), is in
`docs/reports/eval-2026-11-29.md`.

Mixture-of-experts models show the widest floors: their routers sit on near ties, and an expert
flip moves a row's KL by tenths. TinyMixtral-4x248M's top-2 choice has margins of 7e-4 in
probability at its worst rows (2e-3 to 1.5e-2 elsewhere); Qwen3-30B-A3B's top-8 of 128 has
margins of 2e-6 in some layer at the row where davros is furthest away (`unicode`, position 26:
davros picks token 137639, which both llama.cpp builds rank second). Such a row says little
about one engine against another; what the check catches is a mean or a top-1 share that moves.
Qwen3-30B-A3B passes on every host through both of davros's expert paths (the fused executor
and `DAVROS_MOE_FUSED=0`); they differ by the rounding of the hidden activations before a Q6_K
down projection (the report has the per-layer comparison). Rounding the embedding row through
BF16 alone moves its largest KL by 0.37, and a gcc build of one older tree, whose first layer
differs from the clang build's by one rounding, moved the two `unicode` rows at positions 26 and
27 from 0.68 to 1.50, past the 1.41 limit, while every other row stayed within 0.37. So the
fixture sets `outliers` to 2, as Gemma-3n-E2B's does; a skipped top-k renormalization still
fails it (0.54 mean, 10.4 max without the two).

Gemma-4-26B-A4B is the one model where llama.cpp disagrees with itself on many rows: over all
141 rows its builds are 0.12 to 0.24 mean KL apart (with and without `--no-repack`, on a newer
commit, with an F32 KV cache and no flash attention) and agree on the top token at 111 to 116
of 130, on the Q8_0 file as on the Q4_K_M. davros sits at 0.24 mean against each of them, about
twice their spread, with a median row near 0.001. Limits set from that floor would pass a
regression that doubled davros's mean, so the fixture keeps only the 75 rows where llama.cpp
7d7f028 (with and without `--no-repack`) and 7258196bf3 (`--no-repack`, repack, F32 KV) give
the same top token and are within 0.05 KL of the fixture both ways (the fixture's `note`).
There the floor is 0.0017 mean and 0.038 max, and davros measures 0.002 to 0.004 mean and 0.06
to 0.09 max against the three references. The dropped rows are near ties, which the fixture no
longer checks; the semantics are checked on small random checkpoints of the same layout, where
davros, llama.cpp and transformers fp32 agree to 1e-6.

Gemma-3n-E2B-it's fixture comes from llama.cpp with one line changed: its gaussian top-k divides the
variance by n - 1, where Google's reference and transformers divide by n, and davros follows the
reference. Stock llama.cpp is 0.0034 mean KL (max 0.25) from the patched build; davros is 0.0016 from
the patched build and 0.0031 from stock. Those gaps are Q8_0 rounding on a few near-tie rows, not
accuracy: over 40 chunks of 512 tokens against transformers fp32, davros with n and with n - 1 sit
at 0.0034 and 0.0033 mean KL (difference 0.0001 +- 0.0003), and stock and patched llama.cpp at
0.0039 and 0.0032. On rows like the fixture's, a rounding-only change fails `max_kl` 0.1 about one
run in five: a 142-row sample's largest KL has a median of 0.037 but a 99th percentile of 2 to 4.5,
because about 0.2% of rows are near ties that flip. No `max_kl` separates that from a regression,
so the fixture sets `outliers` to 2: its mean and max checks leave out the two rows of largest KL.
Drawn as the fixture is (six runs of 24 rows from those 40 chunks, 50,000 draws), that fails a
rounding-only change 0.06% to 0.6% of the time (davros against the patched llama.cpp 0.12%, stock
against patched 0.06%, either llama.cpp against transformers 0.5% to 0.6%), against 17% to 25% with
none left out, and it still fails the planted bugs (each moves every row, not two).

Each case passes when its largest KL is within `max_kl`, and its own mean within the case's
`mean_kl` when it has one; the run passes when, over all cases, the mean KL, the largest KL and
the top-1 share are within the limits. A short case's mean and top-1 share over a few dozen rows
move with a single near tie, so they are printed but not checked. A fixture with `outliers` in its
limits (Gemma-3n-E2B-it's, above) checks each mean and largest KL without that many rows of largest
KL, in each case and over all; the table prints every row, and a line after it gives the numbers
checked.

The `recall` case (a 3.6k-token keeper's log that ends by reading back a list from its start, a
row every 4 positions: 919 rows) is long enough for its mean to be checked, and has to be: a
small RoPE error grows with the position and never moves one row past what correct builds
reach. On SmolLM2-1.7B, a RoPE base 5% high gives a recall mean of 0.0022 against 0.0010 to
0.0011 for correct builds on four hosts, while its largest row (0.22) stays near the hosts'
largest (0.09). The reference host matters as well: llama.cpp's own CPU build on an AVX-512 host
and on an AVX2 one gives SmolLM2-135M rows a mean KL of 0.0017 apart, as far as davros is, so
the SmolLM2 fixtures come from one host (arnold, AVX2) and are regenerated there. The SmolLM2 fixtures' limits come from davros's own spread over the hosts the
matrix runs on, recorded in each fixture as `host_spread` (llama.cpp's repack floor is 0 for
Q8_0 on x86: it does not repack Q8_0 there):

| SmolLM2 Q8_0 | hosts: mean / largest KL / top-1 | recall mean, hosts | limits: mean / max / top-1; recall mean |
|---|---|---|---|
| 135M | 0.00179-0.00193 / 0.057-0.093 / 96.3-96.7% | 0.00165-0.00184 | 0.01 / 0.15 / 94%; 0.0025 |
| 1.7B | 0.00103-0.00113 / 0.013-0.085 / 97.6-98.3% | 0.00104-0.00107 | 0.01 / 0.15 / 95%; 0.0015 |

They catch the review's three plants and pass the harmless one: the RMSNorm scale 1 ulp high
passes (recall 0.00178-0.00184 and 0.00104-0.00108; its largest row reaches 0.110 on floki,
which is why `max_kl` is 0.15 and not 0.1), RoPE base 10000 fails everything (mean 0.99 and
1.90), and RoPE base 5% high fails the recall mean (0.00337-0.00396 and 0.00210-0.00219) and the
largest KL (0.20 to 1.07). Each way the margin to the recall limit is 1.35x or more on every
host. docs/reports/eval-2026-11-29.md has the per-host table.

Run the reference and davros with the same context size: Phi-3 and Phi-4 (LongRoPE) switch to
their long RoPE factors once the context passes `rope.scaling.original_context_length` (4096),
and llama.cpp picks them by its `-c`. A fixture records the reference's (`ctx`, 2048 here);
`tests/check_eval.sh` passes it as `--ctx-size`, and `--eval-vectors` warns when they differ. Run
at its default context (37877 tokens on floki), Phi-3.5's mean KL is 0.056 instead of 0.0030.

The reference runs on llama.cpp's CPU backend with `--no-repack`. Its default (repacked Q4_0 and
Q4_K weights in interleaved blocks) sums in another order, and on Qwen2.5-0.5B Q4_0 that alone
moves the `chat` case's position 32 from 872 to 198: the Vulkan build and the `--no-repack` CPU
build both say 872, as davros does.

### Fixtures

`tests/eval/<model>.json`, one per model file, written by `tools/eval_vectors.py` from the
cases in `tests/eval/cases.json` (texts written for this repo: a fact, code, non-ASCII text,
numbers, two chats, a 370-token passage and the 3.6k-token recall log). Each case stores the
prompt's ids, llama.cpp's greedy continuation, and llama.cpp's top-k log-probabilities after
every `every`-th prompt position and after each generated token; a fixture with the recall case
is about 215 KB, about 30 KB without it.

```sh
python3 tools/eval_vectors.py --llama-server /path/to/llama-server \
    --model models/smollm2-q8_0.gguf --threads 6 --server-arg=--device --server-arg=none \
    --server-arg=--no-repack        # writes tests/eval/smollm2-135m-instruct-q8_0.json
```

`--template-kwargs '{"enable_thinking": false}'` sends those `chat_template_kwargs` with the chat
cases, for a model whose template default differs from llama-server's: Qwen3.5's template turns
thinking on only when `enable_thinking` is defined and true, as transformers, vLLM and davros
render it, while llama-server sets it true. The fixture's `reference` records the kwargs.

The script starts `llama-server` (CPU), tokenizes each case with `/tokenize` (chat cases are
rendered by `/apply-template` first, and the count is checked against `/v1/chat/completions`'
`prompt_tokens`), and reads each prompt row from a one-token `/completion` with `n_probs`, which
llama.cpp computes as the softmax of the raw logits before sampling. `llama-server` cannot be
given a day for `strftime_now()`, so the script runs it with `TZ=UTC`, writes that day as `now`,
and stops if the UTC day changes during the run. It asks for every prefix,
each one token longer than the last, and keeps every `every`-th row: llama-server's prompt cache
then extends one token a request, and a row does not depend on `every` (extending by 4 tokens a
request moved SmolLM2-135M's rows past position 256 by a mean KL of 0.0017, as far as davros is
from llama.cpp). `llama-server` reports no
probabilities for a token whose text ends inside a UTF-8 character (the first byte token of a
CJK character); such rows are left out.

The format (`"format": "davros-logprob-vectors/1"`):

| Key | Meaning |
|---|---|
| `family`, `model`, `model_sha256_16MiB` | GGUF architecture, the model file's name, SHA-256 of its first 16 MiB |
| `reference` | the engine and build the vectors came from |
| `vocab`, `ctx`, `top_k` | the vocabulary size (a model with another is refused), the reference's context size, the alternatives per row |
| `now` | optional: the day (`YYYY-MM-DD`, UTC) the reference's chat template rendered with `strftime_now()`; `--eval-vectors` renders that day |
| `limits` | `mean_kl`, `max_kl`, `top1` (share of rows); optional `outliers` (0 to 7), the rows of largest KL the mean and max checks leave out |
| `note` | optional: why the fixture leaves cases out or renders them differently |
| `noise_floor` | optional: `mean_kl`, `max_kl`, `top1` between two reference builds, and which (`between`) |
| `host_spread` | optional: what davros measured against the fixture on each host (`hosts`: mean, largest KL, top-1 share, and the long case's mean), and on the planted bugs (`plants`) |
| `cases[]` | `name`; `text` or `messages`; `prompt_tokens` (how many of `tokens` are the prompt); `tokens`; `rows`; optional `mean_kl`, the case's own mean limit |
| `rows[]` | `[pos, id0, lp0, id1, lp1, ...]`: the distribution of the token after `tokens[0..pos]`, most likely first |

Each new model family gets a fixture when it lands (ROADMAP 1.8).

## Question sets

### Running

```sh
python3 tools/eval_sets.py --set mmlu-100 --set gsm8k-100 --model models/smollm2-1.7b-q8_0.gguf \
    --davros ./davros --llama /path/to/llama-server --llama-arg=--device --llama-arg=none \
    --out /scratch/eval-sets --threads 8 --cpus 0-7 --parallel 4
python3 tools/eval_sets.py --set mmlu-100 --server http://127.0.0.1:8080 --out /scratch/eval-sets
python3 tools/eval_sets.py --regrade /scratch/eval-sets/davros-gsm8k-100.jsonl
```

With `--davros` and `--llama` the script starts each server in turn on the model (pinned with
`taskset` to `--cpus`, `--parallel` slots of `--ctx` tokens, the same for both) and stops it
afterwards; with `--server` it asks one that is already running. Every question goes to
`/v1/chat/completions` with the model's chat template, temperature 0 and seed 0, `--parallel`
at a time. `<out>/<engine>-<set>.jsonl` holds one line per question (the answer, what the grader
took from it, the reference, right or wrong, the finish reason, tokens and seconds) and a
summary line; `<out>/summary.md` tabulates every trace in the directory, so runs of one engine
at a time add up to one table. `--regrade` scores a trace again with the current grader. `--compare A B` puts two traces of
one set side by side: both scores, the answers with the same text, the questions only one engine
got right and the exact McNemar p-value of that difference (the report's numbers come from it).
`make test` runs `tools/test_eval_sets.py`, the graders' tests.

### Sets

`tests/eval/sets/` (sources, licences and how each subset was drawn: its `README.md`;
`tools/make_eval_sets.py` draws them again from the public files):

| Set | Questions | Prompt | Graded by | Answer budget |
|---|---|---|---|---|
| `mmlu-100` | MMLU test, one from each of the 57 subjects and 43 more | the question and its four choices, "reply with the letter ... as `Answer: X`" | the letter opening the first line (`Answer: X`, `(X)`, `X.`, a lone `X`; not a sentence's first word, "A good ..."), else the first "answer is X"; anything else is wrong and counted as unparsed | 16 tokens |
| `gsm8k-100` | GSM8K test | the problem, "work it out step by step, then ... `#### <number>`" | the number after the last `####` (a `$` before it allowed), else the last number in the answer | 384 tokens |

Both sources are MIT-licensed, so the subsets and their notices are in the repository.

### Reading a result

A score on 100 questions moves by several points between two correct engines: greedy decoding
picks the top token, and two engines that round differently pick differently at near ties (the
logprob vectors above count them), after which the rest of a long answer differs. On
SmolLM2-1.7B-Instruct Q8_0 davros and llama.cpp wrote the same MMLU answer text for 95 of 100
questions and the same letter for 99, but the same GSM8K text for only 33, where the answers run
to a few hundred tokens; their GSM8K scores differ by 4 (51 against 47), with 9 questions only
davros got right and 5 only llama.cpp did (exact McNemar test p = 0.42: no difference). Compare
two engines by the questions they disagree on, not by the scores alone. The report
`docs/reports/eval-2026-11-29.md` has the measured tables.

## Context-frontier sweep

```sh
python3 tools/frontier.py --model models/qwen2.5-7b-q8_0.gguf --davros ./davros \
    --llama /path/to/llama-server --llama-arg=--device --llama-arg=none \
    --out /scratch/frontier --max-ctx 32768 --start 1024 --threads 6 --cpus 0,2,4,6,8,10
```

One generated document (numbered log entries, the same text for every engine, a code word in
its first sentence) grows through one server slot: at each frontier (`--start`, then times
`--mul`, default 2, or plus `--step`, up to the largest the context leaves room for) the request
is the document's first `frontier` tokens, as token ids from the server's own `/tokenize`, sent
to `/v1/completions` (no chat template). The server's prompt cache holds the previous frontier,
so only the added interval is prefilled. Each frontier writes one CSV row (`<out>/<engine>.csv`):

| Column | Meaning |
|---|---|
| `frontier`, `added_tokens`, `cached_tokens` | the context length, the tokens prefilled for it, the tokens reused (the server's `timings`: `prompt_n`, `cache_n`) |
| `prefill_ms`, `prefill_tok_s` | the added interval's prefill time and rate (`prompt_ms`) |
| `decode_tokens`, `decode_ms`, `decode_tok_s` | `--decode` greedy tokens after the context (`ignore_eos`; `predicted_n`, `predicted_ms`) |
| `probe_answer`, `probe_ok` | a second request, the context then "Question: What is the code word given at the very start of this document?", 16 greedy tokens; ok when they contain the code word |

`<out>/frontier.md` puts the engines side by side. Both servers run their defaults for one
request at a time (davros without `--parallel`, llama-server `-np 1`) with a context of
`--max-ctx`, pinned to `--cpus`; a warm-up request on other text goes first.

A long context takes hours on a CPU (Qwen2.5-7B Q8_0 on 6 cores: 16 to 24k tokens is 9 minutes of
prefill for llama.cpp), so a sweep can run in parts: `--only 8192,16384`, then `--only 24576`,
then `--only max`, each with the same `--state-dir DIR`. After each frontier the context is saved
there (davros `--kv-disk-dir DIR/davros`, llama-server's slot through `--slot-save-path
DIR/llama`), and the next part starts from it, so its first frontier is an interval too
(`cached_tokens` says so). A part without a state dir prefills its first frontier from 0.

## KL divergence

```sh
make build/tools/kl_divergence CUDA=1     # CUDA=1 also builds build/davros-cuda.so
build/tools/kl_divergence models/llama-3.2-1b-f16.gguf --device cpu --ctx 512 --chunks 40 \
    --text wiki.test.raw --save base-cpu.bin
DAVROS_BACKEND_PATH=$PWD/build build/tools/kl_divergence models/llama-3.2-1b-f16.gguf \
    --device cuda --ctx 512 --chunks 40 --rows 512 --base base-cpu.bin --kl-out cuda.kl
```

The first run writes a base: the text's tokens, cut into chunks of `--ctx` tokens, run on one
backend, and the second half of each chunk's log-probabilities kept, in the format of
`llama-perplexity --kl-divergence-base`. The second scores another backend against it and
prints what `llama-perplexity --kl-divergence` prints: both perplexities, the mean KL divergence
with its error, its median, 99th percentile and maximum, and how often the top tokens agree.
`--rows` is the step size, so a base taken in one-row steps against a run in 512-row steps
compares the decode and prompt paths. Without it the CPU and `--device host` step a whole chunk
(`--ctx` rows) and a device module 512 rows, the server's step on a GPU, so a long `--ctx`
needs no more device memory for scratch and logits than the server does. The two programs read each other's files: llama.cpp's
`--kl-divergence --kl-divergence-base base-cpu.bin` scores llama.cpp against davros's CPU, and
davros's `--base` takes a base llama.cpp wrote (its tokens come with it).

`--kl-out` writes each scored row's KL. `tools/kl_bootstrap.py A.kl B.kl` compares two runs
scored against one base: a paired bootstrap over whole chunks gives the mean of B - A and its
95% interval, which says whether B is worse than A beyond the noise.
