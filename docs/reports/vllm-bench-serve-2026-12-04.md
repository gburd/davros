# `vllm bench serve` against davros; client percentiles against the server's histograms (2026-12-04)

Rows 3-01 (ROADMAP 3.0: "a run of the full `vllm bench serve` CLI") and 2-02 (ROADMAP 2.4: "the
check that `vllm bench serve` percentiles match the histograms within one bucket on a quiet
host"). Row 3-02 (ROADMAP 3.0b: the A/A noise floor of `tools/bench_serve.py`) is the last section.

## Setup

- Host: meh (tailnet), Xeon E5-2697 v2 (12 cores / 24 threads, AVX, no AVX2), 125 GiB, Linux
  6.18.65, otherwise idle (load average 1.0 before the run).
- davros: wip/w8-api8c 93158175 (origin/master 587f1f40 plus this branch's 3-20, 3-45, 3-32,
  3-51 and 3-23 commits), `make release CC=gcc`.
- Server: `taskset -c 0-7 ./davros --model smollm2-q8_0.gguf --threads 8 --server --parallel 4
  --ctx-size 2048 --metrics` (SmolLM2-135M-Instruct Q8_0, bartowski).
- Client: vLLM 0.34.0, CPU wheel (`uv pip install --extra-index-url
  https://download.pytorch.org/whl/cpu vllm`, `VLLM_TARGET_DEVICE=cpu`), pinned to CPUs 12-23:

      vllm bench serve --backend openai|openai-chat --base-url http://127.0.0.1:8896
          --endpoint /v1/completions|/v1/chat/completions --model <id>
          --tokenizer HuggingFaceTB/SmolLM2-135M-Instruct --dataset-name random
          --random-input-len 128 --random-output-len 64 --ignore-eos --num-prompts 200
          --max-concurrency 4 --seed 7 --percentile-metrics ttft,tpot,itl,e2el
          --metric-percentiles 50,90,99

- `/metrics` was scraped before and after each run; the histograms below are the difference, so
  each holds exactly that run's 200 requests (davros_time_to_first_token_seconds_count 1 -> 201
  and 201 -> 401).

## 3-01: the full CLI, both backends

| backend | requests | failed | output tok/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | E2E p50 / p99 ms |
|---|---|---|---|---|---|---|---|
| openai (`/v1/completions`) | 200 | 0 | 35.8 | 2119 / 3379 | 81.3 / 108.1 | 49.4 / 1078 | 7302 / 8094 |
| openai-chat (`/v1/chat/completions`) | 200 | 0 | 32.4 | 2777 / 3441 | 81.0 / 101.1 | 51.9 / 1079 | 8200 / 8831 |

Both backends ran 200 requests with 0 failures, which is ROADMAP 3.0's "done when". The numbers
describe a 135M model on a 2013 Xeon with 8 threads and are not a performance claim; the ITL p99
of about 1.08 s is the decode rows waiting while a new request's 128-token prompt is prefilled in
the same step.

## 2-02: client percentiles against the server's histograms

`hist_vs_vllm.py` (in [vllm-bench-serve-2026-12-04/](vllm-bench-serve-2026-12-04/)) finds, for each
client percentile, the histogram bucket the server's own counts put that percentile in and the
bucket the client's value falls in. Every one of the 24 (4 metrics x 3 percentiles x 2 backends)
is in the same bucket, so "within one bucket" holds with room to spare:

| metric (server histogram) | p50 | p90 | p99 |
|---|---|---|---|
| TTFT (`davros_time_to_first_token_seconds`) | same bucket (both) | same | same |
| ITL (`davros_inter_token_latency_seconds`) | same | same | same |
| TPOT (`davros_request_time_per_output_token_seconds`) | same | same | same |
| E2E (`davros_e2e_request_latency_seconds`) | same | same | same |

Per backend, the buckets were (seconds; client value in ms): openai TTFT p50 2119 in (1, 2.5],
p90 3211 and p99 3379 in (2.5, 5]; ITL p50 49.4 in (0.025, 0.05], p90 63.6 in (0.05, 0.075],
p99 1078 in (1, 2.5]; TPOT p50 81.3 in (0.075, 0.1], p90 101.8 and p99 108.1 in (0.1, 0.15];
E2E all in (5, 10]. openai-chat: TTFT all in (2.5, 5]; ITL p50 and p90 in (0.05, 0.075], p99 in
(1, 2.5]; TPOT p50 and p90 in (0.075, 0.1], p99 in (0.1, 0.15]; E2E all in (5, 10].

A bucket is coarse (TTFT's (2.5, 5] spans a factor of two), so this shows the server measures
the same quantities as the client, not that they agree to the millisecond.

## 3-02: the A/A noise floor of tools/bench_serve.py

The same binary as two servers, `davros#a` and `davros#b` (`--server kind#tag:binary`, added for
this run), each started fresh per round, 6 rounds interleaved (a, b, then b, a), at concurrency 1
and 4, 32 requests of 128 random-word tokens in and 128 out per level and round, server pinned
to CPUs 0-7 with `--threads 8 --parallel 4`, client on the rest:

    bench_serve.py --vllm <vllm site-packages> --model smollm2-q8_0.gguf --out aa
        --server davros#a:./davros --server davros#b:./davros --cpus 0-7 --threads 8
        --parallel 4 --concurrency 1,4 --requests 32 --input-len 128 --output-len 128 --rounds 6

| level | a: output tok/s | b: output tok/s | a - b | spread of the 12 rounds | coefficient of variation |
|---|---|---|---|---|---|
| c1 | 38.4 ± 1.9 | 37.8 ± 1.8 | +0.6 (+1.6%) | 14.3% (max - min over mean) | 4.7% |
| c4 | 47.7 ± 1.3 | 46.7 ± 1.4 | +1.0 (+2.1%) | 9.6% | 3.0% |

TTFT p50 (mean of the rounds' medians): c1 1120 against 1127 ms (0.6%), c4 2660 against 2807 ms
(5.2%), with a coefficient of variation of 4.9% and 6.1%. All 768 requests completed.

On this host and setup, a difference between two servers of under about 2% in mean output tok/s,
or under about 5% in median TTFT, over 6 rounds is inside the noise; a single round can differ
by 14%. Compare engines with at least this many rounds, interleaved, and report the spread.
Data: aa-summary.md, aa-results.json and aa-meta.json in the data directory.

## Data

[vllm-bench-serve-2026-12-04/](vllm-bench-serve-2026-12-04/): openai.json and openai-chat.json
(vLLM's saved results), metrics-before-*.txt and metrics-after-*.txt (`/metrics` around each
run), and hist_vs_vllm.py (`python3 hist_vs_vllm.py openai.json metrics-before-openai.txt
metrics-after-openai.txt`; exit 0 when every percentile is within one bucket).
