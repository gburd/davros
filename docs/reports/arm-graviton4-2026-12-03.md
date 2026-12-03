# davros on a Graviton4 against llama.cpp, 2026-12-03

This report covers one host: an EC2 c8g.4xlarge (16 Graviton4 cores). It is half the size of
the c7i.8xlarge that ROADMAP's benchmark hosts table uses for the server-CPU class, so its
numbers are a reference for ARM and do not compare with the c7i's. The table's c7a (AMD) and a
c8g.8xlarge of the c7i's size were not run. The run was made while the i8mm prompt tiles
(ROADMAP 4.1) were measured.

| | |
|---|---|
| Host | EC2 `c8g.4xlarge` (hound, us-east-2a): 16 Neoverse V2 cores (asimddp, i8mm, bf16, SVE2 at 128 bits), 32 GB, Ubuntu 24.04, kernel 7.0.0-1018-aws, gcc 13.3, THP off |
| davros | wip/w8-cpuk at the i8mm commit (a534b565, 297b8765 after the rebase), `make release CC=gcc` (i8mm tiles in use) |
| llama.cpp | `7d7f028`, `GGML_NATIVE=ON` |
| Model | SmolLM2-1.7B-Instruct Q8_0 (bartowski), Qwen2.5-0.5B-Instruct Q4_0 (Qwen) |

## Prompt processing and decode (bench_pp and llama-bench, one round)

| model | threads | davros pp512 | llama.cpp pp512 | davros tg | llama.cpp tg |
|---|---|---|---|---|---|
| SmolLM2-1.7B Q8_0 | 8 | 267.7 | 242.8 | 68.2 (tg64) | 81.6 |
| SmolLM2-1.7B Q8_0 | 16 | 438.2 | - | 99.5 | 126.0 |
| Qwen2.5-0.5B Q4_0 | 8 | 907.3 | 658.9 | 192.9 | 280.2 |
| Qwen2.5-0.5B Q4_0 | 16 | 1424.9 | - | 221.1 | 371.8 |

Prompt processing is ahead of llama.cpp for both types. Single-request decode trails by 15-40%,
and the gap grows with the thread count. A profile of the 0.5B model's decode at 8 threads puts
61% in the Q4_0 row dot (`q8a_task`) and 28% in the thread pool's workers waiting between
matrices; I have not measured how much of the gap each accounts for.

## Serving (bench_serve, SmolLM2-1.7B Q8_0, 512 in / 128 out, 16 slots, 2 rounds)

Each server on cpus 0-11 with 12 threads, the client on 12-15, servers interleaved. Output
tokens/s at concurrency 1 / 4 / 16; TTFT and TPOT p50.

| engine | c1 | c4 | c16 | TTFT c4 | TPOT c4 | TTFT c16 | peak RSS c16 |
|---|---|---|---|---|---|---|---|
| davros | 37.1 | 52.0 | 54.5 | 2.41 s | 58.4 ms | 4.24 s | 6164 MiB |
| llama.cpp | 37.8 | 53.4 | 56.1 | 7.08 s | 19.7 ms | 13.26 s | 17926 MiB |

Throughput is within 3% of llama.cpp at every level. davros starts prompts sooner (TTFT at c4
is a third of llama.cpp's) and so spends more time per output token, as on wixa
([cpu-prefill-2026-11-29](cpu-prefill-2026-11-29.md)); llama.cpp holds a waiting prompt back
until the decoding rows finish. davros's peak RSS is a third of llama.cpp's.

## Reproducing

`tools/bench_serve.py --vllm <vllm checkout> --model smollm2-1.7b-q8_0.gguf --server davros:<davros>
--server llama:<llama-server> --cpus 0-11 --threads 12 --parallel 16 --ctx 2048 --concurrency
1,4,16 --requests 32 --input-len 512 --output-len 128 --rounds 2`, the client pinned to cpus
12-15. Prompt numbers: `build/tools/bench_pp <model> --pp 512 --tg 128 --threads 8 --chunk 512`
on cpus 0-7 and `llama-bench -p 512 -n 128 -t 8` on the same cpus.
