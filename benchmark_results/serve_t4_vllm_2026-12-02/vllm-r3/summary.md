| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| vllm | 1 | 32/32 | 54.4 | 0.42 | 117 / 119 | 17.6 / 17.7 | 17.6 / 18.3 | 32 | gpu 100%, cpu 0.0 cores |
| vllm | 4 | 32/32 | 135.4 | 1.06 | 426 / 435 | 26.4 / 28.7 | 26.4 / 27.9 | 32 | gpu 100%, cpu 0.0 cores |
| vllm | 16 | 32/32 | 226.1 | 1.77 | 1126 / 1707 | 61.5 / 69.0 | 58.7 / 370.4 | 32 | gpu 99%, cpu 0.0 cores |
