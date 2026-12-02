| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| vllm | 1 | 32/32 | 54.4 | 0.43 | 117 / 120 | 17.6 / 17.7 | 17.6 / 18.3 | 32 | gpu 100%, cpu 0.0 cores |
| vllm | 4 | 32/32 | 135.4 | 1.06 | 424 / 433 | 26.4 / 28.7 | 26.4 / 27.9 | 32 | gpu 99%, cpu 0.0 cores |
| vllm | 16 | 32/32 | 225.8 | 1.76 | 1131 / 1710 | 61.5 / 69.1 | 58.8 / 369.2 | 32 | gpu 100%, cpu 0.0 cores |
