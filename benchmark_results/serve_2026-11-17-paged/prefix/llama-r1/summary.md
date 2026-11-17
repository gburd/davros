| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| llama | 4 | 32/32 | 37.2 | 0.29 | 1561 / 7177 | 92.0 / 115.7 | 81.2 / 85.8 | 20718 | cpu 15.7 cores |
| llama | 16 | 30/32 | 37.3 | 0.29 | 8825 / 17156 | 346.6 / 393.0 | 283.2 / 2996.7 | 21942 | cpu 15.5 cores |
