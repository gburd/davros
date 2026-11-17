| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| llama | 4 | 32/32 | 37.6 | 0.29 | 1554 / 7110 | 90.9 / 114.5 | 79.9 / 83.6 | 20718 | cpu 15.7 cores |
| llama | 16 | 31/32 | 38.1 | 0.30 | 8718 / 16986 | 349.0 / 388.7 | 278.9 / 2976.1 | 21942 | cpu 15.5 cores |
