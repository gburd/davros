| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 16 | 32/32 | 119.4 | 0.93 | 1462 / 9945 | 120.0 / 123.8 | 67.3 / 296.0 | 11275 | gpu 99%, cpu 0.1 cores, gpu-busy 99%, cpu0 0%, gpu0 thread 2%, idle-w/work 0.0%, gap 1.07 ms, drafts kept 84%, draft tokens 2% |
