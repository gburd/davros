| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 16 | 32/32 | 119.2 | 0.93 | 1468 / 9941 | 120.1 / 124.2 | 67.3 / 297.3 | 11276 | gpu 99%, cpu 0.1 cores, gpu-busy 99%, cpu0 0%, gpu0 thread 2%, idle-w/work 0.0%, gap 1.07 ms, drafts kept 92%, draft tokens 2% |
