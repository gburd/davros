| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 32.4 | 0.25 | 755 / 764 | 24.6 / 31.7 | 32.0 / 34.7 | 11275 | gpu 99%, cpu 0.0 cores, gpu-busy 99%, cpu0 0%, gpu0 thread 2%, idle-w/work 0.0%, gap 0.48 ms, drafts kept 57%, draft tokens 23% |
| davros-cuda | 16 | 32/32 | 118.4 | 0.93 | 1472 / 10079 | 121.4 / 124.7 | 68.1 / 298.0 | 11275 | gpu 98%, cpu 0.1 cores, gpu-busy 99%, cpu0 0%, gpu0 thread 2%, idle-w/work 0.0%, gap 1.51 ms, drafts kept 94%, draft tokens 2% |
