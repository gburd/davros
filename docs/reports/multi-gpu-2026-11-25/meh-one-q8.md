| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 1 | 32/32 | 26.0 | 0.20 | 1098 / 1202 | 29.9 / 30.2 | 29.8 / 30.6 | 2304 | cpu 0.0 cores, gpu-busy 97%, cpu0 0%, gpu0 thread 2%, idle-w/work 0.0%, gap 1.14 ms, drafts kept 7%, draft tokens 0% |
| davros | 16 | 32/32 | 42.4 | 0.33 | 2749 / 18108 | 342.6 / 347.5 | 283.6 / 561.4 | 2304 | cpu 0.1 cores, gpu-busy 99%, cpu0 0%, gpu0 thread 1%, idle-w/work 0.0%, gap 3.59 ms, drafts kept 30%, draft tokens 0% |
