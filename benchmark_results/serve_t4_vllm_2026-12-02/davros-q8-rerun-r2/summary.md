| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 101.9 | 0.80 | 122 / 139 | 9.2 / 9.3 | 9.2 / 10.4 | 2598 | gpu 96%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 5%, idle-w/work 0.0%, gap 0.38 ms, drafts kept 16%, draft tokens 5% |
| davros-cuda | 4 | 32/32 | 265.8 | 2.08 | 206 / 458 | 13.5 / 13.9 | 11.8 / 56.2 | 2630 | gpu 95%, cpu 0.2 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.0%, gap 0.80 ms, drafts kept 3%, draft tokens 0% |
| davros-cuda | 16 | 32/32 | 415.7 | 3.25 | 305 / 1939 | 34.6 / 35.5 | 27.2 / 62.6 | 2640 | gpu 94%, cpu 0.2 cores, gpu-busy 93%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.0%, gap 2.05 ms, drafts kept 24%, draft tokens 1% |
