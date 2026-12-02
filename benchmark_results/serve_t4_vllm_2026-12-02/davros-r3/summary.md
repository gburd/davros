| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 100.1 | 0.78 | 122 / 131 | 9.3 / 9.6 | 9.3 / 10.6 | 2602 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.1%, gap 0.50 ms, drafts kept 16%, draft tokens 4% |
| davros-cuda | 4 | 32/32 | 262.6 | 2.05 | 185 / 458 | 13.9 / 14.2 | 12.0 / 56.3 | 2640 | gpu 93%, cpu 0.2 cores, gpu-busy 93%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.1%, gap 0.94 ms, drafts kept 14%, draft tokens 0% |
| davros-cuda | 16 | 32/32 | 414.4 | 3.24 | 303 / 1925 | 34.6 / 35.7 | 27.5 / 63.3 | 2648 | gpu 92%, cpu 0.3 cores, gpu-busy 91%, cpu0 0%, gpu0 thread 9%, idle-w/work 0.0%, gap 3.01 ms, drafts kept 32%, draft tokens 1% |
