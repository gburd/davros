| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 100.7 | 0.79 | 121 / 129 | 9.3 / 9.9 | 9.3 / 11.4 | 2602 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.1%, gap 0.51 ms, drafts kept 10%, draft tokens 6% |
| davros-cuda | 4 | 32/32 | 265.4 | 2.07 | 183 / 459 | 13.8 / 14.4 | 12.0 / 55.7 | 2630 | gpu 92%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 9%, idle-w/work 0.1%, gap 1.04 ms, drafts kept 49%, draft tokens 3% |
| davros-cuda | 16 | 32/32 | 415.1 | 3.24 | 302 / 1927 | 34.5 / 35.6 | 27.4 / 62.2 | 2640 | gpu 92%, cpu 0.3 cores, gpu-busy 92%, cpu0 0%, gpu0 thread 9%, idle-w/work 0.0%, gap 2.71 ms, drafts kept 27%, draft tokens 1% |
