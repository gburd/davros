| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 98.3 | 0.77 | 121 / 133 | 9.3 / 9.9 | 9.4 / 10.8 | 2604 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.1%, gap 0.51 ms, drafts kept 5%, draft tokens 3% |
| davros-cuda | 4 | 32/32 | 263.5 | 2.06 | 194 / 453 | 13.7 / 14.1 | 11.9 / 56.7 | 2641 | gpu 93%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.1%, gap 0.96 ms, drafts kept 7%, draft tokens 0% |
| davros-cuda | 16 | 32/32 | 416.6 | 3.26 | 303 / 1923 | 34.5 / 35.5 | 27.3 / 62.2 | 2649 | gpu 92%, cpu 0.3 cores, gpu-busy 92%, cpu0 0%, gpu0 thread 9%, idle-w/work 0.0%, gap 2.65 ms, drafts kept 32%, draft tokens 1% |
