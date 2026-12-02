| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 101.5 | 0.79 | 125 / 136 | 9.1 / 9.5 | 9.3 / 10.4 | 2598 | gpu 96%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 6%, idle-w/work 0.0%, gap 0.41 ms, drafts kept 15%, draft tokens 5% |
| davros-cuda | 4 | 32/32 | 265.1 | 2.07 | 198 / 459 | 13.6 / 14.7 | 11.8 / 57.7 | 2640 | gpu 95%, cpu 0.2 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.0%, gap 0.72 ms, drafts kept 27%, draft tokens 1% |
| davros-cuda | 16 | 32/32 | 414.6 | 3.24 | 303 / 1949 | 34.6 / 35.5 | 27.3 / 62.4 | 2646 | gpu 93%, cpu 0.2 cores, gpu-busy 93%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.0%, gap 2.41 ms, drafts kept 30%, draft tokens 1% |
