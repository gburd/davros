| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 99.2 | 0.77 | 125 / 138 | 9.3 / 9.3 | 9.2 / 10.2 | 2601 | gpu 96%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 5%, idle-w/work 0.0%, gap 0.38 ms, drafts kept 10%, draft tokens 2% |
| davros-cuda | 4 | 32/32 | 265.7 | 2.08 | 192 / 461 | 13.6 / 14.0 | 11.8 / 56.4 | 2644 | gpu 94%, cpu 0.2 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.0%, gap 0.80 ms, drafts kept 10%, draft tokens 0% |
| davros-cuda | 16 | 32/32 | 416.4 | 3.25 | 305 / 1918 | 34.5 / 35.5 | 27.3 / 62.9 | 2652 | gpu 93%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.0%, gap 2.46 ms, drafts kept 30%, draft tokens 1% |
