| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 100.0 | 0.78 | 123 / 136 | 9.1 / 9.2 | 9.1 / 9.9 | 2650 | gpu 96%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 5%, idle-w/work 0.0%, gap 0.33 ms, drafts kept 24%, draft tokens 1% |
| davros-cuda | 16 | 32/32 | 426.6 | 3.33 | 299 / 1924 | 33.6 / 34.6 | 26.4 / 60.9 | 2668 | gpu 97%, cpu 0.2 cores, gpu-busy 97%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.0%, gap 1.05 ms, drafts kept 38%, draft tokens 1% |
