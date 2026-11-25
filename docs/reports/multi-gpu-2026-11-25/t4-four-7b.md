| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 36.1 | 0.28 | 397 / 404 | 24.3 / 32.0 | 31.9 / 34.2 | 11769 | gpu 23%, cpu 0.0 cores, gpu-busy 98%, cpu0 0%, gpu0 thread 0%, gpu part 23%, idle-w/work 0.0%, gap 26.77 ms, drafts kept 63%, draft tokens 24% |
| davros-cuda | 16 | 32/32 | 265.7 | 2.08 | 715 / 2833 | 53.5 / 55.4 | 41.2 / 158.2 | 11769 | gpu 44%, cpu 0.2 cores, gpu-busy 189%, cpu0 0%, gpu0 thread 44%, gpu part 44%, idle-w/work 196.8%, gap 14.96 ms, barrier 15%, drafts kept 100%, draft tokens 0% |
