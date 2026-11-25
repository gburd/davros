| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 38.2 | 0.30 | 545 / 553 | 22.3 / 28.5 | 32.6 / 34.6 | 11449 | gpu 50%, cpu 0.0 cores, gpu-busy 98%, cpu0 0%, gpu0 thread 0%, gpu part 50%, idle-w/work 0.0%, gap 19.26 ms, drafts kept 58%, draft tokens 33% |
| davros-cuda | 16 | 32/32 | 190.3 | 1.49 | 1113 / 4419 | 74.7 / 76.9 | 53.8 / 250.7 | 11449 | gpu 89%, cpu 0.2 cores, gpu-busy 178%, cpu0 0%, gpu0 thread 88%, gpu part 89%, idle-w/work 17.2%, gap 4.35 ms, barrier 16%, drafts kept 100%, draft tokens 0% |
