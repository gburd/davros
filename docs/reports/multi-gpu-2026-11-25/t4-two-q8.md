| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 103.1 | 0.81 | 97 / 106 | 9.1 / 9.1 | 9.1 / 9.5 | 2810 | gpu 50%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 0%, gpu part 50%, idle-w/work 0.0%, gap 5.01 ms, drafts kept 23%, draft tokens 1% |
| davros-cuda | 16 | 32/32 | 689.3 | 5.38 | 257 / 971 | 20.8 / 21.4 | 16.8 / 57.8 | 2819 | gpu 95%, cpu 0.5 cores, gpu-busy 181%, cpu0 0%, gpu0 thread 96%, gpu part 96%, idle-w/work 9.8%, gap 1.04 ms, barrier 17% |
