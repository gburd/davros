| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 16 | 32/32 | 184.1 | 1.44 | 1248 / 4827 | 76.8 / 79.9 | 53.4 / 279.7 | 11449 | gpu 97%, cpu 0.1 cores, gpu-busy 170%, cpu0 0%, gpu0 thread 96%, gpu part 97%, idle-w/work 25.2%, gap 5.97 ms, barrier 15%, drafts kept 100%, draft tokens 0% |
