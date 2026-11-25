| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 16 | 32/32 | 184.0 | 1.44 | 1239 / 4854 | 76.8 / 79.7 | 53.5 / 279.1 | 11448 | gpu 97%, cpu 0.1 cores, gpu-busy 170%, cpu0 0%, gpu0 thread 96%, gpu part 97%, idle-w/work 25.3%, gap 6.03 ms, barrier 17%, drafts kept 100%, draft tokens 0% |
