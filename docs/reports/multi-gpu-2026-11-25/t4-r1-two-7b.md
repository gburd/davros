| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 16 | 32/32 | 191.1 | 1.49 | 1116 / 4436 | 74.3 / 76.6 | 53.2 / 252.9 | 11448 | gpu 89%, cpu 0.1 cores, gpu-busy 177%, cpu0 0%, gpu0 thread 88%, gpu part 89%, idle-w/work 17.7%, gap 4.33 ms, barrier 15%, drafts kept 89%, draft tokens 0% |
