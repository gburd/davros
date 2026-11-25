| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 16 | 32/32 | 262.7 | 2.05 | 714 / 2831 | 54.1 / 55.8 | 41.7 / 158.1 | 11769 | gpu 50%, cpu 0.2 cores, gpu-busy 189%, cpu0 0%, gpu0 thread 51%, gpu part 51%, idle-w/work 197.5%, gap 15.16 ms, barrier 20%, drafts kept 100%, draft tokens 0% |
