| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 16 | 32/32 | 266.1 | 2.08 | 713 / 2846 | 53.8 / 54.9 | 41.0 / 158.0 | 11769 | gpu 51%, cpu 0.2 cores, gpu-busy 189%, cpu0 0%, gpu0 thread 51%, gpu part 51%, idle-w/work 196.4%, gap 14.90 ms, barrier 14%, drafts kept 100%, draft tokens 0% |
