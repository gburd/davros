| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 103.4 | 0.81 | 102 / 109 | 9.2 / 9.2 | 9.2 / 9.6 | 3124 | gpu 23%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 0%, gpu part 23%, idle-w/work 0.0%, gap 7.48 ms, drafts kept 42%, draft tokens 3% |
| davros-cuda | 16 | 32/32 | 783.9 | 6.12 | 223 / 826 | 18.4 / 18.7 | 15.0 / 47.7 | 3137 | gpu 44%, cpu 0.6 cores, gpu-busy 186%, cpu0 0%, gpu0 thread 46%, gpu part 45%, idle-w/work 197.9%, gap 5.35 ms, barrier 16%, drafts kept 0%, draft tokens 0% |
