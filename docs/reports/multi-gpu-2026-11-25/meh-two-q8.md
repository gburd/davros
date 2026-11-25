| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 1 | 32/32 | 25.3 | 0.20 | 1124 / 1230 | 30.8 / 31.1 | 30.8 / 37.4 | 2306 | cpu 0.0 cores, gpu-busy 97%, cpu0 0%, gpu0 thread 0%, gpu part 51%, idle-w/work 0.0%, gap 20.18 ms, drafts kept 19%, draft tokens 0% |
| davros | 16 | 32/32 | 73.3 | 0.57 | 2615 / 10305 | 196.6 / 201.6 | 151.0 / 588.5 | 2306 | cpu 0.1 cores, gpu-busy 187%, cpu0 0%, gpu0 thread 97%, gpu part 97%, idle-w/work 9.4%, gap 6.84 ms, barrier 36% |
