| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 16 | 32/32 | 261.3 | 2.04 | 712 / 2910 | 54.5 / 55.6 | 41.5 / 158.1 | 11769 | gpu 51%, cpu 0.2 cores, gpu-busy 190%, cpu0 0%, gpu0 thread 52%, gpu part 51%, idle-w/work 199.4%, gap 14.94 ms, barrier 19% |
