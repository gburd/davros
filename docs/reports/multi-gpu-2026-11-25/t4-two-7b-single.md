| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 16 | 32/32 | 140.4 | 1.10 | 1094 / 7373 | 102.6 / 105.3 | 67.5 / 220.7 | 11449 | gpu 55%, cpu 0.1 cores, gpu-busy 98%, cpu0 0%, gpu0 thread 56%, gpu part 55%, idle-w/work 99.6%, gap 52.10 ms, barrier 12%, drafts kept 94%, draft tokens 2% |
