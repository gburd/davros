| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 108.8 | 0.85 | 79 / 87 | 8.9 / 9.1 | 9.0 / 9.8 | 2657 | gpu 95%, cpu 0.1 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.51 ms, drafts kept 16%, draft tokens 5% |
| davros-cuda | 4 | 32/32 | 305.9 | 2.39 | 151 / 314 | 12.0 / 12.7 | 11.1 / 39.7 | 2690 | gpu 93%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 6%, idle-w/work 0.1%, gap 0.79 ms, drafts kept 13%, draft tokens 2% |
| davros-cuda | 16 | 32/32 | 555.2 | 4.34 | 220 / 1360 | 25.9 / 26.7 | 21.1 / 47.7 | 2696 | gpu 94%, cpu 0.2 cores, gpu-busy 93%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.1%, gap 1.73 ms, drafts kept 32%, draft tokens 1% |
| davros-cuda | 32 | 32/32 | 551.3 | 4.31 | 2453 / 4945 | 25.9 / 26.8 | 21.2 / 47.1 | 2701 | gpu 92%, cpu 0.2 cores, gpu-busy 93%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.1%, gap 1.99 ms, drafts kept 10%, draft tokens 0% |
