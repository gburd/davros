| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 109.5 | 0.86 | 77 / 84 | 8.9 / 9.1 | 9.0 / 9.8 | 2653 | gpu 94%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.52 ms, drafts kept 20%, draft tokens 5% |
| davros-cuda | 4 | 32/32 | 311.9 | 2.44 | 101 / 318 | 12.0 / 12.9 | 11.3 / 38.7 | 2691 | gpu 94%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 6%, idle-w/work 0.1%, gap 0.77 ms, drafts kept 17%, draft tokens 8% |
| davros-cuda | 16 | 32/32 | 556.8 | 4.35 | 219 / 1345 | 25.7 / 26.6 | 21.0 / 48.0 | 2697 | gpu 93%, cpu 0.2 cores, gpu-busy 92%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.1%, gap 1.93 ms, drafts kept 19%, draft tokens 1% |
| davros-cuda | 32 | 32/32 | 559.1 | 4.37 | 2433 / 4903 | 25.7 / 26.6 | 21.0 / 47.2 | 2700 | gpu 91%, cpu 0.2 cores, gpu-busy 92%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.1%, gap 2.03 ms, drafts kept 24%, draft tokens 1% |
