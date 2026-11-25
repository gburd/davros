| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 109.4 | 0.85 | 79 / 86 | 8.9 / 9.1 | 9.0 / 9.8 | 2654 | gpu 94%, cpu 0.1 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.52 ms, drafts kept 16%, draft tokens 6% |
| davros-cuda | 4 | 32/32 | 307.6 | 2.40 | 122 / 318 | 12.2 / 13.1 | 11.2 / 39.7 | 2698 | gpu 94%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 6%, idle-w/work 0.1%, gap 0.84 ms, drafts kept 14%, draft tokens 4% |
| davros-cuda | 16 | 32/32 | 548.0 | 4.28 | 221 / 1373 | 26.1 / 27.0 | 21.2 / 48.3 | 2706 | gpu 92%, cpu 0.2 cores, gpu-busy 92%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.1%, gap 1.92 ms, drafts kept 20%, draft tokens 1% |
| davros-cuda | 32 | 32/32 | 548.9 | 4.29 | 2471 / 4976 | 26.0 / 27.0 | 21.3 / 48.4 | 2711 | gpu 93%, cpu 0.2 cores, gpu-busy 92%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.1%, gap 2.02 ms, drafts kept 38%, draft tokens 1% |
