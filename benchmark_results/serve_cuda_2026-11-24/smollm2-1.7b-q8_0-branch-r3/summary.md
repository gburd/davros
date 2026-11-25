| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 107.9 | 0.84 | 66 / 69 | 8.9 / 9.2 | 9.1 / 10.0 | 2654 | gpu 94%, cpu 0.1 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.53 ms, drafts kept 12%, draft tokens 4% |
| davros-cuda | 4 | 32/32 | 312.9 | 2.44 | 113 / 291 | 12.0 / 12.4 | 11.2 / 34.7 | 2698 | gpu 94%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 6%, idle-w/work 0.1%, gap 0.72 ms, drafts kept 14%, draft tokens 3% |
| davros-cuda | 16 | 32/32 | 611.5 | 4.78 | 198 / 1205 | 23.5 / 24.3 | 19.4 / 41.5 | 2705 | gpu 92%, cpu 0.2 cores, gpu-busy 93%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.1%, gap 1.92 ms, drafts kept 26%, draft tokens 1% |
| davros-cuda | 32 | 32/32 | 607.2 | 4.74 | 2206 / 4459 | 23.5 / 24.4 | 19.5 / 42.2 | 2706 | gpu 92%, cpu 0.3 cores, gpu-busy 91%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.1%, gap 1.81 ms, drafts kept 23%, draft tokens 1% |
