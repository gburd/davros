| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 1 | 32/32 | 118.9 | 0.93 | 105 / 114 | 7.7 / 8.6 | 8.6 / 9.9 | 1957 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.1%, gap 0.43 ms, drafts kept 41%, draft tokens 12% |
| davros | 4 | 32/32 | 260.4 | 2.03 | 194 / 401 | 14.0 / 14.3 | 12.7 / 50.2 | 1957 | gpu 96%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.1%, gap 0.64 ms, drafts kept 78%, draft tokens 0% |
| davros | 16 | 32/32 | 446.7 | 3.49 | 276 / 1744 | 32.2 / 33.3 | 26.0 / 57.4 | 1957 | gpu 95%, cpu 0.2 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.0%, gap 1.67 ms, drafts kept 50%, draft tokens 1% |
| davros-cuda | 1 | 32/32 | 119.8 | 0.94 | 82 / 88 | 8.2 / 8.3 | 8.2 / 9.9 | 2055 | gpu 95%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.40 ms, drafts kept 51%, draft tokens 7% |
| davros-cuda | 4 | 32/32 | 263.0 | 2.05 | 144 / 318 | 14.2 / 14.5 | 13.1 / 41.6 | 2088 | gpu 96%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.58 ms, drafts kept 24%, draft tokens 0% |
| davros-cuda | 16 | 32/32 | 522.2 | 4.08 | 223 / 1381 | 27.2 / 28.2 | 22.7 / 49.2 | 2112 | gpu 93%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 6%, idle-w/work 0.0%, gap 1.65 ms, drafts kept 50%, draft tokens 0% |
