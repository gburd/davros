| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 1 | 32/32 | 112.6 | 0.88 | 104 / 113 | 8.5 / 8.7 | 8.5 / 9.8 | 1957 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.1%, gap 0.45 ms, drafts kept 42%, draft tokens 6% |
| davros | 4 | 32/32 | 258.8 | 2.02 | 196 / 404 | 14.0 / 14.3 | 12.7 / 50.8 | 1957 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.1%, gap 0.66 ms, drafts kept 78%, draft tokens 0% |
| davros | 16 | 32/32 | 446.9 | 3.49 | 279 / 1745 | 32.3 / 33.4 | 26.0 / 58.1 | 1957 | gpu 95%, cpu 0.2 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.0%, gap 1.73 ms, drafts kept 73%, draft tokens 1% |
| davros-cuda | 1 | 32/32 | 115.8 | 0.90 | 82 / 90 | 8.2 / 8.3 | 8.2 / 9.5 | 2055 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.41 ms, drafts kept 47%, draft tokens 3% |
| davros-cuda | 4 | 32/32 | 264.3 | 2.06 | 143 / 317 | 14.1 / 14.4 | 13.0 / 41.4 | 2084 | gpu 95%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.65 ms, drafts kept 25%, draft tokens 0% |
| davros-cuda | 16 | 32/32 | 524.0 | 4.09 | 222 / 1381 | 27.2 / 28.0 | 22.6 / 48.3 | 2107 | gpu 95%, cpu 0.2 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.0%, gap 1.42 ms, drafts kept 50%, draft tokens 0% |
