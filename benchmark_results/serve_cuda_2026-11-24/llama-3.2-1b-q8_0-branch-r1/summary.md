| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 188.1 | 1.47 | 44 / 47 | 4.7 / 6.4 | 6.4 / 7.3 | 2909 | gpu 92%, cpu 0.1 cores, gpu-busy 92%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.2%, gap 0.55 ms, drafts kept 39%, draft tokens 23% |
| davros-cuda | 4 | 32/32 | 534.5 | 4.18 | 61 / 161 | 6.9 / 7.9 | 7.5 / 19.7 | 2956 | gpu 88%, cpu 0.3 cores, gpu-busy 90%, cpu0 0%, gpu0 thread 10%, idle-w/work 0.1%, gap 0.92 ms, drafts kept 49%, draft tokens 17% |
| davros-cuda | 16 | 32/32 | 1109.8 | 8.67 | 110 / 704 | 13.0 / 13.4 | 10.5 / 23.2 | 2959 | gpu 85%, cpu 0.5 cores, gpu-busy 86%, cpu0 0%, gpu0 thread 15%, idle-w/work 0.1%, gap 1.90 ms, drafts kept 93%, draft tokens 2% |
| davros-cuda | 32 | 32/32 | 1099.8 | 8.59 | 1256 / 2500 | 13.0 / 13.5 | 10.6 / 23.2 | 2960 | gpu 87%, cpu 0.5 cores, gpu-busy 84%, cpu0 0%, gpu0 thread 14%, idle-w/work 0.1%, gap 1.97 ms, drafts kept 63%, draft tokens 2% |
