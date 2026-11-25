| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 205.8 | 1.61 | 44 / 48 | 4.6 / 5.8 | 6.5 / 7.7 | 2909 | gpu 91%, cpu 0.1 cores, gpu-busy 91%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.2%, gap 0.58 ms, drafts kept 25%, draft tokens 32% |
| davros-cuda | 4 | 32/32 | 541.9 | 4.23 | 59 / 162 | 6.5 / 8.0 | 7.6 / 19.6 | 2947 | gpu 89%, cpu 0.3 cores, gpu-busy 90%, cpu0 0%, gpu0 thread 10%, idle-w/work 0.1%, gap 0.96 ms, drafts kept 42%, draft tokens 21% |
| davros-cuda | 16 | 32/32 | 1099.2 | 8.59 | 112 / 723 | 13.2 / 13.5 | 10.6 / 23.3 | 2949 | gpu 86%, cpu 0.5 cores, gpu-busy 84%, cpu0 0%, gpu0 thread 14%, idle-w/work 0.1%, gap 1.82 ms, drafts kept 87%, draft tokens 2% |
| davros-cuda | 32 | 32/32 | 1095.6 | 8.56 | 1255 / 2500 | 13.0 / 13.5 | 10.6 / 23.6 | 2953 | gpu 84%, cpu 0.5 cores, gpu-busy 84%, cpu0 0%, gpu0 thread 14%, idle-w/work 0.1%, gap 2.19 ms, drafts kept 66%, draft tokens 2% |
