| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 183.7 | 1.43 | 44 / 47 | 5.2 / 6.4 | 6.4 / 7.3 | 2909 | gpu 92%, cpu 0.1 cores, gpu-busy 92%, cpu0 0%, gpu0 thread 6%, idle-w/work 0.2%, gap 0.54 ms, drafts kept 39%, draft tokens 22% |
| davros-cuda | 4 | 32/32 | 538.9 | 4.21 | 58 / 164 | 6.8 / 8.0 | 7.6 / 19.5 | 2935 | gpu 89%, cpu 0.3 cores, gpu-busy 89%, cpu0 0%, gpu0 thread 10%, idle-w/work 0.1%, gap 0.89 ms, drafts kept 42%, draft tokens 18% |
| davros-cuda | 16 | 32/32 | 1097.6 | 8.58 | 112 / 712 | 13.0 / 13.5 | 10.6 / 23.4 | 2941 | gpu 83%, cpu 0.5 cores, gpu-busy 84%, cpu0 0%, gpu0 thread 14%, idle-w/work 0.1%, gap 2.12 ms, drafts kept 76%, draft tokens 2% |
| davros-cuda | 32 | 32/32 | 1096.5 | 8.57 | 1254 / 2502 | 13.0 / 13.6 | 10.6 / 23.7 | 2944 | gpu 86%, cpu 0.5 cores, gpu-busy 86%, cpu0 0%, gpu0 thread 15%, idle-w/work 0.1%, gap 2.21 ms, drafts kept 72%, draft tokens 2% |
