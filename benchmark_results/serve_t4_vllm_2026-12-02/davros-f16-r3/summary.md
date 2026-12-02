| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 60.3 | 0.47 | 131 / 139 | 15.7 / 17.3 | 15.6 / 20.4 | 3817 | gpu 98%, cpu 0.1 cores, gpu-busy 98%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.0%, gap 0.38 ms, drafts kept 11%, draft tokens 0% |
| davros-cuda | 4 | 32/32 | 104.6 | 0.82 | 212 / 447 | 36.7 / 38.5 | 35.8 / 58.1 | 3817 | gpu 98%, cpu 0.1 cores, gpu-busy 98%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.0%, gap 0.76 ms, drafts kept 10%, draft tokens 0% |
| davros-cuda | 16 | 32/32 | 384.9 | 3.01 | 291 / 1874 | 35.8 / 36.5 | 29.4 / 60.3 | 3817 | gpu 92%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.0%, gap 2.59 ms, drafts kept 21%, draft tokens 0% |
