| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 60.3 | 0.47 | 131 / 138 | 15.6 / 18.2 | 15.6 / 20.5 | 3817 | gpu 98%, cpu 0.1 cores, gpu-busy 98%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.0%, gap 0.37 ms, drafts kept 16%, draft tokens 0% |
| davros-cuda | 4 | 32/32 | 104.7 | 0.82 | 212 / 443 | 36.7 / 38.2 | 35.8 / 57.6 | 3817 | gpu 98%, cpu 0.1 cores, gpu-busy 98%, cpu0 0%, gpu0 thread 2%, idle-w/work 0.0%, gap 0.71 ms, drafts kept 10%, draft tokens 0% |
| davros-cuda | 16 | 32/32 | 390.1 | 3.05 | 290 / 1870 | 35.6 / 36.3 | 29.2 / 60.3 | 3817 | gpu 94%, cpu 0.2 cores, gpu-busy 93%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.0%, gap 2.11 ms, drafts kept 57%, draft tokens 0% |
