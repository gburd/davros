| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 60.7 | 0.47 | 131 / 140 | 15.6 / 15.8 | 15.6 / 20.3 | 3817 | gpu 98%, cpu 0.1 cores, gpu-busy 98%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.0%, gap 0.39 ms, drafts kept 32%, draft tokens 0% |
| davros-cuda | 4 | 32/32 | 105.2 | 0.82 | 210 / 439 | 36.5 / 38.1 | 35.7 / 57.1 | 3817 | gpu 98%, cpu 0.1 cores, gpu-busy 98%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.0%, gap 0.80 ms, drafts kept 7%, draft tokens 0% |
| davros-cuda | 16 | 32/32 | 391.8 | 3.06 | 289 / 1844 | 35.4 / 36.2 | 29.2 / 59.7 | 3817 | gpu 93%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.0%, gap 2.41 ms, drafts kept 33%, draft tokens 0% |
