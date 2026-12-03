| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 65.1 | 0.51 | 118 / 132 | 15.0 / 16.3 | 15.2 / 18.0 | 3818 | gpu 97%, cpu 0.1 cores, gpu-busy 98%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.0%, gap 0.41 ms, drafts kept 15%, draft tokens 7% |
| davros-cuda | 4 | 32/32 | 180.1 | 1.41 | 184 / 439 | 20.8 / 21.2 | 19.5 / 53.4 | 3818 | gpu 97%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.0%, gap 0.71 ms, drafts kept 19%, draft tokens 0% |
| davros-cuda | 16 | 32/32 | 398.6 | 3.11 | 290 / 1844 | 35.5 / 36.5 | 29.4 / 59.8 | 3818 | gpu 92%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.0%, gap 2.48 ms, drafts kept 15%, draft tokens 0% |
