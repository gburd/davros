| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 65.0 | 0.51 | 120 / 132 | 15.0 / 15.3 | 15.2 / 16.3 | 3818 | gpu 97%, cpu 0.1 cores, gpu-busy 97%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.0%, gap 0.41 ms, drafts kept 20%, draft tokens 5% |
| davros-cuda | 4 | 32/32 | 179.7 | 1.40 | 183 / 438 | 20.9 / 21.2 | 19.5 / 52.8 | 3818 | gpu 96%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.0%, gap 0.76 ms, drafts kept 14%, draft tokens 0% |
| davros-cuda | 16 | 32/32 | 399.5 | 3.12 | 292 / 1838 | 35.5 / 36.5 | 29.4 / 60.8 | 3818 | gpu 92%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.0%, gap 2.48 ms, drafts kept 33%, draft tokens 0% |
