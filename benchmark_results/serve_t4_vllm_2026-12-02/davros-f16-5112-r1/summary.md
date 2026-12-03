| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 63.4 | 0.50 | 118 / 125 | 15.1 / 15.2 | 15.1 / 15.9 | 3818 | gpu 97%, cpu 0.1 cores, gpu-busy 97%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.0%, gap 0.40 ms, drafts kept 16%, draft tokens 2% |
| davros-cuda | 4 | 32/32 | 180.0 | 1.41 | 181 / 435 | 20.9 / 21.2 | 19.5 / 52.9 | 3818 | gpu 96%, cpu 0.1 cores, gpu-busy 97%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.0%, gap 0.77 ms, drafts kept 16%, draft tokens 0% |
| davros-cuda | 16 | 32/32 | 402.3 | 3.14 | 288 / 1830 | 35.4 / 36.4 | 29.3 / 60.3 | 3818 | gpu 93%, cpu 0.2 cores, gpu-busy 93%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.0%, gap 2.23 ms, drafts kept 54%, draft tokens 0% |
