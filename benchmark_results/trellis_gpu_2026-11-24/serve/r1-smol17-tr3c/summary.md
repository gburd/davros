| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 1 | 32/32 | 101.6 | 0.79 | 131 / 138 | 9.1 / 9.3 | 9.1 / 10.0 | 1508 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.51 ms, drafts kept 30%, draft tokens 3% |
| davros | 4 | 32/32 | 247.7 | 1.94 | 213 / 523 | 14.6 / 15.0 | 12.4 / 64.0 | 1510 | gpu 94%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.83 ms, drafts kept 16%, draft tokens 0% |
| davros | 16 | 32/32 | 360.8 | 2.82 | 349 / 2230 | 39.7 / 40.9 | 31.5 / 71.9 | 1511 | gpu 94%, cpu 0.2 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.0%, gap 2.32 ms, drafts kept 22%, draft tokens 0% |
| davros-cuda | 1 | 32/32 | 99.7 | 0.78 | 91 / 99 | 9.7 / 10.7 | 9.9 / 12.3 | 1612 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.51 ms, drafts kept 14%, draft tokens 8% |
| davros-cuda | 4 | 32/32 | 256.1 | 2.00 | 119 / 347 | 14.6 / 16.6 | 13.6 / 43.4 | 1640 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.78 ms, drafts kept 41%, draft tokens 8% |
| davros-cuda | 16 | 32/32 | 467.2 | 3.65 | 240 / 1498 | 30.5 / 31.4 | 25.9 / 51.5 | 1667 | gpu 93%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.0%, gap 2.04 ms, drafts kept 41%, draft tokens 0% |
