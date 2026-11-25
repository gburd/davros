| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 116.7 | 0.91 | 65 / 70 | 8.6 / 9.1 | 9.2 / 10.3 | 2658 | gpu 94%, cpu 0.1 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.52 ms, drafts kept 10%, draft tokens 13% |
| davros-cuda | 4 | 32/32 | 322.0 | 2.52 | 88 / 273 | 11.8 / 12.6 | 11.4 / 32.2 | 2697 | gpu 93%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 6%, idle-w/work 0.1%, gap 0.85 ms, drafts kept 16%, draft tokens 8% |
| davros-cuda | 16 | 32/32 | 617.3 | 4.82 | 189 / 1169 | 23.1 / 23.9 | 19.2 / 40.7 | 2705 | gpu 93%, cpu 0.3 cores, gpu-busy 92%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.1%, gap 1.67 ms, drafts kept 31%, draft tokens 1% |
| davros-cuda | 32 | 32/32 | 620.9 | 4.85 | 2148 / 4347 | 23.0 / 23.9 | 19.2 / 39.9 | 2708 | gpu 91%, cpu 0.3 cores, gpu-busy 91%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.1%, gap 2.01 ms, drafts kept 26%, draft tokens 1% |
