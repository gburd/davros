| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 1 | 32/32 | 129.9 | 1.02 | 108 / 118 | 7.2 / 7.4 | 7.2 / 9.6 | 2558 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.1%, gap 0.41 ms, drafts kept 67%, draft tokens 8% |
| davros | 4 | 32/32 | 224.2 | 1.75 | 195 / 396 | 16.4 / 16.8 | 15.3 / 50.2 | 2558 | gpu 97%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.1%, gap 0.68 ms, drafts kept 78%, draft tokens 0% |
| davros | 16 | 32/32 | 447.9 | 3.50 | 363 / 1754 | 28.0 / 37.7 | 29.6 / 58.4 | 2558 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.0%, gap 1.70 ms, drafts kept 44%, draft tokens 16% |
| davros-cuda | 1 | 32/32 | 130.9 | 1.02 | 86 / 95 | 7.2 / 7.4 | 7.2 / 10.2 | 2658 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.38 ms, drafts kept 69%, draft tokens 5% |
| davros-cuda | 4 | 32/32 | 223.5 | 1.75 | 128 / 317 | 16.9 / 17.6 | 15.9 / 41.9 | 2689 | gpu 96%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.1%, gap 0.60 ms, drafts kept 37%, draft tokens 0% |
| davros-cuda | 16 | 32/32 | 490.5 | 3.83 | 223 / 1390 | 29.0 / 29.8 | 24.8 / 49.0 | 2712 | gpu 94%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 6%, idle-w/work 0.0%, gap 1.64 ms, drafts kept 50%, draft tokens 0% |
