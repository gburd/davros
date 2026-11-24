| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 1 | 32/32 | 132.6 | 1.04 | 108 / 118 | 7.0 / 7.4 | 7.2 / 9.6 | 2558 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.1%, gap 0.40 ms, drafts kept 66%, draft tokens 11% |
| davros | 4 | 32/32 | 226.6 | 1.77 | 193 / 403 | 16.3 / 16.6 | 15.1 / 49.9 | 2558 | gpu 97%, cpu 0.1 cores, gpu-busy 97%, cpu0 0%, gpu0 thread 2%, idle-w/work 0.1%, gap 0.57 ms, drafts kept 100%, draft tokens 0% |
| davros | 16 | 32/32 | 454.7 | 3.55 | 280 / 1743 | 27.9 / 36.6 | 29.8 / 57.7 | 2558 | gpu 96%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.0%, gap 1.48 ms, drafts kept 50%, draft tokens 18% |
| davros-cuda | 1 | 32/32 | 133.1 | 1.04 | 85 / 94 | 7.1 / 7.3 | 7.1 / 10.1 | 2657 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.37 ms, drafts kept 71%, draft tokens 7% |
| davros-cuda | 4 | 32/32 | 225.2 | 1.76 | 138 / 318 | 16.8 / 17.1 | 15.8 / 41.7 | 2694 | gpu 96%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.1%, gap 0.57 ms, drafts kept 43%, draft tokens 1% |
| davros-cuda | 16 | 32/32 | 491.0 | 3.84 | 223 / 1388 | 28.9 / 29.8 | 24.8 / 48.6 | 2717 | gpu 94%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 6%, idle-w/work 0.0%, gap 1.63 ms, drafts kept 100%, draft tokens 0% |
