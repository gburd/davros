| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 1 | 32/32 | 98.6 | 0.77 | 145 / 153 | 9.7 / 9.8 | 9.6 / 10.5 | 1703 | gpu 96%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.1%, gap 0.45 ms, drafts kept 49%, draft tokens 7% |
| davros | 4 | 32/32 | 237.2 | 1.85 | 275 / 568 | 15.0 / 16.7 | 13.0 / 70.1 | 1703 | gpu 96%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.1%, gap 0.79 ms, drafts kept 45%, draft tokens 5% |
| davros | 16 | 32/32 | 345.2 | 2.70 | 377 / 2429 | 41.9 / 43.1 | 32.5 / 77.3 | 1703 | gpu 96%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.0%, gap 1.71 ms, drafts kept 64%, draft tokens 2% |
| davros-cuda | 1 | 32/32 | 96.0 | 0.75 | 98 / 106 | 10.2 / 10.6 | 10.5 / 12.4 | 1809 | gpu 96%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.1%, gap 0.44 ms, drafts kept 35%, draft tokens 9% |
| davros-cuda | 4 | 32/32 | 238.6 | 1.86 | 151 / 375 | 15.7 / 16.5 | 14.4 / 47.2 | 1855 | gpu 95%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.74 ms, drafts kept 37%, draft tokens 2% |
| davros-cuda | 16 | 32/32 | 451.5 | 3.53 | 255 / 1599 | 31.5 / 32.4 | 26.3 / 56.1 | 1891 | gpu 95%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 6%, idle-w/work 0.0%, gap 1.54 ms, drafts kept 33%, draft tokens 0% |
