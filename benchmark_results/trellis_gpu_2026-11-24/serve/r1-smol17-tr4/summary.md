| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 1 | 32/32 | 97.2 | 0.76 | 142 / 148 | 9.5 / 9.6 | 9.5 / 10.3 | 1703 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.49 ms, drafts kept 37%, draft tokens 3% |
| davros | 4 | 32/32 | 237.2 | 1.85 | 171 / 561 | 15.7 / 16.3 | 13.0 / 68.9 | 1703 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.87 ms, drafts kept 31%, draft tokens 4% |
| davros | 16 | 32/32 | 348.9 | 2.73 | 373 / 2392 | 41.4 / 42.6 | 32.1 / 76.9 | 1711 | gpu 95%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.0%, gap 2.10 ms, drafts kept 41%, draft tokens 1% |
| davros-cuda | 1 | 32/32 | 97.2 | 0.76 | 96 / 104 | 10.1 / 10.8 | 10.4 / 12.3 | 1810 | gpu 96%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 3%, idle-w/work 0.1%, gap 0.45 ms, drafts kept 30%, draft tokens 10% |
| davros-cuda | 4 | 32/32 | 239.2 | 1.87 | 145 / 370 | 15.6 / 15.9 | 14.2 / 46.6 | 1851 | gpu 95%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.70 ms, drafts kept 27%, draft tokens 1% |
| davros-cuda | 16 | 32/32 | 452.8 | 3.54 | 254 / 1587 | 31.5 / 32.4 | 26.3 / 54.8 | 1888 | gpu 94%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.0%, gap 1.79 ms, drafts kept 53%, draft tokens 0% |
