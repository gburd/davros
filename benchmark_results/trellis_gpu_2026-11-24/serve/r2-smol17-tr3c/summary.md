| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 1 | 32/32 | 98.7 | 0.77 | 138 / 146 | 9.5 / 9.7 | 9.5 / 10.4 | 1508 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.52 ms, drafts kept 44%, draft tokens 5% |
| davros | 4 | 32/32 | 241.3 | 1.89 | 207 / 539 | 15.2 / 16.8 | 12.9 / 66.5 | 1510 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.83 ms, drafts kept 37%, draft tokens 5% |
| davros | 16 | 32/32 | 350.3 | 2.74 | 361 / 2305 | 41.0 / 42.3 | 32.4 / 74.4 | 1511 | gpu 96%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.0%, gap 2.05 ms, drafts kept 40%, draft tokens 1% |
| davros-cuda | 1 | 32/32 | 96.0 | 0.75 | 93 / 101 | 10.2 / 10.7 | 10.2 / 12.2 | 1607 | gpu 95%, cpu 0.1 cores, gpu-busy 95%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.51 ms, drafts kept 21%, draft tokens 6% |
| davros-cuda | 4 | 32/32 | 247.4 | 1.93 | 156 / 352 | 15.0 / 16.1 | 13.9 / 46.2 | 1652 | gpu 94%, cpu 0.1 cores, gpu-busy 96%, cpu0 0%, gpu0 thread 5%, idle-w/work 0.1%, gap 0.80 ms, drafts kept 43%, draft tokens 3% |
| davros-cuda | 16 | 32/32 | 464.3 | 3.63 | 245 / 1531 | 30.8 / 31.6 | 25.9 / 53.1 | 1682 | gpu 94%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.0%, gap 1.75 ms, drafts kept 44%, draft tokens 0% |
