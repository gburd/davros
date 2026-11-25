| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 205.4 | 1.61 | 53 / 58 | 4.5 / 5.8 | 6.5 / 7.7 | 2909 | gpu 91%, cpu 0.1 cores, gpu-busy 91%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.2%, gap 0.58 ms, drafts kept 22%, draft tokens 33% |
| davros-cuda | 4 | 32/32 | 543.3 | 4.24 | 68 / 200 | 6.8 / 8.9 | 7.6 / 25.2 | 2950 | gpu 88%, cpu 0.3 cores, gpu-busy 89%, cpu0 0%, gpu0 thread 10%, idle-w/work 0.1%, gap 1.06 ms, drafts kept 40%, draft tokens 24% |
| davros-cuda | 16 | 32/32 | 974.4 | 7.61 | 129 / 859 | 14.8 / 15.2 | 11.6 / 28.4 | 2951 | gpu 85%, cpu 0.4 cores, gpu-busy 87%, cpu0 0%, gpu0 thread 13%, idle-w/work 0.1%, gap 2.11 ms, drafts kept 76%, draft tokens 2% |
| davros-cuda | 32 | 32/32 | 970.0 | 7.58 | 1461 / 2897 | 14.9 / 15.2 | 11.6 / 29.1 | 2954 | gpu 88%, cpu 0.4 cores, gpu-busy 86%, cpu0 0%, gpu0 thread 13%, idle-w/work 0.1%, gap 1.91 ms, drafts kept 82%, draft tokens 2% |
