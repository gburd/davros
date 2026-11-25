| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 192.1 | 1.50 | 53 / 58 | 4.7 / 6.4 | 6.4 / 7.2 | 2911 | gpu 92%, cpu 0.1 cores, gpu-busy 92%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.2%, gap 0.55 ms, drafts kept 40%, draft tokens 26% |
| davros-cuda | 4 | 32/32 | 533.1 | 4.17 | 70 / 200 | 6.8 / 8.3 | 7.5 / 25.9 | 2954 | gpu 88%, cpu 0.3 cores, gpu-busy 89%, cpu0 0%, gpu0 thread 10%, idle-w/work 0.1%, gap 1.02 ms, drafts kept 48%, draft tokens 23% |
| davros-cuda | 16 | 32/32 | 979.8 | 7.65 | 129 / 850 | 14.8 / 15.2 | 11.5 / 28.6 | 2959 | gpu 85%, cpu 0.4 cores, gpu-busy 87%, cpu0 0%, gpu0 thread 13%, idle-w/work 0.1%, gap 2.18 ms, drafts kept 71%, draft tokens 2% |
| davros-cuda | 32 | 32/32 | 975.3 | 7.62 | 1448 / 2869 | 14.7 / 15.2 | 11.5 / 28.1 | 2960 | gpu 87%, cpu 0.4 cores, gpu-busy 87%, cpu0 0%, gpu0 thread 13%, idle-w/work 0.1%, gap 1.90 ms, drafts kept 66%, draft tokens 2% |
