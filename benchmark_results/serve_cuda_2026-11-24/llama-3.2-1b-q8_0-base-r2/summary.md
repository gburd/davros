| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 189.4 | 1.48 | 53 / 57 | 4.8 / 6.2 | 6.5 / 7.6 | 2909 | gpu 91%, cpu 0.1 cores, gpu-busy 91%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.2%, gap 0.58 ms, drafts kept 20%, draft tokens 27% |
| davros-cuda | 4 | 32/32 | 555.3 | 4.34 | 70 / 200 | 6.5 / 8.1 | 7.6 / 25.2 | 2941 | gpu 89%, cpu 0.3 cores, gpu-busy 89%, cpu0 0%, gpu0 thread 10%, idle-w/work 0.1%, gap 1.05 ms, drafts kept 49%, draft tokens 27% |
| davros-cuda | 16 | 32/32 | 972.2 | 7.60 | 130 / 853 | 14.8 / 15.2 | 11.5 / 28.1 | 2945 | gpu 85%, cpu 0.4 cores, gpu-busy 87%, cpu0 0%, gpu0 thread 13%, idle-w/work 0.1%, gap 2.14 ms, drafts kept 68%, draft tokens 2% |
| davros-cuda | 32 | 32/32 | 973.8 | 7.61 | 1456 / 2889 | 14.8 / 15.2 | 11.6 / 28.6 | 2948 | gpu 86%, cpu 0.4 cores, gpu-busy 86%, cpu0 0%, gpu0 thread 13%, idle-w/work 0.1%, gap 2.05 ms, drafts kept 78%, draft tokens 2% |
