| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 1 | 64/64 | 142.4 ± 0.1 | 1.11 | 72 / 74 | 6.5 / 6.6 | 6.5 / 7.1 | 2912 | gpu 92%, cpu 0.1 cores, gpu-busy 91%, cpu0 0%, gpu0 thread 6%, idle-w/work 0.2%, gap 0.59 ms |
| davros | 4 | 64/64 | 428.0 ± 0.4 | 3.34 | 125 / 264 | 8.4 / 8.7 | 7.5 / 31.6 | 2912 | gpu 89%, cpu 0.3 cores, gpu-busy 89%, cpu0 0%, gpu0 thread 9%, idle-w/work 0.2%, gap 1.05 ms |
| davros | 16 | 64/64 | 871.2 ± 0.6 | 6.81 | 167 / 1116 | 16.3 / 16.8 | 11.2 / 34.9 | 2912 | gpu 87%, cpu 0.4 cores, gpu-busy 86%, cpu0 0%, gpu0 thread 11%, idle-w/work 0.1%, gap 2.17 ms |
| davros-cuda | 1 | 64/64 | 145.5 ± 0.3 | 1.14 | 54 / 58 | 6.5 / 6.6 | 6.5 / 7.1 | 2905 | gpu 91%, cpu 0.1 cores, gpu-busy 91%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.2%, gap 0.59 ms |
| davros-cuda | 4 | 64/64 | 458.7 ± 1.4 | 3.58 | 96 / 204 | 8.0 / 8.2 | 7.4 / 25.3 | 2910 | gpu 88%, cpu 0.3 cores, gpu-busy 89%, cpu0 0%, gpu0 thread 10%, idle-w/work 0.2%, gap 0.98 ms |
| davros-cuda | 16 | 64/64 | 931.5 ± 5.1 | 7.28 | 132 / 871 | 15.2 / 15.7 | 12.1 / 28.8 | 2933 | gpu 85%, cpu 0.5 cores, gpu-busy 86%, cpu0 0%, gpu0 thread 14%, idle-w/work 0.1%, gap 2.10 ms |
