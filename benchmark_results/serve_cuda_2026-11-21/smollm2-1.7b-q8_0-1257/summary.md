| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 1 | 64/64 | 100.7 ± 0.7 | 0.79 | 99 / 101 | 9.2 / 9.3 | 9.2 / 9.8 | 2561 | gpu 93%, cpu 0.1 cores, gpu-busy 93%, cpu0 0%, gpu0 thread 5%, idle-w/work 0.1%, gap 0.65 ms |
| davros | 4 | 64/64 | 286.1 ± 3.5 | 2.24 | 191 / 395 | 12.6 / 12.9 | 11.3 / 49.3 | 2561 | gpu 92%, cpu 0.2 cores, gpu-busy 93%, cpu0 0%, gpu0 thread 6%, idle-w/work 0.1%, gap 0.98 ms |
| davros | 16 | 64/64 | 529.5 ± 6.6 | 4.14 | 269 / 1700 | 26.8 / 27.9 | 19.3 / 56.0 | 2570 | gpu 93%, cpu 0.2 cores, gpu-busy 92%, cpu0 0%, gpu0 thread 6%, idle-w/work 0.1%, gap 1.99 ms |
| davros-cuda | 1 | 64/64 | 102.6 ± 0.4 | 0.80 | 79 / 87 | 9.2 / 9.3 | 9.2 / 9.8 | 2649 | gpu 93%, cpu 0.1 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 5%, idle-w/work 0.1%, gap 0.62 ms |
| davros-cuda | 4 | 64/64 | 299.5 ± 1.2 | 2.34 | 151 / 323 | 12.3 / 12.5 | 11.3 / 40.6 | 2668 | gpu 93%, cpu 0.2 cores, gpu-busy 93%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.1%, gap 0.92 ms |
| davros-cuda | 16 | 64/64 | 539.8 ± 2.4 | 4.22 | 221 / 1370 | 26.4 / 27.3 | 21.8 / 48.5 | 2700 | gpu 92%, cpu 0.2 cores, gpu-busy 93%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.1%, gap 2.04 ms |
