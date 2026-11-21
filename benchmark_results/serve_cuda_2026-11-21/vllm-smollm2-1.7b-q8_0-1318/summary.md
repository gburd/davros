| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 103.2 | 0.81 | 77 / 84 | 9.2 / 9.2 | 9.1 / 9.7 | 2648 | gpu 93%, cpu 0.1 cores, gpu-busy 93%, cpu0 0%, gpu0 thread 5%, idle-w/work 0.1%, gap 0.63 ms |
| davros-cuda | 4 | 32/32 | 301.9 | 2.36 | 149 / 317 | 12.2 / 12.4 | 11.2 / 39.7 | 2667 | gpu 92%, cpu 0.2 cores, gpu-busy 92%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.1%, gap 0.98 ms |
| davros-cuda | 16 | 32/32 | 550.4 | 4.30 | 220 / 1348 | 25.9 / 26.8 | 21.2 / 48.3 | 2698 | gpu 91%, cpu 0.3 cores, gpu-busy 92%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.1%, gap 2.23 ms |
| vllm | 1 | 32/32 | 67.4 | 0.53 | 42 / 44 | 14.6 / 14.6 | 14.6 / 15.5 | 31 | gpu 100%, cpu 0.0 cores |
| vllm | 4 | 32/32 | 228.1 | 1.78 | 164 / 167 | 16.4 / 17.2 | 16.4 / 17.4 | 31 | gpu 99%, cpu 0.0 cores |
| vllm | 16 | 32/32 | 591.3 | 4.62 | 414 / 596 | 23.7 / 26.5 | 22.8 / 124.4 | 31 | gpu 97%, cpu 0.0 cores |
