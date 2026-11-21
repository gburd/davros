| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 146.5 | 1.14 | 53 / 57 | 6.5 / 6.5 | 6.4 / 7.1 | 2903 | gpu 91%, cpu 0.1 cores, gpu-busy 91%, cpu0 0%, gpu0 thread 7%, idle-w/work 0.2%, gap 0.58 ms |
| davros-cuda | 4 | 32/32 | 458.5 | 3.58 | 95 / 206 | 8.0 / 8.2 | 7.4 / 25.2 | 2908 | gpu 88%, cpu 0.3 cores, gpu-busy 88%, cpu0 0%, gpu0 thread 10%, idle-w/work 0.2%, gap 0.96 ms |
| davros-cuda | 16 | 32/32 | 947.0 | 7.40 | 132 / 860 | 15.0 / 15.4 | 11.8 / 28.4 | 2930 | gpu 87%, cpu 0.5 cores, gpu-busy 87%, cpu0 0%, gpu0 thread 14%, idle-w/work 0.1%, gap 2.08 ms |
| vllm | 1 | 32/32 | 94.5 | 0.74 | 30 / 31 | 10.4 / 10.5 | 10.4 / 11.3 | 31 | gpu 100%, cpu 0.0 cores |
| vllm | 4 | 32/32 | 343.4 | 2.68 | 68 / 97 | 11.1 / 11.3 | 11.0 / 12.0 | 31 | gpu 99%, cpu 0.0 cores |
| vllm | 16 | 32/32 | 1056.9 | 8.26 | 258 / 384 | 13.0 / 14.7 | 12.3 / 85.7 | 31 | gpu 95%, cpu 0.0 cores |
