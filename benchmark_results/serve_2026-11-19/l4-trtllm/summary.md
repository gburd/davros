| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 1 | 64/64 | 97.2 ± 0.5 | 0.76 | 159 / 162 | 9.1 / 9.2 | 9.1 / 9.5 | 2557 | gpu 94%, cpu 0.1 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 99%, idle-w/work 0.0% |
| davros | 4 | 64/64 | 259.6 ± 1.0 | 2.03 | 237 / 643 | 13.6 / 13.9 | 11.1 / 41.6 | 2557 | gpu 94%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 99%, idle-w/work 0.0% |
| davros | 16 | 64/64 | 431.4 ± 1.8 | 3.37 | 444 / 2849 | 31.0 / 33.1 | 19.8 / 46.1 | 2557 | gpu 90%, cpu 0.2 cores, gpu-busy 92%, cpu0 0%, gpu0 thread 99%, idle-w/work 0.0% |
| trtllm | 1 | 64/64 | 66.4 ± 0.0 | 0.52 | 44 / 46 | 14.8 / 14.9 | 14.8 / 17.9 | 31 | gpu 100%, cpu 0.0 cores |
| trtllm | 4 | 64/64 | 229.6 ± 0.0 | 1.79 | 157 / 161 | 16.3 / 17.1 | 16.3 / 19.0 | 31 | gpu 99%, cpu 0.0 cores |
| trtllm | 16 | 64/64 | 603.7 ± 0.7 | 4.72 | 587 / 593 | 22.1 / 26.1 | 22.1 / 27.5 | 31 | gpu 98%, cpu 0.0 cores |
