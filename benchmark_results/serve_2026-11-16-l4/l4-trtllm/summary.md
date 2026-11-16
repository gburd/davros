| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | util |
|---|---|---|---|---|---|---|---|---|
| davros | 1 | 64/64 | 95.0 ± 0.3 | 0.74 | 157 / 159 | 9.4 / 9.5 | 9.3 / 9.9 | gpu 92%, cpu 0.1 cores, gpu-busy 92%, dev-busy 99%, idle-w/work 0.0% |
| davros | 4 | 64/64 | 246.6 ± 0.6 | 1.93 | 237 / 641 | 14.4 / 14.7 | 12.0 / 41.3 | gpu 88%, cpu 0.1 cores, gpu-busy 88%, dev-busy 100%, idle-w/work 0.0% |
| davros | 16 | 64/64 | 401.6 ± 0.9 | 3.14 | 463 / 2921 | 33.2 / 35.6 | 23.2 / 48.1 | gpu 83%, cpu 0.2 cores, gpu-busy 83%, dev-busy 99%, idle-w/work 0.0% |
| trtllm | 1 | 64/64 | 66.5 ± 0.0 | 0.52 | 44 / 45 | 14.8 / 14.8 | 14.8 / 17.1 | gpu 100%, cpu 0.0 cores |
| trtllm | 4 | 64/64 | 230.2 ± 0.1 | 1.80 | 153 / 156 | 16.3 / 17.1 | 16.3 / 19.9 | gpu 99%, cpu 0.0 cores |
| trtllm | 16 | 64/64 | 605.9 ± 0.4 | 4.73 | 580 / 583 | 22.0 / 26.0 | 22.0 / 25.5 | gpu 98%, cpu 0.0 cores |
