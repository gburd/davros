| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | util |
|---|---|---|---|---|---|---|---|---|
| trtllm | 1 | 64/64 | 66.6 ± 0.1 | 0.52 | 44 / 48 | 14.8 / 14.8 | 14.8 / 17.5 | gpu 100%, cpu 0.0 cores |
| trtllm | 4 | 64/64 | 230.2 ± 0.3 | 1.80 | 154 / 159 | 16.3 / 17.1 | 16.3 / 19.9 | gpu 99%, cpu 0.0 cores |
| trtllm | 16 | 64/64 | 606.8 ± 2.2 | 4.74 | 568 / 585 | 22.0 / 25.9 | 22.0 / 26.6 | gpu 97%, cpu 0.0 cores |
| davros | 1 | 64/64 | 90.0 ± 0.3 | 0.70 | 175 / 178 | 9.8 / 10.0 | 9.8 / 10.5 | gpu 94%, cpu 0.1 cores, gpu-busy 94%, dev-busy 99%, idle-w/work 0.0% |
| davros | 4 | 64/64 | 207.7 ± 0.6 | 1.62 | 267 / 716 | 17.2 / 17.7 | 14.6 / 48.0 | gpu 90%, cpu 0.1 cores, gpu-busy 90%, dev-busy 99%, idle-w/work 0.0% |
| davros | 16 | 64/64 | 300.7 ± 0.4 | 2.35 | 565 / 3389 | 44.7 / 47.7 | 37.2 / 59.3 | gpu 88%, cpu 0.1 cores, gpu-busy 88%, dev-busy 99%, idle-w/work 0.0% |
