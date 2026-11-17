| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 4 | 64/64 | 69.6 | 0.54 | 1204 / 2504 | 48.6 / 50.9 | 31.4 / 311.2 | 10085 | cpu 13.1 cores, cpu0 100%, idle-w/work 0.0%, barrier 8% |
| davros | 16 | 64/64 | 97.2 | 0.76 | 1553 / 12300 | 149.4 / 153.9 | 71.5 / 340.0 | 10088 | cpu 12.2 cores, cpu0 100%, idle-w/work 0.0%, barrier 6% |
| davros | 32 | 64/64 | 100.1 | 0.78 | 8328 / 29454 | 225.8 / 250.3 | 218.5 / 360.7 | 10284 | cpu 11.9 cores, cpu0 100%, idle-w/work 0.0%, barrier 6% |
