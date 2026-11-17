| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 4 | 32/32 | 54.4 | 0.43 | 1127 / 10033 | 58.9 / 90.4 | 36.5 / 265.7 | 4667 | cpu 14.3 cores, cpu0 100%, idle-w/work 0.0%, barrier 6% |
| davros | 16 | 32/32 | 74.0 | 0.58 | 2865 / 20302 | 190.3 / 192.1 | 86.2 / 332.1 | 6539 | cpu 13.3 cores, cpu0 100%, idle-w/work 0.0%, barrier 11% |
