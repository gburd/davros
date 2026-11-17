| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 4 | 32/32 | 49.5 | 0.39 | 1209 / 10999 | 65.4 / 93.9 | 42.0 / 288.2 | 5572 | cpu 14.5 cores, cpu0 100%, idle-w/work 0.0%, barrier 5% |
| davros | 16 | 32/32 | 50.9 | 0.40 | 9185 / 44028 | 218.8 / 273.3 | 230.9 / 332.9 | 12850 | cpu 13.8 cores, cpu0 100%, idle-w/work 0.0%, barrier 5% |
