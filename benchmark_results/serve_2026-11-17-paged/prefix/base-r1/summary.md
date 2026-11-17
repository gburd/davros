| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 4 | 32/32 | 49.0 | 0.38 | 1211 / 11195 | 66.0 / 95.5 | 42.3 / 289.2 | 5572 | cpu 14.5 cores, cpu0 100%, idle-w/work 0.0%, barrier 6% |
| davros | 16 | 32/32 | 50.9 | 0.40 | 9118 / 44143 | 217.8 / 272.8 | 230.4 / 332.4 | 12850 | cpu 13.8 cores, cpu0 100%, idle-w/work 0.0%, barrier 4% |
