| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 4 | 64/64 | 76.7 | 0.60 | 1055 / 2357 | 44.1 / 45.5 | 31.0 / 188.3 | 3382 | cpu 14.1 cores, cpu0 100%, idle-w/work 0.0%, barrier 6% |
| davros | 16 | 64/64 | 106.5 | 0.83 | 1419 / 12466 | 137.1 / 139.6 | 72.0 / 216.6 | 6159 | cpu 13.2 cores, cpu0 100%, idle-w/work 0.0%, barrier 5% |
| davros | 32 | 64/64 | 107.4 | 0.84 | 8179 / 30461 | 221.6 / 230.9 | 219.6 / 270.9 | 8840 | cpu 13.0 cores, cpu0 100%, idle-w/work 0.0%, barrier 4% |
