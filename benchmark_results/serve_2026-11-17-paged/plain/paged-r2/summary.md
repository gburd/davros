| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 4 | 64/64 | 77.2 | 0.60 | 1055 / 2288 | 43.8 / 45.2 | 31.0 / 187.1 | 3382 | cpu 14.1 cores, cpu0 100%, idle-w/work 0.0%, barrier 5% |
| davros | 16 | 64/64 | 106.4 | 0.83 | 1433 / 12437 | 137.1 / 140.2 | 68.8 / 217.0 | 6159 | cpu 13.2 cores, cpu0 100%, idle-w/work 0.0%, barrier 5% |
| davros | 32 | 64/64 | 108.4 | 0.85 | 8107 / 30078 | 219.4 / 229.4 | 218.3 / 269.1 | 8840 | cpu 13.1 cores, cpu0 100%, idle-w/work 0.0%, barrier 4% |
