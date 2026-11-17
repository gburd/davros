| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 4 | 32/32 | 54.4 | 0.42 | 1129 / 10250 | 58.5 / 92.4 | 36.4 / 266.6 | 4763 | cpu 14.4 cores, cpu0 100%, idle-w/work 0.0%, barrier 5% |
| davros | 16 | 32/32 | 79.2 | 0.62 | 2740 / 18513 | 174.3 / 183.8 | 78.4 / 292.4 | 6539 | cpu 13.9 cores, cpu0 100%, idle-w/work 0.0%, barrier 3% |
