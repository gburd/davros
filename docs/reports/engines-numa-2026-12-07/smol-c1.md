| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros#e1 | 1 | 16/16 | 50.8 ± 0.2 | 0.40 | 477 / 506 | 15.9 / 16.9 | 15.8 / 22.5 | 2676 | cpu 90.6 cores, cpu0 100%, idle-w/work 0.0%, barrier 15% |
| davros#e2 | 1 | 16/16 | 59.4 ± 15.6 | 0.46 | 407 / 430 | 14.8 / 15.0 | 14.8 / 16.3 | 3202 | cpu 46.4 cores, cpu0 45%, idle-w/work 0.0%, barrier 6% |
| davros#e1b | 1 | 16/16 | 50.7 ± 0.5 | 0.40 | 482 / 493 | 16.0 / 16.8 | 15.9 / 20.8 | 2676 | cpu 91.2 cores, cpu0 100%, idle-w/work 0.0%, barrier 15% |
