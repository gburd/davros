| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros#a | 1 | 192/192 | 38.4 ± 1.9 | 0.30 | 1120 / 1235 | 17.5 / 20.3 | 16.2 / 30.1 | 537 | cpu 6.6 cores, cpu0 100%, idle-w/work 0.0%, barrier 7% |
| davros#a | 4 | 192/192 | 47.7 ± 1.3 | 0.37 | 2660 / 4484 | 63.5 / 76.1 | 50.6 / 869.1 | 576 | cpu 7.1 cores, cpu0 100%, idle-w/work 0.0%, barrier 5% |
| davros#b | 1 | 192/192 | 37.8 ± 1.8 | 0.30 | 1127 / 1283 | 18.0 / 20.4 | 16.7 / 30.4 | 537 | cpu 6.6 cores, cpu0 100%, idle-w/work 0.0%, barrier 7% |
| davros#b | 4 | 192/192 | 46.7 ± 1.4 | 0.37 | 2807 / 4585 | 65.0 / 75.7 | 51.2 / 925.7 | 576 | cpu 7.1 cores, cpu0 100%, idle-w/work 0.0%, barrier 5% |
