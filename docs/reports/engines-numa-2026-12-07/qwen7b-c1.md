| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros#e1 | 1 | 16/16 | 17.6 ± 0.1 | 0.14 | 1038 / 1091 | 49.0 / 50.3 | 48.2 / 72.9 | 9824 | cpu 90.9 cores, cpu0 100%, idle-w/work 0.0%, barrier 15% |
| davros#e2 | 1 | 16/16 | 17.9 ± 4.9 | 0.14 | 1055 / 1136 | 51.4 / 52.1 | 51.3 / 52.9 | 9962 | cpu 46.4 cores, cpu0 46%, idle-w/work 0.0%, barrier 7% |
