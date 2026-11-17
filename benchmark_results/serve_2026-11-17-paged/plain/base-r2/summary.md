| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros | 4 | 64/64 | 70.4 | 0.55 | 1192 / 2443 | 48.0 / 50.1 | 31.0 / 311.2 | 10085 | cpu 13.1 cores, cpu0 100%, idle-w/work 0.0%, barrier 6% |
| davros | 16 | 64/64 | 97.2 | 0.76 | 1564 / 12112 | 149.5 / 155.1 | 72.5 / 340.0 | 10088 | cpu 12.1 cores, cpu0 100%, idle-w/work 0.0%, barrier 6% |
| davros | 32 | 63/64 | 98.2 | 0.77 | 8447 / 29496 | 227.1 / 251.4 | 219.8 / 361.4 | 10284 | cpu 11.9 cores, cpu0 100%, idle-w/work 0.0%, barrier 6% |
