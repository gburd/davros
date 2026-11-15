| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | util |
|---|---|---|---|---|---|---|---|---|
| davros | 1 | 64/64 | 39.8 ± 0.1 | 0.31 | 753 / 811 | 19.2 / 19.7 | 18.2 / 20.9 | cpu 14.6 cores, dev-busy 100%, idle-w/work 0.0%, barrier 4% |
| davros | 4 | 64/64 | 66.0 ± 0.9 | 0.52 | 1252 / 3054 | 51.3 / 53.7 | 34.2 / 325.5 | cpu 13.4 cores, dev-busy 100%, idle-w/work 0.0%, barrier 7% |
| davros | 16 | 64/64 | 90.6 ± 0.6 | 0.71 | 2358 / 13586 | 141.4 / 161.4 | 73.1 / 357.7 | cpu 12.3 cores, dev-busy 100%, idle-w/work 0.0%, barrier 6% |
| llama | 1 | 64/64 | 44.9 ± 0.1 | 0.35 | 609 / 626 | 17.6 / 18.0 | 17.6 / 18.6 | cpu 15.7 cores |
| llama | 4 | 64/64 | 66.5 ± 0.2 | 0.52 | 2436 / 2573 | 41.4 / 42.9 | 41.0 / 44.7 | cpu 15.6 cores |
| llama | 16 | 62/64 | 80.9 ± 0.1 | 0.63 | 5073 / 9993 | 154.9 / 174.3 | 109.8 / 2245.7 | cpu 15.5 cores |
