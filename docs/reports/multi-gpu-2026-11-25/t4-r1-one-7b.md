| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 16 | 32/32 | 121.0 | 0.95 | 1442 / 9745 | 118.4 / 122.4 | 66.9 / 293.4 | 11276 | gpu 99%, cpu 0.1 cores, gpu-busy 99%, cpu0 0%, gpu0 thread 2%, idle-w/work 0.0%, gap 1.04 ms, drafts kept 100%, draft tokens 2% |
