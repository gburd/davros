| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros#e1 | 4 | 128/128 | 43.5 ± 0.9 | 0.34 | 1385 / 3310 | 81.6 / 84.5 | 65.4 / 248.1 | 9897 | cpu 81.6 cores, cpu0 100%, idle-w/work 0.0%, barrier 15% |
| davros#e1 | 16 | 128/128 | 80.4 ± 0.7 | 0.63 | 1789 / 16281 | 177.3 / 182.7 | 102.7 / 260.0 | 10727 | cpu 68.4 cores, cpu0 100%, idle-w/work 0.0%, barrier 18% |
| davros#e1 | 32 | 128/128 | 88.6 ± 0.4 | 0.69 | 9983 / 36427 | 250.5 / 256.2 | 252.4 / 268.6 | 11500 | cpu 63.2 cores, cpu0 100%, idle-w/work 0.0%, barrier 26% |
| davros#e2 | 4 | 128/128 | 35.9 ± 0.4 | 0.28 | 1381 / 3727 | 96.6 / 153.4 | 85.8 / 296.4 | 10491 | cpu 83.6 cores, cpu0 91%, idle-w/work 0.0%, barrier 5% |
| davros#e2 | 16 | 128/128 | 97.3 ± 0.6 | 0.76 | 1687 / 9267 | 132.1 / 180.1 | 97.5 / 296.7 | 11598 | cpu 81.7 cores, cpu0 95%, idle-w/work 0.0%, barrier 6% |
| davros#e2 | 32 | 128/128 | 136.8 ± 0.3 | 1.07 | 2747 / 18864 | 185.9 / 197.0 | 113.1 / 288.1 | 12171 | cpu 78.2 cores, cpu0 97%, idle-w/work 0.0%, barrier 8% |
