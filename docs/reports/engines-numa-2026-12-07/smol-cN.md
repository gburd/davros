| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros#e1 | 4 | 128/128 | 92.0 ± 0.7 | 0.72 | 707 / 1610 | 38.1 / 39.8 | 30.5 / 122.8 | 3423 | cpu 83.0 cores, cpu0 100%, idle-w/work 0.0%, barrier 24% |
| davros#e1 | 16 | 128/128 | 137.5 ± 2.9 | 1.07 | 1033 / 8804 | 105.4 / 107.3 | 66.2 / 158.4 | 6199 | cpu 72.2 cores, cpu0 100%, idle-w/work 0.0%, barrier 27% |
| davros#e1 | 32 | 128/128 | 147.9 ± 0.5 | 1.16 | 5615 / 21070 | 156.0 / 167.6 | 153.6 / 186.1 | 8880 | cpu 70.0 cores, cpu0 100%, idle-w/work 0.0%, barrier 27% |
| davros#e2 | 4 | 128/128 | 116.3 ± 7.3 | 0.91 | 523 / 1449 | 27.7 / 66.6 | 24.4 / 116.4 | 4671 | cpu 82.3 cores, cpu0 92%, idle-w/work 0.0%, barrier 6% |
| davros#e2 | 16 | 128/128 | 250.7 ± 6.1 | 1.96 | 771 / 3750 | 49.8 / 73.5 | 36.0 / 133.5 | 8344 | cpu 82.7 cores, cpu0 95%, idle-w/work 0.1%, barrier 7% |
| davros#e2 | 32 | 128/128 | 319.7 ± 2.0 | 2.50 | 1201 / 7661 | 80.6 / 87.6 | 50.4 / 133.6 | 10237 | cpu 81.0 cores, cpu0 100%, idle-w/work 0.1%, barrier 7% |
| davros#e1b | 4 | 128/128 | 91.9 ± 0.7 | 0.72 | 702 / 1629 | 38.1 / 40.0 | 30.6 / 122.7 | 3423 | cpu 82.6 cores, cpu0 100%, idle-w/work 0.0%, barrier 24% |
| davros#e1b | 16 | 128/128 | 145.8 ± 9.0 | 1.14 | 976 / 8529 | 99.3 / 101.6 | 62.6 / 149.7 | 6199 | cpu 71.4 cores, cpu0 100%, idle-w/work 0.0%, barrier 28% |
| davros#e1b | 32 | 128/128 | 151.9 ± 4.4 | 1.19 | 5554 / 20325 | 151.9 / 162.9 | 151.4 / 185.4 | 8879 | cpu 68.7 cores, cpu0 100%, idle-w/work 0.0%, barrier 29% |
