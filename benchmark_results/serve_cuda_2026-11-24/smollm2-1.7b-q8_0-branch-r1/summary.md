| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |
|---|---|---|---|---|---|---|---|---|---|
| davros-cuda | 1 | 32/32 | 108.5 | 0.85 | 64 / 69 | 9.0 / 9.2 | 9.0 / 10.0 | 2654 | gpu 94%, cpu 0.1 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 4%, idle-w/work 0.1%, gap 0.52 ms, drafts kept 16%, draft tokens 4% |
| davros-cuda | 4 | 32/32 | 311.9 | 2.44 | 110 / 265 | 12.0 / 12.5 | 11.1 / 32.9 | 2708 | gpu 93%, cpu 0.2 cores, gpu-busy 94%, cpu0 0%, gpu0 thread 6%, idle-w/work 0.1%, gap 0.76 ms, drafts kept 7%, draft tokens 1% |
| davros-cuda | 16 | 32/32 | 621.4 | 4.85 | 190 / 1163 | 23.2 / 24.0 | 19.3 / 40.3 | 2716 | gpu 92%, cpu 0.3 cores, gpu-busy 91%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.1%, gap 1.69 ms, drafts kept 31%, draft tokens 1% |
| davros-cuda | 32 | 32/32 | 618.2 | 4.83 | 2159 / 4366 | 23.1 / 24.0 | 19.3 / 40.5 | 2722 | gpu 92%, cpu 0.3 cores, gpu-busy 91%, cpu0 0%, gpu0 thread 8%, idle-w/work 0.1%, gap 2.11 ms, drafts kept 16%, draft tokens 0% |
