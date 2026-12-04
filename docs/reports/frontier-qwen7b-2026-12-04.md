model: qwen2.5-7b-q8_0.gguf

| frontier | davros prefill tok/s | davros decode tok/s | davros probe | llama prefill tok/s | llama decode tok/s | llama probe |
|---|---|---|---|---|---|---|
| 1024 | 161.8 | 11.43 | ok | 98.2 | 11.02 | ok |
| 2048 | 143.5 | 10.59 | ok | 88.4 | 10.68 | ok |
| 4096 | 116.9 | 8.94 | ok | 77.5 | 9.09 | ok |
| 8192 | 81.0 | 7.4 | ok | 61.6 | 8.58 | ok |
| 16384 | 46.1 | 4.91 | ok | 43.4 | 5.89 | ok |
| 32721 | 20.4 | 2.44 | ok | 27.0 | 3.76 | ok |

Run: 2026-12-04, EC2 c7i.4xlarge (Xeon 8488C), us-west-2, both engines pinned to cpus 0-7 with
8 threads, one after the other (davros, then llama-server), never side by side. davros master
ebbec193 (tiled prompt attention, row 3-09, with the sliding-window fix 63aa365a); llama.cpp
7d7f028 `llama-server -np 1`. Context 32768, frontiers doubling from 1024, decode 32,
tools/frontier.py. A frontier's prefill is the added interval only (the earlier part cached).

davros ran with `--step-timeout 3600`. That is a measurement setting, not a production one: at
`--parallel 1` an interval prefills as one generation step, and the default 300 s watchdog ends
the server on the 16k interval (8192 tokens at ~46 tok/s is ~180 s, the 32k one ~800 s).

Noise (A/A: each engine run again from cold over the 1k, 2k and 4k frontiers, fr-out-aa/):
prefill moved 1-4% for davros and 0-1.5% for llama.cpp; decode (32 tokens) moved up to 7% for
davros and 11% for llama.cpp, so the decode columns differ only where they differ by more.
