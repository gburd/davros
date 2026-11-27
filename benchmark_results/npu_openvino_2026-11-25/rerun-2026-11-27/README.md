# Rerun with the power-throttling opt-out, wini, 2026-11-27

The first run's servers ran under Windows power throttling (EcoQoS). These files are the rerun
with `wip/w5-win` (master 1ac168f9 plus the opt-out), MSVC 2026 Release, OpenVINO 2026.4.1, the
NPU graphs from w5-ov's warm cache (135M Q8_0 and 1.7B Q8_0; 135M Q4_0 compiled once first).
Every run held wini's benchmark lock, High performance plan, on AC, 8 CPU threads unless named.

- `pf135-*`, `pf135q4-*`, `pf17-*`: `../srvcmp.py`, one CPU-only and one `--device openvino`
  server per round, 3 rounds alternated (`<cpu|npu>-r<round>.json`). `pf135t4-*`: the same at
  4 threads.
- `sv135.json`, `sv17.json`: `../bench_ov.py` (port 8566), `--parallel 4`, c1 and c4, 3 rounds
  alternated; 135M 400-word prompts, 64 out, 8 requests a level; 1.7B 200-word prompts, 32
  out, 4 requests a level.
