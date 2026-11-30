# c7i.8xlarge, 2026-11-30 (review fixes of wip/w7-cpu)

Xeon Platinum 8488C, 16 cores / 32 threads, AMX and AVX-512 VNNI; Ubuntu 24.04, kernel 7.0.0-aws,
gcc 13.3, THP off. Every run is `tools/bench_pp`, 16 threads pinned to cpus 0-15 (one per core),
`make release` (`-march=native`), 6 rounds, the two builds interleaved with the order alternating
per round. The load column is the box's own: nothing else ran on it, and each A/B ran alone.

- `base`: master `8fea55fe` plus `tools/bench_pp.c`.
- `new`: wip/w7-cpu after the review fixes.
- `nt`: `new` with master's `src/transformer/attention.c` (the AVX-512 non-temporal KV stores;
  `objdump` shows 4 `movntps` in its attention.o, none in `new`'s).

| file | what |
|---|---|
| bitnet-ab.txt | BitNet b1.58 2B I2_S, `nt` vs `new`, pp16 and pp512 then tg128 |
| tg-ab.txt | SmolLM2-1.7B Q8_0, `base` vs `new`, pp16 then tg128 (short-context decode) |
| pp-ab.txt | SmolLM2-1.7B Q8_0 and Q4_K_M, `base` vs `new`, pp512 in 128- and 512-row passes, tg32 |
| avx2-ab.txt | as tg-ab.txt with `DAVROS_Q8A_VNNI=0` (the plain AVX2 Q8_0 GEMV) |
