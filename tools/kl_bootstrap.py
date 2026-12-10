#!/usr/bin/env python3
"""kl_bootstrap.py A.kl B.kl [--chunk 255] [--reps 10000] [--seed 1]

A paired bootstrap of the mean KL divergence of two runs scored against
the same base (tools/kl_divergence --kl-out: each scored row's KL as a
little-endian f32, in the same row order). Resamples whole chunks (rows of
one chunk are correlated), --chunk rows each (n_ctx - 1 - n_ctx / 2: 255
for 512), and prints each run's mean, the mean of B - A, and its 95%
interval. B is no worse than A at 95% when the interval's upper end is at
or below 0, or when it contains 0 (no difference resolved).
"""
import argparse
import random
import struct
import sys


def load(path):
    with open(path, "rb") as f:
        data = f.read()
    return list(struct.unpack("<%df" % (len(data) // 4), data))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--chunk", type=int, default=255)
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1)
    o = ap.parse_args()
    a, b = load(o.a), load(o.b)
    if len(a) != len(b) or len(a) % o.chunk:
        sys.exit("%s: %d rows, %s: %d rows; need equal counts, a multiple of --chunk %d"
                 % (o.a, len(a), o.b, len(b), o.chunk))
    n = len(a) // o.chunk
    # Per chunk: the sum of B - A over its rows; the mean over rows is their total over n rows.
    diff = [sum(b[i] - a[i] for i in range(c * o.chunk, (c + 1) * o.chunk)) for c in range(n)]
    rows = n * o.chunk
    mean = sum(diff) / rows
    rng = random.Random(o.seed)
    boots = sorted(sum(diff[rng.randrange(n)] for _ in range(n)) / rows for _ in range(o.reps))
    lo, hi = boots[int(0.025 * o.reps)], boots[int(0.975 * o.reps) - 1]
    print("chunks %d, rows %d" % (n, rows))
    print("mean KL  A %.4e  B %.4e" % (sum(a) / rows, sum(b) / rows))
    print("B - A    %+.4e  95%% [%+.4e, %+.4e]" % (mean, lo, hi))
    verdict = ("B better" if hi < 0 else "B worse" if lo > 0 else "no difference resolved")
    print("verdict  %s" % verdict)


if __name__ == "__main__":
    main()
