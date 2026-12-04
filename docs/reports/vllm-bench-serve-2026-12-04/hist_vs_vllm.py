#!/usr/bin/env python3
"""hist_vs_vllm.py: row 2-02. For one `vllm bench serve` run against davros, the client's
percentiles (TTFT, ITL, TPOT, E2E: p50, p90, p99) next to the bucket of the davros histogram
(the delta of /metrics scraped before and after the run) that each percentile falls in.
"Within one bucket" holds when the client's value lies in the bucket the server's histogram puts
that percentile in, or in a neighbouring one.

Usage: hist_vs_vllm.py <vllm result .json> <metrics before> <metrics after>
"""
import json
import re
import sys

PAIRS = [("ttft", "davros_time_to_first_token_seconds"),
         ("itl", "davros_inter_token_latency_seconds"),
         ("tpot", "davros_request_time_per_output_token_seconds"),
         ("e2el", "davros_e2e_request_latency_seconds")]


def buckets(path, name):
    """{le: cumulative count} of histogram name (no labels besides le)."""
    out = {}
    pat = re.compile(r'^' + re.escape(name) + r'_bucket\{le="([^"]+)"\} (\S+)$')
    for line in open(path):
        m = pat.match(line.strip())
        if m:
            le = float("inf") if m.group(1) == "+Inf" else float(m.group(1))
            out[le] = float(m.group(2))
    return out


def bucket_of(cum, q):
    """Index of the bucket (sorted bounds) holding quantile q of the cumulative counts."""
    bounds = sorted(cum)
    total = cum[bounds[-1]]
    for i, b in enumerate(bounds):
        if cum[b] >= q * total:
            return i, bounds
    return len(bounds) - 1, bounds


def main():
    res = json.load(open(sys.argv[1]))
    ok = True
    print("| metric | pct | client ms | server bucket (s) | client bucket (s) | within one |")
    print("|---|---|---|---|---|---|")
    for short, name in PAIRS:
        before, after = buckets(sys.argv[2], name), buckets(sys.argv[3], name)
        if not after:
            print(f"| {short} | - | - | no {name} | - | - |")
            continue
        cum = {b: after[b] - before.get(b, 0.0) for b in after}
        for p in (50, 90, 99):
            ms = res.get(f"p{p}_{short}_ms")
            if ms is None:
                continue
            i, bounds = bucket_of(cum, p / 100.0)
            j = next(k for k, b in enumerate(bounds) if ms / 1000.0 <= b)
            near = abs(i - j) <= 1
            ok = ok and near
            lo = bounds[i - 1] if i else 0.0
            clo = bounds[j - 1] if j else 0.0
            server_b, client_b = f"({lo:g}, {bounds[i]:g}]", f"({clo:g}, {bounds[j]:g}]"
            print(f"| {short} | p{p} | {ms:.1f} | {server_b} | {client_b} | "
                  f"{'yes' if near else 'NO'} |")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
