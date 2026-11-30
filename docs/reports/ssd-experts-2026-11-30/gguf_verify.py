#!/usr/bin/env python3
"""Check a merged GGUF against its shards: every tensor's name, type, shape and
first/middle/last 64 KiB must match.

Usage: gguf_verify.py <merged.gguf> <shard1> <shard2> ...
"""
import sys

from gguf_merge import parse


def chunks(p, t):
    size = t[5]
    out = []
    for at in (0, size // 2, max(size - 65536, 0)):
        p[5].seek(p[3] + t[4] + at)
        out.append(p[5].read(min(65536, size - at)))
    return out


def main():
    merged = parse(sys.argv[1])
    shards = [parse(s) for s in sys.argv[2:]]
    src = [(p, t) for p in shards for t in p[2]]
    if len(src) != len(merged[2]):
        sys.exit(f"tensor count {len(merged[2])} != {len(src)}")
    for (p, t), m in zip(src, merged[2]):
        if t[0] != m[0] or t[1:4] != m[1:4] or t[5] > m[5]:
            sys.exit(f"tensor info differs: {t[0][8:]!r}")
        if chunks(p, t) != chunks(merged, m[:5] + [t[5]]):
            sys.exit(f"tensor data differs: {t[0][8:]!r}")
    print(f"ok: {len(src)} tensors")


if __name__ == "__main__":
    main()
