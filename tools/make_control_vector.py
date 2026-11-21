#!/usr/bin/env python3
"""tools/make_control_vector.py — write a llama.cpp control-vector GGUF.

A control vector is a GGUF with one F32 1-D tensor "direction.N" per layer
N (1..n_layers), each n_embd floats, and general.architecture set to
"controlvector" (llama.cpp's cvector-generator writes the same layout). This
writes such a file without gguf-py, for tests and experiments:

  make_control_vector.py OUT --dim D --layers A-B [--value V | --seed S]

--value fills every direction with V; --seed draws each component from a
seeded normal distribution (unit-length rows). Layers are llama.cpp's
indices (1-based, the layer whose output the direction is added to).
"""
import argparse
import math
import random
import struct


def gguf_string(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--dim", type=int, required=True)
    ap.add_argument("--layers", required=True, help="A-B, llama.cpp's 1-based indices")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--value", type=float)
    g.add_argument("--seed", type=int)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.layers.split("-"))
    rng = random.Random(a.seed)
    rows = []
    for n in range(lo, hi + 1):
        if a.value is not None:
            v = [a.value] * a.dim
        else:
            v = [rng.gauss(0.0, 1.0) for _ in range(a.dim)]
            norm = math.sqrt(sum(x * x for x in v))
            v = [x / norm for x in v]
        rows.append((n, v))

    align = 32
    meta = gguf_string("general.architecture") + struct.pack("<I", 8) + gguf_string("controlvector")
    infos, data = b"", b""
    for n, v in rows:
        infos += gguf_string(f"direction.{n}") + struct.pack("<I", 1) + struct.pack("<Q", a.dim)
        infos += struct.pack("<I", 0) + struct.pack("<Q", len(data))   # type F32, offset
        data += struct.pack(f"<{a.dim}f", *v)
        data += b"\0" * (-len(data) % align)
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(rows)) + struct.pack("<Q", 1) + meta + infos
    head += b"\0" * (-len(head) % align)
    with open(a.out, "wb") as f:
        f.write(head + data)


if __name__ == "__main__":
    main()
