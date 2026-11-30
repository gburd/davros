#!/usr/bin/env python3
"""Merge a split GGUF (llama.cpp gguf-split shards) into one file.

Usage: gguf_merge.py <out.gguf> <shard1> <shard2> ...

The first shard's metadata is kept, without its split.* keys; every shard's
tensor infos follow in shard order, with offsets re-laid out at the file's
alignment; then the tensor data is copied in the same order.
"""
import struct
import sys

SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class Reader:
    def __init__(self, path):
        self.f = open(path, "rb")

    def take(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("truncated header")
        return b

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string_raw(self):
        n = self.take(8)
        return n + self.take(struct.unpack("<Q", n)[0])

    def value_raw(self, t):
        if t == 8:
            return self.string_raw()
        if t == 9:
            et = self.take(4)
            n = self.take(8)
            body = b"".join(self.value_raw(struct.unpack("<I", et)[0])
                            for _ in range(struct.unpack("<Q", n)[0]))
            return et + n + body
        return self.take(SCALAR[t])


def parse(path):
    r = Reader(path)
    if r.take(4) != b"GGUF":
        raise ValueError(f"{path}: not GGUF")
    version, n_t, n_kv = r.u32(), r.u64(), r.u64()
    kvs, align = [], 32
    for _ in range(n_kv):
        kraw = r.string_raw()
        traw = r.take(4)
        t = struct.unpack("<I", traw)[0]
        vraw = r.value_raw(t)
        key = kraw[8:].decode()
        if key == "general.alignment":
            align = struct.unpack("<I", vraw)[0]
        kvs.append((key, kraw + traw + vraw))
    tensors = []
    for _ in range(n_t):
        nraw = r.string_raw()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        typ = r.u32()
        off = r.u64()
        tensors.append([nraw, nd, dims, typ, off])
    pos = r.f.tell()
    data_start = (pos + align - 1) // align * align
    r.f.seek(0, 2)
    end = r.f.tell()
    # Each tensor's size is the gap to the next offset (the last: to the file end).
    for i, t in enumerate(tensors):
        nxt = tensors[i + 1][4] if i + 1 < len(tensors) else end - data_start
        t.append(nxt - t[4])
    return version, kvs, tensors, data_start, align, r.f


def main():
    out, shards = sys.argv[1], sys.argv[2:]
    parsed = [parse(p) for p in shards]
    version, kvs, _, _, align, _ = parsed[0]
    kvs = [kv for kv in kvs if not kv[0].startswith("split.")]
    all_t = [(p, t) for p in parsed for t in p[2]]
    hdr = bytearray(b"GGUF" + struct.pack("<IQQ", version, len(all_t), len(kvs)))
    for _, raw in kvs:
        hdr += raw
    off = 0
    for _, t in all_t:
        nraw, nd, dims, typ, _, size = t
        hdr += nraw + struct.pack("<I", nd) + b"".join(struct.pack("<Q", d) for d in dims)
        hdr += struct.pack("<IQ", typ, off)
        off += (size + align - 1) // align * align
    hdr += b"\0" * ((-len(hdr)) % align)
    with open(out, "wb") as o:
        o.write(hdr)
        for p, t in all_t:
            size = t[5]
            p[5].seek(p[3] + t[4])
            left = size
            while left:
                chunk = p[5].read(min(left, 64 << 20))
                if not chunk:
                    raise ValueError("short tensor data")
                o.write(chunk)
                left -= len(chunk)
            o.write(b"\0" * ((-size) % align))
    print(f"{out}: {len(all_t)} tensors, {len(kvs)} keys, {off + len(hdr)} bytes")


if __name__ == "__main__":
    main()
