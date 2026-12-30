"""Extract RSQ boundary words from the authenticated full GB10 capture."""
from hashlib import sha256
import mmap
from pathlib import Path
import struct
import sys

N = 1 << 23
WORD = struct.Struct("<I")
HEADER = struct.Struct("<4I")


def main():
    source, output = map(Path, sys.argv[1:])
    mantissas = sorted({0, 1, N-2, N-1, 0x3fffff, 0x400000, 0x400001}
                       | {f for k in range(64) for d in (-2, -1, 0, 1, 2, 65536)
                          if 0 <= (f := (k << 17) + d) < N})
    assert source.stat().st_size == 2315280384
    with source.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        assert sha256(data).hexdigest() == "2dd79f2b1ff7bda94cc5f79cca5db56739cac79b8a8ad6f6b94569ed00ba68bd"
        offset = 0
        columns = {}
        for j in range(512):
            group = 127+j if j < 2 else j-2 if j < 129 else j
            for op in range(3):
                b, o, kind, value = HEADER.unpack_from(data, offset)
                assert (group, op) == (b, o) and kind in (0, 1, 2)
                offset += HEADER.size
                if kind == 2:
                    assert offset + N*4 <= len(data) and WORD.unpack_from(data, offset)[0] == value
                    if op == 2:
                        columns[group] = (offset, 0)
                    offset += N*4
                elif op == 2:
                    columns[group] = (columns[127 if group & 1 else 128][0] if kind == 1 else None, value)
        assert offset == len(data)

        def lookup(group, fraction):
            start, value = columns[group]
            return (value + (0 if start is None else WORD.unpack_from(data, start + 4*fraction)[0])) & 0xffffffff

        raw = b"".join(struct.pack("<2I", group*N+f, lookup(group, f))
                       for group in range(512) for f in mantissas)
    output.write_bytes(raw)
    print(f"{len(raw)//8} retained RSQ input/output rows")
    print(sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
