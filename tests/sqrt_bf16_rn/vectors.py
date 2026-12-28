"""Integer distance and squared-midpoint oracles on a uniform grid of 2^-149."""
import hashlib
from pathlib import Path
import struct
import subprocess
import sys

INF = 0x7f800000
SIGN = 0x80000000
INPUT = struct.Struct("=III")
OUTPUT = struct.Struct("=IIII")


def units(u):
    # Nonnegative finite binary32. Use the virtual endpoint 2^128 for INF.
    e, frac = divmod(u, 1 << 23)
    return ((1 << 23) + frac) << (e - 1) if e else frac


def root(u):
    if u in (0, SIGN, INF):
        return u
    if u > INF:
        return 0x7fffffff
    # Search all positive result encodings by their squared values.
    target = units(u) << 149
    a, b = 0, INF
    while b - a > 1:
        c = (a + b) // 2
        if units(c)**2 <= target:
            a = c
        else:
            b = c
    middle = (units(a) + units(b))**2
    return b if 4 * target > middle else a


def bf(u):
    mag = u & (SIGN - 1)
    if mag > INF:
        return 0x7fff
    if mag == INF:
        return u >> 16
    x = units(mag)
    lower = mag // 65536
    win = min((lower, lower + 1), key=lambda h: (abs(units(h << 16) - x), h % 2))
    return win | ((u & SIGN) >> 16)


def landmarks():
    # Fixed independent anchors for the grid oracle, including invalid results
    # under the emulator's local canonical NaN policy.
    for u, r, h in (
        (0x00000000, 0x00000000, 0x0000),
        (0x80000000, 0x80000000, 0x8000),
        (0x00000001, 0x1a3504f3, 0x0000),
        (0x00800000, 0x20000000, 0x0080),
        (0x40000000, 0x3fb504f3, 0x4000),
        (0xbf800000, 0x7fffffff, 0xbf80),
        (0x7f7fffff, 0x5f7fffff, 0x7f80),
        (0x7f800000, 0x7f800000, 0x7f80),
        (0xff800000, 0x7fffffff, 0xff80),
        (0x7f800001, 0x7fffffff, 0x7fff),
        (0xffc00042, 0x7fffffff, 0x7fff),
    ):
        if (root(u), bf(u)) != (r, h):
            raise ValueError(hex(u))
    for u, h in ((0x00008000, 0), (0x00008001, 1), (0x007f8000, 0x80),
                 (0x3f808000, 0x3f80), (0x3f818000, 0x3f82),
                 (0xbf818000, 0xbf82), (0x7f7f8000, 0x7f80)):
        if bf(u) != h:
            raise ValueError(hex(u))


def generate():
    roots = [0, SIGN, INF, SIGN | INF, 0x3f800000, 0xbf800000, 0x40000000,
             0x7f7fffff, 0x7f800001, 0xff800001, 0x7fc12345, 0xffc00042]
    for e in range(255):
        roots.extend((e << 23) + f for f in (0, 1, 2, 0x3fffff, 0x400000, 0x7ffffe, 0x7fffff))
    for k in range(23):
        roots.extend([(1 << k) - 1, 1 << k, (1 << k) + 1])
    seed = 2128
    for _ in range(8192):
        seed = (1664525 * seed + 1013904223) % (1 << 32)
        roots.append(seed)
    sqrt = [(u, root(u)) for u in dict.fromkeys(roots)]
    raw, want = bytearray(), bytearray()
    for hi in range(65536):
        for lo in (0, 0x7fff, 0x8000, 0x8001, 0xffff):
            a = (hi << 16) | lo
            b = a ^ 0xbfc12345
            x, y = sqrt[(len(raw) // INPUT.size) % len(sqrt)]
            p, q = bf(a), bf(b)
            raw.extend(INPUT.pack(x, a, b))
            want.extend(OUTPUT.pack(y, p, q, p * 65536 + q))
    return raw, want, len(sqrt)


def main():
    landmarks()
    raw, want, n = generate()
    for name, buf in [('inputs', raw), ('expected', want)]:
        print(name, len(buf), hashlib.sha256(buf).hexdigest())
    print(n, 'distinct radicands,', len(raw) // INPUT.size, 'records, four host modes')
    if sys.argv[1] == '--freeze':
        for name, data in [('operands', raw), ('expected', want)]:
            with (Path(sys.argv[2]) / (name + '.bin')).open('xb') as f:
                f.write(data)
        return
    p = subprocess.run([sys.argv[1]], input=raw, capture_output=True, timeout=30)
    if p.returncode or p.stderr or len(p.stdout) != len(want):
        raise SystemExit((p.returncode, p.stderr[:200], len(p.stdout)))
    if p.stdout != want:
        k = next(i for i, (x, y) in enumerate(zip(p.stdout, want)) if x != y) // OUTPUT.size
        raise SystemExit(f"record {k}, input {INPUT.unpack_from(raw, k * INPUT.size)}, "
                         f"got {OUTPUT.unpack_from(p.stdout, k * OUTPUT.size)}, "
                         f"expected {OUTPUT.unpack_from(want, k * OUTPUT.size)}")
    print("All scalar and packed words agree")


if __name__ == '__main__':
    main()
