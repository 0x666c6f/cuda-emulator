"""Generate golden bits with exact fractions and squared-midpoint rounding."""
from pathlib import Path
import struct
from rational import decode, rn, F

X, Z, U = 0x3f8bb138, 0x3fc7b478, 0x3f800000
cases = [
    ("zero", {}),
    ("root_only", {0: 0x3abd5000}),
    ("fused_overlap", {0: 0xbef95330, 256: 0xbf30de1c}),
]
for q in (0x3e8858cd, 0x3e8858dc):
    for name, pos in (("warp", (0, 2, 1)), ("block", (32, 0, 64)),
                      ("masked", (0, 2, 1, 63)), ("upper", (256, 258, 257, 63))):
        cases.append((f"{name}_{q:08x}", dict(zip(pos, (X, Z, q, U)))))
ROWS = [[sparse.get(j, 0) for j in range(512)] for _, sparse in cases]


def add(a, b):
    return rn(decode(a) + decode(b))


def warp_tree(lanes, offsets, lane=0):
    if not offsets:
        return lanes[lane]
    rest, offset = offsets[:-1], offsets[-1]
    return add(warp_tree(lanes, rest, lane), warp_tree(lanes, rest, lane ^ offset))


def trace(row, mode):
    values = list(map(decode, row))
    # Two columns per thread, with an explicit round after each fused step.
    lane = [rn(decode(rn(x*x)) + y*y) for x, y in zip(values[:256], values[256:])]
    offsets = (1, 2, 4, 8, 16) if mode == 1 else (16, 8, 4, 2, 1)
    warps = [warp_tree(lane[i:i+32], offsets) for i in range(0, 256, 32)]
    total = 0
    for partial in reversed(warps) if mode == 2 else warps:
        total = add(total, partial)
    arg = add(rn(decode(total) / 512), rn(F(1, 1000000)))
    root = rn(decode(arg), root=True)
    split = rn(1 / decode(root))
    direct = rn(1 / decode(arg), root=True)
    bf16 = [rn(decode(rn(x * decode(r))), 7) for r in (split, direct) for x in values]
    return tuple(warps + [total, arg, root, split, direct] + bf16)


def main():
    nominal = [trace(row, 0) for row in ROWS]
    assert nominal[1][13] == 0x3fb9 and nominal[1][13+512] == 0x3fb8
    for mode in (1, 2):
        changed = masked = 0
        for (name, _), row, want in zip(cases, ROWS, nominal):
            got = trace(row, mode)
            changed += got != want
            masked += got[:8] != want[:8] and got[8:] == want[8:]
            if name.startswith(("masked_", "upper_")) and mode == 1:
                assert got[:8] != want[:8] and got[8:] == want[8:] and want[8] == 0x409646f4
            if name.startswith("block_") and mode == 2:
                assert got[:8] == want[:8] and got[8] != want[8]
        print(f"Order control {mode}: {changed} changed traces, {masked} detected only at warp partials")
    packs = [struct.pack("<512I", *row) for row in ROWS]
    expect = [struct.pack("<1037I", *trace(row, mode)) for mode in range(3) for row in ROWS]
    Path("inputs.bin").write_bytes(b"".join(packs))
    Path("expect.bin").write_bytes(b"".join(expect))
    for (name, _), words in zip(cases, nominal):
        print(name, *(f"{w:08x}" for w in words[:13]))
    print(f"{len(ROWS)} inputs, {len(expect)} traces, {1037*len(expect)} expected words")


if __name__ == "__main__":
    main()
