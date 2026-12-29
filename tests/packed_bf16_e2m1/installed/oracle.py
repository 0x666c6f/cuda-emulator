"""Generate little-endian inputs and exact expected words for two packed instructions."""
from bisect import bisect_left
from pathlib import Path
import struct
import sys

FINITE = 0x7f80
E2M1_MAGNITUDES = (0, 0x3800, 0x3c00, 0x3e00, 0x4000, 0x4200, 0x4400, 0x4600)


def units(magnitude):
    """Integer magnitude in units of the smallest BF16 subnormal."""
    exponent, fraction = divmod(magnitude, 128)
    return (128 + fraction) << (exponent - 1) if exponent else fraction


# The virtual next power of two gives the RN overflow midpoint.
LATTICE = tuple(map(units, range(FINITE + 1)))


def add_lane(a, b):
    x, y = a & 0x7fff, b & 0x7fff
    if max(x, y) > FINITE or (x == y == FINITE and a != b):
        return 0x7fff
    if x == FINITE:
        return a
    if y == FINITE:
        return b

    total = (-1 if a >> 15 else 1) * LATTICE[x] + (-1 if b >> 15 else 1) * LATTICE[y]
    if total == 0:
        return 0x8000 if a == b == 0x8000 else 0
    magnitude = abs(total)
    upper = bisect_left(LATTICE, magnitude)
    if upper > FINITE:
        rounded = FINITE
    else:
        lower = upper - 1
        left = magnitude - LATTICE[lower]
        right = LATTICE[upper] - magnitude
        rounded = lower if left < right or (left == right and lower % 2 == 0) else upper
    return (0x8000 if total < 0 else 0) | rounded


def half(code):
    return E2M1_MAGNITUDES[code & 7] | ((code & 8) << 12)


def packed(high, low):
    return (high << 16) | low


def cases():
    anchors = (0, 0x8000, 1, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080,
               0x3b7f, 0x3b80, 0x3b81, 0xbb80, 0x3f7f, 0x3f80, 0x3f81,
               0xbf80, 0xbf81, 0x7b80, 0xfb80, 0x7f7f, 0xff7f, 0x7f80,
               0xff80, 0x7f81, 0xff81, 0x7fc0, 0xffc0, 0xffff)
    pairs = [(a, b) for a in anchors for b in anchors]
    # The half-unit addend crosses alternating even/odd ties throughout
    # the normal range. Test the adjacent addends and both result signs.
    for exponent in range(9, 255):
        for fraction in (0, 1, 126, 127):
            a = (exponent << 7) | fraction
            for neighbor in (-1, 0, 1):
                b = ((exponent - 8) << 7) + neighbor
                pairs.extend(((a, b), (a | 0x8000, b | 0x8000)))
    # Cancellation and the normal/subnormal transition in both directions.
    pairs.extend((a, b) for a in range(0x7c, 0x85) for b in (1, 0x8001, a ^ 0x8000))
    pairs.extend((a, (40503 * a + 17) & 0xffff) for a in range(65536))
    for index, (a, b) in enumerate(pairs):
        c, d = pairs[(index + len(pairs) // 2) % len(pairs)]
        yield packed(c, a), packed(d, b), packed(add_lane(c, d), add_lane(a, b))


def freeze(folder):
    assert [add_lane(0x3f80, x) for x in (0x3b7f, 0x3b80, 0x3b81)] == [0x3f80, 0x3f80, 0x3f81]
    assert add_lane(0x3f81, 0x3b80) == 0x3f82
    assert add_lane(0x7f7f, 0x7b80) == 0x7f80
    assert add_lane(0x8000, 0x8000) == 0x8000
    assert add_lane(0x0080, 0x8001) == 0x007f
    folder.mkdir()
    with (folder / "operands.bin").open("wb") as operands, (folder / "expected.bin").open("wb") as expected:
        for a, b, result in cases():
            operands.write(struct.pack("<II", a, b))
            expected.write(struct.pack("<I", result))
        for code in range(256):
            expected.write(struct.pack("<I", packed(half(code >> 4), half(code & 15))))


def compare(folder, candidate, swap=False):
    count_add = (folder / "operands.bin").stat().st_size // 8
    golden = (folder / "expected.bin").read_bytes()
    actual = candidate.read_bytes()
    assert len(golden) == len(actual) == (count_add + 256) * 4
    failed = False
    for name, start, end in (("bf16x2", 0, count_add), ("e2m1x2", count_add, count_add + 256)):
        mismatches = 0
        asymmetric = 0
        first = None
        for index in range(start, end):
            (want,) = struct.unpack_from("<I", golden, index * 4)
            (got,) = struct.unpack_from("<I", actual, index * 4)
            swapped = packed(want & 0xffff, want >> 16)
            asymmetric += swapped != want
            mismatches += got != want
            target = swapped if swap else want
            if got != target and first is None:
                first = f"{name} row {index-start}: {got:08x}, expected {target:08x}"
        if first is not None:
            print(first, file=sys.stderr)
        failed |= first is not None or not asymmetric or mismatches != (asymmetric if swap else 0)
        print(f"{name}: {end-start} words, {mismatches} mismatches, {asymmetric} asymmetric words")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    action, folder, *args = sys.argv[1:]
    if action == "freeze":
        freeze(Path(folder))
    elif action in ("compare", "swapped"):
        compare(Path(folder), Path(args[0]), action == "swapped")
    else:
        sys.exit("usage: oracle.py freeze|compare|swapped DATA [OUTPUT]")
