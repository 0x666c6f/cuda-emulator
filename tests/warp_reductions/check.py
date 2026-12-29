# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py PROGRAM    the words of every lane against the rules below, in five warp orders, and then the cases that the program judges itself

The rules are written from CUDA's documentation with Python's own integers, and share nothing with the emulator."""
from functools import reduce
import os, struct, subprocess, sys

CASES, M32, M64, ABSENT = 2048, 2**32 - 1, 2**64 - 1, 0xA5A5A5A5
EDGES = [0, 1, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFF, 0xFFFFFFFE, 0x55555555]


def signed(v): return v - 2**32 if v >> 31 else v


NAMES = {
    "add unsigned": lambda v: sum(v) & M32, "add int": lambda v: sum(map(signed, v)) & M32,
    "min unsigned": min, "min int": lambda v: min(v, key=signed), "max unsigned": max, "max int": lambda v: max(v, key=signed),
    "and": lambda v: reduce(lambda a, b: a & b, v), "or": lambda v: reduce(lambda a, b: a | b, v), "xor": lambda v: reduce(lambda a, b: a ^ b, v),
}


def mixed(x):
    x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9 & M64
    x = (x ^ x >> 27) * 0x94D049BB133111EB & M64
    return x ^ x >> 31


def word(c, warp, lane):
    r = mixed(c << 16 | warp << 8 | lane)
    return [r & M32, EDGES[r % 8], r % 7 - 3 & M32, mixed(c) & M32][c // 8 % 4]


def groups(c, warp):
    """The groups of a warp, as sets of lanes. A lane in none takes no part."""
    r, lanes = mixed(2**32 + c * 4 + warp), range(32)
    half, other = ({n for n in lanes if r >> k + n & 1} for k in (0, 32))
    rest, kind = set(lanes) - half, c % 8
    if kind == 0: return [set(lanes)]
    if kind == 1: return [half, rest]
    if kind == 2: return [a & b for a in (half, rest) for b in (other, set(lanes) - other)]
    if kind == 3: return [{n} for n in lanes]
    if kind == 4: return [half]
    if kind == 5: return [set(lanes) - {c // 8 % 32}]
    if kind == 6: return [{n, n + 1} for n in range(0, 32, 2)]
    return [set(range(16)), set(range(16, 32))]


def expected():
    want, masks = [], set()
    for c in range(CASES):
        rows = [[ABSENT] * 64 for _ in NAMES]
        for warp in (0, 1):
            for lanes in filter(None, groups(c, warp)):
                masks.add(sum(1 << n for n in lanes))
                words = [word(c, warp, n) for n in sorted(lanes)]
                for row, rule in zip(rows, NAMES.values()):
                    result = rule(words)
                    for n in lanes: row[32 * warp + n] = result
        want += [w for row in rows for w in row]
    return want, masks


def main():
    want, masks = expected()
    wrong, names = 0, list(NAMES)
    for seed, order in enumerate(("legacy", "ascending", "descending", "seeded:4", "interleaved:5")):
        out = subprocess.run([sys.argv[1], "values", str(seed + 1)], stdout=subprocess.PIPE, timeout=60, env={**os.environ, "CUDA_EMU_WARP_ORDER": order}).stdout
        got = struct.unpack(f"<{len(out) // 4}I", out)
        if len(got) != len(want):
            print(f"{order}: {len(got)} words, not {len(want)}")
            wrong += 1
            continue
        if list(got) == want: continue  # the search below is slow, and only names what is unlike
        for k, name in enumerate(names):
            at = [i for i in range(len(want)) if i // 64 % len(names) == k and got[i] != want[i]]
            if at:
                print(f"{order}: {name}: {len(at)} words, first case {at[0] // 64 // len(names)}, thread {at[0] % 64}: {got[at[0]]:08X}, by the rule {want[at[0]]:08X}")
                wrong += 1
    cases = subprocess.run([sys.argv[1], "cases"], capture_output=True, text=True, timeout=100)
    print(cases.stdout + cases.stderr, end="")
    print(f"{len(names)} declarations, {len(masks)} masks, {5 * len(want):,} words against the rules, {wrong} wrong")
    return bool(wrong or cases.returncode)


if __name__ == "__main__": sys.exit(main())
