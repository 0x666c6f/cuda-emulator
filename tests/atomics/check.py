# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py PROGRAM          compares the program's answers with the rules below and with golden.txt
python3 -IB check.py --freeze OUTPUT  prints golden.txt from the output of a run on the GPU

The rules are written from CUDA's documentation with Python's own numbers, and share nothing with emu/atomics.h.
golden.txt has a SHA-256 for each function and memory, of the answers a GB10 gave for 16,384 inputs."""
import hashlib, math, pathlib, struct, subprocess, sys

COUNT, RULED = 16384, range(0, 16384, 5)  # inputs behind a digest, and those of them that also go through the rules
M64 = 2**64 - 1
EDGES = [0, 1, 2, 0xFFFFFFFF, 0x7FFFFFFF, 0x80000000, 0x80000001, 0x007FFFFF, 0x00800000, 0x00800001, 0x807FFFFF, 0x80800000, 0x3F800000, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF,
         0x7F800000, 0xFF800000, 0x7F800001, 0xFFC12345, 0x73000000, 0x33800000, 0xFFFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0x8000000000000001,
         0x000FFFFFFFFFFFFF, 0x0010000000000000, 0x800FFFFFFFFFFFFF, 0x8010000000000000, 0x3FF0000000000000, 0xBFF0000000000000, 0x7FEFFFFFFFFFFFFF, 0xFFEFFFFFFFFFFFFF,
         0x7FF0000000000000, 0xFFF0000000000000, 0x7FF0000000000001, 0xFFF8123456789ABC, 0x7FE0000000000000, 0x3CA0000000000000, 0x100000000, 0xFFFF, 0x3400000000800000, 0xB400000080800001]


def mixed(x):
    x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9 & M64
    x = (x ^ x >> 27) * 0x94D049BB133111EB & M64
    return x ^ x >> 31


def given(i):
    if i < 44 * 44: return EDGES[i % 44], EDGES[i // 44], EDGES[i % 44] if i % 3 else EDGES[(i // 44 + 1) % 44]
    u, v, w = (mixed(i * 3 + k) for k in (1, 2, 3))
    word, value, compare = u, v, u if w % 2 else w
    if i % 8 == 1: value = u + v % 5 - 2 & M64
    if i % 8 == 2: word, value = u & 255, v & 255; compare = word if w % 2 else w & 255
    if i % 8 == 3: value = u ^ 0x8000000080000000 ^ v & 0x0010000000800000 ^ w & 15
    if i % 8 == 4: word, value = u & 0x801FFFFF80FFFFFF, v & 0x801FFFFF80FFFFFF
    if i % 8 == 5: value = (u & 0x7FF000007F800000) + (v & 0x803FFFFF81FFFFFF) & M64
    return word, value, compare


# The bits of a type, and whether it is signed or a number with a point.
TYPES = {"int": (32, "s"), "unsigned": (32, "u"), "long long": (64, "s"), "unsigned long long": (64, "u"), "float": (32, "f"), "double": (64, "f"), "unsigned short": (16, "u")}
def signed(v, bits): return v - (1 << bits) if v >> bits - 1 & 1 else v


def total(a, b, bits, shared):
    """The sum of two numbers with a point, rounded once, to nearest. In global memory a GB10 takes subnormal numbers of 32 bits as zeros of their sign, and gives none."""
    code, word = ("<f", "<I") if bits == 32 else ("<d", "<Q")
    flush = (lambda v: v if v >> 23 & 255 else v & 1 << 31) if bits == 32 and not shared else lambda v: v
    x, y = (struct.unpack(code, struct.pack(word, flush(v)))[0] for v in (a, b))
    if x + y != x + y: return nan(a, b, bits, x, y, shared)
    s = x + y  # for 32 bits exact enough: 53 bits are more than twice 24 and two, so the second rounding changes nothing
    try: return flush(struct.unpack(word, struct.pack(code, s))[0])
    except OverflowError: return (0x7F800000 if s > 0 else 0xFF800000)


def nan(a, b, bits, x, y, shared):
    """Which NaN comes out is no rule of IEEE 754. It is what the GB10 gave: one alone for float. For double the one in shared memory, made quiet, before the added one;
    in global memory the added one before the one there, as it is."""
    if bits == 32: return 0x7FFFFFFF
    if x == x and y == y: return 0xFFF8000000000000
    if shared: return a | 1 << 51 if x != x else b | 1 << 51
    return b if y != y else a


def rule(name, bits, kind, old, v, c, shared):
    """The word behind the call. The function gives the word before it."""
    top, s = (1 << bits) - 1, lambda x: signed(x, bits) if kind == "s" else x
    f = name.replace("_block", "").replace("_system", "")[6:]
    if f == "Add": return total(old, v, bits, shared) if kind == "f" else old + v & top
    if f == "Sub": return old - v & top
    if f == "Exch": return v
    if f == "Min": return min(old, v, key=s)
    if f == "Max": return max(old, v, key=s)
    if f == "Inc": return 0 if old >= v else old + 1
    if f == "Dec": return v if old == 0 or old > v else old - 1
    if f == "And": return old & v
    if f == "Or": return old | v
    if f == "Xor": return old ^ v
    if f == "CAS": return v if old == c else old


def answers(out):
    at = 0
    while at < len(out):
        end = out.index(b"\n", at)
        yield out[at:end].decode(), out[end + 1:end + 1 + 16 * COUNT]
        at = end + 1 + 16 * COUNT


def main():
    if sys.argv[1] == "--freeze":
        for name, words in answers(pathlib.Path(sys.argv[2]).read_bytes()): print(hashlib.sha256(words).hexdigest(), name)
        return 0
    out = subprocess.run([sys.argv[1], "0", str(COUNT)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=60).stdout
    golden = dict(reversed(line.split(" ", 1)) for line in pathlib.Path(__file__).with_name("golden.txt").read_text().splitlines())
    inputs, seen, wrong = [(i, *given(i)) for i in RULED], [], []
    for name, words in answers(out):
        seen.append(name)
        call, memory = name.rsplit(", ", 1)
        f, of = call.split(" ", 1)
        bits, kind = TYPES[of]
        for i, word, value, compare in inputs:
            old, low = word & (1 << bits) - 1, (1 << bits) - 1
            new = rule(f, bits, kind, old, value & low, compare & low, memory == "shared")
            got = struct.unpack_from("<QQ", words, 16 * i)
            if got != (old, word - old + new):
                wrong.append(f"{name}: {word:016X} with {value:016X} ({compare:016X}) is {got[0]:X} {got[1]:X}, by the rule {old:X} {word - old + new:X}")
                break
        if hashlib.sha256(words).hexdigest() != golden.get(name): wrong.append(f"{name}: not the answers of the GPU")
    if sorted(seen) != sorted(golden) or len(set(seen)) != len(seen): wrong.append("not the same functions as in golden.txt")
    print(*wrong[:40], f"{len(seen)} functions and memories: {len(seen) * COUNT:,} answers against the GPU's digests, {len(seen) * len(inputs):,} against the rules, {len(wrong)} wrong", sep="\n")
    return bool(wrong)


if __name__ == "__main__": sys.exit(main())
