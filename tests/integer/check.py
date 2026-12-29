"""python3 -IB check.py PROGRAM          compares the program's answers with the rules below, and with golden.txt if it is there
python3 -IB check.py --freeze OUTPUT  prints golden.txt from the output of a run on the GPU

The rules are written from CUDA's documentation with Python's own integers, and share nothing with emu/integer.h.
golden.txt is to have a SHA-256 for each function, of the answers a GB10 gives for 16,384 inputs."""
import hashlib, pathlib, subprocess, sys

COUNT, RULED = 16384, 1536  # inputs behind a digest, and inputs of those that also go through the rules
M32, M64 = 2**32 - 1, 2**64 - 1
EDGES = [0, 1, 2, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x10000, 0x7F7F7F7F, 0x80808080, 0x7FFF7FFF, 0x80008000, 0x80007FFF, 0x007FFFFF, 0x00800000, 0x00FFFFFF,
         0x01010101, 0x00010001, 0x55555555, 0xAAAAAAAA, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFF00FF00, 0xFFFEFFFE, 0xFEFEFEFE, 0xFFFFFFFE, 0xFFFFFFFF, 31, 32]


def mixed(x):
    x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9 & M64
    x = (x ^ x >> 27) * 0x94D049BB133111EB & M64
    return x ^ x >> 31


def given(i):
    if i < 4096:
        return EDGES[i % 32], EDGES[(i >> 5) % 32], EDGES[((i >> 10) * 9 + i) % 32], EDGES[((i >> 7) + 5) % 32]
    u, v = mixed(i * 2 + 1), mixed(i * 2 + 2)
    a, b, c, d = u & M32, u >> 32, v & M32, v >> 32
    if i % 4 == 1: a, b, c = a & c, b & d, c & 63
    if i % 4 == 2:
        b = a + (b & 0x01010101) - (c & 0x01000100) & M32
        c = a ^ d & 0x00010001
    if i % 4 == 3: a, c = EDGES[(u >> 8) % 32], EDGES[(v >> 8) % 32]
    return a, b, c, d


def signed(v, bits): return v - (1 << bits) if v >> (bits - 1) & 1 else v
def split(v, bits, s): return [signed(v >> k & (1 << bits) - 1, bits) if s else v >> k & (1 << bits) - 1 for k in range(0, 32, bits)]
def glue(parts, bits): return sum((int(p) & (1 << bits) - 1) << bits * k for k, p in enumerate(parts))
def held(v, bits, s): return max(-(1 << bits - 1), min((1 << bits - 1) - 1, v)) if s else max(0, min((1 << bits) - 1, v))
def text(v, bits): return format(v, f"0{bits}b")
def away(total): return (abs(total) + 1) // 2 * (1 if total >= 0 else -1)


def fns(mask, base, offset):
    if offset == 0: return base if mask >> base & 1 else M32
    there = [k for k in (range(base, 32) if offset > 0 else range(base, -1, -1)) if mask >> k & 1]
    return there[abs(offset) - 1] if len(there) >= abs(offset) else M32


def rules():
    r, s32 = {}, lambda v: signed(v, 32)
    first = lambda v, bits: text(v, bits)[::-1].find("1") + 1
    r["__ffs"] = lambda a, b, c, d: first(a, 32)
    r["__ffsll"] = lambda a, b, c, d: first(b << 32 | a, 64)
    r["__popcll"] = lambda a, b, c, d: text(b << 32 | a, 64).count("1")
    r["__clzll"] = lambda a, b, c, d: (text(b << 32 | a, 64) + "1").index("1")
    r["__brev"] = lambda a, b, c, d: int(text(a, 32)[::-1], 2)
    r["__brevll"] = lambda a, b, c, d: int(text(b << 32 | a, 64)[::-1], 2)
    r["__fns"] = lambda a, b, c, d: fns(a, b % 32, c % 71 - 35)
    for bits in (16, 32, 64):
        r[f"__nv_bswap{bits}"] = lambda a, b, c, d, n=bits // 8: int.from_bytes(((b << 32 | a) & (1 << 8 * n) - 1).to_bytes(n, "little"), "big")
    r["__mulhi"] = lambda a, b, c, d: s32(a) * s32(b) // 2**32 & M32
    r["__umulhi"] = lambda a, b, c, d: a * b // 2**32
    r["__mul64hi"] = lambda a, b, c, d: signed(b << 32 | a, 64) * signed(d << 32 | c, 64) // 2**64 & M64
    r["__umul64hi"] = lambda a, b, c, d: (b << 32 | a) * (d << 32 | c) // 2**64
    r["__mul24"] = lambda a, b, c, d: signed(a % 2**24, 24) * signed(b % 2**24, 24) & M32
    r["__umul24"] = lambda a, b, c, d: (a % 2**24) * (b % 2**24) & M32
    r["__sad"] = lambda a, b, c, d: abs(s32(a) - s32(b)) + c & M32
    r["__usad"] = lambda a, b, c, d: abs(a - b) + c & M32
    r["__hadd"] = lambda a, b, c, d: (s32(a) + s32(b)) // 2 & M32
    r["__rhadd"] = lambda a, b, c, d: (s32(a) + s32(b) + 1) // 2 & M32
    r["__uhadd"] = lambda a, b, c, d: (a + b) // 2
    r["__urhadd"] = lambda a, b, c, d: (a + b + 1) // 2
    dot = lambda x, y, c: sum(p * q for p, q in zip(x, y)) + c & M32
    for u, s in (("", True), ("_u", False)):
        r["__dp4a" + u] = lambda a, b, c, d, s=s: dot(split(a, 8, s), split(b, 8, s), c)
        r["__dp2a_lo" + u] = lambda a, b, c, d, s=s: dot(split(a, 16, s), split(b, 8, s)[:2], c)
        r["__dp2a_hi" + u] = lambda a, b, c, d, s=s: dot(split(a, 16, s), split(b, 8, s)[2:], c)
    r["__funnelshift_l"] = lambda a, b, c, d: ((b << 32 | a) << c % 32) >> 32 & M32
    r["__funnelshift_lc"] = lambda a, b, c, d: ((b << 32 | a) << min(c, 32)) >> 32 & M32
    r["__funnelshift_r"] = lambda a, b, c, d: (b << 32 | a) >> c % 32 & M32
    r["__funnelshift_rc"] = lambda a, b, c, d: (b << 32 | a) >> min(c, 32) & M32
    compare = {"eq": lambda x, y: x == y, "ne": lambda x, y: x != y, "ge": lambda x, y: x >= y, "gt": lambda x, y: x > y, "le": lambda x, y: x <= y, "lt": lambda x, y: x < y}
    for n, bits in ((2, 16), (4, 8)):
        def one(name, f): r[f"__v{name}{n}"] = lambda a, b, c, d, f=f, w=bits: glue([f(x) for x in split(a, w, True)], w)
        def two(name, s, f): r[f"__v{name}{n}"] = lambda a, b, c, d, f=f, s=s, w=bits: glue([f(x, y) for x, y in zip(split(a, w, s), split(b, w, s))], w)
        one("abs", abs); one("absss", lambda x, w=bits: held(abs(x), w, True)); one("neg", lambda x: -x); one("negss", lambda x, w=bits: held(-x, w, True))
        two("add", False, lambda x, y: x + y); two("sub", False, lambda x, y: x - y); two("haddu", False, lambda x, y: (x + y) // 2)
        two("avgs", True, lambda x, y: away(x + y)); two("avgu", False, lambda x, y: (x + y + 1) // 2)
        for letter, s in (("s", True), ("u", False)):
            two(f"add{letter}s", s, lambda x, y, s=s, w=bits: held(x + y, w, s)); two(f"sub{letter}s", s, lambda x, y, s=s, w=bits: held(x - y, w, s))
            two(f"absdiff{letter}", s, lambda x, y: abs(x - y)); two(f"max{letter}", s, max); two(f"min{letter}", s, min)
            r[f"__vsad{letter}{n}"] = lambda a, b, c, d, s=s, w=bits: sum(abs(x - y) for x, y in zip(split(a, w, s), split(b, w, s)))
            for cc in compare:
                name = cc if cc in ("eq", "ne") else cc + letter
                two("cmp" + name, s, lambda x, y, f=compare[cc]: -f(x, y)); two("set" + name, s, lambda x, y, f=compare[cc]: f(x, y))
    for kind, bits, s in (("s32", 32, True), ("u32", 32, False), ("s16x2", 16, True), ("u16x2", 16, False)):
        def three(name, f): r[name] = lambda a, b, c, d, f=f, w=bits, s=s: glue([f(x, y, z) for x, y, z in zip(split(a, w, s), split(b, w, s), split(c, w, s))], w)
        def wraps(x, y, w=bits, s=s): return split(x + y & (1 << w) - 1, w, s)[0]
        for pick, f in (("max", max), ("min", min)):
            three(f"__vi{pick}3_{kind}", f); three(f"__viadd{pick}_{kind}", lambda x, y, z, f=f, w=wraps: f(w(x, y), z))
            if s:
                three(f"__vi{pick}_{kind}_relu", lambda x, y, z, f=f: max(f(x, y), 0)); three(f"__vi{pick}3_{kind}_relu", lambda x, y, z, f=f: max(f(x, y, z), 0))
                three(f"__viadd{pick}_{kind}_relu", lambda x, y, z, f=f, w=wraps: max(f(w(x, y), z), 0))
            def which(a, b, c, d, f=f, w=bits, s=s):
                x, y = split(a, w, s), split(b, w, s)
                yes = [f(p, q) == p for p, q in zip(x, y)]
                return glue(map(f, x, y), w) | sum(v << 32 + k for k, v in enumerate(reversed(yes)))
            r[f"__vib{pick}_{kind}"] = which
    return r


def answers(out):
    at = 0
    while at < len(out):
        end = out.index(b"\n", at)
        yield out[at:end].decode(), out[end + 1:end + 1 + 8 * COUNT]
        at = end + 1 + 8 * COUNT


def main():
    if sys.argv[1] == "--freeze":
        for name, words in answers(pathlib.Path(sys.argv[2]).read_bytes()): print(hashlib.sha256(words).hexdigest(), name)
        return 0
    out = subprocess.run([sys.argv[1], "0", str(COUNT)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=60).stdout
    file = pathlib.Path(__file__).with_name("golden.txt")
    golden = dict(reversed(line.split()) for line in file.read_text().splitlines()) if file.exists() else None  # not there yet
    known, places = rules(), list(range(0, 4096, 4)) + list(range(4096, 4096 + RULED - 1024))
    inputs, seen, wrong = [given(i) for i in places], set(), []
    for name, words in answers(out):
        seen.add(name)
        for i, x in zip(places, inputs):
            is_, want = int.from_bytes(words[8 * i:8 * i + 8], "little"), known[name](*x)
            if is_ != want:
                wrong.append(f"{name}({', '.join(f'{v:08X}' for v in x)}) is {is_:X}, by the rule {want:X}")
                break
        if golden is not None and hashlib.sha256(words).hexdigest() != golden.get(name): wrong.append(f"{name}: not the answers of the GPU")
    if seen != set(known) or golden is not None and seen != set(golden): wrong.append(f"not the same functions: {sorted(seen ^ set(known) | seen ^ set(golden or known))}")
    print(*wrong, f"{len(seen)} functions: {len(seen) * COUNT if golden else 0:,} answers against the GPU's digests, {len(seen) * len(places):,} against the rules, {len(wrong)} wrong", sep="\n")
    return bool(wrong)


if __name__ == "__main__": sys.exit(main())
