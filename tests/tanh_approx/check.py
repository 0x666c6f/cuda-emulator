"""python3 -IB check.py PROGRAM             tanh_approx.h's 65,536 words of each type against words.txt (a GB10's), and against the rules
python3 -IB check.py --freeze HALF BF16   prints words.txt from two files of a GPU's answers, 65,536 words of 16 bits each

words.txt has a SHA-256 for each type and, bit for bit, the words where something happens. The rest is told by rules(): tanh from decimals of 40 digits, cut off or rounded.
One bit is then turned in a word that words.txt lists and in one that it does not, and both have to be noticed."""
import collections, hashlib, pathlib, struct, subprocess, sys
from decimal import Decimal as D, getcontext
getcontext().prec = 40
TYPES = {"half": 10, "bf16": 7}
FILE = pathlib.Path(__file__).with_name("words.txt")


def nearest_and_cut(w, M):
    """tanh of a word without its sign, up to infinity: rounded once to nearest, ties to even, and cut off toward zero"""
    bias = (1 << 14 - M) - 1; e, m = w >> M, w & (1 << M) - 1
    if not w or e == 2 * bias + 1: return (0, 0) if not w else (bias << M, bias << M)
    x = D(m + (1 << M if e else 0)) * D(2) ** (max(e, 1) - bias - M)
    if x > 40: return bias << M, (bias << M) - 1                     # below 1 by less than any place
    y = x - x ** 3 / 3 + 2 * x ** 5 / 15 if x < D("1e-6") else 1 - 2 / ((2 * x).exp() + 1)
    k = max(e, 1) - bias
    if x < D("1e-13"): return w, w - 1                                # the cube is below what 40 digits hold for sure
    while k > 1 - bias and y < D(2) ** k: k -= 1
    q = y / D(2) ** (k - M); low = int(q); code = (k + bias - 1 << M) + low
    return code + (q - low > D("0.5")), code                          # no tie: tanh of these is not rational


def rules(g, M):
    """How many of the 65,536 words are what, for a table of answers"""
    inf = (1 << 15 - M) - 1 << M; one = (1 << 14 - M) - 1 << M; C = collections.Counter(); single = []
    for w in range(0x8000):
        a, b = g[w], g[w | 0x8000]
        if w > inf: C["NaN is 7fff"] += (a == 0x7FFF) + (b == 0x7FFF); continue
        C["odd"] += 2 * (b == a | 0x8000); near, cut = nearest_and_cut(w, M)
        if a == near: C["nearest"] += 2
        if a != near: C["one place below nearest"] += 2 * (a == near - 1); C["the cut, not nearest"] += 2 * (a == cut)
        if a != near and a != cut: C["a place below the cut"] += 2 * (a == cut - 1); single.append(w)
    return C, single


def listed(g, M):
    inf = (1 << 15 - M) - 1 << M; one = (1 << 14 - M) - 1 << M; near = [nearest_and_cut(w, M) for w in range(inf + 1)]
    low = next(w for w in range(1, inf) if g[w] != near[w][0]); high = next(w for w in range(low, inf) if g[w] == one)
    odd = [w for w in range(low, high) if g[w] != near[w][1]]        # beside the cut
    edge = [0, 1, (1 << M) - 1, 1 << M, low - 1, low, low + 1, one - 1, one, one + 1, high - 1, high, high + 1, inf - 1, inf, inf + 1, inf + (1 << M - 1), 0x7FFF]
    return [s | w for w in sorted({*edge, *odd}) for s in (0, 0x8000)]


def wrong(t, g, golden):
    sha, words, counts = golden[t]; M = TYPES[t]; out = [f"{t} {w:04x} is {g[w]:04x}, the GB10 has {want:04x}" for w, want in words.items() if g[w] != want]
    if hashlib.sha256(struct.pack("<65536H", *g)).hexdigest() != sha: out.append(f"{t}: not the GB10's words")
    C, _ = rules(g, M)
    if dict(C) != counts: out.append(f"{t}: {dict(C)}, and not {counts}")
    return out


def main():
    read = lambda b: list(struct.unpack("<65536H", b))
    if sys.argv[1] == "--freeze":
        for t, f in zip(TYPES, sys.argv[2:]):
            g = read(pathlib.Path(f).read_bytes()); print("sha", t, hashlib.sha256(struct.pack("<65536H", *g)).hexdigest())
            for k, v in rules(g, TYPES[t])[0].items(): print("count", t, v, k)
            for w in listed(g, TYPES[t]):
                n = "-" if (w & 0x7FFF) > (1 << 15 - TYPES[t]) - 1 << TYPES[t] else f"{nearest_and_cut(w & 0x7FFF, TYPES[t])[0] | w & 0x8000:04x}"
                print("word", t, f"{w:04x} {g[w]:04x} {n}")
        return 0
    golden = {t: ["", {}, {}] for t in TYPES}
    for line in FILE.read_text().splitlines():
        kind, t, *v = line.split(maxsplit=2)[:2] + line.split()[2:]
        if kind == "sha": golden[t][0] = v[0]
        elif kind == "count": golden[t][2][" ".join(v[1:])] = int(v[0])
        else: golden[t][1][int(v[0], 16)] = int(v[1], 16)
    bad = []
    for t in TYPES:
        g = read(subprocess.run([sys.argv[1], t], stdout=subprocess.PIPE, check=True, timeout=60).stdout); bad += wrong(t, g, golden)
        inside = next(iter(w for w in golden[t][1] if g[w] != w and g[w] & 0x7FFF)); outside = next(w for w in range(0x3C00, 0x8000) if w not in golden[t][1])
        for w in (inside, outside):
            g[w] ^= 1; n = len(wrong(t, g, golden)); g[w] ^= 1
            if n < (3 if w == inside else 2): bad.append(f"{t}: one turned bit in {w:04x} gives {n} complaints")
        print(f"{t}: 65,536 words, {len(golden[t][1])} of them listed, {golden[t][2]['one place below nearest']:,} below the nearest number")
    print(*bad, f"{len(bad)} wrong", sep="\n")
    return bool(bad)


if __name__ == "__main__": sys.exit(main())
