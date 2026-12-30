"""python3 -IB capture.py manifest                       writes input.bin, source.h and capture.json, with the digest that each declaration must have
python3 -IB capture.py verify ANSWERS                  every lane against the oracle, which goes over the lanes of a mask one by one in Python's integers
python3 -IB capture.py controls ANSWERS OPERAND MASK SIGN     three builds with a fault, and faults put into the good file, are refused"""
import array, collections, hashlib, json, pathlib, random, struct, sys
HERE = pathlib.Path(__file__).resolve().parent; BLOCKS, BLOCK = 512, 64; CASES = BLOCKS * BLOCK // 32; FULL = 2**32 - 1; ABSENT = 0xEEEEEEEE; REC = struct.Struct("<12sII")
signed = lambda w: w - 2**32 if w >> 31 else w
def each(f, key=lambda w: w):
    def over(words):
        r = words[0]
        for w in words[1:]: r = f(r, w, key)
        return r
    return over
DECLARATIONS = [("and_u32", "unsigned __reduce_and_sync(unsigned, unsigned)", each(lambda a, b, k: a & b)), ("or_u32", "unsigned __reduce_or_sync(unsigned, unsigned)", each(lambda a, b, k: a | b)),
                ("min_u32", "unsigned __reduce_min_sync(unsigned, unsigned)", each(lambda a, b, k: b if k(b) < k(a) else a)), ("max_u32", "unsigned __reduce_max_sync(unsigned, unsigned)", each(lambda a, b, k: b if k(b) > k(a) else a)),
                ("min_s32", "int __reduce_min_sync(unsigned, int)", each(lambda a, b, k: b if k(b) < k(a) else a, signed)), ("max_s32", "int __reduce_max_sync(unsigned, int)", each(lambda a, b, k: b if k(b) > k(a) else a, signed))]
EDGES = [0, 1, 2, 0x7FFFFFFE, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFE, 0xFFFFFFFF]


def cases():
    """for each warp: kind of mask, the mask of each lane, kind of words, the words"""
    r = random.Random(20261229); out = []
    def groups(kind, c):
        if kind == "full": return [FULL]
        if kind == "halves": return [0xFFFF, 0xFFFF0000]
        if kind == "even and odd": return [0x55555555, 0xAAAAAAAA]
        if kind == "quarters": return [0xFF << 8 * k for k in range(4)]
        if kind == "pairs": return [3 << 2 * k for k in range(16)]
        if kind == "each lane alone": return [1 << k for k in range(32)]
        if kind == "all but one": return [FULL ^ 1 << c % 32]
        if kind == "one lane, the others absent": return [1 << c % 32]
        if kind == "one group, the others absent":
            while not (m := r.getrandbits(32) & r.getrandbits(32) if c & 1 else r.getrandbits(32)): pass
            return [m]
        k = r.randint(2, 6); own = [r.randrange(k + (kind == "some groups, some absent")) for _ in range(32)]; return [m for g in range(k) if (m := sum(1 << i for i in range(32) if own[i] == g))]
    KINDS = ["full", "halves", "even and odd", "quarters", "pairs", "each lane alone", "all but one", "one lane, the others absent", "one group, the others absent", "groups at random", "some groups, some absent", "full"]
    def words(kind, c, lanes):
        if kind == "random": return [r.getrandbits(32) for _ in range(32)]
        if kind == "edges": return [r.choice(EDGES) for _ in range(32)]
        if kind == "small, of both signs": return [r.randint(-9, 9) & FULL for _ in range(32)]
        if kind == "one for all": return [EDGES[c % 9]] * 32
        w = [0] * 32   # one lane of each group decides, for one of the operations
        for m in lanes:
            L = [i for i in range(32) if m >> i & 1]; d = r.choice(L); a, b = ((FULL ^ 1 << r.randrange(32), FULL), (1 << r.randrange(32), 0), (0x7FFFFFFF, 0x80000000), (0x80000000, 0x7FFFFFFF), (0, 1), (FULL, FULL - 1))[c % 6]
            for i in L: w[i] = a if i == d else b
        return w
    WORDS = ["random", "edges", "small, of both signs", "one lane decides", "one lane decides", "one lane decides", "one for all"]
    for c in range(CASES):
        k, v = KINDS[c % 12], WORDS[c % 7]; g = groups(k, c // 12); w = words(v, c // 7, g); m = [next((x for x in g if x >> i & 1), 0) for i in range(32)]; out.append((k, m, v, w))
    return out


def oracle(C, f):
    out = array.array("I")
    for _, m, _, w in C: out.extend(f([w[j] for j in range(32) if x >> j & 1]) if x else ABSENT for x in m)
    return out


def manifest():
    C = cases()
    for _, m, _, _ in C:   # every call is allowed: a lane is in its own mask, and all lanes of a mask have that mask
        if any(x and (not x >> i & 1 or any(m[j] != x for j in range(32) if x >> j & 1)) for i, x in enumerate(m)): sys.exit("a mask that is not allowed")
    data = array.array("I", [x for c in C for x in c[3]]).tobytes() + array.array("I", [x for c in C for x in c[1]]).tobytes(); (HERE / "input.bin").write_bytes(data)
    s = hashlib.sha256((HERE / "kernel.cu").read_bytes() + data).digest()
    (HERE / "source.h").write_text(f"// Written by capture.py.\nconstexpr int kBlocks = {BLOCKS}, kBlock = {BLOCK};\nstatic const unsigned char kSource[32] = {{" + ", ".join(map(str, s)) + "};\n")
    rows = [{"number": i, "record": n, "declaration": d, "header": "crt/sm_80_rt.h", "sha256": hashlib.sha256(oracle(C, f).tobytes()).hexdigest()} for i, (n, d, f) in enumerate(DECLARATIONS)]
    kinds = collections.Counter(c[0] for c in C); masks = {x for c in C for x in c[1] if x}
    (HERE / "capture.json").write_text(json.dumps({"source": s.hex(), "warps": CASES, "masks": dict(kinds), "words": dict(collections.Counter(c[2] for c in C)), "absent lane": "eeeeeeee, as it was", "records": rows}, indent=1) + "\n")
    print(f"6 declarations, {CASES} warps, {len(masks)} different masks, {sum(1 for c in C for x in c[1] if x)} calls each and {sum(1 for c in C for x in c[1] if not x)} absent lanes")


def fnv(d, h=0xCBF29CE484222325):
    for w in array.array("I", d): h = (h ^ w) * 0x100000001B3 & 2**64 - 1
    return h


def wrong(d, C=None):
    """declaration -> the threads that are wrong; ValueError if the file is not one record for each"""
    want = json.loads((HERE / "capture.json").read_text()); C = C or cases(); at, out, n = 40, {}, 32 * CASES; size = REC.size + 4 * n + 8
    if d[:8] != b"REDCAP01" or d[8:40].hex() != want["source"]: raise ValueError("of another kernel or input")
    for r, (name, _, f) in zip(want["records"], DECLARATIONS):
        if len(d) < at + size: raise ValueError(f"omitted or cut: {name}")
        got = REC.unpack_from(d, at); body = d[at:at + size - 8]
        if got != (name.encode().ljust(12, b"\0"), r["number"], n): raise ValueError(f"omitted: {name}, {got[0].decode().strip(chr(0))} is in its place")
        if fnv(body) != struct.unpack_from("<Q", d, at + size - 8)[0]: raise ValueError(f"changed: {name}")
        w = array.array("I", body[REC.size:]); good = oracle(C, f); out[name] = [t for t in range(n) if w[t] != good[t]]
        if (not out[name]) != (hashlib.sha256(w.tobytes()).hexdigest() == r["sha256"]): raise ValueError("capture.json is not of this oracle")
        at += size
    if at != len(d): raise ValueError("there twice, or more than the records")
    return out


def controls(good, operand, mask, sign):
    C = cases(); say = lambda w: ", ".join(f"{k} {len({t // 32 for t in v})}" for k, v in w.items())
    if any(wrong(good, C).values()): sys.exit("the good file is not good")
    for what, d, clean in (("the wrong operand", operand, ()), ("a mask without one lane", mask, ()), ("the other sign", sign, ("and_u32", "or_u32"))):
        w = wrong(d, C)
        if what.startswith("a mask"):   # a lane that is gone wrote nothing: count the lanes that are left, by their values
            at = lambda k: 40 + [x[0] for x in DECLARATIONS].index(k) * (REC.size + 128 * CASES + 8) + REC.size
            w = {k: [t for t in v if struct.unpack_from("<I", d, at(k) + 4 * t)[0] != ABSENT] for k, v in w.items()}
        if any(bool(v) == (k in clean) for k, v in w.items()): sys.exit(f"{what}: not seen where it should be: {say(w)}")
        print(f"a build with {what}: warps found of {CASES}: {say(w)}")
    size = REC.size + 128 * CASES + 8; cut = [good[40 + i * size:40 + (i + 1) * size] for i in range(6)]; n = 0
    def no(parts, says):
        try: w = wrong(good[:40] + b"".join(parts), C)
        except ValueError as e: ok = says in str(e)
        else: ok = says == "value" and sum(map(len, w.values())) == 1
        if not ok: sys.exit(f"not found: {says}")
        return 1
    for i in range(6):
        n += no(cut[:i] + cut[i + 1:], "omitted"); n += no(cut[:i + 1] + cut[i:], "omitted" if i < 5 else "twice"); n += no(cut[:i] + [cut[i][:-4]], "cut")
        for t in (0, 31, 32 * CASES - 1): b = bytearray(cut[i][:-8]); b[REC.size + 4 * t] ^= 1; n += no(cut[:i] + [bytes(b) + struct.pack("<Q", fnv(bytes(b)))] + cut[i + 1:], "value")
    print(f"{n} files with a record omitted, doubled or cut, or one wrong bit with a hash that fits: all refused")


if __name__ == "__main__":
    f = [pathlib.Path(x).read_bytes() for x in sys.argv[2:]]
    try:
        if sys.argv[1] == "manifest": manifest()
        elif sys.argv[1] == "controls": controls(*f)
        else:
            w = wrong(f[0])
            if any(w.values()): C = cases(); sys.exit("\n".join(f"{k}: {len(v)} lanes wrong, first thread {v[0]}, {C[v[0] // 32][0]}, {C[v[0] // 32][2]}" for k, v in w.items() if v))
            print(f"{len(w)} declarations: all {32 * CASES} lanes of each are right")
    except ValueError as e: sys.exit(f"refused: {e}")
