"""python3 -IB capture.py manifest        writes input.bin, source.h and capture.json, with the digest that each column must have
python3 -IB capture.py verify ANSWERS   every lane against the reference, which compares the bits of the lanes of a mask one pair after the other
python3 -IB capture.py controls ANSWERS MASK ANSWER PREDICATE OPERAND     four builds with a fault, and faults put into the good file, are refused"""
import array, collections, hashlib, json, pathlib, random, struct, sys
HERE = pathlib.Path(__file__).resolve().parent; BLOCKS, BLOCK = 256, 64; CASES = BLOCKS * BLOCK // 32; N = 32 * CASES; FULL = 2**32 - 1; ABSENT = 0xEEEEEEEE; REC = struct.Struct("<20sII"); SIZE = REC.size + 4 * N + 8
TYPES = [("uint", "unsigned", 4), ("int", "int", 4), ("ulong", "unsigned long", 8), ("long", "long", 8), ("ulonglong", "unsigned long long", 8), ("longlong", "long long", 8), ("float", "float", 4), ("double", "double", 8)]
COLUMNS = [(f"{k} {n}", f"unsigned __match_{'any' if k == 'any' else 'all'}_sync(unsigned, {t}{'' if k == 'any' else ', int *'})", k, w) for n, t, w in TYPES for k in ("any", "all", "predicate")]
# numbers that are equal and have other bits, or that a comparison of numbers takes for unequal to themselves; at both widths
SPECIAL = [0x0000000000000000, 0x8000000080000000, 0x7FF800007FC00000, 0x7FF800007FC00001, 0xFFF80000FFC00000, 0x7FF000017F800001, 0x7FF000007F800000, 0x0000000100000000, 0x0000000000000001]


def cases():
    """for each warp: kind of mask, the mask of each lane, kind of words, the words"""
    r = random.Random(20261230); out = []
    def groups(kind, c):
        if kind == "full": return [FULL]
        if kind == "halves": return [0xFFFF, 0xFFFF0000]
        if kind == "even and odd": return [0x55555555, 0xAAAAAAAA]
        if kind == "pairs": return [3 << 2 * k for k in range(16)]
        if kind == "each lane alone": return [1 << k for k in range(32)]
        if kind == "all but one": return [FULL ^ 1 << c % 32]
        if kind == "sparse, the others absent":
            m = 0
            while bin(m).count("1") < 1 + c % 6: m |= 1 << r.randrange(32)
            return [m]
        k = r.randint(2, 6); own = [r.randrange(k + (kind == "some groups, some absent")) for _ in range(32)]; return [m for g in range(k) if (m := sum(1 << i for i in range(32) if own[i] == g))]
    KINDS = ["full", "halves", "even and odd", "pairs", "each lane alone", "all but one", "sparse, the others absent", "groups at random", "some groups, some absent", "sparse, the others absent", "full"]
    def words(kind, c, G):
        a = r.getrandbits(64)
        if kind == "equal": return [a if c & 1 else SPECIAL[c // 2 % 9]] * 32
        if kind == "equal in each group":
            w = [r.getrandbits(64) for _ in range(32)]
            for m in G:
                v = r.choice(SPECIAL + [a])
                for i in range(32): w[i] = v if m >> i & 1 else w[i]
            return w
        if kind == "one lane differs in one bit":
            w = [a] * 32
            for m in G: w[r.choice([i for i in range(32) if m >> i & 1])] ^= 1 << r.randrange(64)
            return w
        if kind == "a few values": v = [r.getrandbits(64) for _ in range(r.randint(2, 5))]; return [r.choice(v) for _ in range(32)]
        if kind == "one half of the bits differs": h = 32 * (c & 1); return [a ^ r.randrange(3) << h for _ in range(32)]
        if kind == "special numbers": v = r.sample(SPECIAL, 3); return [r.choice(v) for _ in range(32)]
        return [r.getrandbits(64) for _ in range(32)]
    WORDS = ["equal", "equal in each group", "one lane differs in one bit", "a few values", "one half of the bits differs", "special numbers", "all differ", "equal in each group", "special numbers"]
    for c in range(CASES):
        k, v = KINDS[c % 11], WORDS[c % 9]; g = groups(k, c // 11); w = words(v, c // 9, g); out.append((k, [next((x for x in g if x >> i & 1), 0) for i in range(32)], v, w))
    return out


def reference(C, kind, width):
    out = array.array("I")
    for _, m, _, w in C:
        b = [x & (1 << 8 * width) - 1 for x in w]
        for i in range(32):
            if not m[i]: out.append(ABSENT); continue
            same = 0
            for j in range(32):
                if m[i] >> j & 1 and b[j] == b[i]: same |= 1 << j
            out.append(same if kind == "any" else (m[i] if same == m[i] else 0) if kind == "all" else int(same == m[i]))
    return out


def manifest():
    C = cases()
    for _, m, _, _ in C:   # every call is allowed: a lane is in its own mask, and all lanes of a mask have that mask
        if any(x and (not x >> i & 1 or any(m[j] != x for j in range(32) if x >> j & 1)) for i, x in enumerate(m)): sys.exit("a mask that is not allowed")
    data = array.array("Q", [x for c in C for x in c[3]]).tobytes() + array.array("I", [x for c in C for x in c[1]]).tobytes(); (HERE / "input.bin").write_bytes(data)
    s = hashlib.sha256((HERE / "kernel.cu").read_bytes() + data).digest()
    (HERE / "source.h").write_text(f"// Written by capture.py.\nconstexpr int kBlocks = {BLOCKS}, kBlock = {BLOCK};\nstatic const unsigned char kSource[32] = {{" + ", ".join(map(str, s)) + "};\n")
    R = [reference(C, k, w) for _, _, k, w in COLUMNS]; rows = [{"number": i, "record": n, "declaration": d, "header": "crt/sm_70_rt.h", "sha256": hashlib.sha256(x.tobytes()).hexdigest()} for i, ((n, d, _, _), x) in enumerate(zip(COLUMNS, R))]
    (HERE / "capture.json").write_text(json.dumps({"source": s.hex(), "warps": CASES, "masks": dict(collections.Counter(c[0] for c in C)), "words": dict(collections.Counter(c[2] for c in C)), "absent lane": "eeeeeeee, as it was", "records": rows}, indent=1) + "\n")
    yes = [sum(v == 1 for v in R[i]) for i in (2, 23)]; calls = sum(1 for c in C for x in c[1] if x)
    print(f"{len({r['declaration'] for r in rows})} declarations, {CASES} warps, {len({x for c in C for x in c[1] if x})} masks, {calls} calls each, {N - calls} absent lanes; predicate true for {yes[0]} of 32 bits and {yes[1]} of 64")


def fnv(d, h=0xCBF29CE484222325):
    for w in array.array("I", d): h = (h ^ w) * 0x100000001B3 & 2**64 - 1
    return h


def wrong(d, C, R):
    """column -> the threads that are wrong; ValueError if the file is not one record for each"""
    want = json.loads((HERE / "capture.json").read_text()); at, out = 40, {}
    if d[:8] != b"MATCAP01" or d[8:40].hex() != want["source"]: raise ValueError("of another kernel or input")
    for r, (name, _, _, _), good in zip(want["records"], COLUMNS, R):
        if len(d) < at + SIZE: raise ValueError(f"omitted or cut: {name}")
        body = d[at:at + SIZE - 8]
        if REC.unpack_from(d, at) != (name.encode().ljust(20, b"\0"), r["number"], N): raise ValueError(f"omitted: {name}")
        if fnv(body) != struct.unpack_from("<Q", d, at + SIZE - 8)[0]: raise ValueError(f"changed: {name}")
        w = array.array("I", body[REC.size:]); out[name] = [] if w == good else [t for t in range(N) if w[t] != good[t]]
        if (not out[name]) != (hashlib.sha256(w.tobytes()).hexdigest() == r["sha256"]): raise ValueError("capture.json is not of this reference")
        at += SIZE
    if at != len(d): raise ValueError("there twice, or more than the records")
    return out


def controls(good, mask, answer, predicate, operand):
    C = cases(); R = [reference(C, k, w) for _, _, k, w in COLUMNS]
    if any(wrong(good, C, R).values()): sys.exit("the good file is not good")
    word = lambda d, name, t: struct.unpack_from("<I", d, 40 + [c[0] for c in COLUMNS].index(name) * SIZE + REC.size + 4 * t)[0]
    w = wrong(answer, C, R)
    if any(v != ([] if k.startswith("predicate") else [1234]) for k, v in w.items()): sys.exit("the corrupted mask was not found as it is")
    print("a mask with one bit turned in thread 1234: found in all 16 mask columns, in that thread alone")
    w = wrong(predicate, C, R)
    if any(v != ([1234] if k.startswith("predicate") else []) for k, v in w.items()): sys.exit("the wrong predicate was not found as it is")
    print("a predicate turned in thread 1234: found in all 8 predicate columns, in that thread alone")
    for what, d in (("groups without their highest lane", mask), ("another word in the lowest lane of each group", operand)):
        w = {k: len({t // 32 for t in v if word(d, k, t) != ABSENT}) for k, v in wrong(d, C, R).items()}   # by the values of lanes that took part
        if not all(w.values()): sys.exit(f"{what}: not found in {[k for k, v in w.items() if not v]}")
        print(f"{what}: found in all 24 columns, in {min(w.values())} to {max(w.values())} of {CASES} warps")
    cut = [good[40 + i * SIZE:40 + (i + 1) * SIZE] for i in range(24)]; n = 0
    for i in range(24):
        for parts, says in ((cut[:i] + cut[i + 1:], "omitted"), (cut[:i + 1] + cut[i:], "omitted" if i < 23 else "twice"), (cut[:i] + [cut[i][:-4]], "cut")):
            try: wrong(good[:40] + b"".join(parts), C, R)
            except ValueError as e:
                if says in str(e): n += 1; continue
            sys.exit(f"not found: {says} {COLUMNS[i][0]}")
    print(f"{n} files with a record omitted, doubled or cut: all refused")


if __name__ == "__main__":
    f = [pathlib.Path(x).read_bytes() for x in sys.argv[2:]]
    try:
        if sys.argv[1] == "manifest": manifest()
        elif sys.argv[1] == "controls": controls(*f)
        else:
            C = cases(); w = wrong(f[0], C, [reference(C, k, x) for _, _, k, x in COLUMNS])
            if any(w.values()): sys.exit("\n".join(f"{k}: {len(v)} lanes wrong, first thread {v[0]}, {C[v[0] // 32][0]}, {C[v[0] // 32][2]}" for k, v in w.items() if v))
            print(f"16 declarations, {len(w)} columns: all {N} lanes of each are right")
    except ValueError as e: sys.exit(f"refused: {e}")
