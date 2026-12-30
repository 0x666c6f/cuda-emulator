"""python3 -IB capture.py manifest            writes capture.json: the launches and the digest that the offsets of each must have. No bases in it.
python3 -IB capture.py verify ANSWERS       the offsets, which every machine has to give. Says nothing about bases
python3 -IB capture.py layout ANSWERS       the bases, as they are on that machine: no assertion, and never compared with another machine
python3 -IB capture.py controls ANSWERS WRONG    wrong offsets are refused, and other bases are not"""
import array, hashlib, json, pathlib, struct, sys
HERE = pathlib.Path(__file__).resolve().parent; NAMES = ("bytes", "words", "doubles", "vectors", "structs", "launch memory"); SIZE, COUNT, ALIGN = (1, 4, 8, 16, 24, 1), (77, 33, 19, 11, 7, 0), (1, 4, 8, 16, 8, 1)
COLUMNS = ("from the start", "to the end", "in 32 bits", "unlike the pointers", "rest of alignment"); EMPTY = 0xEEEEEEEEEEEEEEEE
LAUNCHES = ((1, 1, 32, 16), (1, 6, 96, 1000), (1, 5, 256, 40000), (0, 1, 64, 1), (0, 7, 96, 4096), (0, 4, 32, 48000))


def expected(launch):
    variables, blocks, block, size = launch; out = array.array("Q")
    for o in range(6):
        n = COUNT[o] or size; col = [[], [], [], [], []]
        for b in range(blocks):
            for t in range(block):
                k = t * 5 + b; i = (k * 37 if o == 5 else k) % n
                for c, v in zip(col, (i * SIZE[o], (n - i) * SIZE[o], i * SIZE[o], 0, 0) if variables or o == 5 else (EMPTY,) * 5): c.append(v)
        for c in col: out.extend(c)
    return out


def manifest():
    rows = [{"number": i, "variables": bool(l[0]), "blocks": l[1], "threads": l[2], "launch bytes": l[3], "offsets sha256": hashlib.sha256(expected(l).tobytes()).hexdigest()} for i, l in enumerate(LAUNCHES)]
    (HERE / "capture.json").write_text(json.dumps({"declaration": "size_t __cvta_generic_to_shared(const void *)", "header": "sm_20_intrinsics.h", "portable": list(COLUMNS), "not portable, recorded alone": "where each object starts", "launches": rows}, indent=1) + "\n")
    print(len(rows), "launches,", sum(l[1] for l in LAUNCHES), "blocks,", sum(l[1] * l[2] * (30 if l[0] else 5) for l in LAUNCHES), "portable words")


def read(d):
    at, out = 0, []
    for i, l in enumerate(LAUNCHES):
        n, b = 30 * l[1] * l[2], 6 * l[1]; e = at + 32 + 8 * (n + b)
        if len(d) < e: raise ValueError(f"launch {i} is not whole")
        if struct.unpack_from("<8i", d, at) != (0x41545643, i, *l, 6, 5): raise ValueError(f"launch {i} is not where it should be")
        out.append((array.array("Q", d[at + 32:at + 32 + 8 * n]), array.array("Q", d[at + 32 + 8 * n:e]))); at = e
    if at != len(d): raise ValueError("more than the launches")
    return out


def wrong(d):
    """the portable words that are not right: launch, object, column, thread"""
    out = []
    for i, (l, (o, _)) in enumerate(zip(LAUNCHES, read(d))):
        w = expected(l); n = l[1] * l[2]; good = json.loads((HERE / "capture.json").read_text())["launches"][i]["offsets sha256"] == hashlib.sha256(o.tobytes()).hexdigest()
        bad = [(i, NAMES[k // (5 * n)], COLUMNS[k // n % 5], k % n) for k in range(len(w)) if w[k] != o[k]]
        if good != (not bad): raise ValueError("capture.json is not of these launches")
        out += bad
    return out


def layout(d):
    for i, (l, (_, b)) in enumerate(zip(LAUNCHES, read(d))):
        by = [[b[x * 6 + o] for x in range(l[1])] for o in range(6)]; print(f"launch {i}: {l[1]} blocks, {l[3]} bytes:", ", ".join(f"{NAMES[o]} {by[o][0]:#x}" + ("" if len(set(by[o])) == 1 else f" and {len(set(by[o])) - 1} others by block") for o in range(6) if by[o][0] != EMPTY))
    print("above 32 bits:", any(v != EMPTY and v >> 32 for _, b in read(d) for v in b))


def controls(good, bad):
    if wrong(good): sys.exit("the good file is not good")
    w = wrong(bad); threads = {x[3] for x in w}; seen = {(x[0], x[1]) for x in w}
    if threads != {20} or len(seen) != 21 or {x[2] for x in w} != set(COLUMNS[:3]):
        sys.exit(f"the build that takes the next element in thread 20 was seen as {len(w)} words, threads {threads}, {len(seen)} objects, {({x[2] for x in w})}")
    print(f"a build that takes the next element in thread 20: {len(w)} wrong words, in all {len(seen)} objects of the launches and in no other thread")
    n = 0
    for i, l in enumerate(LAUNCHES):   # one word at a time
        at = sum(32 + 8 * (30 * a * b + 6 * a) for _, a, b, _ in LAUNCHES[:i]) + 32
        for k in range(0, 30 * l[1] * l[2], l[1] * l[2]):
            for by in (1, 4, -1, 1 << 32):
                v = struct.unpack_from("<Q", good, at + 8 * k)[0]; d = bytearray(good); struct.pack_into("<Q", d, at + 8 * k, (v + by) & 2**64 - 1); n += 1
                if len(wrong(bytes(d))) != 1: sys.exit(f"not found: launch {i}, word {k}, {by}")
        d = bytearray(good); b = at + 8 * 30 * l[1] * l[2]
        for k in range(6 * l[1]): struct.pack_into("<Q", d, b + 8 * k, 0x1234560 + 64 * k)
        if wrong(bytes(d)): sys.exit("other bases changed the verdict on offsets")
    print(f"{n} single wrong words refused, and other bases in {len(LAUNCHES)} launches change nothing")
    for what, d in (("cut", good[:-1]), ("a launch left out", good[32 + 8 * (30 * 32 + 6):]), ("more behind it", good + b"\0" * 8)):
        try: read(d)
        except ValueError: continue
        sys.exit(f"not found: {what}")
    print("a file that is cut, lacks a launch or has more is refused")


if __name__ == "__main__":
    f = [pathlib.Path(x).read_bytes() for x in sys.argv[2:]]
    if sys.argv[1] == "manifest": manifest()
    elif sys.argv[1] == "layout": layout(f[0])
    elif sys.argv[1] == "controls": controls(*f)
    elif w := wrong(f[0]): sys.exit(f"{len(w)} portable words are wrong: {w[:4]}")
    else: print("all portable offsets are right")
