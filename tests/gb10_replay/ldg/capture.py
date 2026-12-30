"""python3 -IB capture.py manifest           writes capture.json and source.h: the 34 overloads, and the digest that each record must have
python3 -IB capture.py verify ANSWERS      one whole record for each overload, with the bytes that were in memory
python3 -IB capture.py controls ANSWERS WRONG OMITTED     both builds with a fault, and faults put into the good file, are refused
The expected bytes are worked out here from the rule for the input, not taken from the emulator."""
import hashlib, json, pathlib, re, struct, sys
HERE = pathlib.Path(__file__).resolve().parent; THREADS = 1024; M = 2**64 - 1; HEAD, REC, END = struct.Struct("<8s32sI"), struct.Struct("<4s12sIII"), struct.Struct("<4sIQ"); FNV = 0xCBF29CE484222325
S = {2: [0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7c01, 0xfc01, 0x7e00, 0xfe01, 0x7fff, 0x007f, 0x0080, 0x7f80, 0xff80, 0x7f81, 0xffc1]}
for w, e in ((4, 8), (8, 11)):   # the same kinds of number at both widths
    b, m = 8 * w - 1, 8 * w - 1 - e; s, inf, one = 1 << b, ((1 << e) - 1) << m, ((1 << e - 1) - 1) << m
    S[w] = [0, s, 1, s | 1, (1 << m) - 1, s | (1 << m) - 1, 1 << m, s | 1 << m, one, s | one, inf - 1, s | inf - 1, inf, s | inf, inf | 1, s | inf | 1, inf | 1 << m - 1, s | inf | 1 << m - 1, s - 1, 2 * s - 1]
S[4] += [0x7fa12345, 0xffc54321, 0x01020304]; S[8] += [0x7ff4000012345678, 0xfff8000087654321, 0x0102030405060708]
CUDA = {"longlong": "long long", "bf16": "__nv_bfloat16", "bf162": "__nv_bfloat162", "schar": "signed char", "uchar": "unsigned char", "uint": "unsigned int", "ulong": "unsigned long", "ulonglong": "unsigned long long", "ushort": "unsigned short"}


def component(j, w):
    if w == 1: return (j * 167 + 13) & 255
    if j < 92: return S[w][(j + j // 23) % 23]
    v = (j + 1) * 0x9e3779b97f4a7c15 & M; v = (v ^ v >> 30) * 0xbf58476d1ce4e5b9 & M; v = (v ^ v >> 27) * 0x94d049bb133111eb & M
    return (v ^ v >> 31) >> 64 - 8 * w


def element(i, n, w): return b"".join(component(i * n + c, w).to_bytes(w, "little") for c in range(n))
def expected(n, w): return b"".join(element((t * 5 + 3) % THREADS, n, w) for t in range(THREADS))
def fnv(data, h=FNV):
    for b in data: h = (h ^ b) * 0x100000001B3 & M
    return h


class Bad(Exception): pass


def table():
    t = (HERE / "kernel.cu").read_text(); block = t[t.index("#define TYPES"):t.index("namespace types")]; return [(a, int(n), int(w)) for a, n, w in re.findall(r"X\((\w+), (\d), (\d)\)", block)]


def manifest():
    source = hashlib.sha256(b"".join((HERE / f).read_bytes() for f in ("kernel.cu", "records.h"))).digest(); rows = []
    for i, (name, n, w) in enumerate(table()):
        c = CUDA.get(name, name); place = {"half": "cuda_fp16.h", "half2": "cuda_fp16.h", "bf16": "cuda_bf16.h", "bf162": "cuda_bf16.h"}.get(name, "sm_32_intrinsics.h")
        rows.append({"number": i, "record": name, "declaration": f"{c} __ldg(const {c} *{'const' if place != 'sm_32_intrinsics.h' else ''})", "header": place, "components": n, "bytes": n * w, "sha256": hashlib.sha256(expected(n, w)).hexdigest()})
    if len(rows) != 34 or len({r["declaration"] for r in rows}) != 34: sys.exit("not the 34 overloads")
    (HERE / "capture.json").write_text(json.dumps({"source": source.hex(), "threads": THREADS, "records": rows}, indent=1) + "\n")
    (HERE / "source.h").write_text("// Written by capture.py.\nstatic const unsigned char kSource[32] = {" + ", ".join(map(str, source)) + "};\n")
    print(f"{len(rows)} overloads: {sum(r['components'] == 1 for r in rows)} of one number, {sum(r['components'] > 1 for r in rows)} of a vector or pair; {sum(r['bytes'] for r in rows) * THREADS} bytes expected")


def read(want, d, values=True):
    """the records in order; or Bad. With values: also that each has the bytes that were in memory."""
    if len(d) < HEAD.size: raise Bad("truncated: no whole head")
    magic, source, threads = HEAD.unpack_from(d); at, got, sums = HEAD.size, [], b""
    if magic != b"LDGCAP01" or source.hex() != want["source"] or threads != THREADS: raise Bad("of other sources")
    while d[at:at + 4] == b"LOAD":
        if len(d) < at + REC.size: raise Bad("truncated: a record without its head")
        _, name, number, size, n = REC.unpack_from(d, at); name = name.rstrip(b"\0").decode(); e = at + REC.size + size * n
        if name in got: raise Bad(f"duplicate: {name}")
        r = want["records"][len(got)] if len(got) < len(want["records"]) else {"record": None, "number": None}
        if (name, number) != (r["record"], r["number"]): raise Bad(f"omitted: {r['record']}, {name} is in its place")
        if (size, n) != (r["bytes"], THREADS): raise Bad(f"{name}: {n} elements of {size} bytes")
        if len(d) < e + 8: raise Bad(f"truncated: {name}")
        if fnv(d[at:e]) != struct.unpack_from("<Q", d, e)[0]: raise Bad(f"changed: {name}")
        body = d[at + REC.size:e]
        if values and hashlib.sha256(body).hexdigest() != r["sha256"]: raise Bad(f"wrong value: {name}, " + where(r, body))
        got.append(name); sums += d[e:e + 8]; at = e + 8
    if len(got) != len(want["records"]): raise Bad(f"omitted: {want['records'][len(got)]['record']}, the file ends" if d[at:at + 4] == b"DONE" else "truncated: records are missing")
    if d[at:] != END.pack(b"DONE", len(got), fnv(sums)): raise Bad("truncated, or the end does not fit")
    return got


def where(r, body):
    s = r["bytes"]; good = expected(r["components"], s // r["components"]); bad = [t for t in range(THREADS) if body[t * s:t * s + s] != good[t * s:t * s + s]]
    near = all(body[t * s:t * s + s] == good[(t ^ 1) * s:(t ^ 1) * s + s] for t in bad); return f"threads {bad[:4]}{' and more' if len(bad) > 4 else ''}" + (", the element of the neighbor" if near else "")


def refused(want, d, says):
    try: read(want, d)
    except Bad as e:
        if says in str(e): return str(e)
        sys.exit(f"refused, but as: {e}, and not: {says}")
    sys.exit(f"not refused: {says}")


def controls(want, good, wrong, omitted):
    read(want, good); spans, at = [], HEAD.size
    while good[at:at + 4] == b"LOAD": s, n = REC.unpack_from(good, at)[3:]; spans.append((at, at + REC.size + s * n + 8)); at = spans[-1][1]
    cut = [good[a:b] for a, b in spans]; whole = lambda c: good[:HEAD.size] + b"".join(c) + END.pack(b"DONE", len(c), fnv(b"".join(x[-8:] for x in c)))
    if whole(cut) != good: sys.exit("the file is not put together as thought")
    print("a build that reads the neighbor's element in thread 777:", refused(want, wrong, "wrong value")); read(want, wrong, values=False)
    k = [REC.unpack_from(wrong, a) for a, _ in spans]; n = 0
    for (a, b), r in zip(spans, want["records"]):   # in each record that one thread alone, and with the element of its neighbor
        if where(r, wrong[a + REC.size:b - 8]) != "threads [777], the element of the neighbor": sys.exit(f"{r['record']}: {where(r, wrong[a + REC.size:b - 8])}")
        n += 1
    print(f"  in all {n} records that one thread, and no other"); print("a build without record 20:", refused(want, omitted, "omitted: " + want["records"][20]["record"]))
    swap = lambda c, s, t, u: (lambda x: x + struct.pack("<Q", fnv(x)))(c[:REC.size + t * s] + c[REC.size + u * s:REC.size + u * s + s] + c[REC.size + (t + 1) * s:-8])
    for i, r in enumerate(want["records"]):
        refused(want, whole(cut[:i] + cut[i + 1:]), f"omitted: {r['record']}"); refused(want, whole(cut[:i + 1] + cut[i:]), f"duplicate: {r['record']}"); refused(want, good[:spans[i][1] - 9], f"truncated: {r['record']}")
        for t in (0, 1, 31, 32, 1023): refused(want, whole(cut[:i] + [swap(cut[i], r["bytes"], t, t ^ 1)] + cut[i + 1:]), f"wrong value: {r['record']}, threads [{t}], the element of the neighbor")
    print(f"for each of the {len(cut)} records: omitted, there twice, cut short, and the wrong lane in 5 places, each with hashes that fit: {8 * len(cut)} refused")


if __name__ == "__main__":
    if sys.argv[1] == "manifest": manifest(); sys.exit()
    want = json.loads((HERE / "capture.json").read_text()); files = [pathlib.Path(f).read_bytes() for f in sys.argv[2:]]
    try:
        if sys.argv[1] == "verify": print(f"{len(read(want, files[0]))} records, each with the bytes that were in memory")
        elif sys.argv[1] == "controls": controls(want, *files)
    except Bad as e: sys.exit(f"refused: {e}")
