"""capture.py: the file of answers that check.cpp and device.cu write, and what must be in it.
python3 -IB capture.py manifest OUT                  writes OUT/capture.json and OUT/capture.h from OUT/manifest.tsv and the sources
python3 -IB capture.py verify OUT ANSWERS            the file has one whole record for each declaration, in the form that capture.json says
python3 -IB capture.py compare OUT CPU GB10          both verified, then each case that differs
python3 -IB capture.py faults OUT ANSWERS            that faults put into a good file are found

The file: a head (magic, cases, threads, digest of the sources, hash of the input), for each declaration a record (mark, number, columns, threads, the words by column, hash of all of it), and an end
(mark, number of records, hash of the hashes). A declaration without a value has a record with no columns, so a case that is not there is never taken for one."""
import array, collections, functools, hashlib, json, pathlib, struct, sys
HERE = pathlib.Path(__file__).resolve().parent
SOURCES = ("kernel.cu", "part.h", "values.h", "clusters.h", "words.h", "OUT/cases.inc", "OUT/clusters.inc")  # what decides an answer
HEAD, RECORD, END = struct.Struct("<8sII32sQ"), struct.Struct("<4sIII"), struct.Struct("<4sIQ"); MAGIC = b"EMUCAP01"; THREADS = 2048; EMPTY = 0xEEEEEEEEEEEEEEEE
COLUMNS = {"NOVALUE": [], "VALUE": ["result"], "ORDER": ["word read"], "MAP": ["word read"], "ARRIVE": ["word read"], "WAIT": ["word read"], "RELAXED": ["word read"],
           "FLAG": ["result", "flags"], "ATOMIC": ["old value", "word left"], "CAST": ["first word", "second word"]}
SPLIT = {"unsigned __activemask()": "CUDA does not promise which lanes run together: a difference is no error of itself"}


@functools.lru_cache(None)  # the 45 files of faults() have nearly all their records in common
def fnv(data, h=0xCBF29CE484222325):
    """over words of 64 bits; as in words.h"""
    for w in array.array("Q", data): h = ((h ^ w) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def manifest(out):
    rows = [l.split("\t") for l in (out / "manifest.tsv").read_text().splitlines()[1:]]; source = hashlib.sha256()
    for n in SOURCES: source.update((out / n[4:] if n.startswith("OUT/") else HERE / n).read_bytes())
    cases = [{"number": int(n), "declaration": d, "header": h, "kind": k, "columns": COLUMNS[k], "compare": "no" if not COLUMNS[k] else "with care" if d in SPLIT else "bit for bit", "note": SPLIT.get(d, note)} for n, k, h, d, note in rows]
    if [c["number"] for c in cases] != list(range(len(cases))) or len({(c["header"], c["declaration"]) for c in cases}) != len(cases): sys.exit("a declaration is not there once")
    (out / "capture.json").write_text(json.dumps({"source": source.hexdigest(), "threads": THREADS, "cases": cases}, indent=0) + "\n")
    (out / "capture.h").write_text("// Written by capture.py.\nstatic const unsigned char kSource[32] = {" + ", ".join(map(str, source.digest())) + "};\nstatic const unsigned char kColumns[] = {" + ", ".join(str(len(c["columns"])) for c in cases) + "};\n")
    count = collections.Counter(c["compare"] for c in cases); print(f"{len(cases)} declarations, one record each: {dict(count)}, {sum(len(c['columns']) for c in cases)} columns of {THREADS} words")
    print("no value:", "; ".join(c["declaration"] for c in cases if c["compare"] == "no")); print("with care:", "; ".join(c["declaration"] for c in cases if c["compare"] == "with care"))


class Bad(Exception): pass


def read(want, data):
    """number -> words. Anything that is not exactly the expected file raises Bad."""
    if len(data) < HEAD.size: raise Bad("truncated: no whole head")
    magic, cases, threads, source, given = HEAD.unpack_from(data); rows = want["cases"]
    if magic != MAGIC: raise Bad("not a file of answers")
    if source.hex() != want["source"]: raise Bad("made from other sources")
    if (cases, threads) != (len(rows), want["threads"]): raise Bad(f"{cases} cases and {threads} threads, expected {len(rows)} and {want['threads']}")
    if given != fnv(inputs()): raise Bad("another input")
    at, got, hashes = HEAD.size, {}, []
    while data[at:at + 4] == b"CASE":
        if len(data) < at + RECORD.size: raise Bad(f"truncated: record {len(got)} has no whole head")
        _, number, columns, n = RECORD.unpack_from(data, at); size = 8 * columns * n
        if number >= len(rows): raise Bad(f"record of a case {number} that is not in the manifest")
        name = f"{number} {rows[number]['declaration']}"
        if number in got: raise Bad(f"duplicate: {name}")
        if (columns, n) != (len(rows[number]["columns"]), threads): raise Bad(f"{name}: {columns} columns of {n}, expected {len(rows[number]['columns'])} of {threads}")
        if len(data) < at + RECORD.size + size + 8: raise Bad(f"truncated: {name}")
        body = data[at:at + RECORD.size + size]; h, = struct.unpack_from("<Q", data, at + len(body))
        if h != fnv(body): raise Bad(f"changed: {name}")
        got[number] = array.array("Q", body[RECORD.size:]); hashes.append(h); at += len(body) + 8
        if EMPTY in got[number]: raise Bad(f"not written by every thread: {name}")
    if missing := [r for r in rows if r["number"] not in got]:
        raise Bad(("missing" if data[at:at + 4] == b"DONE" else "truncated, missing") + f": {len(missing)} records, first {missing[0]['number']} {missing[0]['declaration']}")
    if list(got) != list(range(len(rows))): raise Bad("the records are in another order")
    if len(data) < at + END.size: raise Bad("truncated: no whole end")
    mark, n, h = END.unpack_from(data, at)
    if (mark, n, h) != (b"DONE", len(rows), fnv(struct.pack(f"<{len(hashes)}Q", *hashes))): raise Bad("the end does not fit the records")
    if len(data) != at + END.size: raise Bad(f"{len(data) - at - END.size} bytes behind the end")
    return got


@functools.lru_cache(None)
def inputs():
    """the words of inputs() in words.h, worked out here on their own"""
    M = 2**64 - 1; w = [0, 1, M, 0x8000000000000000, 0x7ff0000000000000, 0xfff0000000000000, 0x7ff0000000000001, 0xfff8000000000123, 0x3ff0000000000000, 0x000fffffffffffff, 0x7fefffffffffffff, 0x7f8000007f800000,
        0xff800000ff800000, 0x7f8000017fa00001, 0xffc00000ffc00000, 0x3f8000003f800000, 0x0080000000800000, 0x007fffff807fffff, 0x7f7fffff7f7fffff, 0x7c007c007c007c00, 0xfc00fc00fc00fc00, 0x7c017d017e01fc01,
        0x3c0004000001bc00, 0x7bff03ff83ff8001]; s = 20261229; out = []
    for t in range(THREADS):
        v = []
        for k in range(4):
            s = (s * 6364136223846793005 + 1442695040888963407) & M; r = (s ^ s >> 29) * 0x9e3779b97f4a7c15 & M
            v.append(w[(t // 24, t % 24, r % 24 if r >> 40 & 1 else (t * 7 + t // 24) % 24)[k]] if t < 576 and k < 3 else r)
        if t >= 576:
            if t % 4 == 0: v[1] = v[0] ^ (v[1] & 0x800f000f800f000f); v[2] = v[0] ^ (v[2] & 0x8000800380008003)
            for k in range(3):
                if t % 4 == 1: v[k] = (v[k] & 0x807fffff807fffff) | (112 + (v[k] >> 23 & 31)) << 23 | (112 + (v[k] >> 55 & 31)) << 55
                if t % 4 == 2: v[k] = (v[k] & 0x800fffffffffffff) | (1003 + (v[k] >> 52 & 31)) << 52
        out += v
    return struct.pack(f"<{len(out)}Q", *out)


def compare(want, a, b):
    a, b = read(want, a), read(want, b); n = 0
    for r in want["cases"]:
        x, y = a[r["number"]], b[r["number"]]; d = [i for i in range(len(x)) if x[i] != y[i]]; n += bool(d) and r["compare"] == "bit for bit"
        if d: print(f"{r['number']} {r['declaration']} ({r['compare']}): {len(d)} words, first {r['columns'][d[0] // THREADS]} of thread {d[0] % THREADS}: {x[d[0]]:x} and {y[d[0]]:x}")
    print(f"{sum(r['compare'] != 'no' for r in want['cases'])} cases compared, {n} differ"); return n


def faults(want, good):
    read(want, good); spans, at = [], HEAD.size
    while good[at:at + 4] == b"CASE": c, n = RECORD.unpack_from(good, at)[2:]; e = at + RECORD.size + 8 * c * n + 8; spans.append((at, e)); at = e
    find = lambda text: next(c["number"] for c in want["cases"] if text in c["declaration"]); half, rank, fence, last = find("__hadd(const half,"), find("__cluster_map_shared_rank"), find("__threadfence_cluster"), len(spans) - 1
    cut = lambda i: good[spans[i][0]:spans[i][1]]; before, after = (lambda i: good[:spans[i][0]]), (lambda i: good[spans[i][1]:])
    def end(records): h = [struct.unpack("<Q", r[-8:])[0] for r in records]; return good[:HEAD.size] + b"".join(records) + END.pack(b"DONE", len(records), fnv(struct.pack(f"<{len(h)}Q", *h)))
    every = [cut(i) for i in range(len(spans))]; sealed = lambda b: b + struct.pack("<Q", fnv(b)); renamed = lambda i, j: sealed(b"CASE" + struct.pack("<I", j) + cut(i)[8:-8]); F = {}
    for what, i in (("a value", half), ("a cluster case", rank), ("a fence, which has no words", fence), ("the last one", last)):
        F[f"missing: {what}"] = (before(i) + after(i), "missing"); F[f"missing, with an end that fits: {what}"] = (end(every[:i] + every[i + 1:]), "missing")
        F[f"duplicate: {what}"] = (before(i) + cut(i) * 2 + after(i), "duplicate"); F[f"duplicate, with an end that fits: {what}"] = (end(every[:i] + [cut(i)] * 2 + every[i + 1:]), "duplicate")
    F["a duplicate in the place of another"] = (end(every[:half + 1] + [cut(half)] + every[half + 2:]), "duplicate"); F["a duplicate at the end"] = (end(every + [cut(half)]), "duplicate")
    F["a record under the number of its neighbor, twice"] = (end(every[:half] + [renamed(half, half + 1)] + every[half + 1:]), "duplicate")
    short = lambda i, drop: sealed(cut(i)[:-8 - drop]); F["a record short of one word, with a hash that fits"] = (end(every[:half] + [short(half, 8)] + every[half + 1:]), "")
    F["a record of fewer threads"] = (end(every[:half] + [sealed(RECORD.pack(b"CASE", half, 1, THREADS // 2) + cut(half)[16:16 + 4 * THREADS])] + every[half + 1:]), "columns of"); F["a value in the place of a fence"] = (end(every[:fence] + [renamed(half, fence)] + every[fence + 1:]), "columns of")
    F["two records exchanged"] = (end(every[:half] + [cut(half + 1), cut(half)] + every[half + 2:]), "another order"); F["one bit of a word"] = (good[:spans[half][0] + 20] + bytes([good[spans[half][0] + 20] ^ 1]) + good[spans[half][0] + 21:], "changed")
    F["a word that nobody wrote"] = (end(every[:half] + [sealed(cut(half)[:16] + b"\xee" * 8 + cut(half)[24:-8])] + every[half + 1:]), "not written"); F["another source"] = (good[:16] + bytes([good[16] ^ 1]) + good[17:], "other sources")
    F["another input"] = (good[:48] + bytes([good[48] ^ 1]) + good[49:], "another input"); F["bytes behind the end"] = (good + b"\0", "behind the end"); F["a second file behind the first"] = (good * 2, "behind the end"); F["an empty file"] = (b"", "truncated")
    cuts = sorted({HEAD.size - 1, HEAD.size, spans[half][0], spans[half][0] + 2, spans[half][0] + 9, spans[half][0] + 16, spans[half][0] + 1000, spans[half][1] - 8, spans[half][1] - 1, spans[half][1], spans[fence][1] - 3, spans[last][0], spans[last][1], len(good) - END.size + 4, len(good) - 1})
    for c in cuts: F[f"truncated at byte {c}"] = (good[:c], "truncated")
    for what, (data, says) in F.items():
        try: read(want, data)
        except Bad as e:
            if says not in str(e): sys.exit(f"{what}: found, but as: {e}")
        else: sys.exit(f"not found: {what}")
    print(f"{len(F)} faults, all found: {sum('missing' in f for f in F)} missing, {sum('duplicate' in f or 'twice' in f for f in F)} duplicate, {sum('truncated' in f or 'short' in f or 'empty' in f for f in F)} truncated, {sum(not any(w in f for w in ('missing', 'duplicate', 'twice', 'truncated', 'short', 'empty')) for f in F)} others")


if __name__ == "__main__":
    mode, out, files = sys.argv[1], pathlib.Path(sys.argv[2]), [pathlib.Path(f).read_bytes() for f in sys.argv[3:]]
    if mode == "manifest": manifest(out); sys.exit()
    want = json.loads((out / "capture.json").read_text())
    try:
        if mode == "verify": got = read(want, files[0]); print(f"{len(got)} records, whole and once each")
        elif mode == "compare": sys.exit(compare(want, *files) != 0)
        elif mode == "faults": faults(want, files[0])
    except Bad as e: sys.exit(f"refused: {e}")
