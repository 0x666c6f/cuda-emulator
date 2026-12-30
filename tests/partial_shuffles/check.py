# SPDX-License-Identifier: Apache-2.0
"""Shuffles over a part of a warp: the cases, what must come out, and the manifest of a run on a GB10.

    python3 -IB check.py PROGRAM [--baseline]   runs host.cpp's program on every case; --baseline only counts what is right
    python3 -IB check.py --wrong PROGRAM        the same for a program built with -DWRONG_LANE: it must give the words of the wrong lanes, and so be judged wrong
    python3 -IB check.py --manifest             writes manifest.json
    python3 -IB check.py --cases WAY FILE       writes the defined cases of index, up, down or xor, for device.cu
    python3 -IB check.py --judge OP FILE [--wrong]   compares the words that device.cu gave for one operation, and prints their digest
With --edges the last two take the second set of cases, which sweeps the edges of the parts and not random groups. The others take both sets.

What must come out follows from the lane that each lane reads. source() says that in the words of CUDA's guide, and shares nothing with kernel.h, reference.h or the emulator.
A shuffle that reads a lane which does not take part has no defined result, so every case here reads only lanes that do."""
import concurrent.futures, functools, hashlib, json, os, pathlib, random, resource, struct, subprocess, sys, tempfile

HERE, ROUNDS, UNSET, FULL = pathlib.Path(__file__).resolve().parent, 4, 0xDEADBEEF, 0xFFFFFFFF
WAYS, TYPES = ["index", "up", "down", "xor"], ["u32", "float", "u64", "double"]
OPS = [f"{'__shfl' + ('' if w == 'index' else '_' + w) + '_sync'}:{t}" for w in WAYS for t in TYPES]
KINDS = {"whole": "one mask of all lanes", "one group": "one group calls, the other lanes do not", "partition": "every lane calls, in groups that each have their own operand", "alone": "every lane for itself, or in pairs",
         "width": "lanes next to each other, of a width below 32, as groups of their own or under one mask", "past 31": "operands of 32 and more, of which PTX takes the low five bits",
         "ended": "masks that name lanes that have ended", "ended and idle": "the same, and some lanes do not call"}
EDGES = {"sweep": "all lanes, each width with each operand from 0 to 63", "edge lanes": "only the first and the last lane of each part, or two lanes on both sides of an edge",
         "own operands": "random groups at each width, and each lane has an operand of its own", "edge lanes ended": "the same, and lanes at the edges of parts have ended"}
WIDTHS = [1, 2, 4, 8, 16, 32]
PER_KIND = 32  # blocks, of four cases each
# Of a float and a double: zeros of both signs, subnormal numbers, quiet and signaling NaNs with a payload.
SPECIAL = [0x8000000080000000, 0x0000000100000001, 0x7FC123457FC12345, 0x7FF123457F812345, 0xFFF00000FF800000, 0]


def bits(lanes): return sum(1 << i for i in lanes)
def members(mask): return [i for i in range(32) if mask >> i & 1]


def source(way, lane, operand, width):
    """The lane that this one reads."""
    first = lane // width * width
    last = first + width - 1
    n = operand % 32
    if way == "index": return first + n % width
    if way == "up": return lane - n if lane - n >= first else lane
    if way == "down": return lane + n if lane + n <= last else lane
    other = sum(1 << k for k in range(5) if (lane >> k & 1) != (n >> k & 1))
    return other if other <= last else lane  # PTX looks only at the upper end


def valid(way, live, width):
    """The operands with which every lane of a group reads one of the group."""
    return [n for n in range(32) if all(source(way, i, n, width) in live for i in live)]


def split(rng, way, kind):
    """Groups of lanes, each with a step that keeps many operands valid."""
    lanes = list(range(32))
    if kind in ("whole", "past 31"): return [lanes]
    if kind == "alone": return [[i] for i in lanes] if rng.random() < .4 else [[i, i ^ k] for k in [rng.choice([1, 2, 4, 8, 16, 5, 31])] for i in lanes if i < i ^ k]
    if way == "index":
        parts = [[] for _ in range(rng.randint(2, 6))]
        for i in lanes: rng.choice(parts).append(i)
    elif way == "xor":  # closed under one operand
        parts, n = [[] for _ in range(rng.randint(2, 5))], rng.randint(1, 31)
        for i in lanes:
            if i < i ^ n: rng.choice(parts).extend([i, i ^ n])
    else:  # the lanes of a chain with one step stay together
        step = rng.choice([2, 3, 4, 5, 7, 8, 11, 16])
        parts = [[] for _ in range(rng.randint(2, min(step, 5)))]
        for first in range(step): rng.choice(parts).extend(range(first, 32, step))
    parts = [p for p in parts if p]
    return [rng.choice(parts)] if kind in ("one group", "ended and idle") else parts


@functools.lru_cache(None)
def make(way):
    """The defined cases of one way: (kind, masks, operands, wrong operands, values, ended, width). The lanes that have ended only become more within a block."""
    rng, cases = random.Random(f"20261229 {way}"), []
    for kind in KINDS:
        for _ in range(PER_KIND):
            ended = 0
            # The lanes of the block that end can go in any order that leaves the others something to read.
            for r in range(ROUNDS):
                width = rng.choice([1, 2, 4, 8, 16]) if kind == "width" else 32
                if kind == "width":
                    parts = [list(range(i, i + width)) for i in range(0, 32, width)]
                    if way == "xor" or rng.random() < .5: parts = [list(range(32))]
                    elif rng.random() < .3: parts = rng.sample(parts, rng.randint(1, len(parts)))
                else: parts = split(rng, way, kind)
                if kind.startswith("ended"):
                    for part in parts:
                        left = [i for i in part if not ended >> i & 1]
                        if len(left) < 3 or rng.random() < .3: continue
                        n = rng.randint(1, len(left) // 2)
                        # up reads lower lanes, so the upper ones can go, and the other way round for down
                        gone = {"index": rng.sample(left, n), "up": left[-n:], "down": left[:n], "xor": rng.sample(left, n)}[way] if rng.random() < .8 or way != "xor" else left[:len(left) // 2]
                        ended |= bits(gone)
                    if not ended: ended = 1 << 31 if way != "down" else 1
                mask, operand, other = [0] * 32, [0] * 32, [0] * 32
                for part in parts:
                    live = {i for i in part if not ended >> i & 1}
                    can = valid(way, live, width)
                    n = rng.choice([k for k in can if k] or can) if live else 0
                    # The wrong operand gives as many lanes as it can another source.
                    unlike = lambda k: sum(source(way, i, k, width) != source(way, i, n, width) for i in live)
                    m = max(can, key=lambda k: (unlike(k), rng.random())) if live else 0
                    for i in part:
                        mask[i], operand[i], other[i] = bits(part), n, m
                        if way == "index" and live:  # each lane can read another one
                            reads = [k for k in live if k // width == i // width]
                            if not reads: continue
                            operand[i] = rng.choice(reads) % width if rng.random() < .8 else n
                            if source(way, i, operand[i], width) not in live: operand[i] = reads[0] % width
                            apart = [k for k in reads if k != source(way, i, operand[i], width)]
                            other[i] = rng.choice(apart or reads) % width
                            if width < 32 and rng.random() < .3: operand[i] += width * rng.randrange(32 // width)
                if kind == "past 31": more = 32 * rng.choice([1, 2, 3, 2**26 - 1, 2**27 - 1]); operand, other = ([(o + more) % 2**32 for o in x] for x in (operand, other))
                value = [rng.getrandbits(64) for _ in range(32)]
                for i in rng.sample(range(32), 6): value[i] = SPECIAL[i % 6] ^ rng.choice([0, i])
                cases.append((kind, mask, operand, other, value, ended, width))
    for _, mask, operand, other, _, ended, width in cases:
        for i in range(32):
            if mask[i] and not ended >> i & 1:
                for o in (operand, other): assert mask[source(way, i, o[i], width)] == mask[i] and not ended >> source(way, i, o[i], width) & 1
    return cases


@functools.lru_cache(None)
def edges(way):
    """The second set, in the form of make()."""
    rng, cases = random.Random(f"20261229 edges {way}"), []

    def add(kind, parts, width, ended=0, operand_of=None):
        mask, operand, other = [0] * 32, [0] * 32, [0] * 32
        for part in parts:
            live = {i for i in part if not ended >> i & 1}
            for i in part:
                mask[i] = bits(part)
                if i not in live: continue
                can = [n for n in range(64) if source(way, i, n, width) in live]
                away = [n for n in can if source(way, i, n, width) != i]
                n = operand[i] = operand_of(i, can, away) if operand_of else rng.choice(away or can)
                other[i] = rng.choice([k for k in can if source(way, i, k, width) != source(way, i, n, width)] or can)
        cases.append((kind, mask, operand, other, [rng.getrandbits(64) for _ in range(32)], ended, width))

    everyone = [list(range(32))]
    for width in WIDTHS:
        for n in range(64): add("sweep", everyone, width, operand_of=lambda i, can, away: n)
    for width in WIDTHS[1:]:
        ends = [[first, first + width - 1] for first in range(0, 32, width)]
        add("edge lanes", ends, width)                      # each pair a group
        add("edge lanes", [sorted(sum(ends, []))], width)   # all in one
        add("edge lanes", ends[:1] + ends[-1:] if len(ends) > 1 else ends, width)
        # The furthest that a lane can read within its part, and one that would leave it.
        far = {"index": lambda i, can, away: (width - 1) * (i % width == 0), "xor": lambda i, can, away: width - 1}.get(way, lambda i, can, away: width - 1)
        add("edge lanes", ends, width, operand_of=far)
    for edge in range(1, 32):
        for width in (32, 16, 8, 4): add("edge lanes", [[edge - 1, edge]], width)
    for i in (0, 31, 15, 16):
        for width in (32, 16, 8, 1): add("edge lanes", [[i]], width)
    for kind in ("own operands", "edge lanes ended"):
        for width in WIDTHS:
            for _ in range(8):
                ended = bits(rng.sample([i for i in range(32) if i % width in (0, width - 1)], rng.choice([1, 1, 2] if width > 8 else [1, 2, 5]))) if "ended" in kind else 0
                if "ended" in kind and rng.random() < .5: ended |= rng.choice([1, 1 << 31, 1 | 1 << 31])
                for _ in range(ROUNDS):
                    parts = [[] for _ in range(rng.choice([1, 2, 2, 3, 4]))]
                    for i in range(32): rng.choice(parts).append(i)
                    parts = [p for p in parts if p]
                    add(kind, parts if rng.random() < .8 else parts[:1], width, ended)
    for kind in EDGES: assert sum(c[0] == kind for c in cases) % ROUNDS == 0, kind
    for _, mask, operand, other, _, ended, width in cases:
        for i in range(32):
            if mask[i] and not ended >> i & 1:
                for o in (operand, other): assert mask[source(way, i, o[i], width)] == mask[i] and not ended >> source(way, i, o[i], width) & 1
    return cases


def refused():
    """What no GPU is asked: (why, what it is, way, masks, operands, width, lanes that have ended). A mask of 0 is a lane that does not call."""
    low, high = 0xFFFF, 0xFFFF0000
    halves = [low if i < 16 else high for i in range(32)]
    return [
        ("the lane that is read is not in the mask", "undefined", "index", [low] * 16 + [0] * 16, [20] * 32, 32, 0),
        ("the same, down", "undefined", "down", [low] * 16 + [0] * 16, [1] * 32, 32, 0),
        ("the same, up", "undefined", "up", [0] * 16 + [high] * 16, [1] * 32, 32, 0),
        ("the same, xor", "undefined", "xor", halves, [16] * 32, 32, 0),
        ("the lane that is read is in another group", "undefined", "index", halves, [3] * 32, 32, 0),
        ("the lane that is read has ended", "undefined", "index", [FULL] * 32, [7] * 32, 32, 1 << 7),
        ("the same, down", "undefined", "down", [FULL] * 32, [1] * 32, 32, 1 << 31),
        ("the same, up", "undefined", "up", [FULL] * 32, [1] * 32, 32, 1),
        ("the same, xor", "undefined", "xor", [FULL] * 32, [1] * 32, 32, 1 << 9),
        ("the lane that calls is not in its mask", "undefined", "index", [low] * 32, [0] * 32, 32, 0),
        ("a width of 24", "undefined", "index", [FULL] * 32, [0] * 32, 24, 0),
        ("half of the lanes name all, the others all but lane 0", "never ends", "index", [FULL if i < 16 else FULL & ~1 for i in range(32)], [5] * 32, 32, 0),
        ("a ring: each lane names itself and the next one", "never ends", "index", [1 << i | 1 << (i + 1) % 32 for i in range(32)], list(range(32)), 32, 0),
    ]


def packed(cases): return b"".join(struct.pack("<32I32I32I32QII", *mask, *operand, *other, *value, ended, width) for _, mask, operand, other, value, ended, width in cases)


def expected(cases, op, wrong=False):
    way, size, out = WAYS[op // 4], 64 if op % 4 > 1 else 32, []
    for _, mask, operand, other, value, ended, width in cases:
        for lane in range(32):
            if ended >> lane & 1 or not mask[lane]: out += [UNSET, UNSET]; continue
            got = value[source(way, lane, (other if wrong else operand)[lane], width)]
            out += [got & FULL, got >> 32 if size == 64 else UNSET]
    return out


def words(data): return list(struct.unpack(f"<{len(data) // 4}I", data))
def digest(w): return hashlib.sha256(struct.pack(f"<{len(w)}I", *w)).hexdigest()
def differ(a, b): return sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))
def run(program, cases, op):
    with tempfile.NamedTemporaryFile(prefix="shuffles-") as f:
        f.write(packed(cases)), f.flush()
        return subprocess.run([program, f.name, str(op)], capture_output=True, timeout=60, preexec_fn=no_reporter)


def cases_digest(of=make): return {w: hashlib.sha256(packed(of(w))).hexdigest() for w in WAYS}
def reads_another(way, of=make): return sum(source(way, i, c[2][i], c[6]) != i for c in of(way) for i in range(32) if c[1][i] and not c[5] >> i & 1), sum(1 for c in of(way) for i in range(32) if c[1][i] and not c[5] >> i & 1)


def manifest():
    def read(name): return dict(l.rsplit(" ", 1) for l in (HERE / name).read_text().splitlines()) if (HERE / name).exists() else {}
    golden, golden_edges = read("golden.txt"), read("golden_edges.txt")

    def digests(of, golden): return [{"op": i, "name": n, "expected_sha256": digest(expected(of(WAYS[i // 4]), i)), "wrong_lane_sha256": digest(expected(of(WAYS[i // 4]), i, True)), "gb10_sha256": golden.get(n)} for i, n in enumerate(OPS)]
    return {
        "what": "shuffles over a part of a warp", "gb10": "golden.txt: one GB10, 29 December 2026" if golden else "not asked yet",
        "cases_of_a_way": len(make("index")), "blocks": len(make("index")) // ROUNDS, "threads": 32, "words_of_an_operation": 64 * len(make("index")), "cases_sha256": cases_digest(),
        "calls": {w: dict(zip(("read another lane", "all"), reads_another(w))) for w in WAYS}, "kinds": KINDS,
        "build": ["nvcc -std=c++17 -O3 -arch=sm_121 device.cu -o device", "nvcc -std=c++17 -O3 -arch=sm_121 -DWRONG_LANE device.cu -o wrong"],
        "run": ["for each way: python3 -IB check.py --cases WAY WAY.bin", "for each op: ./device WAY.bin OP > OP.bin, twice with equal bytes, then python3 -IB check.py --judge OP OP.bin",
                "the control: ./wrong WAY.bin OP must pass --judge OP FILE --wrong, and not without it"],
        "operations": digests(make, golden),
        "edges": {"gb10": "golden_edges.txt: the same GB10 and day" if golden_edges else "not asked yet", "cases_of_a_way": len(edges("index")), "words_of_an_operation": 64 * len(edges("index")), "cases_sha256": cases_digest(edges),
                  "calls": {w: dict(zip(("read another lane", "all"), reads_another(w, edges))) for w in WAYS}, "kinds": EDGES, "operations": digests(edges, golden_edges)},
        "never_capture": {what: {"why": why, "calls": [f"{r[2]}: {r[0]}" for r in refused() if r[1] == what]} for what, why in {
            "undefined": "the result is that of no lane that calls, or CUDA's guide does not allow the call", "never ends": "lanes wait for each other, and a GPU would hang"}.items()},
        "not_in_the_guide": ["operands that differ between the lanes of one up, down or xor shuffle: PTX works out each lane by itself. Only in the edges"],
    }


def no_reporter():
    """One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort."""
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))


def main():
    if sys.argv[1] == "--manifest": (HERE / "manifest.json").write_text(json.dumps(manifest(), indent=1) + "\n"); return 0
    kept = json.loads((HERE / "manifest.json").read_text())
    if (kept["cases_sha256"], kept["edges"]["cases_sha256"]) != (cases_digest(), cases_digest(edges)): sys.exit("FAIL the cases are not those of manifest.json")
    control, of = "--wrong" in sys.argv, edges if "--edges" in sys.argv else make
    if sys.argv[1] == "--cases": pathlib.Path(sys.argv[3]).write_bytes(packed(of(sys.argv[2]))); return 0
    if sys.argv[1] == "--judge":
        op, got = int(sys.argv[2]), words(pathlib.Path(sys.argv[3]).read_bytes())
        unlike = differ(got, expected(of(WAYS[op // 4]), op, control))
        print(f"{OPS[op]}: {unlike} of {len(got)} words unlike, {digest(got)}")
        return unlike != 0
    program = [a for a in sys.argv[1:] if not a.startswith("--")][0]

    def one(job):
        op, kind = job
        mine = [c for c in (edges if kind in EDGES else make)(WAYS[op // 4]) if c[0] == kind]
        done, right = run(program, mine, op), expected(mine, op)
        if done.returncode: return "stops: " + done.stderr.decode().strip().splitlines()[0].split(": ", 1)[1].split(" (")[0], 0
        got = words(done.stdout)
        unlike = differ(got, expected(mine, op, control))
        return f"{unlike} words unlike" if unlike else "right", differ(got, right)

    def goes(u):
        why, what, way, mask, operand, width, ended = u
        # The lanes end in the round before.
        c = [("refused", mask, operand, operand, list(range(32)), ended, width)] + [("rest", [0] * 32, [0] * 32, [0] * 32, [0] * 32, ended, 32)] * 3
        return [(why, what, OPS[4 * WAYS.index(way) + t]) for t in (0, 3) if not run(program, c, 4 * WAYS.index(way) + t).returncode]
    jobs = [(op, kind) for op in range(len(OPS)) for kind in (*KINDS, *EDGES)]
    with concurrent.futures.ThreadPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        table = dict(zip(jobs, pool.map(one, jobs)))
        ran = [] if control else sum(pool.map(goes, refused()), [])
    for kind in (*KINDS, *EDGES):
        said = {}
        for op, name in enumerate(OPS): said.setdefault(table[op, kind][0], []).append(name)
        for s, names in said.items(): print(f"{kind}: {s}: {'all operations' if len(names) == len(OPS) else ', '.join(names)}")
    for why, what, name in ran: print(f"{what}, and it did not stop: {why}, {name}")
    wrong = sum(s != "right" for s, _ in table.values())
    if control:
        seen = [sum(table[op, k][1] for k in (*KINDS, *EDGES)) for op in range(len(OPS))]
        print(f"the control: {wrong} of {len(table)} are not the words of the wrong lanes; judged as right shuffles, {min(seen)} to {max(seen)} words of an operation are unlike, {seen.count(0)} operations are not noticed")
        return bool(wrong or 0 in seen)
    weak = [n for f in (make, edges) for op, n in enumerate(OPS) if expected(f(WAYS[op // 4]), op) == expected(f(WAYS[op // 4]), op, True)]
    print(f"{len(OPS)} operations, {len(make('index')) + len(edges('index'))} cases of {len(KINDS) + len(EDGES)} kinds for each way: {wrong} of {len(table)} not right; {len(weak)} controls too weak; {len(ran)} calls ran that are undefined or never end")
    return 0 if "--baseline" in sys.argv else bool(wrong or weak or ran)


if __name__ == "__main__": sys.exit(main())
