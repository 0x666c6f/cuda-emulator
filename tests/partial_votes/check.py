# SPDX-License-Identifier: Apache-2.0
"""Votes and matches over a part of a warp: the cases, what must come out, and the manifest of the capture on a GB10.

    python3 -IB check.py PROGRAM [--baseline]   runs host.cpp's program on every case; --baseline only counts what is right
    python3 -IB check.py --manifest             writes manifest.json
    python3 -IB check.py --cases FILE           writes the defined cases, for device.cu
    python3 -IB check.py --judge OP FILE        compares the words that device.cu gave for one operation, and prints their digest

What must come out is counted lane by lane from the text of PTX, with the lanes of the mask that have not ended. It shares nothing with kernel.h, reference.h or the emulator."""
import concurrent.futures, hashlib, json, os, pathlib, random, resource, struct, subprocess, sys, tempfile

HERE, ROUNDS, UNSET, FULL = pathlib.Path(__file__).resolve().parent, 4, 0xDEADBEEF, 0xFFFFFFFF
OPS = "__all_sync __any_sync __uni_sync __ballot_sync __match_any_sync:u32 __match_any_sync:u64 __match_any_sync:float __match_any_sync:double " \
      "__match_all_sync:u32 __match_all_sync:u64 __match_all_sync:float __match_all_sync:double".split()
KINDS = {"whole": "one mask of all lanes", "one group": "one group calls, the other lanes do not", "partition": "every lane calls, in two to eight groups", "alone": "every lane for itself, or in pairs",
         "ended": "masks that name lanes that have ended", "ended and idle": "the same, and some lanes do not call"}
PER_KIND = 48  # blocks, of four cases each
PREDICATES = [0, 0, 1, 1, 2, -1, -2**31, 256, 65536]
VALUES = [0, 1 << 63, 1 << 31, 1, 1 << 32, 0x7FC00000, 0x7FC00001, 0x7FF8000000000000, 0x7FF8000000000001, 0x3F8000003F800000, FULL, 2**64 - 1]


def bits(lanes): return sum(1 << i for i in lanes)


def groups(rng, kind):
    """The mask of each lane."""
    lanes = list(range(32))
    if kind == "whole": return [FULL] * 32
    if kind == "alone":
        if rng.random() < .5: return [1 << i for i in lanes]
        rng.shuffle(lanes)
        parts = [lanes[i:i + 2] for i in range(0, 32, 2)]
    elif kind in ("one group", "ended and idle"): parts = [rng.sample(lanes, rng.choice([1, 2, 3, 8, 15, 16, 17, 30, 31]))]
    elif rng.random() < .3:
        size = rng.choice([4, 8, 16])
        parts = [lanes[i:i + size] for i in range(0, 32, size)]
    else:
        parts = [[] for _ in range(rng.randint(2, 8))]
        for i in lanes: rng.choice(parts).append(i)
    mask = [0] * 32
    for part in parts:
        for i in part: mask[i] = bits(part)
    return mask


def make():
    """All defined cases: (kind, masks, predicates, values, ended). The lanes that have ended only become more within a block."""
    rng, cases = random.Random(20261229), []
    for kind in KINDS:
        for _ in range(PER_KIND):
            ended = 0
            for r in range(ROUNDS):
                if kind.startswith("ended"): ended |= bits(rng.sample(range(32), rng.choice([0, 1, 3, 8]) if r else rng.choice([1, 2, 12])))
                mask, some = groups(rng, kind), rng.sample(VALUES, rng.choice([1, 2, 3, 6]))
                style = rng.randrange(4)
                predicate = [[0, rng.choice(PREDICATES[2:]), rng.choice(PREDICATES), 1][style] for _ in range(32)]
                if style == 3: predicate[rng.randrange(32)] = 0
                value = [rng.choice(some) for _ in range(32)]
                if style == 0: value = [some[0]] * 32
                if style == 1: value = [VALUES[m % 11] for m in mask]  # alike within each group
                cases.append((kind, mask, predicate, value, ended))
    return cases


def refused():
    """What no GPU is asked: (why, what it is, masks, where 0 is a lane that does not call)."""
    low, high, even = 0xFFFF, 0xFFFF0000, 0x55555555
    return [
        ("the lane that calls is not in its mask", "undefined", [low] * 32),
        ("one lane of the group is not in its mask", "undefined", [FULL & ~(1 << 9)] * 32),
        ("half of the lanes name all, the others all but lane 0", "never ends", [FULL if i < 16 else FULL & ~1 for i in range(32)]),
        ("a ring: each lane names itself and the next one", "never ends", [1 << i | 1 << (i + 1) % 32 for i in range(32)]),
        ("two groups that each name a lane of the other", "never ends", [low | 1 << 16 if i < 16 else high | 1 for i in range(32)]),
        ("one lane calls for itself, and the others name it too", "open", [FULL] * 31 + [1 << 31]),
        ("a group names a lane of another group", "open", [low | 1 << 16 if i < 16 else high for i in range(32)]),
        ("the odd lanes name all, the even ones themselves", "open", [FULL if i % 2 else even for i in range(32)]),
        ("a lane of the mask does not call", "open", [FULL if i != 20 else 0 for i in range(32)]),
    ]


def packed(cases):
    return b"".join(struct.pack("<32I32i32QII", *mask, *predicate, *value, ended, 0) for _, mask, predicate, value, ended in cases)


def expected(cases, op, spoil=lambda i, m: m):
    """Counts lanes. `spoil` changes a mask, for the controls."""
    name, kind = (OPS[op].split(":") + [""])[:2]
    size, out = 32 if kind in ("u32", "float") else 64, []
    for i, (_, mask, predicate, value, ended) in enumerate(cases):
        for lane in range(32):
            if ended >> lane & 1 or not mask[lane]:
                out += [UNSET, UNSET]
                continue
            m = spoil(i, mask[lane])
            live = [k for k in range(32) if m >> k & 1 and not ended >> k & 1]
            yes = [k for k in live if predicate[k] != 0]
            alike = [k for k in live if value[k] % 2**size == value[lane] % 2**size]
            same = len(alike) == len(live)
            out += {"__all_sync": [int(len(yes) == len(live)), UNSET], "__any_sync": [int(len(yes) > 0), UNSET], "__uni_sync": [int(len(yes) in (0, len(live))), UNSET],
                    "__ballot_sync": [bits(yes), UNSET], "__match_any_sync": [bits(alike), UNSET], "__match_all_sync": [bits(live) if same else 0, int(same)]}[name]
    return out


def words(data): return list(struct.unpack(f"<{len(data) // 4}I", data))
def digest(w): return hashlib.sha256(struct.pack(f"<{len(w)}I", *w)).hexdigest()
def run(program, cases, op):
    with tempfile.NamedTemporaryFile(prefix="votes-") as f:
        f.write(packed(cases)), f.flush()
        return subprocess.run([program, f.name, str(op)], capture_output=True, timeout=60, preexec_fn=no_reporter)


def manifest(cases):
    golden = dict(l.rsplit(" ", 1) for l in (HERE / "golden.txt").read_text().splitlines())
    return {
        "what": "votes and matches over a part of a warp, on one GB10, 29 December 2026: three runs of two builds with equal bytes (golden.txt)",
        "cases": len(cases), "blocks": len(cases) // ROUNDS, "threads": 32, "cases_sha256": hashlib.sha256(packed(cases)).hexdigest(), "words_of_an_operation": 64 * len(cases),
        "kinds": {k: {"what": t, "cases": [n for n, c in enumerate(cases) if c[0] == k][0:1] + [PER_KIND * ROUNDS]} for k, t in KINDS.items()},
        "build": ["nvcc -std=c++17 -O3 -arch=sm_121 device.cu -o device", "nvcc -std=c++17 -O3 -arch=sm_121 -DWRONG_MASK device.cu -o wrong"],
        "run": ["python3 -IB check.py --cases cases.bin", "for each op: ./device cases.bin OP > OP.bin, twice with equal bytes, then python3 -IB check.py --judge OP OP.bin", "the control: ./wrong cases.bin OP must be judged wrong for every op"],
        "operations": [{"op": i, "name": n, "expected_sha256": digest(expected(cases, i)), "gb10_sha256": golden[n]} for i, n in enumerate(OPS)],
        "never_capture": {what: {"why": why, "calls": [r[0] for r in refused() if r[1] == what]} for what, why in {
            "undefined": "PTX says so", "never ends": "lanes wait for each other, and a GPU would hang",
            "open": "the lanes that are waited for end later, and by the text of PTX the others then go on without them. The outcome hangs on when they end"}.items()},
        "not_fixed_by_ptx": ["the value of a true vote other than that it is not 0"],
    }


def no_reporter():
    """One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort."""
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))


def main():
    cases = make()
    if sys.argv[1] == "--manifest":
        (HERE / "manifest.json").write_text(json.dumps(manifest(cases), indent=1) + "\n")
        return 0
    if json.loads((HERE / "manifest.json").read_text())["cases_sha256"] != hashlib.sha256(packed(cases)).hexdigest(): sys.exit("FAIL the cases are not those of manifest.json")
    if sys.argv[1] == "--cases": pathlib.Path(sys.argv[2]).write_bytes(packed(cases)); return 0
    if sys.argv[1] == "--judge":
        op, got = int(sys.argv[2]), words(pathlib.Path(sys.argv[3]).read_bytes())
        want = expected(cases, op)
        unlike = sum(a != b for a, b in zip(got, want)) + abs(len(got) - len(want))
        print(f"{OPS[op]}: {unlike} of {len(want)} words unlike, {digest(got)}")
        return unlike != 0
    baseline, wrong, table = "--baseline" in sys.argv, 0, {}

    def one(job):
        op, kind = job
        mine = [c for c in cases if c[0] == kind]
        done, want = run(sys.argv[1], mine, op), expected(mine, op)
        if done.returncode: return "stops: " + done.stderr.decode().strip().splitlines()[0].split(": ", 1)[1].split(" (")[0]
        unlike = sum(a != b for a, b in zip(words(done.stdout), want))
        return f"{unlike} words unlike" if unlike else "right"
    with concurrent.futures.ThreadPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        jobs = [(op, kind) for op in range(len(OPS)) for kind in KINDS]
        for (op, kind), said in zip(jobs, pool.map(one, jobs)):
            table[OPS[op], kind] = said
            wrong += said != "right"
        # A mask that is wrong in one lane must show, for every operation: one more lane, one fewer, or another case's.
        weak = 0
        for op in range(len(OPS)):
            want = expected(cases, op)
            for name, spoil in (("without its lowest lane", lambda i, m: m & (m - 1) or m), ("with one more lane", lambda i, m: m | (m + 1) & FULL), ("all lanes", lambda i, m: FULL)):
                if expected(cases, op, spoil) == want: weak += 1; print(f"WEAK {OPS[op]}: a mask {name} gives the same answers")
        bad = []
        def stops(u):
            why, what, mask = u
            c = [("refused", mask, [1] * 32, [7] * 32, 0)] + [("rest", [0] * 32, [0] * 32, [0] * 32, 0)] * 3
            return [(why, what, OPS[op]) for op in (0, 3, 4, 9) if not run(sys.argv[1], c, op).returncode]
        for b in pool.map(stops, refused()): bad += b
    for kind in KINDS:
        said = {}
        for name in OPS: said.setdefault(table[name, kind], []).append(name)
        for s, names in said.items(): print(f"{kind}: {s}: {'all operations' if len(names) == len(OPS) else ', '.join(names)}")
    for why, what, name in bad: print(f"{what}, and it did not stop: {why}, {name}")
    bad = [b for b in bad if b[1] != "open"]
    print(f"{len(OPS)} operations, {len(cases)} cases of {len(KINDS)} kinds: {wrong} of {len(table)} not right; {weak} controls too weak; {len(bad)} calls ran that are undefined or never end")
    return 0 if baseline else bool(wrong or weak or bad)


if __name__ == "__main__": sys.exit(main())
