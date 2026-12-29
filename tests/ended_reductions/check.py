# SPDX-License-Identifier: Apache-2.0
"""Reductions over a mask with lanes that have ended: the cases, and what must come out.

    python3 -IB check.py PROGRAM             runs host.cpp's program on every case
    python3 -IB check.py --control PROGRAM   the same for one built with -DENDED_TAKE_PART: it must give the words with the ended lanes in them, and so be judged wrong
    python3 -IB check.py --cases FILE        writes the cases, for device.cu
    python3 -IB check.py --judge OP FILE [--control]   compares the words that device.cu gave for one operation, and prints their digest

What must come out is worked out from the lanes of the mask that have not ended, with Python's integers. It shares nothing with kernel.h, reference.h or the emulator."""
import concurrent.futures, functools, hashlib, os, pathlib, random, struct, subprocess, sys, tempfile

ROUNDS, UNSET, FULL = 4, 0xDEADBEEF, 0xFFFFFFFF
def signed(v): return v - 2**32 if v >> 31 else v
OPS = {"and": lambda v: functools.reduce(lambda a, b: a & b, v), "or": lambda v: functools.reduce(lambda a, b: a | b, v), "xor": lambda v: functools.reduce(lambda a, b: a ^ b, v),
       "add unsigned": lambda v: sum(v) & FULL, "add int": lambda v: sum(map(signed, v)) & FULL, "min unsigned": min, "min int": lambda v: min(v, key=signed), "max unsigned": max, "max int": lambda v: max(v, key=signed)}
KINDS = {"whole": "one mask of all lanes", "groups": "two to six groups", "one group": "one group, the other lanes do not call", "few left": "all lanes of a mask but one or two have ended", "nothing ended": "no lane has ended, for comparison"}
PER_KIND = 48  # blocks, of four cases each
# What a lane that has ended would have given: the least and the largest of both types, no bit and all bits. The others lie between, and keep one bit set and one clear.
EXTREMES = [0, FULL, 0x80000000, 0x7FFFFFFF]


def bits(lanes): return sum(1 << i for i in lanes)


@functools.lru_cache(None)
def make():
    """(kind, masks, values, ended). The lanes that have ended only become more within a block."""
    rng, cases = random.Random(20261229), []
    for kind in KINDS:
        for _ in range(PER_KIND):
            ended = 0
            for r in range(ROUNDS):
                lanes = list(range(32))
                parts = [lanes]
                if kind in ("groups", "one group"):
                    parts = [[] for _ in range(rng.randint(2, 6))]
                    for i in lanes: rng.choice(parts).append(i)
                    parts = [p for p in parts if p]
                    if kind == "one group": parts = [max(parts, key=len)]
                if kind == "few left": ended |= bits(rng.sample(lanes, rng.choice([30, 31]))) if not r else 0
                elif kind != "nothing ended": ended |= bits(rng.sample(lanes, rng.choice([1, 2, 5, 9]) if not r else rng.choice([0, 1, 4])))
                mask = [0] * 32
                for part in parts:
                    for i in part: mask[i] = bits(part)
                value = [EXTREMES[rng.randrange(4)] if ended >> i & 1 else rng.choice([rng.getrandbits(32), rng.getrandbits(30)]) & ~0x20 | 0x10 for i in lanes]
                if not ended & FULL == FULL: cases.append((kind, mask, value, ended))
    return cases


def packed(cases): return b"".join(struct.pack("<32I32II", *mask, *value, ended) for _, mask, value, ended in cases)
def expected(cases, op, control=False):
    out, rule = [], OPS[op]
    for _, mask, value, ended in cases:
        for lane in range(32):
            if ended >> lane & 1 or not mask[lane]: out.append(UNSET); continue
            out.append(rule([value[k] for k in range(32) if mask[lane] >> k & 1 and (control or not ended >> k & 1)]))
    return out


def words(data): return list(struct.unpack(f"<{len(data) // 4}I", data))
def digest(w): return hashlib.sha256(struct.pack(f"<{len(w)}I", *w)).hexdigest()
def differ(a, b): return sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))


def main():
    cases, control, names = make(), "--control" in sys.argv, list(OPS)
    if sys.argv[1] == "--cases": pathlib.Path(sys.argv[2]).write_bytes(packed(cases)); print(len(cases), "cases,", hashlib.sha256(packed(cases)).hexdigest()); return 0
    if sys.argv[1] == "--judge":
        got = words(pathlib.Path(sys.argv[3]).read_bytes())
        unlike = differ(got, expected(cases, names[int(sys.argv[2])], control))
        print(f"{names[int(sys.argv[2])]}: {unlike} of {len(got)} words unlike, {digest(got)}")
        return unlike != 0
    golden = dict(l.rsplit(" ", 1) for l in (pathlib.Path(__file__).parent / "golden.txt").read_text().splitlines()) if not control else {}
    program = [a for a in sys.argv[1:] if not a.startswith("--")][0]

    def one(job):
        n, kind = job
        mine = [c for c in cases if c[0] == kind]
        with tempfile.NamedTemporaryFile(prefix="reductions-") as f:
            f.write(packed(mine)), f.flush()
            done = subprocess.run([program, f.name, str(n)], capture_output=True, timeout=60)
        if done.returncode: return "stops: " + done.stderr.decode().strip().splitlines()[0].split(": ", 1)[1].split(" (")[0], 0
        got = words(done.stdout)
        unlike = differ(got, expected(mine, names[n], control))
        return f"{unlike} words unlike" if unlike else "right", differ(got, expected(mine, names[n]))
    jobs = [(n, kind) for n in range(len(names)) for kind in KINDS]
    with concurrent.futures.ThreadPoolExecutor(min(6, os.cpu_count() or 1)) as pool: table = dict(zip(jobs, pool.map(one, jobs)))
    for kind in KINDS:
        said = {}
        for n, name in enumerate(names): said.setdefault(table[n, kind][0], []).append(name)
        for s, who in said.items(): print(f"{kind}: {s}: {'all operations' if len(who) == len(names) else ', '.join(who)}")
    wrong = sum(s != "right" for s, _ in table.values())
    if control:
        seen = [sum(table[n, k][1] for k in KINDS) for n in range(len(names))]
        print(f"the control: {wrong} of {len(table)} are not the words with the ended lanes; judged as right, {min(seen)} to {max(seen)} words of an operation are unlike, {seen.count(0)} operations are not noticed")
        return bool(wrong or 0 in seen)
    other = sum(golden.get(n) != digest(expected(cases, n)) for n in names)
    print(f"{len(names)} operations, {len(cases)} cases of {len(KINDS)} kinds: {wrong} of {len(table)} not right, {other} digests are not those of the GB10")
    return bool(wrong or other)


if __name__ == "__main__": sys.exit(main())
