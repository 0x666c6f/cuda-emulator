# SPDX-License-Identifier: Apache-2.0
"""K09's factor records staged in parts, over x: the path no case of check.py takes.

    python3 tests/k09_gdp/parts.py SPARKPLUG_GIT_REPOSITORY

The kernel and the wrapper are those of check.py, unchanged, and so are the oracle and the comparison.
Exit 0: all cases match and take the parts listed, all refusals refuse and all faults are found. Exit 1: anything else."""

from concurrent.futures import ThreadPoolExecutor
import copy
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import check  # beside this file
import oracle
from check import K, UNSUPPORTED, need

LIMIT, MOST = 101376, 7  # bytes of a block's shared memory; records before a start state
ROUND = 1e-6             # what the last few FP32 operations of an output may be off, relative
check.MARGIN = 0.0       # hundreds of outputs always have some next to a BF16 tie: judge() settles those


def layout(rows, dk, dv, nh, d, factor):
    """What the published rule makes of a shape: records staged at a time (0: refused), reuse and the bytes."""
    up = lambda n, to: (n + to - 1) // to * to
    record, hch, roles = (nh * (dk + dv) + 1) * 4, dk + nh * (dk + dv), nh + 1
    record = up(record, 16) if up(record, 16) <= dv * dk * 4 else record
    inputs = sum(up(n, 16) for n in (hch * 6, hch * 8, dv * 2, rows * (hch + dv) * 2))
    early = up(rows * d * 2, 16) + up(roles * d * 2, 16)
    late = sum(up(n, 16) for n in (roles * rows * 1024, rows * (up(nh + 1, 4) + nh * (dk + dv) + dk) * 4, rows * roles * 4))
    records = up(MOST * record, 16) if factor else 0
    size = inputs + early + late + records
    if size <= LIMIT or up(dv * dk // 8, 32) // 32 < roles * 8:
        return (MOST if size <= LIMIT else 0), 0, size
    size = inputs + max(early, late) + records
    at_once = min(rows * d * 2 // record, MOST - 1)
    if size <= LIMIT or not factor or not at_once:
        return (MOST if size <= LIMIT else 0), 1, size
    size = inputs + max(early, late)
    return (at_once if size <= LIMIT else 0), 1, size


class Case(check.Case):
    def expected_entry(self, e, entry):
        # More records than a window has rows: K09 has no room for them, whatever the ring holds.
        return None if entry["commit"] > MOST else super().expected_entry(e, entry)

    def layout(self, **change):
        shape = dict(rows=self.rows, dk=self.dk, dv=self.dv, nh=self.nh, d=self.d, factor=self.factor)
        return layout(**{**shape, **change})

    def parts(self, entry):
        """The records of each part of an entry's chain."""
        if self.rows >= entry["ring"] or entry["commit"] + 2 > entry["ring"] or entry["commit"] > MOST:
            return []
        chain, n = min(entry["commit"], entry["position"] % 64), self.layout()[0]
        return [min(n, chain - t) for t in range(0, chain, n)]


def cases():
    # name, arithmetic, seed, heads, dk, dv, nh, d, rows, entries (position, ring_base, commit_row, ring entries), factor
    return [
        Case("exact: 6 + 1, 6 and no records", oracle.Exact, 1, 2, 64, 128, 3, 5120, 3,
             [(61, 2, 7, 9), (70, 1, 7, 12), (128, 4, 5, 7)], 1),
        Case("ordinary: two at a time", oracle.Double, 1, 2, 32, 256, 3, 512, 7,
             [(61, 3, 7, 9), (68, 0, 5, 8), (67, 1, 7, 10), (100, 5, 8, 12)], 1),
        Case("ordinary: a head of production's shape, 8 rows", oracle.Double, 1, 2, 128, 64, 3, 3072, 8,
             [(61, 3, 7, 9), (40, 0, 7, 8), (90, 10, 3, 11)], 1),
    ]


PARTS = [[[6, 1], [6], []], [[2, 2, 2, 1], [2, 2], [2, 1], []], [[6, 1], [], [3]]]


def ranges(case, expected, got):
    """What each output may be, given the gated reads the kernel left, as {place in out: (low, high)} in bits. The reads
    themselves are compared with the oracle's, so only the output's own few FP32 operations are in doubt here."""
    voff, allowed = ((case.nh + 4) & ~3) + case.nh * case.dk, {}
    for e, want in enumerate(expected):
        for r, hh in want["out"] if want else ():
            at = (((e * case.heads + hh) * case.rows + r) * case.rech + voff) * 4
            y = struct.unpack_from(f"<{case.dv}f", got["records"], at)
            if not all(map(math.isfinite, y)):
                return {}
            rn = 1 / math.sqrt(math.fsum(t * t for t in y) / len(y) + 1e-5)
            for a, t in enumerate(y):
                middle = t * rn * case.o_norm[hh * case.dv + a]
                off = ROUND * abs(middle)
                allowed[((e * case.rows + r) * case.heads + hh) * case.dv + a] = tuple(
                    oracle.bf16_bits(v, 0.0) for v in ((middle - off, middle + off) if off else (middle, middle)))
    return allowed


def judge(case, expected, got, stats):
    """check.compare, with each output held to its range instead of to the oracle's rounding of FP64 reads."""
    settled = copy.deepcopy(expected)
    for at, (low, high) in ranges(case, expected, got).items():
        seen, = struct.unpack_from("<H", got["out"], at * 2)
        row, a = divmod(at, case.dv)
        entry, r = divmod(row // case.heads, case.rows)
        stats["ties"] = stats.get("ties", 0) + (low != high)
        settled[entry]["out"][r, row % case.heads][a] = seen if seen in (low, high) else low
    return check.compare(case, settled, got, stats)


def fresh():
    return dict(values=0, out=0, off=0.0)


def controls(case, expected, got):
    """Changes to a correct result, and whether the comparison has to refuse them."""
    allowed, voff = ranges(case, expected, got), ((case.nh + 4) & ~3) + case.nh * case.dk
    plain = next(at for at, (low, high) in allowed.items() if low == high)
    tie, (low, high) = next((at, pair) for at, pair in allowed.items() if pair[0] != pair[1])

    def put(key, at, raw):
        return {**got, key: got[key][:at] + raw + got[key][at + len(raw):]}

    (to, hh), nan = next(iter(expected[0]["S"])), struct.pack("<f", math.nan)
    ring = list(got["rings"])
    at = to * case.stride + case.offset + hh * case.dv * case.dk * 4 + 20
    ring[0] = ring[0][:at] + nan + ring[0][at + 4:]
    seen, = struct.unpack_from("<H", got["out"], plain * 2)
    return {
        "an output one BF16 step off": (put("out", plain * 2, struct.pack("<H", seen + 1)), True),
        "a NaN inside a gated read": (put("records", (voff + 5) * 4, nan), True),
        "a NaN inside a state": ({**got, "rings": ring}, True),
        "a tie on its low side": (put("out", tie * 2, struct.pack("<H", low)), False),
        "a tie on its high side": (put("out", tie * 2, struct.pack("<H", high)), False),
    }


def refusals(case):
    """Shapes for which no layout is small enough, with the bytes of the last one tried."""
    room = "K09: a head's inputs for {} rows ({} bytes) do not fit the shared memory of a block".format
    return {
        "two more of d_model than fit in parts": dict(d=3298),
        "a warp too few to hold every segment": dict(dv=62),
        "a role too many for the warps": dict(nh=4),
        "an x smaller than one record": dict(dk=32, dv=250, d=240, rows=7),
        "no factor records, and still too large": dict(d=3298, factor=0),
    }, room


LOOP = "for (uint32_t t0 = 0; t0 < chain; t0 += p.fac_n) {"
COPY = "record(t0 + t), p.factor_bytes);\n"
COMMIT, WAIT, SYNC = "      cp_commit();\n", "      cp_wait<0>();\n", "      __syncthreads();\n"
REPLAY = "      for (uint32_t t = 0; t < n; t++) replay(S, (const float*)(sm + p.at.fac + t * p.factor_bytes), arow, part, tpr, p.dk, p.dv, p.nh);\n"
FAULTS = {
    "every part stages the first records": (COPY, COPY.replace("t0 + t", "t")),
    "only the first part": (LOOP, LOOP.replace("t0 += p.fac_n", "t0 += chain")),
    "the short last part left out": (LOOP, LOOP.replace("t0 < chain", "t0 + p.fac_n <= chain")),
    "the short last part taken for a whole one": ("const uint32_t n = min(chain - t0, p.fac_n);", "const uint32_t n = p.fac_n;"),
    "the parts backwards": (COPY, COPY.replace("t0 + t", "chain - t0 - n + t")),
    "one record more at a time than x has room for": ("over_x < kMaxChain ? over_x :", "over_x + 1u < kMaxChain ? over_x + 1u :"),
    "the records over gate_w": ("p.at.fac = fac_n < kMaxChain ? p.at.x", "p.at.fac = fac_n < kMaxChain ? p.at.gate_w"),
    "the wait behind the replay": (COMMIT + WAIT + SYNC + REPLAY, COMMIT + SYNC + REPLAY + WAIT),
    "no barrier before the replay": (WAIT + SYNC + REPLAY, WAIT + REPLAY),
    "no barrier after the replay": (REPLAY + SYNC, REPLAY),
    "segments stored before all is read": ("if (!p.reuse) put(item);", "put(item);"),
}
# A copy that tells the layout it launches with and every part a block replays.
SIZE = "  p.at.bytes = (uint32_t)bytes;\n"
TRACE = [(SIZE, SIZE + '  fprintf(stderr, "L %u %u %u\\n", p.fac_n, p.reuse, p.at.bytes);\n'),
         (COPY, COPY + '      if (tid == 0u) fprintf(stderr, "P %u %u %u %u\\n", blockIdx.y, blockIdx.x, t0, n);\n')]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with tempfile.TemporaryDirectory(prefix="k09-parts-") as temp, ThreadPoolExecutor(4) as pool:
        out = Path(temp)
        crate = out / "good/crates/sparkplug-cuda"
        check.materialize(sys.argv[1], crate)
        sources = [check.ROOT / "emu/api.cpp", check.ROOT / "emu/cuda_emu.cpp", check.ADAPTER / "runtime.cpp"]
        objects = [out / f"{s.stem}.o" for s in sources]
        for source, built in zip(sources, pool.map(lambda s: check.compile_in(crate, s, out / f"{s.stem}.o", ["-c"]), sources)):
            need(built.returncode == 0, f"{source.name} builds", built.stderr)

        def program(name, edits):
            """The kernel with these edits, built."""
            copy_of = out / name / "crates/sparkplug-cuda"
            for path in check.PINS if edits else ():
                (copy_of / path).parent.mkdir(parents=True, exist_ok=True)
                (copy_of / path).write_bytes((crate / path).read_bytes())
            for old, new in edits:
                text = (copy_of / K).read_text()
                if text.count(old) != 1:
                    raise SystemExit(f"FAIL {K} has {text.count(old)} places for: {old}")
                (copy_of / K).write_text(text.replace(old, new))
            built = check.compile_in(copy_of, check.HERE / "launch.cpp", out / name / "k09", objects)
            if built.returncode:
                raise SystemExit(f"FAIL {name} does not build: {built.stderr}")
            return out / name / "k09"

        builds = {name: pool.submit(program, name, edits) for name, edits in
                  [("good", []), ("trace", TRACE)] + [(f"fault{i}", [edit]) for i, edit in enumerate(FAULTS.values())]}
        table = cases()
        expected = [c.expected() for c in table]
        good = builds["good"].result()
        print("ok the unchanged K09 builds and links", flush=True)

        def run(job):
            case, want, room, seed = job
            case = copy.copy(case)
            case.room, case.seed = room, seed
            stats = fresh()
            got, wrong = check.play(good, [case])
            wrong = wrong or judge(case, want, got[0], stats)
            return stats, wrong and f"FAIL {case.name}, room {room}, seed {seed}: {wrong}"

        for number, (case, want) in enumerate(zip(table, expected), 1):
            results = list(pool.map(run, [(case, want, room, seed) for room in check.ROOMS for seed in check.SEEDS]))
            for _, wrong in results:
                if wrong:
                    sys.exit(wrong)
            stats = [s for s, _ in results]
            off = "to the bit" if case.op is oracle.Exact else f"at most {max(s['off'] for s in stats):.1e} off"
            print(f"ok case {number}, {case.name}: {stats[0]['values']} FP32 values {off}, {stats[0]['out']} outputs, "
                  f"{stats[0]['ties']} of them near a tie", flush=True)

        case, want = table[1], expected[1]
        got = check.play(good, [case])[0][0]
        for name, (changed, refuse) in controls(case, want, got).items():
            wrong = judge(case, want, changed, fresh())
            need(bool(wrong) == refuse, f"the comparison {'refuses' if refuse else 'allows'} {name}", wrong)

        trace = builds["trace"].result()
        for number, (case, listed) in enumerate(zip(table, PARTS), 1):
            data = struct.pack("<I", 1) + case.encode()
            said = subprocess.run([str(trace)], input=data, capture_output=True, timeout=300)
            lines = [line.split() for line in said.stderr.decode().splitlines()]
            layouts = [tuple(map(int, l[1:])) for l in lines if l[0] == "L"]
            ran = sorted(tuple(map(int, l[1:])) for l in lines if l[0] == "P")
            rule = [case.parts(entry) for entry in case.entries]
            wanted = sorted((e, hh, sum(p[:i]), n) for e, p in enumerate(listed) for i, n in enumerate(p) for hh in range(case.heads))
            need(said.returncode == 0 and layouts == [case.layout()] and rule == listed and ran == wanted,
                 f"case {number} runs with {layouts[0][0]} records at a time, segments over x and {layouts[0][2]} bytes; its entries' parts: "
                 + ", ".join("+".join(map(str, p)) or "none" for p in listed), f"{layouts} {case.layout()} {rule} {ran}")

        shape = table[2]
        changes, message = refusals(shape)
        for name, change in changes.items():
            fits, _, size = shape.layout(**change)
            case = copy.copy(shape)
            rows = change.get("rows", shape.rows)
            case.args = {**{k: v for k, v in change.items() if k != "rows"}, "rows": rows * len(shape.entries), "entry_rows": rows}
            got, wrong = check.play(good, [case])
            if wrong:
                sys.exit(f"FAIL the refusal of {name}: {wrong}")
            got = got[0]
            n = shape.rows * len(shape.entries) * shape.heads
            untouched = (got["out"], got["records"], got["rings"], got["flags"], got["kept"]) == (
                check.FILL16 * (n * shape.dv), check.FILL32 * (n * case.rech), case.rings, [0] * len(case.entries), 1)
            need(not fits and (got["status"], got["said"]) == (UNSUPPORTED, message(rows, size)) and untouched,
                 f"refused, nothing written: {name} ({size} bytes)", f"{got['status']} {got['said']} {size}")

        def broken(item):
            i, name = item
            faulty, found = builds[f"fault{i}"].result(), []
            for number, (template, want) in enumerate(zip(table, expected), 1):
                case = copy.copy(template)
                case.room, case.seed = 2, 1
                got, wrong = check.play(faulty, [case])
                if wrong:
                    return f"FAIL {case.name}: it stopped, which is not the difference looked for: {wrong}"
                wrong = judge(case, want, got[0], fresh())
                if wrong:
                    found.append((number, wrong))
            return f"cases {' '.join(str(n) for n, _ in found)}; {found[0][1]}" if found else "FAIL not found"

        for name, found in zip(FAULTS, pool.map(broken, enumerate(FAULTS))):
            need(not found.startswith("FAIL"), f"found: {name} ({found})", found)
    print("K09 records in parts: synthetic CPU cases only. No device parity and no production coverage.")


if __name__ == "__main__":
    main()
