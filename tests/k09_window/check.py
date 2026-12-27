# SPDX-License-Identifier: Apache-2.0
"""A slot under factor commit in windows of 4, 5 and 6 rows at Nano's mixer geometry, on the unchanged K09.

    python3 tests/k09_window/check.py SPARKPLUG_GIT_REPOSITORY

Exit 0: both slots agree to the bit, both meet the oracle, every ring byte is accounted for, the layouts are those
listed and the fault is found at step 3. Exit 1: anything else. See README.md."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "k09_gdp"))
import check as k09  # tests/k09_gdp: the pins, the build, launch.cpp and its format
import oracle
import parts  # for the published layout rule and the trace
from check import need

# tests/gdp_factor.rs at daa208b9: G, D, START and the ring of nine. The mixer is the second of two in an entry.
HEADS, DK, DV, NH, D, START, RING = 24, 128, 64, 3, 3072, 60, 9
CH = HEADS * (DK + NH * (DK + DV))
WIDTH, HEAD, RECORD = CH + HEADS * DV, DV * DK, NH * (DK + DV) + 1  # HEAD and RECORD in floats
STATE = HEADS * HEAD * 4
OFFSET, STRIDE = STATE + CH * 6, 2 * (STATE + CH * 6)
RECH = ((NH + 4) & ~3) + NH * (DK + DV) + DK
# rows, the row that commits, the records the step replays, and (records at a time, segments over x) with the flag.
STEPS = [(4, 3, 0, (7, 1)), (8, 7, 0, (6, 1)), (4, 3, 7, (7, 1)), (5, 4, 3, (7, 1)), (6, 5, 4, (7, 1)), (6, 5, 5, (7, 1))]
RUNS = [(0, 1), (2, 2)]  # spk_launch and spk_launch_alone, with a scheduler seed each
BOUND = 2e-6             # of the oracle: relative over a step's states or records, and of a row's largest output in a head
REPLAY = "  if (p.fac_n >= kMaxChain)\n    for (uint32_t t = 0; t < chain; t++) replay("
FAULT = (REPLAY, REPLAY.replace("p.fac_n >= kMaxChain", "!p.reuse"))


def gen(n, off, s, bias):
    """gdp_factor.rs gen(): BF16 bits."""
    f32 = oracle.f32
    table = []
    for i in range(1000):
        b, = struct.unpack("<I", struct.pack("<f", f32(bias + f32(f32(f32(i / f32(1000)) * f32(s)) - f32(s) / 2))))
        table.append((b + 0x7FFF + (b >> 16 & 1)) >> 16)
    return [table[(i + off) * 2654435761 % 2**64 % 1000] for i in range(n)]


def raw(bits):
    return struct.pack(f"<{len(bits)}H", *bits)


def numbers(bits):
    return struct.unpack(f"<{len(bits)}f", b"".join(b"\0\0" + struct.pack("<H", b) for b in bits))


def weights():
    return dict(decay_beta=gen(HEADS * (1 + NH) * D, 3, 0.1, 0.0), conv=gen(CH * 4, 5, 1.0, 0.0),
                decay_params=gen(2 * HEADS, 11, 1.0, 0.0), o_norm=gen(HEADS * DV, 0, 0.2, 1.0))


def inputs(step, rows):
    return gen(rows * WIDTH, 101 * step, 2.0, 0.0), gen(rows * D, 7 + 101 * step, 1.0, 0.0)


def start():
    """The start state and its conv window: entry 1. The other entries hold bytes no step may read."""
    f32 = oracle.f32
    table = [f32(f32(f32(i / f32(1000)) * f32(0.2)) - f32(0.1)) for i in range(1000)]
    return [table[(i + 13) * 2654435761 % 1000] for i in range(STATE // 4)], gen(CH * 3, 17, 2.0, 0.0)


class Slot:
    """One copy of the slot, stepped by the program. check.play() takes it for a case."""
    entries = [None]

    def __init__(self, program, factor, room, seed, given):
        self.program, self.factor, self.room, self.seed, self.given = program, factor, room, seed, given
        S, window = start()
        junk = bytes(i * 31 % 251 for i in range(251))
        ring = bytearray((junk * (RING * STRIDE // 251 + 1))[:RING * STRIDE])
        ring[STRIDE + OFFSET:2 * STRIDE] = k09.f32s(S) + raw(window)
        self.ring, self.position, self.base, self.commit = bytes(ring), START, 1, 0

    def encode(self):
        w, (u, x) = self.given, self.now
        buffers = [raw(u), raw(x), k09.FILL16 * (self.rows * HEADS * DV), raw(w["decay_beta"]), raw(w["conv"]),
                   raw(w["decay_params"]), raw(w["o_norm"]), k09.FILL32 * (self.rows * HEADS * RECH)]
        return b"".join([struct.pack("<15I", HEADS, DK, DV, NH, D, self.rows, 0, self.factor, OFFSET, self.room, self.seed,
                                     k09.NONE, k09.NONE, 0, 1)]
                        + [struct.pack("<I", len(b)) + b for b in buffers]
                        + [struct.pack("<6I", self.position, self.base, self.commit, RING, STRIDE, len(self.ring)), self.ring])

    def full(self, r):
        return not self.factor or r == 0 or (self.position + r + 1) % 64 == 0

    def step(self, number, rows, commit):
        """Runs one step and commits. Returns what is wrong with it, if anything, and what it left."""
        self.rows, self.now = rows, inputs(number, rows)
        got, wrong = k09.play(self.program, [self])
        if wrong:
            return wrong, None
        got, before = got[0], self.ring
        if (got["status"], got["said"], got["room"], got["kept"], got["flags"]) != (0, "", 0, 1, [0]):
            return f"status {got['status']} {got['said']!r}, flags {got['flags']}, kept {got['kept']}", None
        ring, rest = got["rings"][0], bytearray(got["rings"][0])
        left = dict(out=got["out"], records=got["records"], full={}, window=[], record={})
        for r in range(rows):
            at = (self.base + 1 + r) % RING * STRIDE + OFFSET
            left["window"].append(ring[at + STATE:at + STATE + CH * 6])
            own = [(at + STATE, CH * 6)]
            if self.full(r):
                left["full"][r] = ring[at:at + STATE]
                own.append((at, STATE))
            else:
                own += [(at + hh * HEAD * 4, RECORD * 4) for hh in range(HEADS)]
                left["record"][r] = [ring[a:a + n] for a, n in own[1:]]
                if any(ring[a:a + n] == before[a:a + n] for a, n in own[1:]):
                    return f"row {r}: a head's record was not written", None
            for a, n in own:
                rest[a:a + n] = before[a:a + n]
        if rest != before:
            return "a write to the ring outside what the rows own", None
        self.ring, self.base, self.commit, self.position = ring, (self.base + 1 + commit) % RING, commit, self.position + 1 + commit
        return None, left


def follow(hh):
    """The oracle: head `hh` through all steps on FP64 states, with no ring and no records."""
    w, (S, window) = weights(), start()
    split = lambda flat, n: [list(flat[i:i + n]) for i in range(0, len(flat), n)]
    k0, v0 = HEADS * DK, HEADS * DK * (1 + NH)
    places = [("q", hh * DK, DK)] + [(("k", j), k0 + (hh * NH + j) * DK, DK) for j in range(NH)] \
        + [(("v", j), v0 + (hh * NH + j) * DV, DV) for j in range(NH)]
    S = split(S[hh * HEAD:(hh + 1) * HEAD], DK)
    window = {name: split(numbers(window[at * 3:(at + n) * 3]), 3) for name, at, n in places}
    conv = {name: split(numbers(w["conv"][at * 4:(at + n) * 4]), 4) for name, at, n in places}
    each = lambda table, letter: [table[letter, j] for j in range(NH)]
    row_of = lambda i: numbers(w["decay_beta"][i * D:(i + 1) * D])
    gates, params = [row_of(hh)] + [row_of(HEADS + hh * NH + j) for j in range(NH)], numbers(w["decay_params"])
    o_norm, result = numbers(w["o_norm"][hh * DV:(hh + 1) * DV]), []
    for number, (rows, commit, _, _) in enumerate(STEPS):
        u, x = inputs(number, rows)
        for r in range(rows):
            now = u[r * WIDTH:(r + 1) * WIDTH]
            new = {name: numbers(now[at:at + n]) for name, at, n in places}
            _, y, (e, updates) = oracle.head(
                oracle.Double, S, window, new["q"], each(new, "k"), each(new, "v"), numbers(now[CH + hh * DV:CH + (hh + 1) * DV]),
                conv["q"], each(conv, "k"), each(conv, "v"), numbers(x[r * D:(r + 1) * D]), gates[0], gates[1:], params[hh],
                params[HEADS + hh], o_norm, 0.0)
            rn = 1 / math.sqrt(math.fsum(t * t for t in y) / DV + 1e-5)
            out = [t * rn * o for t, o in zip(y, o_norm)]  # before it is rounded to BF16
            off = BOUND * max(map(abs, out))
            out = [numbers([oracle.bf16_bits(t - off, 0.0), oracle.bf16_bits(t + off, 0.0)]) for t in out]
            record = sum((k for k, _ in updates), []) + sum((v for _, v in updates), []) + [e]
            result.append((out, k09.f32s(sum(S, [])), k09.f32s(record),
                           [(at, k09.bf16s(sum(window[name], []))) for name, at, _ in places]))
        assert commit == rows - 1  # every row commits here, so the states only go forward
    return result


def distance(pairs):
    """Relative distance of two buffers of FP32; infinite for a value that is not finite."""
    d2 = w2 = 0.0
    for seen, want in pairs:
        for a, b in zip(struct.unpack(f"<{len(want) // 4}f", seen), struct.unpack(f"<{len(want) // 4}f", want)):
            if not math.isfinite(a):
                return math.inf
            d2, w2 = d2 + (a - b) ** 2, w2 + b * b
    return math.sqrt(d2 / w2)


def meets(left, want):
    """What a step left against the oracle's rows: what is wrong, how far off its states and records
    are, its outputs, and those for which the bound allows more than one BF16 value."""
    rows = len(left["window"])
    seen = numbers(struct.unpack(f"<{rows * HEADS * DV}H", left["out"]))
    allowed = sum((head[r][0] for r in range(rows) for head in want), [])
    bad = sum(not low <= value <= high for value, (low, high) in zip(seen, allowed))
    state = max(distance([(S[hh * HEAD * 4:(hh + 1) * HEAD * 4], want[hh][r][1]) for hh in range(HEADS)]) for r, S in left["full"].items())
    record = max([distance([(f[hh], want[hh][r][2]) for hh in range(HEADS)]) for r, f in left["record"].items()], default=0.0)
    windows = all(left["window"][r][at * 6:at * 6 + len(w)] == w for r in range(rows) for head in want for at, w in head[r][3])
    wrong = None
    if not windows:
        wrong = "a conv window"
    elif bad or not max(state, record) <= BOUND:
        wrong = f"{bad} of {len(seen)} outputs, states {state:.1e} off, records {record:.1e} off"
    return wrong, max(state, record), len(seen), sum(low != high for low, high in allowed)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with tempfile.TemporaryDirectory(prefix="k09-window-") as temp, ThreadPoolExecutor(4) as pool, ProcessPoolExecutor(4) as heads:
        followed = heads.map(follow, range(HEADS))
        out = Path(temp)
        crate = out / "good/crates/sparkplug-cuda"
        k09.materialize(sys.argv[1], crate)
        sources = [k09.ROOT / "emu/api.cpp", k09.ROOT / "emu/cuda_emu.cpp", k09.ADAPTER / "runtime.cpp"]
        objects = [out / f"{s.stem}.o" for s in sources]
        for source, built in zip(sources, pool.map(lambda s: k09.compile_in(crate, s, out / f"{s.stem}.o", ["-c"]), sources)):
            need(built.returncode == 0, f"{source.name} builds", built.stderr)

        def program(name, edits):
            copy_of = out / name / "crates/sparkplug-cuda"
            for path in k09.PINS if edits else ():
                (copy_of / path).parent.mkdir(parents=True, exist_ok=True)
                (copy_of / path).write_bytes((crate / path).read_bytes())
            for old, new in edits:
                text = (copy_of / k09.K).read_text()
                if text.count(old) != 1:
                    raise SystemExit(f"FAIL {k09.K} has {text.count(old)} places for: {old}")
                (copy_of / k09.K).write_text(text.replace(old, new))
            built = k09.compile_in(copy_of, k09.HERE / "launch.cpp", out / name / "k09", objects)
            if built.returncode:
                raise SystemExit(f"FAIL {name} does not build: {built.stderr}")
            return out / name / "k09"

        good, trace, fault = pool.map(program, ["good", "trace", "fault"], [[], parts.TRACE, [FAULT]])
        print("ok the unchanged K09, a copy that tells its layout and the fault build", flush=True)
        given = weights()

        def walk(job):
            """All steps of one slot: per step (what is wrong, what it left, position before it)."""
            binary, factor, room, seed = job
            slot, result = Slot(binary, factor, room, seed, given), []
            for number, (rows, commit, chain, _) in enumerate(STEPS):
                due = next((t for t in range(slot.commit) if (slot.position - t) % 64 == 0), slot.commit)
                assert due == chain  # SpkStepCtl::factor_chain
                wrong, left = slot.step(number, rows, commit)
                result.append((wrong, left))
                if wrong:
                    break
            return result

        jobs = [(good, factor, *run) for run in RUNS for factor in (0, 1)] + [(fault, 1, *RUNS[0])]
        walks = list(pool.map(walk, jobs))
        plain, broken = walks[0], walks[-1]
        rows_of, want = 0, list(followed)
        for number, (rows, _, chain, _) in enumerate(STEPS):
            for (_, factor, room, seed), steps in zip(jobs[:-1], walks):
                wrong, left = steps[number]
                where = f"step {number + 1}, factor {factor}, room {room}, seed {seed}"
                if wrong:
                    sys.exit(f"FAIL {where}: {wrong}")
                wrong = differs(left, plain[number][1])
                if wrong:
                    sys.exit(f"FAIL {where}: {wrong} differs from the slot on full states")
            due = [head[rows_of:rows_of + rows] for head in want]
            verdicts = [meets(steps[number][1], due) for steps in walks[:2]]
            for (wrong, *_), side in zip(verdicts, ("full states", "factor commit")):
                if wrong:
                    sys.exit(f"FAIL step {number + 1}, {side}, against the oracle: {wrong}")
            print(f"ok step {number + 1}: {rows} rows after {chain} records, both slots equal to the bit; "
                  f"all {verdicts[0][2]} outputs meet the oracle, {verdicts[0][3]} of them with more than one BF16 value allowed, "
                  f"states and records at most {max(v[1] for v in verdicts):.1e} off", flush=True)
            if number == 2:
                third = due
            rows_of += rows

        layouts = []
        slot = Slot(trace, 1, *RUNS[0], given)
        for number, (rows, commit, _, listed) in enumerate(STEPS):
            slot.rows, slot.now = rows, inputs(number, rows)
            said = subprocess.run([str(trace)], input=struct.pack("<I", 1) + slot.encode(), capture_output=True, timeout=300)
            seen = [tuple(map(int, l.split()[1:])) for l in said.stderr.decode().splitlines() if l.startswith("L ")]
            rule = parts.layout(rows, DK, DV, NH, D, 1)
            need(said.returncode == 0 and seen == [rule] and rule[:2] == listed,
                 f"{rows} rows: {rule[0]} records at a time, segments {'over x' if rule[1] else 'apart'}, {rule[2]} bytes", f"{seen} {rule}")
            slot.position, slot.base, slot.commit = slot.position + 1 + commit, (slot.base + 1 + commit) % RING, commit

        early = [wrong or differs(left, plain[n][1]) for n, (wrong, left) in enumerate(broken[:3])]
        need(early[:2] == [None, None] and len(early) == 3 and early[2] and broken[2][1],
             f"found at step 3 and not before: the staged records never replayed ({early[2]} differs)", early)
        against = meets(broken[2][1], third)[0]
        need(against, f"the oracle finds it too: {against}")
    print("K09 windows of 4 to 6 rows under factor commit: synthetic CPU case only. No device parity and no production coverage.")


def differs(left, plain):
    """The first thing a slot left that is not what the slot on full states left."""
    for key in ("out", "records", "window"):
        if left[key] != plain[key]:
            return key
    return next((f"the state after row {r}" for r, S in left["full"].items() if S != plain["full"][r]), None)


if __name__ == "__main__":
    main()
