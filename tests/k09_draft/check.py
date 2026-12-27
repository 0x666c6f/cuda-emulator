# SPDX-License-Identifier: Apache-2.0
"""What a draft row of K09 writes at Nano's mixer geometry, in the ring of four entries, and what it leaves alone.

    python3 tests/k09_draft/check.py SPARKPLUG_GIT_REPOSITORY
    python3 tests/k09_draft/check.py --expected      the oracle's answer alone: nothing is built or launched

Exit 0: both steps are as the oracle said beforehand, every other ring byte is untouched, and the fault is found by
that and by nothing else. Exit 1: anything else. See README.md."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "k09_gdp"))
import check as k09  # tests/k09_gdp: the pins, the build, launch.cpp, its format and the comparison
import oracle
import parts  # the published layout rule, the trace, and the comparison of outputs next to a BF16 tie
from check import need

# tests/gdp_factor.rs at daa208b9, a_draft_row_writes_only_its_factors_and_the_base_entry_is_only_read.
HEADS, DK, DV, NH, D, ROWS, RING, BASE = 24, 128, 64, 3, 3072, 3, 4, 1
CH = HEADS * (DK + NH * (DK + DV))
WIDTH, HEAD, RECORD = CH + HEADS * DV, DV * DK, NH * (DK + DV) + 1  # HEAD and RECORD in floats
STATE = HEADS * HEAD * 4
OFFSET, STRIDE = STATE + CH * 6, 2 * (STATE + CH * 6)  # the mixer is the second of two in an entry
FULL = {60: [0], 61: [0, 2]}  # by position, the rows stored in full: row 2 of the second step ends on 64
RUNS = [(0, 1), (2, 2)]       # spk_launch and spk_launch_alone, with a scheduler seed each
FROZEN = "e062e67563144ce9be8bd1fea6404173877d4a5d56ce4a22d8915c81d2b08f26"
# Every row's state is stored, and a draft row's record then goes over the start of it.
STORE = "if (store && live && stores_full(r)) store8("
FAULT = (STORE, "if (store && live) store8(")


def table(s, bias, shift):
    """gdp_factor.rs: (k as f32 / 1000.0 * s - shift) + bias for the thousand k there are, in FP32."""
    f32 = oracle.f32
    return [f32(f32(bias) + f32(f32(f32(k / 1000) * f32(s)) - f32(shift))) for k in range(1000)]


def pick(values, n, off):
    return [values[(i + off) * 2654435761 % 1000] for i in range(n)]


def gen(n, off, s, bias=0.0):
    """gdp_factor.rs gen(): the values, rounded to BF16."""
    rounded = []
    for v in table(s, bias, oracle.f32(s) / 2):
        b, = struct.unpack("<I", struct.pack("<f", v))
        rounded.append(struct.unpack("<f", struct.pack("<I", (b + 0x7FFF + (b >> 16 & 1)) >> 16 << 16))[0])
    return pick(rounded, n, off)


def split(flat, n):
    return [flat[i:i + n] for i in range(0, len(flat), n)]


class Step(parts.Case):
    """One step of the consumer's test, on its own numbers, over given ring bytes."""

    def __init__(self, position, factor):
        self.name, self.op, self.factor = f"position {position}, {'factors' if factor else 'full states'}", oracle.Double, factor
        self.heads, self.dk, self.dv, self.nh, self.d, self.rows = HEADS, DK, DV, NH, D, ROWS
        self.ch, self.state, self.offset, self.stride = CH, STATE, OFFSET, STRIDE
        self.rech, self.position = ((NH + 4) & ~3) + NH * (DK + DV) + DK, position
        self.gates, self.conv = split(gen(HEADS * (1 + NH) * D, 3, 0.1), D), split(gen(CH * 4, 5, 1.0), 4)
        params = gen(2 * HEADS, 11, 1.0)
        self.a_log, self.dt_bias, self.o_norm = params[:HEADS], params[HEADS:], gen(HEADS * DV, 0, 0.2, 1.0)
        self.u = [split(gen(ROWS * WIDTH, 101 * position, 2.0), WIDTH)]
        self.x = [split(gen(ROWS * D, 7 + 101 * position, 1.0), D)]
        self.S, self.window = pick(table(0.2, 0.0, 0.1), STATE // 4, 13), gen(CH * 3, 17, 2.0)
        only = lambda values: [values if at == BASE else None for at in range(RING)]  # the oracle has no other entry to read
        self.entries = [dict(position=position, base=BASE, commit=0, ring=RING, S=only(self.S), window=only(self.window))]

    def first_ring(self):
        """Entry 1 holds the start state; the others hold bytes no step may read."""
        ring = bytearray(i * 31 % 251 for i in range(RING * STRIDE))
        ring[BASE * STRIDE + OFFSET:(BASE + 1) * STRIDE] = k09.f32s(self.S) + k09.bf16s(self.window)
        return bytes(ring)

    def on(self, ring, room, seed):
        self.rings, self.room, self.seed = [ring], room, seed
        return self

    def encode(self):
        buffers = [k09.bf16s(sum(self.u[0], [])), k09.bf16s(sum(self.x[0], [])), k09.FILL16 * (ROWS * HEADS * DV),
                   k09.bf16s(sum(self.gates, [])), k09.bf16s(sum(self.conv, [])), k09.bf16s(self.a_log + self.dt_bias),
                   k09.bf16s(self.o_norm), k09.FILL32 * (ROWS * HEADS * self.rech)]
        head = struct.pack("<15I", HEADS, DK, DV, NH, D, ROWS, 0, self.factor, OFFSET, self.room, self.seed, k09.NONE, k09.NONE, 0, 1)
        entry = struct.pack("<6I", self.position, BASE, 0, RING, STRIDE, len(self.rings[0]))
        return head + b"".join(struct.pack("<I", len(b)) + b for b in buffers) + entry + self.rings[0]


def answer(key):
    return Step(*key).expected()


def share(row, hh):
    """Where head hh's share of the state after a row starts in the ring."""
    return (BASE + 1 + row) % RING * STRIDE + OFFSET + hh * HEAD * 4


def digest(want):
    """Of every expected state, record, window and gated read as FP32, full states of the draft rows included."""
    h = hashlib.sha256()
    for key in sorted(want):
        for kind in ("S", "record", "reads"):
            for at, values in sorted(want[key][0][kind].items()):
                h.update(f"{key} {kind} {at}".encode() + k09.f32s(values))
        for at, raw in sorted(want[key][0]["window"].items()):
            h.update(f"{key} window {at}".encode() + raw)
    return h.hexdigest()


def freeze(want):
    """What the oracle's answers have to say themselves, before anything is compared with them."""
    for position, full in FULL.items():
        got = want[position, 1][0]
        entry = lambda r: (BASE + 1 + r) % RING
        need({at for at, _ in got["S"]} == {entry(r) for r in full}
             and {at for at, _ in got["record"]} == {entry(r) for r in range(ROWS) if r not in full}
             and {len(v) for v in got["record"].values()} == {RECORD},
             f"position {position}: rows {full} in full, a record of {RECORD} floats of {HEAD} for each other row and head")
    now = digest(want)
    print("ok" if now == FROZEN else "note", "expected before any launch:", now,
          "as frozen" if now == FROZEN else f"and not {FROZEN}: another C library may round its curves differently", flush=True)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    keys = [(position, factor) for position in FULL for factor in (1, 0)]
    with ProcessPoolExecutor(4) as pool:
        want = dict(zip(keys, pool.map(answer, keys)))
    freeze(want)
    if sys.argv[1] == "--expected":
        return
    with tempfile.TemporaryDirectory(prefix="k09-draft-") as temp, ThreadPoolExecutor(4) as pool:
        out = Path(temp)
        crates = {name: out / name / "crates/sparkplug-cuda" for name in ("good", "trace", "fault")}
        k09.materialize(sys.argv[1], crates["good"])
        for name, edits in (("trace", parts.TRACE), ("fault", [FAULT])):
            for path in k09.PINS:
                (crates[name] / path).parent.mkdir(parents=True, exist_ok=True)
                (crates[name] / path).write_bytes((crates["good"] / path).read_bytes())
            text = (crates[name] / k09.K).read_text()
            for old, new in edits:
                need(text.count(old) == 1, f"one place to edit for the {name} build", old)
                text = text.replace(old, new)
            (crates[name] / k09.K).write_text(text)
        core = [k09.ROOT / "emu/api.cpp", k09.ROOT / "emu/cuda_emu.cpp", k09.ADAPTER / "runtime.cpp"]
        build = lambda name: k09.compile_in(crates[name], k09.HERE / "launch.cpp", out / name / "k09", core)
        for name, built in zip(crates, pool.map(build, crates)):
            need(built.returncode == 0, f"the {name} build", built.stderr)

        def play(name, step):
            got, wrong = k09.play(out / name / "k09", [step])
            return got[0] if got else sys.exit(f"FAIL {step.name}: {wrong}")

        def walk(job):
            """Both steps of one slot from the same start entry, the second over what the first left in the others."""
            factor, room, seed = job
            stats, result, ring = parts.fresh(), {}, Step(60, factor).first_ring()
            for position in FULL:
                step = Step(position, factor).on(ring, room, seed)
                got = play("good", step)
                wrong = parts.judge(step, want[position, factor], got, stats)
                if wrong:
                    return f"FAIL {step.name}, room {room}: {wrong}"
                result[position] = step, got
                ring = got["rings"][0]
            return result, stats

        jobs = [(factor, *run) for run in RUNS for factor in (1, 0)]
        walks = list(pool.map(walk, jobs))
        for bad in walks:
            if isinstance(bad, str):
                sys.exit(bad)
        print(f"ok both steps, both slots, both launch routes: at most {max(s['off'] for _, s in walks):.1e} off the oracle; "
              f"{walks[0][1]['out']} outputs a slot, {walks[0][1]['ties']} near a BF16 tie", flush=True)

        # The consumer's own assertions, to the bit, on each route.
        for (_, room, _), (factored, _), (plain, _) in zip(jobs[::2], walks[::2], walks[1::2]):
            for position, full in FULL.items():
                (step, a), (_, b) = factored[position], plain[position]
                before, now, k = step.rings[0], a["rings"][0], b["rings"][0]
                need(a["out"] == b["out"] and a["records"] == b["records"], f"position {position}, room {room}: outputs and gated reads equal the full-state slot's")
                for r in range(ROWS):
                    at = share(r, 0)
                    need(now[at + STATE:at + OFFSET] == k[at + STATE:at + OFFSET] and (r not in full or now[at:at + STATE] == k[at:at + STATE]),
                         f"  row {r}: {'state and window' if r in full else 'window'} equal the full-state slot's")
                    if r not in full:
                        ends = [(share(r, hh), share(r, hh) + RECORD * 4, share(r, hh + 1)) for hh in range(HEADS)]
                        need(all(now[s:m] != before[s:m] and now[m:e] == before[m:e] for s, m, e in ends),
                             f"  row {r}: {HEADS} records written, and {HEAD - RECORD} floats after each untouched")
                need(now[BASE * STRIDE:(BASE + 1) * STRIDE] == before[BASE * STRIDE:(BASE + 1) * STRIDE], "  entry 1 only read")

        step, got = walks[0][0][60]
        said = subprocess.run([str(out / "trace/k09")], input=struct.pack("<I", 1) + step.encode(), capture_output=True, timeout=300)
        seen = [tuple(map(int, l.split()[1:])) for l in said.stderr.decode().splitlines()]
        need(said.returncode == 0 and seen == [step.layout()] and seen[0][:2] == (7, 0),
             f"three rows have room for everything at once: {seen[0][2] if seen else 0} bytes", f"{seen} {step.layout()}")

        shown = play("fault", step)
        need(shown["out"] == got["out"] and shown["records"] == got["records"], "the fault changes no output and no gated read")
        wrong = parts.judge(step, want[60, 1], shown, parts.fresh())
        need(wrong, f"found: a draft row that also stores its state ({wrong})")
        rest, off = bytearray(shown["rings"][0]), 0.0
        for (to, hh), S in want[60, 0][0]["S"].items():
            r = (to - BASE - 1) % RING
            if r in FULL[60]:
                continue
            s, e = share(r, hh) + RECORD * 4, share(r, hh + 1)
            off = max(off, max(abs(v - w) for v, w in zip(struct.unpack(f"<{HEAD - RECORD}f", rest[s:e]), S[RECORD:])) / max(map(abs, S)))
            rest[s:e] = got["rings"][0][s:e]
        need(off <= k09.BOUND and rest == got["rings"][0], f"it leaves the full states predicted for it past the records, at most {off:.1e} off, and nothing else")

        ring = got["rings"][0]
        for name, at in (("the start entry", BASE * STRIDE + OFFSET + 40), ("the last head's share just past row 1's record", share(1, HEADS - 1) + RECORD * 4),
                         ("the other mixer's half of an entry", 2 * STRIDE + 8)):
            touched = bytearray(ring)
            touched[at] ^= 1
            need(parts.judge(step, want[60, 1], {**got, "rings": [bytes(touched)]}, parts.fresh()), f"the comparison refuses one changed bit in {name}")
    print("K09 draft rows: one synthetic CPU case. No device parity and no production coverage.")


if __name__ == "__main__":
    main()
