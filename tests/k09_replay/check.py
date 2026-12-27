# SPDX-License-Identifier: Apache-2.0
"""K09 under factor commit in the ring of four entries: the first 57 steps of the consumer test's own random walk, with one
and two records replayed, and once a chain that has to stop at a state stored in full.

    python3 tests/k09_replay/check.py SPARKPLUG_GIT_REPOSITORY
    python3 tests/k09_replay/check.py --expected      the oracle's answer alone: nothing is built or launched

Exit 0: every step is as the oracle said beforehand, and the three faults do what was predicted for them.
Exit 1: anything else. See README.md."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import importlib.util
import math
from operator import sub
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS / "k09_gdp"))
import check as k09  # tests/k09_gdp: the pins, the build, launch.cpp and its format
import oracle
import parts  # the published layout rule and the trace
from check import need

# tests/k09_window has the consumer file's weights, inputs, start state and slot. Only the ring is another one here.
spec = importlib.util.spec_from_file_location("k09_window", TESTS / "k09_window/check.py")
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
w.RING = RING = 4
HEADS, DK, DV, NH, D, CH, HEAD, RECORD, STATE = w.HEADS, w.DK, w.DV, w.NH, w.D, w.CH, w.HEAD, w.RECORD, w.STATE
OFFSET, STRIDE, RECH, VOFF = w.OFFSET, w.STRIDE, w.RECH, ((NH + 4) & ~3) + NH * DK
BOUND = 2e-6             # of the oracle, relative to the largest value of a head's state, record or read
# A gated read may be off by this much of its size on top. Two errors reach a read, and both grow where its terms cancel: what the
# state is off already, and the FP32 rounding of query, sum and gate. Set after steps 0 to 13 had run, where one read was 4.9e-6
# off, and not changed since: steps 14 on are its test. It is no proven worst case. See README.md.
ROUNDING = 2.0**-24
RUNS = [(0, 1), (2, 2)]  # spk_launch and spk_launch_alone, with a scheduler seed each
COUNT, SEEN, CUT = 57, 14, 3  # steps, those that ran before the allowance was set, and the one whose chain ends at the grid
NEW = 56                 # the first step with two rows on two records
LOOSE = 36               # the step with the read whose terms cancel most
FULL = 58                # states that factor commit stores in full
# Of steps 0 to 13 before the first launch of all; of the rest and of every read's limit before the first launch of step 14.
FROZEN = ("d88a961a2593e15caeaa353667f4dcb465d5de1347662cd6b0e4c53605b853f9",
          "02fa97b666c0a6fa7e41ab768710cfe24be4125b9be30b26d10e787c504b1e39")
GRID = " && ((position - chain) & 63u) != 0u"
FAULT = (GRID, "")       # a chain goes on past a state that was stored in full
# Two faults in the gated read alone. No state or record changes.
GATE = ("uu[r * urow + hch + arow]", "uu[hch + arow]")  # every row takes the gate of row 0
SHIFT = 2.0**-17         # 7.6e-6: every read is larger by this
SMALL = ("= __fmul_rn(o, siluf(", "= (1.0f + 0x1p-17f) * __fmul_rn(o, siluf(")


def walk():
    """decodes_what_k09_does_on_full_states(4, ..) of gdp_factor.rs, with its generator: per step its rows, the row that
    commits, position, ring_base, the row that committed before, and the records to replay."""
    mask, state = 2**64 - 1, 7 ^ 0x5EED5EED5EED5EED

    def draw(n):
        nonlocal state
        state = state + 0x9E3779B97F4A7C15 & mask
        z = (state ^ state >> 30) * 0xBF58476D1CE4E5B9 & mask
        z = (z ^ z >> 27) * 0x94D049BB133111EB & mask
        return (z ^ z >> 31) % n
    position, base, last, steps = w.START, 1, 0, []
    for _ in range(COUNT):
        rows = 1 + draw(RING - 1)
        chain = next((t for t in range(last) if (position - t) % 64 == 0), last)
        commit = draw(rows)
        steps.append((rows, commit, position, base, last, chain))
        position, base, last = position + 1 + commit, (base + 1 + commit) % RING, commit
    return steps


STEPS = walk()


def split(flat, n):
    return [list(flat[i:i + n]) for i in range(0, len(flat), n)]


def follow(hh):
    """The oracle: head hh through all steps in FP64. It keeps the state after every row of the step before, and knows no ring
    and no replay. Per step and row: outputs (nearest, lowest, highest), gated read, state, record, windows.
    Beside it: what the step at the grid gives if it goes back one row too far, what step NEW gives if every row takes the gate of
    row 0, and how much leaving the records out changes."""
    given, (S0, window0) = w.weights(), w.start()
    k0, v0 = HEADS * DK, HEADS * DK * (1 + NH)
    places = [("q", hh * DK, DK)] + [(("k", j), k0 + (hh * NH + j) * DK, DK) for j in range(NH)] \
        + [(("v", j), v0 + (hh * NH + j) * DV, DV) for j in range(NH)]
    conv = {name: split(w.numbers(given["conv"][at * 4:(at + n) * 4]), 4) for name, at, n in places}
    each = lambda table, letter: [table[letter, j] for j in range(NH)]
    line = lambda i: w.numbers(given["decay_beta"][i * D:(i + 1) * D])
    decay, betas, params = line(hh), [line(HEADS + hh * NH + j) for j in range(NH)], w.numbers(given["decay_params"])
    o_norm = w.numbers(given["o_norm"][hh * DV:(hh + 1) * DV])

    def rows_from(S, window, u, x, rows, gate_of=lambda r: r):
        S, window, result = [r[:] for r in S], {name: [t[:] for t in taps] for name, taps in window.items()}, []
        for r in range(rows):
            now = u[r * w.WIDTH:(r + 1) * w.WIDTH]
            new = {name: w.numbers(now[at:at + n]) for name, at, n in places}
            gate = w.numbers(u[gate_of(r) * w.WIDTH + CH + hh * DV:][:DV])
            _, y, (e, updates) = oracle.head(
                oracle.Double, S, window, new["q"], each(new, "k"), each(new, "v"), gate, conv["q"],
                each(conv, "k"), each(conv, "v"), w.numbers(x[r * D:(r + 1) * D]), decay, betas, params[hh], params[HEADS + hh],
                o_norm, 0.0)
            # The query is no longer than 1/sqrt(dk): no sum of |state * query| is larger than this, after the gate.
            size = max(math.hypot(*row) * abs(oracle.Double.mul(g, oracle.Double.sigmoid(g))) for row, g in zip(S, gate)) / math.sqrt(DK)
            rn = 1 / math.sqrt(math.fsum(t * t for t in y) / DV + 1e-5)
            out = [t * rn * o for t, o in zip(y, o_norm)]
            off = BOUND * max(map(abs, out))
            out = [w.numbers([oracle.bf16_bits(v, 0.0) for v in (t, t - off, t + off)]) for t in out]
            result.append(dict(out=out, read=y, spare=ROUNDING * size, S=[s[:] for s in S], record=(e, updates),
                               window={name: [t[:] for t in taps] for name, taps in window.items()}))
        return result

    before = [dict(S=split(S0[hh * HEAD:(hh + 1) * HEAD], DK),
                   window={name: split(w.numbers(window0[at * 3:(at + n) * 3]), 3) for name, at, n in places})]
    result, shifted, gated, matter = [], None, None, {}
    for number, (rows, commit, _, _, last, chain) in enumerate(STEPS):
        u, x = w.inputs(number, rows)
        start = before[last]
        after = rows_from(start["S"], start["window"], u, x, rows)
        if chain:
            y = rows_from(before[last - chain]["S"], start["window"], u, x, 1)[0]["read"]
            matter[number] = max(map(abs, map(sub, y, after[0]["read"]))) / max(map(abs, after[0]["read"]))
        if number == CUT:
            # One row further back, whose state is in full too; the next entry's state is taken for a record.
            S, flat = [r[:] for r in before[last - chain - 1]["S"]], sum(before[last - chain]["S"], [])
            oracle.apply(oracle.Double, S, flat[RECORD - 1],
                         list(zip(split(flat[:NH * DK], DK), split(flat[NH * DK:RECORD - 1], DV))))
            oracle.apply(oracle.Double, S, *before[last]["record"])
            shifted = rows_from(S, start["window"], u, x, rows)
        if number == NEW:
            gated = rows_from(start["S"], start["window"], u, x, rows, lambda r: 0)
        result.append(after)
        before = after

    def packed(rows):
        return [dict(out=r["out"], read=r["read"], spare=r["spare"], S=k09.f32s(sum(r["S"], [])),
                     record=k09.f32s(sum((k for k, _ in r["record"][1]), []) + sum((v for _, v in r["record"][1]), []) + [r["record"][0]]),
                     window=[(at, k09.bf16s(sum(r["window"][name], []))) for name, at, _ in places]) for r in rows]
    return [packed(rows) for rows in result], packed(shifted), packed(gated), matter


class Slot(w.Slot):
    """One copy of the slot. k09_window's holds its ring and control block, and writes them out for launch.cpp."""

    def launch(self, number, program=None):
        self.rows, self.now = STEPS[number][0], w.inputs(number, STEPS[number][0])
        got, wrong = k09.play(program or self.program, [self])
        return got[0] if got else sys.exit(f"FAIL step {number}: {wrong}")

    def advance(self, number, got):
        _, commit, position, base, last, _ = STEPS[number]
        assert (self.position, self.base, self.commit) == (position, base, last)
        self.ring, self.commit = got["rings"][0], commit
        self.base, self.position = (base + 1 + commit) % RING, position + 1 + commit

    def judge(self, number, want, got, stats):
        """What is wrong with a step, over the ring it ran on. Every byte of the ring and of the records buffer is accounted for."""
        if (got["status"], got["said"], got["room"], got["kept"], got["flags"]) != (0, "", 0, 1, [0]):
            return f"status {got['status']} {got['said']!r}, flags {got['flags']}, kept {got['kept']}"
        rows, ring, rest = STEPS[number][0], got["rings"][0], bytearray(got["rings"][0])
        reads, found = bytearray(got["records"]), []

        def near(what, seen, values, spare=None):
            """Against FP32 bytes or FP64 values: relative to the largest. A read has a limit of its own."""
            seen = struct.unpack(f"<{len(seen) // 4}f", seen)
            values = struct.unpack(f"<{len(values) // 4}f", values) if isinstance(values, bytes) else values
            finite = all(map(math.isfinite, seen))
            largest = max(map(abs, values))
            off = max(map(abs, map(sub, seen, values))) / largest if finite else math.inf
            limit = BOUND + (spare or 0.0) / largest
            if spare is None:
                stats["off"] = max(stats["off"], off)
            else:
                stats["reads"].append((off, limit, f"step {number}, row {r}, head {hh}"))
            if off > limit:
                found.append(f"{what}, {off:.2e} off, limit {limit:.2e}")

        outs, o_norm = w.numbers(struct.unpack(f"<{rows * HEADS * DV}H", got["out"])), w.numbers(self.given["o_norm"])
        d2 = w2 = 0.0
        for r in range(rows):
            at = (self.base + 1 + r) % RING * STRIDE + OFFSET
            rest[at + STATE:at + STATE + CH * 6] = self.ring[at + STATE:at + STATE + CH * 6]
            for hh, head in enumerate(want):
                row, here = head[r], at + hh * HEAD * 4
                name, n = ("S", HEAD * 4) if self.full(r) else ("record", RECORD * 4)
                near(f"the {'state' if n > RECORD * 4 else 'record'} of row {r}, head {hh}", ring[here:here + n], row[name])
                rest[here:here + n] = self.ring[here:here + n]
                for c, taps in row["window"]:
                    if ring[at + STATE + c * 6:at + STATE + c * 6 + len(taps)] != taps:
                        found.append(f"the window of row {r}, channel {c}")
                here = ((hh * rows + r) * RECH + VOFF) * 4
                y = struct.unpack_from(f"<{DV}f", reads, here)
                near(f"the gated read of row {r}, head {hh}", reads[here:here + DV * 4], row["read"], row["spare"])
                reads[here:here + DV * 4] = k09.FILL32 * DV
                seen = outs[(r * HEADS + hh) * DV:(r * HEADS + hh + 1) * DV]
                # What the kernel's own read gives, as in k09_gdp/parts.py. The read is held to the oracle above.
                rn = 1 / math.sqrt(math.fsum(t * t for t in y) / DV + 1e-5) if all(map(math.isfinite, y)) else math.nan
                may = [[t * rn * o * (1 + part) for part in (-parts.ROUND, parts.ROUND)] for t, o in zip(y, o_norm[hh * DV:])]
                may = [sorted(w.numbers([oracle.bf16_bits(v, 0.0) for v in pair])) for pair in may] if rn == rn else []
                if not may or not all(low <= v <= high for v, (low, high) in zip(seen, may)):
                    found.append(f"an output of row {r}, head {hh}")
                stats["outputs"] += DV
                stats["ties"] += sum(low != high for low, high in may)
                stats["apart"] += sum(not low <= v <= high for v, (_, low, high) in zip(seen, row["out"]))
                d2 += math.fsum((v - o[0]) ** 2 for v, o in zip(seen, row["out"]))
                w2 += math.fsum(o[0] ** 2 for o in row["out"])
        stats["rel"] = max(stats["rel"], math.sqrt(d2 / w2) if d2 == d2 else math.inf)
        if rest != self.ring:
            found.append("a write to the ring outside what the rows own")
        if reads != k09.FILL32 * (len(reads) // 4):
            found.append("a write to the records buffer outside the gated reads")
        return f"{len(found)} places, first {found[0]}" if found else None


def fresh():
    return dict(off=0.0, reads=[], outputs=0, ties=0, apart=0, rel=0.0)


def limit_of(row):
    return BOUND + row["spare"] / max(map(abs, row["read"]))


def freeze(heads):
    """The digests, and what has to hold of the script and the answers before anything is compared with them."""
    def digest(steps, parts):
        h = hashlib.sha256(repr(steps).encode())
        for rows in parts:
            for row in rows:
                h.update(row["S"] + row["record"] + k09.f32s(row["read"]) + b"".join(taps for _, taps in row["window"]))
        return h
    first = digest(STEPS[:SEEN], [rows for steps, shifted, _, _ in heads for rows in [*steps[:SEEN], shifted]])
    rest = digest(STEPS[SEEN:], [rows for steps, _, gated, _ in heads for rows in [*steps[SEEN:], gated]])
    limits = [limit_of(row) for steps, _, _, _ in heads for rows in steps for row in rows]
    rest.update(struct.pack(f"<{len(limits)}d", *limits))
    chains = [s[5] for s in STEPS]
    pairs = {(r, c) for r in (1, 2, 3) for c in (0, 1, 2)}
    need({s[0::5] for s in STEPS} == pairs and [s[0::5] for s in STEPS].index((2, 2)) == NEW
         and [n for n, s in enumerate(STEPS) if s[5] < s[4]] == [CUT],
         f"the consumer's script: {COUNT} steps, {', '.join(f'{chains.count(c)} with {c}' for c in range(3))} records to replay; "
         f"step {CUT} alone replays fewer than the draft rows before it, step {NEW} is the first with two rows on two records")
    seen = [sum(matter[number] > 10 * BOUND for _, _, _, matter in heads) for number in heads[0][3]]
    need(min(seen), f"without its records row 0 of a step reads something else in {min(seen)} to {max(seen)} of {HEADS} heads")
    for name, number, row, wrong in (("a state taken for a record", CUT, 0, 1), ("the gate of row 0", NEW, 1, 2)):
        both = [(head[wrong][row]["read"], head[0][number][row]["read"]) for head in heads]
        seen = sum(max(map(abs, map(sub, a, b))) > 10 * BOUND * max(map(abs, b)) for a, b in both)
        need(seen, f"predicted for {name}: row {row} of step {number} reads something else in {seen} of {HEADS} heads")
    limits.sort()
    print(f"   limits of the {len(limits)} gated reads: median {limits[len(limits) // 2]:.1e}, nine in ten at most "
          f"{limits[len(limits) * 9 // 10]:.1e}, {sum(v > 1e-5 for v in limits)} over 1e-5, largest {limits[-1]:.1e}", flush=True)
    for name, now, then in zip((f"steps 0 to {SEEN - 1}", f"steps {SEEN} to {COUNT - 1} and all limits"), (first, rest), FROZEN):
        now = now.hexdigest()
        print("ok" if now == then else "note", f"expected before any launch, {name}:", now,
              "as frozen" if now == then else f"and not {then}: another C library may round its curves differently", flush=True)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with ProcessPoolExecutor(4) as pool:
        heads = list(pool.map(follow, range(HEADS)))
    freeze(heads)
    if sys.argv[1] == "--expected":
        return
    want = [[head[0][n] for head in heads] for n in range(COUNT)]
    shifted, gated = [head[1] for head in heads], [head[2] for head in heads]
    with tempfile.TemporaryDirectory(prefix="k09-replay-") as temp, ThreadPoolExecutor(4) as pool:
        out = Path(temp)
        crates = {name: out / name / "crates/sparkplug-cuda" for name in ("good", "trace", "fault", "gate", "small")}
        k09.materialize(sys.argv[1], crates["good"])
        for name, edits in (("trace", parts.TRACE), ("fault", [FAULT]), ("gate", [GATE]), ("small", [SMALL])):
            for path in k09.PINS:
                (crates[name] / path).parent.mkdir(parents=True, exist_ok=True)
                (crates[name] / path).write_bytes((crates["good"] / path).read_bytes())
            text = (crates[name] / k09.K).read_text()
            for old, new in edits:
                need(text.count(old) == 1, f"one place to edit for the {name} build", old)
                text = text.replace(old, new)
            (crates[name] / k09.K).write_text(text)
        core = [k09.ROOT / "emu/api.cpp", k09.ROOT / "emu/cuda_emu.cpp", k09.ADAPTER / "runtime.cpp"]
        for name, built in zip(crates, pool.map(lambda n: k09.compile_in(crates[n], k09.HERE / "launch.cpp", out / n / "k09", core), crates)):
            need(built.returncode == 0, f"the {name} build", built.stderr)
        good, given = out / "good/k09", w.weights()

        def run(job):
            """All steps of one slot, each on the ring that the one before left. It goes on after a wrong one: all are to be seen."""
            factor, room, seed = job
            slot, stats, left, wrong = Slot(good, factor, room, seed, given), [], [], []
            for number in range(COUNT):
                got = slot.launch(number)
                stats.append(fresh())
                said = slot.judge(number, want[number], got, stats[-1])
                if said:
                    wrong.append(f"FAIL step {number}, factor {factor}, room {room}: {said}")
                left.append((slot.ring, got))
                slot.advance(number, got)
            return left, stats, wrong

        jobs = [(factor, *how) for how in RUNS for factor in (1, 0)]
        runs = list(pool.map(run, jobs))
        for name, part in ((f"steps 0 to {SEEN - 1}, which ran before the reads' limit was set", slice(SEEN)),
                           (f"steps {SEEN} to {COUNT - 1}, which had not", slice(SEEN, COUNT))):
            stats, one = [s for _, all_steps, _ in runs for s in all_steps[part]], runs[0][1][part]
            reads, single = [read for s in stats for read in s["reads"]], [read for s in one for read in s["reads"]]
            off, limit, where = max(reads)
            print(f"   {name}: states and records at most {max(s['off'] for s in stats):.1e} off the oracle", flush=True)
            print(f"      {sum(s['outputs'] for s in one)} outputs a slot, {sum(s['ties'] for s in one)} near a BF16 tie, "
                  f"{sum(s['apart'] for s in one)} not a rounding of anything within {BOUND} of the oracle's", flush=True)
            print(f"      {len(single)} gated reads a slot, {sum(r[0] > BOUND for r in single)} more than {BOUND} off; "
                  f"the furthest {off:.2e} of {limit:.2e} allowed ({where})", flush=True)
            off, limit, where = max(reads, key=lambda r: r[0] / r[1])
            print(f"      the nearest to its limit {off:.2e} of {limit:.2e}, {off / limit:.0%} ({where})", flush=True)
            print(f"      outputs against the rounded oracle: relative distance of a step at most {max(s['rel'] for s in stats):.1e}; "
                  "the consumer allows 1e-4 against its own reference", flush=True)
        wrong = [line for _, _, lines in runs for line in lines]
        need(not wrong, f"{COUNT} steps, both slots, both launch routes: all as the oracle said", "\n".join(wrong))

        # The consumer's assertions between its two slots, on each route.
        for (_, room, _), (factored, _), (plain, _) in zip(jobs[::2], [r[:2] for r in runs[::2]], [r[:2] for r in runs[1::2]]):
            full = 0
            for number, ((_, a), (_, b)) in enumerate(zip(factored, plain)):
                rows, _, position, base, _, _ = STEPS[number]
                if a["out"] != b["out"] or a["records"] != b["records"]:
                    sys.exit(f"FAIL step {number}, room {room}: the two slots' outputs or gated reads differ")
                for r in range(rows):
                    at = (base + 1 + r) % RING * STRIDE + OFFSET
                    whole = r == 0 or (position + r + 1) % 64 == 0
                    full += whole
                    own = slice(at + (0 if whole else STATE), at + OFFSET)
                    if a["rings"][0][own] != b["rings"][0][own]:
                        sys.exit(f"FAIL step {number}, row {r}, room {room}: the two slots' states or windows differ")
            need(full == FULL, f"room {room}: outputs, gated reads, windows and the {full} states that factor commit stores "
                 "in full are the full-state slot's to the bit")
        need(runs[0][0] == runs[2][0] and runs[1][0] == runs[3][0], "both launch routes leave the same bytes")

        def at_step(number):
            """The slot under factor commit as it was before a step."""
            slot = Slot(good, 1, 0, 1, given)
            _, _, slot.position, slot.base, slot.commit, _ = STEPS[number]
            slot.ring = runs[0][0][number][0]
            return slot

        for number in (13, 8, 12):  # one, two and three rows
            slot = at_step(number)
            slot.rows, slot.now = STEPS[number][0], w.inputs(number, STEPS[number][0])
            said = subprocess.run([str(out / "trace/k09")], input=struct.pack("<I", 1) + slot.encode(), capture_output=True, timeout=300)
            seen, rule = said.stderr.decode().split(), parts.layout(slot.rows, DK, DV, NH, D, 1)
            need(said.returncode == 0 and seen == ["L", *map(str, rule)] and rule[:2] == (7, 0),
                 f"{slot.rows} rows: room for 7 records and nothing shares it, {rule[2]} bytes", f"{seen} {rule}")

        def changed(job):
            """Whether a fault changes any byte of a step, on the same ring bytes."""
            name, number = job
            shown, right = at_step(number).launch(number, out / name / "k09"), runs[0][0][number][1]
            return any(shown[key] != right[key] for key in ("out", "records", "rings", "flags"))

        shows = [n for n, seen in enumerate(pool.map(changed, [("fault", n) for n in range(COUNT)])) if seen]
        need(shows == [CUT], f"on the same ring bytes the fault at the grid changes nothing in the other {COUNT - 1} steps", str(shows))
        slot, right = at_step(CUT), runs[0][0][CUT][1]
        shown = slot.launch(CUT, out / "fault/k09")
        wrong, stats = slot.judge(CUT, want[CUT], shown, fresh()), fresh()
        need(wrong and shown["out"] != runs[1][0][CUT][1]["out"],
             f"found at step {CUT}, by the oracle and by the consumer's comparison: a state taken for a record ({wrong})")
        wrong = slot.judge(CUT, shifted, shown, stats)
        need(not wrong, f"it gives the wrong answer predicted for it, at most {max(stats['off'], max(stats['reads'])[0]):.1e} off", wrong)

        slot, right, stats = at_step(NEW), runs[0][0][NEW][1], fresh()
        shown = slot.launch(NEW, out / "gate/k09")
        wrong = slot.judge(NEW, want[NEW], shown, stats)
        refused = [where for off, limit, where in stats["reads"] if off > limit]
        need(wrong and shown["rings"] == right["rings"] and all("row 1" in where for where in refused),
             f"found at step {NEW}, with the ring as it should be: row 1 takes the gate of row 0; {len(refused)} of its {HEADS} reads refused",
             wrong)
        stats = fresh()
        wrong = slot.judge(NEW, gated, shown, stats)
        need(not wrong, f"it gives the wrong answer predicted for it, reads at most {max(stats['reads'])[0]:.1e} off", wrong)

        # Reads 7.6e-6 too large. A read that keeps its limit without the fault breaks it with the fault if the limit is below half.
        for number in (CUT, NEW):
            slot, right, stats = at_step(number), runs[0][0][number][1], fresh()
            shown = slot.launch(number, out / "small/k09")
            slot.judge(number, want[number], shown, stats)
            refused = {where for off, limit, where in stats["reads"] if off > limit}
            certain = {where for _, limit, where in stats["reads"] if limit < 0.49 * SHIFT}
            differ = sum(shown["out"][i:i + 2] != right["out"][i:i + 2] for i in range(0, len(right["out"]), 2))
            need(certain and certain <= refused and shown["rings"] == right["rings"],
                 f"step {number}, reads {SHIFT:.1e} too large, the ring as it should be: {len(refused)} of {len(stats['reads'])} refused, "
                 f"among them the {len(certain)} predicted; {differ} of {len(right['out']) // 2} outputs change",
                 str(sorted(certain - refused)))

        # One value of one read, just inside and just outside the limit: where the terms cancel most in the step, and least.
        for number in (CUT, LOOSE, NEW):
            slot, right = at_step(number), runs[0][0][number][1]
            slot.rows = STEPS[number][0]
            table = sorted((limit_of(want[number][hh][r]), r, hh) for r in range(slot.rows) for hh in range(HEADS))
            for limit, r, hh in (table[-1], table[0]):
                read = want[number][hh][r]["read"]
                a = min(range(DV), key=lambda i: abs(read[i]))  # the smallest: FP32 is finest there
                for part in (0.98, 1.02):
                    touched, value = bytearray(right["records"]), read[a] + part * limit * max(map(abs, read))
                    struct.pack_into("<f", touched, ((hh * slot.rows + r) * RECH + VOFF + a) * 4, value)
                    stats = fresh()  # of the reads alone: the changed one no longer fits its output
                    slot.judge(number, want[number], {**right, "records": bytes(touched)}, stats)
                    refused = [where for off, most, where in stats["reads"] if off > most]
                    need(refused == [f"step {number}, row {r}, head {hh}"] * (part > 1),
                         f"the comparison {'refuses' if part > 1 else 'accepts'} a read {part * limit:.2e} off where {limit:.2e} is allowed "
                         f"(step {number}, row {r}, head {hh})", str(refused))

        number = 12  # writes entries 1 to 3: over the state it starts from and one of the two records it replays
        slot, right = at_step(number), runs[0][0][number][1]
        ring, share = right["rings"][0], lambda entry, hh: entry * STRIDE + OFFSET + hh * HEAD * 4
        for name, at in (("the record in entry 0, which the step only reads", share(0, 5) + 40),
                         ("the last head's share just past row 1's record", share(2, HEADS - 1) + RECORD * 4),
                         ("the other mixer's half of an entry", 3 * STRIDE + 8), ("a conv window", 2 * STRIDE + OFFSET + STATE + 20)):
            touched = bytearray(ring)
            touched[at] ^= 1
            need(slot.judge(number, want[number], {**right, "rings": [bytes(touched)]}, fresh()),
                 f"the comparison refuses one changed bit in {name}")
        plain = next(i for i, (_, low, high) in enumerate(want[number][0][0]["out"]) if low == high)
        for name, raw in (("an output one BF16 step off", None), ("a NaN for an output", b"\xc0\x7f")):
            touched = bytearray(right["out"])
            raw = raw or struct.pack("<H", struct.unpack_from("<H", touched, plain * 2)[0] + 1)
            touched[plain * 2:plain * 2 + 2] = raw
            need(slot.judge(number, want[number], {**right, "out": bytes(touched)}, fresh()),
                 f"the comparison refuses {name}")
    print("K09 replay in the ring of four: one synthetic CPU case. No device parity and no production coverage.")


if __name__ == "__main__":
    main()
