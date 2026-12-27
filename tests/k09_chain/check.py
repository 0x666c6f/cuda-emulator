# SPDX-License-Identifier: Apache-2.0
"""K09 after a window that commits the row before its last: six factor records to replay, and a seventh to leave alone.

    python3 tests/k09_chain/check.py SPARKPLUG_GIT_REPOSITORY
    python3 tests/k09_chain/check.py --expected      the oracle's answer alone: nothing is built or launched

Exit 0: both steps are as the oracle said beforehand, and the fault gives the wrong answer predicted for it.
Exit 1: anything else. See README.md."""

from concurrent.futures import ThreadPoolExecutor
import copy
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

# Nano's mixer, a ring of nine, no position on the grid of 64. Step A leaves rows 0 to 7 in entries 2 to 8 and 0 and
# commits row 6, in entry 8. Step B starts from entry 2 and the records in 3 to 8, and writes entries 0 to 5.
SHAPE, RING = (24, 128, 64, 3, 3072), 9
A = dict(position=130, base=1, commit=0, ring=RING)
B = dict(position=137, base=8, commit=6, ring=RING)
ROWS_A, ROWS_B, CHAIN = 8, 6, 6
RUNS = [(0, 1), (2, 2)]  # spk_launch and spk_launch_alone, with a scheduler seed each
FROZEN = "d79928a3f39a57a52b91f68158ac3e908b9136ef6246dacefa4e56fd01ae5b9e"
# The records of rows 2 to 7 in place of 1 to 6: the last is the row that was not committed.
RECORD = "return g.entry(base + g.entries - chain + 1u + t) + hoff;"
FAULT = (RECORD, RECORD.replace("1u + t", "2u + t"))


class Step(parts.Case):
    """One step over given ring bytes, where there are any, and not over the oracle's numbers."""
    ring = None

    def encode(self):
        data = super().encode()
        if self.ring is None:
            return data
        self.rings = [self.ring]
        size = len(self.entries[0]["S"]) * self.stride
        return data[:-size - 4] + struct.pack("<I", len(self.ring)) + self.ring


def but(step, **changes):
    step = copy.copy(step)
    for name, value in changes.items():
        setattr(step, name, value)
    return step


def after(entry, want, to):
    """The ring entries once a step has stored what the oracle says, and the control block's fields `to`."""
    S, windows, size = [list(s) for s in entry["S"]], [list(w) for w in entry["window"]], SHAPE[1] * SHAPE[2]
    for (at, hh), values in [*want["S"].items(), *want["record"].items()]:
        S[at][hh * size:hh * size + len(values)] = values
    for (at, c), raw in want["window"].items():
        n = len(raw) // 2
        windows[at][c * 3:c * 3 + n] = struct.unpack(f"<{n}f", b"".join(b"\0\0" + raw[i:i + 2] for i in range(0, len(raw), 2)))
    return {**to, "S": S, "window": windows}


def prepare():
    """The two steps under factor commit and on full states, with the oracle's answers, and the answer predicted for the fault."""
    both = Step("both", oracle.Double, 1, *SHAPE, ROWS_A + ROWS_B, [tuple(A.values())], 1)
    # Decays further from zero: with k09_gdp's own gates some heads forget their state in one row, and any replay would do.
    both.gates = [[w / 32 for w in gate] for gate in both.gates]
    first = but(both, name="step A", rows=ROWS_A, u=[both.u[0][:ROWS_A]], x=[both.x[0][:ROWS_A]])
    plain = but(first, factor=0)
    want = {("A", 1): first.expected(), ("A", 0): plain.expected()}
    second = but(both, name="step B", rows=ROWS_B, u=[both.u[0][ROWS_A:]], x=[both.x[0][ROWS_A:]],
                 entries=[after(first.entries[0], want["A", 1][0], B)])
    forward = but(second, factor=0, entries=[after(plain.entries[0], want["A", 0][0], B)])
    entry = second.entries[0]
    shifted = [entry["S"][(at + 1) % RING] if 3 <= at <= 8 else entry["S"][at] for at in range(RING)]
    want["B", 1], want["B", 0] = second.expected(), forward.expected()
    want["B", "fault"] = but(second, entries=[{**entry, "S": shifted}]).expected()
    steps = {("A", 1): first, ("A", 0): plain, ("B", 1): second, ("B", 0): forward}
    return steps, want


def digest(want):
    """Of every expected state, record, window and gated read as FP32, the predicted wrong ones included."""
    h = hashlib.sha256()
    for key in sorted(want, key=str):
        for kind in ("S", "record", "reads"):
            for at, values in sorted(want[key][0][kind].items()):
                h.update(f"{key} {kind} {at}".encode() + k09.f32s(values))
        for at, raw in sorted(want[key][0]["window"].items()):
            h.update(f"{key} window {at}".encode() + raw)
    return h.hexdigest()


def freeze(want):
    """What has to hold of the oracle's answers themselves, before anything is compared with them."""
    replayed, forward, fault = (want["B", kind][0] for kind in (1, 0, "fault"))
    off = lambda a, b: max(max(abs(s - t) for s, t in zip(a[at], b[at])) / max(map(abs, b[at])) for at in b)
    need(sorted({at for at, _ in replayed["S"]}) == [0] and sorted({at for at, _ in replayed["record"]}) == [1, 2, 3, 4, 5],
         "step B stores one full state, in entry 0, and records in entries 1 to 5: over its own start state and three of its records")
    apart = off(replayed["reads"], forward["reads"])
    need(apart < 1e-12, f"the oracle reaches step B through six records and through full states alike ({apart:.1e} apart)")
    differ = {at: max(abs(s - t) for s, t in zip(fault["reads"][at], y)) / max(map(abs, y)) for at, y in replayed["reads"].items()}
    least, seen = min(d for (_, r), d in differ.items() if r == 0), sum(d > 10 * k09.BOUND for d in differ.values())
    need(least > 1e-3, f"the wrong answer predicted for the fault is another one in every head: {least:.1e} of the largest read or more "
                       f"in row 0, and more than ten times the bound in {seen} of {len(differ)} heads and rows")
    now = digest(want)
    print("ok" if now == FROZEN else "note", "expected before any launch:", now,
          "as frozen" if now == FROZEN else f"and not {FROZEN}: another C library may round its curves differently", flush=True)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    steps, want = prepare()
    freeze(want)
    if sys.argv[1] == "--expected":
        return
    with tempfile.TemporaryDirectory(prefix="k09-chain-") as temp, ThreadPoolExecutor(4) as pool:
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
        good, fault = out / "good/k09", out / "fault/k09"

        def play(program, step):
            got, wrong = k09.play(program, [step])
            return got[0] if got else sys.exit(f"FAIL {step.name}: {wrong}")

        def walk(job):
            """Steps A and B of one slot, each on what the one before left: the results, the steps and the farthest off."""
            factor, room, seed = job
            stats, ring, result = parts.fresh(), None, []
            for name in "AB":
                step = but(steps[name, factor], room=room, seed=seed, ring=ring)
                got = play(good, step)
                wrong = parts.judge(step, want[name, factor], got, stats)
                if wrong:
                    return f"FAIL {step.name}, factor {factor}, room {room}, seed {seed}: {wrong}"
                ring = got["rings"][0]
                result.append((step, got))
            return result, stats

        walks = list(pool.map(walk, [(factor, *run) for run in RUNS for factor in (1, 0)]))
        for bad in walks:
            if isinstance(bad, str):
                sys.exit(bad)
        (factored, stats), (full, _) = walks[:2]
        print(f"ok steps A and B, both slots, both launch routes: at most {max(s['off'] for _, s in walks):.1e} off the oracle; "
              f"{stats['out']} outputs a slot, {stats['ties']} near a BF16 tie", flush=True)
        for (result, _) in walks:
            for (step, got), (_, plain) in zip(result, full):
                need(got["out"] == plain["out"] and got["records"] == plain["records"],
                     f"{step.name}, factor {step.factor}, room {step.room}: outputs and gated reads equal the full-state slot's to the bit")

        (_, left), (step, got) = factored
        ring, stride = left["rings"][0], step.stride
        said = subprocess.run([str(out / "trace/k09")], input=struct.pack("<I", 1) + step.encode(), capture_output=True, timeout=300)
        seen = [tuple(map(int, l.split()[1:])) for l in said.stderr.decode().splitlines()]
        need(said.returncode == 0 and seen == [step.layout()] and seen[0][:2] == (7, 1),
             f"step B has room for 7 records, segments over x and {seen[0][2]} bytes", f"{seen} {step.layout()}")

        shown = play(fault, step)
        wrong = parts.judge(step, want["B", 1], shown, parts.fresh())
        need(wrong, f"found: the uncommitted row's record replayed and row 1's not ({wrong})")
        stats = parts.fresh()
        wrong = parts.judge(step, want["B", "fault"], shown, stats)
        need(not wrong, f"it gives the wrong answer predicted for it, at most {stats['off']:.1e} off", wrong)

        # Refusals: by the kernel, of a ring one entry too small, and by the comparison.
        piece = [ring[at * stride:(at + 1) * stride] for at in range(RING)]
        for size, holds in ((7, False), (8, True)):
            entry = {**step.entries[0], "base": 6, "ring": size}
            small = but(step, entries=[entry], ring=b"".join((piece[2:] + piece[:1])[:size]))
            now = play(good, small)
            if holds:
                need(now["flags"] == [0] and now["out"] == got["out"], "a ring of 8 is enough: the same outputs, no flag")
            else:
                wrong = parts.judge(small, [None], now, parts.fresh())
                need(not wrong and now["flags"] == [k09.NUMERIC_FAULT], "a ring of 7 is refused: NUMERIC_FAULT and no byte written", wrong)
        changes = parts.controls(step, want["B", 1], got)
        at = 7 * stride + step.offset + 40  # inside row 5's record, which step B replays and does not own
        touched = bytearray(got["rings"][0])
        touched[at] ^= 1
        changes["one bit of a record that B only reads"] = ({**got, "rings": [bytes(touched)]}, True)
        for name, (changed, refuse) in changes.items():
            wrong = parts.judge(step, want["B", 1], changed, parts.fresh())
            need(bool(wrong) == refuse, f"the comparison {'refuses' if refuse else 'allows'} {name}", wrong)
    print("K09 after a commit before the last row: one synthetic CPU case. No device parity and no production coverage.")


if __name__ == "__main__":
    main()
