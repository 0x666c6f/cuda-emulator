# SPDX-License-Identifier: Apache-2.0
"""Sparkplug's K09 over a batch of slots: one launch leaves what one launch a slot leaves, and both what the equations say.

    python3 tests/k09_batch/check.py SPARKPLUG_GIT_REPOSITORY
    python3 tests/k09_batch/check.py --expected      the inputs and the oracle alone: no kernel is built

Exit 0: every comparison and every fault is as predicted. Exit 1: anything else. See README.md."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
K09 = HERE.parent / "k09_gdp"
sys.path.insert(0, str(K09))  # its oracle.py
spec = importlib.util.spec_from_file_location("k09_gdp", K09 / "check.py")
k09 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k09)
need = k09.need

# Slots, rows a slot, ring entries: the shapes of the consumer's test, in its order and that of expected.cpp.
SHAPES = [(2, 3, 4), (3, 2, 4), (5, 3, 4), (8, 1, 4), (8, 3, 4), (9, 2, 4), (16, 2, 4),
          (4, 3, 9), (3, 4, 9), (4, 5, 9), (3, 6, 9), (2, 7, 9), (3, 8, 9)]
CASES = range(2 * len(SHAPES))  # each on full states, then under factor commit
FROZEN = {"inputs": "f9bd06eb008479fda9369484f2ae0ebe3c430a993f8a0c5ef49e534d403242c0",
          "answers": "be8f729fb2220bb3ca2b7d6aad4c0977b5f5d370335d63b8bd23cfe5fcf3b0d3"}
BOUND = 2e-6  # expected.cpp's too
UP, DOWN, MIXED = "ascending", "descending", "seeded:7"
# One edit each, and the wrong answers of expected.cpp it has to give, by the order of the blocks.
FAULTS = {
    "control": ("row_at(p.ctl, p.ctl_stride, blockIdx.y)", "row_at(p.ctl, p.ctl_stride, 0u)", {UP: "control"}),
    "u_rows": ("p.u_stride = (uint64_t)p.rows * p.width * 2u;", "p.u_stride = (uint64_t)p.width * 2u;", {UP: "u_rows"}),
    "out_rows": ("p.out_stride = (uint64_t)p.rows * p.od * 2u;", "p.out_stride = (uint64_t)p.od * 2u;", {UP: "out_up", DOWN: "out_down"}),
    "grid": (" && ((position - chain) & 63u) != 0u", "", {UP: "grid"}),
}


def predicted(answer):
    """The cases in which a wrong answer is not the right one: found by reasoning, and held against the oracle."""
    if answer == "control":
        return set(CASES)
    if answer == "grid":  # slot 6 of a ring of 4 starts at position 64, and slot 1 of a ring of 9 replays back to it
        return {c for c in CASES if c % 2 and (SHAPES[c // 2][0] > 6 or SHAPES[c // 2][2] == 9)}
    return {c for c in CASES if SHAPES[c // 2][1] > 1}


def output(*command):
    done = subprocess.run(["nice", "-n", "15", *map(str, command)], capture_output=True, timeout=120)
    if done.returncode or done.stderr:
        sys.exit(f"FAIL {command}: exit {done.returncode} {done.stderr.decode(errors='replace')[:300]}")
    return done.stdout


def launch(program, given, left, order):
    with open(given, "rb") as source, open(left, "wb") as to:
        done = subprocess.run(["nice", "-n", "15", str(program)], stdin=source, stdout=to, stderr=subprocess.PIPE, timeout=300,
                              env={**os.environ, "SPARKPLUG_EMU_BLOCK_ORDER": order})
    if done.returncode or done.stderr:
        sys.exit(f"FAIL {program} {given.name} {order}: exit {done.returncode} {done.stderr.decode(errors='replace')[:300]}")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with tempfile.TemporaryDirectory(prefix="k09-batch-") as temp, ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        out = Path(temp)
        expected = out / "expected"
        subprocess.run(["g++", "-std=c++17", "-O2", "-ffp-contract=off", HERE / "expected.cpp", "-o", expected], check=True, timeout=120)

        def prepare(case):
            files = [out / f"{case}-{kind}" for kind in ("batch", "alone")]
            apart = {name: (float(far), int(n)) for name, far, n in map(str.split, output(expected, "write", case, *files).decode().splitlines())}
            return apart, b"".join(f.read_bytes() for f in files), output(expected, "answers", case)

        digests = {"inputs": hashlib.sha256(), "answers": hashlib.sha256()}
        apart = []
        for differ, inputs, answers in pool.map(prepare, CASES):
            apart.append(differ)
            digests["inputs"].update(hashlib.sha256(inputs).digest())
            digests["answers"].update(hashlib.sha256(answers).digest())
        for name, digest in digests.items():
            same = digest.hexdigest() == FROZEN[name]
            need(same or name == "answers", f"{name} {digest.hexdigest()}" + (" as frozen" if same else ": not the frozen ones. "
                 "Another C library may round exp or log1p differently"))
        for answer in apart[0]:
            far = {c: apart[c][answer] for c in CASES}
            need({c for c in CASES if far[c] != (0, 0)} == predicted(answer) and all(far[c][1] > 100 for c in predicted(answer)),
                 f"the oracle: {answer} is another answer in {len(predicted(answer))} of {len(CASES)} cases")
        if sys.argv[1] == "--expected":
            return

        crates = {name: out / name / "crates/sparkplug-cuda" for name in ("good", *FAULTS)}
        k09.materialize(sys.argv[1], crates["good"])
        for name, (old, new, _) in FAULTS.items():
            for pin in k09.PINS:
                (crates[name] / pin).parent.mkdir(parents=True, exist_ok=True)
                (crates[name] / pin).write_bytes((crates["good"] / pin).read_bytes())
            text = (crates[name] / k09.K).read_text()
            need(text.count(old) == 1, f"one place for the fault {name}")
            (crates[name] / k09.K).write_text(text.replace(old, new))
        core = [k09.ROOT / "emu/api.cpp", k09.ROOT / "emu/cuda_emu.cpp", k09.ADAPTER / "runtime.cpp"]
        programs = {name: out / name / "k09" for name in crates}
        for name, built in zip(programs, pool.map(lambda n: k09.compile_in(crates[n], K09 / "launch.cpp", programs[n], core), programs)):
            need(built.returncode == 0, f"builds: {name}", built.stderr)

        def run(job):
            """One case with one program: per order of the batch's blocks, whether the slots alone leave the same outputs, reads
            and rings, and what the oracle finds against each answer: (farthest number, outputs, windows, slots) off."""
            name, case = job
            alone = out / f"{name}-{case}-alone"
            launch(programs[name], out / f"{case}-alone", alone, UP)
            found = {}
            for order in (UP, DOWN, MIXED) if name == "good" else FAULTS[name][2]:
                batch = out / f"{name}-{case}-batch"
                launch(programs[name], out / f"{case}-batch", batch, order)
                same, *lines = map(str.split, output(expected, "judge", case, batch, alone).decode().splitlines())
                batch.unlink()
                found[order] = {(kind, answer): (float(far), *map(int, rest)) for kind, answer, far, *rest in lines}
                found[order]["same"] = tuple(v == "1" for v in same[1:])
            alone.unlink()
            return found

        jobs = [(name, case) for name in programs for case in reversed(CASES)]
        runs = dict(zip(jobs, pool.map(run, jobs)))
        meets = lambda figures: figures[0] <= BOUND and not any(figures[1:])

        for order in (UP, DOWN, MIXED):
            need(all(all(runs["good", c][order]["same"]) for c in CASES),
                 f"K09, blocks {order}: in all {len(CASES)} cases one launch leaves the outputs, reads and rings of one a slot, to the bit")
        for kind in ("batch", "alone"):
            figures = [runs["good", c][UP][kind, "right"] for c in CASES]
            need(all(map(meets, figures)), f"K09, {kind}: at most {max(f[0] for f in figures):.1e} off the oracle, every output one of its "
                 "roundings, every conv window its own, no other byte changed", figures)

        for name, (_, _, answers) in FAULTS.items():
            for order, answer in answers.items():
                hit, seen = predicted(answer), {c: runs[name, c][order] for c in CASES}
                need({c for c in CASES if not meets(seen[c]["batch", "right"])} == hit and all(meets(seen[c]["batch", answer]) for c in CASES),
                     f"{name}, blocks {order}: the batch gives the wrong answer predicted, in the {len(hit)} cases predicted")
                if name == "grid":
                    need(all(all(seen[c]["same"]) and meets(seen[c]["alone", answer]) for c in CASES),
                         f"{name}: the slots alone are wrong alike, to the bit. Only the oracle finds it")
                else:
                    need({c for c in CASES if not all(seen[c]["same"])} == hit and all(meets(seen[c]["alone", "right"]) for c in CASES),
                         f"{name}: the slots alone are right, so the comparison with them finds the same cases")
        need(all(runs["out_rows", c][order]["same"][1:] == (True, True) for c in CASES for order in (UP, DOWN)),
             "out_rows: reads and rings stay the same to the bit")
    print("K09 over batches, synthetic, on the CPU. No device parity and no production coverage.")


if __name__ == "__main__":
    main()
