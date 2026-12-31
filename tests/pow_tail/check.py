"""Replay a GB10's powf where its answers become 0, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/pow_tail/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that gives 0 too early.
The controls have to be refused for exactly the pairs that they change, as the table itself tells. PREFIX is the include directory of an installed package, in the place of this
tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
CUT = "gt(abs(n), 152.0f)"  # n is y * log2(|x|), rounded
# name: the text in the place of CUT, and which pairs it changes: the size of the right answer in this mode, and the mark
FAULTS = {"0 from 2^-150 on": ("ge(abs(n), 150.0f)", lambda size, mark: size and mark == "last"),
          "0 from 2^-149.999 on": ("ge(abs(n), 149.999f)", lambda size, mark: size == 1),
          "0 from 2^-125.999 on": ("ge(abs(n), 125.999f)", lambda size, mark: size)}


def table(): return [line.split() for line in (HERE / "pairs.txt").read_text().splitlines()]


def replay(job):
    build, mode, fault, emu, work, due, total = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text = (emu / "device_math.h").read_text()
        if text.count(CUT) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(CUT, FAULTS[fault][0]))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}",
                    HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "pairs.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, asked, _ = r.stdout.split()
        refused, asked = int(refused), int(asked)
        good = refused == (asked if wrong else due[fault, mode] if fault else 0)
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {asked} answers refused{'' if good else ', NOT as due'}")
        bad += not good or asked != total
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    rows = table()
    due = {(name, mode): 3 * sum(bool(changes(int(row[2 + (mode == "ftz")], 16) & 0x7FFFFFFF, row[4])) for row in rows) for name, (_, changes) in FAULTS.items() for mode in MODES}  # by three names
    runs = [(b, m, fault) for b in BUILDS for m in MODES for fault in (None, *FAULTS) if fault is None or due[fault, m]]  # with -ftz=true the answer is 0 from 2^-126 on
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(*run, emu, work, due, 3 * len(rows)) for run in runs]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
