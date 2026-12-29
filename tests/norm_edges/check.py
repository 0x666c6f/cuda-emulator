"""Replay a GB10's normf and rnormf where rnormf goes over to infinity, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/norm_edges/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true, and runs the replay and three controls in each.
PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
# The nearest vectors on both sides, with subnormals kept and with -ftz=true: they have to be in the file.
NEAREST = ("00200000 7F800000 00000000 7F800000 2 00200000 00000200", "00200000 7F7FFFFE 00000000 7F800000 2 00200000 00000201",
           "007FFFFF 7E800001 00000000 7F800000 1 007FFFFF", "00800000 7E800000 00800000 7E800000 1 00800000")


def replay(job):
    build, mode, emu, work = job
    program = pathlib.Path(work, f"{build}-{mode}")
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{emu}", f"-I{emu / 'include'}",
                    HERE / "check.cpp", "-o", program], check=True, timeout=120)
    lines, bad = [], 0
    for run in ("exact", "wrong", "early", "late"):
        r = subprocess.run([program, HERE / "vectors.txt", run], stdout=subprocess.PIPE, text=True, timeout=60)
        lines += [f"{build} {mode} {line}" for line in r.stdout.splitlines()]
        bad += r.returncode != 0 or f"{run}: 42 vectors" not in r.stdout
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    lost = [line for line in NEAREST if line not in (HERE / "vectors.txt").read_text().splitlines()]
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, emu, work) for b in BUILDS for m in MODES]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done) + len(lost)
    print(f"{len(done)} builds, 4 runs each, {bad} failed")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
