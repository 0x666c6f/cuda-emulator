"""Replay a GB10's fmaxf and fminf for zeros, neighbors, subnormal numbers, infinities and NaNs, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/fmax_edges/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that
selects wrongly. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
MAX = "return a != a ? result(b) : b != b || a > b || (a == b && !(code(a) >> 31)) ? a : b;"
MIN = "return a != a ? result(b) : b != b || a < b || (a == b && code(a) >> 31) ? a : b;"
FLUSH = "static float max(float a, float b) { a = in(a), b = in(b);"
FAULTS = {"fmaxf selects the other number": (MAX, MAX.replace("b != b || a > b || (a == b && !(code(a) >> 31)) ? a : b", "b != b ? a : a > b || (a == b && !(code(a) >> 31)) ? b : a")),
          "fminf selects the other number": (MIN, MIN.replace("b != b || a < b || (a == b && code(a) >> 31) ? a : b", "b != b ? a : a < b || (a == b && code(a) >> 31) ? b : a")),
          "fmaxf gives y for two zeros": (MAX, MAX.replace(" || (a == b && !(code(a) >> 31))", "")),
          "fminf gives y for two zeros": (MIN, MIN.replace(" || (a == b && code(a) >> 31)", "")),
          "a > b ? a : b, which loses x beside a NaN": (MAX, "return a > b ? a : b;"),
          "a signaling NaN gives a NaN, as in C": (MAX, "if ((a != a && !(code(a) & 0x00400000u)) || (b != b && !(code(b) & 0x00400000u))) return word(0x7FFFFFFFu); " + MAX),
          "two NaNs give y": (MAX, MAX.replace("result(b)", "b")),
          "subnormal numbers as in the other mode": (FLUSH, FLUSH.replace("a = in(a), b = in(b);", "a = Operations<!FTZ>::in(a), b = Operations<!FTZ>::in(b);"))}
SELECTS = list(FAULTS)[:2]  # each has to be refused for exactly the pairs of two unlike numbers
PAIRS = 1740


def unlike(mode):
    """The answers that a wrong selection changes: three for each pair whose larger number is not its smaller one."""
    rows = [line.split() for line in (HERE / "pairs.txt").read_text().splitlines()]
    at = 2 + (mode == "ftz")
    return 3 * sum(r[at] != r[at + 2] for r in rows)


def replay(job):
    build, mode, fault, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text, (old, new) = (emu / "device_math.h").read_text(), FAULTS[fault]
        if text.count(old) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}",
                    HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "pairs.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = refused == total if wrong else refused == unlike(mode) if fault in SELECTS else 0 < refused < total if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != 6 * PAIRS
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work) for b in BUILDS for m in MODES for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
