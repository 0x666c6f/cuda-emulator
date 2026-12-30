"""Replay a GB10's exp2f at whole numbers and beside them, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/exp2_integers/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy whose function is wrong in
one way. Each control has to be refused for exactly the inputs that it changes, as the table itself tells. PREFIX is the include directory of an installed package, in the place of this
tree's emu/."""
import os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
LINE = "static float exp2(float x) { return ex2(x); }"
START = "[[maybe_unused]] const float n = ::rintf(x), r = ex2(x); "
POWERS = [2.0 ** k for k in range(7)]  # the whole numbers that the regular test has, with either sign
# name: the function, and which answers it changes: the value of x, the whole number next to it, the right word, the mark
FAULTS = {"one place down at whole numbers other than powers of two": ("const int k = ::abs(int(x)); return x == n && (k & (k - 1)) ? word(code(r) - 1u) : r;", lambda x, n, right, mark: x == n and x and abs(x) not in POWERS),
          "one place down at negative whole numbers": ("return x == n && x < 0.0f ? word(code(r) - 1u) : r;", lambda x, n, right, mark: x == n and x < 0),
          "twice the answer just below a whole number": ("return x < n ? 2.0f * r : r;", lambda x, n, right, mark: x < n),
          "2^n beside n": ("return ex2(n);", lambda x, n, right, mark: right != struct.unpack("<I", struct.pack("<f", 2.0 ** n))[0]),
          "2^x rounded once": ("return float(::exp2(double(x)));", lambda x, n, right, mark: mark == "gb10")}


def value(w): return struct.unpack("<f", struct.pack("<I", w))[0]
def table(): return [(int(x, 16), int(right, 16), mark) for x, right, mark in map(str.split, (HERE / "numbers.txt").read_text().splitlines())]


def replay(job):
    build, mode, fault, emu, work, due, total = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text = (emu / "device_math.h").read_text()
        if text.count(LINE) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(LINE, LINE.replace("return ex2(x);", START + FAULTS[fault][0])))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "numbers.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, asked, _ = r.stdout.split()
        refused, asked = int(refused), int(asked)
        good = asked == total and refused == (asked if wrong else due[fault] if fault else 0)
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {asked} answers refused{'' if good else ', NOT as due'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    rows = table()
    due = {name: 3 * sum(bool(changes(value(x), round(value(x)), right, mark)) for x, right, mark in rows) for name, (_, changes) in FAULTS.items()}  # by three names
    assert all(due.values())
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work, due, 3 * len(rows)) for b in BUILDS for m in MODES for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
