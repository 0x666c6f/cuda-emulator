"""Replay a GB10's exp2f where its results are subnormal or 0, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/exp2_edges/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that rounds or flushes in
another way. The controls have to be refused, and those whose answers the table itself tells for exactly the inputs that they change. PREFIX is the include directory of an installed
package, in the place of this tree's emu/."""
import os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
LINE = "static float exp2(float x) { return ex2(x); }"
ROOT = "const float half = unit_ex2(x * 0.5f); const double places = double(half) * half * 0x1p149; const bool low = !FTZ && x < -126.0f; "
LEAST = 0x00800000
low = lambda w: 0 < w < LEAST
# name: the function, and which answers it changes: the value of x, the word with subnormals kept, the right word in this mode; None where the table does not tell
FAULTS = {"the least number for 2^-150": ("return x == -150.0f ? 0x1p-149f : ex2(x);", lambda x, kept, right: x == -150),
          "0 for each x below -149": ("return x < -149.0f ? 0.0f : ex2(x);", lambda x, kept, right: x < -149 and right != 0),
          "subnormal results as 0": ("const float r = ex2(x); return r < 0x1p-126f ? 0.0f : r;", lambda x, kept, right: low(right)),
          "2^-126 as 0": ("return x == -126.0f ? 0.0f : ex2(x);", lambda x, kept, right: x == -126),
          "subnormal results with -ftz=true too": ("return x < -126.0f ? Operations<false>::ex2(x) : ex2(x);", lambda x, kept, right: kept != right),
          "ties up": (ROOT + "return low ? float(::floor(places + 0.5) * 0x1p-149) : ex2(x);", None),
          "results cut": (ROOT + "return low ? float(::floor(places) * 0x1p-149) : ex2(x);", None),
          "scaled by 2^24 in the place of a square": ("return !FTZ && x < -126.0f ? unit_ex2(x + 24.0f) * 0x1p-24f : ex2(x);", None)}


def value(w): return struct.unpack("<f", struct.pack("<I", w))[0]
def table(): return [[int(v, 16) for v in line.split()[:3]] for line in (HERE / "numbers.txt").read_text().splitlines()]


def replay(job):
    build, mode, fault, emu, work, due, total = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text = (emu / "device_math.h").read_text()
        if text.count(LINE) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(LINE, LINE.replace("return ex2(x);", FAULTS[fault][0])))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], *(["-Wno-unused-variable", "-Wno-unused-but-set-variable"] if fault else []),
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "numbers.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, asked, _ = r.stdout.split()
        refused, asked = int(refused), int(asked)
        want = due.get((fault, mode))
        good = refused == asked if wrong else (refused == want if want is not None else 0 < refused < asked) if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {asked} answers refused{'' if good else ', NOT as due'}")
        bad += not good or asked != total
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    rows = table()
    due = {(name, m): 3 * sum(bool(changes(value(x), kept, (kept, ftz)[m == "ftz"])) for x, kept, ftz in rows) for name, (_, changes) in FAULTS.items() if changes for m in MODES}  # by three names
    # With -ftz=true there is nothing to round, and some controls change nothing in one mode
    runs = [(b, m, fault) for b in BUILDS for m in MODES for fault in (None, *FAULTS) if fault is None or due.get((fault, m), m == "keep")]
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(*run, emu, work, due, 3 * len(rows)) for run in runs]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
