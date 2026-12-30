"""Replay a GB10's ilogbf on both sides of the subnormal boundary, at the other powers of two, for zeros, infinities and NaNs, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/ilogb_edges/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that gives a wrong
exponent. Each control has to be refused for exactly the inputs whose answer it changes by the bits. PREFIX is the include directory of an installed package, in the place of this
tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
LINE = "return a < 0x00800000u ? -118 - int(clz(a)) : int(a >> 23) - 127;"
ZERO = "if (a == 0u || a > 0x7F800000u) return -2147483647 - 1;"
LAST = "if (a == 0x7F800000u) return 2147483647;"
LEAST, MOST = -2**31, 2**31 - 1
low = lambda a: 0 < a < 0x00800000
number = lambda a: 0 < a < 0x7F800000
# name: old, new, and the answer that the new line gives for a number without its sign, a, whose right answer is r
FAULTS = {"an exponent one too large": (LINE, LINE.replace("return a", "return 1 + (a").replace("127;", "127);"), lambda a, r: r + number(a)),
          "a subnormal exponent one too large": (LINE, LINE.replace("-118", "-117"), lambda a, r: r + low(a)),
          "the exponent field alone": (LINE, "return int(a >> 23) - 127;", lambda a, r: -127 if low(a) else r),
          "-126 for each subnormal number": (LINE, "return a < 0x00800000u ? -126 : int(a >> 23) - 127;", lambda a, r: -126 if low(a) else r),
          "2^-126 as subnormal, one too small": (LINE, LINE.replace("a < 0x00800000u", "a <= 0x00800000u").replace("clz(a))", "clz(a)) - int(a == 0x00800000u)"), lambda a, r: r - (a == 0x00800000)),
          "the C library's 0 and NaN on ARM": (ZERO, "if (a == 0u) return -2147483647;\n    if (a > 0x7F800000u) return 2147483647;", lambda a, r: r if 0 < a <= 0x7F800000 else -MOST if a == 0 else MOST),
          "128 for infinity": (LAST, "", lambda a, r: 128 if a == 0x7F800000 else r)}


def rule(a):
    if a == 0 or a > 0x7F800000: return LEAST
    return MOST if a == 0x7F800000 else a.bit_length() - 150 if low(a) else (a >> 23) - 127


def flushed(w, mode): return 0 if mode == "ftz" and low(w & 0x7FFFFFFF) else w & 0x7FFFFFFF
def table(): return [(int(w, 16), {"keep": int(k), "ftz": int(f)}) for w, k, f in map(str.split, (HERE / "numbers.txt").read_text().splitlines())]


def replay(job):
    build, mode, fault, emu, work, due, total = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text, (old, new, _) = (emu / "device_math.h").read_text(), FAULTS[fault]
        if text.count(old) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}",
                    HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "numbers.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, asked, _ = r.stdout.split()
        refused, asked = int(refused), int(asked)
        good = refused == asked if wrong else refused == due[fault, mode] > 0 if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('numbers made wrong' if wrong else 'the header')}: {refused} of {asked} answers refused{'' if good else ', NOT as due'}")
        bad += not good or asked != total
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    rows = table()
    off = sum(rule(flushed(w, m)) != want[m] for w, want in rows for m in MODES)
    print(f"{off} of {2 * len(rows)} answers of the table are not as the bits have it")
    due = {(name, m): 3 * sum(wrong(flushed(w, m), want[m]) != want[m] for w, want in rows) for name, (_, _, wrong) in FAULTS.items() for m in MODES}  # by three names
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work, due, 3 * len(rows)) for b in BUILDS for m in MODES for fault in (None, *FAULTS) if fault is None or due[fault, m]]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done) + (off != 0)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
