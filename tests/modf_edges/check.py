"""Replay a GB10's modff for zeros, subnormal numbers, whole numbers and their neighbors, infinities and NaNs, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/modf_edges/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that
gives a wrong fraction or whole number. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
WHOLE = "*n = whole(x);"
FRACTION = "return eq(x, *n) ? word(code(x) & 0x80000000u) : sub(x, *n);"
FAULTS = {"the two outputs swapped": (FRACTION, "const float f = eq(x, *n) ? word(code(x) & 0x80000000u) : sub(x, *n), t = *n; *n = f; return t;"),
          "rounded down": (WHOLE, "*n = down(x);"),
          "rounded to the nearest": (WHOLE, "*n = nearest(x);"),
          "a whole number through an int": (WHOLE, "*n = abs(x) < kInf ? signed_as(x, float(int32_t(to_int(x)))) : x;"),
          "a whole number without the sign of -0": (WHOLE, "*n = add(whole(x), 0.0f);"),
          "x - whole for whole numbers too": (FRACTION, "return sub(x, *n);"),
          "a fraction of 0 for a NaN": (FRACTION, FRACTION.replace("eq(x, *n)", "!(lt(x, *n) || gt(x, *n))")),
          "subnormal numbers as in the other mode": (FRACTION, "return abs(x) == kInf || code(x) == code(*n) ? word(code(x) & 0x80000000u) : Operations<!FTZ>::in(Operations<!FTZ>::sub(x, *n));")}
NUMBERS = 490


def unlike(mode):
    """The answers that swapped outputs change: three for each input whose two words are not the same."""
    rows = [line.split() for line in (HERE / "numbers.txt").read_text().splitlines()]
    at = 1 + 2 * (mode == "ftz")
    return 3 * sum(r[at] != r[at + 1] for r in rows)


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
    for wrong in ([],) if fault else ([], ["fraction"], ["whole"]):
        r = subprocess.run([out / "check", HERE / "numbers.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = refused == total if wrong else refused == unlike(mode) if fault == "the two outputs swapped" else 0 < refused < total if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or (f'each {wrong[0]} made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != 3 * NUMBERS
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
