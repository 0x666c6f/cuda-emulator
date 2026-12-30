"""Replay a GB10's logbf for zeros, subnormal numbers, powers of two and their neighbors, infinities and NaNs, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/logb_edges/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that
gives a wrong exponent. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
NORMAL = "from_int((w >> 23) - 127u);"
LOW = "return eq(x, 0.0f) ? -kInf : from_int(uint32_t(-118) - clz(w));"
END = "return w >= 0x7F800000u ? mul(x, x) : " + NORMAL
EDGE = "if (w < 0x00800000u) " + LOW
FAULTS = {"an exponent one too large": (EDGE + "\n    " + END, EDGE.replace("-118", "-117") + "\n    " + END.replace("127u", "126u")),
          "a subnormal exponent one too large": (LOW, LOW.replace("-118", "-117")),
          "-127 for each subnormal number": (LOW, LOW.replace("from_int(uint32_t(-118) - clz(w))", "-127.0f")),
          "2^-126 as subnormal": (EDGE, EDGE.replace("w < 0x00800000u", "w <= 0x00800000u").replace("clz(w)", "clz(w) - uint32_t(w == 0x00800000u)")),
          "infinity for 0": (LOW, LOW.replace("-kInf", "kInf")),
          "-infinity for itself": (END, END.replace("mul(x, x)", "add(x, x)")),
          "exponent 128 for infinity and NaN": (END, "return " + NORMAL),
          "a NaN for x < 0, as logf": (EDGE, "if (lt(x, 0.0f)) return word(0x7FFFFFFFu);\n    " + EDGE)}
NO_EFFECT = ("ftz", "a subnormal exponent one too large"), ("ftz", "-127 for each subnormal number")  # they are 0 there
NUMBERS = 1672


def numbers(mode):
    """The answers that have an exponent: three for each input that is a number and, once flushed, not 0."""
    rows = [line.split() for line in (HERE / "numbers.txt").read_text().splitlines()]
    return 3 * sum(int(r[1 + (mode == "ftz")], 16) & 0x7FFFFFFF < 0x7F800000 for r in rows)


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
        r = subprocess.run([out / "check", HERE / "numbers.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = refused == total if wrong else refused == numbers(mode) if fault == "an exponent one too large" else 0 < refused < total if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != 3 * NUMBERS
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work) for b in BUILDS for m in MODES for fault in (None, *FAULTS) if (m, fault) not in NO_EFFECT]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
