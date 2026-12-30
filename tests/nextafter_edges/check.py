"""Replay a GB10's nextafterf at zeros, at the limits of the subnormal and the finite numbers, and for infinities and NaNs, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/nextafter_edges/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that
steps wrongly. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
STEP = "return x == y ? x : O::in(word((x < y) == (x < 0.0f) ? code(x) - 1u : code(x) + 1u));"
ZEROS = "if (((code(x) | code(y)) & 0x7FFFFFFFu) == 0u) return y;"
FROM = "if (x == 0.0f) return signed_as(y, word(FTZ ? 0x00800000u : 1u));"
FAULTS = {"a step away from y": (STEP, STEP.replace("== (x < 0", "!= (x < 0")),
          "a step of two words": (STEP, STEP.replace("- 1u", "- 2u").replace("+ 1u", "+ 2u")),
          "no step": (STEP, "return x;"),
          "no step to infinity": (STEP, "const float r = x == y ? x : O::in(word((x < y) == (x < 0.0f) ? code(x) - 1u : code(x) + 1u)); return abs(r) == kInf ? x : r;"),
          "x for two zeros": (ZEROS, ZEROS.replace("return y", "return x")),
          "from 0 to the other mode's least number": (FROM, FROM.replace("0x00800000u : 1u", "1u : 0x00800000u"))}
PAIRS = 2304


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
        good = refused == total if wrong else 0 < refused < total if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != 3 * PAIRS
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
