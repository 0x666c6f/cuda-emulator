"""Replay a GB10's remquof at ties, each value of the quotient's low 3 bits, zeros and subnormals, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/remquo_edges/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that has one
fault. What CUDA specifies and what is the GPU's own are counted apart, and each control has to be refused in its own count alone. PREFIX is the include directory of an
installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
UP = "if (gt(d.twice, b) || (eq(d.twice, b) && (d.quotient & 1u))) {"
QUO = "*quo = d.rest != d.rest ? 0 : (code(x) ^ code(y)) >> 31 ? -last : last;"
REST = "return code(x) >> 31 && d.rest == d.rest ? neg(d.rest) : d.rest;"
FAR = "quotient <<= (left < 0x1FFFFFFu ? left : 0x1FFFFFFu) >> 23;"
LOW = "const int last = int(d.quotient & 7u);"
SPECIFIED = {"quotient cut, not rounded": (UP, "if (false) {"),
             "ties up": (UP, "if (ge(d.twice, b)) {"),
             "ties down": (UP, "if (gt(d.twice, b)) {"),
             "no sign for a rest of 0": (REST, REST.replace("d.rest == d.rest", "d.rest != 0.0f")),
             "quo without the 1 of rounding up": ("      ++d.quotient;\n", ""),
             "quo with the sign of x": (QUO, QUO.replace("(code(x) ^ code(y))", "code(x)")),
             "quo with 2 bits": (LOW, LOW.replace("7u", "3u")),
             "far quo without its last places": (FAR, "")}
OWN = {"quo of 1 beside a NaN": (QUO, QUO.replace("? 0 :", "? 1 :")), "quo with 6 bits": (LOW, LOW.replace("7u", "63u"))}
FAULTS = SPECIFIED | OWN
PAIRS = 2074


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
        numbers, nans, specified, own = map(int, r.stdout.split())
        good = specified == numbers + nans and not own if wrong else (0 < specified < numbers) == (fault in SPECIFIED) and (own > 0) == (fault in OWN) and (specified > 0) == (fault in SPECIFIED)
        lines.append(f"{build} {mode}, {fault or ('rests made wrong' if wrong else 'the header')}: refused {specified} specified, {own} of the GPU's own, of {numbers} answers with a number and {nans} with NaN"
                     f"{'' if good else ', NOT as due'}")
        bad += not good or numbers + nans != 3 * PAIRS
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
