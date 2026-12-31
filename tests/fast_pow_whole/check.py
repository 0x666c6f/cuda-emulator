"""Replay a GB10's __powf of whole numbers, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/fast_pow_whole/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy in which whole numbers have more
accurate answers than the GPU's. Each control has to be refused for exactly the pairs that it changes, as the table itself tells. PREFIX is the include directory of an installed package, in
the place of this tree's emu/."""
import fractions, os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
ROUNDED, SQUARES = "the exact value rounded once", "x * x for y = 2, for the whole x that the regular test has not"
CONTROLS = (ROUNDED, SQUARES)
TESTED = (1, 2, 3, 4, 10)  # by tests/fast_math, with each other and their negatives
ANSWERS = {(int(x), int(y)): int(word, 16) for x, y, word in map(str.split, (HERE / "points.txt").read_text().splitlines())}


def exact(x, y):
    """x^y rounded once, for whole numbers and a normal answer."""
    v, power = fractions.Fraction(x) ** y, 0
    while v >= 2: v, power = v / 2, power + 1
    while v < 1: v, power = v * 2, power - 1
    return (power + 126 << 23) + round(v * (1 << 23))  # half goes to even


def due(control): return sum(exact(x, y) != answer for (x, y), answer in ANSWERS.items() if control == ROUNDED or (y == 2 and x not in TESTED))


def moved(text, control):
    """The header with other answers for whole numbers, or None where the function is not once in it."""
    head = "CUDA_EMU_FAST(float, __powf, (float x, float y), "
    if text.count(head) != 1: return None
    whole = "x >= 1.0f && x <= 20.0f && x == ::rint(double(x))"
    if control == ROUNDED: new = f"if ({whole} && ::fabs(double(y)) <= 10.0 && y == ::rint(double(y))) return float(::pow(double(x), double(y))); "
    else: new = f"if ({whole} && y == 2.0f{''.join(f' && x != {n}.0f' for n in TESTED)}) return x * x; "
    return text.replace(head, head + new)


def replay(job):
    build, mode, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{CONTROLS.index(control) if control else 'header'}")
    out.mkdir()
    if control:
        text = moved((emu / "fast_math.h").read_text(), control)
        if text is None: return [f"{control}: the function is not once in the header, so the control has to be written anew"], 1
        (out / "fast_math.h").write_text("#include <cmath>\n" + text)
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if control else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "points.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if control else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = total == len(ANSWERS) and refused == (total if wrong else due(control) if control else 0)
        lines.append(f"{build} {mode}, {control or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    assert len(ANSWERS) == 420 and all(map(due, CONTROLS))
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, control, emu, work) for b in BUILDS for m in MODES for control in (None, *CONTROLS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
