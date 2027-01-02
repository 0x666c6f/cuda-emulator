"""Replay a GB10's __expf and __exp10f where the answer for a small number first is not 1, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/fast_one/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy in which these places are one
input earlier or later, or in which the exact value is rounded once. Each control has to be refused for exactly the inputs that it changes, as the table itself tells. PREFIX is the include
directory of an installed package, in the place of this tree's emu/."""
import decimal, os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
MOVES = {"each step one input early": (0, 1), "each step one input late": (1, 0)}  # the input behind the last one before the step or not, and the one whose answer it gets
ROUNDED = "the exact value rounded once"
CONTROLS = (*MOVES, ROUNDED)
EXACT = {"__expf": "::exp(double(x))", "__exp10f": "::pow(10.0, double(x))"}


def table():
    rows = [line.split() for line in (HERE / "points.txt").read_text().splitlines()]
    return {(name, int(x, 16)): int(word, 16) for name, x, word, _ in rows}, [(name, int(x, 16)) for name, x, _, mark in rows if mark == "last"]


ANSWERS, STEPS = table()


def exact(name, x):
    """e^x or 10^x rounded once, for an x near 0."""
    with decimal.localcontext(decimal.Context(prec=60)):
        v = decimal.Decimal(struct.unpack("<f", struct.pack("<I", x))[0])
        v = v.exp() if name == "__expf" else (v * decimal.Decimal(10).ln()).exp()
        bits = 23 if v >= 1 else 24
        return (127 + 23 - bits << 23) + int((v * (1 << bits)).to_integral_value(decimal.ROUND_HALF_EVEN)) - (1 << 23)


def due(control):
    if control == ROUNDED: return sum(exact(*key) != answer for key, answer in ANSWERS.items())
    return sum(ANSWERS[name, x] != ANSWERS[name, x + 1] for name, x in STEPS)


def moved(text, control):
    """The header with each step at another place, or None where a function is not once in it."""
    for function, value in EXACT.items():
        head = f"CUDA_EMU_FAST(float, {function}, (float x), "
        if text.count(head) != 1: return None
        if control == ROUNDED: new = f"if (__builtin_fabsf(x) < 0x1p-20f) return float({value}); "
        else: new = "".join(f"if (w(x) == 0x{x + MOVES[control][0]:08X}u) return {function}(f(0x{x + MOVES[control][1]:08X}u)); " for name, x in STEPS if name == function)
        text = text.replace(head, head + new)
    return text


def replay(job):
    build, mode, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{CONTROLS.index(control) if control else 'header'}")
    out.mkdir()
    if control:
        text = moved((emu / "fast_math.h").read_text(), control)
        if text is None: return [f"{control}: a function is not once in the header, so the control has to be written anew"], 1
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
    assert len(ANSWERS) == 32 and len(STEPS) == 4 and all(map(due, CONTROLS))
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, control, emu, work) for b in BUILDS for m in MODES for control in (None, *CONTROLS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
