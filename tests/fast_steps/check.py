"""Replay a GB10's fast FP32 functions where they overflow, underflow or first are not 0, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/fast_steps/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy in which each of these steps
comes one input early or one input late. Each control has to be refused for exactly the inputs that it changes, as the table itself tells. PREFIX is the include directory of an
installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
CONTROLS = {"each step one input early": (0, 1), "each step one input late": (1, 0)}  # the input behind the last one before the step or not, and the one whose answer it gets
WAYS = {"__expf": 1, "__exp10f": 1, "__sinf": 2, "__tanf": 1}  # __sinf also by __sincosf


def table():
    rows = [line.split() for line in (HERE / "points.txt").read_text().splitlines()]
    answers = {(name, int(x, 16)): {"keep": int(keep, 16), "ftz": int(ftz, 16)} for name, x, keep, ftz, _ in rows}
    return answers, [(name, int(x, 16)) for name, x, _, _, mark in rows if mark == "last"]


ANSWERS, STEPS = table()
TOTAL = sum(WAYS[name] for name, _ in ANSWERS)


def due(mode): return sum(WAYS[name] for name, x in STEPS if ANSWERS[name, x][mode] != ANSWERS[name, x + 1][mode])


def moved(text, control):
    """The header with each step at another place, or None where a function is not once in it."""
    at, like = CONTROLS[control]
    for function in WAYS:
        head = f"CUDA_EMU_FAST(float, {function}, (float x), "
        if text.count(head) != 1: return None
        text = text.replace(head, head + "".join(f"if (w(x) == 0x{x + at:08X}u) return {function}(f(0x{x + like:08X}u)); " for name, x in STEPS if name == function))
    return text


def replay(job):
    build, mode, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(CONTROLS).index(control) if control else 'header'}")
    out.mkdir()
    if control:
        text = moved((emu / "fast_math.h").read_text(), control)
        if text is None: return [f"{control}: a function is not once in the header, so the control has to be written anew"], 1
        (out / "fast_math.h").write_text(text)
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if control else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "points.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if control else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = total == TOTAL and refused == (total if wrong else due(mode) if control else 0)
        lines.append(f"{build} {mode}, {control or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, control, emu, work) for b in BUILDS for m in MODES for control in (None, *CONTROLS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
