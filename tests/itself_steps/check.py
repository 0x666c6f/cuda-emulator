"""Replay a GB10's FP32 functions where the answer for a small number first is not the number itself, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/itself_steps/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy in which each of these steps
comes one input early or one input late: the number itself is the answer for one input less or more. Each control has to be refused for exactly the inputs that it changes, as the table itself tells. PREFIX is the include directory of an
installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
CONTROLS = ("not itself from one input earlier on", "itself for one input more")
WAYS = dict.fromkeys(("sinf", "tanf", "asinf", "atanf", "sinhf", "tanhf", "log1pf"), 3)  # by so many names


def table():
    rows = [line.split() for line in (HERE / "points.txt").read_text().splitlines()]
    answers = {(name, int(x, 16)): int(word, 16) for name, x, word, _ in rows}
    return answers, [(name, int(x, 16)) for name, x, _, mark in rows if mark == "last"]


ANSWERS, STEPS = table()
TOTAL = sum(WAYS[name] for name, _ in ANSWERS)


DUE = sum(WAYS[name] for name, _ in STEPS)
assert all(ANSWERS[name, x] == x and ANSWERS[name, x + 1] != x + 1 for name, x in STEPS)  # so each control changes each step


def moved(text, control):
    """The header with each step at another place, or None where a function is not once in it."""
    early = control == CONTROLS[0]  # the last input gets the next one's distance to its answer, or the next one itself
    for function in WAYS:
        plain = function[:-1]
        head = f"  static float {plain}(float x) {{"
        if text.count(head) != 1: return None
        cases = "".join(f"    if (code(x) == 0x{x if early else x + 1:08X}u) return word(0x{ANSWERS[name, x + 1] - 1 if early else x + 1:08X}u);\n" for name, x in STEPS if name == function)
        text = text.replace(head, f"{head}\n{cases}    return right_{plain}(x);\n  }}\n{head.replace(plain + '(', 'right_' + plain + '(')}")
    return text


def replay(job):
    build, mode, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{CONTROLS.index(control) if control else 'header'}")
    out.mkdir()
    if control:
        text = moved((emu / "device_math.h").read_text(), control)
        if text is None: return [f"{control}: a function is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text)
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if control else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "points.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if control else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = total == TOTAL and refused == (total if wrong else DUE if control else 0)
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
