"""Replay a GB10's __tanf beside multiples of pi/2, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/tanf_half_pi/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that takes the sign of
the other side of pi/2 or loses it. The controls have to be refused, all but one for exactly the inputs that they change, as the table itself tells. PREFIX is the include directory
of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
LINE = "return mul<kFtz>(__sinf(x), f(emu::approx_unit::rcp(w(__cosf(x)))))"
MINUS, INF, LAST = 0x80000000, 0x7F800000, 0x3FC90FDB  # the last number of the first quarter, by the GPU's turns
size = lambda w: w & ~MINUS
# name: what the function gives, with r as the right answer, and what the answer y for x becomes; None where the table does not tell
FAULTS = {"the sign of the other side, beside pi/2 alone": ("(w(x) & 0x7FFFFFFFu) - 0x3FC90FDAu < 3u ? -r : r", lambda x, y: y ^ MINUS if LAST - 1 <= size(x) <= LAST + 1 else y),
          "the second quarter one number early": ("(w(x) & 0x7FFFFFFFu) == 0x3FC90FDBu ? -r : r", lambda x, y: y ^ MINUS if size(x) == LAST else y),
          "the sign of x": ("f((w(r) & 0x7FFFFFFFu) | (w(x) & 0x80000000u))", lambda x, y: size(y) | (x & MINUS)),
          "the largest number for infinity": ("(w(r) & 0x7FFFFFFFu) == 0x7F800000u ? f(w(r) - 1u) : r", lambda x, y: y - 1 if size(y) == INF else y),
          "a cosine of -0 taken for +0": ("w(__cosf(x)) == 0x80000000u ? -r : r", None)}


def table(): return [[int(v, 16) for v in line.split()] for line in (HERE / "numbers.txt").read_text().splitlines()]


def replay(job):
    build, mode, fault, emu, work, due, total = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text = (emu / "fast_math.h").read_text()
        if text.count(LINE) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "fast_math.h").write_text(text.replace(LINE, LINE.replace("return ", "const float r = ", 1) + f"; return {FAULTS[fault][0]}"))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}",
                    HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "numbers.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, asked, _ = r.stdout.split()
        refused, asked = int(refused), int(asked)
        want = asked if wrong else due[fault] if fault else 0
        good = refused == want if want is not None else 0 < refused < asked
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {asked} answers refused{'' if good else ', NOT as due'}")
        bad += not good or asked != total
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    rows = table()
    due = {name: changes and sum(changes(x, y) != y for x, y in rows) for name, (_, changes) in FAULTS.items()}
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work, due, len(rows)) for b in BUILDS for m in MODES for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
