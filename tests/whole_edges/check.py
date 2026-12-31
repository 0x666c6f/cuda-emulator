"""Replay a GB10's truncf, floorf, ceilf, rintf, nearbyintf and roundf for zeros, subnormal numbers, whole numbers, halves and their neighbors, infinities and NaNs, on the CPU and by
itself: it needs g++ and the headers alone.

    python3 -IB tests/whole_edges/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that
rounds wrongly. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
NAMES = ["trunc", "floor", "ceil", "rint", "round"]  # the columns of numbers.txt, for each mode
BODY = {"trunc": "whole(x)", "floor": "down(x)", "ceil": "up(x)", "rint": "nearest(x)", "round": "whole(add_rz(x, signed_as(x, 0.5f)))"}


def body(name, other): return tuple(f"static float {name}(float x) {{ return {b}; }}" for b in (BODY[name], other))


# One function in the place of another: refused for exactly the inputs where the two differ
SWAPS = {f"{a}f as {b}f": (a, b) for a, b in (("trunc", "floor"), ("trunc", "ceil"), ("trunc", "round"), ("floor", "trunc"), ("ceil", "trunc"), ("rint", "round"), ("round", "rint"))}
ALL = "return result(float(round(double(in(v)))));"
FAULTS = {name: body(a, BODY[b]) for name, (a, b) in SWAPS.items()} | {
    "roundf with a sum rounded to nearest": body("round", "whole(add(x, signed_as(x, 0.5f)))"),
    "0 without its sign": (ALL, ALL.replace("in(v))))", "in(v)))) + 0.0f")),
    "through an int": (ALL, "const float r = float(round(double(in(v)))); return result(::fabsf(r) < 0x1p31f || ::fabsf(r) == kInf || r != r ? r : signed_as(r, 0x1p31f));"),
    "subnormal numbers as in the other mode": (ALL, ALL.replace("in(v)", "Operations<!FTZ>::in(v)")),
    "a NaN as it is": (ALL, "return v != v ? v : float(round(double(in(v))));")}
NUMBERS = 500


def unlike(mode):
    """The answers that each swap changes: three for each input where the two functions differ."""
    rows = [line.split()[1 + 5 * (mode == "ftz"):] for line in (HERE / "numbers.txt").read_text().splitlines()]
    return {name: 3 * sum(r[NAMES.index(a)] != r[NAMES.index(b)] for r in rows) for name, (a, b) in SWAPS.items()}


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
    lines, bad, due = [], 0, unlike(mode)
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "numbers.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = refused == total if wrong else refused == due[fault] > 0 if fault in due else 0 < refused < total if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != 18 * NUMBERS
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
