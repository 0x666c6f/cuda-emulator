"""Replay a GB10's lgammaf where it goes through 0 between its poles, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/lgamma_zeros/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy in which the sign changes one input early or late, or
the sign is lost. Each control has to be refused for exactly the answers that it changes, as the table itself tells. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
ROWS = [(int(x, 16), int(y, 16), mark) for x, y, mark in map(str.split, (HERE / "points.txt").read_text().splitlines())]
LAST = [x for x, _, mark in ROWS if mark == "last"]  # the last input before each change of the sign
LINE = "  static float lgamma(float x) {\n"


def moved(inputs, by): return LINE + f"    if ({' || '.join(f'code(x) == 0x{x:08X}u' for x in inputs)}) x = word(code(x) {by} 1u);\n"


# name: what stands in the place of LINE, and the number of inputs whose answer changes
CONTROLS = {"each change one input early": (moved(LAST, "+"), len(LAST)), "each change one input late": (moved([x + 1 for x in LAST], "-"), len(LAST)),
            "no sign": (f"  static float lgamma(float x) {{ return abs(with_sign(x)); }}\n{LINE.replace('lgamma', 'with_sign')}", sum(y >> 31 for _, y, _ in ROWS))}


def replay(job):
    build, mode, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(CONTROLS).index(control) if control else 'header'}")
    out.mkdir()
    due = 0
    if control:
        text, (new, inputs) = (emu / "device_math.h").read_text(), CONTROLS[control]
        if text.count(LINE) != 1: return [f"{control}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(LINE, new))
        due = 3 * inputs
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if control else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "points.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if control else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = total == 3 * len(ROWS) and refused == (total if wrong else due)
        lines.append(f"{build} {mode}, {control or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else f', NOT as due ({due})'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    assert len(ROWS) == 117 and len(LAST) == 15
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, control, emu, work) for b in BUILDS for m in MODES for control in (None, *CONTROLS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
