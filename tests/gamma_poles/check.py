"""Replay a GB10's tgammaf and lgammaf at negative whole numbers and beside them, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/gamma_poles/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that has a wrong answer at the poles. Each control has
to be refused for exactly the answers that it changes, as the table itself tells. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
ROWS = [line.split() for line in (HERE / "points.txt").read_text().splitlines()]
POLES = [int(r[0], 16) for r in ROWS if r[5] == "pole"]
WHOLE = "lt(x, 0.0f) && eq(x, whole(x))"
# name: the function, a line at its beginning, and the poles whose answer changes
CONTROLS = {"tgammaf without poles, the answer of the next number": ("tgamma", f"if ({WHOLE} && gt(x, -8388608.0f)) return tgamma(word(code(x) + 1u));", [x for x in POLES if x < 0xCB000000]),
            "tgammaf 0 from -42 on, where the numbers beside are 0": ("tgamma", f"if ({WHOLE} && le(x, -42.0f)) return 0.0f;", [x for x in POLES if x >= 0xC2280000]),
            "tgammaf infinite at the poles": ("tgamma", f"if ({WHOLE}) return kInf;", POLES),
            "lgammaf without poles, the answer of the next number": ("lgamma", f"if ({WHOLE} && gt(x, -8388608.0f)) return lgamma(word(code(x) + 1u));", [x for x in POLES if x < 0xCB000000]),
            "lgammaf NaN at the poles": ("lgamma", f"if ({WHOLE}) return word(0x7FFFFFFFu);", POLES)}


def replay(job):
    build, mode, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(CONTROLS).index(control) if control else 'header'}")
    out.mkdir()
    due = 0
    if control:
        text, (name, new, poles) = (emu / "device_math.h").read_text(), CONTROLS[control]
        line = f"  static float {name}(float x) {{\n"
        if text.count(line) != 1: return [f"{control}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(line, f"{line}    {new}\n"))
        due = 3 * len(poles)
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if control else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "points.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if control else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = total == 6 * len(ROWS) and refused == (total if wrong else due)
        lines.append(f"{build} {mode}, {control or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else f', NOT as due ({due})'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    assert len(ROWS) == 150 and len(POLES) == 52
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, control, emu, work) for b in BUILDS for m in MODES for control in (None, *CONTROLS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
