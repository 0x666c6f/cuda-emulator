"""Replay a GB10's cbrtf at the cubes of whole numbers and beside them, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/cbrt_cubes/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that has another answer at the cubes, or no sign. Each
control has to be refused for exactly the answers that it changes, as the table itself tells. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
ROWS = [(int(x, 16), int(y, 16), mark) for x, y, mark in map(str.split, (HERE / "points.txt").read_text().splitlines())]
WANT = {x: y for x, y, _ in ROWS}
CUBES = [x for x, _, mark in ROWS if mark == "cube"]
LINE = "  static float cbrt(float x) {\n"
RIGHT = LINE.replace("cbrt", "right")
AT_CUBE = "const float n = nearest(right(x)); const bool cube = ge(abs(x), 1.0f) && le(abs(x), 0x1p24f) && n * n * n == x;"


def word(v): return struct.unpack("<I", struct.pack("<f", v))[0]


# name: the answer of cbrt, and the number of answers that change
CONTROLS = {"a cube one place too far from 0": ("cube ? word(code(right(x)) + 1u) : right(x)", 6 * len(CUBES)),
            "a cube with the answer of the number nearer to 0": ("right(cube ? word(code(x) - 1u) : x)", 6 * sum(WANT[x - 1] != WANT[x] for x in CUBES)),
            "a cube with the answer of the number farther from 0": ("right(cube ? word(code(x) + 1u) : x)", 6 * sum(WANT[x + 1] != WANT[x] for x in CUBES)),
            "no sign": ("abs(right(x))", 3 * len(ROWS))}


def replay(job):
    build, mode, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(CONTROLS).index(control) if control else 'header'}")
    out.mkdir()
    due = 0
    if control:
        text, (answer, due) = (emu / "device_math.h").read_text(), CONTROLS[control]
        if text.count(LINE) != 1: return [f"{control}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(LINE, f"{LINE}    {AT_CUBE if 'cube' in answer else ''}\n    return {answer};\n  }}\n{RIGHT}"))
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
    assert len(ROWS) == 768 and len(CUBES) == 256
    assert all(WANT[word(-float(n**3))] == word(-float(n)) for n in range(1, 257))  # each root is exact
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, control, emu, work) for b in BUILDS for m in MODES for control in (None, *CONTROLS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
