"""Replay a GB10's hypotf where the smaller number first shows, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/hypot_steps/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy whose first step is elsewhere. Each control has to be
refused for exactly the answers that it changes, as the table itself tells. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
ROWS = [(int(h, 16), int(l, 16), int(r, 16), kind) for h, l, r, kind in map(str.split, (HERE / "points.txt").read_text().splitlines())]
WANT = {(h, l): r for h, l, r, _ in ROWS}
FIRST = {h: min(l for g, l, r, _ in ROWS if g == h and r != h) for h, *_ in ROWS}
LINE = "  static float hypot(float x, float y) {\n"
RIGHT = LINE.replace("hypot", "right")
SORTED = "const uint32_t a = code(abs(x)), b = code(abs(y)), high = a < b ? b : a, low = a < b ? a : b;"
# the exact length is above the middle between the larger number and the next one; each product and sum is exact as a double
ABOVE = "const double h = word(high), l = word(low), u = word(high + 1u) - h; const bool above = l * l > h * u + u * u / 4;"
EARLY = "(high & 0x7FFFFFu) - 0x400000u < 0x3FFFFFu"  # of the numbers in the table, those of the kind `early`


def number(w): return Fraction(struct.unpack("<f", struct.pack("<I", w))[0])


def nearest(h, l): return h + (number(h)**2 + number(l)**2 > ((number(h) + number(h + 1)) / 2)**2)


def changed(answer): return 24 * sum(answer(h, l, kind) != r for h, l, r, kind in ROWS)


# name: the answer of hypot, and the number of answers that change
CONTROLS = {"the exact length rounded once": ("above ? word(high + 1u) : word(high)", changed(lambda h, l, kind: nearest(h, l))),
            "each step one word late": ("right(word(high), word(low - 1u))", changed(lambda h, l, kind: h + (l - 1 >= FIRST[h]))),
            "each step one word early": ("right(word(high), word(low + 1u))", changed(lambda h, l, kind: h + (l + 1 >= FIRST[h]))),
            "the early steps one word late": (f"right(word(high), word(low - ({EARLY} ? 1u : 0u)))", changed(lambda h, l, kind: h + (l - (kind == "early") >= FIRST[h])))}


def replay(job):
    build, mode, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(CONTROLS).index(control) if control else 'header'}")
    out.mkdir()
    due = 0
    if control:
        text, (answer, due) = (emu / "device_math.h").read_text(), CONTROLS[control]
        if text.count(LINE) != 1: return [f"{control}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(LINE, f"{LINE}    {SORTED}\n    {ABOVE if 'above' in answer else ''}\n    return {answer};\n  }}\n{RIGHT}"))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if control else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "points.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if control else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = total == 24 * len(ROWS) and refused == (total if wrong else due)
        lines.append(f"{build} {mode}, {control or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else f', NOT as due ({due})'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    assert len(WANT) == len(ROWS) == 216 and len(FIRST) == 54 and all(due for _, due in CONTROLS.values())
    for h, l, r, kind in ROWS:  # the table is what it says: a step of one place, before or after the exact one
        assert l - FIRST[h] in (-2, -1, 0, 1) and r == h + (l >= FIRST[h])
        assert nearest(h, FIRST[h]) == h if kind == "early" else kind == "late" and nearest(h, FIRST[h] - 1) == h + 1
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, control, emu, work) for b in BUILDS for m in MODES for control in (None, *CONTROLS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
