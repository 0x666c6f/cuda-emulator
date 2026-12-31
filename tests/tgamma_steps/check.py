"""Replay a GB10's tgammaf where it gets subnormal or 0 beside its poles, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/tgamma_steps/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy in which each change comes one input early or late, or
the sign is lost or wrong. Each control has to be refused for exactly the answers that it changes, as the table itself tells. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
ROWS = [line.split() for line in (HERE / "points.txt").read_text().splitlines()]
WANT = {mode: {int(r[0], 16): int(r[1 + k], 16) for r in ROWS} for k, mode in enumerate(MODES)}
LAST = [int(r[0], 16) for r in ROWS if r[3] == "last"]  # the last input before each change
LINE = "  static float tgamma(float x) {\n"
NAN = 0x7FFFFFFF


def moved(inputs, by): return LINE + f"    if ({' || '.join(f'code(x) == 0x{x:08X}u' for x in inputs)}) x = word(code(x) {by} 1u);\n"


def signed(value): return f"  static float tgamma(float x) {{ const float v = right(x); return v != v ? v : {value}; }}\n{LINE.replace('tgamma', 'right')}"


# name: what stands in the place of LINE, and the number of inputs whose answer changes, by the answers of a mode
CONTROLS = {"each change one input early": (moved(LAST, "+"), lambda want: sum(want[x] != want[x + 1] for x in LAST)),
            "each change one input late": (moved([x + 1 for x in LAST], "-"), lambda want: sum(want[x] != want[x + 1] for x in LAST)),
            "no sign": (signed("abs(v)"), lambda want: sum(y >> 31 for y in want.values())),
            "the other sign": (signed("neg(v)"), lambda want: sum(y != NAN for y in want.values()))}


def replay(job):
    build, mode, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(CONTROLS).index(control) if control else 'header'}")
    out.mkdir()
    due = 0
    if control:
        text, (new, inputs) = (emu / "device_math.h").read_text(), CONTROLS[control]
        if text.count(LINE) != 1: return [f"{control}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(LINE, new))
        due = 3 * inputs(WANT[mode])
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if control else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "points.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if control else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = total == 3 * len(ROWS) and refused == (total if wrong else due) and (refused or not control)
        lines.append(f"{build} {mode}, {control or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else f', NOT as due ({due})'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    assert len(ROWS) == 43 and len(LAST) == 6
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, control, emu, work) for b in BUILDS for m in MODES for control in (None, *CONTROLS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
