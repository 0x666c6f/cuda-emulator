"""Replay a GB10's logf and log10f beside 2/3 of a power of two, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/log_split/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy whose next binade begins
at another number, whose exponent is wrong for subnormal numbers, or whose answer for 2/3 alone has another last bit. The controls have to be refused, the last two for exactly the
inputs that they change. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
LINE = "  static float log(float x) {\n    const Parts p = parts(x, 0x3F2AAAABu);\n"
SPLIT = 0x3F2AAAAB
split = lambda by: LINE.replace("0x3F2AAAABu", f"0x{SPLIT + by:08X}u")
answer = lambda e: f"  static float log(float x) {{ const float r = right_log(x); return {e}; }}\n" + LINE.replace("log(", "right_log(")
# name: the text in the place of LINE, and which inputs it changes in a mode; None where the table does not tell
FAULTS = {"the next binade one number later": (split(1), None),
          "the next binade one number earlier": (split(-1), None),
          "the next binade 4,096 numbers later": (split(4096), None),
          "an exponent one too large for each subnormal number": (answer("x > 0.0f && x < 0x1p-126f && r > -200.0f ? r + 0x1.62e43p-1f : r"), lambda x, mode: mode == "keep" and 0 < x < 0x00800000),
          "another last bit for 2/3 alone": (answer("code(x) == 0x3F2AAAABu ? word(code(r) ^ 1u) : r"), lambda x, mode: x == SPLIT)}
NAMES = 6  # logf, log and std::log, and the same with log10


def table(): return [[int(v, 16) for v in line.split()] for line in (HERE / "numbers.txt").read_text().splitlines()]


def replay(job):
    build, mode, fault, emu, work, due, total = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text = (emu / "device_math.h").read_text()
        if text.count(LINE) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(LINE, FAULTS[fault][0]))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}",
                    HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "numbers.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, asked, _ = r.stdout.split()
        refused, asked = int(refused), int(asked)
        want = asked if wrong else due[fault, mode] if fault else 0
        good = refused == want if want is not None else 0 < refused < asked
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {asked} answers refused{'' if good else ', NOT as due'}")
        bad += not good or asked != total
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    rows = table()
    due = {(name, mode): changes and NAMES * sum(changes(row[0], mode) for row in rows) for name, (_, changes) in FAULTS.items() for mode in MODES}
    runs = [(b, m, fault) for b in BUILDS for m in MODES for fault in (None, *FAULTS) if fault is None or due[fault, m] != 0]  # one control changes nothing with -ftz=true
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(*run, emu, work, due, NAMES * len(rows)) for run in runs]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
