"""Replay a GB10's copysignf for zeros, subnormal and finite numbers, infinities and NaNs, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/copysign_edges/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that
takes the sign or the number wrongly. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
RULE = "static float copysign(float x, float y) { return signed_as(y, x); }"
FAULTS = {name: (RULE, RULE.replace("return signed_as(y, x);", other)) for name, other in {
    "the sign of x": "(void)y; return x;",
    "the operands swapped": "return signed_as(x, y);",
    "the product of the signs": "return word(code(x) ^ (code(y) & 0x80000000u));",
    "the sign of y < 0, which loses -0 and NaNs": "return signed_as(y < 0.0f ? -1.0f : 1.0f, x);",
    "the one NaN of the GPU": "return x != x ? word(0x7FFFFFFFu) : signed_as(y, x);",
    "a signaling NaN made quiet": "return x != x ? word(code(signed_as(y, x)) | 0x00400000u) : signed_as(y, x);",
    "subnormal numbers as 0": "return signed_as(y, Operations<true>::in(x));"}.items()}
PAIRS = 1532


def unlike():
    """The answers that the sign of x changes: three for each pair of unlike signs."""
    rows = [line.split() for line in (HERE / "pairs.txt").read_text().splitlines()]
    return 3 * sum((int(r[0], 16) ^ int(r[1], 16)) >> 31 for r in rows)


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
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "pairs.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = refused == total if wrong else refused == unlike() if fault == "the sign of x" else 0 < refused < total if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != 3 * PAIRS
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
