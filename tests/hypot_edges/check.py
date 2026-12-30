"""Replay a GB10's hypotf where it overflows, gets subnormal or loses the smaller number, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/hypot_edges/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that
scales the numbers wrongly or forgets an infinity. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
HEAD, REST = "scale_of(high), t = mul(low, k);\n    if (eq(low, kInf)) return kInf;", "\n    return eq(low, 0.0f) ? high : length(high, squares(mul(t, t), k, high));"
FAULTS = {"scale of the smaller number": (HEAD, HEAD.replace("scale_of(high)", "scale_of(low)")),
          "no scale": (HEAD + REST, HEAD.replace("scale_of(high)", "1.0f") + REST.replace("length(high, squares(mul(t, t), k, high))", "O::sqrt(squares(mul(t, t), k, high))")),
          "scaled back by half as much": (HEAD + REST, HEAD + REST.replace("length(high, squares(mul(t, t), k, high))", "mul(length(high, squares(mul(t, t), k, high)), 0.5f)")),
          "NaN before infinity": (HEAD, HEAD.replace("if (eq(low, kInf)) return kInf;", ""))}
PAIRS = 604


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
        good = refused == total if wrong else 0 < refused < total if fault else refused == 0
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
