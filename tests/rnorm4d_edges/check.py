"""Replay a GB10's rnorm4df where it is infinite, gets subnormal or loses a number, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/rnorm4d_edges/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that
loses a scale, adds in another way, moves an edge by one word or forgets an infinity. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
SUM = "s = squares(squares(squares(mul(t, t), k, min(ab, c)), k, min(a, b)), k, high);\n"
LAST = "    return gt(sum, high) ? length(high, s) : sum;\n  }\n  static float rnorm3d("
TAKE = "    if (inverse) return sum != sum ? sum : mul(rsqrt(s), k);\n" + LAST
EDGE = "    if (inverse) { const float r = sum != sum ? sum : mul(rsqrt(s), k); return "
NAIVE = "rsqrt(fma(high, high, fma(min(a, b), min(a, b), fma(min(ab, c), min(ab, c), mul(min(abc, d), min(abc, d))))))"
FAULTS = {"naive, no scale": (TAKE, "    if (inverse) return sum != sum ? sum : " + NAIVE + ";\n" + LAST),
          "scale of the answer lost": (TAKE, "    if (inverse) return sum != sum ? sum : rsqrt(s);\n" + LAST),
          "scale of one number lost": (SUM, SUM.replace("mul(t, t)", "mul(min(abc, d), min(abc, d))")),
          "one number dropped": (SUM, SUM.replace("mul(t, t)", "0.0f")),
          "infinite one word more": (TAKE, EDGE + "code(high) == (FTZ ? 0x00800000u : 0x00200001u) ? kInf : r; }\n" + LAST),
          "infinite one word less": (TAKE, EDGE + "code(high) == 0x00200000u && r == kInf ? word(0x7F7FFFFFu) : r; }\n" + LAST),
          "an answer of 2^-126 as subnormal": (TAKE, EDGE + "code(r) == 0x00800000u ? word(FTZ ? 0u : 0x007FFFFFu) : r; }\n" + LAST),
          "NaN before infinity": (SUM, SUM + "    if (sum != sum) return sum;\n")}
NO_EFFECT = ("ftz", "infinite one word less")  # a length of 2^-128 is 0 there
VECTORS = 4766


def replay(job):
    build, mode, fault, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text, (old, new) = (emu / "device_math.h").read_text(), FAULTS[fault]
        if text.count(old) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", *(["-w"] if fault else ["-Wall", "-Wextra"]), "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}",
                    HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "vectors.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = refused == total if wrong else 0 < refused < total if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != VECTORS
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work) for b in BUILDS for m in MODES for fault in (None, *FAULTS) if (m, fault) != NO_EFFECT]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
