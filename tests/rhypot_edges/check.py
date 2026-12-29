"""Replay a GB10's rhypotf where it is infinite, gets subnormal or loses the smaller number, and where the scale changes, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/rhypot_edges/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that
loses a scale factor, moves an edge by one word or forgets an infinity. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
PLACE = "return eq(low, kInf) ? 0.0f : mul(rsqrt(squares(mul(t, t), k, high)), k);"
EDGE = "const uint32_t raw = code(x) & 0x7FFFFFFFu; const float r = mul(rsqrt(squares(mul(t, t), k, high)), k); (void)raw; if (eq(low, kInf)) return 0.0f; "
FAULTS = {"scale of the answer lost": (PLACE, PLACE.replace("high)), k)", "high)), 1.0f)")),
          "scale of the smaller number lost": (PLACE, PLACE.replace("mul(t, t)", "mul(low, low)")),
          "no scale": (PLACE, "return eq(low, kInf) ? 0.0f : rsqrt(fma(high, high, mul(low, low)));"),
          "infinite one word less": (PLACE, EDGE + "return raw == (FTZ ? 0x007FFFFFu : 0x00200000u) && r == kInf ? word(0x7F7FFFFFu) : r;"),
          "infinite one word more": (PLACE, EDGE + "return raw == (FTZ ? 0x00800000u : 0x00200001u) ? kInf : r;"),
          "an answer of 2^-126 as subnormal": (PLACE, EDGE + "return code(r) == 0x00800000u ? word(FTZ ? 0u : 0x007FFFFFu) : r;"),
          "NaN before infinity": (PLACE, PLACE.replace("eq(low, kInf) ? 0.0f : ", ""))}
PAIRS = 1058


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
        r = subprocess.run([out / "check", HERE / "pairs.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = refused == total if wrong else 0 < refused < total if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != PAIRS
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
