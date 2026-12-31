"""Replay a GB10's signbit, isnan, isinf and isfinite of doubles and floats, and of CUDA's names behind them, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/sign_class/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with FP32 subnormals kept and as with -ftz=true, which must not matter: with the header as it is, and as controls with a
copy that has another rule. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}


def line(name, value, other): return f"({name}, {value})", f"({name}, {other})"


FAULTS = {"__signbit as x < 0": line("signbit, double, uint64_t", "w >= sign", "x < 0"),
          "__signbitf as x < 0": line("signbitf, float, uint32_t", "w >= sign", "x < 0"),
          "__signbitf as the bit itself, as in glibc": line("signbitf, float, uint32_t", "w >= sign", "w & sign"),
          "__isinf with the sign, as in glibc": line("isinf, double, uint64_t", "a == infinity", "a != infinity ? 0 : w >= sign ? -1 : 1"),
          "__isnan of quiet NaNs alone": line("isnan, double, uint64_t", "a > infinity", "a >= (infinity | infinity >> 1)"),
          "__isnanf by the fraction's upper half": line("isnanf, float, uint32_t", "a > infinity", "a >> 16 > infinity >> 16"),
          "__finitef of the largest exponent": line("finitef, float, uint32_t", "a < infinity", "a <= infinity")}
M, INF = ((1 << 63) - 1, (1 << 31) - 1), (0x7FF << 52, 0xFF << 23)


def table(): return [([int(v, 16) for v in row.split()[:2]], row.split()[2:]) for row in (HERE / "words.txt").read_text().splitlines()]
def rule(w, t): a = w & M[t]; return "".join(str(int(v)) for v in (w > M[t], a > INF[t], a == INF[t], a < INF[t]))


def due():
    """Where x < 0 is wrong: for each -0 and each NaN with a sign. Two answers, signbit and std::signbit, for each of double and float; one for a name of CUDA's."""
    odd = [sum(w[t] > M[t] and (w[t] & M[t] == 0 or w[t] & M[t] > INF[t]) for w, _ in table()) for t in (0, 1)]
    return {"compare": 2 * sum(odd), "__signbit as x < 0": odd[0], "__signbitf as x < 0": odd[1]}


def replay(job):
    build, mode, fault, emu, work, exact = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text, (old, new) = (emu / "device_math.h").read_text(), FAULTS[fault]
        if text.count(old) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}",
                    *(["-Wno-unused-variable", "-Wno-unused-but-set-variable"] if fault else []), HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for other in ([],) if fault else ([], ["wrong"], ["compare"]):
        r = subprocess.run([out / "check", HERE / "words.txt", *other], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        name = fault or (other[0] if other else "")
        good = refused == total if name == "wrong" else refused == exact[name] > 0 if name in exact else 0 < refused < total if fault else refused == 0
        what = fault or {"": "the header", "wrong": "answers made wrong", "compare": "x < 0 for signbit"}[name]
        lines.append(f"{build} {mode}, {what}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != 24 * len(table())
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    off, exact = sum([rule(w[t], t) for t in (0, 1)] != want for w, want in table()), due()
    print(f"{off} of {len(table())} lines of the table are not as the bits have it")
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work, exact) for b in BUILDS for m in MODES for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done) + (off != 0)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
