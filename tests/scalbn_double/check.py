"""Replay a GB10's scalbn, ldexp and scalbln of doubles at the ends of the range and for exponents past it, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/scalbn_double/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with FP32 subnormals kept and as with -ftz=true, which must not matter: with the header as it is, and as controls with a copy that
scales wrongly. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
HELD = "n = n < -2099 ? -2099 : n > 2099 ? 2099 : n;"
LONG = "return ldexp_fp64(x, n < -2099 ? -2099 : n > 2099 ? 2099 : int(n));"
NEAR = "return x * bits<double>(uint64_t(n + 1023) << 52);"
FAR = "return x * bits<double>((all - 3u * quarter) << 52) * q * q * q;"
FAULTS = {"an exponent one too large": (HELD, HELD + " ++n;"),
          "exponents held to 1023": (HELD, HELD.replace("2099", "1023")),
          "exponents held to 2096": (HELD, HELD.replace("2099", "2096")),
          "x for the least int": (HELD, "if (n == -2147483647 - 1) return x; " + HELD),
          "a long cut to an int": (LONG, "return ldexp_fp64(x, int(n));"),
          "infinity for the largest number": (NEAR, "{ const double r = x * bits<double>(uint64_t(n + 1023) << 52); return __builtin_fabs(r) == 0x1.fffffffffffffp+1023 ? r * 2.0 : r; }"),
          "subnormal results of a far exponent as 0": (FAR, "const double r = x * bits<double>((all - 3u * quarter) << 52) * q * q * q; return __builtin_fabs(r) < 0x1p-1022 ? r * 0.0 : r;"),
          "the least number where a result gets 0": (FAR, "const double r = x * bits<double>((all - 3u * quarter) << 52) * q * q * q; return r == 0.0 && x != 0.0 ? __builtin_copysign(0x1p-1074, x) : r;"),
          "a signaling NaN stays": (HELD, "if (x != x) return x; " + HELD)}
PAIRS, BEYOND = 2944, 448  # so many have an exponent past an int, which only scalblnf takes
ANSWERS = 6 * (PAIRS - BEYOND) + 2 * BEYOND


def rule(w, n):
    """x * 2^n rounded once; a NaN gets quiet and keeps its other bits."""
    sign, size = w & 1 << 63, w & (1 << 63) - 1
    if size > 0x7FF << 52: return w | 1 << 51
    if size in (0, 0x7FF << 52): return w
    n = max(-2200, min(2200, n))
    exact = Fraction(struct.unpack("<d", struct.pack("<Q", size))[0]) * Fraction(2) ** n
    try: return sign | struct.unpack("<Q", struct.pack("<d", exact.numerator / exact.denominator))[0]
    except OverflowError: return sign | 0x7FF << 52


def table():
    rows = [line.split() for line in (HERE / "pairs.txt").read_text().splitlines()]
    return [(int(w, 16), int(n), int(a, 16)) for w, n, a, _ in rows]


def one_more():
    """The answers that an exponent one too large changes, after it was held to 2099."""
    return sum(2 if abs(n + 0.5) > 2**31 else 6 for w, n, _ in table() if rule(w, max(-2099, min(2099, n)) + 1) != rule(w, n))


def replay(job):
    build, mode, fault, emu, work, due = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text, (old, new) = (emu / "device_math.h").read_text(), FAULTS[fault]
        if text.count(old) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}",
                    *(["-Wno-misleading-indentation"] if fault else []), HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "pairs.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = refused == total if wrong else refused == due if fault == "an exponent one too large" else 0 < refused < total if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != ANSWERS
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    off, due = sum(rule(w, n) != want for w, n, want in table()), one_more()
    print(f"{off} of {PAIRS} words of the table are not x * 2^n rounded once")
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work, due) for b in BUILDS for m in MODES for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done) + (off != 0)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
