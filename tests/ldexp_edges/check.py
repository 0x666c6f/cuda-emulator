"""Replay a GB10's ldexpf, scalbnf and scalblnf at the ends of the range and for exponents past it, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/ldexp_edges/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that
scales wrongly. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import math, os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
HELD = "n = n < -278 ? -278 : n > 278 ? 278 : n;"
LONG = "return ldexp(x, n < -278 ? -278 : n > 278 ? 278 : int(n));"
NEAR = "return mul(mul(mul(mul(x, word(uint32_t(n + 127) << 23)), 1.0f), 1.0f), 1.0f);"
FAR = "return mul(mul(mul(mul(x, word((quarter * 509u + all) << 23)), q), q), q);"
FAULTS = {"an exponent one too large": (HELD, HELD + " ++n;"),
          "exponents held to 127": (HELD, "n = n < -127 ? -127 : n > 127 ? 127 : n;"),
          "exponents held to 275": (HELD, HELD.replace("278", "275")),
          "x for the least int": (HELD, "if (n == -2147483647 - 1) return x; " + HELD),
          "a long cut to an int": (LONG, "return ldexp(x, int(n));"),
          "infinity for the largest number": (NEAR, "{ const float r = mul(x, word(uint32_t(n + 127) << 23)); return abs(r) == 0x1.fffffep+127f ? signed_as(r, kInf) : r; }"),
          "subnormal results cut": (FAR, "(void)q; const double v = double(x) * ::ldexp(1.0, n); return v != v || ::fabs(v) >= 0x1p-126 ? result(float(v)) : signed_as(x, word(uint32_t(::fabs(v) * 0x1p149)));"),
          "subnormal numbers as in the other mode": (HELD, "x = FTZ ? x : Operations<true>::in(x); " + HELD)}
NO_EFFECT = [("ftz", name) for name in ("exponents held to 275", "subnormal results cut", "subnormal numbers as in the other mode")]  # they are 0 or infinity there
PAIRS, BEYOND = 2560, 448  # so many have an exponent past an int, which only scalblnf takes
ANSWERS = 9 * (PAIRS - BEYOND) + 3 * BEYOND


def rule(w, n, ftz):
    """x * 2^n rounded once. ftz: subnormal x and results that are subnormal before rounding are 0."""
    sign, size = w & 0x80000000, w & 0x7FFFFFFF
    if size > 0x7F800000: return 0x7FFFFFFF
    if size in (0, 0x7F800000): return w
    if ftz and size < 0x00800000: return sign
    exact = math.ldexp(struct.unpack("<f", struct.pack("<I", size))[0], max(-400, min(400, n)))  # an FP64 number has it
    if ftz and exact < 2.0**-126: return sign
    try: return sign | struct.unpack("<I", struct.pack("<f", exact))[0]
    except OverflowError: return sign | 0x7F800000


def table():
    rows = [line.split() for line in (HERE / "pairs.txt").read_text().splitlines()]
    return [(int(w, 16), int(n), {"keep": int(a, 16), "ftz": int(b, 16)}) for w, n, a, b, _ in rows]


def one_more(mode):
    """The answers that an exponent one too large changes, after it was held to 278."""
    return sum(3 if abs(n + 0.5) > 2**31 else 9 for w, n, _ in table() if rule(w, max(-278, min(278, n)) + 1, mode == "ftz") != rule(w, n, mode == "ftz"))


def replay(job):
    build, mode, fault, emu, work = job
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
        good = refused == total if wrong else refused == one_more(mode) if fault == "an exponent one too large" else 0 < refused < total if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != ANSWERS
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    off = sum(rule(w, n, mode == "ftz") != want[mode] for w, n, want in table() for mode in MODES)
    print(f"{off} of {2 * PAIRS} words of the table are not x * 2^n rounded once")
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work) for b in BUILDS for m in MODES for fault in (None, *FAULTS) if (m, fault) not in NO_EFFECT]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done) + (off != 0)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
