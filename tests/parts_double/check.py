"""Replay a GB10's modf and frexp of doubles for zeros, subnormal numbers, both sides of 1, 2^52 and 2^63, infinities and NaNs, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/parts_double/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with FP32 subnormals kept and as with -ftz=true, which must not matter: with the header as it is, and as controls with a
copy that has another rule. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
WHOLE = "*whole = bits<double>(e < 1023u ? sign : e < 1075u ? w & ~(0x000FFFFFFFFFFFFFu >> (e - 1023u)) : w);"
FRACTION = "return x == *whole ? bits<double>(sign) : x - *whole;"
NAN = "return *whole = bits<double>(w | 0x0008000000000000u);"
EXPONENT = "*exponent = int(v >> 52 & 2047u) - (low ? 1076 : 1022);"
SCALED = "const bool low = a < 0x0010000000000000u;"
FAULTS = {"the two outputs of modf swapped": (FRACTION, "{ const double n = *whole; *whole = x == n ? bits<double>(sign) : x - n; return n; }"),
          "modf rounds down": (WHOLE, "*whole = __builtin_floor(x);"),
          "modf through a long long": (WHOLE, "*whole = a >> 52 == 2047u ? x : __builtin_copysign(double(a >= 0x43E0000000000000u ? 9223372036854775807ll : (long long)(__builtin_fabs(x))), x);"),
          "2^51 and above taken as whole": (WHOLE, WHOLE.replace("1075u", "1074u")),
          "a whole number without the sign of -0": (WHOLE, WHOLE.replace("? sign :", "? 0u :")),
          "a fraction without the sign of -0": (FRACTION, FRACTION.replace("bits<double>(sign)", "0.0")),
          "a fraction of 0 for a NaN": (NAN, "return *whole = bits<double>(w | 0x0008000000000000u), 0.0;"),
          "an exponent one too large": (EXPONENT, EXPONENT.replace("1076 : 1022", "1075 : 1021")),
          "a subnormal exponent one too large": (EXPONENT, EXPONENT.replace("1076", "1075")),
          "subnormal numbers not scaled": (SCALED, "const bool low = false;")}
NUMBERS = 1146


def word(v): return struct.unpack("<Q", struct.pack("<d", v))[0]


def rule(w):
    """The four results by the definitions, for a word that is a number."""
    sign, x = w & 1 << 63, Fraction(struct.unpack("<d", struct.pack("<Q", w & (1 << 63) - 1))[0])
    n = x.numerator // x.denominator
    e = x.numerator.bit_length() - x.denominator.bit_length() + 1 if x else 0  # the denominator is a power of two, so this is right
    return sign | word(float(x / Fraction(2) ** e)), e, sign | word(float(x - n)), sign | word(float(n))


def table():
    rows = [line.split() for line in (HERE / "numbers.txt").read_text().splitlines()]
    return [(int(w, 16), (int(a, 16), int(e), int(b, 16), int(c, 16)), mark) for w, a, e, b, c, mark in rows]


def due():
    """The answers that two of the controls change: two for each input whose results of modf differ, and two for each that is a number and not 0."""
    rows = table()
    return {"the two outputs of modf swapped": 2 * sum(r[2] != r[3] for _, r, _ in rows), "an exponent one too large": 2 * sum(mark == "exact" and w & (1 << 63) - 1 != 0 for w, _, mark in rows)}


def replay(job):
    build, mode, fault, emu, work, exact = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text, (old, new) = (emu / "device_math.h").read_text(), FAULTS[fault]
        if text.count(old) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}",
                    *(["-Wno-unused-variable"] if fault else []), HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["modf"], ["whole"], ["frexp"], ["exponent"]):
        r = subprocess.run([out / "check", HERE / "numbers.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = 2 * refused == total if wrong else refused == exact[fault] if fault in exact else 0 < refused < total if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or (f'each {wrong[0]} made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != 4 * NUMBERS
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    off, exact = sum(rule(w) != r for w, r, mark in table() if mark == "exact"), due()
    print(f"{off} of {sum(mark == 'exact' for *_, mark in table())} numbers of the table are not split by the definitions")
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work, exact) for b in BUILDS for m in MODES for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done) + (off != 0)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
