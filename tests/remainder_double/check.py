"""Replay a GB10's remainder, fmod and remquo of doubles for ties, zeros, subnormal numbers, far exponents, infinities and NaNs, on the CPU and by itself: it needs g++ and the
headers alone.

    python3 -IB tests/remainder_double/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with FP32 subnormals kept and as with -ftz=true, which must not matter: with the header as it is, and as controls with a
copy that has another rule. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
UP = "twice > by || (twice == by && (d.quotient & 1u));"
LAST = "*quo = sign != (bits<uint64_t>(y) & DivideFp64::kSign) ? -last : last;"
RESULT = "return bits<double>(bits<uint64_t>(up ? d.rest - by : d.rest) ^ sign);"
NANS = "(b > kInfinity ? v : w) | kQuiet"
INVALID = "rest = bits<double>(kSign | kInfinity | kQuiet); return;"
NORMAL = "const int up = a >> 52 ? 0 : __builtin_clzll(a) - 11;"
FAULTS = {"a half quotient away from zero": (UP, "twice >= by;"),
          "a half quotient toward zero": (UP, "twice > by;"),
          "a half quotient to the odd number": (UP, UP.replace("(d.quotient & 1u)", "!(d.quotient & 1u)")),
          "the quotient rounded down, as fmod": (UP, "false && twice > by;"),
          "a quotient without its sign": (LAST, "(void)y; *quo = last;"),
          "four bits of the quotient": ("+ uint64_t(up)) & 7u)", "+ uint64_t(up)) & 15u)"),
          "a remainder of 0 without the sign of x": (RESULT, "{ const double r = up ? d.rest - by : d.rest; return r == 0.0 ? r : bits<double>(bits<uint64_t>(r) ^ sign); }"),
          "the first of two NaNs": (NANS, "(a > kInfinity ? w : v) | kQuiet"),
          "a NaN with a plus sign for y of 0": (INVALID, INVALID.replace("kSign | ", "")),
          "subnormal numbers one place off": (NORMAL, NORMAL.replace("- 11", "- 10"))}
PAIRS = 1620
M, INF = (1 << 63) - 1, 0x7FF << 52


def number(w): return Fraction(struct.unpack("<d", struct.pack("<Q", w))[0])
def word(v, sign): return struct.unpack("<Q", struct.pack("<d", v))[0] | sign << 63


def rule(x, y):
    """fmod, remainder and the last bits of the quotient by the definitions, for two words with a number as result, and whether the quotient was a tie at an even number."""
    sign, turned = x >> 63, (x ^ y) >> 63
    if y & M == INF: return x, x, 0, False
    a, b = number(x & M), number(y & M)
    q = a // b
    rest = a - q * b
    near = rest - b if 2 * rest > b or (2 * rest == b and q % 2) else rest
    last = (q + (near != rest)) % 8
    return word(float(rest), sign), word(float(abs(near)), sign ^ (near < 0)), -last if turned else last, 2 * rest == b and q % 2 == 0


def table():
    rows = [line.split() for line in (HERE / "pairs.txt").read_text().splitlines()]
    return [(int(x, 16), int(y, 16), (int(f, 16), int(r, 16), int(q)), mark) for x, y, f, r, q, mark in rows]


def replay(job):
    build, mode, fault, emu, work, due = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text, (old, new) = (emu / "device_math.h").read_text(), FAULTS[fault]
        if text.count(old) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}",
                    *(["-Wno-unused-but-set-variable"] if fault else []), HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "pairs.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = refused == total if wrong else refused == due > 0 if fault == "a half quotient away from zero" else 0 < refused < total if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != 6 * PAIRS
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    rules = [(rule(x, y), want) for x, y, want, mark in table() if mark == "exact"]
    off, due = sum(a[:3] != want for a, want in rules), 4 * sum(a[3] for a, _ in rules)  # remainder and remquo, by two names, for each tie at an even quotient
    print(f"{off} of {len(rules)} pairs of the table are not divided by the definitions")
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work, due) for b in BUILDS for m in MODES for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done) + (off != 0)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
