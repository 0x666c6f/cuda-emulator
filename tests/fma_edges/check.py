"""Replay a GB10's fmaf where one rounding differs from two, near cancellation, at the ends of the range, for infinities and NaNs, on the CPU and by itself: it needs g++ and the
headers alone.

    python3 -IB tests/fma_edges/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that rounds
wrongly. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
HEAD = "  static float fma(float a, float b, float c) {\n    if (!FTZ) return fma_rn(a, b, c);"
TWICE = "through double, rounded twice"
FAULTS = {name: (HEAD, HEAD.split("\n")[0] + f"\n    {{ {body} }}\n    if (!FTZ) return fma_rn(a, b, c);") for name, body in {
    TWICE: "a = in(a), b = in(b), c = in(c); return in(result(float(double(a) * double(b) + double(c))));",
    "the product rounded first": "return add(mul(a, b), c);",
    "a flush decided after rounding": "return in(fma_rn(in(a), in(b), in(c)));",
    "subnormal numbers as in the other mode": "typedef Operations<true> O; return FTZ ? fma_rn(a, b, c) : O::in(fma_rn(O::in(a), O::in(b), O::in(c)));",
    "rounded toward zero": "return fma_rz(a, b, c);",
    "0 without its sign": "const float r = in(fma_rn(in(a), in(b), in(c))); return r == 0.0f ? 0.0f : r;",
    "z for infinity times 0": "a = in(a), b = in(b), c = in(c); if ((a == 0.0f && abs(b) == __builtin_inff()) || (b == 0.0f && abs(a) == __builtin_inff())) return c;"}.items()}
NO_EFFECT = ("keep", "a flush decided after rounding")  # there is none
INF = 0x7F800000


def flush(w): return w if w & 0x7FFFFFFF >= 0x00800000 else w & 0x80000000
def number(w): return Fraction(struct.unpack("<f", struct.pack("<I", w))[0])


def near(v, sign):
    try: return struct.unpack("<I", struct.pack("<f", abs(v)))[0] | sign << 31
    except OverflowError: return INF | sign << 31


def single(v, sign):
    """A whole fraction as the nearest float, a half to the even one. To FP64 first with the last bit set if anything was lost, so that the second rounding is that of the fraction."""
    d = float(abs(v))
    bits = struct.unpack("<Q", struct.pack("<d", d))[0]
    if Fraction(d) != abs(v) and not bits & 1: bits += 1 if Fraction(d) < abs(v) else -1
    return near(struct.unpack("<d", struct.pack("<Q", bits))[0], sign)


def rule(x, y, z, ftz):
    """The answer by the definition, and the one after two roundings."""
    if ftz: x, y, z = map(flush, (x, y, z))
    a, b, c = (w & 0x7FFFFFFF for w in (x, y, z))
    sign = (x ^ y) >> 31
    if max(a, b, c) > INF or (0 in (a, b) and INF in (a, b)) or (INF in (a, b) and c == INF and sign != z >> 31): return (0x7FFFFFFF,) * 2
    if INF in (a, b): return (INF | sign << 31,) * 2
    if c == INF: return z, z
    product = number(x) * number(y)
    exact = product + number(z)
    if exact == 0:
        zero = (sign & z >> 31) << 31 if product == 0 or c == 0 else 0
        return zero, zero
    minus = int(exact < 0)
    once, twice = single(exact, minus), near(float(exact), minus)
    if ftz:
        once = minus << 31 if abs(exact) < Fraction(1, 2**126) else once
        twice = flush(twice)
    return once, twice


def table():
    rows = [line.split() for line in (HERE / "sets.txt").read_text().splitlines()]
    return [([int(v, 16) for v in r[1:4]], {"keep": int(r[4], 16), "ftz": int(r[5], 16)}) for r in rows]


def replay(job):
    build, mode, fault, emu, work, due, sets = job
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
        r = subprocess.run([out / "check", HERE / "sets.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = refused == total if wrong else refused == due[mode] > 0 if fault == TWICE else 0 < refused < total if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != 3 * sets
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    rows, off, due = table(), 0, {}
    for mode in MODES:
        answers = [(rule(*at, mode == "ftz"), want[mode]) for at, want in rows]
        off += sum(once != want for (once, _), want in answers)
        due[mode] = 3 * sum(twice != once for (once, twice), _ in answers)  # by three names
    print(f"{off} of {2 * len(rows)} words of the table are not x * y + z rounded once")
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work, due, len(rows)) for b in BUILDS for m in MODES for fault in (None, *FAULTS) if (m, fault) != NO_EFFECT]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done) + (off != 0)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
