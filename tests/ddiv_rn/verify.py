"""Independent rational checks, compile refusals and private fault injections."""
from fractions import Fraction
from pathlib import Path
import random
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / "emu"
ON = "-DCUDA_EMU_ENABLE_DDIV_RN"
OTHER = "-DCUDA_EMU_ENABLE_DOUBLE_RN"
NEG, TINY, ONE = 1 << 63, 1 << 52, 0x3ff0000000000000
INF, QUIET = 0x7ff0000000000000, 0x7ff8000000000000


def exact(word):
    return Fraction.from_float(struct.unpack(">d", word.to_bytes(8, "big"))[0])


def expected(a, b):
    x, y = a & ~NEG, b & ~NEG
    sign = (a ^ b) & NEG
    if max(x, y) > INF or (x == y and x in (0, INF)):
        return a | 1 << 51 if x > INF else b | 1 << 51 if y > INF else NEG | QUIET  # as a GB10 has them
    if y == 0 or x == INF:
        return sign | INF
    if x == 0 or y == INF:
        return sign
    try:
        rounded = float(exact(x) / exact(y))
    except OverflowError:
        return sign | INF
    return sign | int.from_bytes(struct.pack(">d", rounded), "big")


def vectors():
    limits = [0, 1, 2, 3, 5, TINY - 1, TINY, TINY + 1, 2 * TINY - 1, ONE - 1, ONE,
              ONE + 1, ONE + TINY, INF - 1, INF, INF + 1, QUIET | 37]
    signed = limits + [x | NEG for x in limits]
    for a in signed:
        for b in signed:
            yield a, b
    rng = random.Random(0xDD1764)
    for _ in range(2048):
        yield rng.getrandbits(64), rng.getrandbits(64)
        # Odd multiples of the least subnormal over two are ties. Nudge the divisor either way.
        a = rng.getrandbits(53) | 1
        for delta in (-1, 0, 1):
            yield a, ONE + TINY + delta


def verify(tmp):
    flags = ["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
             "-I", tmp, "-I", CORE, "-I", CORE / "include"]
    own = tmp / "caller.cpp"
    own.write_text('#include "cuda_builtins.h"\ndouble __ddiv_rn(double, double) { return 1; }\n')
    check = HERE / "check.cpp"
    for source, switches, diagnostic in [(check, [], "not declared"), (check, [OTHER], "not declared"),
                                         (own, [], None), (own, [ON], "redefinition")]:
        r = subprocess.run([*flags, *switches, "-fsyntax-only", source], capture_output=True, text=True)
        if diagnostic is None:
            r.check_returncode()
        elif r.returncode != 1 or not any("__ddiv_rn" in s and diagnostic in s for s in r.stderr.splitlines()):
            raise SystemExit(f"unexpected compile result: {r}")
    print("3 compile refusals and 1 caller definition passed")

    rows = [f"{a:016x} {b:016x} {expected(a, b):016x}\n" for a, b in vectors()]
    exe = tmp / "check"
    for extra in ([], [OTHER]):
        subprocess.run([*flags, ON, *extra, check, "-o", exe], check=True)
        subprocess.run([exe], check=True)
        r = subprocess.run([exe, "vectors"], input="".join(rows), capture_output=True, text=True, check=True)
        if r.stdout != f"{len(rows)} words matched\n" or r.stderr:
            raise SystemExit(f"incomplete comparison: {r}")
        print(r.stdout.strip(), "with", ON, *extra)

    header = (CORE / "cuda_builtins.h").read_text()
    for old, new, a, b, wrong in [
        ("twice == y && (q & 1)", "twice == y", 5, ONE + TINY, 3),
        ("if (x > inf || y > inf", "if (x == 0 && y == 0) return 0.0;\n  if (x > inf || y > inf", 0, 0, 0),
        ("polarity = (x ^ y) & sign", "polarity = x & sign", INF - 1, NEG | (ONE - 1), INF),
        ("exponent == -1075 && x > y", "exponent == -1075 && x >= y", 1, ONE + TINY, 1),
    ]:
        if header.count(old) != 1:
            raise SystemExit(f"ambiguous mutation: {old}")
        (tmp / "cuda_builtins.h").write_text(header.replace(old, new))
        subprocess.run([*flags, ON, check, "-o", exe], check=True)
        r = subprocess.run([exe], capture_output=True, text=True)
        failure = f"{a:016x} / {b:016x} expected {expected(a, b):016x} got {wrong:016x}\n"
        if r.returncode != 1 or r.stderr != failure or r.stdout:
            raise SystemExit(f"unexpected mutant result: {r}")
        print("caught", failure.strip())


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        verify(Path(work))
