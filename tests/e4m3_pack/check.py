"""Check the FP32 to E4M3 conversion against exact fractions.

    python3 -IB tests/e4m3_pack/check.py"""

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ("-std=c++17 -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -fno-strict-aliasing -U_FORTIFY_SOURCE "
         "-fno-extern-tls-init -ffp-contract=off").split()
ABORT = -signal.SIGABRT
NAN = "cuda_emu: a NaN to E4M3, whose sign PTX leaves open ("
EVEN, AWAY = "(rest == half && (q & 1u))", "(rest == half)"  # the seeded mutant: ties away from zero
FINITE, RESERVED = "a >= 0x43E00000u) return sign | 0x7Eu", "a >= 0x43700000u) return sign | 0x77u"
NANS = ("7f800001", "7fc00000", "7fffffff", "ff800001", "ffc00000", "ffffffff")

# The oracle: the 127 finite magnitudes, and between two of them the exact middle, which goes to the even code.
VALUES = [Fraction(c & 7 | (8 if c >> 3 else 0)) * Fraction(2) ** (max(c >> 3, 1) - 10) for c in range(127)]
MIDDLES = [(a + b) / 2 for a, b in zip(VALUES, VALUES[1:])]


def bits(value):
    word = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    assert Fraction(struct.unpack("<f", struct.pack("<I", word))[0]) == value
    return word


FIRST = [0] + [bits(m) + (c & 1) for c, m in enumerate(MIDDLES, 1)]  # the first FP32 magnitude of each code


def scalar(word):
    # Search by exact distance, independent of the scan thresholds and the C++ shifts.
    sign, mag = (word >> 24) & 0x80, word & 0x7FFFFFFF
    if mag > 0x7F800000:
        raise ValueError("NaN has no agreed sign")
    if mag == 0x7F800000:
        return sign | 0x7E
    x = Fraction(struct.unpack("<f", struct.pack("<I", mag))[0])
    return sign | min(range(127), key=lambda c: (abs(x - VALUES[c]), c & 1))


def boundaries():
    # First two magnitudes isolate ties-away and reserving the top exponent (wrong maximum 240).
    words = [bits(MIDDLES[0]), bits(256), 0, 1, 0x007FFFFF, 0x00800000, 0x7F7FFFFF, 0x7F800000]
    words.extend(bits(x) for x in VALUES)
    words.extend(bits(m) + delta for m in MIDDLES for delta in (-1, 0, 1))
    words.extend(bits(448) + delta for delta in (-1, 1))
    for sign in (0, 1 << 31):
        for mag in dict.fromkeys(words):
            word = sign | mag
            code = scalar(word)
            # Keep the other byte fixed one FP32 step above 1.0, which rounds to 0x38.
            yield f"{word:08x} 3f800001 {0x3800 | code:04x}\n"
            yield f"3f800001 {word:08x} {code << 8 | 0x38:04x}\n"
    # Opposite rounding decisions in both byte orders.
    a, b = bits(Fraction(35, 32)), bits(Fraction(-33, 16))
    for lo, hi in ((a, b), (b, a)):
        yield f"{lo:08x} {hi:08x} {scalar(lo) | (scalar(hi) << 8):04x}\n"


def run(*command, **options):
    return subprocess.run([str(c) for c in command], capture_output=True, timeout=300, **options)


def compiler(*command):
    r = run("g++", *FLAGS, *command, text=True)
    if r.returncode:
        sys.exit(f"FAIL {' '.join(map(str, command))}\n{r.stderr}")


def need(good, what, detail=""):
    if not good:
        sys.exit(f"FAIL {what} {detail}")
    print("ok", what, flush=True)


def check_scans(results):
    need(len(results) == 2, "one scan for each sign")
    for result, last in zip(results, (0x7F800000, 0xFF800000)):
        expected = f"{0x7F800001} values through {last:08x}\n"
        need((result.returncode, result.stdout, result.stderr) == (0, expected, ""),
             f"FP32 scan through {last:08x}", (result.returncode, result.stdout, result.stderr))


def verify(out):
    table = " ".join(f"{f:x}" for f in FIRST)
    header = (HERE / "e4m3_pack.h").read_text()
    core = [f"-I{ROOT / 'emu'}", f"-I{ROOT / 'emu/include'}"]
    compiler("-O2", "-Werror", *core, "-c", ROOT / "emu/cuda_emu.cpp", "-o", out / "emu.o")
    rows = list(boundaries())
    need(len(rows) == len(set(rows)) == 2050, "2,048 boundary rows plus two opposite rounding decisions")

    def check(folder, name, status, expected):
        compiler("-O2", "-Werror", *core, folder / "check.cpp", out / "emu.o", "-o", out / name)
        r = run(out / name, "boundaries", input="".join(rows), text=True)
        need((r.returncode, r.stdout, r.stderr) == (status, expected + "\n", ""),
             f"{name}: {expected}", (r.returncode, r.stdout, r.stderr))

    for name, old, new, witness in (
        ("ties_away", EVEN, AWAY, "3a800000 3f800001: 3801, not 3800"),
        ("reserved_exponent", FINITE, RESERVED, "43800000 3f800001: 3877, not 3878"),
    ):
        mutant = out / (name + "_src")
        mutant.mkdir()
        need(header.count(old) == 1, f"one mutation site for {name}")
        (mutant / "e4m3_pack.h").write_text(header.replace(old, new))
        shutil.copy(HERE / "check.cpp", mutant)
        check(mutant, name, 1, witness)

    check(HERE, "check", 0, f"{len(rows)} boundaries")
    go = lambda *a: run(*a, input=table, text=True)
    with ThreadPoolExecutor(2) as pool:
        check_scans(list(pool.map(lambda s: go(out / "check", "scan", s), "+-")))
    r = go(out / "check")
    need((r.returncode, r.stdout) == (0, "64516 pairs\n"), "the low byte is the first argument: 64516 pairs", r.stdout)
    for word in NANS:
        for place in ("lo", "hi"):
            r = go(out / "check", "nan", word, place)
            need(r.returncode == ABORT and not r.stdout and r.stderr.startswith(NAN), f"refuses NaN {word} {place}", r.stderr)
    r = go(out / "ties_away", "scan", "+")
    need((r.returncode, r.stdout) == (1, f"{FIRST[1] - 1:08x}: 01, not 00\n"), f"the scan rejects ties away from zero: {r.stdout.strip()}", r.stdout)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="e4m3-pack-") as temp:
        verify(Path(temp))
