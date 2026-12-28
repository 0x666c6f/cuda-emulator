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
NANS = ("7f800001", "7fc00000", "7fffffff", "ff800001", "ffc00000", "ffffffff")

# The oracle: the 127 finite magnitudes, and between two of them the exact middle, which goes to the even code.
VALUES = [Fraction(c & 7 | (8 if c >> 3 else 0)) * Fraction(2) ** (max(c >> 3, 1) - 10) for c in range(127)]
MIDDLES = [(a + b) / 2 for a, b in zip(VALUES, VALUES[1:])]


def bits(value):
    word = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    assert Fraction(struct.unpack("<f", struct.pack("<I", word))[0]) == value
    return word


FIRST = [0] + [bits(m) + (c & 1) for c, m in enumerate(MIDDLES, 1)]  # the first FP32 magnitude of each code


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


def verify(out):
    table = " ".join(f"{f:x}" for f in FIRST)
    mutant = out / "mutant"
    mutant.mkdir()
    header = (HERE / "e4m3_pack.h").read_text()
    need(header.count(EVEN) == 1, "the mutant's text is there once")
    (mutant / "e4m3_pack.h").write_text(header.replace(EVEN, AWAY))
    shutil.copy(HERE / "check.cpp", mutant)
    core = [f"-I{ROOT / 'emu'}", f"-I{ROOT / 'emu/include'}"]
    compiler("-O2", "-Werror", *core, "-c", ROOT / "emu/cuda_emu.cpp", "-o", out / "emu.o")
    for folder, name in ((HERE, "check"), (mutant, "check_mutant")):
        compiler("-O2", "-Werror", *core, folder / "check.cpp", out / "emu.o", "-o", out / name)
    go = lambda *a: run(*a, input=table, text=True)
    with ThreadPoolExecutor(2) as pool:
        for sign, r in zip("+-", pool.map(lambda s: go(out / "check", "scan", s), "+-")):
            need((r.returncode, r.stdout) == (0, f"{0x7F800001} values\n"), f"every FP32 value of sign {sign} up to infinity: {r.stdout.strip()}", r.stderr)
    r = go(out / "check")
    need((r.returncode, r.stdout) == (0, "64516 pairs\n"), "the low byte is the first argument: 64516 pairs", r.stdout)
    for word in NANS:
        for place in ("lo", "hi"):
            r = go(out / "check", "nan", word, place)
            need(r.returncode == ABORT and r.stderr.startswith(NAN), f"refuses NaN {word} {place}", r.stderr)
    r = go(out / "check_mutant", "scan", "+")
    need((r.returncode, r.stdout) == (1, f"{FIRST[1] - 1:08x}: 01, not 00\n"), f"the scan rejects ties away from zero: {r.stdout.strip()}", r.stdout)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="e4m3-pack-") as temp:
        verify(Path(temp))
