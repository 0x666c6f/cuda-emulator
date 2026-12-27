"""Finite binary64 cross-check and a private ties-away mutation."""

from fractions import Fraction
from pathlib import Path
import random
import shutil
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SEED = 0xDADD62
SIGN = 1 << 63
INF = 0x7ff0000000000000
ONE = 0x3ff0000000000000


def exact(word):
    return Fraction.from_float(struct.unpack(">d", word.to_bytes(8, "big"))[0])


def expected(op, a, b):
    x, y = exact(a), exact(b)
    value = x + y if op == "+" else x * y
    if not value:
        return (a ^ b) & SIGN if op == "*" else (SIGN if a == b == SIGN else 0)
    try:
        return int.from_bytes(struct.pack(">d", float(value)), "big")
    except OverflowError:
        return INF | (SIGN if value < 0 else 0)


def vectors():
    rng = random.Random(SEED)
    # A halfway sum with an even low word must stay at the lower neighbor.
    yield "+", ONE | (rng.getrandbits(51) << 1), 0x3ca0000000000000
    boundary = [0, 1, 2, 3, (1 << 52) - 1, 1 << 52, ONE - 1, ONE, ONE + 1, INF - 1]
    signed = boundary + [x | SIGN for x in boundary]
    for a in signed:
        for b in signed:
            yield "+", a, b
            yield "*", a, b
    for _ in range(1024):
        a = rng.randrange(INF) | (rng.getrandbits(1) << 63)
        b = rng.randrange(INF) | (rng.getrandbits(1) << 63)
        yield "+", a, b
        yield "*", a, b
        # Probe cancellation, exponent alignment boundaries and product underflow.
        exponent = (a >> 52) & 2047
        field = max(0, exponent - rng.choice([0, 1, 52, 53, 54, 55]))
        yield "+", a, (field << 52) | (b & (SIGN | ((1 << 52) - 1)))
        yield "*", rng.getrandbits(53), (rng.randrange(960, 1025) << 52) | rng.getrandbits(52)


def run(folder):
    cases = [(op, a, b, expected(op, a, b)) for op, a, b in vectors()]
    data = "".join(f"{op} {a:016x} {b:016x} {want:016x}\n" for op, a, b, want in cases)
    core = folder / "emu"
    shutil.copytree(ROOT / "emu", core)
    header = core / "cuda_builtins.h"
    source = header.read_text()
    tie = "tail == half && (kept & 1)"
    if source.count(tie) != 1:
        raise SystemExit("missing unique tie rule")
    exe = folder / "probe"
    flags = ["g++", "-std=c++17", "-O3", "-ffp-contract=fast", "-fno-strict-aliasing",
             "-fno-extern-tls-init", "-U_FORTIFY_SOURCE", f"-I{core}", f"-I{core / 'include'}"]
    for mutant in (True, False):
        header.write_text(source.replace(tie, "tail == half") if mutant else source)
        subprocess.run([*flags, Path(__file__).with_name("check.cpp"), core / "cuda_emu.cpp", "-o", exe], check=True)
        r = subprocess.run([exe, "vectors"], input=data, capture_output=True, text=True, timeout=10)
        if mutant:
            _, a, b, want = cases[0]
            failure = f"{a:016x} + {b:016x} expected {want:016x} got {want + 1:016x}\n"
            if r.returncode != 1 or r.stderr != failure or r.stdout:
                raise SystemExit(f"unexpected mutant result: {r}")
            print(f"seed {SEED:#x}, caught ties-away at vector 0: {failure.strip()}")
        else:
            if r.returncode or r.stderr or r.stdout != f"{len(cases)} words matched\n":
                raise SystemExit(f"unexpected original result: {r}")
            subprocess.run([exe, "edges"], check=True, timeout=10)
            print(r.stdout.strip(), "and edges passed with contraction enabled")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
