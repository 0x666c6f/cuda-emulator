"""Independent subtraction oracle, opt-in checks and a seeded alignment fault."""

from fractions import Fraction
from pathlib import Path
import random
import shutil
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SEED = 0xD5B62
SIGN = 1 << 63
INF = 0x7ff0000000000000
ONE = 0x3ff0000000000000


def exact(word):
    return Fraction.from_float(struct.unpack(">d", word.to_bytes(8, "big"))[0])


def expected(a, b):
    value = exact(a) - exact(b)
    if not value:
        return SIGN if a == SIGN and b == 0 else 0
    try:
        return int.from_bytes(struct.pack(">d", float(value)), "big")
    except OverflowError:
        return INF | (SIGN if value < 0 else 0)


def vectors():
    rng = random.Random(SEED)
    # A gap of 54 is still relevant just below a power of two.
    yield ONE, 0x3c90000000000000 | rng.getrandbits(52) | 1
    boundary = [0, 1, 2, 3, (1 << 52) - 1, 1 << 52, ONE - 1, ONE, ONE + 1, INF - 1]
    signed = boundary + [x | SIGN for x in boundary]
    for a in signed:
        for b in signed:
            yield a, b
    for _ in range(1024):
        a = rng.randrange(INF) | (rng.getrandbits(1) << 63)
        b = rng.randrange(INF) | (rng.getrandbits(1) << 63)
        yield a, b
        yield a, a ^ 1
        exponent = (a >> 52) & 2047
        field = max(0, exponent - rng.choice([0, 1, 52, 53, 54, 55]))
        yield a, (field << 52) | (b & (SIGN | ((1 << 52) - 1)))


def scope(flags):
    for label, enable, code, ok in [
        ("disabled", False, "double f(double x) { return __dsub_rn(x, x); }", False),
        ("local", False, "static inline double __dsub_rn(double x, double y) { return x - y; }", True),
        ("enabled", True, "double (*p)(double, double) = &__dsub_rn;", True),
        ("no-add", True, "double f(double x) { return __dadd_rn(x, x); }", False),
        ("no-mul", True, "double f(double x) { return __dmul_rn(x, x); }", False),
    ]:
        source = "#define SPARKPLUG_EMU_ENABLE_DSUB_RN\n" if enable else ""
        source += '#include "cuda_builtins.h"\n' + code + "\n"
        r = subprocess.run([*flags, "-fsyntax-only", "-x", "c++", "-"], input=source, capture_output=True, text=True)
        name = {"no-add": "__dadd_rn", "no-mul": "__dmul_rn"}.get(label, "__dsub_rn")
        if r.returncode != int(not ok) or (not ok and ("error:" not in r.stderr or name not in r.stderr)):
            raise SystemExit(f"{label}: {r}")
        print(label, "passed")


def run(folder):
    cases = [(a, b, expected(a, b)) for a, b in vectors()]
    data = "".join(f"{a:016x} {b:016x} {want:016x}\n" for a, b, want in cases)
    core = folder / "emu"
    shutil.copytree(ROOT / "emu", core)
    header = core / "cuda_builtins.h"
    source = header.read_text()
    marker = "if (gap > 54) return emu::bits<double>(a);"
    if source.count(marker) != 1:
        raise SystemExit("missing unique subtraction gap rule")
    exe = folder / "probe"
    flags = ["g++", "-std=c++17", "-O3", "-ffp-contract=fast", "-fno-strict-aliasing",
             "-fno-extern-tls-init", "-U_FORTIFY_SOURCE", f"-I{core}", f"-I{core / 'include'}"]
    scope(flags)
    for mutant in (True, False):
        header.write_text(source.replace(marker, marker.replace("> 54", ">= 54")) if mutant else source)
        subprocess.run([*flags, Path(__file__).with_name("check.cpp"), core / "cuda_emu.cpp", "-o", exe], check=True)
        r = subprocess.run([exe, "vectors"], input=data, capture_output=True, text=True, timeout=10)
        if mutant:
            a, b, want = cases[0]
            failure = f"{a:016x} - {b:016x} expected {want:016x} got {ONE:016x}\n"
            if r.returncode != 1 or r.stderr != failure or r.stdout:
                raise SystemExit(f"unexpected mutant result: {r}")
            print(f"seed {SEED:#x}, caught gap mutation at vector 0: {failure.strip()}")
        else:
            if r.returncode or r.stderr or r.stdout != f"{len(cases)} words matched\n":
                raise SystemExit(f"unexpected original result: {r}")
            subprocess.run([exe, "edges"], check=True, timeout=10)
            print(r.stdout.strip(), "and edges passed with contraction enabled")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
