# SPDX-License-Identifier: Apache-2.0
"""rcp_in_range and sqrt_in_range of Sparkplug's common.cuh, by themselves: their approximate instruction has several results the
PTX ISA allows, and they answer only where all of them lead to the same bits (in_range.h). Anywhere else they must stop.

    python3 tests/in_range/check.py SPARKPLUG_GIT_REPOSITORY

No kernel is compiled or launched. Exit 0: the answers, the stops and the faults all behave as README.md says. Exit 1: anything else."""

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, getcontext
import hashlib
import math
import os
from pathlib import Path
import random
import re
import signal
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ADAPTER = ROOT / "adapters/sparkplug"
FLAGS = "-std=c++17 -O1 -w -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off".split()
# common.cuh and what it includes. Blob and SHA-256 at Sparkplug daa208b9142bcdd594e85aae89a371ba24d63e94.
PINS = {
    "kernels/common.cuh": ("2c79fd93b7a66a3aaa7be7acba1f725ba1280df0", "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0"),
    "kernels/spk_l2hint.cuh": ("6953fb429aea760860ea70a050d0a502f9552d68", "4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35"),
    "include/sparkplug_cuda.h": ("53dc3b5d568a7fd207349b98ce138fe1fef57589", "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e"),
    "shim/rt_internal.h": ("d36ad93ab79e1cc88b83ddbee270dc4be5f8d1f0", "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02"),
}
getcontext().prec = 200  # a float of the range has at most 110 digits
C, OP = "kernels/common.cuh", "in_range.h"
# Where the ISA leaves the helpers more than one answer, as significands: y in [1, 2) and y in [1, 4).
OPEN_RCP = """3f869913 3f87cc45 3f8efa43 3f909909 3f986799 3f9beaaf 3fa0ddd1 3fa24cf7 3fa6449f 3faaaaac 3fab8be1 3fad1367 3fb84a93
3fc23dc3 3fd0ac19 3fd0dd0d 3fd25d25 3fd43d43 3fdc23dd 3fde86a9 3fe05475 3fe1368b 3fe25473 3fec7ec7 3fee4bc5 3ff00ff1 3ff02a3b
3ff0ff0f 3ffc3237 3ffe01ff 3ffffffd 3fffffff""".split()
OPEN_SQRT = ["3ffc114a", "406e9372"]
HAS_NOT = "an instruction the emulator does not have"
RANGE, LEFT = "{}_in_range outside its range", "{}_in_range where the ISA leaves more than one answer"


def need(ok, what, detail=""):
    if not ok:
        sys.exit(f"FAIL {what}\n{detail}".rstrip())
    print("ok", what, flush=True)


def helpers(text):
    """The two helpers as common.cuh has them, with the approximate instruction's result taken from in_range.h."""
    out = []
    for name, ptx in ("rcp_in_range", "rcp"), ("sqrt_in_range", "rsqrt"):
        found = re.findall(rf"^__device__ __forceinline__ float {name}\(float \w\) \{{.*?\}}$", text, re.S | re.M)
        statement = f'asm("{ptx}.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));'
        if len(found) != 1 or found[0].count("asm") != 1 or found[0].count(statement) != 1:
            sys.exit(f"FAIL {C}: {name} is not as expected")
        out.append(found[0].replace(statement, "r = approx();"))
    return "namespace source {\n" + "\n".join(out) + "\n}\n"


def build(files, where):
    """The program from copies of the sources: these files of Sparkplug, and in_range.h and op.cpp."""
    crate = where / "crate"
    for path, data in files.items():
        at = where / path if path in (OP, "op.cpp") else crate / path
        at.parent.mkdir(parents=True, exist_ok=True)
        at.write_bytes(data)
    (where / "in_range_source.h").write_text(helpers(files[C].decode()))
    includes = [f"-I{p}" for p in (ADAPTER, crate / "kernels", crate / "include", ROOT / "emu/include", ROOT / "emu")]
    core = ROOT / "emu/api.cpp", ROOT / "emu/cuda_emu.cpp"
    built = subprocess.run([str(a) for a in ("g++", *FLAGS, *includes, where / "op.cpp", *core, "-o", where / "op")],
                           capture_output=True, text=True, timeout=600, env={**os.environ, "LC_ALL": "C"})
    return f"FAIL it does not build: {built.stderr}" if built.returncode else None


def allowed(name, u):
    """The definition, in decimal numbers: all floats the ISA lets the instruction give for the float with bits u."""
    y = Decimal(struct.unpack("<f", struct.pack("<I", u))[0])
    exact = 1 / y if name == "rcp" else 1 / y.sqrt()
    near = struct.unpack("<I", struct.pack("<f", float(exact)))[0]
    value = lambda b: Decimal(struct.unpack("<f", struct.pack("<I", b))[0])
    if name == "rsqrt":
        return [b for b in range(near - 8, near + 9) if abs(value(b) / exact - 1) ** 10 <= Decimal(2) ** -229]
    nearest = min(range(near - 1, near + 2), key=lambda b: abs(value(b) - exact))
    ulp = Decimal(2) ** (math.frexp(float(abs(exact)))[1] - 24)
    return [b for b in range(near - 4, near + 5) if abs(b - nearest) <= 1 or abs(value(b) - exact) <= ulp]


def run(program, *args, text=""):
    result = subprocess.run([str(program), *args], input=text, capture_output=True, text=True, timeout=300)
    return result.returncode, result.stdout, result.stderr


def stops(result, message):
    code, out, err = result
    return code == -signal.SIGABRT and not out and err.startswith(f"cuda_emu: {message}")


def operation(op):
    code, out, err = run(op, "scan")
    lines = [line.split() for line in out.splitlines()]
    want = [["rcp", "3", "4", str(len(OPEN_RCP)), *OPEN_RCP], ["sqrt", "2", "5", str(len(OPEN_SQRT)), *OPEN_SQRT]]
    if code or lines[:2] != want or len(lines) != 3 or lines[2][0] != "scaled":
        return "; ".join(" ".join(line[:4]) for line in lines[:3]) + err[:300]
    return None


def edges(op):
    """The sets of allowed results against the definition, and every single call that has to answer or to stop."""
    rng, ask = random.Random(1), []
    for name, open_ones in ("rcp", OPEN_RCP), ("rsqrt", OPEN_SQRT):
        some = [int(b, 16) + d for b in open_ones for d in (-1, 0, 1)]
        some += [(e << 23) + m for e in (67, 68, 126, 127, 128, 129, 226) for m in (0, 1, 2, 0x7FFFFE, 0x7FFFFF)] + [227 << 23]
        some += [(rng.randint(67, 226) << 23) + rng.getrandbits(23) for _ in range(2000)]
        ask += [(name, u) for u in some]
    code, out, _ = run(op, "allowed", text="".join(f"{name} {u:08x}\n" for name, u in ask))
    got = [[int(b, 16) for b in line.split()] for line in out.splitlines()]
    bad = [f"{name} {u:08x}" for (name, u), g in zip(ask, got) if g != allowed(name, u)]
    need(not code and len(got) == len(ask) and not bad, f"the results allowed for {len(ask)} floats are those of the definition", str(bad[:5]))
    outside = {"+0": 0, "-0": 1 << 31, "the least subnormal": 1, "the largest subnormal": 0x7FFFFF, "the least normal": 0x800000,
               "just under 2^-60": 0x217FFFFF, "just over 2^100": 0x71800001, "infinity": 0x7F800000, "-infinity": 0xFF800000, "NaN": 0x7FC00000}
    for what, u in outside.items():
        need(stops(run(op, "rcp", f"{u:x}"), RANGE.format("rcp")) and stops(run(op, "sqrt", f"{u:x}"), RANGE.format("sqrt")), f"rcp and sqrt stop: {what}")
    need(stops(run(op, "sqrt", "bf800000"), RANGE.format("sqrt")), "sqrt stops: -1")
    for name, open_ones, more in ("rcp", OPEN_RCP, (0, 1 << 31, 90 << 23, -50 << 23)), ("sqrt", OPEN_SQRT, (0, 90 << 23, -50 << 23)):
        bad = [b for b in open_ones for m in more if not stops(run(op, name, f"{int(b, 16) + m:x}"), LEFT.format(name))]
        need(not bad, f"{name} stops at each of the {len(open_ones)} open significands, scaled too", str(bad))
    for name, u, want in ("rcp", 0x21800000, 0x5D800000), ("rcp", 0x71800000, 0x0D800000), ("rcp", 0xC0400000, 0xBEAAAAAB), \
                         ("rcp", 0x3FFFFFFE, 0x3F000001), ("sqrt", 0x21800000, 0x30800000), ("sqrt", 0x71800000, 0x58800000), \
                         ("sqrt", 0x40000000, 0x3FB504F3), ("sqrt", 0x3F7FFFFF, 0x3F7FFFFF):
        need(run(op, name, f"{u:x}") == (0, f"{want:08x}\n", ""), f"{name} of {u:08x} is {want:08x}")
    for name in "raw-rcp", "raw-sqrt":
        need(stops(run(op, name, "3f800000"), HAS_NOT), f"still an instruction the emulator does not have: {name}")


# Faults in the operation or in a helper: the scan of all significands must find them.
FAULTS = {
    "rcp_in_range without its correction": (C, "return __fmaf_rn(r, __fmaf_rn(-y, r, 1.0f), r);", "return r;"),
    "sqrt_in_range without its correction": (C, "return __fmaf_rn(__fmaf_rn(-s, s, y), __fmul_rn(0.5f, r), s);", "return s;"),
    "sqrt_in_range with half the correction": (C, "__fmul_rn(0.5f, r)", "__fmul_rn(0.25f, r)"),
    "rcp_in_range with a residual that rounds": (C, "__fmaf_rn(-y, r, 1.0f)", "__fadd_rn(1.0f, -__fmul_rn(y, r))"),
    "only the nearest reciprocal allowed": (OP, "u = nearest - below; u <= nearest + 1u;", "u = nearest; u <= nearest;"),
    "no reciprocal above the nearest": (OP, "u <= nearest + 1u;", "u <= nearest;"),
    "a tighter bound for the root": (OP, "E = 147303423051ull;", "E = 137438953472ull;"),
    "the first answer taken without the others": (OP, "same = same && bits(z) == bits(*answer);", ""),
}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    files = {name: (HERE / name).read_bytes() for name in (OP, "op.cpp")}
    for path, (blob, digest) in PINS.items():
        result = subprocess.run(["git", "--no-replace-objects", "-C", sys.argv[1], "cat-file", "blob", blob], capture_output=True, timeout=30)
        if result.returncode or hashlib.sha256(result.stdout).hexdigest() != digest:
            sys.exit(f"FAIL {path}: the repository does not have the pinned blob {blob}")
        files[path] = result.stdout
    print(f"ok {len(PINS)} pinned files, unchanged")
    with tempfile.TemporaryDirectory(prefix="in-range-") as temp:
        wrong = build(files, Path(temp) / "good")
        need(not wrong, "the operation builds and links", wrong)
        op = Path(temp) / "good/op"
        wrong = operation(op)
        need(not wrong, f"all significands: rcp_in_range has one answer, the correctly rounded one, but for {len(OPEN_RCP)} of 2^23; "
             f"sqrt_in_range but for {len(OPEN_SQRT)} of 2^24. The instructions themselves never have one: 3 to 4 results and 2 to 5", wrong)
        edges(op)

        def broken(item):
            i, (name, (path, old, new)) = item
            text = files[path].decode()
            if text.count(old) != 1:
                return name, f"FAIL {path} has {text.count(old)} places for: {old}"
            where = Path(temp) / f"fault{i}"
            return name, build({**files, path: text.replace(old, new).encode()}, where) or operation(where / "op") or "FAIL not found"

        with ThreadPoolExecutor(4) as pool:
            for name, found in pool.map(broken, enumerate(FAULTS.items())):
                need(not found.startswith("FAIL"), f"found: {name} ({found[:110]})", found)
    print("rcp_in_range and sqrt_in_range alone. No kernel ran. No device parity and no production coverage.")


if __name__ == "__main__":
    main()
