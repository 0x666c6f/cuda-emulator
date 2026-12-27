# SPDX-License-Identifier: Apache-2.0
"""Manual CPU contract check. No kernel and no instruction emulation."""
from fractions import Fraction
import hashlib
from pathlib import Path
import resource
import runpy
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = runpy.run_path(str(HERE.parent / "in_range/check.py"))
SIGN, MIN, INF = 0x80000000, 0x00800000, 0x7f800000


def require(test, reason):
    if not test:
        sys.exit("FAIL " + reason)


def value(bits):
    # Positive finite encodings. Unpack to an exactly representable binary64.
    return Fraction(struct.unpack("<f", struct.pack("<I", bits))[0])


def reference(x):
    sign, a = x & SIGN, x & (SIGN - 1)
    if a > INF:
        return "NaN"
    if a == INF:
        return f"{sign:08x}"
    if a < MIN:
        return f"{sign | INF:08x}"
    target = 1 / value(a)
    lo, hi = 0, INF - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if value(mid) <= target:
            lo = mid
        else:
            hi = mid
    unit = value(hi) - value(lo)
    nearest = min((lo, hi), key=lambda b: (abs(value(b) - target), b % 2))
    # Union of two readings, followed by sign-preserving output FTZ.
    raw = {b for b in range(lo - 3, hi + 4)
           if abs(value(b) - target) <= unit or abs(b - nearest) <= 1}
    return " ".join(f"{sign | b:08x}" for b in sorted({b if b >= MIN else 0 for b in raw}))


def inputs():
    samples = {0, 1, MIN // 2, MIN - 1, MIN, MIN + 1, INF - 1, INF, INF + 1, INF + 0x400000, INF + 0x7fffff}
    samples.update(range(0x7e800000 - 8, 0x7e800000 + 9))
    # Check each normal exponent with a power, an interior point and the upper neighbour.
    for e in range(1, 255):
        samples.update((e << 23) | m for m in (0, 0x345678, 0x7fffff))
    return sorted(b | sign for b in samples for sign in (0, SIGN))


def check(exe):
    cases = inputs()
    data = "".join(f"{u:08x}\n" for u in cases).encode()
    expected = [reference(x) for x in cases]
    result = subprocess.run([exe], input=data, capture_output=True, timeout=10)
    lines = result.stdout.decode().splitlines()
    require(result.returncode == 0 and not result.stderr and len(lines) == len(cases), "incomplete envelope trace")
    for x, got, want in zip(cases, lines, expected):
        require(got == want, f"{x:08x}: {got} vs {want}")
    print(len(cases), "signed cases, input and envelope SHA256",
          hashlib.sha256(data).hexdigest(), hashlib.sha256(result.stdout).hexdigest())
    table = dict(zip(cases, lines))
    for sign in (0, SIGN):
        for a in (0, 1, MIN - 1, MIN, 0x7e7fffff, 0x7e800000, 0x7e800001, 0x7e800002, INF - 1, INF, INF + 1, INF + 0x400000):
            print(f"{sign | a:08x}", table[sign | a])
    faults = {0x80000000: "7f800000", 0x007fffff: "7e800001", 0x7e800000: "00800000",
              0x7e800001: "007fffff 00800000", 0xff7fffff: "00000000", 0x7fc00000: "7fc00000"}
    for x, bad in faults.items():
        require(bad != table[x], f"missed altered envelope at {x:08x}")
    print("detected", len(faults), "altered reports (including a spurious NaN bit guarantee)")
    for x in (0x80000001, 0x3f800000, 0x7e800001, 0x7f800000):
        stop = subprocess.run([exe, "trap"], input=f"{x:08x}\n".encode(), capture_output=True, timeout=10)
        require(stop.returncode == -signal.SIGABRT and not stop.stdout and
                stop.stderr.startswith(b"cuda_emu: an instruction the emulator does not have"), f"unexpected trap {x:08x}")
    print("4 unchanged adapter refusals, no numeric result")


def valid(data, digest):
    return hashlib.sha256(data).hexdigest() == digest


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python3 -IB tests/rcp_ftz/check.py SPARKPLUG_GIT_REPOSITORY")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix="rcp-ftz-") as tmp:
        crate = Path(tmp) / "crate"
        for path, (blob, digest) in PARENT["PINS"].items():
            data = subprocess.check_output(["git", "--no-replace-objects", "-C", sys.argv[1], "cat-file", "blob", blob], timeout=15)
            require(valid(data, digest) and not valid(data + b" ", digest), "source pin " + path)
            (crate / path).parent.mkdir(parents=True, exist_ok=True)
            (crate / path).write_bytes(data)
        print("verified source pins and rejected one-byte drift", len(PARENT["PINS"]))
        includes = [PARENT["ADAPTER"], crate / "kernels", crate / "include", ROOT / "emu/include", ROOT / "emu"]
        exe = Path(tmp) / "envelope"
        subprocess.run(["g++", *PARENT["FLAGS"], *[f"-I{p}" for p in includes], HERE / "envelope.cpp",
                        ROOT / "emu/api.cpp", ROOT / "emu/cuda_emu.cpp", "-o", exe], timeout=90, check=True)
        check(exe)


if __name__ == "__main__":
    main()
