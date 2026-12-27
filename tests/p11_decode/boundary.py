# SPDX-License-Identifier: Apache-2.0
"""Isolated P11 address and corrected-norm checks. Never launches k_gdp_prep_scan."""

from fractions import Fraction as Q
import hashlib
from pathlib import Path
import runpy
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
p11 = runpy.run_path(str(HERE / "check.py"))
ops = p11["fixture"]("in_range")
k10, need = p11["k10"], p11["need"]


def value(bits):
    return Q(struct.unpack("<f", struct.pack("<I", bits))[0])


def nearest(x, *, root=False):
    """Integer search and exact midpoint test. For a root, compare squares with x."""
    if x < 0 and not root:
        return nearest(-x) | 0x80000000
    power = 2 if root else 1
    lo, hi = 0, 0x7f7fffff
    if not 0 <= x < value(hi) ** power:
        raise ValueError("outside the oracle")
    while hi - lo > 1:
        m = (lo + hi) // 2
        if value(m) ** power <= x:
            lo = m
        else:
            hi = m
    mid = ((value(lo) + value(hi)) / 2) ** power
    return hi if x > mid or (x == mid and lo % 2) else lo


def corrected(y, root):
    """Return all corrected bit patterns for a positive normal input in this test."""
    rn = lambda x: value(nearest(x))
    center = nearest(1 / y, root=root)
    # Strictly bracket 2^-22.9. Refuse even a boundary uncertainty.
    low, high = (Q(n, 2**60) for n in (147303423050, 147303423051))
    if not low**10 < Q(1, 2**229) < high**10:
        raise ValueError("invalid error interval")

    def allowed(i):
        r = value(i)
        if not root:
            unit = value(center + 1) - value(center)
            return abs(i - center) <= 1 or abs(r - 1 / y) <= unit
        z = y * r * r
        if (1 - low)**2 <= z <= (1 + low)**2:
            return True
        if (1 - high)**2 <= z <= (1 + high)**2:
            raise ValueError("indeterminate seed")
        return False

    # These intervals are contiguous. Walk to the first excluded value on each side.
    answers = set()
    for step in (1, -1):
        i = center
        while allowed(i):
            r = value(i)
            if root:
                s = rn(y * r)
                answers.add(nearest(s + rn(y - s * s) * rn(r / 2)))
            else:
                answers.add(nearest(r + r * rn(1 - y * r)))
            i += step
    if not answers:
        raise ValueError("empty seed set")
    return answers


def norm(u):
    roots = corrected(value(u), True)
    if len(roots) != 1:
        return "sqrt", roots
    s, = roots
    answers = corrected(value(s), False)
    if len(answers) != 1:
        return "rcp", answers
    if s != nearest(value(u), root=True) or answers != {nearest(1 / value(s))}:
        raise ValueError("disagreement with direct rounding")
    return "bits", answers


def events(rows, start):
    """Enumerate by row and tensor segment, independent of the per-lane loop."""
    heads, keys, values, updates, _ = p11["SHAPE"]
    for row in range(rows):
        # ahead(0) requests up to 16 even if the first chunk ends earlier.
        groups = [0] if row < 16 else []
        chunk = ((start % 16) + row) // 16
        if chunk:
            groups.append(chunk)
        for c in groups:
            lane = 4 * ((row + (start if c else 0)) % 8)
            for h in range(heads):
                for stripe in range(0, values, 32):
                    for role in range(updates + 1):
                        index = h * updates + role - 1
                        qk = h if not role else heads + index
                        vo = heads * updates + h if not role else index
                        token = row * p11["WIDTH"]
                        cols = [keys * qk, keys * qk + keys // 2, heads * (updates + 1) * keys + values * vo + stripe]
                        for part, col in enumerate(cols):
                            yield h, stripe, role + 4, lane + part, c, (token + col) * 2
                    yield h, stripe, 4, lane + 3, c, (h * rows + row) * p11["RECORD"] * 4


def build(repo, folder):
    crate = folder / "sources"
    k10.materialize(repo, crate)
    text = (crate / p11["K10"]).read_text()
    # Line ranges of the hash-pinned k10_prefill.cu. Keep only the address arithmetic and calls.
    lines = text.splitlines(keepends=True)
    ahead = "".join(lines[i - 1] for i in [558, 560, 561, 562, 566, 567, 568, *range(580, 591), 592, 595])
    need(ahead.count(k10.PREFETCH) == 1 and text.count(k10.RINV) == 1, "unique PTX hint and norm site")
    (folder / "ahead.inc").write_text(ahead.replace(k10.PREFETCH, "hint(line, c, k);") + "}\n")
    (folder / "norm.inc").write_text(k10.RINV + "\n")
    files = {path: (crate / path).read_bytes() for path in ops.PINS}
    files[ops.OP] = (ops.HERE / ops.OP).read_bytes()
    files["op.cpp"] = (HERE / "boundary.cpp").read_bytes()
    error = ops.build(files, folder)
    need(not error, "built isolated address and corrected-norm fragments", error or "")
    return folder / "op"


def check(op):
    def run(*args):
        return subprocess.run([op, *map(str, args)], capture_output=True, timeout=20)

    def refusal(arg, reason):
        result = run(arg)
        need(result.returncode == -signal.SIGABRT and not result.stdout and
             result.stderr.startswith(("cuda_emu: " + reason).encode()), f"refused {arg} at {reason}", repr(result.stderr))

    for i, (rows, start, _) in enumerate(p11["CASES"]):
        expected = sorted(events(rows, start))
        data = run(rows, start, 0)
        need(data.returncode == 0 and not data.stderr and sorted(struct.iter_unpack("<6I", data.stdout)) == expected,
             f"case {i}: {len(expected)} checked hints, trace SHA256 {hashlib.sha256(data.stdout).hexdigest()}")
        if i == 0:
            bad = run(rows, start, 1)
            need(bad.returncode == 0 and len(bad.stdout) == len(data.stdout) and
                 sorted(struct.iter_unpack("<6I", bad.stdout)) != expected, "detected repeated first half")
    refusal("!", "invalid P11 prefetch")
    stops = {0x3ffc114a: "sqrt", 0x406e9372: "sqrt", 0x407ffffe: "rcp"}
    for u in (0x358637bd, 0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x71800000, *stops):
        kind, answers = norm(u)
        arg = f"{u:08x}"
        if kind != stops.get(u, "bits"):
            sys.exit(f"FAIL unexpected oracle decision for {arg}")
        if kind != "bits":
            print(arg, kind, "has alternatives", sorted(map(hex, answers)))
            refusal(arg, kind + "_in_range where the ISA leaves more than one answer")
        else:
            answer, = answers
            got = run(arg)
            need(got.returncode == 0 and not got.stderr and got.stdout == f"{answer:08x}\n".encode(),
                 f"{arg} corrected inverse norm {answer:08x}")
            if u == 0x358637bd:
                direct = nearest(1 / value(u), root=True)
                need(answer != direct, f"single rounding would give {direct:08x}")
    for arg in ("00000000", "71800001", "7f800000", "7fc00000", "bf800000"):
        refusal(arg, "sqrt_in_range outside its range")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.byteorder != "little":
        sys.exit("Requires little-endian host and Sparkplug repository argument")
    # An error of two subnormal steps disappears only in case 6 with frozen answers.
    one, three, four = (struct.pack("<I", n) for n in (1, 3, 4))
    state = p11["final_state"]
    need(state(6, three, one, True) == (2, 0) and state(6, four, one, True) == (3, 3)
         and all(state(i, three, one, True) == (2, 2) for i in range(6))
         and state(6, three, one, False) == (2, 2) and p11["rel"](three, one) == 2,
         "allowance limited to the frozen final state of case 6 and at most 2.5 steps")
    with tempfile.TemporaryDirectory(prefix="p11-boundary-") as tmp:
        check(build(sys.argv[1], Path(tmp)))
