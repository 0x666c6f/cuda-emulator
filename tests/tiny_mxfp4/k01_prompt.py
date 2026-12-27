#!/usr/bin/env python3
"""Run Sparkplug's K01 (embedding lookup) on the CPU emulator with the row counts of a prompt of 40 tokens.

  k01_prompt.py SPARKPLUG_ROOT        (a checkout of eff3b1e192c37b7dc3b488ab34ab483c58a8927a, only read)

parity::every_launch_of_a_tiny_generation_meets_its_tolerance_mxfp4 has a prompt of 40 tokens and passes of at
most 8,192 rows. From the engine's source, not from a recorded run: one pass reads 39 rows with `ids`, and the
first decode step takes the last token from the control block. Those two launches are here, each compared on its own.

Then the same with one fault in a copy of the kernel: the last row of the pass takes the ID behind it, which is
the decode step's. The engine stages that ID there for the drafter, so the read is in bounds. Row 38 must then be
the first wrong one, from its first byte, and the only one; the decode step stays right.

Made up: the token IDs and the table. Unknown: the test's own IDs, and the windows after the first decode step,
which depend on the drafts. Not here: the drafter's K01 launches, the MXFP4 experts (K08) and all other kernels,
the engine and the device. K01 reads a BF16 table, so a pass says nothing about MXFP4 arithmetic and does not
stand for the test.

Exit status 0: the kernel matches and the fault shows where predicted. The helpers are those of k01_launches.py.
"""
import hashlib
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import k01_launches as k01  # noqa: E402
from frozen_byte_compare import MATCH, MISMATCH  # noqa: E402

# Read for the row counts, besides those of k01.SOURCES: prefill_pass_rows, the first window, the engine's defaults.
SOURCES = {
    "crates/sparkplug-core/src/state.rs": "45f8039d0644cc4719b739c03b71f64049cd659ced4462205f80b42fe9bc109a",
    "crates/sparkplug-core/src/engine/batch.rs": "c2fc5b6d92ee5857e0474b35cb59a2f3eba7244f9824d294312bcc9b120baeee",
    "crates/sparkplug-core/src/engine/mod.rs": "1ba555c9de0383dad1350c458e080fd80e93a85cf12884ed2e8bc7d2d567da0f",
}
LAUNCHES = {"prefill": 39, "first decode": 1}
# All differ. The two at the boundary are the last and the first row of the table.
TOKENS = [(37 * i + 11) % k01.VOCAB for i in range(38)] + [k01.VOCAB - 1, 0]
FROZEN = {
    "inputs": "ced75792d7ca2d2e95700322aea3bdc853643c294c0577ce6e8639b76b0c7d8e",
    "prefill": "90bd4a21466d000ffff9e5d0beead19996d198f4fe5487bb1c824751f1feedcc",
    "first decode": "ac979be6084a26b11c7cb952915a4ffe1c6504224ea31397d0a6d8d9a485ab61",
    "misread prefill": "4a2f2d6dfe4aa698545572d31bb5515ff14a290d4e0360ae787ef047a16e289f",
}
FAULT = ("(uint64_t)r * p.stride", "(uint64_t)(r + (r + 1u == gridDim.y)) * p.stride")
# Byte 14592 is row 38, offset 0: 38 rows of 384 bytes come before it.
PREDICTED = "384 bytes differ, first at 14592: want 0x74, got 0x34; lengths 14976 and 14976"

# k01's helpers read the shape of the case from their module.
k01.PROMPT, k01.LAUNCHES, k01.FROZEN = len(TOKENS), LAUNCHES, FROZEN
k01.SIZE = 2 * k01.GUARD + max(LAUNCHES.values()) * k01.ROW
k01.token_ids = lambda: TOKENS


def rows(tokens):
    """The definition, from the table's formula and not from the bytes the kernel gets: each row three times."""
    return b"".join(struct.pack("<64H", *((40503 * (64 * t + c) + 4660) % 65536 for c in range(64))) * 3 for t in tokens)


def whole(want, fill):
    """What `k01.capture` must return: after each launch its rows, and `fill` in all other bytes."""
    guard = bytes([fill]) * k01.GUARD
    return b"".join(guard + want[name] + bytes([fill]) * (k01.SIZE - k01.GUARD - len(want[name])) for name in LAUNCHES)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sparkplug = Path(sys.argv[1]).resolve()
    want = {"prefill": rows(TOKENS[:39]), "first decode": rows(TOKENS[39:])}
    misread = dict(want, prefill=rows(TOKENS[:38] + TOKENS[39:]))
    inputs = k01.table() + struct.pack("<40I", *TOKENS) + k01.control_block()
    for name, data in {**want, "inputs": inputs, "misread prefill": misread["prefill"]}.items():
        if hashlib.sha256(data).hexdigest() != FROZEN[name]:
            sys.exit(f"INVALID_CASE: {name} does not have its frozen digest")
    for name, digest in {**k01.SOURCES, **SOURCES}.items():
        if hashlib.sha256((sparkplug / name).read_bytes()).hexdigest() != digest:
            sys.exit(f"INVALID_CASE: {name} is not the pinned one")
    subprocess.run(["sha256sum", "--strict", "--quiet", "-c", k01.ROOT / "adapters/sparkplug/source.sha256"], cwd=sparkplug, check=True)

    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        (folder / "inputs").write_bytes(inputs)
        core = folder / "core.o"
        subprocess.run(["g++", *k01.FLAGS, f"-I{k01.ROOT / 'emu'}", f"-I{k01.ROOT / 'emu/include'}",
                        "-c", k01.ROOT / "emu/cuda_emu.cpp", "-o", core], check=True)

        def run(name, source):
            program = k01.build(folder, name, source, sparkplug, core)
            runs = [k01.capture(program, folder, fill) for fill in k01.FILLS]
            return (*k01.judge(want, runs)[:2], runs)

        status, report, runs = run("k01", sparkplug / k01.KERNEL)
        right = status == MATCH and runs == [whole(want, fill) for fill in k01.FILLS]
        print("K01, launches of 39 and 1 rows: " + ("MATCH" if right else "MISMATCH") + " (output bytes; dispatch NOT_OBSERVED)")
        print("  " + "\n  ".join(report))

        source = folder / "fault.cu"
        source.write_text(k01.broken((sparkplug / k01.KERNEL).read_text(), *FAULT))
        status, report, runs = run("fault", source)
        caught = (status == MISMATCH and runs == [whole(misread, fill) for fill in k01.FILLS]
                  and all(f"prefill: run {r} against expected: {PREDICTED}" in report for r in "AB"))
        print(("caught" if caught else "FALSIFIER_MISSED") + ": last row of the pass takes the ID behind it; predicted row 38, offset 0")
        print("  " + "\n  ".join(report))
        return 0 if right and caught else 1


if __name__ == "__main__":
    sys.exit(main())
