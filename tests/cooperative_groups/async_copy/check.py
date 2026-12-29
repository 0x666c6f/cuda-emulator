# SPDX-License-Identifier: Apache-2.0
"""Check all reporting lanes and classify intentionally injected faults."""
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys

RECORD = struct.Struct("<10I")
LEADERS = {0: 64, 64 + 24: 8, 128 + 3: 0x84210428.bit_count(), 192 + 31: 1, 256 + 32: 32}


RECORD_BYTES = 320 * RECORD.size
SLOT_BYTES = 640
SIZES = (16, 80, 560)
TRACE_BYTES = 5 * 4 * 3 * SLOT_BYTES
SHA256 = "0e04f5ee080a90ebd60b1fa602bb2c4afc9154541154b6cb81a29e84bf32710f"


def verify(raw, fault):
    if len(raw) != RECORD_BYTES + TRACE_BYTES:
        raise ValueError(f"wrong record count: {len(raw)} bytes")
    for thread, row in enumerate(RECORD.iter_unpack(raw[:RECORD_BYTES])):
        members = LEADERS.get(thread)
        if members is None:
            expected = (0,) * 10
        else:
            early = {"none": (0, 0, 0, 0), "submit": (656, 640, 560, 0),
                     "wait": (0, 640, 560, 0)}[fault]
            expected = (1, members, 0, 0, 0, 0, *early)
        if row != expected:
            raise ValueError(f"{fault}, thread {thread}: received {row}, expected {expected}")


def check_trace(raw):
    trace = raw[RECORD_BYTES:]
    guard_count = 0
    payload_count = 0
    for b in range(5):
        for stage in range(4):
            for batch, length in enumerate(SIZES):
                start = ((b * 4 + stage) * 3 + batch) * SLOT_BYTES
                for offset, value in enumerate(trace[start:start + SLOT_BYTES]):
                    if not 16 <= offset < 16 + length:
                        expected = 0x5b
                        guard_count += 1
                    elif batch <= stage:
                        source_batch = 1 if stage == 3 and batch == 0 else batch
                        expected = 1 + (13 * (offset - 16) + 39 * source_batch + 53 * b) % 80
                        payload_count += 1
                    else:
                        expected = 0
                    if value != expected:
                        raise ValueError(f"block {b}, snapshot {stage}, batch {batch}, offset {offset}: "
                                         f"got {value:#04x}, expected {expected:#04x}")
    return guard_count, payload_count


def main(normal, eager_submit, eager_wait):
    golden = Path(__file__).with_name("async-copy-gb10.bin").read_bytes()
    if hashlib.sha256(golden).hexdigest() != SHA256:
        raise ValueError("GB10 capture digest mismatch")
    verify(golden, "none")
    guards, payload = check_trace(golden)
    print(f"GB10: {guards:,} guard bytes and {payload:,} completed payload bytes passed")
    damaged = bytearray(golden)
    damaged[RECORD_BYTES] ^= 1
    try:
        check_trace(damaged)
    except ValueError as exc:
        if str(exc) != "block 0, snapshot 0, batch 0, offset 0: got 0x5a, expected 0x5b":
            raise
        print("Deliberately corrupted guard byte detected")
    else:
        raise ValueError("corrupted guard passed")
    for order in ("ascending", "descending", "seeded:17"):
        env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)

        def run(exe):
            return subprocess.check_output([exe], env=env, timeout=30)

        raw = run(normal)
        verify(raw, "none")
        check_trace(raw)
        if raw != golden:
            raise ValueError(f"{order}: raw records differ from GB10")
        for exe, fault, first_early in ((eager_submit, "submit", 656), (eager_wait, "wait", 0)):
            corrupt = run(exe)
            verify(corrupt, fault)
            try:
                verify(corrupt, "none")
            except ValueError as exc:
                diagnostic = f"none, thread 0: received (1, 64, 0, 0, 0, 0, {first_early}, 640, 560, 0)"
                if not str(exc).startswith(diagnostic):
                    raise
            else:
                raise ValueError(f"{order}: early {fault} completion passed")
        print(f"{order}: all {len(raw):,} bytes matched GB10, both eager controls detected")


if __name__ == "__main__":
    main(*sys.argv[1:])
