# SPDX-License-Identifier: Apache-2.0
"""Reconstruct groups from launch inputs, never from reported ranks or winners."""
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys

WORD = 0xffffffff
RECORD = struct.Struct("<24I")
WIDTHS = (1, 2, 4, 8, 16, 32)
DENSE = 2 * len(WIDTHS) * 64
ORDERS = ("ascending", "descending", "seeded:17")


def make_masks():
    # The first mask has no lane zero and enough members for the fault probes.
    masks = dict.fromkeys((0x80400284, 0xaaaaaaaa, 0x55555555, 0x80000001, 0x60006000))
    for lane in range(32):
        masks[1 << lane] = None
        masks[WORD ^ (1 << lane)] = None
        masks[WORD >> lane] = None
        masks[(WORD << lane) & WORD] = None
    state = 17
    while len(masks) < 192:
        state = (state * 1664525 + 1013904223) & WORD
        if state:
            masks[state] = None
    return tuple(masks)


MASKS = make_masks()
HERE = Path(__file__).resolve().parent
INPUT = (HERE / "invoke-masks.bin").read_bytes()
CAPTURE_SHA = "49433fbd3657e3059e11ed6cc62e7b7ed75361c47fc9db2aa518fa244c5558b8"
if INPUT != struct.pack("<192I", *MASKS):
    raise ValueError("GB10 mask file disagrees with the 192 test masks")


def groups():
    for b, width in enumerate(WIDTHS * 2):
        for start in range(b * 64, (b + 1) * 64, width):
            yield f"block {b} tile {start % 64 // width} width {width}", tuple(range(start, start + width))
    for i, mask in enumerate(MASKS):
        yield f"mask {i} {mask:#010x}", tuple(DENSE + 32 * i + t for t in range(32) if mask & (1 << t))


GROUPS = tuple(groups())
SLOTS = DENSE + len(MASKS) * 32
ACTIVE = {t for _, members in GROUPS for t in members}
INACTIVE = set(range(SLOTS)) - ACTIVE


def packet(tag):
    key = tag * 0x9e3779b9 & WORD
    return (tag, key, key ^ WORD, 0x80000000, 1, 0xff800000, 0xffc00000 | tag, key ^ 0xa5a5a5a5)


def verify(rows):
    for t in INACTIVE:
        if any(rows[t]):
            raise ValueError(f"inactive thread {t} modified its record")
    elections = []
    for name, members in GROUPS:
        def winner(field, op):
            calls = sum(rows[t][field] for t in members)
            if calls != 1:
                raise ValueError(f"{name} {op} calls={calls}")
            return next(t for t in members if rows[t][field])

        one = winner(2, "invoke_one")
        scalar = winner(4, "float broadcast")
        wide = winner(7, "packet broadcast")
        elections.append((one, scalar, wide))
        for rank, t in enumerate(members):
            row = rows[t]
            where = f"{name} rank {rank}"
            if row[:2] != (rank, len(members)):
                raise ValueError(f"{where} reported rank and size {row[:2]}")
            if row[3] != ((t + 1) ^ 0x5a5a1234 if t == one else 0):
                raise ValueError(f"{where} wrong invoke_one side effect")
            if row[5] != ((t + 1) | 0x7fc00000 if t == scalar else 0):
                raise ValueError(f"{where} wrong float source")
            if row[8:16] != (packet(t + 1) if t == wide else (0,) * 8):
                raise ValueError(f"{where} wrong packet source")
            # No floating point arithmetic, tolerances or NaN normalization.
            diff = row[6] ^ rows[scalar][5]
            if diff:
                raise ValueError(f"{where} float broadcast xor={diff:#010x}")
            for j, (got, want) in enumerate(zip(row[16:], rows[wide][8:16])):
                if got != want:
                    raise ValueError(f"{where} packet word {j} xor={got ^ want:#010x}")
    return elections


def unpack(raw):
    if len(raw) != SLOTS * RECORD.size:
        raise ValueError(f"unexpected record stream size {len(raw)}")
    rows = tuple(RECORD.iter_unpack(raw))
    return rows, verify(rows)


def compare(label, capture, replay):
    # Both traces have already passed the independent per-sender checks.
    # An election can differ for one call while matching for the other two.
    gpu, elected = capture
    cpu, actual = replay
    direct = 0
    changes = [0, 0, 0]
    for (name, members), expected, got in zip(GROUPS, elected, actual):
        for op in range(3):
            changes[op] += got[op] != expected[op]
        for t in members:
            if cpu[t][:2] != gpu[t][:2]:
                raise ValueError(f"{name} group metadata differs at thread {t}")
            if got[0] == expected[0] and cpu[t][2:4] != gpu[t][2:4]:
                raise ValueError(f"{name} invoke_one differs at thread {t}")
            if got[1] == expected[1]:
                if cpu[t][4:7] != gpu[t][4:7]:
                    raise ValueError(f"{name} float differs at thread {t}")
                direct += 1
            if got[2] == expected[2]:
                if cpu[t][7:] != gpu[t][7:]:
                    raise ValueError(f"{name} packet differs at thread {t}")
                direct += 8
    print(f"{label} passed, {direct} words identical to GB10 for matching senders, "
          f"{9*len(ACTIVE) - direct} verified from alternate senders, election changes {changes}")


def run(exe, order, fault=0):
    env = dict(os.environ, CUDA_EMU_BLOCK_ORDER=order, CUDA_EMU_WARP_ORDER=order)
    raw = subprocess.check_output([exe, str(fault)], env=env, input=INPUT, timeout=30)
    return unpack(raw)


def main(exe, alternate):
    print(f"{len(GROUPS)} groups ({len(GROUPS)-len(MASKS)} tiles, {len(MASKS)} coalesced), "
          f"{len(ACTIVE)} participants, {len(INACTIVE)} inactive, {len(ACTIVE)*9} broadcast words per sweep")
    raw = (HERE / "invoke-gb10.bin").read_bytes()
    if hashlib.sha256(raw).hexdigest() != CAPTURE_SHA:
        raise ValueError("GB10 capture digest mismatch")
    capture = unpack(raw)
    print(f"GB10 verified {len(GROUPS) * 3} invocations and {len(ACTIVE) * 9} delivered words")
    target = f"mask 0 {MASKS[0]:#010x} "
    # Change one high bit in the last word of the packet at a single recipient.
    damaged = bytearray(raw)
    damaged[(DENSE + 7) * RECORD.size + RECORD.size - 1] ^= 0x80
    try:
        unpack(damaged)
    except ValueError as exc:
        if str(exc) != target + "rank 1 packet word 7 xor=0x80000000":
            raise
        print(f"GB10 control caught {exc}")
    else:
        raise ValueError("corrupted GB10 packet passed")
    for order in ORDERS:
        first = run(exe, order)
        other = run(alternate, order)
        compare(order, capture, first)
        if first[0] != capture[0]:
            raise ValueError(f"{order}: normal invocation records differ from job 278")
        print(f"{order}: all {len(raw):,} bytes matched job 278")
        compare(order + " alternate", capture, other)
        changes = [sum(a[i] != b[i] for a, b in zip(first[1], other[1])) for i in range(3)]
        if not all(changes):
            raise ValueError("the alternate election did not exercise all three calls")
        for fault, reason in enumerate(("invoke_one calls=2", "float broadcast calls=2",
                                        "rank 1 float broadcast xor=0x00000001"), 1):
            try:
                run(exe, order, fault)
            except ValueError as exc:
                if str(exc) != target + reason:
                    raise
                print(f"{order} caught {exc}")
            else:
                raise ValueError(f"{order} missed {reason}")


if __name__ == "__main__":
    main(*sys.argv[1:])
