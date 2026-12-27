"""Check per-entry route counts and row isolation against bytes frozen before the first launch."""

import hashlib
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROWS, LANES, CTL, COUNT_AT = 32, 32, 512, 376
GUARD = b"\xc7"

# (rows, entry_rows) of the pinned Rust test, then active_routes of every entry. Source row r keeps r + 1 routes.
WINDOWS = (
    (5, 0, (140,)),
    (6, 0, (39,)),
    (7, 0, (91,)),
    (8, 0, (156,)),
    (2, 1, (11, 12)),
    (6, 3, (15, 24)),
    (8, 1, (16, 17, 18, 19, 20, 21, 22, 23)),
    (9, 3, (69, 78, 87)),
    (12, 2, (39, 43, 47, 51, 55, 59)),
    (15, 3, (15, 24, 33, 42, 51)),
    (24, 3, (15, 24, 33, 42, 51, 60, 69, 78)),
    (32, 2, (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63)),
    (24, 1, tuple(range(4, 28))),
    (15, 5, (30, 55, 80)),
    (18, 6, (21, 57, 93)),
    (21, 7, (91, 140, 189)),
    (24, 8, (60, 124, 188)),
)
# The fault files local row 8 of the (9, 3) window, 30 routes, under entry 0 instead of entry 2.
# Offset in the guarded record: (expected byte, faulty byte).
FAULT_WINDOW = 7
FAULT = {3704: (0x45, 0x63), 4728: (0x57, 0x39)}
FROZEN = {
    "alone": "721e33f78e21a0646380093d4c94a8945215a95fc8c30716383d99458791a066",
    "windows": "c063c55fd298c4f3885888b6b8a6e82136f0a9b5677b3c08867077c03d4312c3",
    "fault": "4e3cb7e9b3445cde58ec8fe40e8e17c820ae5e94e276fd777bb4474e9c7c0c77",
}


def first_row(rows):
    return rows * 5 % (SOURCE_ROWS - rows + 1)


def kept(row):
    return {(row + i) % LANES for i in range(row + 1)}


def tags(row):
    return (row + 1) << 8, 0x40000000 | (row + 1) << 8


def record(first, rows, totals):
    """ids, weights and control blocks, each with one whole row or block of guard on both sides."""
    ids, weights = bytearray(), bytearray()
    for row in range(first, first + rows):
        tag, weight = tags(row)
        for lane in range(LANES):
            keep = lane in kept(row)
            ids += struct.pack("<I", tag + lane if keep else 0xFFFFFFFF)
            weights += struct.pack("<I", weight + lane if keep else 0)
    ctl = bytearray(GUARD * (SOURCE_ROWS * CTL))
    for entry in range(SOURCE_ROWS):
        total = totals[entry] if entry < len(totals) else 0
        struct.pack_into("<I", ctl, entry * CTL + COUNT_AT, total)
    row_guard, ctl_guard = GUARD * (4 * LANES), GUARD * CTL
    return b"".join((row_guard, ids, row_guard, row_guard, weights, row_guard, ctl_guard, ctl, ctl_guard))


def expected():
    alone = [record(row, 1, (row + 1,)) for row in range(SOURCE_ROWS)]
    windows = [record(first_row(rows), rows, totals) for rows, _, totals in WINDOWS]
    fault = bytearray(windows[FAULT_WINDOW])
    for at, (good, bad) in FAULT.items():
        if fault[at] != good:
            raise ValueError(f"frozen fault byte {at} is {fault[at]:#x}")
        fault[at] = bad
    phases = {"alone": alone, "windows": windows, "fault": [bytes(fault)]}
    for name, records in phases.items():
        digest = hashlib.sha256(b"".join(records)).hexdigest()
        if digest != FROZEN[name]:
            raise ValueError(f"{name}: expected bytes are not the frozen ones, sha256={digest}")
    return phases


def request():
    rows = [struct.pack("<3I", sum(1 << lane for lane in kept(row)), *tags(row)) for row in range(SOURCE_ROWS)]
    cases = [(row, 1, 0, 0) for row in range(SOURCE_ROWS)]
    cases += [(first_row(rows), rows, entry_rows, 0) for rows, entry_rows, _ in WINDOWS]
    rows_, entry_rows, _ = WINDOWS[FAULT_WINDOW]
    cases.append((first_row(rows_), rows_, entry_rows, 1))
    return b"".join(rows + [struct.pack("<4I", *case) for case in cases])


def parts(data, rows):
    """Per-row ids, per-row weights and per-block counts of a guarded record."""
    width = 4 * LANES
    ids = [data[width * (1 + r):][:width] for r in range(rows)]
    weights = [data[width * (rows + 3 + r):][:width] for r in range(rows)]
    ctl = 2 * width * (rows + 2) + CTL
    counts = [struct.unpack_from("<I", data, ctl + e * CTL + COUNT_AT)[0] for e in range(SOURCE_ROWS)]
    return ids, weights, counts


def check(data, phases):
    at, got = 0, {}
    for name, records in phases.items():
        got[name] = []
        for i, want in enumerate(records):
            have = data[at:at + len(want)]
            at += len(want)
            if have != want:
                wrong = next((j for j, (a, b) in enumerate(zip(have, want)) if a != b), len(have))
                raise ValueError(f"{name} {i}: mismatch at record byte {wrong}")
            got[name].append(have)
    if at != len(data):
        raise ValueError("unexpected trailing data")

    # The Rust test's own comparison, between launches and without the oracle.
    alone = [parts(one, 1) for one in got["alone"]]
    for (rows, entry_rows, _), data in zip(WINDOWS, got["windows"]):
        ids, weights, counts = parts(data, rows)
        own = alone[first_row(rows):][:rows]
        if ids != [a[0][0] for a in own] or weights != [a[1][0] for a in own]:
            raise ValueError(f"({rows}, {entry_rows}): a row differs from the row alone")
        window = entry_rows or rows
        if counts != [sum(a[2][0] for a in own[e * window:][:window]) for e in range(SOURCE_ROWS)]:
            raise ValueError(f"({rows}, {entry_rows}): an entry does not count its own rows")
    good, bad = got["windows"][FAULT_WINDOW], got["fault"][0]
    changed = {i: (a, b) for i, (a, b) in enumerate(zip(good, bad)) if a != b}
    if changed != FAULT:
        raise ValueError(f"the fault changed {changed}")
    print(f"{len(alone)} rows alone and {len(WINDOWS)} windows exact, guards included")
    print("fault rejected at record bytes " + ", ".join(f"{i} ({a:#04x} -> {b:#04x})" for i, (a, b) in changed.items()))


def main():
    phases = expected()
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "launch"
        subprocess.run(
            [
                "g++", "-std=c++17", "-O1", "-Wall", "-Wextra", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE",
                "-fno-extern-tls-init", "-ffp-contract=off", "-Iemu", "-Iemu/include",
                "emu/api.cpp", "emu/cuda_emu.cpp", "tests/batch_router/launch.cpp",
                "-o", exe,
            ],
            cwd=ROOT, check=True, timeout=60,
        )
        data = subprocess.run([exe], input=request(), stdout=subprocess.PIPE, check=True, timeout=10).stdout
    check(data, phases)
    print(f"{len(data)} bytes sha256={hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
