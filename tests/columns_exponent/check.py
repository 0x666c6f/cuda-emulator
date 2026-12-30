"""Build the standalone CPU count fixture and verify both exponent cases."""

import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
EXPERTS = 12
MID = 4096
LAT = 768
GROUPS = MID // 32
CODES = MID * LAT // 2
MATRIX = CODES + LAT * GROUPS
STRIDE = 2 * MATRIX
TOTAL = EXPERTS * STRIDE
MASK64 = (1 << 64) - 1
TRACE = b"zero 12\ncount 36,1,1 256,1,1 0 1671168 3342336\nread 12\n"
STATS = bytes.fromhex("0c000000 b2000000 00000000 00000000")
PROBE = bytes.fromhex("b2000000 00000000 01000000")


def fixture_word(index):
    """Wrapping u64 arithmetic, followed by little-endian packing."""
    value = (index + 0x9E3779B97F4A7C15) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return value ^ (value >> 31)


def fixture():
    """Generate records(|_| 2) and mark far rows directly from the seed choices."""
    data = bytearray(TOTAL)
    for index in range(TOTAL // 8):
        struct.pack_into("<Q", data, 8 * index, fixture_word(index))

    rows = bytearray()
    w1_scales = bytes(116 + byte % 4 for byte in range(256))
    for expert in range(EXPERTS):
        start = expert * STRIDE
        for offset in range(start, start + CODES, LAT // 2):
            data[offset] |= 0x0F
        scales = data[start + CODES : start + MATRIX]
        data[start + CODES : start + MATRIX] = scales.translate(w1_scales)
        for row in range(LAT):
            seed = expert * 1_000_003 + row
            base = 112 + fixture_word(seed) % 6
            far = fixture_word(seed ^ 0xFA5) % 100 < 2
            rows.append(int(far))
            if far:
                span = 4 + fixture_word(seed ^ 0x51) % 5
            else:
                span = fixture_word(seed ^ 0x52) % 4
            offset = start + MATRIX + CODES + row * GROUPS
            data[offset : offset + GROUPS] = bytes(
                base + fixture_word(seed ^ ((group + 1) << 40)) % (span + 1)
                for group in range(GROUPS)
            )
            data[offset] = base
            data[offset + 1] = base + span

    if (len(data), data[MATRIX], data[-1], sum(rows), rows[-1]) != (40108032, 247, 118, 177, 0):
        raise ValueError("unexpected generator or layout")
    rows[-1] = 3  # Either invalid exponent makes this previously near row both far and invalid.
    return data, bytes(rows)


def expected(records, rows):
    # The child's output is never used to generate any reference byte.
    return {
        "status": bytes(4),
        "stats": STATS,
        "probe": PROBE,
        "rows": rows,
        "records-left": b"\xd3" * 128,
        "records": records,
        "records-right": b"\xc7" * 128,
        "scratch-left": b"\xd3" * 128,
        "scratch": b"\x5a" * 5013504,
        "scratch-right": b"\xc7" * 128,
    }


def mismatch(want, actual, trace, expected_trace=TRACE):
    if trace != expected_trace:
        return "trace", trace
    if len(actual) != sum(map(len, want.values())):
        return "length", len(actual)
    view = memoryview(actual)
    start = 0
    for name, reference in want.items():
        end = start + len(reference)
        for pos in range(start, end, 65536):
            offset = pos - start
            left = reference[offset : offset + 65536]
            right = view[pos : pos + len(left)]
            if left != right:
                index = next(i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1])
                return name, offset + index, left[index], right[index]
        start = end
    return None


def falsify(want, captured):
    # Change one byte of a private capture at a time, never an emulator buffer.
    altered = bytearray(captured)
    start = 0
    for name, reference in want.items():
        offsets = [0]
        if name in ("stats", "probe"):
            offsets = range(len(reference))
        elif name == "records":
            offsets = [1671168, 40108031]
        for offset in offsets:
            value = reference[offset]
            replacement = value ^ 1
            if name == "records":
                replacement = 0xA7 if offset == 1671168 else 116
            altered[start + offset] = replacement
            if mismatch(want, altered, TRACE) != (name, offset, value, replacement):
                raise ValueError(f"missed {name} byte {offset}")
            altered[start + offset] = value
        start += len(reference)
    for event in (b"codes", b"scale-write", b"copy-back", b"copy-to-scratch"):
        if mismatch(want, captured, TRACE + event + b"\n") is None:
            raise ValueError(f"accepted extra event {event!r}")


def verify(binary, records, rows):
    want = expected(records, rows)
    for mode in ("normal", "no-launch", "no-return"):
        result = subprocess.run(
            [binary, mode], input=records, capture_output=True, check=True, timeout=60
        )
        actual = result.stdout
        diff = mismatch(want, actual, result.stderr)
        if mode == "normal":
            if diff is not None:
                raise ValueError(f"unexpected difference {diff}")
            falsify(want, actual)
            print(f"exponent={records[-1]} MATCH capture={hashlib.sha256(actual).hexdigest()}")
            continue

        # Require the exact fault signature, including every unaffected byte.
        if mode == "no-launch":
            trace = b"zero 12\nread 12\n"
            mutant = dict(
                want, stats=struct.pack("<4I", 12, 0, 0, 0), probe=bytes(12), rows=b"\xee" * 9216
            )
        else:
            trace = TRACE + b"forbidden write phase\n"
            mutant = dict(want, status=struct.pack("<I", 2))
        unexpected = mismatch(mutant, actual, result.stderr, trace)
        if diff != ("trace", trace) or unexpected is not None:
            raise ValueError(f"{mode} did not fail as predicted: {diff}, {unexpected}")
        print(f"exponent={records[-1]} rejected {mode}")


def main():
    if sys.byteorder != "little":
        raise SystemExit("requires a little-endian host")
    with tempfile.TemporaryDirectory(prefix="columns-exponent-") as directory:
        binary = Path(directory) / "count"
        if sys.argv[1:]:  # already built, by CMake
            binary = Path(sys.argv[1]).resolve(strict=True)
        else:
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O2",
                    "-fno-strict-aliasing",
                    "-U_FORTIFY_SOURCE",
                    "-fno-extern-tls-init",
                    "-ffp-contract=off",
                    "-Iemu",
                    "-Iemu/include",
                    "emu/api.cpp",
                    "emu/cuda_emu.cpp",
                    "tests/columns_exponent/count.cpp",
                    "-o",
                    binary,
                ],
                cwd=ROOT,
                check=True,
                timeout=120,
            )
        data, rows = fixture()
        for exponent in (0, 255):
            data[-1] = exponent
            verify(binary, bytes(data), rows)


if __name__ == "__main__":
    main()
