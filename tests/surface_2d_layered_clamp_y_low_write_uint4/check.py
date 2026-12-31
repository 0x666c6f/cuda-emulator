#!/usr/bin/env python3
"""Compare all 288 backing bytes with GB10 from a relocated package."""
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CASES = (
    ("clamp_low_y1", -1, (0x11A2B3C4, 0x22D5E6F7, 0x3308192A, 0x443B4C5D)),
    ("clamp_low_y2", -2, (0x556E7F80, 0x6691A2B3, 0x77C4D5E6, 0x88F70819)),
    ("zero_low_y1", -1, None),
    ("zero_low_y2", -2, None),
)
SEED = [0xC1000000 | layer << 16 | y << 12 | x << 8 | lane
        for layer in range(3) for y in range(2) for x in range(3) for lane in range(4)]
TARGET = 7 * 4


def parse(line):
    return dict(field.split("=", 1) for field in line.split())


def payload(record):
    return struct.pack("<72I", *(int(word, 16) for word in record["payload"].split(",")))


def check_device(record, case, row, replacement):
    metadata = {"case": case, "dims": "3x2x3", "elem_bytes": "16",
                "x_bytes": "16", "queried_y": str(row), "layer": "1"}
    if any(record[key] != value for key, value in metadata.items()):
        raise ValueError(f"{case}: wrong GB10 metadata")
    words = SEED.copy()
    if replacement is not None:
        target = TARGET
        words[target:target + 4] = replacement
    if payload(record) != struct.pack("<72I", *words):
        raise ValueError(f"{case}: GB10 backing differs from the frozen expected bytes")
    return metadata


def verify(executable):
    records = [parse(line) for line in (ROOT / "gb10_results.txt").read_text().splitlines()]
    cases = CASES
    if len(records) != len(cases):
        raise SystemExit("Wrong number of GB10 records")
    for record, (case, row, replacement) in zip(records, cases):
        metadata = check_device(record, case, row, replacement)
        proc = subprocess.run([executable, case], check=True, capture_output=True, text=True)
        host = parse(proc.stdout)
        if any(host[key] != value for key, value in metadata.items()) or host["guards_intact"] != "1" or payload(host) != payload(record):
            raise SystemExit(f"{case}: emulator output differs from GB10")
        print(f"{case}: all 288 bytes match GB10, SHA-256 {hashlib.sha256(payload(record)).hexdigest()}", flush=True)

    # Flip a bit in the first of the two preceding-layer cells an unchecked write would hit.
    changed = records[0].copy()
    words = changed["payload"].split(",")
    first_spill_word = 4 * 4  # Column 1, row 1, layer 0, first component.
    words[first_spill_word] = f"{int(words[first_spill_word], 16) ^ 1:08x}"
    changed["payload"] = ",".join(words)
    try:
        check_device(changed, *cases[0])
    except ValueError as error:
        print(f"Modified preceding-layer word rejected: {error}", flush=True)
    else:
        raise SystemExit("Modified preceding-layer word was accepted")

    print("Separate CPU backing and fault controls:", flush=True)
    for name, code, error in (
        ("corrupt_prefix_guard", 4, "guard byte corruption detected"),
        ("corrupt_suffix_guard", 4, "guard byte corruption detected"),
        ("corrupt_spill1", 3, "unexpected uint4 at (1,1,0)"),
        ("corrupt_spill2", 3, "unexpected uint4 at (1,0,0)"),
    ):
        proc = subprocess.run([executable, name], capture_output=True, text=True)
        if proc.returncode != code or error not in proc.stderr:
            raise SystemExit(f"{name}: expected exit {code} and {error!r}, got {proc.returncode}: {proc.stderr}")
        print(f"{name}: detected with exit {code}", flush=True)


def run_installed(build_dir, config):
    with tempfile.TemporaryDirectory(prefix="surface_2d_layered_clamp_y_low_write_uint4_") as temporary:
        root = Path(temporary)
        staged = root / "staged"
        relocated = root / "relocated"
        consumer = root / "consumer"
        install = ["cmake", "--install", build_dir, "--prefix", str(staged)]
        if config:
            install += ["--config", config]
        subprocess.run(install, check=True)
        staged.rename(relocated)
        subprocess.run([
            "cmake", "-S", str(ROOT / "consumer"), "-B", str(consumer),
            f"-DCMAKE_PREFIX_PATH={relocated}", f"-DCMAKE_BUILD_TYPE={config}",
        ], check=True)
        build = ["cmake", "--build", str(consumer)]
        if config:
            build += ["--config", config]
        subprocess.run(build, check=True)
        verify(consumer / "surface_2d_layered_clamp_y_low_write_uint4_consumer")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(f"Usage: {sys.argv[0]} <build-dir> <config>")
    run_installed(*sys.argv[1:])
