#!/usr/bin/env python3
"""Check all backing bytes against GB10 and check the CPU fixture guards."""
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CASES = (
    ("clamp_neg_x1", "-16", "2385b4b2af926a359a1f8eb8b02042b0cb81189ca9ca850e0c1a29973307d37d"),
    ("clamp_neg_x2", "-32", "4eb8d2d8ba82349b38c3b8821089536c98b91bbdfd1f36a26f4dc3961cafdeb1"),
    ("zero_substitution", "-16", "d5397c60a8a34cf8949df8224db18e4664ef94608ad76cc9b554f6adb6c1ba17"),
)


def parse(line):
    return dict(field.split("=", 1) for field in line.split())


def backing_bytes(record):
    words = [int(word, 16) for word in record["payload"].split(",")]
    return struct.pack("<72I", *words)


def require(condition, detail):
    if not condition:
        raise SystemExit(detail)


def main(executable, capture):
    reference = [parse(line) for line in capture.read_text().splitlines() if line.startswith("case=")]
    require(len(reference) == len(CASES), "Wrong number of GB10 records")
    for record, (case, offset, expected_digest) in zip(reference, CASES):
        coordinates = {
            "case": case, "dims": "3x2x3", "elem_bytes": "16",
            "queried_x_bytes": offset, "y": "0", "layer": "0",
        }
        device_bytes = backing_bytes(record)
        require(hashlib.sha256(device_bytes).hexdigest() == expected_digest,
                f"{case}: GB10 backing differs from the frozen fixture expectation")
        replay = subprocess.run([executable, case], check=True, capture_output=True, text=True)
        host = parse(replay.stdout)
        for key, value in coordinates.items():
            require(record[key] == host[key] == value, f"{case}: wrong {key}")
        require(backing_bytes(host) == device_bytes, f"{case}: emulator backing differs from GB10")
        require(host["guards_intact"] == "1", f"{case}: CPU guard mismatch")
        print(f"{case}: 288/288 bytes match, SHA-256 {hashlib.sha256(device_bytes).hexdigest()}")

    for guard in ("prefix", "suffix"):
        control = subprocess.run(
            [executable, f"corrupt_{guard}_guard"], capture_output=True, text=True
        )
        require(control.returncode == 4 and "guard byte corruption detected" in control.stderr,
                f"CPU {guard} guard corruption was missed")
    print("Both unpadded 64-byte CPU guards intact; both corruption controls rejected")


def run_installed(build_dir, config):
    with tempfile.TemporaryDirectory(prefix="surface_2d_layered_clamp_x_low_write_uint4_") as temporary:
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
        main(consumer / "surface_2d_layered_clamp_x_low_write_uint4_consumer", ROOT / "gb10_results.txt")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(f"Usage: {sys.argv[0]} <build-dir> <config>")
    run_installed(*sys.argv[1:])
