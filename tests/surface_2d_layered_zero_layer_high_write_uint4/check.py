#!/usr/bin/env python3
"""Compare the GB10 array with the installed consumer from a relocated package."""
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
BASELINE = (0x11A2B3C4, 0x22D5E6F7, 0x3308192A, 0x443B4C5D)
PROBE = (0x556E7F80, 0x6691A2B3, 0x77C4D5E6, 0x88F70819)
CASES = (("valid_layer", 2), ("zero_high_layer", 3), ("wrong_valid_layer", 1))


def expected_words(case):
    words = [0xC1000000 | layer << 16 | y << 12 | x << 8 | lane
             for layer in range(3) for y in range(2) for x in range(3) for lane in range(4)]
    words[64:68] = BASELINE
    if case == "wrong_valid_layer":
        words[40:44] = PROBE
    return words


def parse(line):
    return dict(field.split("=", 1) for field in line.split())


def payload(record):
    return struct.pack("<72I", *(int(word, 16) for word in record["payload"].split(",")))


def require_payload(case, actual, expected):
    if actual != expected:
        raise ValueError(f"{case}: backing bytes differ")


def verify(executable):
    records = [parse(line) for line in (ROOT / "gb10_results.txt").read_text().splitlines()]
    cases = CASES
    if len(records) != len(cases):
        raise SystemExit("Wrong number of GB10 records")
    observed = {}
    for record, (case, layer) in zip(records, cases):
        metadata = {"case": case, "dims": "3x2x3", "elem_bytes": "16", "x_bytes": "16",
                    "y": "1", "queried_layer": str(layer)}
        device = payload(record)
        if any(record[key] != value for key, value in metadata.items()):
            raise SystemExit(f"{case}: wrong GB10 metadata")
        if device != struct.pack("<72I", *expected_words(case)):
            raise SystemExit(f"{case}: GB10 backing differs from the frozen expected bytes")
        proc = subprocess.run([executable, case], check=True, capture_output=True, text=True)
        host = parse(proc.stdout)
        if any(host[key] != value for key, value in metadata.items()) or host["guards_intact"] != "1":
            raise SystemExit(f"{case}: emulator metadata or guards differ")
        observed[case] = payload(host)
        require_payload(case, observed[case], device)
        print(f"{case}: all 288 bytes match GB10, SHA-256 {hashlib.sha256(device).hexdigest()}", flush=True)

    require_payload("Zero versus baseline", observed["zero_high_layer"], observed["valid_layer"])
    try:
        require_payload("Wrong-layer substitution", observed["wrong_valid_layer"], observed["zero_high_layer"])
    except ValueError as error:
        print(f"Wrong-layer substitution rejected: {error}", flush=True)
    else:
        raise SystemExit("Wrong-layer substitution was accepted")

    for guard in ("prefix", "suffix"):
        proc = subprocess.run([executable, f"corrupt_{guard}_guard"], capture_output=True, text=True)
        if proc.returncode != 4 or "guard byte corruption detected" not in proc.stderr:
            raise SystemExit(f"{guard}: corruption control failed")
        print(f"{guard} guard fault detected with exit 4", flush=True)


def run_installed(build_dir, config):
    with tempfile.TemporaryDirectory(prefix="surface_2d_layered_zero_layer_high_write_uint4_") as temporary:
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
        verify(consumer / "surface_2d_layered_zero_layer_high_write_uint4_consumer")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(f"Usage: {sys.argv[0]} <build-dir> <config>")
    run_installed(*sys.argv[1:])
