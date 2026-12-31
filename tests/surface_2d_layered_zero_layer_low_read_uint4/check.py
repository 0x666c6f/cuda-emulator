#!/usr/bin/env python3
"""Compare the GB10 and relocated consumer read words and backing bytes."""
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CASES = (
    ("valid_layer", 0, 0xC1001100),
    ("zero_low_layer", -1, 0),
    ("clamp_low_layer", -1, 0xC1021100),
)


def parse(line):
    return dict(field.split("=", 1) for field in line.split())


def packed(record, key, words):
    return struct.pack(f"<{words}I", *(int(word, 16) for word in record[key].split(",")))


def verify(executable):
    records = [parse(line) for line in (ROOT / "gb10_results.txt").read_text().splitlines()]
    cases = CASES
    if len(records) != len(cases):
        raise SystemExit("Wrong number of GB10 records")
    baseline = struct.pack("<72I", *(
        0xC1000000 | layer << 16 | y << 12 | x << 8 | lane
        for layer in range(3) for y in range(2) for x in range(3) for lane in range(4)
    ))
    observed = {}
    for device, (case, layer, first_word) in zip(records, cases):
        expected_metadata = {"case": case, "dims": "3x2x3", "elem_bytes": "16",
                             "x_bytes": "16", "y": "1", "queried_layer": str(layer)}
        host = parse(subprocess.check_output([executable, case], text=True))
        if any(device[key] != value or host[key] != value for key, value in expected_metadata.items()):
            raise SystemExit(f"{case}: metadata differs")
        if host["guards_intact"] != "1":
            raise SystemExit(f"{case}: backing guards differ")
        value = packed(device, "value", 4)
        expected = struct.pack("<4I", *(first_word + lane if first_word else 0 for lane in range(4)))
        observed[case] = packed(host, "value", 4)
        if value != expected or observed[case] != value:
            raise SystemExit(f"{case}: read words differ")
        payload = packed(device, "payload", 72)
        if payload != baseline or packed(host, "payload", 72) != payload:
            raise SystemExit(f"{case}: backing bytes differ")
        print(f'{case}: all 4 words match GB10 ({device["value"]}), all 288 backing bytes match '
              f'(SHA-256 {hashlib.sha256(payload).hexdigest()})')

    if observed["zero_low_layer"] == observed["clamp_low_layer"]:
        raise SystemExit("Clamp substitution was accepted")
    print("Wrong-mode Clamp output differs from Zero in all four words")
    for guard in ("prefix", "suffix"):
        result = subprocess.run([executable, f"corrupt_{guard}_guard"], capture_output=True, text=True)
        if result.returncode != 4 or "guard byte corruption detected" not in result.stderr:
            raise SystemExit(f"{guard}: corruption control failed")
        print(f"{guard} guard fault detected with exit 4")


def run_installed(build_dir, config):
    with tempfile.TemporaryDirectory(prefix="surface_2d_layered_zero_layer_low_read_uint4_") as temporary:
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
        verify(consumer / "surface_2d_layered_zero_layer_low_read_uint4_consumer")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(f"Usage: {sys.argv[0]} <build-dir> <config>")
    run_installed(*sys.argv[1:])
