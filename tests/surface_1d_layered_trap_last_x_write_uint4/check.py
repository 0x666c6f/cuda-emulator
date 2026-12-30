"""Replay the frozen GB10 writes against the relocated installed package."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
PAYLOAD = struct.pack("<4I", 0x11A2B3C4, 0x22D5E6F7, 0x3308192A, 0x443B4C5D)


def verify(executable):
    seed = bytes.fromhex((ROOT / "before.hex").read_text())
    records = [bytes.fromhex(line) for line in (ROOT / "backing.hex").read_text().splitlines()]
    if len(seed) != 144 or len(records) != 2 or any(len(record) != 144 for record in records):
        raise ValueError("invalid frozen seed or capture length")
    captured = dict(zip((2, 1), records))
    for layer, hardware in captured.items():
        offset = (layer * 3 + 2) * 16
        expected = seed[:offset] + PAYLOAD + seed[offset + len(PAYLOAD):]
        if hardware != expected or sum(a != b for a, b in zip(hardware, seed)) != 16:
            raise ValueError(f"layer {layer}: expected exactly the 16 target bytes to change")
        if captured[3 - layer] == expected:
            raise ValueError(f"layer {layer}: wrong-layer substitution accepted")

        for fault in ("clean", "prefix", "suffix"):
            result = subprocess.run([executable, str(layer), fault], input=seed,
                                    capture_output=True, check=True).stdout
            if len(result) != 240 or result[:144] != hardware:
                raise ValueError(f"layer {layer}, {fault}: CPU backing differs from GB10")
            prefix = b"\x3a" * 48
            suffix = b"\xa3" * 48
            guard_errors = {name for name, actual, wanted in (
                ("prefix", result[144:192], prefix), ("suffix", result[192:], suffix)
            ) if actual != wanted}
            if guard_errors != (set() if fault == "clean" else {fault}):
                raise ValueError(f"layer {layer}, {fault}: unexpected guard errors {guard_errors}")
        print(f"layer {layer}: 16 written bytes and 128 untouched bytes match GB10; "
              "wrong-layer substitution and both guard faults rejected")


def run_installed(build_dir, config):
    options = ["--config", config] if config else []
    with tempfile.TemporaryDirectory(prefix="surface_1d_layered_trap_write_") as temporary:
        root = Path(temporary)
        staged = root / "staged"
        relocated = root / "relocated"
        consumer = root / "consumer"
        subprocess.run(["cmake", "--install", build_dir, "--prefix", staged, *options], check=True)
        staged.rename(relocated)
        subprocess.run(["cmake", "-S", ROOT / "consumer", "-B", consumer,
                        f"-DCMAKE_PREFIX_PATH={relocated}", f"-DCMAKE_BUILD_TYPE={config}"], check=True)
        subprocess.run(["cmake", "--build", consumer, *options], check=True)
        verify(consumer / "surface_1d_layered_write_uint4")


if __name__ == "__main__":
    run_installed(*sys.argv[1:])
