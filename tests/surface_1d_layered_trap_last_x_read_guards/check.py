"""Compare the isolated GB10 records and reject each deliberate CPU guard fault."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent

CASE_WORDS = {
    1: (0xD89193EA, 0x76C90DA3, 0x1500875C, 0xB3380115),
    2: (0x432B4896, 0xE162C24F, 0x7F9A3C08, 0x1DD1B5C1),
}


def verify(binary):
    capture = bytes.fromhex((ROOT / "read-backing.hex").read_text())
    if len(capture) != 320:
        raise ValueError(f"expected two 160-byte records, got {len(capture)} bytes")
    for layer, words in CASE_WORDS.items():
        seed = bytes.fromhex((ROOT / f"layer-{layer}-before.hex").read_text())
        offset = (layer - 1) * 160
        record = capture[offset:offset + 160]
        if len(seed) != 144 or record != struct.pack("<4I", *words) + seed:
            raise ValueError(f"layer {layer}: GB10 read words or backing differ")
        for fault in ("clean", "prefix", "suffix"):
            result = subprocess.run([binary, str(layer), fault], input=seed,
                                    capture_output=True, check=True).stdout
            if len(result) != 256 or result[:160] != record:
                raise ValueError(f"layer {layer}, {fault}: CPU read or backing differs from GB10")
            guard_errors = {name for name, actual, wanted in (
                ("prefix", result[160:208], b"\x3a" * 48),
                ("suffix", result[208:], b"\xa3" * 48),
            ) if actual != wanted}
            if guard_errors != (set() if fault == "clean" else {fault}):
                raise ValueError(f"layer {layer}, {fault}: unexpected guard errors {guard_errors}")
        print(f"layer {layer}: four exact read words and 144 unchanged backing bytes match GB10; "
              "both CPU guard faults rejected independently")


def run_installed(build_dir, config):
    options = ["--config", config] if config else []
    with tempfile.TemporaryDirectory(prefix="surface_1d_layered_trap_read_") as temporary:
        root = Path(temporary)
        staged = root / "staged"
        relocated = root / "relocated"
        consumer = root / "consumer"
        subprocess.run(["cmake", "--install", build_dir, "--prefix", staged, *options], check=True)
        staged.rename(relocated)
        subprocess.run(["cmake", "-S", ROOT / "consumer", "-B", consumer,
                        f"-DCMAKE_PREFIX_PATH={relocated}", f"-DCMAKE_BUILD_TYPE={config}"], check=True)
        subprocess.run(["cmake", "--build", consumer, *options], check=True)
        verify(consumer / "surface_1d_layered_read_guards")


if __name__ == "__main__":
    run_installed(*sys.argv[1:])
