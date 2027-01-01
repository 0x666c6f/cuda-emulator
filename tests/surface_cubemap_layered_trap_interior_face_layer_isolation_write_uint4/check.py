"""Replay legal adjacent-layer Trap writes against Spark A GB10."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

SEED = struct.pack("<192I", *(
    0xC1000000 | face << 16 | row << 12 | col << 8 | lane
    for face in range(12) for row in range(2) for col in range(2) for lane in range(4)
))
PAYLOAD = struct.pack("<4I", 0x11A2B3C4, 0x22D5E6F7, 0x33B8192A, 0x443B4C5D)
PREFIX = b"\x3a" * 96
SUFFIX = b"\xa3" * 96


def expected_write(face):
    offset = face * 64 + 16
    return SEED[:offset] + PAYLOAD + SEED[offset + 16:]


def verify_memory(raw, expected):
    if len(raw) != 960 or raw[96:864] != expected:
        raise ValueError("backing bytes differ")
    if raw[:96] != PREFIX:
        raise ValueError("prefix guard differs")
    if raw[864:] != SUFFIX:
        raise ValueError("suffix guard differs")


def run(executable, path, x, y, face, fault="clean"):
    path.write_bytes(PREFIX + SEED + SUFFIX)
    result = subprocess.run([executable, path, str(x), str(y), str(face), fault], capture_output=True)
    if result.returncode:
        raise ValueError(f"X={x}, Y={y}, face={face}: legal write failed: {result.stderr!r}")
    return path.read_bytes()


def expect_rejection(raw, expected, message):
    try:
        verify_memory(raw, expected)
    except ValueError as exc:
        if str(exc) != message:
            raise
    else:
        raise ValueError(f"comparison accepted fault: {message}")

ROOT = Path(__file__).resolve().parent
CASES = (("cube_zero", 1, 80), ("cube_one", 7, 464))


def verify(executable):
    lines = (ROOT / "gb10_results.txt").read_text().splitlines()
    if len(lines) != len(CASES):
        raise ValueError("wrong number of native records")
    native = {}
    for (name, face, offset), line in zip(CASES, lines):
        fields = line.split()
        record = dict(field.split("=", 1) for field in fields)
        identity = dict(case=name, dims="2x2x12", elem_bytes="16", x_bytes="16",
                        y="0", queried_layerface=str(face), sync_status="0")
        if len(fields) != len(identity) + 1 or record.keys() != (identity.keys() | {"payload"}):
            raise ValueError(f"{name}: wrong capture fields")
        if any(record[key] != value for key, value in identity.items()):
            raise ValueError(f"{name}: wrong coordinates or native status")
        backing = struct.pack("<192I", *(int(word, 16) for word in record["payload"].split(",")))
        offsets = [i for i, (actual, seed) in enumerate(zip(backing, SEED)) if actual != seed]
        if backing != expected_write(face) or offsets != list(range(offset, offset + 16)):
            raise ValueError(f"{name}: wrong native backing bytes")
        native[face] = backing

    with tempfile.TemporaryDirectory(prefix="cubemap_layer_isolation_compare_") as temporary:
        path = Path(temporary) / "backing.bin"
        cpu = {face: run(executable, path, 16, 0, face) for _, face, _ in CASES}
        for _, face, offset in CASES:
            verify_memory(cpu[face], native[face])
            other = 7 if face == 1 else 1
            expect_rejection(cpu[other], native[face], "backing bytes differ")
            expect_rejection(PREFIX + native[other] + SUFFIX, native[face], "backing bytes differ")
            print(f"face {face}: bytes {offset}–{offset + 15} match GB10, 752 untouched; wrong-layer substitutions rejected")
        for guard in ("prefix", "suffix"):
            expect_rejection(run(executable, path, 16, 0, 7, guard),
                             native[7], f"{guard} guard differs")
            print(f"{guard}: independent corruption rejected")



def run_installed(build_dir, config):
    options = ["--config", config] if config else []
    with tempfile.TemporaryDirectory(prefix="surface_cubemap_layered_interior_face_layer_isolation_write_") as temporary:
        root = Path(temporary)
        staged = root / "staged"
        relocated = root / "relocated"
        consumer = root / "consumer"
        subprocess.run(["cmake", "--install", build_dir, "--prefix", staged, *options], check=True)
        staged.rename(relocated)
        subprocess.run(["cmake", "-S", ROOT / "consumer", "-B", consumer,
                        f"-DCMAKE_PREFIX_PATH={relocated}", f"-DCMAKE_BUILD_TYPE={config}"], check=True)
        subprocess.run(["cmake", "--build", consumer, *options], check=True)
        verify(consumer / "surface_cubemap_layered_trap_interior_face_layer_isolation_write_uint4")


if __name__ == "__main__":
    run_installed(*sys.argv[1:])
