"""Replay low-Y cubemap writes with a relocated installed package."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CASES = {
    "wrong_face_first": (-1, 8, True),
    "wrong_face_second": (-2, 8, True),
    "valid": (0, 7, True),
    "clamp_first": (-1, 7, True),
    "clamp_second": (-2, 7, True),
    "zero_first": (-1, 7, False),
    "zero_second": (-2, 7, False),
}
SEED = struct.pack("<192I", *(
    0xC1000000 | face << 16 | row << 12 | col << 8 | lane
    for face in range(12) for row in range(2) for col in range(2) for lane in range(4)
))
PAYLOAD = struct.pack("<4I", 0x11A2B3C4, 0x22D5E6F7, 0x33B8192A, 0x443B4C5D)


def expected_backing(face, writes):
    if not writes:
        return SEED
    offset = (face * 4 + 1) * 16
    return SEED[:offset] + PAYLOAD + SEED[offset + 16:]


def verify_backing(case, actual):
    _, face, writes = CASES[case]
    if actual != expected_backing(face, writes):
        raise ValueError(f"{case}: backing differs")


def parse(line):
    return dict(field.split("=", 1) for field in line.split())


def backing(record):
    return struct.pack("<192I", *(int(word, 16) for word in record["payload"].split(",")))


def verify(executable):
    lines = (ROOT / "gb10_results.txt").read_text().splitlines()
    if len(lines) != len(CASES):
        raise ValueError("wrong number of GB10 records")
    devices = {}
    for (case, (row, face, writes)), line in zip(CASES.items(), lines):
        device = parse(line)
        host = parse(subprocess.check_output([executable, case], text=True))
        identity = dict(case=case, dims="2x2x12", elem_bytes="16", x_bytes="16",
                        y=str(row), queried_layerface=str(face))
        if any(record[key] != value for record in (device, host) for key, value in identity.items()):
            raise ValueError(f"{case}: metadata differs")
        native = devices[case] = backing(device)
        verify_backing(case, native)
        if backing(host) != native or host["guards_intact"] != "1":
            raise ValueError(f"{case}: CPU backing differs from GB10 or a CPU guard changed")
        changed = sum(a != b for a, b in zip(native, SEED))
        if changed != (16 if writes else 0):
            raise ValueError(f"{case}: unexpected number of changed bytes")
        print(f"{case}: {changed} changed bytes, {768 - changed} unchanged bytes match GB10")

    for offset in ("first", "second"):
        case = f"clamp_{offset}"
        try:
            verify_backing(case, devices[f"wrong_face_{offset}"])
        except ValueError:
            print(f"{case}: actual GB10 wrong-face substitution rejected")
        else:
            raise ValueError(f"{case}: accepted the GB10 wrong-face result")

    for guard in ("prefix", "suffix"):
        result = subprocess.run([executable, f"corrupt_{guard}_guard"], capture_output=True, text=True)
        if result.returncode != 4 or "guard byte corruption detected" not in result.stderr:
            raise ValueError(f"{guard}: corruption control failed")
        print(f"{guard}: independent guard corruption rejected")


def run_installed(build_dir, config):
    options = ["--config", config] if config else []
    with tempfile.TemporaryDirectory(prefix="surface_cubemap_layered_low_y_write_face_isolation_") as temporary:
        root = Path(temporary)
        staged = root / "staged"
        relocated = root / "relocated"
        consumer = root / "consumer"
        subprocess.run(["cmake", "--install", build_dir, "--prefix", staged, *options], check=True)
        staged.rename(relocated)
        subprocess.run(["cmake", "-S", ROOT / "consumer", "-B", consumer,
                        f"-DCMAKE_PREFIX_PATH={relocated}", f"-DCMAKE_BUILD_TYPE={config}"], check=True)
        subprocess.run(["cmake", "--build", consumer, *options], check=True)
        verify(consumer / "surface_cubemap_layered_clamp_y_low_face_isolation_write_uint4_consumer")


if __name__ == "__main__":
    run_installed(*sys.argv[1:])
