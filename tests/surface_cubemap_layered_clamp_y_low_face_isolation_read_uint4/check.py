"""Compare complete GB10 records and independent CPU guard faults."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent

CASES = {
    "wrong_face_first": (-1, 0xC1080100),
    "wrong_face_second": (-2, 0xC1080100),
    "valid": (0, 0xC1070100),
    "clamp_first": (-1, 0xC1070100),
    "clamp_second": (-2, 0xC1070100),
    "zero_first": (-1, 0),
    "zero_second": (-2, 0),
}
SEED = struct.pack("<192I", *(
    0xC1000000 | layer << 16 | row << 12 | col << 8 | lane
    for layer in range(12) for row in range(2) for col in range(2) for lane in range(4)
))


def parse(line):
    return dict(field.split("=", 1) for field in line.split())


def packed(record, key, words):
    return struct.pack(f"<{words}I", *(int(word, 16) for word in record[key].split(",")))


def compare(case, expected, actual):
    if packed(actual, "value", 4) != packed(expected, "value", 4):
        raise ValueError(f"{case}: read words differ")
    if packed(actual, "payload", 192) != packed(expected, "payload", 192):
        raise ValueError(f"{case}: backing bytes differ")


def verify(executable):
    lines = (ROOT / "gb10_results.txt").read_text().splitlines()
    if len(lines) != len(CASES):
        raise ValueError("wrong number of capture records")
    devices = {}
    hosts = {}
    for (case, (row, first_word)), line in zip(CASES.items(), lines):
        device = devices[case] = parse(line)
        host = hosts[case] = parse(subprocess.check_output([executable, case], text=True))
        identity = dict(case=case, dims="2x2x12", elem_bytes="16", x_bytes="16",
                        y=str(row), queried_layerface="8" if case.startswith("wrong_face_") else "7")
        if any(record[key] != value for record in (device, host) for key, value in identity.items()):
            raise ValueError(f"{case}: metadata differs")
        expected = struct.pack("<4I", *(first_word + lane if first_word else 0 for lane in range(4)))
        if packed(device, "value", 4) != expected or packed(device, "payload", 192) != SEED:
            raise ValueError(f"{case}: GB10 result differs from the frozen fixture expectation")
        if host["guards_intact"] != "1":
            raise ValueError(f"{case}: CPU guards changed")
        compare(case, device, host)
        print(f'{case}: {device["value"]} and all 768 backing bytes match GB10')

    for offset in ("first", "second"):
        clamp = f"clamp_{offset}"
        wrong = dict(hosts[clamp], value=hosts[f"wrong_face_{offset}"]["value"])
        try:
            compare(clamp, devices[clamp], wrong)
        except ValueError as exc:
            if str(exc) != f"{clamp}: read words differ":
                raise
            print(f"{clamp}: wrong-face substitution rejected")
        else:
            raise ValueError(f"{clamp}: wrong-face substitution accepted")

    for guard in ("prefix", "suffix"):
        result = subprocess.run([executable, f"corrupt_{guard}_guard"], capture_output=True, text=True)
        if result.returncode != 4 or "guard byte corruption detected" not in result.stderr:
            raise ValueError(f"{guard}: corruption control failed")
        print(f"{guard}: independent guard corruption rejected")


def run_installed(build_dir, config):
    options = ["--config", config] if config else []
    with tempfile.TemporaryDirectory(prefix="surface_cubemap_layered_low_y_face_isolation_") as temporary:
        root = Path(temporary)
        staged = root / "staged"
        relocated = root / "relocated"
        consumer = root / "consumer"
        subprocess.run(["cmake", "--install", build_dir, "--prefix", staged, *options], check=True)
        staged.rename(relocated)
        subprocess.run(["cmake", "-S", ROOT / "consumer", "-B", consumer,
                        f"-DCMAKE_PREFIX_PATH={relocated}", f"-DCMAKE_BUILD_TYPE={config}"], check=True)
        subprocess.run(["cmake", "--build", consumer, *options], check=True)
        verify(consumer / "surface_cubemap_layered_clamp_y_low_face_isolation_read_uint4_consumer")


if __name__ == "__main__":
    run_installed(*sys.argv[1:])
