"""Compare the five GB10 records with a relocated emulator consumer."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CASES = {
    "valid": (32, 0xC1010200),
    "clamp_first": (48, 0xC1010200),
    "clamp_second": (64, 0xC1010200),
    "zero_first": (48, 0),
    "zero_second": (64, 0),
}


def record(line):
    return dict(item.split("=", 1) for item in line.split())


def packed(row, key, words):
    return struct.pack(f"<{words}I", *(int(word, 16) for word in row[key].split(",")))


def compare(case, expected, actual):
    if packed(actual, "value", 4) != packed(expected, "value", 4):
        raise ValueError(f"{case}: read words differ")
    if packed(actual, "payload", 72) != packed(expected, "payload", 72):
        raise ValueError(f"{case}: backing bytes differ")


def verify(consumer):
    lines = (ROOT / "gb10_results.txt").read_text().splitlines()
    if len(lines) != len(CASES):
        raise SystemExit("Incorrect GB10 record count")
    baseline = struct.pack("<72I", *(
        0xC1000000 | layer << 16 | y << 12 | x << 8 | lane
        for layer in range(3) for y in range(2) for x in range(3) for lane in range(4)
    ))
    devices = {}
    hosts = {}
    for (case, (x_bytes, first_word)), line in zip(CASES.items(), lines):
        device = devices[case] = record(line)
        host = hosts[case] = record(subprocess.check_output([consumer, case], text=True))
        metadata = dict(case=case, dims="3x2x3", elem_bytes="16", x_bytes=str(x_bytes),
                        y="0", queried_layer="1")
        if any(row[key] != value for row in (device, host) for key, value in metadata.items()):
            raise SystemExit(f"{case}: metadata differs")
        expected = struct.pack("<4I", *(first_word + lane if first_word else 0 for lane in range(4)))
        if packed(device, "value", 4) != expected or packed(device, "payload", 72) != baseline:
            raise SystemExit(f"{case}: hardware output differs from fixture expectation")
        if host["guards_intact"] != "1":
            raise SystemExit(f"{case}: CPU guards changed")
        compare(case, device, host)
        print(f'{case}: exact words {device["value"]}, all 288 bytes match, CPU guards intact')

    for offset in ("first", "second"):
        for mode, other_mode in (("clamp", "zero"), ("zero", "clamp")):
            case = f"{mode}_{offset}"
            other = f"{other_mode}_{offset}"
            wrong_mode = dict(hosts[case], value=hosts[other]["value"])
            try:
                compare(case, devices[case], wrong_mode)
            except ValueError as exc:
                if str(exc) != f"{case}: read words differ":
                    raise
                print(f"{case}: {other_mode} substitution rejected")
            else:
                raise SystemExit(f"{case}: wrong-mode substitution passed")


    for guard in ("prefix", "suffix"):
        result = subprocess.run([consumer, f"corrupt_{guard}_guard"], capture_output=True, text=True)
        if result.returncode != 4 or "guard byte corruption detected" not in result.stderr:
            raise SystemExit(f"{guard}: corruption control failed")
        print(f"{guard}: corruption rejected")


def run_installed(build_dir, config):
    with tempfile.TemporaryDirectory(prefix="surface_high_x_read_") as temporary:
        root = Path(temporary)
        staged = root / "staged"
        relocated = root / "relocated"
        consumer = root / "consumer"
        config_args = ["--config", config] if config else []
        subprocess.run(["cmake", "--install", build_dir, "--prefix", str(staged),
                        *config_args], check=True)
        staged.rename(relocated)
        subprocess.run(["cmake", "-S", str(ROOT / "consumer"), "-B", str(consumer),
                        f"-DCMAKE_PREFIX_PATH={relocated}", f"-DCMAKE_BUILD_TYPE={config}"],
                       check=True)
        subprocess.run(["cmake", "--build", str(consumer), *config_args], check=True)
        binary_dir = consumer / config if (consumer / config).is_dir() else consumer
        verify(binary_dir / "surface_2d_layered_clamp_x_high_read_uint4_consumer")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(f"Usage: {sys.argv[0]} <build-dir> <config>")
    run_installed(*sys.argv[1:])
