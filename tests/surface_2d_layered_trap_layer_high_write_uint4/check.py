"""Validate the two GB10 Trap writes against relocated CPU consumers."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CASES = {"valid_layer": 2, "wrong_valid_layer": 1}
value = (0x11A2B3C4, 0x22D5E6F7, 0x3308192A, 0x443B4C5D)


def record(line):
    return dict(item.split("=", 1) for item in line.split())


def payload(row):
    return struct.pack("<72I", *(int(word, 16) for word in row["payload"].split(",")))


def compare(case, expected, actual):
    if actual["guards_intact"] != "1":
        raise ValueError(f"{case}: guard bytes differ")
    if payload(actual) != expected:
        raise ValueError(f"{case}: backing bytes differ")


def verify(consumer):
    lines = (ROOT / "gb10_results.txt").read_text().splitlines()
    if len(lines) != len(CASES):
        raise SystemExit("Incorrect GB10 record count")
    seed = [
        0xC1000000 | layer << 16 | y << 12 | x << 8 | word
        for layer in range(3) for y in range(2) for x in range(3) for word in range(4)
    ]
    devices = {}
    hosts = {}
    for (case, layer), line in zip(CASES.items(), lines):
        device = record(line)
        host = hosts[case] = record(subprocess.check_output([consumer, case], text=True))
        metadata = dict(case=case, dims="3x2x3", elem_bytes="16", x_bytes="16",
                        y="0", queried_layer=str(layer))
        if any(row[key] != want for row in (device, host) for key, want in metadata.items()):
            raise SystemExit(f"{case}: metadata differs")
        expected = seed.copy()
        offset = (layer * 6 + 1) * 4
        expected[offset:offset+4] = value
        expected_bytes = struct.pack("<72I", *expected)
        observed = devices[case] = payload(device)
        if observed != expected_bytes:
            raise SystemExit(f"{case}: GB10 backing differs from exact overwrite")
        compare(case, observed, host)
        print(f"{case}: 16 written bytes and 272 untouched bytes match GB10; CPU guards intact")

    case = "valid_layer"
    replacement = dict(hosts[case], payload=hosts["wrong_valid_layer"]["payload"])
    try:
        compare(case, devices[case], replacement)
    except ValueError as exc:
        if str(exc) != f"{case}: backing bytes differ":
            raise
        print("Wrong-layer backing substitution rejected")
    else:
        raise SystemExit("Wrong-layer backing substitution passed")

    for guard in ("prefix", "suffix"):
        result = subprocess.run([consumer, f"corrupt_{guard}_guard"], capture_output=True, text=True)
        if result.returncode != 4 or "guard byte corruption detected" not in result.stderr:
            raise SystemExit(f"{guard}: corruption control failed")
        print(f"{guard}: deliberate corruption rejected")


def run_installed(build_dir, config):
    with tempfile.TemporaryDirectory(prefix="surface_layer_high_write_") as temporary:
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
        verify(binary_dir / "surface_2d_layered_trap_layer_high_write_uint4_consumer")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(f"Usage: {sys.argv[0]} <build-dir> <config>")
    run_installed(*sys.argv[1:])
