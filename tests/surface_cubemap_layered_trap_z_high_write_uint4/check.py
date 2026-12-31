"""Check Trap diagnostics and shared backing even after an emulator abort."""
from pathlib import Path
import resource
import signal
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


def expected_write(column, row):
    offset = (11 * 4 + row * 2 + column) * 16
    return SEED[:offset] + PAYLOAD + SEED[offset + 16:]


def verify_memory(raw, expected):
    if len(raw) != 960 or raw[96:864] != expected:
        raise ValueError("backing bytes differ")
    if raw[:96] != PREFIX:
        raise ValueError("prefix guard differs")
    if raw[864:] != SUFFIX:
        raise ValueError("suffix guard differs")


def run(executable, path, x, y, face, fault="clean", trapped=False):
    path.write_bytes(PREFIX + SEED + SUFFIX)
    result = subprocess.run([executable, path, str(x), str(y), str(face), fault], capture_output=True)
    if trapped:
        if result.returncode != -signal.SIGABRT or b"cuda_emu: surface boundary trap" not in result.stderr:
            raise ValueError(f"X={x}, Y={y}, face={face}: expected a surface boundary abort, got {result.returncode}")
    elif result.returncode:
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
CASES = (
    ("high_face_one", 16, 0, 12, 700),
    ("high_face_two", 16, 0, 13, 700),
    ("wrong_axis", 32, 0, 11, 700),
    ("legal", 16, 0, 11, 0),
    ("transposed", 0, 1, 11, 0),
)


def verify(executable):
    lines = (ROOT / "gb10_results.txt").read_text().splitlines()
    if len(lines) != len(CASES):
        raise ValueError("wrong number of GB10 records")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix="cubemap_trap_compare_") as temporary:
        path = Path(temporary) / "backing.bin"
        for (case, x, y, face, status), line in zip(CASES, lines):
            record = dict(field.split("=", 1) for field in line.split())
            identity = dict(case=case, dims="2x2x12", elem_bytes="16", x_bytes=str(x), y=str(y),
                            queried_layerface=str(face), sync_status=str(status))
            if record.keys() != (identity.keys() | ({"payload"} if not status else set())):
                raise ValueError(f"{case}: missing or unexpected capture fields")
            if any(record[key] != value for key, value in identity.items()):
                raise ValueError(f"{case}: native metadata or status differs")
            cpu = run(executable, path, x, y, face, trapped=bool(status))
            if status:
                verify_memory(cpu, SEED)
                print(f"{case}: GB10 illegal address 700; CPU boundary abort preserved 768 bytes and both guards")
            else:
                native = struct.pack("<192I", *(int(word, 16) for word in record["payload"].split(",")))
                expected = expected_write(x // 16, y)
                if native != expected or sum(a != b for a, b in zip(native, SEED)) != 16:
                    raise ValueError(f"{case}: native backing differs")
                verify_memory(cpu, native)
                if case == "transposed":
                    expect_rejection(cpu, expected_write(1, 0), "backing bytes differ")
                print(f"{case}: exact 16 changed and 752 untouched bytes match GB10")
        for guard in ("prefix", "suffix"):
            expect_rejection(run(executable, path, 16, 0, 11, guard), expected_write(1, 0),
                             f"{guard} guard differs")
            print(f"{guard}: independent corruption rejected")



def run_installed(build_dir, config):
    options = ["--config", config] if config else []
    with tempfile.TemporaryDirectory(prefix="surface_cubemap_layered_high_face_trap_write_") as temporary:
        root = Path(temporary)
        staged = root / "staged"
        relocated = root / "relocated"
        consumer = root / "consumer"
        subprocess.run(["cmake", "--install", build_dir, "--prefix", staged, *options], check=True)
        staged.rename(relocated)
        subprocess.run(["cmake", "-S", ROOT / "consumer", "-B", consumer,
                        f"-DCMAKE_PREFIX_PATH={relocated}", f"-DCMAKE_BUILD_TYPE={config}"], check=True)
        subprocess.run(["cmake", "--build", consumer, *options], check=True)
        verify(consumer / "surface_cubemap_layered_trap_z_high_write_uint4")


if __name__ == "__main__":
    run_installed(*sys.argv[1:])
