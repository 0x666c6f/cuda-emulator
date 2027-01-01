"""Verify exact adjacent-layer Trap reads and guarded backing."""
from pathlib import Path
import subprocess
import sys
import tempfile

CASES = (("cube_zero", 1, 0xC1010100), ("cube_one", 7, 0xC1070100))
SEED = [
    0xC1000000 | face << 16 | row << 12 | col << 8 | lane
    for face in range(12) for row in range(2) for col in range(2) for lane in range(4)
]


def words(field):
    return [int(word, 16) for word in field.split(",")]

ROOT = Path(__file__).resolve().parent


def parse(line, case, face, first, *, guarded):
    fields = line.split()
    record = dict(field.split("=", 1) for field in fields)
    identity = dict(case=case, dims="2x2x12", elem_bytes="16", x_bytes="16",
                    y="0", queried_layerface=str(face))
    if guarded:
        identity["guards_intact"] = "1"
    if len(fields) != len(identity) + 2 or record.keys() != (identity.keys() | {"value", "payload"}):
        raise ValueError(f"{case}: wrong capture fields")
    if any(record[key] != value for key, value in identity.items()):
        raise ValueError(f"{case}: coordinates or guards differ")
    result = words(record["value"]), words(record["payload"])
    if result != (list(range(first, first + 4)), SEED):
        raise ValueError(f"{case}: wrong returned words or backing data")
    return result


def verify(executable):
    lines = (ROOT / "gb10_results.txt").read_text().splitlines()
    if len(lines) != len(CASES):
        raise ValueError("wrong number of native records")
    native_results, cpu_results = {}, {}
    for (case, face, first), line in zip(CASES, lines):
        native_results[face] = parse(line, case, face, first, guarded=False)
        cpu_line = subprocess.check_output([executable, case], text=True)
        cpu_results[face] = parse(cpu_line, case, face, first, guarded=True)
        if cpu_results[face] != native_results[face]:
            raise ValueError(f"{case}: native and CPU data differ")
        print(f"{case}: {first:08x}–{first + 3:08x} and all 768 backing bytes match GB10; CPU guards intact")

    for (_, face, _), (_, other_face, _) in zip(CASES, reversed(CASES)):
        if (native_results[other_face] == cpu_results[face]
                or cpu_results[other_face] == native_results[face]):
            raise ValueError(f"face {face}: accepted face {other_face} read")
        print(f"face {face}: both native and CPU face {other_face} substitutions rejected")
    for guard in ("prefix", "suffix"):
        result = subprocess.run([executable, f"corrupt_{guard}_guard"], capture_output=True, text=True)
        if result.returncode != 4 or "guard byte corruption detected" not in result.stderr:
            raise ValueError(f"{guard}: corruption control failed")
        print(f"{guard}: independent corruption rejected")



def run_installed(build_dir, config):
    options = ["--config", config] if config else []
    with tempfile.TemporaryDirectory(prefix="surface_cubemap_layered_interior_face_layer_isolation_read_") as temporary:
        root = Path(temporary)
        staged = root / "staged"
        relocated = root / "relocated"
        consumer = root / "consumer"
        subprocess.run(["cmake", "--install", build_dir, "--prefix", staged, *options], check=True)
        staged.rename(relocated)
        subprocess.run(["cmake", "-S", ROOT / "consumer", "-B", consumer,
                        f"-DCMAKE_PREFIX_PATH={relocated}", f"-DCMAKE_BUILD_TYPE={config}"], check=True)
        subprocess.run(["cmake", "--build", consumer, *options], check=True)
        verify(consumer / "surface_cubemap_layered_trap_interior_face_layer_isolation_read_uint4_consumer")


if __name__ == "__main__":
    run_installed(*sys.argv[1:])
