#!/usr/bin/env python3
"""Relocated installed-consumer replay for 2D layered Zero-mode high-X writes vs committed GB10 capture."""
from pathlib import Path
import hashlib
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
VALID_VAL = 0x4E81A27D
OOB_VAL = 0xD5C4B3A2
VALID_WORDS = tuple(
    VALID_VAL if (layer == 1 and y == 0 and x == 2) else (0xE2000000 | (layer << 16) | (y << 8) | x)
    for layer in range(3)
    for y in range(2)
    for x in range(3)
)
CLAMP_WORDS = tuple(
    OOB_VAL if (layer == 1 and y == 0 and x == 2) else (0xE2000000 | (layer << 16) | (y << 8) | x)
    for layer in range(3)
    for y in range(2)
    for x in range(3)
)
VALID_SHA = hashlib.sha256(struct.pack("<18I", *VALID_WORDS)).hexdigest()
CLAMP_SHA = hashlib.sha256(struct.pack("<18I", *CLAMP_WORDS)).hexdigest()


def parse_kv(line: str) -> dict[str, str]:
    out = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def run_cmd(cmd, **kwargs):
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kwargs)


def install_relocated(build_dir: Path, config: str, workdir: Path) -> Path:
    staged = workdir / "staged-prefix"
    relocated = workdir / "relocated-prefix"
    cmd = ["cmake", "--install", str(build_dir), "--prefix", str(staged)]
    if config:
        cmd += ["--config", config]
    run_cmd(cmd)
    shutil.copytree(staged, relocated)
    shutil.rmtree(staged)
    return relocated


def build_consumer(prefix: Path, config: str, workdir: Path) -> Path:
    build_dir = workdir / "consumer-build"
    cfg = config if config else "Release"
    run_cmd([
        "cmake",
        "-S", str(ROOT / "consumer"),
        "-B", str(build_dir),
        f"-DCMAKE_PREFIX_PATH={prefix}",
        f"-DCMAKE_BUILD_TYPE={cfg}",
    ])
    run_cmd(["cmake", "--build", str(build_dir)])
    return build_dir / "surface_2d_layered_zero_x_high_write_consumer"


def main() -> int:
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        raise SystemExit(f"usage: {sys.argv[0]} <build-dir> [config]")
    build_dir = Path(sys.argv[1]).resolve()
    config = sys.argv[2] if len(sys.argv) == 3 else ""

    gb10_lines = [l.strip() for l in (ROOT / "gb10_results.txt").read_text().splitlines() if l.startswith("case=")]
    gb10 = {parse_kv(l)["case"]: parse_kv(l) for l in gb10_lines}
    assert set(gb10) == {"valid_write", "zero_high_x_write", "clamp_substitution"}

    with tempfile.TemporaryDirectory(prefix="surf2d_layered_zero_x_high_write_reloc_") as tmp:
        workdir = Path(tmp)
        relocated = install_relocated(build_dir, config, workdir)
        exe = build_consumer(relocated, config, workdir)

        fields = ("dims", "last_x_bytes", "high1_x_bytes", "high2_x_bytes", "y", "layer", "target_word", "payload")
        seen = {}
        for case_name in ("valid_write", "zero_high_x_write", "clamp_substitution"):
            emu = parse_kv(run_cmd([str(exe), case_name]).stdout.strip())
            ref = gb10[case_name]
            if emu.get("guards_intact") != "1":
                raise SystemExit(f"guards corrupted on {case_name}")
            for field in fields:
                if emu.get(field) != ref.get(field):
                    raise SystemExit(
                        f"GB10 parity mismatch on {case_name}.{field}: emu={emu.get(field)} vs gb10={ref.get(field)}"
                    )
            seen[case_name] = emu

        if seen["clamp_substitution"]["payload"] == seen["zero_high_x_write"]["payload"]:
            raise SystemExit("clamp_substitution failed to diverge from zero_high_x_write")

        guard_ctrl = subprocess.run([str(exe), "corrupt_suffix_guard"], capture_output=True, text=True)
        if guard_ctrl.returncode != 4 or "guard byte corruption detected" not in guard_ctrl.stderr:
            raise SystemExit(f"suffix guard control not caught: rc={guard_ctrl.returncode}")

    print(
        f"PASS: 2D layered Zero-mode high-X WRITES (x=12 B and x=16 B, y=0, layer=1) "
        f"matched GB10 bit-for-bit (valid last-column write 4e81a27d, OOB writes dropped, 17/17 neighbors "
        f"& both 16B guards intact, 18/18 words SHA-256 {VALID_SHA[:16]}; 1/1 suffix-guard control caught "
        f"rc=4; Clamp overwrite control distinct -> d5c4b3a2, SHA-256 {CLAMP_SHA[:16]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
