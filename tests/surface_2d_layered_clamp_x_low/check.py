#!/usr/bin/env python3
"""Relocated installed-consumer replay for 2D layered Clamp first-negative-X read (x=-4 B, y=1, layer=2)."""
from pathlib import Path
import hashlib
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
EXPECTED_WORDS = tuple(
    0xA8000000 | (layer << 16) | (y << 8) | x
    for layer in range(3)
    for y in range(2)
    for x in range(3)
)
EXPECTED_PAYLOAD = ",".join(f"{w:08x}" for w in EXPECTED_WORDS)
EXPECTED_SHA = hashlib.sha256(struct.pack("<18I", *EXPECTED_WORDS)).hexdigest()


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
    return build_dir / "surface_2d_layered_clamp_x_low_consumer"


def main() -> int:
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        raise SystemExit(f"usage: {sys.argv[0]} <build-dir> [config]")
    build_dir = Path(sys.argv[1]).resolve()
    config = sys.argv[2] if len(sys.argv) == 3 else ""

    with tempfile.TemporaryDirectory(prefix="surf2d_layered_clamp_x_low_reloc_") as tmp:
        workdir = Path(tmp)
        relocated = install_relocated(build_dir, config, workdir)
        exe = build_consumer(relocated, config, workdir)

        want_nominal = (
            f"case=clamp_x_low dims=3x2x3 first_legal_x_bytes=0 queried_x_bytes=-4 y=1 layer=2 "
            f"out_ptr=a8020100 out_val=a8020100 guards_intact=1 payload={EXPECTED_PAYLOAD}"
        )
        got_nominal = run_cmd([str(exe), "clamp_x_low"]).stdout.strip()
        if got_nominal != want_nominal:
            raise SystemExit(f"nominal mismatch:\n  got:  {got_nominal}\n  want: {want_nominal}")

        guard_ctrl = subprocess.run([str(exe), "corrupt_prefix_guard"], capture_output=True, text=True)
        if guard_ctrl.returncode != 4 or "guard byte corruption detected" not in guard_ctrl.stderr:
            raise SystemExit(f"prefix guard control not caught: rc={guard_ctrl.returncode}")

        want_wrong_axis = (
            f"case=wrong_axis_control dims=3x2x3 first_legal_x_bytes=0 queried_x_bytes=4 y=1 layer=2 "
            f"out_ptr=a8020101 out_val=a8020101 guards_intact=1 payload={EXPECTED_PAYLOAD}"
        )
        got_wrong_axis = run_cmd([str(exe), "wrong_axis_control"]).stdout.strip()
        if got_wrong_axis != want_wrong_axis or "out_ptr=a8020100" in got_wrong_axis:
            raise SystemExit(f"wrong-axis control mismatch: {got_wrong_axis}")

        want_zero = (
            f"case=zero_substitution dims=3x2x3 first_legal_x_bytes=0 queried_x_bytes=-4 y=1 layer=2 "
            f"out_ptr=00000000 out_val=00000000 guards_intact=1 payload={EXPECTED_PAYLOAD}"
        )
        got_zero = run_cmd([str(exe), "zero_substitution"]).stdout.strip()
        if got_zero != want_zero or "out_ptr=a8020100" in got_zero:
            raise SystemExit(f"zero substitution control mismatch: {got_zero}")

    print(
        f"PASS: 2D layered Clamp x-low (x=-4 B, y=1, layer=2) returned exact x=0 word "
        f"a8020100 for both pointer-out and value-return surf2DLayeredread; 18/18 backing words "
        f"(72/72 B, SHA-256 {EXPECTED_SHA[:16]}) and both 16B guard regions intact; 1/1 prefix-guard "
        f"control caught; 2/2 substitution controls (wrong-axis x=4 B -> a8020101, Zero=00000000) rejected"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
