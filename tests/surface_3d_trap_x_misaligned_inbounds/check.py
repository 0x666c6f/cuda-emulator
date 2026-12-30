#!/usr/bin/env python3
"""Relocated installed-consumer CPU replay for 3D in-bounds misaligned-X fail-closed contract (emulator-only; GB10 unmeasured)."""
from pathlib import Path
import hashlib
import resource
import shutil
import signal
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
EXPECTED_WORDS = tuple(
    0xB9000000 | (z << 16) | (y << 8) | x
    for z in range(3)
    for y in range(2)
    for x in range(3)
)
EXPECTED_PAYLOAD = ",".join(f"{w:08x}" for w in EXPECTED_WORDS)
EXPECTED_SHA = hashlib.sha256(struct.pack("<18I", *EXPECTED_WORDS)).hexdigest()
EXPECTED_BASELINE = (
    f"baseline_ok=1 guards_intact=1 dims=3x2x3 aligned_x_bytes=4 misaligned_x_bytes=5 y=1 z=1 "
    f"payload={EXPECTED_PAYLOAD} read_ptr={EXPECTED_PAYLOAD} read_val={EXPECTED_PAYLOAD}"
)
MUTATED_WORDS = list(EXPECTED_WORDS)
MUTATED_WORDS[10] = 0xC0DE0321  # (x=1, y=1, z=1)
MUTATED_PAYLOAD = ",".join(f"{w:08x}" for w in MUTATED_WORDS)

MISALIGNED_CASES = (
    "misaligned_write_explicit",
    "misaligned_read_ptr_explicit",
    "misaligned_read_val_explicit",
    "misaligned_write_default",
    "misaligned_read_ptr_default",
    "misaligned_read_val_default",
    "misaligned_clamp_write",
    "misaligned_zero_read",
)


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
    return build_dir / "surface_3d_trap_x_misaligned_inbounds_consumer"


def expect_misaligned_abort(exe: Path, case: str) -> None:
    res = subprocess.run([str(exe), case], capture_output=True)
    if res.returncode != -signal.SIGABRT or b"cuda_emu: misaligned surface byte offset" not in res.stderr:
        raise SystemExit(
            f"{case}: expected SIGABRT + 'cuda_emu: misaligned surface byte offset', "
            f"got rc={res.returncode}, stderr={res.stderr!r}"
        )


def main() -> int:
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        raise SystemExit(f"usage: {sys.argv[0]} <build-dir> [config]")
    build_dir = Path(sys.argv[1]).resolve()
    config = sys.argv[2] if len(sys.argv) == 3 else ""

    resource.setrlimit(
        resource.RLIMIT_CORE,
        (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0),
    )

    with tempfile.TemporaryDirectory(prefix="surf3d_misalign_inbounds_reloc_") as tmp:
        workdir = Path(tmp)
        relocated = install_relocated(build_dir, config, workdir)
        exe = build_consumer(relocated, config, workdir)

        # 1. All 18 baseline words (72B) + both 16B guard regions.
        base_out = run_cmd([str(exe), "baseline"]).stdout.strip()
        if base_out != EXPECTED_BASELINE:
            raise SystemExit(f"baseline mismatch:\n  got:      {base_out}\n  expected: {EXPECTED_BASELINE}")

        # 2. All 8 isolated in-bounds misaligned-X (x=5 B, y=1, z=1) fail-closed aborts.
        for case in MISALIGNED_CASES:
            expect_misaligned_abort(exe, case)

        # 3. Prefix guard corruption control.
        guard_ctrl = subprocess.run([str(exe), "corrupt_prefix_guard"], capture_output=True, text=True)
        if guard_ctrl.returncode != 4 or "guard byte corruption detected" not in guard_ctrl.stderr:
            raise SystemExit(
                f"prefix guard control not caught: rc={guard_ctrl.returncode}, stderr={guard_ctrl.stderr!r}"
            )

        # 4. Both aligned in-bounds controls (x=4 B, y=1, z=1): succeed cleanly.
        controls = (
            (
                "aligned_control_write",
                f"completed case=aligned_control_write out=cafebabe slice1_y1_x1_cell=c0de0321 "
                f"guards_intact=1 payload={MUTATED_PAYLOAD}",
            ),
            (
                "aligned_control_read",
                f"completed case=aligned_control_read out=b9010101 slice1_y1_x1_cell=b9010101 "
                f"guards_intact=1 payload={EXPECTED_PAYLOAD}",
            ),
        )
        for ctrl, expected in controls:
            res = subprocess.run([str(exe), ctrl], capture_output=True, text=True)
            if res.returncode == -signal.SIGABRT:
                raise SystemExit(f"aligned control {ctrl} unexpectedly aborted")
            if res.returncode != 0 or res.stdout.strip() != expected:
                raise SystemExit(
                    f"aligned control {ctrl} mismatch:\n  rc={res.returncode}\n"
                    f"  got:      {res.stdout.strip()}\n  expected: {expected}"
                )

    print(
        f"PASS (contract=EMU_ONLY_FAIL_CLOSED; hardware_evidence=UNMEASURED_ON_GB10): "
        f"3D in-bounds misaligned-X (x=5 B, y=1, z=1) verified 18/18 baseline words (72/72 B, "
        f"SHA-256 {EXPECTED_SHA[:16]}, both 16B guard regions intact); 8/8 isolated fail-closed "
        f"misaligned aborts caught; 1/1 prefix guard control caught; 2/2 aligned controls (x=4 B) succeeded"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
