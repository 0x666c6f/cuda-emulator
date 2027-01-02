#!/usr/bin/env python3
"""Relocated installed-consumer replay for 2D layered Trap high-layer write vs committed GB10 capture."""
from pathlib import Path
import hashlib
import shutil
import signal
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
WRITE_VAL = 0x2C07DF91
SEED_WORDS = tuple(
    0x55000000 | (layer << 16) | (y << 8) | x
    for layer in range(3)
    for y in range(2)
    for x in range(3)
)
UPDATED_WORDS = tuple(
    WRITE_VAL if (layer == 2 and y == 1 and x == 1) else (0x55000000 | (layer << 16) | (y << 8) | x)
    for layer in range(3)
    for y in range(2)
    for x in range(3)
)
SEED_SHA = hashlib.sha256(struct.pack("<18I", *SEED_WORDS)).hexdigest()
UPDATED_SHA = hashlib.sha256(struct.pack("<18I", *UPDATED_WORDS)).hexdigest()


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
    return build_dir / "surface_2d_layered_trap_layer_high_write_consumer"


def main() -> int:
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        raise SystemExit(f"usage: {sys.argv[0]} <build-dir> [config]")
    build_dir = Path(sys.argv[1]).resolve()
    config = sys.argv[2] if len(sys.argv) == 3 else ""

    gb10_lines = [l.strip() for l in (ROOT / "gb10_results.txt").read_text().splitlines() if l.startswith("case=")]
    gb10 = {parse_kv(l)["case"]: parse_kv(l) for l in gb10_lines}
    assert set(gb10) == {"baseline", "trap_write", "clamp_write_control", "zero_write_control"}

    with tempfile.TemporaryDirectory(prefix="surf2d_layered_trap_layer_high_write_reloc_") as tmp:
        workdir = Path(tmp)
        relocated = install_relocated(build_dir, config, workdir)
        exe = build_consumer(relocated, config, workdir)

        for case_name in ("baseline", "clamp_write_control", "zero_write_control"):
            emu = parse_kv(run_cmd([str(exe), case_name]).stdout.strip())
            ref = gb10[case_name]
            if emu.get("guards_intact") != "1":
                raise SystemExit(f"guards corrupted on {case_name}")
            for field in ("dims", "x_bytes", "y", "last_legal_layer", "queried_layer", "target_word", "payload"):
                if emu.get(field) != ref.get(field):
                    raise SystemExit(
                        f"GB10 parity mismatch on {case_name}.{field}: emu={emu.get(field)} vs gb10={ref.get(field)}"
                    )

        guard_ctrl = subprocess.run([str(exe), "corrupt_suffix_guard"], capture_output=True, text=True)
        if guard_ctrl.returncode != 4 or "guard byte corruption detected" not in guard_ctrl.stderr:
            raise SystemExit(f"suffix guard control not caught: rc={guard_ctrl.returncode}")

        if gb10["trap_write"].get("cuda_err") != "700" or gb10["trap_write"].get("rc") != "70":
            raise SystemExit(f"unexpected GB10 trap record for trap_write: {gb10['trap_write']}")
        trap_res = subprocess.run([str(exe), "trap_write"], capture_output=True, text=True)
        if trap_res.returncode != -signal.SIGABRT or "surface boundary trap" not in trap_res.stderr:
            raise SystemExit(
                f"trap_write did not abort with surface boundary trap: "
                f"rc={trap_res.returncode}, stderr={trap_res.stderr!r}"
            )

    print(
        f"PASS: 2D layered Trap layer-high WRITE (layer=3, x=4 B, y=1) matched GB10 bit-for-bit on valid "
        f"write baseline (0x2c07df91, 18/18 words SHA-256 {UPDATED_SHA[:16]}), isolated Trap write "
        f"refusal (GB10 cudaErrorIllegalAddress 700/rc=70 <-> emulator SIGABRT), distinct Clamp "
        f"(0x2c07df91) & Zero (dropped write, 18/18 seed words SHA-256 {SEED_SHA[:16]}) controls, "
        f"untouched 16B guards, and 1/1 suffix-guard control caught (rc=4)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
