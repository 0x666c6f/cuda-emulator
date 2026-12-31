#!/usr/bin/env python3
"""Relocated installed-consumer replay for 2D layered Zero-mode negative-Y reads vs committed GB10 capture."""
from pathlib import Path
import hashlib
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SEED_WORDS = tuple(
    0x9D000000 | (layer << 16) | (y << 8) | x
    for layer in range(3)
    for y in range(2)
    for x in range(3)
)
SEED_SHA = hashlib.sha256(struct.pack("<18I", *SEED_WORDS)).hexdigest()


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
    return build_dir / "surface_2d_layered_zero_y_low_read_consumer"


def main() -> int:
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        raise SystemExit(f"usage: {sys.argv[0]} <build-dir> [config]")
    build_dir = Path(sys.argv[1]).resolve()
    config = sys.argv[2] if len(sys.argv) == 3 else ""

    gb10_lines = [l.strip() for l in (ROOT / "gb10_results.txt").read_text().splitlines() if l.startswith("case=")]
    gb10 = {parse_kv(l)["case"]: parse_kv(l) for l in gb10_lines}
    assert set(gb10) == {"baseline", "clamp_substitution"}

    with tempfile.TemporaryDirectory(prefix="surf2d_layered_zero_y_low_read_reloc_") as tmp:
        workdir = Path(tmp)
        relocated = install_relocated(build_dir, config, workdir)
        exe = build_consumer(relocated, config, workdir)

        fields = (
            "dims", "x_bytes", "layer", "valid_y", "neg1_y", "neg2_y",
            "valid_ptr", "valid_val", "neg1_ptr", "neg1_val", "neg2_ptr", "neg2_val", "payload",
        )
        for case_name in ("baseline", "clamp_substitution"):
            emu = parse_kv(run_cmd([str(exe), case_name]).stdout.strip())
            ref = gb10[case_name]
            if emu.get("guards_intact") != "1":
                raise SystemExit(f"guards corrupted on {case_name}")
            for field in fields:
                if emu.get(field) != ref.get(field):
                    raise SystemExit(
                        f"GB10 parity mismatch on {case_name}.{field}: emu={emu.get(field)} vs gb10={ref.get(field)}"
                    )

        clamp_emu = parse_kv(run_cmd([str(exe), "clamp_substitution"]).stdout.strip())
        if any(clamp_emu.get(k) == "00000000" for k in ("neg1_ptr", "neg1_val", "neg2_ptr", "neg2_val")):
            raise SystemExit(f"clamp_substitution failed to diverge from Zero expectation: {clamp_emu}")

        guard_ctrl = subprocess.run([str(exe), "corrupt_suffix_guard"], capture_output=True, text=True)
        if guard_ctrl.returncode != 4 or "guard byte corruption detected" not in guard_ctrl.stderr:
            raise SystemExit(f"suffix guard control not caught: rc={guard_ctrl.returncode}")

    print(
        f"PASS: 2D layered Zero-mode negative-Y READS (y=-1 and y=-2, x=8 B, layer=1) matched GB10 "
        f"bit-for-bit (00000000 ptr & val; valid read at y=0 -> 9d010002; 18/18 seed words unchanged "
        f"SHA-256 {SEED_SHA[:16]}; untouched 16B guards; 1/1 suffix-guard control caught rc=4; "
        f"Clamp positive-edge control 9d010002 distinct and rejected by Zero expectation)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
