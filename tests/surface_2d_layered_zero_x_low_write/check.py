#!/usr/bin/env python3
"""Relocated installed-consumer replay for 2D layered Zero-mode negative-X writes (x=-4 B,-8 B) vs GB10 job 1318."""
from pathlib import Path
import hashlib
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def parse_kv(line: str) -> dict[str, str]:
    out = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def load_gb10(path: Path) -> dict[str, dict[str, str]]:
    cases = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("case="):
            kv = parse_kv(line)
            cases[kv["case"]] = kv
    return cases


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
    return build_dir / "surface_2d_layered_zero_x_low_write_consumer"


def main() -> int:
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        raise SystemExit(f"usage: {sys.argv[0]} <build-dir> [config]")
    build_dir = Path(sys.argv[1]).resolve()
    config = sys.argv[2] if len(sys.argv) == 3 else ""

    gb10 = load_gb10(ROOT / "gb10_results.txt")
    for req in ("valid_write", "zero_neg_x_write", "clamp_substitution"):
        assert req in gb10, f"missing {req} in gb10_results.txt"

    keys = (
        "dims", "first_x_bytes", "neg1_x_bytes", "neg2_x_bytes", "y", "layer",
        "target_word", "payload",
    )

    with tempfile.TemporaryDirectory(prefix="surf2d_layered_zero_x_low_write_reloc_") as tmp:
        workdir = Path(tmp)
        relocated = install_relocated(build_dir, config, workdir)
        exe = build_consumer(relocated, config, workdir)

        for case_name in ("valid_write", "zero_neg_x_write", "clamp_substitution"):
            got = parse_kv(run_cmd([str(exe), case_name]).stdout.strip())
            if got.get("guards_intact") != "1":
                raise SystemExit(f"{case_name}: CPU guards_intact != 1")
            for k in keys:
                if got.get(k) != gb10[case_name].get(k):
                    raise SystemExit(
                        f"mismatch in {case_name}.{k}: emu={got.get(k)} gb10={gb10[case_name].get(k)}"
                    )

        guard_ctrl = subprocess.run([str(exe), "corrupt_prefix_guard"], capture_output=True, text=True)
        if guard_ctrl.returncode != 4 or "guard byte corruption detected" not in guard_ctrl.stderr:
            raise SystemExit(f"prefix guard control not caught: rc={guard_ctrl.returncode}")

    valid = gb10["valid_write"]
    zero = gb10["zero_neg_x_write"]
    clamp = gb10["clamp_substitution"]
    assert valid["target_word"] == "6c73d45f" and zero["target_word"] == "6c73d45f"
    assert zero["payload"] == valid["payload"]
    assert clamp["target_word"] == "b7a69584" and clamp["payload"] != zero["payload"]

    valid_sha = hashlib.sha256(struct.pack("<18I", *[int(w, 16) for w in zero["payload"].split(",")])).hexdigest()
    clamp_sha = hashlib.sha256(struct.pack("<18I", *[int(w, 16) for w in clamp["payload"].split(",")])).hexdigest()
    print(
        f"PASS: 2D layered Zero-mode negative-X writes (x=-4 B,-8 B, y=1, layer=1) matched GB10 job 1318 "
        f"bit-exact (dropped b7a69584; valid first-col write -> 6c73d45f; 18/18 words SHA-256 "
        f"{valid_sha[:16]}); Clamp control distinct (b7a69584, SHA-256 {clamp_sha[:16]}); CPU unpadded "
        f"64B guards intact & prefix-guard caught (rc=4)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
