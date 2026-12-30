#!/usr/bin/env python3
"""Relocated installed-consumer replay for 2D layered Zero-mode high-layer reads (layer=3,4) vs GB10 job 1260."""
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
    return build_dir / "surface_2d_layered_zero_layer_high_read_consumer"


def main() -> int:
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        raise SystemExit(f"usage: {sys.argv[0]} <build-dir> [config]")
    build_dir = Path(sys.argv[1]).resolve()
    config = sys.argv[2] if len(sys.argv) == 3 else ""

    gb10 = load_gb10(ROOT / "gb10_results.txt")
    assert "baseline" in gb10 and "clamp_substitution" in gb10

    keys = (
        "dims", "x_bytes", "y", "last_layer", "high1_layer", "high2_layer",
        "last_ptr", "last_val", "high1_ptr", "high1_val", "high2_ptr", "high2_val",
        "payload",
    )

    with tempfile.TemporaryDirectory(prefix="surf2d_layered_zero_layer_high_read_reloc_") as tmp:
        workdir = Path(tmp)
        relocated = install_relocated(build_dir, config, workdir)
        exe = build_consumer(relocated, config, workdir)

        for case_name in ("baseline", "clamp_substitution"):
            got = parse_kv(run_cmd([str(exe), case_name]).stdout.strip())
            if got.get("guards_intact") != "1":
                raise SystemExit(f"{case_name}: guards_intact != 1")
            for k in keys:
                if got.get(k) != gb10[case_name].get(k):
                    raise SystemExit(
                        f"mismatch in {case_name}.{k}: emu={got.get(k)} gb10={gb10[case_name].get(k)}"
                    )

        guard_ctrl = subprocess.run([str(exe), "corrupt_suffix_guard"], capture_output=True, text=True)
        if guard_ctrl.returncode != 4 or "guard byte corruption detected" not in guard_ctrl.stderr:
            raise SystemExit(f"suffix guard control not caught: rc={guard_ctrl.returncode}")

    base = gb10["baseline"]
    clamp = gb10["clamp_substitution"]
    assert base["last_ptr"] == "e5020101" and base["last_val"] == "e5020101"
    assert base["high1_ptr"] == "00000000" and base["high1_val"] == "00000000"
    assert base["high2_ptr"] == "00000000" and base["high2_val"] == "00000000"
    assert clamp["high1_ptr"] == "e5020101" and clamp["high2_ptr"] == "e5020101"
    assert clamp["high1_ptr"] != base["high1_ptr"]

    words = [int(w, 16) for w in base["payload"].split(",")]
    sha = hashlib.sha256(struct.pack("<18I", *words)).hexdigest()
    print(
        f"PASS: 2D layered Zero-mode high-layer reads (layer=3,4, x=4 B, y=1) matched GB10 job 1260 "
        f"bit-exact (00000000 ptr & val; last valid layer=2 -> e5020101; 18/18 backing words SHA-256 "
        f"{sha[:16]}, both 16B guards intact); Clamp control distinct (e5020101); suffix-guard caught (rc=4)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
