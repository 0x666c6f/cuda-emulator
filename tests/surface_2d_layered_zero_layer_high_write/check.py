#!/usr/bin/env python3
"""Relocated installed-consumer replay for 2D layered Zero-mode high-layer writes (layer=3,4) vs GB10 job 1276."""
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
    return build_dir / "surface_2d_layered_zero_layer_high_write_consumer"


def main() -> int:
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        raise SystemExit(f"usage: {sys.argv[0]} <build-dir> [config]")
    build_dir = Path(sys.argv[1]).resolve()
    config = sys.argv[2] if len(sys.argv) == 3 else ""

    gb10 = load_gb10(ROOT / "gb10_results.txt")
    for req in ("valid_write", "zero_high_layer_write", "clamp_substitution"):
        assert req in gb10, f"missing {req} in gb10_results.txt"

    keys = (
        "dims", "x_bytes", "y", "last_layer", "high1_layer", "high2_layer",
        "target_word", "payload",
    )

    with tempfile.TemporaryDirectory(prefix="surf2d_layered_zero_layer_high_write_reloc_") as tmp:
        workdir = Path(tmp)
        relocated = install_relocated(build_dir, config, workdir)
        exe = build_consumer(relocated, config, workdir)

        for case_name in ("valid_write", "zero_high_layer_write", "clamp_substitution"):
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

    valid = gb10["valid_write"]
    zero = gb10["zero_high_layer_write"]
    clamp = gb10["clamp_substitution"]
    assert valid["target_word"] == "5b92c34e" and zero["target_word"] == "5b92c34e"
    assert zero["payload"] == valid["payload"]
    assert clamp["target_word"] == "c6b5a493" and clamp["payload"] != zero["payload"]

    valid_words = [int(w, 16) for w in zero["payload"].split(",")]
    clamp_words = [int(w, 16) for w in clamp["payload"].split(",")]
    valid_sha = hashlib.sha256(struct.pack("<18I", *valid_words)).hexdigest()
    clamp_sha = hashlib.sha256(struct.pack("<18I", *clamp_words)).hexdigest()
    print(
        f"PASS: 2D layered Zero-mode high-layer writes (layer=3,4, x=4 B, y=0) matched GB10 job 1276 "
        f"bit-exact (dropped c6b5a493; final valid layer=2 -> 5b92c34e; 17/17 neighbors & both 64B "
        f"guards intact, 18/18 words SHA-256 {valid_sha[:16]}); Clamp control distinct (c6b5a493, "
        f"SHA-256 {clamp_sha[:16]}); suffix-guard caught (rc=4)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
