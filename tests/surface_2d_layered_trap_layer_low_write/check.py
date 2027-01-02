#!/usr/bin/env python3
"""Relocated installed-consumer replay for 2D layered Trap-mode negative-layer writes (layer=-1) vs GB10 job 1294."""
from pathlib import Path
import hashlib
import shutil
import signal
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
    return build_dir / "surface_2d_layered_trap_layer_low_write_consumer"


def main() -> int:
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        raise SystemExit(f"usage: {sys.argv[0]} <build-dir> [config]")
    build_dir = Path(sys.argv[1]).resolve()
    config = sys.argv[2] if len(sys.argv) == 3 else ""

    gb10 = load_gb10(ROOT / "gb10_results.txt")
    for req in ("baseline", "trap_write", "clamp_write_control", "zero_write_control"):
        assert req in gb10, f"missing {req} in gb10_results.txt"

    keys = (
        "dims", "x_bytes", "y", "first_legal_layer", "queried_layer",
        "target_layer", "target_word", "payload",
    )

    with tempfile.TemporaryDirectory(prefix="surf2d_layered_trap_layer_low_write_reloc_") as tmp:
        workdir = Path(tmp)
        relocated = install_relocated(build_dir, config, workdir)
        exe = build_consumer(relocated, config, workdir)

        for case_name in ("baseline", "clamp_write_control", "zero_write_control"):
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

        if gb10["trap_write"].get("cuda_err") != "700" or gb10["trap_write"].get("rc") != "70":
            raise SystemExit(f"unexpected GB10 trap record: {gb10['trap_write']}")
        trap_res = subprocess.run([str(exe), "trap_write"], capture_output=True, text=True)
        if trap_res.returncode != -signal.SIGABRT or "surface boundary trap" not in trap_res.stderr:
            raise SystemExit(
                f"trap_write did not abort with surface boundary trap: "
                f"rc={trap_res.returncode}, stderr={trap_res.stderr!r}"
            )

    base = gb10["baseline"]
    clamp = gb10["clamp_write_control"]
    zero = gb10["zero_write_control"]
    base_sha = hashlib.sha256(struct.pack("<18I", *[int(w, 16) for w in base["payload"].split(",")])).hexdigest()
    clamp_sha = hashlib.sha256(struct.pack("<18I", *[int(w, 16) for w in clamp["payload"].split(",")])).hexdigest()
    zero_sha = hashlib.sha256(struct.pack("<18I", *[int(w, 16) for w in zero["payload"].split(",")])).hexdigest()
    print(
        f"PASS: 2D layered Trap-mode negative-layer write (layer=-1, x=4 B, y=1) vs GB10 job 1294: "
        f"GB10 cudaErrorIllegalAddress (700/rc=70) vs emulator SIGABRT ('surface boundary trap'); "
        f"baseline layer=0 ({base['target_word']}, SHA-256 {base_sha[:16]}), Clamp uint16(-1)=65535 -> layer=2 "
        f"({clamp['target_word']}, SHA-256 {clamp_sha[:16]}), Zero dropped (SHA-256 {zero_sha[:16]}) bit-exact; "
        f"CPU unpadded 64B guards intact & prefix-guard control caught (rc=4)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
