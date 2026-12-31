#!/usr/bin/env python3
"""Relocated installed-consumer replay of GB10 job 933 (3D low-X Trap)."""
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
CAPTURES = ROOT / "captures"
TRAP_CASES = (
    "trap_write_explicit",
    "trap_read_ptr_explicit",
    "trap_read_val_explicit",
    "trap_write_default",
    "trap_read_ptr_default",
    "trap_read_val_default",
)
CONTROL_NAMES = (
    "wrong_boundary_clamp_write",
    "wrong_boundary_zero_read",
    "wrong_axis_first_legal_x",
)


def run_cmd(cmd, **kwargs):
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kwargs)


def parse_kv(tokens):
    out = {}
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def load_gb10_records():
    expected_sha = (CAPTURES / "job933_baseline.sha256").read_text().strip().split()[0]
    lines = [line.strip() for line in (CAPTURES / "job933_results.txt").read_text().splitlines() if line.strip()]
    baseline = None
    traps = {}
    controls = {}
    for line in lines:
        if line.startswith("baseline: "):
            baseline = parse_kv(line[len("baseline: "):].split())
        elif line.startswith("trap: "):
            kv = parse_kv(line[len("trap: "):].split())
            traps[kv["case"]] = kv
        elif line.startswith("control: "):
            kv = parse_kv(line[len("control: "):].split())
            controls[kv["case"]] = kv
    if not baseline or baseline.get("sha256") != expected_sha:
        raise SystemExit("corrupt retained job 933 baseline record")
    if tuple(traps.keys()) != TRAP_CASES:
        raise SystemExit(f"unexpected retained job 933 trap roster: {tuple(traps.keys())}")
    for case, kv in traps.items():
        if kv.get("launch_err") != "0" or kv.get("sync_err") != "700" or kv.get("rc") != "70":
            raise SystemExit(f"unexpected retained GB10 trap status for {case}: {kv}")
    if tuple(controls.keys()) != CONTROL_NAMES:
        raise SystemExit(f"unexpected retained job 933 controls: {tuple(controls.keys())}")
    return baseline, controls, expected_sha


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
    return build_dir / "surface_3d_trap_x_low_consumer"


def expect_trap(exe: Path, case: str) -> None:
    res = subprocess.run([str(exe), case], capture_output=True)
    if res.returncode != -signal.SIGABRT or b"cuda_emu: surface boundary trap" not in res.stderr:
        raise SystemExit(
            f"{case}: expected SIGABRT + 'cuda_emu: surface boundary trap', "
            f"got rc={res.returncode}, stderr={res.stderr!r}"
        )


def main() -> int:
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        raise SystemExit(f"usage: {sys.argv[0]} <build-dir> [config]")
    build_dir = Path(sys.argv[1]).resolve()
    config = sys.argv[2] if len(sys.argv) == 3 else ""

    baseline_gb10, controls_gb10, expected_sha = load_gb10_records()

    resource.setrlimit(
        resource.RLIMIT_CORE,
        (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0),
    )

    with tempfile.TemporaryDirectory(prefix="surf3d_trap_x_low_reloc_") as tmp:
        workdir = Path(tmp)
        relocated = install_relocated(build_dir, config, workdir)
        exe = build_consumer(relocated, config, workdir)

        # 1. All 18 baseline words (72B) + both 16B guard regions vs GB10 job 933.
        base_out = run_cmd([str(exe), "baseline"]).stdout.strip()
        base_kv = parse_kv(base_out.split())
        for field in ("dims", "first_legal_x_bytes", "low_oob_x_bytes", "y", "z", "payload", "read_ptr", "read_val"):
            if base_kv.get(field) != baseline_gb10.get(field):
                raise SystemExit(
                    f"baseline {field} mismatch: cpu={base_kv.get(field)!r}, gb10={baseline_gb10.get(field)!r}"
                )
        if base_kv.get("baseline_ok") != "1" or base_kv.get("guards_intact") != "1":
            raise SystemExit(f"baseline guard check failed: {base_out}")
        words = [int(w, 16) for w in base_kv["payload"].split(",")]
        actual_sha = hashlib.sha256(struct.pack("<18I", *words)).hexdigest()
        if actual_sha != expected_sha:
            raise SystemExit(f"baseline SHA-256 mismatch: cpu={actual_sha}, gb10={expected_sha}")

        # 2. All 6 isolated aligned negative-X (x=-4 B, y=1, z=1 in bounds) Trap cases.
        for case in TRAP_CASES:
            expect_trap(exe, case)

        # 3. Prefix guard corruption control.
        guard_ctrl = subprocess.run([str(exe), "corrupt_prefix_guard"], capture_output=True, text=True)
        if guard_ctrl.returncode != 4 or "guard byte corruption detected" not in guard_ctrl.stderr:
            raise SystemExit(
                f"prefix guard control not caught: rc={guard_ctrl.returncode}, stderr={guard_ctrl.stderr!r}"
            )

        # 4. All 3 clean controls: match GB10 non-trapping outputs and verify rejection by Trap expectation.
        for ctrl_name in CONTROL_NAMES:
            gb10_ctrl = controls_gb10[ctrl_name]
            res = subprocess.run([str(exe), ctrl_name], capture_output=True, text=True)
            if res.returncode == -signal.SIGABRT:
                raise SystemExit(f"control {ctrl_name} unexpectedly trapped")
            if res.returncode != 0:
                raise SystemExit(f"control {ctrl_name} failed: rc={res.returncode}, err={res.stderr!r}")
            ctrl_kv = parse_kv(res.stdout.strip().split())
            for field in ("out", "slice1_y1_x0_cell", "payload"):
                if ctrl_kv.get(field) != gb10_ctrl.get(field):
                    raise SystemExit(
                        f"control {ctrl_name} {field} mismatch: cpu={ctrl_kv.get(field)!r}, gb10={gb10_ctrl.get(field)!r}"
                    )
            if ctrl_kv.get("guards_intact") != "1":
                raise SystemExit(f"control {ctrl_name} corrupted guards: {res.stdout!r}")

    print(
        f"PASS: 3D low-X Trap (x=-4 B aligned, y=1, z=1 in bounds) matched GB10 job 933 "
        f"(18/18 baseline words, 72/72 B, SHA-256 {expected_sha[:16]}, both 16B guard regions intact); "
        f"6/6 isolated Trap aborts caught; 1/1 prefix guard control caught; "
        f"3/3 clean controls matched GB10 and rejected by Trap expectation"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
