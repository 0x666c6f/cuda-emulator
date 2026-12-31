#!/usr/bin/env python3
"""Relocated installed-consumer replay of 1D Zero-mode negative-X reads against the committed GB10 capture."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CASES = ("baseline", "clamp_substitution")
PROBES = ("x0", "xm4", "xm8", "xmin")
FIELDS = ("width",) + tuple(f"{p}_{f}" for p in PROBES for f in ("ptr", "val")) + ("payload",)
SEED = ",".join(f"{0xA1D00000 | x:08x}" for x in range(6))


def parse_kv(line: str) -> dict[str, str]:
    return dict(tok.split("=", 1) for tok in line.split() if "=" in tok)


def run_cmd(cmd):
    return subprocess.run(cmd, check=True, text=True, capture_output=True)


def mismatches(emu: dict[str, str], ref: dict[str, str]) -> list[str]:
    return [f for f in FIELDS if emu.get(f) != ref.get(f)]


def main() -> int:
    if len(sys.argv) not in (2, 3):
        raise SystemExit(f"usage: {sys.argv[0]} <build-dir> [config]")
    build_dir = Path(sys.argv[1]).resolve()
    config = sys.argv[2] if len(sys.argv) == 3 else ""

    gb10 = {}
    for line in (ROOT / "gb10_results.txt").read_text().splitlines():
        if line.startswith("case="):
            kv = parse_kv(line)
            if kv.get("cuda_err") != "0":
                raise SystemExit(f"GB10 capture is not clean: {line}")
            gb10[kv["case"]] = kv
    if set(gb10) != set(CASES):
        raise SystemExit(f"unexpected GB10 cases: {sorted(gb10)}")
    # The capture itself must show the CUDA contract: Zero yields 0 out of range, Clamp the first word.
    for p in PROBES[1:]:
        for f in ("ptr", "val"):
            if gb10["baseline"][f"{p}_{f}"] != "00000000" or gb10["clamp_substitution"][f"{p}_{f}"] != "a1d00000":
                raise SystemExit(f"GB10 capture does not separate Zero from Clamp at {p}_{f}")
    if any(gb10[c]["payload"] != SEED for c in CASES):
        raise SystemExit("GB10 backing array changed")

    with tempfile.TemporaryDirectory(prefix="surf1d_zero_x_low_read_") as tmp:
        work = Path(tmp)
        staged, prefix = work / "staged", work / "relocated"
        cmd = ["cmake", "--install", str(build_dir), "--prefix", str(staged)]
        if config:
            cmd += ["--config", config]
        run_cmd(cmd)
        shutil.copytree(staged, prefix)
        shutil.rmtree(staged)
        consumer = work / "consumer-build"
        run_cmd(["cmake", "-S", str(ROOT / "consumer"), "-B", str(consumer),
                 f"-DCMAKE_PREFIX_PATH={prefix}", f"-DCMAKE_BUILD_TYPE={config or 'Release'}"])
        run_cmd(["cmake", "--build", str(consumer)])
        exe = consumer / "surface_1d_zero_x_low_read_consumer"

        emu = {}
        for case in CASES:
            emu[case] = parse_kv(run_cmd([str(exe), case]).stdout.strip())
            if emu[case].get("guards_intact") != "1":
                raise SystemExit(f"guards corrupted on {case}")
            bad = mismatches(emu[case], gb10[case])
            if bad:
                raise SystemExit(f"GB10 parity mismatch on {case}: " +
                                 ", ".join(f"{f} emu={emu[case].get(f)} gb10={gb10[case].get(f)}" for f in bad))

        # Mutation control: a one-bit change in any Zero result, or Clamp results under the Zero
        # expectation, must fail the same comparison.
        for p in PROBES:
            for f in ("ptr", "val"):
                mutated = dict(emu["baseline"])
                mutated[f"{p}_{f}"] = f"{int(mutated[f'{p}_{f}'], 16) ^ 1:08x}"
                if not mismatches(mutated, gb10["baseline"]):
                    raise SystemExit(f"mutation of {p}_{f} not detected")
        if not mismatches(emu["clamp_substitution"], gb10["baseline"]):
            raise SystemExit("Clamp substitution not rejected by the Zero expectation")

        guard = subprocess.run([str(exe), "corrupt_prefix_guard"], capture_output=True, text=True)
        if guard.returncode != 4 or "guard byte corruption detected" not in guard.stderr:
            raise SystemExit(f"prefix guard control not caught: rc={guard.returncode}")

    print("PASS: 1D Zero-mode negative-X reads (x=-4, -8, INT_MIN bytes on 6 uint32) matched GB10 job 2293 "
          "bit for bit (00000000 ptr and val, x=0 -> a1d00000, backing unchanged); 8/8 one-bit mutations, "
          "Clamp substitution and prefix-guard control rejected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
