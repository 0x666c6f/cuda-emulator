#!/usr/bin/env python3
"""Verify emu::clz exactness, coexistence and opt-in probes, wrong-result controls, and check_core."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

VIS0_BASE = 0x0000000100010000
NO_LIVE_SLOT = 0xFFFFFFFF
TOTAL_LANES = 128
RECORD_BYTES = 24
PAYLOAD_BYTES = TOTAL_LANES * RECORD_BYTES

DECLARED_FAULTS = [
    ("zero_returns_31", 4, 0x20, 0x1F, 47),
    ("lowest_live_slot_on_multibit", 80, 0x01, 0x00, 132),
    ("vmax_off_by_one", 40, 0x00, 0x01, 113),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def lane_mask(gid: int) -> int:
    if gid < 32:
        if gid in (0, 27):
            return 0
        if gid < 16:
            return gid
        table = {
            16: 0x80000000,
            17: 0x80000001,
            18: 0xC0000000,
            19: 0x7FFFFFFF,
            20: 0xFFFFFFFF,
            21: 0x55555555,
            22: 0xAAAAAAAA,
            23: 0x00010000,
            24: 0x00008000,
            25: 0x00FF00FF,
            26: 0x0F0F0F00,
        }
        if gid in table:
            return table[gid]
        return ((0x10000000 << (gid - 28)) | ((gid - 27) * 5)) & 0xFFFFFFFF
    if gid < 64:
        return 1 << (gid - 32)
    if gid < 96:
        lane = gid - 64
        return 0 if lane == 0 else ((1 << lane) | (1 << (lane >> 1)) | 1)
    lane = gid - 96
    nr = (lane & 3) + 1
    first_live = lane >> 3
    live = 0
    for k in range(4):
        if k < nr and k >= first_live:
            live |= 1 << k
    return live


def warp_ballot(warp_id: int) -> int:
    if warp_id >= 3:
        return 0
    limit = 29 - 7 * warp_id
    mask = 0
    for lane in range(32):
        if lane_mask(warp_id * 32 + lane) != 0 and lane <= limit:
            mask |= 1 << lane
    return mask


def py_clz32(v: int) -> int:
    if not 0 <= v <= 0xFFFFFFFF:
        raise ValueError(f"out of uint32 range: {v}")
    return 32 - v.bit_length()


def py_highest_slot(v: int) -> int:
    bits = [k for k in range(32) if (v >> k) & 1]
    return bits[-1] if bits else NO_LIVE_SLOT


def py_lowest_slot(v: int) -> int:
    bits = [k for k in range(32) if (v >> k) & 1]
    return bits[0] if bits else NO_LIVE_SLOT


def expected_payload(fault_name=None) -> bytes:
    chunks = []
    for gid in range(TOTAL_LANES):
        live = lane_mask(gid)
        bmask = warp_ballot(gid >> 5)
        vis0 = VIS0_BASE + gid * 256
        clz_bits = 31 if (fault_name == "zero_returns_31" and live == 0) else py_clz32(live)
        ballot_clz = 31 if (fault_name == "zero_returns_31" and bmask == 0) else py_clz32(bmask)
        if live == 0:
            high_slot = NO_LIVE_SLOT
            vmax = 0
        elif fault_name == "lowest_live_slot_on_multibit":
            high_slot = py_lowest_slot(live)
            vmax = vis0 + high_slot
        elif fault_name == "vmax_off_by_one":
            high_slot = py_highest_slot(live)
            vmax = vis0 + high_slot + 1
        else:
            high_slot = py_highest_slot(live)
            vmax = vis0 + high_slot
        chunks.append(struct.pack("<IIIIQ", live, clz_bits, high_slot, ballot_clz, vmax))
    data = b"".join(chunks)
    if len(data) != PAYLOAD_BYTES:
        raise AssertionError("unexpected payload byte count")
    return data


def verify_check_core(out: Path) -> str:
    pkg = out / "pkg_stage"
    include = pkg / "include/cuda-emulator"
    licenses = pkg / "share/licenses/cuda-emulator"
    licenses.mkdir(parents=True, exist_ok=True)
    # Two headers of CUDA have no suffix.
    for header in (*sorted((ROOT / "emu").rglob("*.h")), *(ROOT / "emu/include" / name for name in ("cuda/ptx", "nv/target"))):
        dest = include / header.relative_to(ROOT / "emu")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(header, dest)
    for rel in ("LICENSE", "NOTICE", "LICENSES/BSD-3-Clause-CUTLASS.txt", "LICENSES/BSL-1.0-SLEEF.txt"):
        shutil.copyfile(ROOT / rel, licenses / Path(rel).name)

    proc = subprocess.run(
        [sys.executable, "-IB", str(ROOT / "tools/check_core.py"), "--root", str(ROOT), "--package", str(pkg)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or proc.stdout.strip() != "the core stands alone and has the listed files" or proc.stderr:
        raise SystemExit(f"check_core failed (rc={proc.returncode}): stdout={proc.stdout!r} stderr={proc.stderr!r}")
    return proc.stdout.strip()


def run_suite(out: Path, built=None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    core_msg = verify_check_core(out)

    clean_expected = expected_payload(None)
    fault_expected = {}
    for name, want_first, want_exp, want_obs, want_wrong in DECLARED_FAULTS:
        mutated = expected_payload(name)
        diffs = [i for i in range(PAYLOAD_BYTES) if mutated[i] != clean_expected[i]]
        if not diffs:
            raise SystemExit(f"python model produced no diff for {name}")
        first = diffs[0]
        if (first, clean_expected[first], mutated[first], len(diffs)) != (want_first, want_exp, want_obs, want_wrong):
            raise SystemExit(f"python model mismatch for {name}")
        fault_expected[name] = mutated

    cxx = os.environ.get("CXX", "g++")
    binary = out / "clz_core_check"
    compile_cmd = [
        cxx,
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fno-strict-aliasing",
        "-U_FORTIFY_SOURCE",
        "-fno-extern-tls-init",
        "-ffp-contract=off",
        f"-I{ROOT / 'emu'}",
        f"-I{ROOT / 'emu/include'}",
        str(ROOT / "emu/api.cpp"),
        str(ROOT / "emu/cuda_emu.cpp"),
        str(HERE / "check.cpp"),
        str(HERE / "coexist_probe.cpp"),
        str(HERE / "optin_probe.cpp"),
        "-o",
        str(binary),
    ]
    if built:
        binary = built
    else:
        comp = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
        if comp.returncode != 0 or comp.stderr:
            raise SystemExit(f"compile failed (rc={comp.returncode}): stderr={comp.stderr!r}")

    clean_dump = out / "clean_payload.bin"
    clean_run = subprocess.run([str(binary), "--dump", str(clean_dump)], capture_output=True, text=True, check=False)
    if clean_run.returncode != 0 or clean_run.stderr:
        raise SystemExit(
            f"clean run failed (rc={clean_run.returncode}): stdout={clean_run.stdout!r} stderr={clean_run.stderr!r}"
        )
    observed_clean = clean_dump.read_bytes()
    if observed_clean != clean_expected:
        raise SystemExit("clean payload bytes differed from independent Python scalar oracle")

    fault_results = []
    for name, want_first, want_exp, want_obs, want_wrong in DECLARED_FAULTS:
        fault_dump = out / f"fault_{name}.bin"
        frun = subprocess.run(
            [str(binary), "--fault", name, "--dump", str(fault_dump)],
            capture_output=True,
            text=True,
            check=False,
        )
        expected_line = (
            f"REJECT fault={name} first_byte={want_first} "
            f"expected=0x{want_exp:02x} observed=0x{want_obs:02x} wrong_bytes={want_wrong}"
        )
        if frun.returncode != 1 or frun.stderr or frun.stdout.strip() != expected_line:
            raise SystemExit(
                f"fault {name} unexpected outcome (rc={frun.returncode}): "
                f"stdout={frun.stdout!r} stderr={frun.stderr!r}"
            )
        if fault_dump.read_bytes() != fault_expected[name]:
            raise SystemExit(f"fault {name} payload bytes differed from predicted fault image")
        fault_results.append(
            {
                "name": name,
                "exit_code": frun.returncode,
                "first_byte": want_first,
                "expected_hex": f"0x{want_exp:02x}",
                "observed_hex": f"0x{want_obs:02x}",
                "wrong_bytes": want_wrong,
                "payload_sha256": sha256_bytes(fault_expected[name]),
                "stdout": frun.stdout.strip(),
            }
        )

    summary = {
        "check_core": core_msg,
        "binary_sha256": sha256_bytes(binary.read_bytes()),
        "clean_stdout": clean_run.stdout.strip(),
        "clean_payload_bytes": PAYLOAD_BYTES,
        "clean_payload_sha256": sha256_bytes(observed_clean),
        "fault_controls": fault_results,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"check_core: {core_msg}")
    print(clean_run.stdout.strip())
    print(f"clean_payload_sha256={summary['clean_payload_sha256']}")
    for item in fault_results:
        print(item["stdout"])
    print("clz_core verification PASS")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Optional output directory to retain build and evidence files")
    parser.add_argument("--binary", type=lambda p: Path(p).resolve(strict=True), help="The three sources, already built, by CMake")
    args = parser.parse_args()

    if args.out is not None:
        run_suite(args.out.resolve(), args.binary)
    else:
        with tempfile.TemporaryDirectory(prefix="clz-core-") as tmp:
            run_suite(Path(tmp), args.binary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
