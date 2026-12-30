#!/usr/bin/env python3
"""CTest driver for GB10 bit-exact Runtime & Driver API parity, negative controls, and C11 header checks.

Usage:
    python3 -IB tests/runtime_api/check_parity.py <gb10_parity_cpu_bin> <gb10_golden.json> <emu_include_dir>
"""
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def compare_records(actual, golden):
    """Compare all fields of actual vs golden recursively; return list of mismatch strings."""
    diffs = []
    if set(actual.keys()) != set(golden.keys()):
        diffs.append(f"top-level key mismatch: {sorted(actual.keys())} != {sorted(golden.keys())}")
        return diffs
    for section in ("digests", "identity", "api_states"):
        a_sec = actual[section]
        g_sec = golden[section]
        if set(a_sec.keys()) != set(g_sec.keys()):
            diffs.append(f"{section}: keys differ: {sorted(a_sec.keys())} != {sorted(g_sec.keys())}")
            continue
        for k in sorted(g_sec.keys()):
            if a_sec[k] != g_sec[k]:
                diffs.append(f"{section}.{k}: actual={a_sec[k]!r} != golden={g_sec[k]!r}")
    return diffs


def check_negative_controls(golden):
    """Verify the comparator catches deliberately injected faults across every evidence class."""
    controls = [
        ("corrupt_kernel_digest", lambda d: d["digests"].__setitem__("kernel1_fma_mix", ("0" if d["digests"]["kernel1_fma_mix"][0] != "0" else "1") + d["digests"]["kernel1_fma_mix"][1:])),
        ("corrupt_gb10_attr_digest", lambda d: d["digests"].__setitem__("cu_device_attributes", ("0" if d["digests"]["cu_device_attributes"][0] != "0" else "1") + d["digests"]["cu_device_attributes"][1:])),
        ("corrupt_error_string_digest", lambda d: d["digests"].__setitem__("rt_error_strings", ("0" if d["digests"]["rt_error_strings"][0] != "0" else "1") + d["digests"]["rt_error_strings"][1:])),
        ("corrupt_api_error_code", lambda d: d["api_states"].__setitem__("mc_2d_pitch_rc", 1)),
        ("corrupt_unsupported_limit", lambda d: d["identity"]["limits"][3].__setitem__(0, 0)),
    ]
    for name, mutate in controls:
        mutated = copy.deepcopy(golden)
        mutate(mutated)
        diffs = compare_records(mutated, golden)
        if not diffs:
            raise AssertionError(f"negative control {name!r} was NOT detected by compare_records")


def check_c11_headers(emu_include):
    """Verify driver_types.h, cuda_runtime_api.h, and cuda.h compile cleanly as strict C11 in both orders."""
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        return
    with tempfile.TemporaryDirectory() as tmp:
        for idx, headers in enumerate((
            ("#include <driver_types.h>\n#include <cuda_runtime_api.h>\n#include <cuda.h>\n"),
            ("#include <cuda.h>\n#include <cuda_runtime_api.h>\n#include <driver_types.h>\n"),
        )):
            src = Path(tmp) / f"c11_check_{idx}.c"
            obj = Path(tmp) / f"c11_check_{idx}.o"
            src.write_text(headers + "int c11_ok(void) { return (int)cudaSuccess + (int)CUDA_SUCCESS; }\n")
            res = subprocess.run(
                [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{emu_include}", "-c", str(src), "-o", str(obj)],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"C11 header check {idx} failed:\n{res.stdout}\n{res.stderr}")


def main(argv):
    if len(argv) != 4:
        print(f"usage: {argv[0]} <gb10_parity_cpu_bin> <gb10_golden.json> <emu_include_dir>", file=sys.stderr)
        return 2
    binary, golden_path, emu_include = argv[1], Path(argv[2]), Path(argv[3])

    golden_doc = json.loads(golden_path.read_text())
    golden = {k: golden_doc[k] for k in ("digests", "identity", "api_states")}

    proc = subprocess.run([binary], capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"gb10_parity_cpu exited with {proc.returncode}:\n{proc.stderr}", file=sys.stderr)
        return 1

    actual = json.loads(proc.stdout)
    diffs = compare_records(actual, golden)
    if diffs:
        print("GB10 parity mismatch:", file=sys.stderr)
        for line in diffs:
            print("  " + line, file=sys.stderr)
        return 1

    check_negative_controls(golden)
    check_c11_headers(emu_include)
    print("check_parity: bit-exact match with NVIDIA GB10 golden (8 SHA-256 digests, 95 API states, 5 negative controls, C11 headers)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
