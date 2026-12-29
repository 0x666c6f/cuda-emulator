#!/usr/bin/env python3
"""CTest driver for PR 8 Driver Module/Library/Kernel & Runtime Library/Kernel GB10 parity.

Usage:
    python3 -IB tests/runtime_api/check_parity_library_module.py <bin> <gb10_golden_library_module.json>
"""
import copy
import json
import subprocess
import sys
from pathlib import Path


def compare_records(actual, golden):
    diffs = []
    if set(actual.keys()) != set(golden.keys()):
        diffs.append(f"top-level key mismatch: {sorted(actual.keys())} != {sorted(golden.keys())}")
        return diffs
    for section in ("digests", "library_module"):
        a_sec, g_sec = actual[section], golden[section]
        if set(a_sec.keys()) != set(g_sec.keys()):
            diffs.append(f"{section}: keys differ")
            continue
        for k in sorted(g_sec.keys()):
            if a_sec[k] != g_sec[k]:
                diffs.append(f"{section}.{k}: actual={a_sec[k]!r} != golden={g_sec[k]!r}")
    return diffs


def check_negative_controls(golden):
    controls = [
        ("corrupt_global_digest", lambda d: d["digests"].__setitem__("global_init_and_roundtrip", "0" * 64)),
        ("corrupt_loading_mode", lambda d: d["library_module"]["loading_mode"].__setitem__(1, 1)),
        ("corrupt_param_offset", lambda d: d["library_module"]["param_info_a"].__setitem__(10, 13)),
        ("corrupt_kernel_smem", lambda d: d["library_module"]["kernel_attrs"].__setitem__(3, 65536)),
        ("corrupt_getkernel_null", lambda d: d["library_module"]["runtime_library"].__setitem__(12, 1)),
    ]
    for name, mutate in controls:
        mutated = copy.deepcopy(golden)
        mutate(mutated)
        if not compare_records(mutated, golden):
            raise AssertionError(f"negative control {name!r} was NOT detected")


def main(argv):
    if len(argv) != 3:
        print(f"usage: {argv[0]} <runtime_gb10_parity_library_module_bin> <gb10_golden_library_module.json>", file=sys.stderr)
        return 2
    binary, golden_path = argv[1], Path(argv[2])
    golden_doc = json.loads(golden_path.read_text())
    golden = {k: golden_doc[k] for k in ("digests", "library_module")}

    proc = subprocess.run([binary], capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"runtime_gb10_parity_library_module exited with {proc.returncode}:\n{proc.stderr}", file=sys.stderr)
        return 1

    actual = json.loads(proc.stdout)
    diffs = compare_records(actual, golden)
    if diffs:
        print("GB10 PR 8 library/module/kernel parity mismatch:", file=sys.stderr)
        for line in diffs:
            print("  " + line, file=sys.stderr)
        return 1

    check_negative_controls(golden)
    print("check_parity_library_module: exact match with NVIDIA GB10 golden (1 SHA-256 global init+roundtrip digest + 11 Runtime + 29 GB10-supported Driver Module/Library/Kernel APIs + 5 negative controls)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
