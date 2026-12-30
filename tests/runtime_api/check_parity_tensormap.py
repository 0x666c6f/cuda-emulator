#!/usr/bin/env python3
"""CTest driver for PR 5 TMA TensorMap, Multicast, Checkpoint & Diag GB10 parity.

Usage:
    python3 -IB tests/runtime_api/check_parity_tensormap.py <runtime_gb10_parity_tensormap_bin> <gb10_golden_tensormap.json>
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
    for section in ("tensormap", "diag_and_caps"):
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
        ("corrupt_rank1_null_stride", lambda d: d["tensormap"]["tiled_rules"].__setitem__(2, 0)),
        ("corrupt_swizzle_overflow", lambda d: d["tensormap"]["tiled_rules"].__setitem__(13, 0)),
        ("corrupt_replace_q0", lambda d: d["tensormap"]["replace_and_im2col"].__setitem__(1, 0)),
        ("corrupt_multicast_code", lambda d: d["diag_and_caps"]["multicast"].__setitem__(0, 0)),
        ("corrupt_checkpoint_unlock", lambda d: d["diag_and_caps"]["checkpoint"].__setitem__(6, 0)),
    ]
    for name, mutate in controls:
        mutated = copy.deepcopy(golden)
        mutate(mutated)
        if not compare_records(mutated, golden):
            raise AssertionError(f"negative control {name!r} was NOT detected")


def main(argv):
    if len(argv) != 3:
        print(f"usage: {argv[0]} <runtime_gb10_parity_tensormap_bin> <gb10_golden_tensormap.json>", file=sys.stderr)
        return 2
    binary, golden_path = argv[1], Path(argv[2])
    golden_doc = json.loads(golden_path.read_text())
    golden = {k: golden_doc[k] for k in ("tensormap", "diag_and_caps")}

    proc = subprocess.run([binary], capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"runtime_gb10_parity_tensormap exited with {proc.returncode}:\n{proc.stderr}", file=sys.stderr)
        return 1

    actual = json.loads(proc.stdout)
    diffs = compare_records(actual, golden)
    if diffs:
        print("GB10 PR 5 tensormap parity mismatch:", file=sys.stderr)
        for line in diffs:
            print("  " + line, file=sys.stderr)
        return 1

    check_negative_controls(golden)
    print("check_parity_tensormap: exact match with NVIDIA GB10 golden (TMA CUtensorMap 16 types/7 swizzles/ReplaceAddress, Multicast, Checkpoint, Decompress, ExportTable, NvSciSync + 5 negative controls)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
