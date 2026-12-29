#!/usr/bin/env python3
"""CTest driver for PR 9 Driver Linker/Func/Occupancy & Graph Kernel Node GB10 parity.

Usage:
    python3 -IB tests/runtime_api/check_parity_func_link_occ.py <bin> <gb10_golden_func_link_occ.json>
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
    for section in ("digests", "func_link_occ"):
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
        ("corrupt_linked_digest", lambda d: d["digests"].__setitem__("linked_global", "0" * 64)),
        ("corrupt_occ_128", lambda d: d["func_link_occ"]["occupancy"].__setitem__(1, 11)),
        ("corrupt_pot_bs", lambda d: d["func_link_occ"]["occupancy"].__setitem__(15, 512)),
        ("corrupt_avail_smem", lambda d: d["func_link_occ"]["occupancy"].__setitem__(20, 49152)),
        ("corrupt_rt_graph_bx", lambda d: d["func_link_occ"]["rt_graph_kernel"].__setitem__(3, 64)),
        ("corrupt_rt_graph_priority", lambda d: d["func_link_occ"]["rt_graph_kernel"].__setitem__(7, 0)),
    ]
    for name, mutate in controls:
        mutated = copy.deepcopy(golden)
        mutate(mutated)
        if not compare_records(mutated, golden):
            raise AssertionError(f"negative control {name!r} was NOT detected")


def main(argv):
    if len(argv) != 3:
        print(f"usage: {argv[0]} <runtime_gb10_parity_func_link_occ_bin> <gb10_golden_func_link_occ.json>", file=sys.stderr)
        return 2
    binary, golden_path = argv[1], Path(argv[2])
    golden_doc = json.loads(golden_path.read_text())
    golden = {k: golden_doc[k] for k in ("digests", "func_link_occ")}

    proc = subprocess.run([binary], capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"runtime_gb10_parity_func_link_occ exited with {proc.returncode}:\n{proc.stderr}", file=sys.stderr)
        return 1

    actual = json.loads(proc.stdout)
    diffs = compare_records(actual, golden)
    if diffs:
        print("GB10 PR 9 func/link/occupancy/graph-kernel parity mismatch:", file=sys.stderr)
        for line in diffs:
            print("  " + line, file=sys.stderr)
        return 1

    check_negative_controls(golden)
    print("check_parity_func_link_occ: exact match with NVIDIA GB10 golden (linked global digest, API trace, and 6 negative controls)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
