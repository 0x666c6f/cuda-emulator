#!/usr/bin/env python3
"""CTest driver for PR 7 C++ cuda_runtime.h typed overloads & HostFunc_v2 GB10 parity.

Usage:
    python3 -IB tests/runtime_api/check_parity_cxx_wrappers.py <bin> <gb10_golden_cxx_wrappers.json>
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
    for section in ("digests", "cxx_wrappers"):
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
        ("corrupt_kernel_digest", lambda d: d["digests"].__setitem__("kernel_batch_out", "0" * 64)),
        ("corrupt_event_2arg", lambda d: d["cxx_wrappers"]["event_2arg"].__setitem__(0, 1)),
        ("corrupt_user_object_dtor", lambda d: d["cxx_wrappers"]["user_object_dtor"].__setitem__(3, 13)),
        ("corrupt_graph_upd_topo", lambda d: d["cxx_wrappers"]["graph_compat"].__setitem__(6, 0)),
        ("corrupt_hostfunc_cb", lambda d: d["cxx_wrappers"]["hostfunc_cb_and_enums"].__setitem__(1, 0)),
    ]
    for name, mutate in controls:
        mutated = copy.deepcopy(golden)
        mutate(mutated)
        if not compare_records(mutated, golden):
            raise AssertionError(f"negative control {name!r} was NOT detected")


def main(argv):
    if len(argv) != 3:
        print(f"usage: {argv[0]} <runtime_gb10_parity_cxx_wrappers_bin> <gb10_golden_cxx_wrappers.json>", file=sys.stderr)
        return 2
    binary, golden_path = argv[1], Path(argv[2])
    golden_doc = json.loads(golden_path.read_text())
    golden = {k: golden_doc[k] for k in ("digests", "cxx_wrappers")}

    proc = subprocess.run([binary], capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"runtime_gb10_parity_cxx_wrappers exited with {proc.returncode}:\n{proc.stderr}", file=sys.stderr)
        return 1

    actual = json.loads(proc.stdout)
    diffs = compare_records(actual, golden)
    if diffs:
        print("GB10 PR 7 cxx_wrappers parity mismatch:", file=sys.stderr)
        for line in diffs:
            print("  " + line, file=sys.stderr)
        return 1

    check_negative_controls(golden)
    print("check_parity_cxx_wrappers: exact match with NVIDIA GB10 golden (1 SHA-256 kernel digest + all 15 GB10-supported C++ wrappers + HostFunc callback rules + 5 negative controls)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
