#!/usr/bin/env python3
"""CTest driver for PR 6 Runtime/Driver Graphics Interop & Logical Endpoint GB10 parity.

Usage:
    python3 -IB tests/runtime_api/check_parity_graphics_endpoints.py <bin> <gb10_golden_graphics_endpoints.json>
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
    for section in ("graphics", "logical_endpoint_layout"):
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
        ("corrupt_preinit", lambda d: d["graphics"]["preinit"].__setitem__(0, 0)),
        ("corrupt_rt_map0_code", lambda d: d["graphics"]["rt_codes"].__setitem__(3, 0)),
        ("corrupt_ptr_zeroed_flag", lambda d: d["graphics"]["rt_outputs"].__setitem__(0, 0)),
        ("corrupt_callback_code", lambda d: d["graphics"]["rt_callback"].__setitem__(0, 400)),
        ("corrupt_le_prop_size", lambda d: d["logical_endpoint_layout"]["sizes"].__setitem__(2, 32)),
    ]
    for name, mutate in controls:
        mutated = copy.deepcopy(golden)
        mutate(mutated)
        if not compare_records(mutated, golden):
            raise AssertionError(f"negative control {name!r} was NOT detected")


def main(argv):
    if len(argv) != 3:
        print(f"usage: {argv[0]} <runtime_gb10_parity_graphics_endpoints_bin> <gb10_golden_graphics_endpoints.json>", file=sys.stderr)
        return 2
    binary, golden_path = argv[1], Path(argv[2])
    golden_doc = json.loads(golden_path.read_text())
    golden = {k: golden_doc[k] for k in ("graphics", "logical_endpoint_layout")}

    proc = subprocess.run([binary], capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"runtime_gb10_parity_graphics_endpoints exited with {proc.returncode}:\n{proc.stderr}", file=sys.stderr)
        return 1

    actual = json.loads(proc.stdout)
    diffs = compare_records(actual, golden)
    if diffs:
        print("GB10 PR 6 graphics/endpoints parity mismatch:", file=sys.stderr)
        for line in diffs:
            print("  " + line, file=sys.stderr)
        return 1

    check_negative_controls(golden)
    print("check_parity_graphics_endpoints: exact match with NVIDIA GB10 golden (7 Runtime + 7 Driver Graphics APIs, zeroed-ptr/preserved-array rules, stream capture, callbacks, proc13000, CUlogicalEndpoint layout + 5 negative controls)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
