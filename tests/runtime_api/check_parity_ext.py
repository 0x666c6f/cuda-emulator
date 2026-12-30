#!/usr/bin/env python3
"""CTest driver for PR 2 Runtime & Driver API extensions GB10 bit-exact parity and negative controls.

Usage:
    python3 -IB tests/runtime_api/check_parity_ext.py <runtime_gb10_parity_ext_bin> <gb10_golden_ext.json>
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
    for section in ("digests", "mempool_vmm", "ext_states"):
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
        ("corrupt_vmm_kernel_digest", lambda d: d["digests"].__setitem__("vmm_aliased_pool_sym_kernel", ("0" if d["digests"]["vmm_aliased_pool_sym_kernel"][0] != "0" else "1") + d["digests"]["vmm_aliased_pool_sym_kernel"][1:])),
        ("corrupt_memop_digest", lambda d: d["digests"].__setitem__("stream_memop_buffer", ("0" if d["digests"]["stream_memop_buffer"][0] != "0" else "1") + d["digests"]["stream_memop_buffer"][1:])),
        ("corrupt_vmm_granularity", lambda d: d["mempool_vmm"]["gmin"].__setitem__(1, 65536)),
        ("corrupt_proc_addr_version", lambda d: d["ext_states"]["proc_addr"][2].__setitem__(1, 0)),
        ("corrupt_peer_error_code", lambda d: d["ext_states"]["peer"].__setitem__(2, 0)),
    ]
    for name, mutate in controls:
        mutated = copy.deepcopy(golden)
        mutate(mutated)
        if not compare_records(mutated, golden):
            raise AssertionError(f"negative control {name!r} was NOT detected")


def main(argv):
    if len(argv) != 3:
        print(f"usage: {argv[0]} <runtime_gb10_parity_ext_bin> <gb10_golden_ext.json>", file=sys.stderr)
        return 2
    binary, golden_path = argv[1], Path(argv[2])
    golden_doc = json.loads(golden_path.read_text())
    golden = {k: golden_doc[k] for k in ("digests", "mempool_vmm", "ext_states")}

    proc = subprocess.run([binary], capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"runtime_gb10_parity_ext exited with {proc.returncode}:\n{proc.stderr}", file=sys.stderr)
        return 1

    actual = json.loads(proc.stdout)
    diffs = compare_records(actual, golden)
    if diffs:
        print("GB10 ext parity mismatch:", file=sys.stderr)
        for line in diffs:
            print("  " + line, file=sys.stderr)
        return 1

    check_negative_controls(golden)
    print("check_parity_ext: bit-exact match with NVIDIA GB10 golden (VMM aliasing, MemPools, Symbols, MemOps, ProcAddr, Peer + 5 negative controls)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
