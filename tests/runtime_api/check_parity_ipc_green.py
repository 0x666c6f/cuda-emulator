#!/usr/bin/env python3
"""CTest driver for PR 4 Shareable Handles, Green Contexts, IPC, Logs & Coredump GB10 parity.

Usage:
    python3 -IB tests/runtime_api/check_parity_ipc_green.py <runtime_gb10_parity_ipc_green_bin> <gb10_golden_ipc_green.json>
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
    for section in ("digests", "shareable", "green_ctx", "ipc_ext_diag"):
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
        ("corrupt_mempool_alias_digest", lambda d: d["digests"].__setitem__("mempool_posix_fd_alias", ("0" if d["digests"]["mempool_posix_fd_alias"][0] != "0" else "1") + d["digests"]["mempool_posix_fd_alias"][1:])),
        ("corrupt_vmm_alias_digest", lambda d: d["digests"].__setitem__("vmm_posix_fd_alias", ("0" if d["digests"]["vmm_posix_fd_alias"][0] != "0" else "1") + d["digests"]["vmm_posix_fd_alias"][1:])),
        ("corrupt_green_ctx_digest", lambda d: d["digests"].__setitem__("green_ctx_stream_kernel", ("0" if d["digests"]["green_ctx_stream_kernel"][0] != "0" else "1") + d["digests"]["green_ctx_stream_kernel"][1:])),
        ("corrupt_sm_split_count", lambda d: d["green_ctx"]["split_default"][2].__setitem__(1, 6)),
        ("corrupt_ipc_same_proc_code", lambda d: d["ipc_ext_diag"]["ipc"].__setitem__(1, 0)),
    ]
    for name, mutate in controls:
        mutated = copy.deepcopy(golden)
        mutate(mutated)
        if not compare_records(mutated, golden):
            raise AssertionError(f"negative control {name!r} was NOT detected")


def main(argv):
    if len(argv) != 3:
        print(f"usage: {argv[0]} <runtime_gb10_parity_ipc_green_bin> <gb10_golden_ipc_green.json>", file=sys.stderr)
        return 2
    binary, golden_path = argv[1], Path(argv[2])
    golden_doc = json.loads(golden_path.read_text())
    golden = {k: golden_doc[k] for k in ("digests", "shareable", "green_ctx", "ipc_ext_diag")}

    proc = subprocess.run([binary], capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"runtime_gb10_parity_ipc_green exited with {proc.returncode}:\n{proc.stderr}", file=sys.stderr)
        return 1

    actual = json.loads(proc.stdout)
    diffs = compare_records(actual, golden)
    if diffs:
        print("GB10 PR 4 parity mismatch:", file=sys.stderr)
        for line in diffs:
            print("  " + line, file=sys.stderr)
        return 1

    check_negative_controls(golden)
    print("check_parity_ipc_green: bit-exact match with NVIDIA GB10 golden (MemPool/VMM POSIX-FD aliasing, GreenCtx 48-SM split, IPC, Logs, Coredump + 5 negative controls)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
