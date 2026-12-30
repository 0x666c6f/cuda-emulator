#!/usr/bin/env python3
"""CTest driver for PR 3 CUDA Graphs, Stream Capture, and Batch Memory GB10 bit-exact parity.

Usage:
    python3 -IB tests/runtime_api/check_parity_graphs.py <runtime_gb10_parity_graphs_bin> <gb10_golden_graphs.json>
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
    for section in ("digests", "explicit_graph", "stream_capture", "driver_and_caps"):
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
        ("corrupt_explicit_dag_digest", lambda d: d["digests"].__setitem__("explicit_graph_dag", ("0" if d["digests"]["explicit_graph_dag"][0] != "0" else "1") + d["digests"]["explicit_graph_dag"][1:])),
        ("corrupt_capture_kernel_digest", lambda d: d["digests"].__setitem__("captured_fork_join_kernel", ("0" if d["digests"]["captured_fork_join_kernel"][0] != "0" else "1") + d["digests"]["captured_fork_join_kernel"][1:])),
        ("corrupt_driver_batch_memop_digest", lambda d: d["digests"].__setitem__("driver_graph_batch_memop", ("0" if d["digests"]["driver_graph_batch_memop"][0] != "0" else "1") + d["digests"]["driver_graph_batch_memop"][1:])),
        ("corrupt_capture_edge_count", lambda d: d["stream_capture"]["fork_join"].__setitem__(3, 3)),
        ("corrupt_update_topology_code", lambda d: d["explicit_graph"]["update"].__setitem__(2, 0)),
    ]
    for name, mutate in controls:
        mutated = copy.deepcopy(golden)
        mutate(mutated)
        if not compare_records(mutated, golden):
            raise AssertionError(f"negative control {name!r} was NOT detected")


def main(argv):
    if len(argv) != 3:
        print(f"usage: {argv[0]} <runtime_gb10_parity_graphs_bin> <gb10_golden_graphs.json>", file=sys.stderr)
        return 2
    binary, golden_path = argv[1], Path(argv[2])
    golden_doc = json.loads(golden_path.read_text())
    golden = {k: golden_doc[k] for k in ("digests", "explicit_graph", "stream_capture", "driver_and_caps")}

    proc = subprocess.run([binary], capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"runtime_gb10_parity_graphs exited with {proc.returncode}:\n{proc.stderr}", file=sys.stderr)
        return 1

    actual = json.loads(proc.stdout)
    diffs = compare_records(actual, golden)
    if diffs:
        print("GB10 graphs parity mismatch:", file=sys.stderr)
        for line in diffs:
            print("  " + line, file=sys.stderr)
        return 1

    check_negative_controls(golden)
    print("check_parity_graphs: bit-exact match with NVIDIA GB10 golden (Graphs DAG, Stream Capture, Driver BatchMemOp, Batch Memcpy, Caps + 5 negative controls)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
