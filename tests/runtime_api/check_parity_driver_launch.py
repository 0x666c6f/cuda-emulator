#!/usr/bin/env python3
"""Replay and verify GB10 sm_121a parity for Driver Launch & Legacy Param APIs, plus 5 negative controls."""
import json
import subprocess
import sys
from pathlib import Path


def compare(golden, actual):
    diffs = []
    for k, v in golden.items():
        if k not in actual:
            diffs.append(f"missing key {k}")
        elif actual[k] != v:
            diffs.append(f"{k}: golden={v!r} actual={actual[k]!r}")
    for k in actual:
        if k not in golden:
            diffs.append(f"extra key {k}")
    return diffs


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: check_parity_driver_launch.py <exe> <golden.json>")
    exe, golden_path = sys.argv[1], Path(sys.argv[2])
    golden = json.loads(golden_path.read_text())
    out = subprocess.check_output([exe], text=True)
    actual = json.loads(out)

    diffs = compare(golden, actual)
    if diffs:
        sys.exit("GB10 parity mismatch:\n" + "\n".join(diffs))

    # 5 negative controls: deliberately wrong values must be caught
    controls = [
        ("lk_smem_49153", 0),
        ("lex_cl9_no_optin", 0),
        ("lex_coop_big", 0),
        ("cb_lk", 0),
        ("proc_found_12", 11),
    ]
    for k, wrong in controls:
        mut = dict(actual)
        mut[k] = wrong
        if not compare(golden, mut):
            sys.exit(f"Negative control failed to detect mutated {k}={wrong}")

    print(f"GB10 parity PASS: {len(golden)}/75 exact return codes + 5/5 negative controls caught")


if __name__ == "__main__":
    main()
