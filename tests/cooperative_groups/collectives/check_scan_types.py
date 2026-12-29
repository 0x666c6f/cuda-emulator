# SPDX-License-Identifier: Apache-2.0
"""Compile independently on CPU. Add --nvcc to verify the CUDA 13.5 matrix."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
EMU = HERE.parents[2] / "emu"
OPS = ("reduce", "inclusive_scan", "exclusive_scan")
# Each mask lists the accepted operations in OPS order. A second mask
# asks for the coalesced overloads in addition to the static tile.
CASES = (
    ("plus<double>", "111", "111"),
    ("custom max", "111"),
    ("mutable reference result", "100", "000"),
    ("const reference result", "111", "111"),
    ("rvalue reference result", "000", "000"),
    ("both parameters mutable", "011", "011"),
    ("float result", "000"),
    ("void result", "000"),
    ("convertible result", "000"),
    ("unrelated template argument", "011"),
    ("plus<float>", "000"),
    ("bit_xor<double>", "000"),
    ("const less<double>", "111"),
    ("lambda", "111"),
)
NV_DIAG = {
    2: "initial value of reference to non-const must be an lvalue",
    4: "an rvalue reference cannot be bound to an lvalue",
    5: "cannot be called with the given argument list",
    9: "Operator and argument types differ",
    11: "expression must have integral or unscoped enum type",
}
DIAG = {
    2: "mutable reference to a temporary",
    4: "rvalue reference to an accumulator",
    5: "must accept a shuffled temporary",
    6: "must preserve value type",
    7: "must preserve value type",
    8: "must preserve value type",
    9: "template argument must match",
    10: "must preserve value type",
    11: "cannot use floating-point values",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--nvcc", type=Path)
    parser.add_argument("--launcher", default=os.environ.get("CACHE"))
    args = parser.parse_args()
    jobs = [(k, sparse, op, flag == "1") for k, (_, *pairs) in enumerate(CASES)
            for sparse, mask in enumerate(pairs) for op, flag in zip(OPS, mask)]

    def compile_case(job):
        k, sparse, op, accepted = job
        tag = f"cg-{k}-{sparse}-{op}"
        command = [args.launcher] if args.launcher else []
        if args.nvcc:
            command += [args.nvcc, "-arch=sm_121a", "-x", "cu"]
            tag += "-device"
        else:
            command += ["g++", "-Werror=return-local-addr", f"-I{EMU}", f"-I{EMU / 'include'}"]
        command += ["-std=c++17", f"-DCG_PROBE_KIND={k}", f"-DCG_PROBE_SPARSE={sparse}",
                    f"-DCG_PROBE_OP={op}", "-c", HERE / "scan_types.cpp", "-o", args.build / (tag + ".o")]
        p = subprocess.run(command, capture_output=True, text=True, timeout=90)
        msg = p.stdout + p.stderr
        if accepted:
            ok = p.returncode == 0
            if args.nvcc and k in (2, 3):
                ok = ok and "returning reference to local variable" in msg
        elif args.nvcc:
            reason = NV_DIAG.get(k, "Operator input and output types differ")
            ok = p.returncode > 0 and any("error:" in line and reason in line for line in msg.splitlines())
        else:
            ok = p.returncode > 0 and DIAG[k] in msg
        if not ok:
            raise SystemExit(f"{tag} ({CASES[k][0]}), expected accepted={accepted}\n{msg[:2000]}")

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(compile_case, jobs))
    count = sum(j[-1] for j in jobs)
    print(f"{'CUDA' if args.nvcc else 'CPU'}: {count} accepted, {len(jobs)-count} rejected as expected")


if __name__ == "__main__":
    main()
