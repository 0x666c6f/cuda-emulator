# SPDX-License-Identifier: Apache-2.0
"""Compile public CUDA forms. No GPU execution is needed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile

CASES = {
    **{f"static {n}": (f"WIDTH={n}",) for n in (33, 64, 96, 128, 256, 512, 1024, 2048)},
    **{f"operations {n}": (f"WIDTH={n}", "OPERATIONS") for n in (64, 128, 256, 512, 1024)},
    "user scratch 64": ("EXPLICIT_SCRATCH",),
    "required user scratch": ("EXPLICIT_SCRATCH", "_CG_USER_PROVIDED_SHARED_MEMORY"),
    "nested 128 to 64": ("NESTED",),
    "nested 128 to 128": ("NESTED", "WIDTH=128"),
    "nested 128 to 256": ("NESTED", "WIDTH=256"),
    "coalesced parent": ("COALESCED_PARENT",),
    "runtime width argument": ("DYNAMIC",),
    "generic thread_group conversion": ("GENERIC",),
    "ballot": ("BALLOT",),
    "shuffle up": ("SHUFFLE_UP",),
    "shuffle down": ("SHUFFLE_DOWN",),
    "shuffle xor": ("SHUFFLE_XOR",),
    "match all": ("MATCH_ALL",),
    "match any": ("MATCH",),
    "16-byte shuffle": ("WIDE_SHUFFLE",),
    "16-byte reduce": ("WIDE_REDUCE",),
    "16-byte scan": ("WIDE_SCAN",),
    "16-byte invoke broadcast": ("WIDE_INVOKE",),
}


ACCEPTED = {
    *(f"static {n}" for n in (64, 128, 256, 512, 1024)),
    *(f"operations {n}" for n in (64, 128, 256, 512, 1024)),
    "user scratch 64", "required user scratch", "nested 128 to 64",
    "runtime width argument",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", default="/usr/local/cuda-13.5/bin/nvcc")
    parser.add_argument("--launcher")
    args = parser.parse_args()
    src = Path(__file__).with_name("cuda_forms.cu")

    with tempfile.TemporaryDirectory() as work:
        def compile_case(item):
            i, (name, flags) = item
            cmd = ([args.launcher] if args.launcher else []) + [
                args.nvcc, "-std=c++17", "-arch=sm_121a", "-c", str(src),
                "-o", str(Path(work) / f"{i}.o"), *("-D" + flag for flag in flags),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            diag = next((line.strip() for line in result.stderr.splitlines() if "error:" in line), "")
            return name, result.returncode, diag

        with ThreadPoolExecutor(max_workers=4) as pool:
            measured = set()
            for name, code, diag in pool.map(compile_case, enumerate(CASES.items())):
                if code and not diag:
                    raise RuntimeError(f"{name}: nvcc failed before a source diagnostic")
                if not code:
                    measured.add(name)
                print(f"{name}: {'rejected' if code else 'accepted'}" + (f" ({diag})" if diag else ""))

    if measured != ACCEPTED:
        raise SystemExit(f"unexpected compile results: {sorted(measured ^ ACCEPTED)}")
    print(f"{len(measured)} accepted, {len(CASES) - len(measured)} rejected")


if __name__ == "__main__":
    main()
