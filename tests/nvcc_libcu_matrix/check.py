#!/usr/bin/env python3
"""Installed-consumer compatibility matrix for nvcc.h + libcu++ include ordering.

Usage:
  python3 -IB tests/nvcc_libcu_matrix/check.py BUILD_DIR LIBCUDACXX [CXX]

Installs cuda_emulator into a temporary prefix, runs tools/check_core.py --package,
and compiles 48 probes from a separate consumer directory with -H (asserting zero
source-tree header includes):
  - 4 headers: cuda/std/numeric, cuda/std/bit, cuda/std/atomic, cuda/warp
  - 3 include modes:
      * nvcc_before: -include nvcc.h before <header>
      * nvcc_after:  <header> before #include "nvcc.h"
      * no_nvcc:     #include "cuda_builtins.h" before <header> (control)
  - 4 opt-in combinations:
      * default
      * -DCUDA_EMU_ENABLE_HALF_CLASSES
      * -DCCCL_DISABLE_FP16_SUPPORT
      * -DCUDA_EMU_ENABLE_HALF_CLASSES -DCCCL_DISABLE_FP16_SUPPORT

Requires 44/48 PASS (all 16 nvcc_before + all 16 nvcc_after + 12 no_nvcc controls)
and pins the remaining 4 standalone no_nvcc <cuda/std/numeric> failures to
`'__add_overflow_host' is not a member of 'cuda'`.
"""
import concurrent.futures
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1].resolve()
FLAGS = ["-std=c++17", "-w", "-fsyntax-only", "-ffp-contract=off", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE"]

HEADERS = [
    "cuda/std/numeric",
    "cuda/std/bit",
    "cuda/std/atomic",
    "cuda/warp",
]

OPTINS = [
    ("default", []),
    ("half", ["-DCUDA_EMU_ENABLE_HALF_CLASSES"]),
    ("no_fp16", ["-DCCCL_DISABLE_FP16_SUPPORT"]),
    ("half+no_fp16", ["-DCUDA_EMU_ENABLE_HALF_CLASSES", "-DCCCL_DISABLE_FP16_SUPPORT"]),
]

EXPECTED_FIRST_ERROR = {
    ("cuda/std/numeric", "nvcc_before"): None,
    ("cuda/std/numeric", "nvcc_after"):  None,
    ("cuda/std/numeric", "no_nvcc"):     "'__add_overflow_host' is not a member of 'cuda'",

    ("cuda/std/bit",     "nvcc_before"): None,
    ("cuda/std/bit",     "nvcc_after"):  None,
    ("cuda/std/bit",     "no_nvcc"):     None,

    ("cuda/std/atomic",  "nvcc_before"): None,
    ("cuda/std/atomic",  "nvcc_after"):  None,
    ("cuda/std/atomic",  "no_nvcc"):     None,

    ("cuda/warp",        "nvcc_before"): None,
    ("cuda/warp",        "nvcc_after"):  None,
    ("cuda/warp",        "no_nvcc"):     None,
}


def run_one(cxx, inc, cccl, consumer, repo_str, header, order_name, opt_name, opt_flags):
    if order_name == "nvcc_before":
        src = f"#include <{header}>\nint x = 0;\n"
        extra = ["-include", "nvcc.h"]
    elif order_name == "nvcc_after":
        src = f'#include <{header}>\n#include "nvcc.h"\nint x = 0;\n'
        extra = []
    else:
        src = f'#include "cuda_builtins.h"\n#include <{header}>\nint x = 0;\n'
        extra = []

    label = f"{header}:{order_name}:{opt_name}"
    src_file = consumer / (label.replace("/", "_").replace(":", "_").replace("+", "_") + ".cpp")
    src_file.write_text(src)
    cmd = [
        cxx, *FLAGS, "-H",
        "-I", str(inc),
        "-I", str(inc / "include"),
        "-isystem", str(cccl),
        *opt_flags, *extra,
        str(src_file),
    ]
    p = subprocess.run(cmd, cwd=str(consumer), env=dict(os.environ, LC_ALL="C"), capture_output=True, text=True)
    if repo_str in p.stderr:
        return f"FAIL [{label}]: included header from source tree {repo_str}"

    want_err = EXPECTED_FIRST_ERROR[(header, order_name)]
    if want_err is None:
        if p.returncode != 0:
            first_err = next((l.strip() for l in p.stderr.splitlines() if "error:" in l), p.stderr[:300])
            return f"FAIL [{label}]: expected PASS, got FAIL ({first_err})"
        return None

    if p.returncode == 0:
        return f"FAIL [{label}]: expected FAIL containing {want_err!r}, got PASS"
    first_err = next((l.strip() for l in p.stderr.splitlines() if "error:" in l), "")
    if want_err not in first_err:
        return f"FAIL [{label}]: first error mismatch\n  want: {want_err}\n  got:  {first_err}"
    return None


def main():
    if len(sys.argv) < 3:
        sys.exit("usage: check.py BUILD_DIR LIBCUDACXX [CXX]")
    build_dir = pathlib.Path(sys.argv[1]).resolve()
    cccl = pathlib.Path(sys.argv[2]).resolve()
    cxx = sys.argv[3] if len(sys.argv) > 3 else "g++"
    repo_str = str(REPO)

    jobs = [
        (h, order_name, opt_name, opt_flags)
        for h in HEADERS
        for order_name in ("nvcc_before", "nvcc_after", "no_nvcc")
        for opt_name, opt_flags in OPTINS
    ]
    if len(jobs) != 48:
        sys.exit(f"expected 48 probes, found {len(jobs)}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        prefix = tmp_path / "install"
        consumer = tmp_path / "consumer"
        consumer.mkdir()
        subprocess.run(["cmake", "--install", str(build_dir), "--prefix", str(prefix)], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, "-IB", str(REPO / "tools/check_core.py"), "--package", str(prefix)], check=True)
        inc = prefix / "include/cuda-emulator"
        with concurrent.futures.ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            futs = [pool.submit(run_one, cxx, inc, cccl, consumer, repo_str, *j) for j in jobs]
            bad = [f.result() for f in futs if f.result()]

    if bad:
        print("\n".join(bad), file=sys.stderr)
        sys.exit(1)
    n_pass = sum(1 for h, o, _, _ in jobs if EXPECTED_FIRST_ERROR[(h, o)] is None)
    n_pin = len(jobs) - n_pass
    print(f"nvcc_libcu_matrix: {len(jobs)}/{len(jobs)} installed probes matched ({n_pass} PASS, {n_pin} pinned standalone numeric FAIL, zero source-tree includes)")


if __name__ == "__main__":
    main()
