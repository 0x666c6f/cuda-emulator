# SPDX-License-Identifier: Apache-2.0
"""Run the pinned W25 host predicate and a single dropped-condition control."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
HEAD = "eff3b1e192c37b7dc3b488ab34ab483c58a8927a"


def read(repo, path, digest):
    data = (repo / "crates" / ("sparkplug-" + path)).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"source mismatch: {path}")
    return data.decode("utf-8").splitlines(keepends=True)


def prepare(repo, tmp):
    head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True, timeout=5)
    if head.strip() != HEAD:
        raise ValueError("unexpected Sparkplug revision")
    read(repo, "cuda/tests/experts.rs", "505808e75e090ad48e260322de4f16f77e5dddc85e17fb39e375be0964a9690f")
    read(repo, "core/src/layouts.rs", "c21d8f499a902f9ad15c0f77db5134dfc5bc51009ea89429da733742dbd07f87")
    header = read(repo, "cuda/kernels/k06_experts.cuh", "cc3b6f5f498e6e8a25dc9454cc55392c48cfdd38296ca3e5ef42cafaaf8da805")
    kernel = read(repo, "cuda/kernels/k06_experts.cu", "e2ccc70b6a6b965ce194929aeb2c7be148e8a5dd213c714c2dd3d16c6d5e2d58")

    # ExpP, Xg, XgPlan and xg_fits, with the original constants and static assertions.
    original = "".join(header[25:49] + kernel[275:295] + kernel[1010:1028])
    predicate = "".join(kernel[1024:1028])
    guard = " && XgPlan<2>::smem(w1.maxg) <= kXgSmemLimit"
    if predicate.count(guard) != 1:
        raise ValueError("missing or ambiguous stage 2 check")
    mutant = "namespace dropped {\n" + predicate.replace(guard, "") + "}\n"
    (tmp / "plans.inc").write_text(original + mutant, encoding="utf-8")


def main(repo):
    with tempfile.TemporaryDirectory(prefix="w25-") as directory:
        tmp = Path(directory)
        prepare(repo, tmp)
        exe = tmp / "probe"
        subprocess.run([
            "g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", tmp,
            HERE / "probe.cpp", "-o", exe,
        ], check=True, timeout=60)
        subprocess.run([exe], check=True, timeout=5)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: check.py SPARKPLUG_ROOT")
    main(Path(sys.argv[1]).resolve(strict=True))
