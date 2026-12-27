# SPDX-License-Identifier: Apache-2.0
"""Build a CPU probe from the pinned K07 prefix, item lookup and route guard."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
HEAD = "eff3b1e192c37b7dc3b488ab34ab483c58a8927a"


def prepare(repo, tmp):
    def read(path, digest):
        data = (repo / "crates/sparkplug-cuda" / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"source mismatch: {path}")
        return data.decode("utf-8").splitlines(keepends=True)

    def write(name, text):
        (tmp / name).write_text(text, encoding="utf-8")

    head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True, timeout=5)
    if head.strip() != HEAD:
        raise ValueError("unexpected Sparkplug revision")
    read("tests/experts.rs", "505808e75e090ad48e260322de4f16f77e5dddc85e17fb39e375be0964a9690f")
    h = read("kernels/k06_experts.cuh", "cc3b6f5f498e6e8a25dc9454cc55392c48cfdd38296ca3e5ef42cafaaf8da805")
    k = read("kernels/k06_experts.cu", "e2ccc70b6a6b965ce194929aeb2c7be148e8a5dd213c714c2dd3d16c6d5e2d58")
    write("types.inc", "".join(h[25:49] + k[275:295] + k[1014:1020]))
    write("prefix.inc", "".join(k[346:348] + k[350:363] + k[367:368]))
    write("item.inc", "".join(k[376:390]))

    # Omit the activation pointers. Observe each attempted read before it happens.
    route = "".join(k[396:399] + k[400:401] + ["        observe(r);\n"] + k[401:404] + k[405:408])
    guard = "if (r < cnt)"
    if route.count(guard) != 1:
        raise ValueError("missing or ambiguous route guard")
    write("route.inc", route)
    write("inclusive.inc", route.replace(guard, "if (r <= cnt)"))


def main(repo):
    with tempfile.TemporaryDirectory(prefix="k07-") as directory:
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
