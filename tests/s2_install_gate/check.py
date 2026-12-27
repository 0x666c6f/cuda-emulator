# SPDX-License-Identifier: Apache-2.0 AND MIT
# MXFP4-S2 layout derived from spark.cu, Copyright (c) 2026 André Ginja. See NOTICE.
"""Exercise only the decision after spk_rt_s2_pack reads its four counters."""

import hashlib
from pathlib import Path
import subprocess
import sys

PIN = "eff3b1e192c37b7dc3b488ab34ab483c58a8927a"
CU = "kernels/k08_s2.cu"
PINS = {
    CU: "d3c2899e434786970a2ae1a4c06a1976f0f55d02200916343f4c347c6e8d9d2b",
    "kernels/k08_s2.cuh": "70619919fdf21a4d19cebfbb2a0f1a2521642ea71b10070fef78b817187a5081",
    "include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    "include/sparkplug_s2.h": "f1360be8abd51c2419ee7e99c963ae4df7295b6372881622b9fbcb485415fad7",
    "tests/packed_scales.rs": "5369633052342a3bc5068bd9ebf6404fe5a2f56615bee940261e6fc21dec0627",
}


def main(root, build):
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root).decode().strip() != PIN:
        raise SystemExit("wrong Sparkplug revision")
    files = {}
    for name, digest in PINS.items():
        data = (root / "crates/sparkplug-cuda" / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"source mismatch: {name}")
        files[name] = data

    # Lines 615-623 include the closing brace. Keep the unmodified bytes for the real path.
    tail = b"".join(files[CU].splitlines(keepends=True)[614:623])
    test = b"count[2] > kOverRows"
    if tail.count(test) != 1 or not tail.endswith(b"}\n"):
        raise SystemExit("unexpected decision tail")
    build.mkdir()
    for name, data in files.items():
        if name.endswith((".h", ".cuh")):
            (build / Path(name).name).write_bytes(data)
    (build / "tail.inc").write_bytes(tail)
    (build / "boundary.inc").write_bytes(tail.replace(test, b"count[2] >= kOverRows"))
    source = Path(__file__).resolve().with_name("probe.cpp")
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O0",
                    "-I.", str(source), "-o", "probe"], cwd=build, check=True)
    subprocess.run(["./probe"], cwd=build, check=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: check.py SPARKPLUG_ROOT NEW_OUTPUT_DIRECTORY")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
