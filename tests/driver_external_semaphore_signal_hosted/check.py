# SPDX-License-Identifier: Apache-2.0
"""Run the frozen probes with the independently verified SDK layout as oracle."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "installed_driver_external_semaphore_signal_abi"))

from check import NAME, evaluate, has_declaration, mutate_prefix


def check(build, config, work):
    original = work / "original"
    relocated = work / "relocated"
    subprocess.run(
        ["cmake", "--install", build, "--config", config, "--prefix", original],
        check=True, stdout=subprocess.DEVNULL,
    )
    original.rename(relocated)
    if original.exists():
        raise RuntimeError("original installation prefix is still present")

    include = Path("include/cuda-emulator/include")
    if not has_declaration((relocated / include / "cuda.h").read_text()):
        raise RuntimeError(f"baseline declaration gap for {NAME}")

    reference = json.loads((HERE / "cuda-13.5-layout.json").read_text())
    cc, cxx = os.environ.get("CC", "cc"), os.environ.get("CXX", "c++")
    nominal = evaluate(cc, cxx, relocated / include, reference, work / "nominal")
    if nominal["errors"]:
        raise RuntimeError("\n".join(nominal["errors"]))
    for label, key in (("C11", "c"), ("C++17", "cpp")):
        row = nominal[key]["row"]
        print(f"{label} matched all retained CUDA 13.5 layout fields "
              f"(size {row['size']}, alignment {row['align']})")

    old = "    unsigned int reserved[12];\n  } params;\n  unsigned int flags;"
    new = old.replace("  unsigned int flags;", "  unsigned char injected_padding[4];\n  unsigned int flags;")
    mutated = work / "mutated"
    mutate_prefix(relocated, mutated, old, new)
    control = evaluate(cc, cxx, mutated / include, reference, work / "control")
    errors = set(control["errors"])
    for language in ("C11", "C++17"):
        for field, actual, expected in (("flags", 76, 72), ("reserved", 80, 76)):
            message = f"installed {language} versus CUDA.{NAME}.{field}: actual {actual}, expected {expected}"
            if message not in errors:
                raise RuntimeError(f"wrong-offset control missed {language} {field}")
            print(f"wrong-offset control rejected {language} {field} {actual} (expected {expected})")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="signal_abi_") as folder:
        check(Path(sys.argv[1]).resolve(), sys.argv[2], Path(folder))
