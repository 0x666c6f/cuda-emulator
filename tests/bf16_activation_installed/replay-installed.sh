#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
prefix=$(realpath "${1:?pass an installed package prefix}")
mode=${2:?pass Debug or Release}
consumer=$(realpath -m "${3:?pass a fresh consumer build directory}")
kit=$(dirname "$(realpath "$0")")
case "$mode" in Debug|Release) ;; *) exit 2 ;; esac
test ! -e "$consumer"
env -u CPATH -u CPLUS_INCLUDE_PATH -u C_INCLUDE_PATH -u CMAKE_PREFIX_PATH -u cuda_emulator_DIR \
  cmake -G 'Unix Makefiles' -S "$kit/fixture" -B "$consumer" \
    -DCMAKE_BUILD_TYPE="$mode" -DCMAKE_PREFIX_PATH="$prefix" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DBUILD_TESTING=ON \
    -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF
cmake --build "$consumer" --parallel 2
python3 -IB - "$prefix" "$consumer" "$kit" <<'PY'
from pathlib import Path
import shlex
import sys

prefix, build, kit = map(Path, sys.argv[1:])
installed = (prefix / "include/cuda-emulator").resolve()
checkout_headers = (kit.parents[1] / "emu").resolve()
target = build / "CMakeFiles/activation_replay.dir"
rule = (target / "launch.cpp.o.d").read_text().replace('\\\n', "")
_, separator, prerequisites = rule.partition(":")
assert separator, "missing dependency rule"
dependencies = {(build / path).resolve() for path in shlex.split(prerequisites)}
for name in ("approx_ftz.h", "approx_unit.h", "api.h"):
    assert (installed / name).resolve() in dependencies, name
for path in dependencies:
    assert not path.is_relative_to(checkout_headers), path
    package_header = ("include", "cuda-emulator") in zip(path.parts, path.parts[1:])
    if package_header:
        assert path.is_relative_to(installed), path
link_args = shlex.split((target / "link.txt").read_text())
assert str(prefix / "lib/libcuda_emulator_sim.a") in link_args
print("Verified headers and simulator library from the requested install")
PY
ctest --test-dir "$consumer" --output-on-failure --no-tests=error -V
