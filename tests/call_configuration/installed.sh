#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
build=$(realpath "$1")
config=$2
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated-prefix"
cmake --install "$build" --config "$config" --prefix "$work/staging-prefix" > "$work/install.log"
mv "$work/staging-prefix" "$prefix"
python3 -IB "$root/tools/check_core.py" --package "$prefix"

cp -R "$here/consumer" "$work/source"
sed -e 's/launch_configurations\.back()/launch_configurations.front()/' \
    -e 's/launch_configurations\.pop_back()/launch_configurations.erase(launch_configurations.begin())/' \
    "$root/emu/launch_memory.cpp" > "$work/source/fifo.cpp"
cmake -S "$work/source" -B "$work/consumer" -G 'Unix Makefiles' \
  -DCMAKE_BUILD_TYPE="$config" -DCMAKE_PREFIX_PATH="$prefix"
cmake --build "$work/consumer" --parallel 2
inc="$prefix/include/cuda-emulator/include"
grep -F "$inc/cuda_runtime.h" "$work/consumer/CMakeFiles/replay.dir/replay.cpp.o.d" > /dev/null
grep -F "$prefix/" "$work/consumer/CMakeFiles/replay.dir/link.txt" |
  grep -F 'libcuda_emulator_sim.a' > /dev/null

mkdir "$work/wrong-type"
sed 's/unsigned CUDARTAPI __cudaPushCallConfiguration/int CUDARTAPI __cudaPushCallConfiguration/' \
    "$inc/cuda_runtime.h" > "$work/wrong-type/cuda_runtime.h"
compiler=$(sed -n 's/^CMAKE_CXX_COMPILER:FILEPATH=//p' "$work/consumer/CMakeCache.txt")
if "$compiler" -std=c++17 -I"$work/wrong-type" -I"$inc" -fsyntax-only \
    "$work/source/replay.cpp" > "$work/wrong-type.log" 2>&1; then
  echo "Signed-return control unexpectedly compiled" >&2
  exit 1
fi
grep -F 'static assertion failed: push signature must match CUDA 13.5' "$work/wrong-type.log"
python3 -IB "$here/check.py" "$work/consumer/replay" "$work/consumer/wrong_order"
