#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "$1")
config=$2
output=$(realpath -m "$3")
mkdir "$output"
prefix="$output/relocated package"
cmake --install "$repo/build-$config" --prefix "$output/original-prefix" > "$output/install.log"
mv "$output/original-prefix" "$prefix"
test ! -e "$output/original-prefix"
python3 -IB "$repo/tools/check_core.py" --package "$prefix"
cp -R "$here/consumer" "$output/consumer-src"
cmake -S "$output/consumer-src" -B "$output/build" -G 'Unix Makefiles' \
  -DCMAKE_BUILD_TYPE="$config" -DCMAKE_PREFIX_PATH="$prefix" > "$output/configure.log"
cmake --build "$output/build" --parallel 2 > "$output/build.log"
for mode in legacy per-thread; do
  target="$output/build/CMakeFiles/$mode.dir"
  sed 's/\\ / /g' "$target/replay.cpp.o.d" |
    rg -F "$prefix/include/cuda-emulator/include/cuda_runtime_api.h"
  rg -F "$prefix/lib/libcuda_emulator_sim.a" "$target/link.txt"
  python3 -IB "$here/compare.py" "$output/build/$mode" "$mode" "$output"
done
