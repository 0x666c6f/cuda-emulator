#!/usr/bin/env bash
set -euo pipefail
kit=$(dirname "$(realpath "$0")")
output=$(realpath -m "$1")
shift
test "$#" -eq 2
for mode in Debug Release; do
  prefix=$(realpath "$1")
  shift
  consumer="$output/$mode"
  test ! -e "$consumer"
  env -u CPATH -u CPLUS_INCLUDE_PATH -u C_INCLUDE_PATH -u CMAKE_PREFIX_PATH -u cuda_emulator_DIR \
    cmake -G "Unix Makefiles" -S "$kit/fixture" -B "$consumer" -DCMAKE_BUILD_TYPE="$mode" -DCMAKE_PREFIX_PATH="$prefix" \
      -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF
  cmake --build "$consumer"
  dir="$consumer/CMakeFiles/pair_replay.dir"
  rg -Fq "$prefix/include/cuda-emulator/fp32_pairs.h" "$dir/replay.cpp.o.d"
  rg -Fq "$prefix/include/cuda-emulator/rounding.h" "$dir/replay.cpp.o.d"
  rg -Fq "$prefix/lib/" "$dir/link.txt"
  printf '%s\n' "$mode"
  ctest --test-dir "$consumer" --no-tests=error --output-on-failure -V
done
