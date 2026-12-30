#!/usr/bin/env bash
set -euo pipefail
kit=$(dirname "$(realpath "$0")")
out=$(realpath -m "$1")
shift
test "$#" -eq 2
for mode in Debug Release; do
  prefix=$(realpath "$1")
  shift
  consumer="$out/consumer-$mode"
  test ! -e "$consumer"
  env -u CPATH -u CPLUS_INCLUDE_PATH -u C_INCLUDE_PATH -u CMAKE_PREFIX_PATH -u cuda_emulator_DIR \
    cmake -G "Unix Makefiles" -S "$kit/fixture" -B "$consumer" -DCMAKE_BUILD_TYPE="$mode" -DCMAKE_PREFIX_PATH="$prefix" \
      -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF
  cmake --build "$consumer"
  d="$consumer/CMakeFiles/composition_replay.dir"
  rg -Fq "$prefix/include/cuda-emulator/e4m3x2.h" "$d/warp.cpp.o.d"
  rg -Fq "$prefix/lib/" "$d/link.txt"
  printf '%s\n' "$mode"
  ctest --test-dir "$consumer" --no-tests=error --output-on-failure -V
done
