#!/usr/bin/env bash
set -euo pipefail
kit=$(dirname "$(realpath "$0")")
source_dir=$(realpath "$1")
out=$(realpath -m "$2")
for mode in Debug Release; do
  core="$out/core-$mode"
  prefix="$out/prefix-$mode"
  consumer="$out/consumer-$mode"
  test ! -e "$core" && test ! -e "$prefix" && test ! -e "$consumer"
  cmake -S "$source_dir" -B "$core" -DCMAKE_BUILD_TYPE="$mode" -DBUILD_TESTING=OFF
  cmake --build "$core" --parallel 6
  cmake --install "$core" --prefix "$prefix"
  python3 -IB "$source_dir/tools/check_core.py" --package "$prefix"
  env -u CPATH -u CPLUS_INCLUDE_PATH -u C_INCLUDE_PATH -u CMAKE_PREFIX_PATH -u cuda_emulator_DIR \
    cmake -G "Unix Makefiles" -S "$kit/fixture" -B "$consumer" -DCMAKE_BUILD_TYPE="$mode" -DCMAKE_PREFIX_PATH="$prefix" \
      -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF
  cmake --build "$consumer" --parallel 4
  for arm in nominal swap; do
    rg -Fq "$prefix/include/cuda-emulator/e4m3x2.h" "$consumer/CMakeFiles/fp8_$arm.dir/fp8.cpp.o.d"
    rg -Fq "$prefix/include/cuda-emulator/e5m2x2.h" "$consumer/CMakeFiles/fp8_$arm.dir/fp8.cpp.o.d"
    rg -Fq "$prefix/include/cuda-emulator/ue8m0x2.h" "$consumer/CMakeFiles/scales_$arm.dir/scales.cpp.o.d"
    rg -Fq "$prefix/lib/" "$consumer/CMakeFiles/fp8_$arm.dir/link.txt"
    rg -Fq "$prefix/lib/" "$consumer/CMakeFiles/scales_$arm.dir/link.txt"
  done
  ctest --test-dir "$consumer" --no-tests=error --output-on-failure -V
done
