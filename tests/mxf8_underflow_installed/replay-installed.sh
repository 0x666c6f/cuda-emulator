#!/usr/bin/env bash
set -euo pipefail
kit=$(dirname "$(realpath "$0")")
prefix=$(realpath "${1:?pass the installed emulator prefix}")
mode=${2:?pass Debug or Release}
out=$(realpath -m "${3:?pass a fresh consumer build directory}")
arm=${4:-nominal}
[[ $mode == Debug || $mode == Release ]]
wrong=OFF
case "$arm" in
  nominal) ;;
  wrong-floor) wrong=ON ;;
  *) exit 2 ;;
esac
test ! -e "$out"
env -u CPATH -u CPLUS_INCLUDE_PATH -u C_INCLUDE_PATH -u CMAKE_PREFIX_PATH -u cuda_emulator_DIR \
  cmake -G 'Unix Makefiles' -S "$kit/fixture" -B "$out" -DCMAKE_BUILD_TYPE="$mode" \
    -DCMAKE_PREFIX_PATH="$prefix" -DWRONG_FLOOR="$wrong" \
    -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF
cmake --build "$out" --parallel 2
for path in scalar warp; do
  rg -Fq "$prefix/include/cuda-emulator/tensor_sum.h" "$out/CMakeFiles/$path.dir/$path.cpp.o.d"
  rg -Fq "$prefix/lib/" "$out/CMakeFiles/$path.dir/link.txt"
done
printf '%s %s\n' "$mode" "$arm"
ctest --test-dir "$out" --output-on-failure --no-tests=error -V
