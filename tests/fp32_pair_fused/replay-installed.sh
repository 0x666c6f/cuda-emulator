#!/usr/bin/env bash
set -euo pipefail
kit=$(dirname "$(realpath "$0")")
prefix=$(realpath "${1:?pass an installed package prefix}")
mode=${2:?pass Debug or Release}
out=$(realpath -m "${3:?pass a fresh consumer directory}")
[[ $mode == Debug || $mode == Release ]]
mkdir "$out"
consumer="$out/consumer"
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH CMAKE_PREFIX_PATH cuda_emulator_DIR
cmake -G 'Unix Makefiles' -S "$kit" -B "$consumer" \
  -DCMAKE_BUILD_TYPE="$mode" -DCMAKE_PREFIX_PATH="$prefix" \
  -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF
cmake --build "$consumer"
obj="$consumer/CMakeFiles/fp32_pair_fused_replay.dir"
rg -Fq "$prefix/include/cuda-emulator/fp32_pairs.h" "$obj/replay.cpp.o.d"
rg -Fq "$prefix/lib/" "$obj/link.txt"
ctest --test-dir "$consumer" --output-on-failure --no-tests=error -V
python3 -IB "$kit/installed-controls.py" "$kit" "$prefix" "$out" "$mode"
