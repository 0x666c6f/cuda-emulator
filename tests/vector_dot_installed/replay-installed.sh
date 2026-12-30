#!/usr/bin/env bash
set -euo pipefail
kit=$(dirname "$(realpath "$0")")
prefix=$(realpath "${1:?pass the installed cuda-emulator prefix}")
mode=${2:?pass Debug or Release}
out=$(realpath -m "${3:?pass a fresh results directory}")
[[ $mode == Debug || $mode == Release ]]
mkdir "$out"
consumer="$out/consumer"
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH CMAKE_PREFIX_PATH cuda_emulator_DIR
cmake -G 'Unix Makefiles' -S "$kit/fixture" -B "$consumer" \
  -DCMAKE_BUILD_TYPE="$mode" -DCMAKE_PREFIX_PATH="$prefix" \
  -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF
cmake --build "$consumer"
d="$consumer/CMakeFiles/vector_dot_replay.dir"
rg -Fq "$prefix/include/cuda-emulator/integer.h" "$d/cpu.cpp.o.d"
rg -Fq "$prefix/include/cuda-emulator/include/vector_types.h" "$d/cpu.cpp.o.d"
rg -Fq "$prefix/lib/" "$d/link.txt"
ctest --test-dir "$consumer" --output-on-failure --no-tests=error -V
python3 -IB "$kit/controls.py" "$kit/fixture" "$prefix" "$out" "$mode"
