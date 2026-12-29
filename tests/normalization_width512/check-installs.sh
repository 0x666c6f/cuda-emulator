#!/usr/bin/env bash
set -euo pipefail
kit=$(dirname "$(realpath "$0")")
out=$(realpath "$1")
for mode in Debug Release; do
  original="$out/prefix-$mode"
  prefix="$out/relocated/$mode emulator"
  consumer="$out/consumer-$mode"
  staged="$out/staged-$mode"
  install="$out/relocated/$mode replay"
  test ! -e "$consumer" && test ! -e "$prefix" && test ! -e "$staged" && test ! -e "$install"
  mkdir -p "$out/relocated"
  mv "$original" "$prefix"
  env -u CPATH -u CPLUS_INCLUDE_PATH -u C_INCLUDE_PATH -u CMAKE_PREFIX_PATH -u cuda_emulator_DIR \
    cmake -G 'Unix Makefiles' -S "$kit/fixture" -B "$consumer" \
      -DCMAKE_BUILD_TYPE="$mode" -DCMAKE_PREFIX_PATH="$prefix" \
      -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF
  cmake --build "$consumer"
  d="$consumer/CMakeFiles/norm_replay.dir"
  rg -Fq 'emulator/include/cuda-emulator/api.h' "$d/replay.cpp.o.d"
  rg -Fq 'emulator/include/cuda-emulator/cuda_builtins.h' "$d/replay.cpp.o.d"
  rg -Fq "$prefix/lib/" "$d/link.txt"
  cmake --install "$consumer" --prefix "$staged"
  mv "$staged" "$install"
  printf '%s relocated installed replay\n' "$mode"
  (cd "$out/relocated"; env -u PYTHONPATH -u PYTHONHOME -u LD_LIBRARY_PATH \
    "$install/share/normalization-width512/run-installed.sh")
done
