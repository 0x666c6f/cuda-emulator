#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath "$0")")
prefix=$(realpath "${1:?pass an installed package}")
mode=${2:?pass Debug or Release}
out=$(realpath -m "${3:?pass a fresh consumer directory}")
case "$mode" in Debug|Release) ;; *) exit 2 ;; esac
test ! -e "$out"
env -u CPATH -u CPLUS_INCLUDE_PATH -u C_INCLUDE_PATH -u CMAKE_PREFIX_PATH -u cuda_emulator_DIR \
  cmake -G 'Unix Makefiles' -S "$here" -B "$out" -DCMAKE_BUILD_TYPE="$mode" \
    -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF \
    -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF
cmake --build "$out"
obj="$out/CMakeFiles/e4m3_key_replay.dir"
dep_prefix=${prefix// /\\ }
grep -Fq -- "$dep_prefix/include/cuda-emulator/tensor_inputs.h" "$obj/check.cpp.o.d"
grep -Fq -- "$prefix/lib/libcuda_emulator_sim.a" "$obj/link.txt"
cmake --install "$out" --config "$mode" --prefix "$out/staged"
mv -- "$out/staged" "$out/relocated replay"
replay="$out/relocated replay/share/e4m3-key-replay"
python3 -IB "$replay/verify.py" "$replay/e4m3_key_replay"
