#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath "$0")")
prefix=$(realpath "${1:?pass an installed package}")
capture=$(realpath "${2:?pass the retained GB10 capture}")
mode=${3:?pass Debug or Release}
out=$(realpath -m "${4:?pass a fresh consumer directory}")
case "$mode" in Debug|Release) ;; *) exit 2 ;; esac
test ! -e "$out"
printf '%s  %s\n' 2dd79f2b1ff7bda94cc5f79cca5db56739cac79b8a8ad6f6b94569ed00ba68bd "$capture" | sha256sum --check
env -u CPATH -u CPLUS_INCLUDE_PATH -u C_INCLUDE_PATH -u CMAKE_PREFIX_PATH -u cuda_emulator_DIR \
  cmake -G 'Unix Makefiles' -S "$here" -B "$out" -DCMAKE_BUILD_TYPE="$mode" \
    -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF \
    -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF
cmake --build "$out"
obj="$out/CMakeFiles/ex2_rcp_replay.dir"
# GCC escapes spaces in Make dependencies, but not in the CMake link line.
dep_prefix=${prefix// /\\ }
for header in approx_capture.h approx_ftz.h; do
  grep -Fq -- "$dep_prefix/include/cuda-emulator/$header" "$obj/check.cpp.o.d"
done
grep -Fq -- "$prefix/lib/libcuda_emulator_sim.a" "$obj/link.txt"
cmake --install "$out" --config "$mode" --prefix "$out/staged"
mv -- "$out/staged" "$out/relocated consumer"
replay="$out/relocated consumer/bin/ex2_rcp_replay"
"$replay" "$capture" > "$out/nominal.log"
grep -Fx '67302400 words per route: EX2 0 mismatches, RCP 0 mismatches' "$out/nominal.log"
status=0
"$replay" "$capture" --wrong-zero-sign > "$out/control.log" || status=$?
test "$status" = 1
grep -Fx 'RCP first mismatch 80000000: got 7f800000, GB10 ff800000' "$out/control.log"
grep -Fx '67302400 words per route: EX2 0 mismatches, RCP 1 mismatches' "$out/control.log"
