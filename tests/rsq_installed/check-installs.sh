#!/usr/bin/env bash
set -euo pipefail
kit=$(dirname "$(realpath "$0")")
source_dir=$(realpath "$1")
output=$(realpath -m "$2")
for mode in Debug Release; do
  prefix="$output/prefix-$mode"
  python3 -IB "$source_dir/tools/check_core.py" --package "$prefix"
  for order in 0 1; do
    case_dir="$output/replay-$mode-$order"
    mkdir "$case_dir"
    opt=(-O0 -g)
    if [[ $mode == Release ]]; then opt=(-O3 -DNDEBUG); fi
    flags=(-std=c++17 "${opt[@]}" -U_FORTIFY_SOURCE -fno-strict-aliasing
      -fno-extern-tls-init -ffp-contract=off -pthread)
    inc="$prefix/include/cuda-emulator"
    env -u CPATH -u CPLUS_INCLUDE_PATH -u C_INCLUDE_PATH g++ "${flags[@]}" -I"$inc" -I"$inc/include" \
      -DCUDA_EMULATOR_TRANSLATE_PTX -DDEVICE_MATH_FIRST="$order" -E -P \
      -MD -MF "$case_dir/deps" "$kit/fixture/replay.cpp" -o "$case_dir/input.ii"
    for header in approx_ftz.h device_math.h ptx_inline.h; do
      rg -Fq "$inc/$header" "$case_dir/deps"
    done
    python3 -IB "$source_dir/tools/inline_ptx.py" "$case_dir/input.ii" --strict \
      -o "$case_dir/lowered.ii" --report "$case_dir/ops.json"
    test "$(rg -Fc '::emu::ptx::measured<2>' "$case_dir/lowered.ii")" = 1
    g++ "${flags[@]}" "$case_dir/lowered.ii" "$prefix/lib/libcuda_emulator_sim.a" -o "$case_dir/replay"
    printf '%s device_math_first=%s\n' "$mode" "$order"
    for arm in nominal wrong-output; do
      python3 -IB "$kit/fixture/check.py" "$case_dir/replay" "$arm"
    done
  done
done
