#!/usr/bin/env bash
set -euo pipefail
kit=$(dirname "$(realpath "$0")")
source_dir=$(realpath "${1:?pass the cuda-emulator source tree}")
out=$(realpath -m "${2:?pass a fresh results directory}")
mkdir "$out"
for mode in Debug Release; do
  core="$out/core-$mode"
  prefix="$out/prefix-$mode"
  cmake -S "$source_dir" -B "$core" -DCMAKE_BUILD_TYPE="$mode" -DBUILD_TESTING=OFF
  cmake --build "$core" --parallel 4
  cmake --install "$core" --prefix "$prefix"
  python3 -IB "$source_dir/tools/check_core.py" --package "$prefix"
  bash "$kit/replay-installed.sh" "$prefix" "$mode" "$out/replay-$mode"
done
