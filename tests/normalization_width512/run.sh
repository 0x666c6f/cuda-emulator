#!/usr/bin/env bash
set -euo pipefail
kit=$(dirname "$(realpath "$0")")
source_dir=$(realpath "$1")
out=$(realpath -m "$2")
for mode in Debug Release; do
  core="$out/core-$mode"
  prefix="$out/prefix-$mode"
  test ! -e "$core" && test ! -e "$prefix"
  cmake -S "$source_dir" -B "$core" -DCMAKE_BUILD_TYPE="$mode" -DBUILD_TESTING=OFF
  cmake --build "$core" --parallel 4
  cmake --install "$core" --prefix "$prefix"
  python3 -IB "$source_dir/tools/check_core.py" --package "$prefix"
done
bash "$kit/check-installs.sh" "$out"
