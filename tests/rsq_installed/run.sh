#!/usr/bin/env bash
set -euo pipefail
kit=$(dirname "$(realpath "$0")")
source_dir=$(realpath "$1")
output=$(realpath -m "$2")
for mode in Debug Release; do
  core="$output/core-$mode"
  prefix="$output/prefix-$mode"
  test ! -e "$core" && test ! -e "$prefix"
  cmake -S "$source_dir" -B "$core" -DCMAKE_BUILD_TYPE="$mode" -DBUILD_TESTING=OFF
  cmake --build "$core" --parallel 6
  cmake --install "$core" --prefix "$prefix"
done
bash "$kit/check-installs.sh" "$source_dir" "$output"
