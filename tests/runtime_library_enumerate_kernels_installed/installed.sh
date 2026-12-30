#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated package"
cmake --install "$1" --config "$2" --prefix "$work/original" > "$work/install.log"
mv "$work/original" "$prefix"
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
test -f "$archive"

for mode in legacy per-thread; do
  options=()
  if [[ "$mode" == per-thread ]]; then
    options=(-DCUDA_API_PER_THREAD_DEFAULT_STREAM)
  fi
  c++ -std=c++17 -Wall -Wextra -Werror "${options[@]}" \
    -I"$prefix/include/cuda-emulator/include" "$here/probe.cpp" \
    "$archive" -pthread -o "$work/probe"
  "$work/probe" > "$work/observed.txt"
  diff -u "$here/expected.txt" "$work/observed.txt"
  echo "$mode observed:"
  cat "$work/observed.txt"
done
