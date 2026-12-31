#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ ${1:-} == --relocated ]]; then
  prefix=$(realpath "$2")
  work=$(realpath -m "$3")
  mkdir "$work"
else
  work=$(mktemp -d)
  trap 'cmake -E rm -rf "$work"' EXIT
  prefix="$work/relocated package"
  cmake --install "$1" --config "$2" --prefix "$work/original"
  mv "$work/original" "$prefix"
  test ! -e "$work/original"
  python3 -IB "$here/../../tools/check_core.py" --package "$prefix"
fi
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
test -f "$archive"

expected="$here/gb10.txt"
for mode in legacy per-thread; do
  options=()
  if [[ "$mode" == per-thread ]]; then
    options=(-DCUDA_API_PER_THREAD_DEFAULT_STREAM)
  fi
  c++ -std=c++17 "${options[@]}" -I"$prefix/include/cuda-emulator/include" \
      "$here/replay.cpp" "$archive" -pthread -o "$work/$mode"
  "$work/$mode" > "$work/$mode.txt"
  diff -u "$expected" "$work/$mode.txt"

  # Substitute an unclamped positive request in the actual replay output.
  sed 's/^priority 999 .*/priority 999 999/' "$work/$mode.txt" > "$work/$mode-unclamped.txt"
  if diff -u "$expected" "$work/$mode-unclamped.txt"; then
    echo "$mode: unclamped positive priority escaped detection" >&2
    exit 1
  else
    test "$?" -eq 1
  fi
  echo "$mode: exact range and priorities matched, unclamped positive control rejected"
done
