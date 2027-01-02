#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated package"
cmake --install "$1" --config "$2" --prefix "$work/original" > "$work/install.log"
mv "$work/original" "$prefix"
test ! -e "$work/original"
python3 -IB "$here/../../tools/check_core.py" --package "$prefix"
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
test -f "$archive"
for mode in legacy per-thread; do
  options=()
  if [[ "$mode" == per-thread ]]; then
    options=(-DCUDA_API_PER_THREAD_DEFAULT_STREAM)
  fi
  c++ -std=c++17 "${options[@]}" -I"$prefix/include/cuda-emulator/include" \
      "$here/replay.cpp" "$archive" -pthread -o "$work/$mode"
  "$work/$mode" > "$work/observed.txt"
  diff -u "$here/gb10.txt" "$work/observed.txt"
  echo "$mode observed:"
  cat "$work/observed.txt"

  # Independently plant a write after each callback refusal.
  for handle in legacy per-thread; do
    awk -v row="$handle-callback" '$1 == row {$4 = 0} {print}' \
      "$work/observed.txt" > "$work/control.txt"
    if diff -u "$here/gb10.txt" "$work/control.txt"; then
      echo "$mode: $handle refusal-write control escaped detection" >&2
      exit 1
    else
      test "$?" -eq 1
    fi
    echo "$mode: $handle refusal-write control rejected"
  done
done
