#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
build=$(realpath "$1")
sdk=$(realpath "$2")
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated"
cmake --install "$build" --prefix "$work/staging" > "$work/install.log"
mv "$work/staging" "$prefix"
python3 -IB "$root/tools/check_core.py" --package "$prefix"

c++ -std=c++17 -fsyntax-only -I"$sdk/include" "$here/sdk-accessors.cpp"
printf '%s\n' 'CUDA 13.5 graph getter and setter use the canonical types'
inc="$prefix/include/cuda-emulator/include"
for order in API_FIRST RUNTIME_FIRST; do
  c++ -std=c++17 -D"$order" -I"$sdk/include" "$here/layout.cpp" -o "$work/sdk-$order"
  c++ -std=c++17 -D"$order" -I"$inc" "$here/layout.cpp" -o "$work/emu-$order"
  c++ -std=c++17 -D"$order" -DWRONG_LAYOUT -I"$inc" "$here/layout.cpp" -o "$work/wrong-$order"
  for config in sdk emu wrong; do
    "$work/$config-$order" > "$work/$config-$order.txt"
  done
  printf '%s\n' "$order"
  python3 -IB "$here/check-layout.py" "$work/sdk-$order.txt" "$work/emu-$order.txt" "$work/wrong-$order.txt"
done
cmp "$work/sdk-API_FIRST.txt" "$work/sdk-RUNTIME_FIRST.txt"
cat "$work/emu-API_FIRST.txt"
