#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
build=$(realpath "$1")
config=$2
sdk=${3:-}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated"
cmake --install "$build" --config "$config" --prefix "$work/staging" > "$work/install.log"
mv "$work/staging" "$prefix"
python3 -IB "$root/tools/check_core.py" --package "$prefix"
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
include="$prefix/include/cuda-emulator"
for mode in legacy per_thread; do
  defines=()
  symbol=cudaLaunchKernel
  if [[ "$mode" == per_thread ]]; then
    defines+=(-DCUDA_API_PER_THREAD_DEFAULT_STREAM)
    symbol+=_ptsz
  fi
  headers=("$include/include")
  if [[ -n "$sdk" ]]; then
    c++ -std=c++17 -I"$sdk/include" "${defines[@]}" -c "$here/sdk-abi.cpp" -o "$work/sdk.o"
    c++ "$work/sdk.o" -L"$sdk/lib64" -lcudart -o "$work/sdk"
    nm -u "$work/sdk.o" | awk -v sym="$symbol" '$NF == sym { seen=1 } END { exit !seen }'
    headers+=("$sdk/include")
  fi
  c++ -std=c++17 -I"$include/include" "${defines[@]}" -c "$here/sdk-abi.cpp" -o "$work/emu.o"
  c++ "$work/emu.o" "$archive" -pthread -o "$work/abi"
  nm -u "$work/emu.o" | awk -v sym="$symbol" '$NF == sym { seen=1 } END { exit !seen }'
  for header_dir in "${headers[@]}"; do
    if c++ -std=c++17 -I"$header_dir" "${defines[@]}" -DSEED_WRONG_SIGNATURE -fsyntax-only \
        "$here/sdk-abi.cpp" > "$work/wrong.log" 2>&1; then
      echo "$mode unexpectedly accepted a mutable kernel pointer"
      exit 1
    fi
    grep -Fq 'static assertion failed: cudaLaunchKernel signature must match CUDA 13.5' "$work/wrong.log"
  done
  optimization=(-O0 -g)
  if [[ "$config" == Release ]]; then
    optimization=(-O3 -DNDEBUG)
  fi
  c++ -std=c++17 "${optimization[@]}" -I"$include" -I"$include/include" "${defines[@]}" \
    -c "$here/replay.cpp" -o "$work/replay.o"
  nm -u "$work/replay.o" | awk -v sym="$symbol" '$NF ~ /^cudaLaunchKernel/ { ++count; if ($NF == sym) ++matched } END { exit !(count == 1 && matched == 1) }'
  c++ "$work/replay.o" "$archive" -pthread -o "$work/replay"
  python3 -IB "$here/compare.py" "$work/replay"
  python3 -IB "$here/compare.py" "$work/replay" --wrong-status
  timeout 15 "$work/replay" --arguments
  timeout 15 "$work/replay" --typed
  status=0
  timeout 15 "$work/replay" --wrong-order > "$work/wrong.log" 2>&1 || status=$?
  test "$status" -eq 5
  grep -F 'argument order mismatch at lane 0' "$work/wrong.log"
  echo "$config $mode verified launch symbol $symbol"
done
