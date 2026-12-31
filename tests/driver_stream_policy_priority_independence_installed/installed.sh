#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=$1
cfg=$2
incdir=$3
libdir=$4
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated package"
cmake --install "$build" --config "$cfg" --prefix "$work/original"
mv "$work/original" "$prefix"

for mode in legacy per-thread; do
    flags=()
    if [ "$mode" = per-thread ]; then flags+=(-DCUDA_API_PER_THREAD_DEFAULT_STREAM=1); fi
    c++ -std=c++17 -Wall -Wextra -Werror "${flags[@]}" -I"$prefix/$incdir/cuda-emulator/include" \
        "$here/probe.cpp" "$prefix/$libdir/libcuda_emulator_sim.a" -pthread -o "$work/replay"
    "$work/replay" > "$work/observed.txt"
    diff -u "$here/gb10.txt" "$work/observed.txt"
    printf '%s: exact gate 1784 output\n' "$mode"
    cat "$work/observed.txt"
done
