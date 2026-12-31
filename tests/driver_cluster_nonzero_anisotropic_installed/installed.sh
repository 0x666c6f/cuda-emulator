#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=$1
cfg=$2
libdir=$3
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated package"
cmake --install "$build" --config "$cfg" --prefix "$work/original" > "$work/install.log"
mv "$work/original" "$prefix"

expected="$here/gb10.txt"
for row in 1 2; do
    awk -v row="$row" 'NR == row {$14=1152} {print}' "$expected" > "$work/wrong-count.txt"
    status=0
    diff -q "$expected" "$work/wrong-count.txt" > /dev/null || status=$?
    test "$status" -eq 1
done
printf 'Both wrong active-count controls rejected\n'

failed=0
for mode in legacy per-thread; do
    flags=()
    if [ "$mode" = per-thread ]; then flags+=(-DCUDA_API_PER_THREAD_DEFAULT_STREAM=1); fi
    c++ -std=c++17 -Wall -Wextra -Werror "${flags[@]}" -I"$prefix/include/cuda-emulator/include" \
        "$here/probe.cpp" "$prefix/$libdir/libcuda_emulator_sim.a" -pthread -o "$work/replay"
    for sentinel in -99 1234567; do
        observed="$work/observed.txt"
        status=0
        "$work/replay" "$sentinel" < "$here/inputs.txt" > "$observed" || status=$?
        printf '%s sentinel %s exit %s\n' "$mode" "$sentinel" "$status"
        cat "$observed"
        if (( status != 0 )); then failed=1; fi
        if ! diff -u "$expected" "$observed"; then failed=1; fi

        capacity="$work/capacity-observed.txt"
        status=0
        "$work/replay" "$sentinel" < "$here/capacity-inputs.txt" > "$capacity" || status=$?
        printf '%s sentinel %s capacity exit %s\n' "$mode" "$sentinel" "$status"
        cat "$capacity"
        if (( status != 0 )); then failed=1; fi
        if ! diff -u "$here/capacity-gb10.txt" "$capacity"; then failed=1; fi

        for guard in 1 2 3 4; do
            status=0
            "$work/replay" "$sentinel" "$guard" < "$here/inputs.txt" > "$work/guard.txt" || status=$?
            test "$status" -eq 4
            test ! -s "$work/guard.txt"
        done
        printf '%s sentinel %s: four guard faults rejected\n' "$mode" "$sentinel"
    done
done
exit "$failed"
